import os
import glob
import logging
import datetime
import sys
import uuid
import subprocess
import concurrent.futures
import json
from typing import Dict, Any, List
import iris
import iris.cube
import iris.coords
import iris.analysis
import iris.analysis.maths
import iris.coord_categorisation
import numpy as np
import pandas as pd
from salmon.core.task import Task
from salmon.utils.moose import MooseClient
from salmon.utils.config import load_global_config
from salmon.utils.cube import regrid_to_obs, load_obs_grid, remove_um_version
from salmon.modules.mjo.native import NativeMJOIndices
from salmon.modules.mjo.mjocast import Reference, VARIABLES, LONGITUDES, archive_directory
import warnings
# Set the global warning filter to ignore all warnings
warnings.simplefilter("ignore")
logger = logging.getLogger(__name__)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", "utils"))
_DEFAULT_QUERY_DIR = os.path.normpath(
    os.path.join(_UTILS_DIR, "query_files")
)
HR_LIST = [0, 12]
FC_TIMES = np.arange(0, 174, 24)

class RetrieveAnalysisData(Task):
    """Task to retrieve previous 201 days of GL-MN analysis data from MOOSE."""
    def run(self):
        date = self.context.date
        num_prev_days = self.config.get('num_prev_days', 201)
        parallel = self.config.get('parallel', True)
        
        global_config = load_global_config()
        analysis_config = global_config.get('analysis', {})
        
        moose_base = analysis_config.get('moose', 'moose:/opfc/atm/global/prods/')
        raw_dir = analysis_config.get('raw', '/tmp/salmon_raw/analysis')
        #query_template = analysis_config.get('query')
        query_template = os.path.join(
                _DEFAULT_QUERY_DIR,
                self.config.get("query", analysis_config.get("query"))
            )
        
        temp_dir = analysis_config.get('temp', '/tmp/salmon_temp')

        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir, exist_ok=True)

        logger.info(f"Retrieving {num_prev_days} days of analysis data for {date}...")
        
        dates_to_retrieve = [date - datetime.timedelta(days=i) for i in range(num_prev_days)]
        
        if parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(self._retrieve_for_date, d, moose_base, raw_dir, query_template, temp_dir) for d in dates_to_retrieve]
                concurrent.futures.wait(futures)
        else:
            for d in dates_to_retrieve:
                self._retrieve_for_date(d, moose_base, raw_dir, query_template, temp_dir)
        
        logger.info("Analysis data retrieval complete.")

    def _retrieve_for_date(self, date, moose_base, raw_dir, query_template, temp_dir):
        moosedir = os.path.join(moose_base, f"{date.year}.pp")
        hr_list = ['00', '12']
        fct = '003'
        
        date_raw_dir = os.path.join(raw_dir, date.strftime("%Y%m%d"))
        if not os.path.exists(date_raw_dir):
            os.makedirs(date_raw_dir, exist_ok=True)

        moose_client = MooseClient()

        for hr in hr_list:
            outfile = f"qg{hr}T{fct}.pp"
            outpath = os.path.join(date_raw_dir, outfile)
            
            if os.path.exists(outpath) and os.path.getsize(outpath) > 0:
                logger.debug(f"File {outpath} already exists. Skipping.")
                continue

            filemoose = f"prods_op_gl-mn_{date.strftime('%Y%m%d')}_{hr}_{fct}.pp"
            local_query = os.path.join(temp_dir, f"query_{uuid.uuid4()}.query")
            
            moose_client.create_query_file(query_template, local_query, {'fctime': fct, 'filemoose': filemoose})
            success = moose_client.retrieve(local_query, moosedir, outpath)
            
            if os.path.exists(local_query):
                os.remove(local_query)
            
            if not success:
                logger.warning(f"Failed to retrieve {filemoose}")

class RetrieveIFSAnalysisData(Task):
    """Retrieve and combine 201 daily IFS analysis-like samples for MJO."""

    def run(self):
        from salmon.utils.ifs_analysis import IFSAnalysis, combine_history

        history = IFSAnalysis(
            load_global_config().get('ifs', {}),
            download=self.config.get('download', True),
        )
        num_days = int(self.config.get('num_prev_days', 201))
        if num_days < 1:
            raise ValueError('num_prev_days must be positive')
        date = self.context.date.replace(hour=0, minute=0, second=0, microsecond=0)
        dates = [date - datetime.timedelta(days=i) for i in reversed(range(num_days))]
        logger.info('Preparing %s days of IFS MJO analysis history ending %s', num_days, date)
        if self.config.get('parallel', True):
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(self.config.get('max_workers', 4))) as pool:
                combine_history(
                    pool.map(history.mjo_day, dates), ('olr', 'u850', 'u200'),
                    dates, history.processed, 'mjo',
                )
        else:
            combine_history(
                map(history.mjo_day, dates), ('olr', 'u850', 'u200'),
                dates, history.processed, 'mjo',
            )
        logger.info('IFS MJO analysis history complete.')


class CombineAnalysisData(Task):
    """Task to combine 201 days of analysis data into daily means."""
    def run(self):
        date = self.context.date
        num_prev_days = self.config.get('num_prev_days', 201)
        parallel = self.config.get('parallel', True)
        
        global_config = load_global_config()
        analysis_config = global_config.get('analysis', {})
        
        raw_dir = analysis_config.get('raw', '/tmp/salmon_raw/analysis')
        processed_base = analysis_config.get('processed', '/tmp/salmon_processed/analysis')
        
        # Original logic uses 201 days ending at 'date'
        past_dates = [date - datetime.timedelta(days=i) for i in range(num_prev_days)]
        past_dates.sort()
        
        vars_to_process = {
            'olr': {'constraint': iris.Constraint(name='toa_outgoing_longwave_flux'), 'time_coord': 'forecast_period'},
            'u850': {'constraint': iris.Constraint(name='x_wind', pressure=850), 'time_coord': 'time'},
            'u200': {'constraint': iris.Constraint(name='x_wind', pressure=200), 'time_coord': 'time'}
        }

        logger.info(f"Combining {num_prev_days} days of analysis data...")
        
        obs_grid = load_obs_grid(_THIS_DIR)
        print(f"Observation grid loaded with shape: {obs_grid.shape}")
        
        if parallel:
            with concurrent.futures.ProcessPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(self._process_variable, var, info, past_dates, raw_dir, processed_base, obs_grid) 
                           for var, info in vars_to_process.items()]
                for future in futures:
                    future.result()
        else:
            for var, info in vars_to_process.items():
                self._process_variable(var, info, past_dates, raw_dir, processed_base, obs_grid)
        
        logger.info("Analysis data combination complete.")

    def _process_variable(self, varname, info, past_dates, raw_dir, processed_base, obs_grid):
        date_str = past_dates[-1].strftime("%Y%m%d")
        var_processed_dir = os.path.join(processed_base, 'mjo', varname)
        print(f"Processing variable {varname} for date {date_str} to {var_processed_dir}")
        
        if not os.path.exists(var_processed_dir):
            os.makedirs(var_processed_dir, exist_ok=True)
            
        outpath = os.path.join(var_processed_dir, f"{varname}_mean_nrt_{date_str}.nc")
        if os.path.exists(outpath):
            logger.info(f"{outpath} already exists. Skipping.")
            return

        fct = "003"
        files_00 = [os.path.join(raw_dir, d.strftime("%Y%m%d"), f"qg00T{fct}.pp") for d in past_dates]
        files_12 = [os.path.join(raw_dir, d.strftime("%Y%m%d"), f"qg12T{fct}.pp") for d in past_dates]

        logger.info(f"Processing {varname}...")
        
        cube_00 = iris.load_cube(files_00, info['constraint'], callback=remove_um_version)
        if len(cube_00.coord('forecast_period').points) > 1:
            cube_00 = cube_00.collapsed(info['time_coord'], iris.analysis.MEAN)
            
        cube_12 = iris.load_cube(files_12, info['constraint'], callback=remove_um_version)
        if len(cube_12.coord('forecast_period').points) > 1:
            cube_12 = cube_12.collapsed(info['time_coord'], iris.analysis.MEAN)
            
        # Average 00 and 12
        cube_00.data = (cube_00.data + cube_12.data) / 2.0
        
        # Regrid
        reg_cube = regrid_to_obs(cube_00, obs_grid)
        
        iris.save(reg_cube, outpath, netcdf_format='NETCDF4_CLASSIC')
        logger.info(f"Saved {outpath}")

class RetrieveMogrepsData(Task):
    """
    Retrieve MOGREPS files needed for MJO processing.

    Notes
    -----
    - Members are split by cycle:
      * 12Z -> 00..17
      * 18Z -> 18..34 plus '00' (mapped to directory member 035)
    - Forecast steps are 24-hourly from 0 to 168 hours.
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        parallel = self.config.get("parallel", True)
        success = self.retrieve_mogreps_data(date=date, parallel=parallel)

        if success:
            logger.info("MOGREPS data retrieval complete.")
        else:
            logger.warning("MOGREPS data retrieval completed with errors.")

    def _init_config_values(self):
        """Load and cache retrieval paths/config used by helper methods."""
        if hasattr(self, "config_values"):
            return
        
        mogreps = load_global_config().get("mogreps", {})
        self.config_values = {
            "mogreps_moose_dir": mogreps.get("moose", "moose:/opfc/atm/mogreps-g/prods/"),
            "mogreps_raw_dir": mogreps.get("raw", "/tmp/salmon_raw/mogreps"),
            "mogreps_combined_queryfile": os.path.join(
                _DEFAULT_QUERY_DIR,
                self.config.get("query", mogreps.get("query"))
            ),
            "mogreps_dummy_queryfiles_dir": mogreps.get("temp", "/tmp/salmon_temp"),
        }
        print(f"Config values for retrieval: {self.config_values}")
        os.makedirs(self.config_values["mogreps_dummy_queryfiles_dir"], exist_ok=True)

    def _get_all_members(self, hr):
        """Return 2-digit member IDs for a given model cycle hour."""
        if hr == 12:
            return [f"{mem:02d}" for mem in range(18)]
        if hr == 18:
            return [f"{mem:02d}" for mem in range(18, 35)] + ["00"]
        return []

    def _iter_tasks(self, date):
        """Yield (date, hr, fc, member) combinations to retrieve."""
        for hr in HR_LIST:
            for fc in FC_TIMES:
                for mem in self._get_all_members(hr):
                    yield (date, hr, fc, mem)

    def _resolve_moose_dir(self, date):
        """
        Resolve source MOOSE directory.

        Historical OS47 fallback logic is intentionally left disabled.
        """
        return os.path.join(self.config_values["mogreps_moose_dir"], f"{date:%Y%m}.pp")

    def _map_member_to_dir(self, hr, digit2_mem):
        """Map 2-digit member ID to 3-digit on-disk directory name."""
        return "035" if (hr == 18 and digit2_mem == "00") else f"{int(digit2_mem):03d}"

    def _retrieve_fc_data(self, date, hr, fc, digit2_mem):
        """Retrieve one forecast file for one member/cycle."""
        self._init_config_values()

        moose_dir = self._resolve_moose_dir(date)
        digit3_mem = self._map_member_to_dir(hr, digit2_mem)
        fct = f"{fc:03d}"

        remote_data_dir = os.path.join(
            self.config_values["mogreps_raw_dir"], date.strftime("%Y%m%d"), digit3_mem
        )
        os.makedirs(remote_data_dir, exist_ok=True)

        filemoose = f"prods_op_mogreps-g_{date:%Y%m%d}_{hr}_{digit2_mem}_{fct}.pp"
        outfile = f"englaa_pd{fct}.pp"
        outfile_path = os.path.join(remote_data_dir, outfile)

        # Remove corrupt empty file before retry
        if os.path.exists(outfile_path) and os.path.getsize(outfile_path) == 0:
            logger.warning("Deleting empty file: %s", outfile_path)
            os.remove(outfile_path)

        if os.path.exists(outfile_path):
            logger.debug("%s exists. Skip.", outfile_path)
            return True

        local_query_file = os.path.join(
            self.config_values["mogreps_dummy_queryfiles_dir"], f"localquery_{uuid.uuid1()}"
        )

        try:
            self.create_query_file(local_query_file, filemoose, fct)

            command = [
                "/usr/bin/moo",
                "select",
                "--fill-gaps",
                local_query_file,
                moose_dir,
                outfile_path,
            ]
            logger.info("Executing command: %s", " ".join(command))
            subprocess.run(command, check=True)
            return True

        except subprocess.CalledProcessError as exc:
            logger.error("Data retrieval failed for %s: %s", outfile_path, exc)
            return False
        except Exception as exc:
            logger.error("Unexpected retrieval error for %s: %s", outfile_path, exc)
            return False
        finally:
            if os.path.exists(local_query_file):
                os.remove(local_query_file)

    # Backward-compatible method name used elsewhere in code.
    def retrieve_fc_data_parallel(self, date, hr, fc, digit2_mem):
        """Compatibility wrapper around the streamlined retrieval function."""
        return self._retrieve_fc_data(date, hr, fc, digit2_mem)

    # Backward-compatible signature used by old run() style.
    def _retrieve_for_member(self, date, hr, fc, digit2_mem, *_unused):
        """Compatibility wrapper for legacy tuple-based submit arguments."""
        return self._retrieve_fc_data(date, hr, fc, digit2_mem)

    def check_if_all_data_exist(self, date, hr, fc, digit2_mem):
        """Check if one retrieved file exists and is non-empty."""
        self._init_config_values()
        digit3_mem = self._map_member_to_dir(hr, digit2_mem)
        outfile_path = os.path.join(
            self.config_values["mogreps_raw_dir"],
            date.strftime("%Y%m%d"),
            digit3_mem,
            f"englaa_pd{fc:03d}.pp",
        )
        return os.path.exists(outfile_path) and os.path.getsize(outfile_path) > 0

    def create_query_file(self, local_query_file1, filemoose, fct):
        """Create a per-request query file from the configured template."""
        self._init_config_values()
        query_file = self.config_values["mogreps_combined_queryfile"]
        replacements = {"fctime": fct, "filemoose": filemoose}

        with open(query_file) as query_infile, open(local_query_file1, "w") as query_outfile:
            for line in query_infile:
                for src, target in replacements.items():
                    line = line.replace(src, target)
                query_outfile.write(line)

    def retrieve_mogreps_data(self, date, parallel=True):
        """
        Retrieve all required MOGREPS files for one date.

        Returns
        -------
        bool
            True if all retrieval jobs succeeded, else False.
        """
        self._init_config_values()
        logger.info("Retrieving MOGREPS data for Cold Surge on %s", date)

        tasks = list(self._iter_tasks(date))

        if not parallel:
            return all(self._retrieve_fc_data(*task) for task in tasks)

        max_workers = int(self.config.get("max_workers", 10))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self._retrieve_fc_data, *task) for task in tasks]
            return all(f.result() for f in concurrent.futures.as_completed(futures))
        


class ComputeMJOIndices(NativeMJOIndices):
    """Compute MJOcast-method RMMs without reading or overwriting native results."""

    def run(self):
        if self.context.get_config("mjo_method", "mjocast") != "mjocast":
            raise ValueError("Use salmon.modules.mjo.native.NativeMJOIndices for the native method")
        settings = self._global_config().get("mjo", {})
        self.reference = Reference.load(self.config.get("reference_dir", settings.get("reference_dir")))
        super().run()

    def _global_config(self):
        return load_global_config()

    def _archive_dir(self, archive_base, date):
        return archive_directory(archive_base, date)

    def _load_analysis_cubes(self, date, analysis_processed_dir):
        cubes = super()._load_analysis_cubes(date, analysis_processed_dir)
        if self.context.get_config("model", "mogreps") == "ifs":
            from salmon.utils.ifs_analysis import SOURCE
            for name, cube in cubes.items():
                if cube.attributes.get("analysis_source") != SOURCE:
                    raise ValueError(f"{name}: IFS MJO requires IFS analysis history, not shared GL-MN data")
        return cubes

    def _tropical_values(self, cube, name):
        cube = cube.copy()
        cube.convert_units("W m-2" if name == "olr" else "m s-1")
        cube = cube.extract(iris.Constraint(
            latitude=lambda value: -15 <= value <= 15,
            longitude=lambda value: 0 <= value <= 360,
        ))
        if cube is None:
            raise ValueError(f"No tropical MJO {name} data")
        np.testing.assert_array_equal(cube.coord("longitude").points, LONGITUDES)
        np.testing.assert_array_equal(cube.coord("latitude").points, np.arange(-15, 15.1, 2.5))
        values = cube.collapsed("latitude", iris.analysis.MEAN).data
        if np.ma.is_masked(values) or not np.isfinite(values).all():
            raise ValueError(f"Missing tropical MJO {name} data")
        return np.asarray(values)

    def _process_member(self, mem, date, model, model_config, analysis_cubes,
                        processed_dir, archive_dir, ifs_member_fields=None):
        daily = []
        common_dates = None
        analysis_days = None
        for name in VARIABLES:
            analysis = analysis_cubes[name]
            time = analysis.coord("time")
            dates = pd.DatetimeIndex([
                datetime.datetime(value.year, value.month, value.day)
                for value in time.units.num2date(time.points)
            ])
            if common_dates is None:
                common_dates, analysis_days = dates, len(dates)
            elif not common_dates.equals(dates):
                raise ValueError("MJO analysis variable dates disagree")
            if dates[-1] != pd.Timestamp(date).normalize():
                raise ValueError(f"MJO analysis {name} does not end on {date:%Y-%m-%d}")
            history = self._tropical_values(analysis, name)
            if ifs_member_fields is not None:
                # The IFS adapter returns arrays on the exact observation grid.
                forecast_values = []
                for values in ifs_member_fields[name]:
                    field = self.obs_grid.copy(data=values)
                    field.units = "W m-2" if name == "olr" else "m s-1"
                    forecast_values.append(self._tropical_values(field, name))
                future = np.stack(forecast_values)
            else:
                forecast = self._forecast_cube(name, mem, date, model_config, ifs_member_fields)
                future = self._tropical_values(forecast, name)
            if future.shape != (self.nforecasts, 145):
                raise ValueError(f"Incomplete MJO forecast {name} for member {mem}")
            daily.append(np.concatenate([history, future]))
        forecast_dates = pd.date_range(common_dates[-1] + pd.Timedelta(days=1), periods=self.nforecasts)
        result = self.reference.compute(
            np.stack(daily, axis=1), common_dates.append(forecast_dates), analysis_days,
            self.nanalysis2write, self.nforecasts,
        )
        os.makedirs(archive_dir, exist_ok=True)
        output = os.path.join(archive_dir, f"createdPCs.15sn.{date:%Y%m%d}.fcast.{mem}.txt")
        provenance = {
            **self.reference.provenance, "model": model, "member": mem,
            "initialization_date": date.strftime("%Y-%m-%d"),
            "analysis_source": "IFS T+0" if model == "ifs" else "GL-MN",
        }
        try:
            result.to_csv(f"{output}.tmp", index=False)
            with open(f"{output}.json.tmp", "w", encoding="utf-8") as stream:
                json.dump(provenance, stream, indent=2)
            os.replace(f"{output}.json.tmp", f"{output}.json")
            os.replace(f"{output}.tmp", output)
        finally:
            for path in (f"{output}.tmp", f"{output}.json.tmp"):
                if os.path.exists(path):
                    os.unlink(path)
        logger.info("Saved MJOcast RMMs to %s", output)


class DisplayMJOIndices(Task):
    """Plot archived RMM members and ensemble mean using the dashboard layout."""

    def run(self):
        from bokeh.models import HoverTool
        from bokeh.plotting import figure, save

        date = self.context.date
        model = self.context.get_config('model', 'mogreps')
        model_config = load_global_config()[model]
        archive_dir = archive_directory(
            model_config['archive'], date, self.context.get_config('mjo_method', 'mjocast')
        )
        plot_dir = os.path.join(model_config['plots'], 'mjo', 'plot_ens')
        frames = []
        member_files = sorted(glob.glob(
            os.path.join(archive_dir, f'createdPCs.15sn.{date:%Y%m%d}.fcast.*.txt')))
        if not member_files:
            raise FileNotFoundError(f'No RMM member files in {archive_dir}')
        for filename in member_files:
            member = int(filename.rsplit('.', 2)[-2])
            frame = pd.read_csv(filename)
            frame['date'] = pd.to_datetime(frame[['year', 'month', 'day']]).dt.strftime('%Y-%m-%d')
            if not np.isfinite(frame[['rmm1', 'rmm2', 'amp']].to_numpy()).all():
                raise ValueError(f'Non-finite RMM indices in {filename}')
            if not {'analysis', 'forecast'}.issubset(set(frame['label'])):
                raise ValueError(f'Missing analysis or forecast RMM rows in {filename}')
            if frames and not frame[['date', 'label']].equals(frames[0][['date', 'label']]):
                raise ValueError(f'RMM member dates or labels disagree in {filename}')
            frame['member'] = f'{member:03d}'
            frames.append(frame)

        title = f'{model.upper()} MJO Forecasts {date:%Y-%m-%d}'
        plot = figure(
            title=title, height=600, width=600, x_range=(-4, 4), y_range=(-4, 4),
            x_axis_label='RMM1', y_axis_label='RMM2',
            tools=['pan', 'reset', 'save', 'wheel_zoom', 'box_zoom',
                   HoverTool(tooltips=[('Date', '@date'), ('RMM1', '@rmm1'),
                                       ('RMM2', '@rmm2'), ('Member', '@member')])],
        )
        for x, y in [([-4, 4], [-4, 4]), ([-4, 4], [4, -4]),
                     ([-4, 4], [0, 0]), ([0, 0], [-4, 4])]:
            plot.line(x, y, line_color='grey', line_alpha=0.4)
        plot.circle(x=[0], y=[0], radius=1, fill_color='white', line_color='grey')
        plot.text(
            x=[-3, -1.5, 1.5, 3, 3, 1.5, -1.5, -3],
            y=[-1.5, -3, -3, -1.5, 1.5, 3, 3, 1.5],
            text=[str(i) for i in range(1, 9)], text_color='grey', text_alpha=0.4,
        )
        plot.text(
            x=[0, 0, -3, 3], y=[-3.75, 3.5, 0, 0],
            text=['Indian Ocean', 'Western Pacific', 'West. Hem / Africa', 'Maritime Continent'],
            text_align='center', text_color='grey', text_font_size='9pt',
        )
        analysis = frames[0].loc[frames[0]['label'] == 'analysis']
        plot.line('rmm1', 'rmm2', source=analysis, line_color='grey', line_width=4)
        plot.scatter('rmm1', 'rmm2', source=analysis, color='grey', size=5)

        start = frames[0].index[frames[0]['label'] == 'forecast'][0]
        if start == 0:
            raise ValueError('MJO forecasts must follow analysis rows')
        for frame in frames:
            forecast = frame.iloc[start - 1:]
            plot.line('rmm1', 'rmm2', source=forecast, line_color='blue', line_alpha=0.15)
        mean = frames[0].copy()
        mean[['rmm1', 'rmm2', 'amp']] = np.mean(
            [frame[['rmm1', 'rmm2', 'amp']].to_numpy() for frame in frames], axis=0
        )
        mean['member'] = 'ens_mean'
        mean = mean.iloc[start - 1:]
        plot.line('rmm1', 'rmm2', source=mean, line_color='blue', line_width=4)
        plot.scatter('rmm1', 'rmm2', source=mean, color='blue', size=6)

        os.makedirs(plot_dir, exist_ok=True)
        html_file = os.path.join(plot_dir, f'{model.upper()}_{date:%Y%m%d}.html')
        temporary_html = f'{html_file}.tmp'
        try:
            save(plot, filename=temporary_html, title=title)
            os.replace(temporary_html, html_file)
        finally:
            if os.path.exists(temporary_html):
                os.unlink(temporary_html)
        json_file = os.path.join(plot_dir, f'{model}_dates.json')
        dates = []
        if os.path.exists(json_file):
            with open(json_file, encoding='utf-8') as stream:
                dates = json.load(stream)
        new_date = date.strftime('%Y%m%d')
        if new_date not in dates:
            dates.append(new_date)
        with open(f'{json_file}.tmp', 'w', encoding='utf-8') as stream:
            json.dump(sorted(dates), stream, indent=2)
        os.replace(f'{json_file}.tmp', json_file)
        logger.info('Plotted %s and updated %s', html_file, json_file)
