import os
import logging
import datetime
import uuid
import concurrent.futures
import subprocess
from typing import Dict, Any, List
import numpy as np
import iris
import json
from bokeh.plotting import figure, save, output_file
from bokeh.models import ColumnDataSource, HoverTool, Title, Range1d, LinearColorMapper, ColorBar, GeoJSONDataSource
from bokeh.palettes import GnBu9, RdPu9, TolRainbow12
from salmon.core.task import Task
from salmon.utils.moose import MooseClient
from salmon.utils.config import load_global_config
from salmon.utils.precipitation import (
    UTC_HOURS, daily_precipitation, daily_wind, forecast_day_ends, product_period,
    validate_daily_products, json_grid,
    remove_obsolete_daily_plots,
)
from salmon.utils.bokeh_utils import Vector
import sys
import warnings
# Set the global warning filter to ignore all warnings
warnings.simplefilter("ignore")

logger = logging.getLogger(__name__)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", "utils"))

_DEFAULT_MAP_JSON = os.path.normpath(
    os.path.join(_UTILS_DIR, "map_data", "custom.geo.json")
)
_DEFAULT_QUERY_DIR = os.path.normpath(
    os.path.join(_UTILS_DIR, "query_files")
)
HR_LIST = (12, 18)
FC_TIMES = tuple(np.arange(0, 174, 24))


def utc_forecast_steps(cycle_hour):
    """Six-hourly files spanning the common UTC-day rainfall and wind windows."""
    return tuple(range(24 - cycle_hour, 169 - cycle_hour, 6))


def previous_cycle_steps(cycle_hour):
    """Previous-day cycle files covering the UTC day ending 24 h after the recipe date."""
    return tuple(range(24 - cycle_hour, 49 - cycle_hour, 6))


DISPLAY_LAT_BOUNDS = (-10, 25)
DISPLAY_LON_BOUNDS = (90, 135)

VAR_SPECS = {
    "precip": {"iris_var": "precipitation_amount"},
    "u850": {"iris_var": "x_wind", "pressure_level": 850},
    "v850": {"iris_var": "y_wind", "pressure_level": 850},
}

class RetrieveMogrepsColdSurgeData(Task):
    """
    Retrieve MOGREPS files needed for Cold Surge processing.

    Notes
    -----
    - Members are split by cycle:
      * 12Z -> 00..17
      * 18Z -> 18..34 plus '00' (mapped to directory member 035)
    - Six-hourly files cover six complete, common 00-00 UTC days.
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        print(self.context)  # Debug print to check context config values
        parallel = self.config.get("parallel", True)
        success = self.retrieve_mogreps_data(date=date, parallel=parallel)

        if success:
            logger.info("Cold Surge data retrieval complete.")
        else:
            logger.warning("Cold Surge data retrieval completed with errors.")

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
            for fc in utc_forecast_steps(hr):
                for mem in self._get_all_members(hr):
                    yield (date, hr, fc, mem)
        if self.config.get("previous_cycle_day", False):
            previous = date - datetime.timedelta(days=1)
            for hr in HR_LIST:
                for fc in previous_cycle_steps(hr):
                    for mem in self._get_all_members(hr):
                        yield (previous, hr, fc, mem)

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

class ComputeMogrepsColdSurgeIndices(Task):
    """
    Compute Cold Surge indices from retrieved MOGREPS PP files.

    Outputs 
    -------
    NetCDF files (one per variable) containing all available members:
      - precip
      - u850
      - v850

    Notes
    -----
    - Expects input files in: <raw_dir>/<YYYYMMDD>/<member3>/englaa_pd<fc>.pp
    - Six-hourly files cover common, complete UTC-day windows.
    - Member directories are expected as 000..035.
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        self._init_config_values()
        self.process_forecast_data(date=date, members=self._member_directories())

    def _init_config_values(self):
        """Load and cache model paths used by this task."""
        if hasattr(self, "config_values"):
            return

        model = self.context.get_config("model", "mogreps")
        model_config = load_global_config().get(model, {})

        raw_dir = model_config.get("raw", "/tmp/salmon_raw/mogreps")
        processed_base = model_config.get("processed", f"/tmp/salmon_processed/{model}")
        cs_processed_dir = os.path.join(processed_base, "coldsurge")

        self.config_values = {
            "model": model,
            "raw_dir": raw_dir,
            "cs_processed_dir": cs_processed_dir,
            "obsgrid_file": self.config.get(
                "obsgrid_file", os.path.join(os.getcwd(), "data", "obsgrid_145x73.nc")
            ),
        }
        os.makedirs(cs_processed_dir, exist_ok=True)

    def _member_directories(self):
        """Return expected 3-digit member directories based on model."""
        model = self.config_values["model"]
        if model == "gpm":
            return ["000"]
        else:
            return [f"{m:03d}" for m in range(36)]

    def _forecast_steps(self, member="000"):
        """Return forecast-step strings based on model."""
        model = self.config_values["model"]
        if model == "gpm":
            return ["000"]
        else:
            cycle_hour = 12 if int(member) < 18 else 18
            return [f"{fct:03d}" for fct in utc_forecast_steps(cycle_hour)]

    def load_base_cube(self):
        """
        Load observational target grid used for optional regridding.
        """
        base_cube = iris.load_cube(self.config_values["obsgrid_file"])
        for coord_name, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
            base_cube.coord(coord_name).units = units
            base_cube.coord(coord_name).coord_system = None
        return base_cube

    def regrid2obs(self, cube):
        """
        Regrid cube to the observational grid using linear interpolation.
        """
        base_cube = self.load_base_cube()

        for coord_name, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
            coord = cube.coord(coord_name)
            coord.units = units
            coord.coord_system = None
            if coord.bounds is None:
                coord.guess_bounds()

        return cube.regrid(base_cube, iris.analysis.Linear())

    def _normalise_for_merge(self, cube, date):
        """Preserve UTC validity and record each member's original cycle."""
        if cube.coords("forecast_reference_time"):
            cube.coord("forecast_reference_time").rename("source_forecast_reference_time")
        for coord in ("forecast_period", "realization"):
            if cube.coords(coord):
                cube.remove_coord(coord)
        midnight = datetime.datetime(date.year, date.month, date.day)
        reference = float(UTC_HOURS.date2num(midnight))
        cube.add_aux_coord(iris.coords.AuxCoord(
            reference, standard_name="forecast_reference_time", units=UTC_HOURS,
        ))
        time = cube.coord("time")
        bounds = time.units.convert(time.bounds, UTC_HOURS) - reference
        cube.add_aux_coord(iris.coords.AuxCoord(
            bounds[:, 1], standard_name="forecast_period", units="hours", bounds=bounds,
        ), cube.coord_dims("time"))
        return cube

    def _ensure_bounds(self, cube):
        """Ensure forecast_period/time bounds exist for consistent metadata."""
        for coord_name in ("forecast_period", "time"):
            if cube.coords(coord_name):
                coord = cube.coord(coord_name)
                if coord.bounds is None:
                    p = coord.points[0]
                    coord.bounds = [[p - 1.0, p + 1.0]]
        return cube

    def _read_mogreps_precip_correctly(self, files: List[str], var_name: str = 'precipitation_amount', end_hours=None) -> iris.cube.Cube:
        """Load cumulative PP amounts and difference common UTC midnights."""
        files = sorted(files)
        cube = iris.load_cube(files, var_name)
        cube = cube.intersection(latitude=(-10, 25), longitude=(85, 145))
        if end_hours is None:
            end_hours = forecast_day_ends(self.context.date)
        return daily_precipitation(cube, "cumulative", end_hours)

    def _member_daily_cube(self, varname, spec, source_date, mem, steps, end_hours, date):
        """Build one member's UTC-day cube from one forecast date; None if no files."""
        raw_root = self.config_values["raw_dir"]
        files = [
            os.path.join(raw_root, source_date.strftime("%Y%m%d"), mem, f"englaa_pd{fct}.pp")
            for fct in steps
        ]
        # For .nc files (GPM), also check for NetCDF format
        if not any(os.path.exists(f) for f in files):
            files = [f.replace('.pp', '.nc') for f in files]

        existing_files = [f for f in files if os.path.exists(f)]
        if not existing_files:
            return None
        if len(existing_files) != len(files):
            raise ValueError(
                f"Incomplete UTC-day input files for member {mem} ({source_date:%Y%m%d}); run retrieval first"
            )
        if varname == "precip":
            cube = self._read_mogreps_precip_correctly(existing_files, spec["iris_var"], end_hours)
        else:
            cube = iris.load_cube(existing_files, spec["iris_var"])
            cube = cube.extract(iris.Constraint(pressure=spec["pressure_level"]))
            cube = cube.intersection(latitude=(-10, 25), longitude=(85, 145))
            cube = daily_wind(cube, end_hours)

        self._normalise_for_merge(cube, date)
        cube.add_aux_coord(
            iris.coords.DimCoord([int(mem)], standard_name="realization", var_name="realization")
        )
        return cube

    def _merge_members(self, varname, spec, source_date, members, steps_for, end_hours, date):
        """Merge all available members for one forecast date."""
        cubes = []
        for mem in members:
            try:
                cube = self._member_daily_cube(varname, spec, source_date, mem, steps_for(mem), end_hours, date)
            except Exception as e:
                logger.error("Error processing member %s (%s): %s", mem, source_date.strftime("%Y%m%d"), e)
                raise
            if cube is None:
                logger.warning("No files found for member %s (%s)", mem, source_date.strftime("%Y%m%d"))
                continue
            cubes.append(cube)
        return iris.cube.CubeList(cubes).merge_cube() if cubes else None

    def _previous_cycle_day(self, varname, spec, date, members, main):
        """Day ending 24 h after the recipe date from the previous day's 12Z/18Z cycles."""
        previous = date - datetime.timedelta(days=1)
        midnight = datetime.datetime(date.year, date.month, date.day)
        end_hours = [float(UTC_HOURS.date2num(midnight)) + 24]
        steps_for = lambda mem: [
            f"{fct:03d}" for fct in previous_cycle_steps(12 if int(mem) < 18 else 18)
        ]
        try:
            lagged = self._merge_members(varname, spec, previous, members, steps_for, end_hours, date)
        except Exception as e:
            logger.warning("Previous-cycle day unavailable for %s: %s", varname, e)
            return None
        if lagged is None:
            logger.warning("Previous-cycle day unavailable for %s: no %s input", varname, previous.strftime("%Y%m%d"))
            return None
        if not np.array_equal(lagged.coord("realization").points, main.coord("realization").points):
            logger.warning("Previous-cycle day skipped for %s: ensemble members differ", varname)
            return None
        return lagged

    @staticmethod
    def _prepend_day(lagged, main):
        """Concatenate along time, keeping each member/day's source cycle time."""
        name = "source_forecast_reference_time"
        cubes = iris.cube.CubeList()
        for cube in (lagged, main):
            cube = cube.copy()
            source = cube.coord(name)
            rdims, tdims = cube.coord_dims("realization"), cube.coord_dims("time")
            shape = tuple(cube.shape[d] for d in rdims + tdims)
            points = source.points.reshape(-1, 1) if cube.coord_dims(name) == rdims and rdims else source.points
            cube.remove_coord(name)
            cube.add_aux_coord(
                iris.coords.AuxCoord(np.broadcast_to(points, shape).astype("float64"), long_name=name,
                                     var_name=name, units=source.units),
                rdims + tdims,
            )
            cubes.append(cube)
        result = cubes.concatenate_cube()
        result.attributes["previous_cycle_day"] = (
            "First UTC day uses the previous day's 12Z/18Z MOGREPS cycles"
        )
        return result

    def process_forecast_data(self, date, members):
        """
        Build complete UTC-day Cold Surge files for precip, u850, and v850.
        """
        out_root = self.config_values["cs_processed_dir"]
        regrid_to_obs = bool(self.config.get("regrid_to_obs", False))
        model = self.config_values["model"]

        logger.info("Computing Cold Surge indices for %s on %s", model, date.strftime("%Y-%m-%d"))

        for varname, spec in VAR_SPECS.items():
            out_dir = os.path.join(out_root, varname)
            os.makedirs(out_dir, exist_ok=True)

            out_file = os.path.join(
                out_dir, f"{varname}_ColdSurge_24h_allMember_{date.strftime('%Y%m%d')}.nc"
            )
            if os.path.exists(out_file) and not self.config.get("rebuild", self.context.get_config("rebuild", False)):
                logger.info("%s already exists. Skipping.", out_file)
                continue

            merged = self._merge_members(
                varname, spec, date, members, self._forecast_steps, forecast_day_ends(date), date,
            )
            if merged is None:
                logger.error("No cubes found to merge for %s on %s", varname, date.strftime("%Y%m%d"))
                continue

            if self.config.get("previous_cycle_day", False):
                lagged = self._previous_cycle_day(varname, spec, date, members, merged)
                if lagged is not None:
                    merged = self._prepend_day(lagged, merged)

            if regrid_to_obs:
                merged = self.regrid2obs(merged)

            iris.save(merged, out_file, netcdf_format="NETCDF4_CLASSIC")
            logger.info("Saved merged members to %s", out_file)

    def _get_all_members(self, hr):
        """
        Backward-compatible helper retained for external callers.
        """
        if hr == 12:
            return [f"{mem:02d}" for mem in range(18)]
        if hr == 18:
            return [f"{mem:02d}" for mem in range(18, 35)] + ["00"]
        return []

class DisplayMogrepsColdSurgeMaps(Task):
    """
    Create Bokeh map products from processed Cold Surge NetCDF files.

    Products
    --------
    - Ensemble-mean precip + 850hPa wind vectors (HTML)
    - Ensemble probability precip maps for configured thresholds (HTML)
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        self._init_config_values()

        do_ensmean = bool(self.config.get("plot_ensmean", True))
        do_probmaps = bool(self.config.get("plot_probmaps", True))
        do_prob_json = bool(self.config.get("export_prob_json", True))
        do_ensmean_json = bool(self.config.get("export_ensmean_json", True))
        precip_thresholds = self.config.get("precip_thresholds", [10, 20, 30])

        if do_ensmean:
            self.bokeh_plot_forecast_ensemble_mean(date)
        if do_probmaps:
            self.bokeh_plot_forecast_probability_precip(date, precip_thresholds=precip_thresholds)
        if do_prob_json:
            self.export_forecast_probability_precip_json(date, precip_thresholds=precip_thresholds)
        if do_ensmean_json:
            self.export_forecast_ensemble_mean_json(date)

    def _init_config_values(self):
        """Load and cache plotting/config paths."""
        if hasattr(self, "config_values"):
            return

        model = self.context.get_config("model", "mogreps")
        model_cfg = load_global_config().get(model, {})
        
        processed_base = model_cfg.get("processed", f"/tmp/salmon_processed/{model}")
        cs_processed_dir = os.path.join(processed_base, "coldsurge")
        
        # Allow model-specific plot directory from config, else default to processed_dir/coldsurge/plot_ens
        if model_cfg.get('plots'):
            print(f"Using model-specific plot directory from config: {model_cfg.get('plots')}")
            cs_plot_ens_dir = os.path.join(model_cfg.get('plots'), "coldsurge", "plot_ens")
        else:
            cs_plot_ens_dir = os.path.join(processed_base, "coldsurge", "plot_ens")
        
        self.config_values = {
            "model": model,
            f"{model}_cs_processed_dir": cs_processed_dir,
            f"{model}_cs_plot_ens": cs_plot_ens_dir,
            f"{model}_cs_plot_prob": os.path.join(cs_plot_ens_dir, "prob"),
            f"{model}_cs_json_ensmean": os.path.join(cs_plot_ens_dir, "json_ensmean"),
            "map_outline_json_file": self.config.get(
                "map_outline_json_file",
                os.path.normpath(_DEFAULT_MAP_JSON),
            ),
        }
        os.makedirs(cs_plot_ens_dir, exist_ok=True)
        
        # vector thinning by model
        if model == "glosea":
            self.xSkip, self.ySkip = 2, 2
        else:
            self.xSkip, self.ySkip = 5, 5

    def write_dates_json(self, date, json_file):
        """Append YYYYMMDD to a JSON date list (unique + sorted)."""
        new_date = date.strftime("%Y%m%d")
        if not os.path.exists(json_file):
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump([new_date], f, indent=2)
            return

        with open(json_file, "r", encoding="utf-8") as f:
            existing_dates = json.load(f)

        if new_date not in existing_dates:
            existing_dates.append(new_date)
            existing_dates.sort()

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(existing_dates, f, indent=2)

    def plot_image_map(self, plot, cube, **kwargs):
        """Draw gridded data as image and attach a colorbar."""
        palette = kwargs.get("palette", GnBu9)
        if kwargs.get("palette_reverse", False):
            palette = palette[::-1]

        lons = cube.coord("longitude").points
        lats = cube.coord("latitude").points

        color_mapper = LinearColorMapper(
            palette=palette, low=kwargs.get("low", 0.0), high=kwargs.get("high", 1.0)
        )
        plot.image(
            image=[cube.data],
            x=min(lons),
            y=min(lats),
            dw=max(lons) - min(lons),
            dh=max(lats) - min(lats),
            color_mapper=color_mapper,
            alpha=0.7,
        )
        plot.x_range = Range1d(start=min(lons), end=max(lons))
        plot.y_range = Range1d(start=min(lats), end=max(lats))

        lon_grid, lat_grid = np.meshgrid(lons, lats)
        hover_source = ColumnDataSource(
            data={
                "lon": lon_grid.ravel(),
                "lat": lat_grid.ravel(),
                "value": np.asarray(cube.data).ravel(),
            }
        )
        hover_renderer = plot.circle(
            x="lon",
            y="lat",
            size=8,
            alpha=0.0,
            line_alpha=0.0,
            fill_alpha=0.0,
            source=hover_source,
        )

        hover = HoverTool(
            renderers=[hover_renderer],
            tooltips=[
                ("Lon", "@lon{0.0}"),
                ("Lat", "@lat{0.0}"),
                ("Value", "@value{0.00}"),
            ],
        )
        plot.add_tools(hover)
        plot.toolbar.active_inspect = None

        color_bar = ColorBar(
            color_mapper=color_mapper,
            label_standoff=12,
            border_line_color=None,
            location=(0, 0),
            orientation="vertical",
            title=kwargs.get("cbar_title"),
        )
        plot.add_layout(color_bar, "right")
        return plot

    def plot_vectors(self, plot, u, v, **kwargs):
        """Draw vector arrows using the local Bokeh vector helper."""
        vec = Vector(
            u,
            v,
            xSkip=kwargs.get("xSkip", self.xSkip),
            ySkip=kwargs.get("ySkip", self.ySkip),
            maxSpeed=kwargs.get("maxSpeed", 10.0),
            arrowType=kwargs.get("arrowType", "barbed"),
            arrowHeadScale=kwargs.get("arrowHeadScale", 0.1),
            palette=kwargs.get("palette", TolRainbow12),
            palette_reverse=kwargs.get("palette_reverse", False),
        )
        source = ColumnDataSource(dict(xs=vec.xs, ys=vec.ys, colors=vec.colors))
        plot.patches(xs="xs", ys="ys", fill_color="colors", line_color="colors", alpha=0.5, source=source)
        return plot

    def extract_and_collapse(self, cube, box):
        """Area-mean over [lon0, lon1, lat0, lat1]."""
        sub = cube.intersection(latitude=(box[2], box[3]), longitude=(box[0], box[1]))
        return sub.collapsed(("latitude", "longitude"), iris.analysis.MEAN)

    def cold_surge_probabilities(self, u850_cube, v850_cube, speed_cube):
        """
        Compute CS and CES ensemble probabilities (%) by lead time.
        """
        chang_box = [107, 115, 5, 10]
        hattori_box = [105, 115, -5, 5]
        chang_threshold = 9.0
        hattori_threshold = -2.0

        u850_ba = self.extract_and_collapse(u850_cube, chang_box)
        v850_ba = self.extract_and_collapse(v850_cube, chang_box)
        speed_ba = self.extract_and_collapse(speed_cube, chang_box)
        v850_hattori = self.extract_and_collapse(v850_cube, hattori_box)

        mask_cs = (u850_ba.data < 0.0) & (v850_ba.data < 0.0) & (speed_ba.data >= chang_threshold)
        mask_ces = mask_cs & (v850_hattori.data <= hattori_threshold)

        cs_prob = [round(p, 1) for p in 100.0 * np.sum(mask_cs, axis=0) / float(len(mask_cs))]
        ces_prob = [round(p, 1) for p in 100.0 * np.sum(mask_ces, axis=0) / float(len(mask_ces))]
        return cs_prob, ces_prob

    def get_file_name(self, date, varname):
        """Return processed NetCDF file path for variable/date."""
        model = self.config_values["model"]
        root = self.config_values[f"{model}_cs_processed_dir"]
        return os.path.join(root, varname, f"{varname}_ColdSurge_24h_allMember_{date:%Y%m%d}.nc")

    def _load_required_cubes(self, date):
        """Load precip/u850/v850 cubes and compute speed cube."""
        precip_cube = iris.load_cube(self.get_file_name(date, "precip"))
        u850_cube = iris.load_cube(self.get_file_name(date, "u850"))
        v850_cube = iris.load_cube(self.get_file_name(date, "v850"))
        validate_daily_products(precip_cube, u850_cube, v850_cube)
        # Restrict all displayed/exported fields to requested Cold Surge map domain.
        precip_cube = precip_cube.intersection(latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS)
        u850_cube = u850_cube.intersection(latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS)
        v850_cube = v850_cube.intersection(latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS)
        
        speed_cube = (u850_cube ** 2 + v850_cube ** 2) ** 0.5
        return precip_cube, u850_cube, v850_cube, speed_cube

    def _add_map_outline(self, plot):
        """Overlay coast/country outline from GeoJSON, if present."""
        outline = self.config_values["map_outline_json_file"]
        if not os.path.exists(outline):
            logger.warning("Map outline not found: %s", outline)
            return plot

        with open(outline, "r", encoding="utf-8") as f:
            countries = GeoJSONDataSource(geojson=f.read())
        plot.patches("xs", "ys", color=None, line_color="black", fill_color=None, fill_alpha=0.2, source=countries, alpha=0.5)
        return plot

    def bokeh_plot_forecast_ensemble_mean(self, date, plot_width=700):
        """Generate ensemble-mean precip+wind HTML maps for all lead times."""
        precip_cube, u850_cube, v850_cube, speed_cube = self._load_required_cubes(date)
        cs_prob, ces_prob = self.cold_surge_probabilities(u850_cube, v850_cube, speed_cube)

        precip_mean = precip_cube.collapsed("realization", iris.analysis.MEAN)
        u850_mean = u850_cube.collapsed("realization", iris.analysis.MEAN)
        v850_mean = v850_cube.collapsed("realization", iris.analysis.MEAN)

        lons = precip_mean[0].coord("longitude").points
        lats = precip_mean[0].coord("latitude").points
        
        height = int(plot_width / (((max(lons) - min(lons)) / (max(lats) - min(lats))) * 1.0))
        date_label = date.strftime("%Y%m%d")
        ntimes = len(precip_cube.coord("forecast_period").points)

        model = self.config_values["model"]
        html_dir = os.path.join(self.config_values[f"{model}_cs_plot_ens"], date_label)
        os.makedirs(html_dir, exist_ok=True)

        for t in np.arange(ntimes):
            period = product_period(precip_cube, t, date)
            title = f"Ensemble mean P, UV850 [CS:{cs_prob[t]}%, CES:{ces_prob[t]}%]"
            subtitle = (
                f"UTC: {period['valid_from_utc']} to {period['valid_to_utc']}"
            )

            plot = figure(height=height, width=plot_width, title=None, tools="pan,reset,save,box_zoom,wheel_zoom")
            plot = self.plot_image_map(
                plot,
                precip_mean[t],
                palette=GnBu9,
                palette_reverse=True,
                low=5,
                high=30,
                cbar_title="Precipitation (mm/day)",
            )
            plot = self.plot_vectors(
                plot,
                u850_mean[t],
                v850_mean[t],
                palette=RdPu9,
                palette_reverse=True,
                maxSpeed=5,
                arrowHeadScale=0.2,
                arrowType="barbed",
            )
            plot = self._add_map_outline(plot)
            plot.add_layout(Title(text=subtitle, text_font_style="italic"), "above")
            plot.add_layout(Title(text=title, text_font_size="12pt"), "above")

            out_html = os.path.join(html_dir, f"Cold_surge_EnsMean_{date_label}_T{period['lead_hours']}h.html")
            output_file(out_html)
            save(plot)
            logger.info("Plotted %s", out_html)

        if self.config.get("rebuild", self.context.get_config("rebuild", False)):
            remove_obsolete_daily_plots(html_dir, date, precip_cube, "Cold_surge_EnsMean")
        self.write_dates_json(
            date,
            os.path.join(self.config_values[f"{model}_cs_plot_ens"], f"{model}_ensmean_plot_dates.json"),
        )

    def bokeh_plot_forecast_probability_precip(self, date, precip_thresholds=None, plot_width=700):
        """Generate precip exceedance-probability HTML maps for all lead times."""
        if precip_thresholds is None:
            precip_thresholds = [10, 20, 30]

        precip_cube, u850_cube, v850_cube, speed_cube = self._load_required_cubes(date)
        cs_prob, ces_prob = self.cold_surge_probabilities(u850_cube, v850_cube, speed_cube)

        lons = precip_cube.coord("longitude").points
        lats = precip_cube.coord("latitude").points
        height = int(plot_width / (((max(lons) - min(lons)) / (max(lats) - min(lats))) * 1.0))
        date_label = date.strftime("%Y%m%d")
        ntimes = len(precip_cube.coord("forecast_period").points)

        model = self.config_values["model"]
        html_dir = os.path.join(self.config_values[f"{model}_cs_plot_ens"], date_label)
        os.makedirs(html_dir, exist_ok=True)

        for threshold in precip_thresholds:
            precip_prob = precip_cube.collapsed(
                "realization",
                iris.analysis.PROPORTION,
                function=lambda values, thr=threshold: values >= thr,
            )

            for t in np.arange(ntimes):
                period = product_period(precip_cube, t, date)
                title = f"Ensemble probability of Precipitation [CS:{cs_prob[t]}%, CES:{ces_prob[t]}%]"
                subtitle = (
                    f"UTC: {period['valid_from_utc']} to {period['valid_to_utc']}"
                )

                plot = figure(height=height, width=plot_width, title=None, tools="pan,reset,save,box_zoom,wheel_zoom")
                plot = self.plot_image_map(
                    plot,
                    precip_prob[t],
                    palette=GnBu9,
                    palette_reverse=True,
                    low=0.1,
                    high=1.0,
                    cbar_title=f"Precipitation probability (p >= {threshold} mm/day)",
                )
                plot = self._add_map_outline(plot)
                plot.add_layout(Title(text=subtitle, text_font_style="italic"), "above")
                plot.add_layout(Title(text=title, text_font_size="12pt"), "above")

                out_html = os.path.join(
                    html_dir, f"Cold_surge_ProbMaps_{date_label}_T{period['lead_hours']}h_Pr{threshold}.html"
                )
                output_file(out_html)
                save(plot)
                logger.info("Plotted %s", out_html)

        if self.config.get("rebuild", self.context.get_config("rebuild", False)):
            remove_obsolete_daily_plots(html_dir, date, precip_cube, "Cold_surge_ProbMaps")
        self.write_dates_json(
            date,
            os.path.join(self.config_values[f"{model}_cs_plot_ens"], f"{model}_ProbMaps_plot_dates.json"),
        )

    def export_forecast_probability_precip_json(self, date, precip_thresholds=None):
        """
        Export precip exceedance probability grids to JSON for JS dashboards (e.g. MapGL overlays).

        Output structure:
        {
          "model": "...",
          "forecast_start": "YYYYMMDD",
          "longitude": [...],
          "latitude": [...],
          "products": [
            {
              "threshold_mm_day": 10,
              "lead_hours": 24,
              "valid_to": "YYYYMMDD",
              "cs_prob_percent": 12.3,
              "ces_prob_percent": 4.5,
              "grid_shape": [nlat, nlon],
              "probability_flat": [ ... ]   # row-major flatten of [lat, lon], values in [0,1]
            },
            ...
          ]
        }
        """
        if precip_thresholds is None:
            precip_thresholds = [10, 20, 30]

        precip_cube, u850_cube, v850_cube, speed_cube = self._load_required_cubes(date)
        cs_prob, ces_prob = self.cold_surge_probabilities(u850_cube, v850_cube, speed_cube)

        lons = precip_cube.coord("longitude").points
        lats = precip_cube.coord("latitude").points
        ntimes = len(precip_cube.coord("forecast_period").points)

        model = self.config_values["model"]
        out_dir = os.path.join(self.config_values[f"{model}_cs_plot_prob"], date.strftime("%Y%m%d"))
        os.makedirs(out_dir, exist_ok=True)

        payload = {
            "model": model,
            "forecast_start": date.strftime("%Y%m%d"),
            "precipitation_units": "mm/day",
            "daily_window": "00-00 UTC",
            "longitude": [float(x) for x in lons],
            "latitude": [float(y) for y in lats],
            "products": [],
        }

        for threshold in precip_thresholds:
            precip_prob = precip_cube.collapsed(
                "realization",
                iris.analysis.PROPORTION,
                function=lambda values, thr=threshold: values >= thr,
            )

            for t in range(ntimes):
                grid = np.ma.asarray(precip_prob[t].data, dtype=float)

                payload["products"].append(
                    {
                        "threshold_mm_day": float(threshold),
                        **product_period(precip_cube, t, date),
                        "cs_prob_percent": float(cs_prob[t]),
                        "ces_prob_percent": float(ces_prob[t]),
                        "grid_shape": [int(grid.shape[0]), int(grid.shape[1])],
                        "probability_flat": json_grid(grid),
                    }
                )

        out_json = os.path.join(
            out_dir, f"Cold_surge_ProbMaps_{date.strftime('%Y%m%d')}.json"
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        logger.info("Exported probability overlay JSON: %s", out_json)

    def export_forecast_ensemble_mean_json(self, date):
        """
        Export ensemble-mean precip and 850 hPa wind grids to JSON for JS dashboards.

        Output structure::

            {
              "model": "...",
              "forecast_start": "YYYYMMDD",
              "variable": "precipitation_amount",
              "longitude": [...],
              "latitude": [...],
              "wind_longitude": [...],
              "wind_latitude": [...],
              "products": [
                {
                  "lead_hours": 0,
                  "valid_to": "YYYYMMDD",
                  "cs_prob_percent": 12.3,
                  "ces_prob_percent": 4.5,
                  "grid_shape": [nlat, nlon],
                  "precip_mean_flat": [...],   # row-major [lat, lon], mm/day
                  "u850_mean_flat": [...],     # row-major [lat, lon], m/s
                  "v850_mean_flat": [...],     # row-major [lat, lon], m/s
                },
                ...
              ]
            }
        """
        precip_cube, u850_cube, v850_cube, speed_cube = self._load_required_cubes(date)
        cs_prob, ces_prob = self.cold_surge_probabilities(u850_cube, v850_cube, speed_cube)

        precip_mean = precip_cube.collapsed("realization", iris.analysis.MEAN)
        u850_mean = u850_cube.collapsed("realization", iris.analysis.MEAN)
        v850_mean = v850_cube.collapsed("realization", iris.analysis.MEAN)

        lons = precip_mean[0].coord("longitude").points
        lats = precip_mean[0].coord("latitude").points
        wind_lons = u850_mean[0].coord("longitude").points
        wind_lats = u850_mean[0].coord("latitude").points
        ntimes = len(precip_mean.coord("forecast_period").points)

        model = self.config_values["model"]
        out_dir = os.path.join(
            self.config_values[f"{model}_cs_json_ensmean"], date.strftime("%Y%m%d")
        )
        os.makedirs(out_dir, exist_ok=True)

        payload = {
            "model": model,
            "forecast_start": date.strftime("%Y%m%d"),
            "variable": "precipitation_amount",
            "precipitation_units": "mm/day",
            "daily_window": "00-00 UTC",
            "longitude": [float(x) for x in lons],
            "latitude": [float(y) for y in lats],
            "wind_longitude": [float(x) for x in wind_lons],
            "wind_latitude": [float(y) for y in wind_lats],
            "products": [],
        }

        for t in range(ntimes):
            precip_grid = np.ma.asarray(precip_mean[t].data, dtype=float)
            u850_grid = np.ma.asarray(u850_mean[t].data, dtype=float)
            v850_grid = np.ma.asarray(v850_mean[t].data, dtype=float)

            payload["products"].append({
                **product_period(precip_cube, t, date),
                "cs_prob_percent": float(cs_prob[t]),
                "ces_prob_percent": float(ces_prob[t]),
                "grid_shape": [int(precip_grid.shape[0]), int(precip_grid.shape[1])],
                "precip_mean_flat": json_grid(precip_grid, 3),
                "u850_mean_flat": json_grid(u850_grid, 3),
                "v850_mean_flat": json_grid(v850_grid, 3),
            })

        out_json = os.path.join(out_dir, f"Cold_surge_EnsMean_{date.strftime('%Y%m%d')}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        logger.info("Exported ensemble-mean JSON: %s", out_json)

