"""Archived native SALMON RMM task.

Retained for reproducibility; production recipes use the MJOcast method.
"""
import concurrent.futures
import logging
import os

import iris
import iris.analysis
import iris.coord_categorisation
import iris.cube
import numpy as np
import pandas as pd

from salmon.core.task import Task
from salmon.utils.config import load_global_config
from salmon.utils.cube import load_obs_grid, regrid_to_obs

logger = logging.getLogger(__name__)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


class NativeMJOIndices(Task):
    """Task to compute MJO (RMM) indices from combined data."""
    def __init__(self, context, config):
        super().__init__(context, config)
        self.num_prev_days = 201
        self.nanalysis2write = 40
        self.nforecasts = 7 # MOGREPS specific
        self.data_dir = os.path.join(os.path.dirname(__file__), 'data')
        self.obs_grid = load_obs_grid(_THIS_DIR)
        
    def run(self):
        date = self.context.date
        model = self.context.get_config('model', 'mogreps')
        parallel = self.config.get('parallel', True)
        global_config = self._global_config()
        analysis_config = global_config.get('analysis', {})
        model_config = global_config.get(model, {})
        
        analysis_processed_dir = analysis_config.get('processed', '/tmp/salmon_processed/analysis')
        if model == 'ifs':
            from salmon.utils.ifs_analysis import analysis_paths
            _, analysis_processed_dir = analysis_paths(model_config)
        model_processed_dir = model_config.get('processed', f'/tmp/salmon_processed/{model}')
        archive_base = model_config.get('archive', f'/tmp/salmon_archive/{model}')
        
        recipe_processed_dir = os.path.join(model_processed_dir, 'mjo')
        archive_dir = self._archive_dir(archive_base, date)
        
        if not os.path.exists(recipe_processed_dir):
            os.makedirs(recipe_processed_dir, exist_ok=True)
        if not os.path.exists(archive_dir):
            os.makedirs(archive_dir, exist_ok=True)

        logger.info(f"Computing MJO indices for {date} (Model: {model})...")
        
        ifs_fields = {}
        if model == 'ifs':
            from salmon.modules.mjo.ifs_data import load_ifs_mjo_fields
            bucket = model_config.get('bucket', model_config.get('raw'))
            ifs_fields = load_ifs_mjo_fields(bucket, date, self.config.get('cycle', '00'))
            if not ifs_fields:
                raise RuntimeError(f"No complete IFS members found in {bucket} for {date:%Y%m%d}")
            members = sorted(ifs_fields)
            logger.info("Loaded %d IFS members from %s", len(members), bucket)
        else:
            members = self._get_all_members(date)
        
        # Load analysis cubes once
        analysis_cubes = self._load_analysis_cubes(date, analysis_processed_dir)
        print(f"Loaded analysis cubes for variables: {list(analysis_cubes.keys())}")

        if parallel:
            max_workers = int(self.config.get('max_workers', os.environ.get('SLURM_CPUS_PER_TASK', 8)))
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(self._process_member, mem, date, model, model_config, 
                                           analysis_cubes, recipe_processed_dir, archive_dir,
                                           ifs_fields.get(mem))
                           for mem in members]
                for future in futures:
                    future.result()
        else:
            for mem in members:
                self._process_member(mem, date, model, model_config, analysis_cubes, recipe_processed_dir,
                                     archive_dir, ifs_fields.get(mem))
            
        logger.info(f"MJO indices computed and archived to {archive_dir}")

    def _global_config(self):
        return load_global_config()

    def _archive_dir(self, archive_base, date):
        return os.path.join(archive_base, 'mjo', 'rmms', date.strftime("%Y%m%d"))

    def _get_all_members(self, date):
        # Using 00Z and 12Z members for MOGREPS
        return [f"{m:03d}" for m in range(18)] # Simplified for now, can be expanded

    def _load_analysis_cubes(self, date, analysis_processed_dir):
        cubes = {}
        for var in ['olr', 'u850', 'u200']:
            path = os.path.join(analysis_processed_dir, 'mjo', var, f"{var}_mean_nrt_{date.strftime('%Y%m%d')}.nc")
            print(f"Loading analysis cube for {var} from {path}")
            cubes[var] = iris.load_cube(path)
        return cubes

    def _forecast_cube(self, varname, mem, date, model_config, ifs_member_fields):
        if ifs_member_fields is not None:
            return iris.cube.Cube(ifs_member_fields[varname])
        from salmon.utils.cube import read_olr_correctly, read_winds_correctly
        files = [
            os.path.join(model_config.get('raw', '/tmp/salmon_raw/mogreps'),
                         date.strftime("%Y%m%d"), mem, f"englaa_pd{lead:03d}.pp")
            for lead in range(24, 169, 24)
        ]
        if varname == 'olr':
            cube = read_olr_correctly(files)
        else:
            cube = read_winds_correctly(files, 'x_wind', pressure_level=int(varname[1:]))
        return regrid_to_obs(cube, self.obs_grid)

    def _process_member(self, mem, date, model, model_config, analysis_cubes, processed_dir, archive_dir,
                        ifs_member_fields=None):
        logger.info(f"Processing member {mem}...")
        
        # 1. Combine Analysis and Forecast per variable
        anom_120_filenames = {}
        has_cache = os.path.exists
        if ifs_member_fields is not None:
            from salmon.utils.ifs_analysis import is_ifs_analysis_cache
            has_cache = is_ifs_analysis_cache
        for varname in ['olr', 'u850', 'u200']:
            var_dir = os.path.join(processed_dir, 'mjo', varname)
            os.makedirs(var_dir, exist_ok=True)
            
            concated_file = os.path.join(var_dir, f"{varname}_concat_nrt_{date.strftime('%Y%m%d')}_{mem}.nc")
            sm120d_outfile = os.path.join(var_dir, f"{varname}_120dm_40sn_nrt_{date.strftime('%Y%m%d')}_{mem}.nc")
            anom_120_filenames[varname] = sm120d_outfile

            if not has_cache(sm120d_outfile):
                if not has_cache(concated_file):
                    fc_cube = self._forecast_cube(varname, mem, date, model_config, ifs_member_fields)
                    # Concatenate analysis and forecast cubes
                    cat_cube = self._concat_analysis_fcast(analysis_cubes[varname], fc_cube)
                    # Save concatenated cube for potential debugging/reuse
                    iris.save(cat_cube, concated_file, netcdf_format='NETCDF4_CLASSIC')
                else:
                    cat_cube = iris.load_cube(concated_file)

                # 2. Scientific Pre-processing
                harfile = os.path.join(self.data_dir, f"{varname}.nr.79to01.m+3har.nc")
                cube = self._remove3har(cat_cube, harfile)
                cube = cube.extract(self._region([0, -40, 360, 40]))
                cube = self._remRunMean(cube)
                
                # Subset to 40 days analysis + forecast
                cube = cube[-(self.nanalysis2write + self.nforecasts):]
                iris.save(cube, sm120d_outfile, netcdf_format="NETCDF3_CLASSIC")

        # 3. Compute RMMs
        rmm_file = os.path.join(archive_dir, f"createdPCs.15sn.{date.strftime('%Y%m%d')}.fcast.{mem}.txt")
        self._compute_rmms(anom_120_filenames, rmm_file)

    def _concat_analysis_fcast(self, analysis_cube, fcast_cube):
        # Adapted from production logic
        nfcast_days = fcast_cube.shape[0]
        time_coord = analysis_cube.coord('time')
        time_unit = time_coord.units
        ntime_analysis = analysis_cube.shape[0]
        ntime_total = ntime_analysis + nfcast_days

        # Infer the native daily step from analysis data and extend it across forecasts.
        if ntime_analysis > 1:
            time_step = float(np.median(np.diff(time_coord.points)))
        else:
            time_step = 24.0
        time_points = time_coord.points[0] + np.arange(ntime_total) * time_step
        
        cat_cube_list = iris.cube.CubeList([analysis_cube[0].copy() for _ in range(ntime_total)])
        for n, cube in enumerate(cat_cube_list):
            cube.coord('time').points = np.array([time_points[n]])
            if cube.coord('time').bounds is not None:
                half_step = 0.5 * time_step
                cube.coord('time').bounds = np.array([[time_points[n] - half_step, time_points[n] + half_step]])
        
        cat_cube = cat_cube_list.merge_cube()
        cat_cube.data = np.concatenate((analysis_cube.data, fcast_cube.data))
        return cat_cube

    def _remove3har(self, cube, harfile):
        mm = iris.load_cube(harfile, 'mm')
        aa = iris.load_cube(harfile, 'aa')
        bb = iris.load_cube(harfile, 'bb')

        time_coord_name = 'time' if cube.coords('time') else 'forecast_time'
        
        if 'julian_day' not in [c.name() for c in cube.coords()]:
            iris.coord_categorisation.add_day_of_year(cube, time_coord_name, name='julian_day')
            
        anom = cube.copy()
        for i, t in enumerate(cube.coord('julian_day').points):
            seasonal_cycle = (mm.data + 
                aa.data[0] * np.cos(2*np.pi*(t-1)/365.0) + bb.data[0] * np.sin(2*np.pi*(t-1)/365.0) +
                aa.data[1] * np.cos(2*np.pi*(t-1)*2/365.0) + bb.data[1] * np.sin(2*np.pi*(t-1)*2/365.0) +
                aa.data[2] * np.cos(2*np.pi*(t-1)*3/365.0) + bb.data[2] * np.sin(2*np.pi*(t-1)*3/365.0))
            anom.data[i] = cube.data[i] - seasonal_cycle
        return anom

    def _region(self, coords):
        return iris.Constraint(longitude=lambda c: coords[0] <= c <= coords[2],
                               latitude=lambda c: coords[1] <= c <= coords[3])

    def _remRunMean(self, cube, NN=120):
        ntime = cube.shape[0]
        runmean = cube.copy()
        for n in range(1, ntime):
            if n < NN:
                runmean.data[n] = np.mean(cube.data[:n+1], axis=0)
            else:
                runmean.data[n] = np.mean(cube.data[n-NN:n], axis=0)
        return cube - runmean

    def _compute_rmms(self, anom_120_filenames, rmm_file_name):
        eigenfile = os.path.join(self.data_dir, 'olr+u850+u200.anom-sst1-120dm.79-.15snAv.ASCII')
        
        with open(eigenfile, 'r') as f:
            lines = f.readlines()
        
        # Parse ASCII eigenfile (simplified based on production logic)
        header = list(map(int, lines[1].split()))
        nspace = header[3]
        num = header[4]
        nsp1, nsp2, nsp3 = header[6:9]
        
        eigval = np.array([float(x.strip()) for x in lines[13:13+nspace]])
        eigvec = np.array([float(x.strip()) for x in lines[446:446+nspace*num]])
        eigvec = np.transpose(eigvec.reshape(num, nspace), axes=(1, 0))
        norm = np.array([float(x.strip()) for x in lines[9087:9087+nspace]])
        databar = np.array([float(x.strip()) for x in lines[9520:9520+nspace]])

        # Load first cube for dimensions
        sample_cube = iris.load_cube(anom_120_filenames['olr'])
        sample_cube = sample_cube.extract(self._region([0, -15, 357.5, 15]))
        sample_cube = sample_cube.collapsed(['latitude'], iris.analysis.MEAN)
        ntime, mlon = sample_cube.shape
        
        cdata = np.zeros((ntime, 3 * mlon))
        for n, var in enumerate(['olr', 'u850', 'u200']):
            cube = iris.load_cube(anom_120_filenames[var])
            cube = cube.extract(self._region([0, -15, 357.5, 15]))
            cube = cube.collapsed(['latitude'], iris.analysis.MEAN)
            cdata[:, n*mlon:(n+1)*mlon] = cube.data
            
        rmm1s, rmm2s, phases, amps = [], [], [], []
        phi = np.array([202.5, 247.5, 292.5, 337.5, 22.5, 67.5, 112.5, 157.5])
        
        for t in range(ntime):
            datmat = (cdata[t, :] - databar) / norm
            pc = (np.dot(np.transpose(eigvec[0:nsp1, 0:2]), datmat[0:nsp1]) +
                  np.dot(np.transpose(eigvec[nsp1:nsp2, 0:2]), datmat[nsp1:nsp2]) +
                  np.dot(np.transpose(eigvec[nsp2:nsp3, 0:2]), datmat[nsp2:nsp3]))
            pc = pc / np.sqrt(eigval[0:2])
            
            ag = (360. / (2. * np.pi)) * np.arctan2(pc[1], pc[0])
            if ag < 0: ag += 360.
            if ag >= 360.: ag -= 360.
            
            pa = 0
            for ipa in range(8):
                phiminus, phiplus = phi[ipa] - 22.5, phi[ipa] + 22.5
                if phiminus < 0: phiminus += 360.
                if phiplus >= 360.: phiplus -= 360.
                
                if phiminus < phiplus:
                    if ag >= phiminus and ag < phiplus: pa = ipa + 1
                else:
                    if ag >= phiminus or ag < phiplus: pa = ipa + 1
            
            rmm1s.append(pc[0])
            rmm2s.append(pc[1])
            phases.append(pa)
            amps.append(np.sqrt(pc[0]**2 + pc[1]**2))

        # Save to CSV using pandas (same columns as the production RMM files)
        time = sample_cube.coord('time')
        dates = time.units.num2date(time.points)
        df = pd.DataFrame({
            'year': [d.year for d in dates],
            'month': [d.month for d in dates],
            'day': [d.day for d in dates],
            'rmm1': rmm1s, 'rmm2': rmm2s, 'phase': phases, 'amp': amps
        })
        df['label'] = ['analysis'] * (ntime - self.nforecasts) + ['forecast'] * self.nforecasts
        df.to_csv(rmm_file_name, index=False)
        logger.info(f"Saved RMMs to {rmm_file_name}")

