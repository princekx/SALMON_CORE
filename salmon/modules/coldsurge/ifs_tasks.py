import os
import logging
import datetime
import sys
import re
import numpy as np
import iris
import iris.coord_categorisation 
import json
from bokeh.plotting import figure, save, output_file
from bokeh.models import (
    ColumnDataSource,
    HoverTool,
    Title,
    Range1d,
    LinearColorMapper,
    ColorBar,
    GeoJSONDataSource,
)
from bokeh.palettes import GnBu9, RdPu9, TolRainbow12
from salmon.core.task import Task
from salmon.utils.config import load_global_config
from salmon.utils.precipitation import (
    UTC_HOURS, daily_precipitation, daily_wind, forecast_day_ends, product_period,
    validate_daily_products, json_grid,
    grib_precipitation_tolerance,
    remove_obsolete_daily_plots,
)
from salmon.utils.bokeh_utils import Vector
import warnings

warnings.simplefilter("ignore")

logger = logging.getLogger(__name__)

_IFS_CYCLE_RE = re.compile(r"^(\d{8})\.eg(00|12)\.(grib|grb2)$")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "..", "utils"))

_DEFAULT_MAP_JSON = os.path.normpath(
    os.path.join(_UTILS_DIR, "map_data", "custom.geo.json")
)

FC_TIMES = tuple(np.arange(0, 174, 24))
DISPLAY_LAT_BOUNDS = (-10, 25)
DISPLAY_LON_BOUNDS = (90, 135)

# IFS ENS: 51 members (000–050); control member is 000.
IFS_N_MEMBERS = 51


def _tag_ensemble_member(cube, field, filename):
    """iris ignores the GRIB1 perturbation number and the messages are unordered,
    so label each field with its member to stop iris mixing members across time."""
    number = getattr(field, "number", None)
    if number is None or cube.coords("realization"):
        return
    cube.add_aux_coord(iris.coords.DimCoord(
        np.int32(number), standard_name="realization", units="1",
    ))


VAR_SPECS = {
    "precip": {"iris_var": "UNKNOWN LOCAL PARAM 228.128"},
    "u850": {"iris_var": "x_wind", "pressure": 850},
    "v850": {"iris_var": "y_wind", "pressure": 850},
}


class RetrieveIFSColdSurgeData(Task):
    """
    Stage IFS GRIB cycle files for Cold Surge processing.

    Notes
    -----
        - Looks for raw IFS cycle files in ``<ifs.raw>`` (or ``<ifs.raw>/<YYYYMMDD>``).
        - Expected filename pattern: ``YYYYMMDD.egHH.grib`` (or ``.grb2``).
        - Uses two cycles to build one synthetic member directory ``000``:
            previous-day ``eg12`` and same-day ``eg00``.
    - Creates symlinks into the SALMON processed directory tree so that
      ``ComputeIFSColdSurgeIndices`` can locate them with the standard path
      convention.
        - Downstream compute averages available staged cycles into a single
            realization (member ``000``).
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        self._init_config_values()
        success = self.stage_ifs_data(date=date)
        if success:
            logger.info("IFS Cold Surge data staging complete.")
        else:
            logger.warning("IFS Cold Surge data staging completed with errors.")

    def _init_config_values(self):
        """Load and cache retrieval paths/config used by helper methods."""
        if hasattr(self, "config_values"):
            return

        ifs = load_global_config().get("ifs", {})
        self.config_values = {
            "ifs_raw_dir": ifs.get("raw", "/data/scratch/ppdev/ecmwf-ens-realtime/"),
            "ifs_processed_dir": ifs.get("processed", "/tmp/salmon_processed/ifs"),
        }
        logger.debug("IFS config values: %s", self.config_values)

    def _find_stream_file(self, raw_root, date_str, suffix, cycle_hour=12):
        """Locate a stream file like YYYYMMDDT{cycle_hour}00Z-<suffix>.grib/.grb2.
        
        Parameters
        ----------
        cycle_hour : int
            Forecast cycle hour (0 or 12). Default 12.
        """
        search_dirs = [raw_root]
        for search_dir in search_dirs:
            if not os.path.isdir(search_dir):
                continue
            for ext in (".grib", ".grb2"):
                candidate = os.path.join(search_dir, f"{date_str}T{cycle_hour:02d}00Z-{suffix}{ext}")
                if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
                    return candidate
        return None

    def stage_ifs_data(self, date):
        """
        Create symlinks from the raw IFS source tree into the SALMON processed
        directory tree so that ``ComputeIFSColdSurgeIndices`` can load them.

        Stages three ECMWF ENS stream files as synthetic member directory 000.
        
        Strategy:
        - Try to load previous-day 00Z data (which provides T+24-T+48 coverage)
        - If not available, fall back to current-day 12Z data (starting at T+48)
        
        Files staged:
        - YYYYMMDDT1200Z-tp.grib (or YYYYMMDDT0000Z from previous day)
        - YYYYMMDDT1200Z-u.grib (or YYYYMMDDT0000Z from previous day)
        - YYYYMMDDT1200Z-v.grib (or YYYYMMDDT0000Z from previous day)

        Returns
        -------
        bool
            True if at least one file was linked, else False.
        """
        raw_root = self.config_values["ifs_raw_dir"]
        processed_base = self.config_values["ifs_processed_dir"]

        if not os.path.isdir(raw_root):
            logger.error("IFS raw source directory not found: %s", raw_root)
            return False

        linked = 0
        errors = 0
        date_str = date.strftime("%Y%m%d")
        file_specs = [
            ("tp", "ifs_tp"),
            ("u", "ifs_u"),
            ("v", "ifs_v"),
        ]
        member_dir = "000"
        dest_dir = os.path.join(
            processed_base, "coldsurge", date_str, member_dir
        )
        os.makedirs(dest_dir, exist_ok=True)

        # Try to get T+24 data: previous-day 00Z provides T+24-T+48 (covers calendar UTC day)
        # Fall back to current-day 12Z if previous-day 00Z unavailable
        previous_date = (date - datetime.timedelta(days=1)).strftime("%Y%m%d")
        source_cycles = [(previous_date, 0, "previous-day 00Z (for T+24)"), (date_str, 12, "current-day 12Z")]
        
        chosen = []
        for source_date_str, cycle_hour, description in source_cycles:
            cycle_chosen = []
            for suffix, dest_stem in file_specs:
                src = self._find_stream_file(raw_root, source_date_str, suffix, cycle_hour=cycle_hour)
                if src is None:
                    logger.debug(
                        "IFS stream file not found: %sT%02d00Z-%s.grib (tried %s)",
                        source_date_str, cycle_hour, suffix, description,
                    )
                    break  # Try next cycle if any file is missing
                cycle_chosen.append((suffix, dest_stem, src))
            
            # If we found all files for this cycle, use them and stop trying other cycles
            if len(cycle_chosen) == len(file_specs):
                logger.info("IFS using %s data for 2026-12-11 cold surge", description)
                for suffix, dest_stem, src in cycle_chosen:
                    chosen.append(os.path.basename(src))
                    ext = os.path.splitext(src)[1]
                    dest = os.path.join(dest_dir, f"{dest_stem}{ext}")
                    try:
                        if os.path.islink(dest) or os.path.exists(dest):
                            os.remove(dest)
                        os.symlink(src, dest)
                        logger.debug("Linked %s -> %s", src, dest)
                        linked += 1
                    except Exception as exc:
                        logger.error("Failed to link %s: %s", src, exc)
                        errors += 1
                break  # Use this cycle; don't try others

        if chosen:
            logger.info(
                "IFS selected stream files for %s member 000: %s",
                date_str,
                ", ".join(chosen),
            )

        logger.info(
            "IFS staging complete for %s: %d files linked, %d errors",
            date.strftime("%Y%m%d"),
            linked,
            errors,
        )
        return linked > 0


class ComputeIFSColdSurgeIndices(Task):
    """
    Compute Cold Surge indices from staged IFS files.

    Outputs
    -------
    NetCDF files (one per variable) containing all available members:
      - precip
      - u850
      - v850

    Notes
    -----
    - Expects staged input files under:
        ``<ifs.processed>/coldsurge/<YYYYMMDD>/000/ifs_{tp,u,v}.<ext>``
    - Each file contains all 51 members and 6-hourly time steps.
    """

    def run(self):
        """Task entrypoint."""
        date = self.context.date
        self._init_config_values()
        self.process_forecast_data(date=date)

    def _init_config_values(self):
        """Load and cache model paths used by this task."""
        if hasattr(self, "config_values"):
            return

        ifs = load_global_config().get("ifs", {})
        processed_base = ifs.get("processed", "/tmp/salmon_processed/ifs")
        cs_processed_dir = os.path.join(processed_base, "coldsurge")

        self.config_values = {
            "ifs_processed_dir": processed_base,
            "cs_processed_dir": cs_processed_dir,
            "obsgrid_file": self.config.get(
                "obsgrid_file",
                os.path.join(os.getcwd(), "data", "obsgrid_145x73.nc"),
            ),
        }
        os.makedirs(cs_processed_dir, exist_ok=True)

    def _find_staged_stream_file(self, base_dir, member, stem):
        """Locate a staged stream file (ifs_tp / ifs_u / ifs_v) by member."""
        for ext in (".grib", ".grb2", ".nc"):
            candidate = os.path.join(base_dir, member, f"{stem}{ext}")
            if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
                return candidate
        return None

    def _select_stream_files(self, staged_root, member):
        """Return available staged stream files for one member."""
        stream_files = {
            "tp": self._find_staged_stream_file(staged_root, member, "ifs_tp"),
            "u": self._find_staged_stream_file(staged_root, member, "ifs_u"),
            "v": self._find_staged_stream_file(staged_root, member, "ifs_v"),
        }
        return {k: v for k, v in stream_files.items() if v is not None}

    def _member_from_cube(self, cube, fallback_index=0):
        """Extract ensemble member number from a cube's coords/attributes."""
        if cube.coords("realization"):
            try:
                return int(np.asarray(cube.coord("realization").points).ravel()[0])
            except Exception:
                pass

        attr_keys = (
            "GRIB_perturbationNumber",
            "perturbationNumber",
            "GRIB_number",
            "number",
            "ensemble_member",
        )
        for key in attr_keys:
            if key in cube.attributes:
                try:
                    return int(cube.attributes[key])
                except Exception:
                    continue

        return int(fallback_index)

    def _ensure_realization_coord(self, cube, member_num):
        """Attach/replace scalar realization coord on a cube."""
        if cube.coords("realization"):
            if cube.coord_dims("realization"):
                return cube
            try:
                cube.remove_coord("realization")
            except Exception:
                pass
        cube.add_aux_coord(
            iris.coords.AuxCoord(
                int(member_num),
                standard_name="realization",
                var_name="realization",
            )
        )
        return cube

    def _as_cube(self, obj, varname, source_file):
        """Normalise iris.load outputs (Cube/CubeList) into one cube preserving ensemble members."""
        if isinstance(obj, iris.cube.Cube):
            member = self._member_from_cube(obj, fallback_index=0)
            return self._ensure_realization_coord(obj, member)

        if isinstance(obj, iris.cube.CubeList):
            if len(obj) == 0:
                logger.warning("Empty CubeList for %s from %s", varname, source_file)
                return None

            prepared = iris.cube.CubeList()
            for i, cube in enumerate(obj):
                member = self._member_from_cube(cube, fallback_index=i)
                prepared.append(self._ensure_realization_coord(cube, member))

            iris.util.equalise_attributes(prepared)
            try:
                return prepared.merge_cube()
            except Exception as exc:
                logger.warning(
                    "Could not merge CubeList for %s from %s (%s). Trying concatenate.",
                    varname,
                    source_file,
                    exc,
                )
                try:
                    return prepared.concatenate_cube()
                except Exception as exc2:
                    logger.warning(
                        "Could not concatenate CubeList for %s from %s (%s).",
                        varname,
                        source_file,
                        exc2,
                    )
                    raise ValueError(f"Cannot preserve all {varname} members from {source_file}") from exc2

        logger.warning(
            "Unexpected object type for %s from %s: %s",
            varname,
            source_file,
            type(obj),
        )
        return None

    def _build_cube_from_stream(self, stream_files, varname, spec):
        """Read one variable from staged stream files and return one cube with all members."""
        if varname == "precip":
            src = stream_files.get("tp")
            if src is None:
                return None
            try:
                loaded = iris.load(src, spec["iris_var"], callback=_tag_ensemble_member)
            except Exception:
                loaded = iris.load(src, "precipitation_amount", callback=_tag_ensemble_member)
            if not loaded:
                loaded = iris.load(src, iris.Constraint(cube_func=lambda cube: cube.name() in (
                    "precipitation_amount", "lwe_thickness_of_precipitation_amount", "total_precipitation",
                )))
            cube = self._as_cube(loaded, varname, src)
            if cube is not None and cube.units.is_unknown():
                parameter = str(cube.attributes.get("GRIB_PARAM", ""))
                if parameter != "GRIB1:t128c098n228":
                    raise ValueError(f"Cannot determine precipitation units for {parameter}")
                cube.units = "m"
                cube.attributes["native_units_source"] = "ECMWF GRIB1 table 128 centre 98 parameter 228: metres"
            if cube is not None and src.endswith((".grib", ".grb2")):
                cube.attributes["precipitation_roundoff_tolerance_mm"] = grib_precipitation_tolerance(src, cube.units)
            return cube

        if varname == "u850":
            src = stream_files.get("u")
            loaded = iris.load(src, spec["iris_var"], callback=_tag_ensemble_member)
            loaded = loaded.extract(iris.Constraint(pressure=spec.get("pressure")))
            return self._as_cube(loaded, varname, src)
        
        elif varname == "v850":
            src = stream_files.get("v")
            loaded = iris.load(src, spec["iris_var"], callback=_tag_ensemble_member)
            loaded = loaded.extract(iris.Constraint(pressure=spec.get("pressure")))
            return self._as_cube(loaded, varname, src)
        else:
            src = None

        if src is None:
            return None

    def _aggregate_to_daily(self, cube, varname):
        """Produce complete UTC days; staged IFS tp is cumulative in metres.
        
        Handles both 00Z and 12Z initialization:
        - 00Z init (previous-day): T+24 to T+48 covers calendar UTC day, labeled as T+24, T+48, ...
        - 12Z init (current-day): T+48 to T+72 covers calendar UTC day, labeled as T+48, T+72, ...
        """
        if not cube.coords("forecast_reference_time"):
            time = cube.coord("time")
            period = cube.coord("forecast_period")
            references = time.units.convert(time.points, UTC_HOURS) - period.units.convert(period.points, "hours")
            if not np.allclose(references, references[0], rtol=0, atol=1e-6):
                raise ValueError("IFS stream contains inconsistent forecast reference times")
            cube.add_aux_coord(iris.coords.AuxCoord(
                float(references[0]), standard_name="forecast_reference_time", units=UTC_HOURS,
            ))
        
        # Determine forecast initialization hour to adjust day boundaries
        init_ref = cube.coord("forecast_reference_time").points[0]
        init_hour = init_ref % 24  # 0 for 00Z, 12 for 12Z
        
        # For 00Z init (previous-day data), first boundary is at T+24 (midnight same day)
        # For 12Z init (current-day data), first boundary is at T+48 (midnight next-next day)
        # forecast_day_ends() returns [48, 72, 96, ...] from recipe midnight
        # For 00Z data to work with this convention, we need to generate [24, 48, 72, ...]
        
        if init_hour == 0:
            # Previous-day 00Z: generate boundaries at T+24, T+48, T+72, etc.
            midnight_recipe = datetime.datetime(self.context.date.year, self.context.date.month, self.context.date.day, 0, 0, 0)
            midnight_recipe_ref = UTC_HOURS.date2num(midnight_recipe)
            ends = midnight_recipe_ref + np.arange(24, 7 * 24 + 1, 24)
            logger.info("IFS 00Z init: using daily boundaries starting at T+24")
        else:
            # Current-day 12Z: use standard boundaries starting at T+48
            ends = forecast_day_ends(self.context.date)
            logger.info("IFS 12Z init: using daily boundaries starting at T+48")
        
        if varname == "precip":
            return daily_precipitation(
                cube, self.config.get("precipitation_input_kind", "cumulative"), ends,
                roundoff_tolerance_mm=cube.attributes.get("precipitation_roundoff_tolerance_mm", 1e-4),
            )
        return daily_wind(cube, ends)

    def load_base_cube(self):   
        """Load observational target grid used for optional regridding."""
        base_cube = iris.load_cube(self.config_values["obsgrid_file"])
        for coord_name, units in (
            ("latitude", "degrees_north"),
            ("longitude", "degrees_east"),
        ):
            base_cube.coord(coord_name).units = units
            base_cube.coord(coord_name).coord_system = None
        return base_cube

    def regrid2obs(self, cube):
        """Regrid cube to the observational grid using linear interpolation."""
        base_cube = self.load_base_cube()
        for coord_name, units in (
            ("latitude", "degrees_north"),
            ("longitude", "degrees_east"),
        ):
            coord = cube.coord(coord_name)
            coord.units = units
            coord.coord_system = None
            if coord.bounds is None:
                coord.guess_bounds()
        return cube.regrid(base_cube, iris.analysis.Linear())

    def process_forecast_data(self, date):
        """
        Build and save all-member Cold Surge NetCDF files for precip, u850, v850.
        """
        date_str = date.strftime("%Y%m%d")
        staged_root = os.path.join(self.config_values["cs_processed_dir"], date_str)
        logger.info("Staged IFS root: %s", staged_root)

        out_root = self.config_values["cs_processed_dir"]
        regrid_to_obs = bool(self.config.get("regrid_to_obs", False))

        logger.info("Computing IFS Cold Surge indices for %s", date_str)

        available_members = ["000"] if os.path.isdir(
            os.path.join(staged_root, "000")
        ) else []
        if not available_members:
            logger.error("No staged IFS synthetic member found in %s", staged_root)
            return
        
        for varname, spec in VAR_SPECS.items():

            out_dir = os.path.join(out_root, varname)
            os.makedirs(out_dir, exist_ok=True)

            out_file = os.path.join(
                out_dir,
                f"{varname}_ColdSurge_24h_allMember_{date_str}.nc",
            )
            if os.path.exists(out_file) and not self.config.get("rebuild", self.context.get_config("rebuild", False)):
                logger.info("%s already exists. Skipping.", out_file)
                continue

            mem = "000"
            stream_files = self._select_stream_files(staged_root, mem)
            if not stream_files:
                logger.error(
                    "No staged stream files found for %s under %s",
                    varname,
                    staged_root,
                )
                continue

            logger.info(
                "Processing var %s from stream files: %s",
                varname,
                sorted(stream_files.keys()),
            )
            cube = self._build_cube_from_stream(stream_files, varname, spec)
            if cube is None:
                logger.error("No cube produced for %s on %s", varname, date_str)
                continue

            # Aggregate 6-hourly steps to daily values

            cube = cube.intersection(latitude=(-10, 25), longitude=(85, 145))
            cube = self._aggregate_to_daily(cube, varname)
            logger.info("Aggregated %s to %d daily steps for %s", varname, cube.shape[cube.coord_dims(cube.coord("forecast_period"))[0]], date_str)

            if regrid_to_obs:
                cube = self.regrid2obs(cube)

            iris.save(cube, out_file, netcdf_format="NETCDF4_CLASSIC")
            logger.info("Saved IFS merged members to %s", out_file)


class DisplayIFSColdSurgeMaps(Task):
    """
    Create Bokeh map products from processed IFS Cold Surge NetCDF files.

    Products
    --------
    - Ensemble-mean precip + 850 hPa wind vectors (HTML)
    - Ensemble probability precip maps for configured thresholds (HTML)
    - JSON exports for JS dashboards (prob maps + ensemble mean)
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

        ifs = load_global_config().get("ifs", {})
        processed_base = ifs.get("processed", "/tmp/salmon_processed/ifs")
        plot_root = ifs.get("plots", processed_base)
        cs_processed_dir = os.path.join(processed_base, "coldsurge")
        cs_plot_ens_dir = os.path.join(plot_root, "coldsurge", "plot_ens")

        self.config_values = {
            "ifs_cs_processed_dir": cs_processed_dir,
            "ifs_cs_plot_ens": cs_plot_ens_dir,
            "ifs_cs_plot_prob": os.path.join(cs_plot_ens_dir, "prob"),
            "ifs_cs_json_ensmean": os.path.join(cs_plot_ens_dir, "json_ensmean"),
            "map_outline_json_file": self.config.get(
                "map_outline_json_file",
                os.path.normpath(_DEFAULT_MAP_JSON),
            ),
        }
        os.makedirs(cs_plot_ens_dir, exist_ok=True)
        self.xSkip, self.ySkip = 2, 2

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def get_file_name(self, date, varname):
        """Return processed NetCDF path for variable/date."""
        root = self.config_values["ifs_cs_processed_dir"]
        return os.path.join(
            root, varname, f"{varname}_ColdSurge_24h_allMember_{date:%Y%m%d}.nc"
        )

    def _load_required_cubes(self, date):
        """Load precip/u850/v850 cubes and compute wind speed."""
        precip_cube = iris.load_cube(self.get_file_name(date, "precip"))
        u850_cube = iris.load_cube(self.get_file_name(date, "u850"))
        v850_cube = iris.load_cube(self.get_file_name(date, "v850"))
        validate_daily_products(precip_cube, u850_cube, v850_cube)
        precip_cube = precip_cube.intersection(
            latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS
        )
        u850_cube = u850_cube.intersection(
            latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS
        )
        v850_cube = v850_cube.intersection(
            latitude=DISPLAY_LAT_BOUNDS, longitude=DISPLAY_LON_BOUNDS
        )

        logger.debug("Max precip (native units): %.3f", float(np.nanmax(np.asarray(precip_cube.data))))

        speed_cube = (u850_cube ** 2 + v850_cube ** 2) ** 0.5
        return precip_cube, u850_cube, v850_cube, speed_cube

    def extract_and_collapse(self, cube, box):
        """Area-mean over [lon0, lon1, lat0, lat1]."""
        sub = cube.intersection(latitude=(box[2], box[3]), longitude=(box[0], box[1]))
        return sub.collapsed(("latitude", "longitude"), iris.analysis.MEAN)

    def cold_surge_probabilities(self, u850_cube, v850_cube, speed_cube):
        """Compute CS and CES ensemble probabilities (%) by lead time."""
        chang_box = [107, 115, 5, 10]
        hattori_box = [105, 115, -5, 5]
        chang_threshold = 9.0
        hattori_threshold = -2.0

        u850_ba = self.extract_and_collapse(u850_cube, chang_box)
        v850_ba = self.extract_and_collapse(v850_cube, chang_box)
        speed_ba = self.extract_and_collapse(speed_cube, chang_box)
        v850_hattori = self.extract_and_collapse(v850_cube, hattori_box)

        mask_cs = (
            (u850_ba.data < 0.0)
            & (v850_ba.data < 0.0)
            & (speed_ba.data >= chang_threshold)
        )
        mask_ces = mask_cs & (v850_hattori.data <= hattori_threshold)

        # Support both shapes:
        # - ensemble case: (realization, lead_time)
        # - single-member case: (lead_time,)
        mask_cs = np.asarray(mask_cs)
        mask_ces = np.asarray(mask_ces)
        if mask_cs.ndim == 1:
            mask_cs = mask_cs[np.newaxis, :]
        if mask_ces.ndim == 1:
            mask_ces = mask_ces[np.newaxis, :]

        cs_prob_vals = 100.0 * np.sum(mask_cs, axis=0) / float(mask_cs.shape[0])
        ces_prob_vals = 100.0 * np.sum(mask_ces, axis=0) / float(mask_ces.shape[0])
        cs_prob = [round(float(p), 1) for p in np.asarray(cs_prob_vals).ravel()]
        ces_prob = [round(float(p), 1) for p in np.asarray(ces_prob_vals).ravel()]
        return cs_prob, ces_prob

    def write_dates_json(self, date, json_file):
        """Append YYYYMMDD to a JSON date list (unique + sorted)."""
        new_date = date.strftime("%Y%m%d")
        if not os.path.exists(json_file):
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump([new_date], f, indent=2)
            return
        with open(json_file, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if new_date not in existing:
            existing.append(new_date)
            existing.sort()
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

    def _add_map_outline(self, plot):
        """Overlay coast/country outline from GeoJSON, if present."""
        outline = self.config_values["map_outline_json_file"]
        if not os.path.exists(outline):
            logger.warning("Map outline not found: %s", outline)
            return plot
        with open(outline, "r", encoding="utf-8") as f:
            countries = GeoJSONDataSource(geojson=f.read())
        plot.patches(
            "xs",
            "ys",
            color=None,
            line_color="black",
            fill_color=None,
            fill_alpha=0.2,
            source=countries,
            alpha=0.5,
        )
        return plot

    def plot_image_map(self, plot, cube, **kwargs):
        """Draw gridded data as image and attach a colorbar."""
        palette = kwargs.get("palette", GnBu9)
        if kwargs.get("palette_reverse", False):
            palette = palette[::-1]

        lons = cube.coord("longitude").points
        lats = cube.coord("latitude").points
        color_mapper = LinearColorMapper(
            palette=palette,
            low=kwargs.get("low", 0.0),
            high=kwargs.get("high", 1.0),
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
            x="lon", y="lat", size=8,
            alpha=0.0, line_alpha=0.0, fill_alpha=0.0,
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
        plot.patches(
            xs="xs", ys="ys",
            fill_color="colors", line_color="colors",
            alpha=0.5, source=source,
        )
        return plot

    # ------------------------------------------------------------------
    # Plot methods
    # ------------------------------------------------------------------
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

        html_root = self.config_values["ifs_cs_plot_ens"]
        html_dir = os.path.join(html_root, date_label)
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
            os.path.join(html_root, "ifs_ensmean_plot_dates.json"),
        )

    def bokeh_plot_forecast_probability_precip(
        self, date, precip_thresholds=None, plot_width=700
    ):
        """Generate precip exceedance-probability HTML maps for all lead times."""
        if precip_thresholds is None:
            precip_thresholds = [10, 20, 30]

        precip_cube, u850_cube, v850_cube, speed_cube = self._load_required_cubes(date)
        cs_prob, ces_prob = self.cold_surge_probabilities(u850_cube, v850_cube, speed_cube)

        lons = precip_cube.coord("longitude").points
        lats = precip_cube.coord("latitude").points
        height = int(
            plot_width / (((max(lons) - min(lons)) / (max(lats) - min(lats))) * 1.0)
        )
        date_label = date.strftime("%Y%m%d")
        ntimes = len(precip_cube.coord("forecast_period").points)

        html_dir = os.path.join(self.config_values["ifs_cs_plot_ens"], date_label)
        os.makedirs(html_dir, exist_ok=True)

        for threshold in precip_thresholds:
            precip_prob = precip_cube.collapsed(
                "realization",
                iris.analysis.PROPORTION,
                function=lambda values, thr=threshold: values >= thr,
            )
            for t in np.arange(ntimes):
                period = product_period(precip_cube, t, date)
                title = (
                    f"IFS Ensemble probability of Precipitation "
                    f"[CS:{cs_prob[t]}%, CES:{ces_prob[t]}%]"
                )
                subtitle = (
                    f"UTC: {period['valid_from_utc']} to {period['valid_to_utc']}"
                )
                plot = figure(
                    height=height, width=plot_width,
                    title=None,
                    tools="pan,reset,save,box_zoom,wheel_zoom",
                )
                plot = self.plot_image_map(
                    plot, precip_prob[t],
                    palette=GnBu9, palette_reverse=True,
                    low=0.1, high=1.0,
                    cbar_title=f"Precipitation probability (p >= {threshold} mm/day)",
                )
                plot = self._add_map_outline(plot)
                plot.add_layout(Title(text=subtitle, text_font_style="italic"), "above")
                plot.add_layout(Title(text=title, text_font_size="12pt"), "above")

                out_html = os.path.join(
                    html_dir,
                    f"Cold_surge_IFS_ProbMaps_{date_label}_T{period['lead_hours']}h_Pr{threshold}.html",
                )
                output_file(out_html)
                save(plot)
                logger.info("Plotted %s", out_html)

        if self.config.get("rebuild", self.context.get_config("rebuild", False)):
            remove_obsolete_daily_plots(html_dir, date, precip_cube, "Cold_surge_IFS_ProbMaps")
        self.write_dates_json(
            date,
            os.path.join(
                self.config_values["ifs_cs_plot_ens"], "ifs_ProbMaps_plot_dates.json"
            ),
        )

    def export_forecast_probability_precip_json(self, date, precip_thresholds=None):
        """
        Export precip exceedance probability grids to JSON for JS dashboards.

        Output structure
        ----------------
        {
          "model": "ifs",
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
              "probability_flat": [...]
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

        out_dir = os.path.join(
            self.config_values["ifs_cs_plot_prob"], date.strftime("%Y%m%d")
        )
        os.makedirs(out_dir, exist_ok=True)

        payload = {
            "model": "ifs",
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
            out_dir, f"Cold_surge_IFS_ProbMaps_{date.strftime('%Y%m%d')}.json"
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Exported IFS probability overlay JSON: %s", out_json)

    def export_forecast_ensemble_mean_json(self, date):
        """
        Export ensemble-mean precip and 850 hPa wind grids to JSON for JS dashboards.

        Output structure
        ----------------
        {
          "model": "ifs",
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
              "precip_mean_flat": [...],
              "u850_mean_flat": [...],
              "v850_mean_flat": [...]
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

        out_dir = os.path.join(
            self.config_values["ifs_cs_json_ensmean"], date.strftime("%Y%m%d")
        )
        os.makedirs(out_dir, exist_ok=True)

        payload = {
            "model": "ifs",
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
            payload["products"].append(
                {
                    **product_period(precip_cube, t, date),
                    "cs_prob_percent": float(cs_prob[t]),
                    "ces_prob_percent": float(ces_prob[t]),
                    "grid_shape": [
                        int(precip_grid.shape[0]),
                        int(precip_grid.shape[1]),
                    ],
                    "precip_mean_flat": json_grid(precip_grid, 3),
                    "u850_mean_flat": json_grid(u850_grid, 3),
                    "v850_mean_flat": json_grid(v850_grid, 3),
                }
            )

        out_json = os.path.join(
            out_dir, f"Cold_surge_IFS_EnsMean_{date.strftime('%Y%m%d')}.json"
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Exported IFS ensemble-mean JSON: %s", out_json)
