"""Build separate IFS analysis histories from local/Open Data T+0 forecasts."""
import datetime
import logging
import os
from pathlib import Path
import tempfile
import urllib.error

import cf_units
import eccodes
import iris
import iris.coords
import iris.cube
import numpy as np

from salmon.utils.ecmwf_open import AWS_BASE, AWS_CDN_BASE, BASE, fetch_step

logger = logging.getLogger(__name__)

TIME_UNITS = cf_units.Unit("hours since 1970-01-01 00:00:00", calendar="gregorian")
OPER = {"path": "ifs/0p25/oper", "stream": "oper", "suffix": "fc"}
LEVELS = (200, 850)
SOURCE = "IFS T+0 deterministic/control forecasts"


def analysis_paths(ifs_config):
    bucket = ifs_config.get("bucket", ifs_config.get("raw", "/tmp/salmon_raw/ifs"))
    return (
        ifs_config.get("analysis_raw", os.path.join(bucket, "analysis")),
        ifs_config.get("analysis_processed", os.path.join(
            ifs_config.get("processed", "/tmp/salmon_processed/ifs"), "analysis",
        )),
    )


def is_ifs_analysis_cache(path):
    return os.path.exists(path) and iris.load_cube(path).attributes.get("analysis_source") == SOURCE


def save_cube(cube, destination):
    """Publish a cache only after the NetCDF file has been completely written."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".nc", delete=False) as handle:
        temporary = handle.name
    try:
        iris.save(cube, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def history_cube(data, dates, lats, lons, name, units, pressure=False, bounds=None):
    time_coord = iris.coords.DimCoord(
        TIME_UNITS.date2num(dates), standard_name="time", units=TIME_UNITS,
        bounds=TIME_UNITS.date2num(bounds) if bounds is not None else None,
    )
    coords = [(time_coord, 0)]
    if pressure:
        coords.append((iris.coords.DimCoord(LEVELS, long_name="pressure", units="hPa"), 1))
    coords.extend([
        (iris.coords.DimCoord(lats, standard_name="latitude", units="degrees_north"), data.ndim - 2),
        (iris.coords.DimCoord(lons, standard_name="longitude", units="degrees_east"), data.ndim - 1),
    ])
    return iris.cube.Cube(
        data, long_name=name, units=units, dim_coords_and_dims=coords,
        attributes={"analysis_source": SOURCE},
    )


class IFSAnalysis:
    """Read unperturbed local fields first, then ECMWF and its AWS OPER replica.

    Never substitutes perturbed ensemble members or Met Office analyses.
    """

    def __init__(self, config, download=True):
        self.raw, self.processed = analysis_paths(config)
        self.sources = list(dict.fromkeys(
            str(config[key]) for key in ("bucket", "raw") if config.get(key)
        ))
        self.download = download

    def _read(self, path, date, param, step, levels, lats, lons):
        fields = {}
        with open(path, "rb") as handle:
            while True:
                gid = eccodes.codes_grib_new_from_file(handle)
                if gid is None:
                    break
                try:
                    short_name = eccodes.codes_get(gid, "shortName")
                    if short_name not in (("gh", "z") if param == "gh" else (param,)):
                        continue
                    if (eccodes.codes_get(gid, "dataDate") != int(date.strftime("%Y%m%d"))
                            or eccodes.codes_get(gid, "dataTime") != date.hour * 100
                            or eccodes.codes_get(gid, "endStep") != step
                            or eccodes.codes_get(gid, "dataType") not in ("fc", "cf", "an")):
                        continue
                    level = int(eccodes.codes_get(gid, "level")) if levels else 0
                    if levels and level not in levels:
                        continue
                    if param in ("tp", "ttr") and (
                        eccodes.codes_get(gid, "startStep") != 0
                        or eccodes.codes_get(gid, "stepType") != "accum"
                    ):
                        logger.warning(
                            "%s: skipping %s with interval %s-%s (%s); expected accumulation from T+0 to T+%s",
                            path, param, eccodes.codes_get(gid, "startStep"), step,
                            eccodes.codes_get(gid, "stepType"), step,
                        )
                        continue
                    if eccodes.codes_get(gid, "gridType") != "regular_ll":
                        raise ValueError(f"{path}: IFS analysis requires a regular latitude/longitude grid")
                    ni, nj = (int(eccodes.codes_get(gid, key)) for key in ("Ni", "Nj"))
                    if (eccodes.codes_get(gid, "jPointsAreConsecutive")
                            or eccodes.codes_get(gid, "alternativeRowScanning")):
                        raise ValueError(f"{path}: unsupported GRIB scanning order")
                    first_lat = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                    first_lon = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                    dy = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
                    dx = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
                    dy *= 1 if eccodes.codes_get(gid, "jScansPositively") else -1
                    dx *= -1 if eccodes.codes_get(gid, "iScansNegatively") else 1
                    rows = np.rint((np.asarray(lats) - first_lat) / dy).astype(int)
                    source_lons = (first_lon + np.arange(ni) * dx) % 360
                    columns = np.array([
                        np.argmin(np.abs((source_lons - lon + 180) % 360 - 180))
                        for lon in lons
                    ])
                    if (np.any(rows < 0) or np.any(rows >= nj)
                            or not np.allclose(first_lat + rows * dy, lats)
                            or not np.allclose((source_lons[columns] - lons + 180) % 360 - 180, 0)):
                        raise ValueError(f"{path}: target analysis grid does not coincide with source grid")
                    values = eccodes.codes_get_values(gid).reshape(nj, ni)[np.ix_(rows, columns)]
                    if (not np.all(np.isfinite(values))
                            or (eccodes.codes_get(gid, "bitmapPresent")
                                and np.any(values == eccodes.codes_get(gid, "missingValue")))):
                        raise ValueError(f"{path}: missing or non-finite IFS {param} values on analysis grid")
                    unit_text = eccodes.codes_get(gid, "units")
                    units = cf_units.Unit("m" if short_name == "gh" and unit_text == "gpm" else unit_text)
                    if short_name == "z":
                        values = units.convert(values, "m2 s-2") / 9.80665
                    elif param == "gh":
                        values = units.convert(values, "m")
                    elif param in ("u", "v"):
                        values = units.convert(values, "m s-1")
                    elif param == "tp":
                        if units.is_convertible("m"):
                            values = units.convert(values, "m") * 1000.0
                        else:
                            values = units.convert(values, "kg m-2")
                    else:
                        values = units.convert(values, "J m-2")
                    fields[level] = values.astype(np.float32)
                    if set(fields) == set(levels or (0,)):
                        return np.stack([fields[level] for level in levels]) if levels else fields[0]
                finally:
                    eccodes.codes_release(gid)
        return None

    def field(self, date, param, step, lats, lons, levels=None):
        stamp = f"{date:%Y%m%dT%H00Z}"
        cache = Path(self.raw) / f"{stamp}-{param}-T{step:03d}.grib2"
        candidates = [cache]
        for source in self.sources:
            for directory in (Path(source), Path(source) / f"{date:%Y%m%d}"):
                for short in (("gh", "z") if param == "gh" else (param,)):
                    candidates.extend(directory / f"{stamp}-{short}{suffix}"
                                      for suffix in (".grib2", ".grib", ".grb2"))
        for path in candidates:
            if path.is_file() and path.stat().st_size:
                try:
                    values = self._read(path, date, param, step, levels, lats, lons)
                except eccodes.WrongLengthError as exc:
                    logger.warning("Cannot read local IFS GRIB %s: %s; trying the next source", path, exc)
                    continue
                if values is not None:
                    return values
        if not self.download:
            raise FileNotFoundError(f"Missing IFS unperturbed {param} T+{step} for {stamp}; downloads disabled")
        missing = None
        unavailable = None
        for base in (BASE, AWS_BASE, AWS_CDN_BASE):
            logger.info("Retrieving IFS OPER %s T+%s for %s from %s", param, step, stamp, base)
            try:
                result = fetch_step(
                    {**OPER, "base": base}, stamp, step,
                    {param: set(map(str, levels)) if levels else None},
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 503):
                    raise
                missing = exc
                if exc.code == 503:
                    unavailable = exc
                logger.warning("IFS %s T+%s for %s retrieval failed at %s (HTTP %s)",
                               param, step, stamp, base, exc.code)
        else:
            if unavailable is not None:
                raise unavailable
            raise FileNotFoundError(
                f"IFS {param} T+{step} for {stamp} is missing locally and unavailable from both "
                "ECMWF Open Data and its AWS replica; supply historical deterministic/control GRIBs."
            ) from missing
        if not result[param]:
            raise ValueError(f"Open Data has no IFS {param} T+{step} for {stamp}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".grib2", delete=False) as handle:
            temporary = handle.name
            for chunk in result[param]:
                handle.write(chunk)
        try:
            values = self._read(temporary, date, param, step, levels, lats, lons)
            if values is None:
                raise ValueError(f"Downloaded IFS {param} for {stamp} is incomplete or not unperturbed")
            os.replace(temporary, cache)
            return values
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def mjo_day(self, date):
        lats, lons = np.arange(-90, 90.1, 2.5), np.arange(0, 360.1, 2.5)
        day = date.replace(hour=0, minute=0, second=0, microsecond=0)
        destination = Path(self.processed) / "mjo" / "daily" / f"{day:%Y%m%d}.nc"
        if destination.exists():
            return iris.load(str(destination))
        values = {name: [] for name in ("olr", "u850", "u200")}
        for hour in (0, 12):
            cycle = day + datetime.timedelta(hours=hour)
            values["olr"].append(-self.field(cycle, "ttr", 12, lats, lons) / 43200.0)
            winds = self.field(cycle, "u", 0, lats, lons, LEVELS)
            for name, wind in zip(("u200", "u850"), winds):
                values[name].append(wind)
        cubes = iris.cube.CubeList([
            history_cube(
                np.mean(samples, axis=0)[None], [day], lats, lons,
                "toa_outgoing_longwave_flux" if name == "olr" else "x_wind",
                "W m-2" if name == "olr" else "m s-1",
                bounds=[[day, day + datetime.timedelta(days=1)]],
            )
            for name, samples in values.items()
        ])
        for name, cube in zip(values, cubes):
            cube.var_name = name
        save_cube(cubes, destination)
        return iris.load(str(destination))

    def eqwaves_step(self, date):
        lats, lons = np.arange(-24, 25), np.arange(360)
        destination = Path(self.processed) / "eqwaves" / "steps" / f"{date:%Y%m%d_%H}.nc"
        if destination.exists():
            return iris.load(str(destination))
        cubes = iris.cube.CubeList()
        for param, name in (("u", "x_wind"), ("v", "y_wind"), ("gh", "geopotential_height")):
            values = self.field(date, param, 0, lats, lons, LEVELS)
            cubes.append(history_cube(
                values[None], [date], lats, lons, name,
                "m" if param == "gh" else "m s-1", pressure=True,
            ))
        # Match the forecast's six-hour amounts with a window ending at this analysis time.
        start = date - datetime.timedelta(hours=6)
        precip = self.field(start, "tp", 6, lats, lons)
        cubes.append(history_cube(
            precip[None], [date], lats, lons, "precipitation_amount", "kg m-2",
            bounds=[[start, date]],
        ))
        save_cube(cubes, destination)
        return iris.load(str(destination))


def combine_history(samples, names, dates, processed, product):
    """Require every requested sample and concatenate each variable chronologically."""
    groups = {name: iris.cube.CubeList() for name in names}
    count = 0
    for index, cubes in enumerate(samples):
        if index >= len(dates):
            raise ValueError(f"Too many IFS {product} history samples")
        for name in names:
            matches = [cube for cube in cubes if cube.var_name == name or cube.name() == name]
            if len(matches) != 1:
                raise ValueError(f"IFS {product} history must contain exactly one {name} field per sample")
            cube = matches[0]
            time_coord = cube.coord("time")
            if (cube.shape[0] != 1 or cube.coord_dims(time_coord) != (0,)
                    or not np.array_equal(time_coord.points, time_coord.units.date2num([dates[index]]))):
                raise ValueError(f"Misdated IFS {product} {name} history sample for {dates[index]}")
            groups[name].append(cube)
        count += 1
    if count != len(dates):
        raise ValueError(f"Incomplete IFS {product} history: {count}/{len(dates)} samples")
    date = dates[-1]
    for name, cubes in groups.items():
        if not cubes:
            raise ValueError(f"No IFS {product} analysis samples for {name}")
        combined = cubes.concatenate_cube()
        if product == "mjo":
            destination = Path(processed) / "mjo" / name / f"{name}_mean_nrt_{date:%Y%m%d}.nc"
        else:
            destination = Path(processed) / "eqwaves" / f"{name}_analysis_{date:%Y%m%d_%H}.nc"
        save_cube(combined, destination)
