"""Complete UTC-day precipitation amounts and their validity metadata."""

import datetime
import pathlib
import re

import cf_units
import iris
import iris.analysis
import iris.coords
import iris.cube
import iris.util
import numpy as np


UTC_HOURS = cf_units.Unit("hours since 1970-01-01 00:00:00", calendar="standard")
PROCESSING_VERSION = "utc_daily_v1"


def _time_hours(cube):
    time = cube.coord("time")
    if time.units.calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError("UTC daily processing requires a Gregorian calendar")
    points = time.units.convert(time.points, UTC_HOURS)
    bounds = None if time.bounds is None else time.units.convert(time.bounds, UTC_HOURS)
    return points, bounds


def _slice_time(cube, index):
    dims = cube.coord_dims("time")
    if len(dims) != 1:
        raise ValueError("Expected one time dimension")
    selection = [slice(None)] * cube.ndim
    selection[dims[0]] = int(index)
    return cube[tuple(selection)].copy()


def _amount_mm(data, units):
    if units.is_convertible("mm"):
        return units.convert(data, "mm")
    if units.is_convertible("kg m-2"):
        return units.convert(data, "kg m-2")
    raise ValueError(f"Unsupported precipitation amount units: {units}")


def _masked_finite(data):
    values = np.ma.asarray(data, dtype=float)
    raw = np.ma.getdata(values)
    return np.ma.array(raw, mask=np.ma.getmaskarray(values) | ~np.isfinite(raw))


def _nonnegative(data, tolerance=1e-4):
    values = _masked_finite(data)
    if np.ma.any(values < -tolerance):
        raise ValueError("Negative precipitation increment: accumulation reset or invalid input")
    return np.ma.maximum(values, 0.0)


def _daily_slice(template, data, start, end, amount=True):
    start, end = float(start), float(end)
    result = template.copy(data=data)
    for name in ("time", "forecast_period", "day", "month", "year"):
        if result.coords(name):
            result.remove_coord(name)
    result.add_aux_coord(iris.coords.AuxCoord(
        (start + end) / 2, standard_name="time", units=UTC_HOURS,
        bounds=[[start, end]],
    ))
    if result.coords("forecast_reference_time"):
        reference = result.coord("forecast_reference_time")
        reference_hour = float(reference.units.convert(reference.points, UTC_HOURS)[0])
        result.add_aux_coord(iris.coords.AuxCoord(
            end - reference_hour, standard_name="forecast_period", units="hours",
            bounds=[[start - reference_hour, end - reference_hour]],
        ))
    result.cell_methods = (iris.coords.CellMethod("sum" if amount else "mean", coords="time"),)
    result.attributes["daily_processing_version"] = PROCESSING_VERSION
    if amount:
        result.rename("lwe_thickness_of_precipitation_amount")
        result.units = "mm"
    return result


def _merge_daily(daily):
    result = daily.merge_cube()
    if not result.coord_dims("time"):
        result = iris.util.new_axis(result, "time")
    leading = list(result.coord_dims("realization")) if result.coords("realization") else []
    leading += list(result.coord_dims("time"))
    order = leading + [dimension for dimension in range(result.ndim) if dimension not in leading]
    if order != list(range(result.ndim)):
        result.transpose(order)
    return result


def daily_precipitation(cube, input_kind="cumulative", end_hours=None, roundoff_tolerance_mm=1e-4):
    """Convert cumulative/interval amounts or interval-mean rates to UTC totals.

    Missing boundaries, partial days, overlaps and accumulation resets are errors.
    ``end_hours`` optionally specifies required UTC midnights in ``UTC_HOURS``.
    """
    if input_kind not in ("cumulative", "interval", "rate"):
        raise ValueError(f"Unknown precipitation input kind: {input_kind}")
    if not np.isfinite(roundoff_tolerance_mm) or roundoff_tolerance_mm < 0:
        raise ValueError("Invalid precipitation roundoff tolerance")
    points, bounds = _time_hours(cube)
    endpoints = points if bounds is None else bounds[:, 1]
    if input_kind != "cumulative" and bounds is None:
        raise ValueError("Interval precipitation and rates require time bounds")
    if end_hours is None:
        earliest = np.min(endpoints) if input_kind == "cumulative" else np.min(bounds[:, 0])
        first = np.ceil(float(earliest) / 24) * 24 + 24
        end_hours = np.arange(first, float(np.max(endpoints)) + 1e-6, 24)
    daily = iris.cube.CubeList()
    for end in end_hours:
        end = float(end)
        start = end - 24
        if not np.isclose(end / 24, round(end / 24), rtol=0, atol=1e-7):
            raise ValueError("Daily precipitation must end at UTC midnight")
        if input_kind == "cumulative":
            indices = []
            for boundary in (start, end):
                matches = np.flatnonzero(np.isclose(endpoints, boundary, rtol=0, atol=1e-6))
                if len(matches) != 1:
                    raise ValueError(f"Missing or duplicate accumulation boundary at {boundary}")
                indices.append(int(matches[0]))
            if bounds is not None and not np.isclose(bounds[indices[0], 0], bounds[indices[1], 0], rtol=0, atol=1e-6):
                raise ValueError("Accumulation origin changes within a UTC day")
            before, after = [_slice_time(cube, index) for index in indices]
            data = _nonnegative(
                _amount_mm(after.data, cube.units) - _amount_mm(before.data, cube.units),
                roundoff_tolerance_mm,
            )
            template = after
        else:
            indices = np.flatnonzero((bounds[:, 0] >= start - 1e-6) & (bounds[:, 1] <= end + 1e-6))
            indices = sorted(indices, key=lambda index: bounds[index, 0])
            cursor = start
            data = None
            for index in indices:
                lower, upper = bounds[index]
                if not np.isclose(lower, cursor, rtol=0, atol=1e-6) or upper <= lower:
                    raise ValueError("Incomplete or overlapping precipitation intervals")
                template = _slice_time(cube, index)
                if input_kind == "rate":
                    if cube.units.is_convertible("mm hour-1"):
                        increment = cube.units.convert(template.data, "mm hour-1") * (upper - lower)
                    elif cube.units.is_convertible("kg m-2 s-1"):
                        increment = cube.units.convert(template.data, "kg m-2 s-1") * (upper - lower) * 3600
                    else:
                        raise ValueError(f"Unsupported precipitation rate units: {cube.units}")
                else:
                    increment = _amount_mm(template.data, cube.units)
                increment = _nonnegative(increment, roundoff_tolerance_mm)
                data = increment if data is None else data + increment
                cursor = upper
            if data is None or not np.isclose(cursor, end, rtol=0, atol=1e-6):
                raise ValueError("Incomplete UTC-day precipitation coverage")
        daily.append(_daily_slice(template, data, start, end))
    if not daily:
        raise ValueError("No complete UTC precipitation days available")
    result = _merge_daily(daily)
    result.attributes["precipitation_roundoff_tolerance_mm"] = float(roundoff_tolerance_mm)
    return result


def grib_precipitation_tolerance(path, units):
    """Bound the error of a difference by twice the largest GRIB packing error."""
    from eccodes import codes_get, codes_grib_new_from_file, codes_release

    largest_error = 0.0
    with open(path, "rb") as source:
        while True:
            message = codes_grib_new_from_file(source, headers_only=True)
            if message is None:
                break
            try:
                largest_error = max(largest_error, float(codes_get(message, "packingError")))
            finally:
                codes_release(message)
    return max(1e-4, float(_amount_mm(2 * largest_error, units)) + 1e-9)


def daily_wind(cube, end_hours, sample_hours=6):
    """Average complete, equally spaced wind samples in the rainfall windows."""
    points, _ = _time_hours(cube)
    daily = iris.cube.CubeList()
    for end in end_hours:
        samples = []
        for expected in np.arange(end - 24 + sample_hours, end + 1e-6, sample_hours):
            indices = np.flatnonzero(np.isclose(points, expected, rtol=0, atol=1e-6))
            if len(indices) != 1:
                raise ValueError(f"Missing or duplicate wind sample at {expected}")
            samples.append(_slice_time(cube, indices[0]))
        data = np.ma.mean(np.ma.stack([sample.data for sample in samples]), axis=0)
        daily.append(_daily_slice(samples[-1], data, end - 24, end, amount=False))
    return _merge_daily(daily)


def forecast_day_ends(date):
    """Six common complete UTC days inside both MOGREPS seven-day horizons."""
    midnight = datetime.datetime(date.year, date.month, date.day)
    return UTC_HOURS.date2num(midnight) + np.arange(48, 169, 24)


def product_period(cube, index, forecast_date):
    """Return dashboard period metadata from verified time bounds."""
    _, bounds = _time_hours(cube)
    if bounds is None:
        raise ValueError("Rebuild this product: daily time bounds are missing")
    bounds = np.atleast_2d(bounds)
    start, end = bounds[index]
    if not np.isclose(end - start, 24, rtol=0, atol=1e-6):
        raise ValueError("Product is not a complete 24-hour total")
    valid_from, valid_to = UTC_HOURS.num2date([start, end])
    midnight = datetime.datetime(forecast_date.year, forecast_date.month, forecast_date.day)
    return {
        "lead_hours": int(round(end - UTC_HOURS.date2num(midnight))),
        "valid_from": valid_from.strftime("%Y%m%d"),
        "valid_to": valid_to.strftime("%Y%m%d"),
        "valid_from_utc": valid_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_to_utc": valid_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_hours": 24,
    }


def normalise_daily_observation(cube, date):
    """Validate daily GPM coverage, allowing its inclusive 23:59:59 endpoint."""
    _, bounds = _time_hours(cube)
    if bounds is None or np.asarray(bounds).shape != (1, 2):
        raise ValueError("Expected one bounded GPM daily field")
    start, end = bounds[0]
    midnight = UTC_HOURS.date2num(datetime.datetime(date.year, date.month, date.day))
    if not np.isclose(start, midnight, rtol=0, atol=1e-6):
        raise ValueError("GPM daily field does not start at the expected UTC midnight")
    if not np.isclose(end - start, 24, rtol=0, atol=1e-6) and not np.isclose(
        end - start, 24 - 1 / 3600, rtol=0, atol=1e-6,
    ):
        raise ValueError("GPM field does not cover a complete UTC day")
    if cube.units.is_convertible("mm day-1"):
        data = cube.units.convert(cube.data, "mm day-1")
    elif cube.units.is_convertible("kg m-2 s-1"):
        data = cube.units.convert(cube.data, "kg m-2 s-1") * 86400
    else:
        data = _amount_mm(cube.data, cube.units)
    return _daily_slice(cube, _nonnegative(data), start, start + 24)


def validate_daily_products(precip, *winds):
    """Reject legacy products and inconsistent rainfall/wind ensemble windows."""
    if precip.attributes.get("daily_processing_version") != PROCESSING_VERSION or str(precip.units) != "mm":
        raise ValueError("Rebuild precipitation products with --rebuild: expected UTC daily totals in mm")
    _, bounds = _time_hours(precip)
    if bounds is None or not np.allclose(np.diff(bounds), 24, rtol=0, atol=1e-6):
        raise ValueError("Precipitation is not bounded by complete 24-hour windows")
    for wind in winds:
        if wind.attributes.get("daily_processing_version") != PROCESSING_VERSION:
            raise ValueError("Rebuild winds with --rebuild: legacy processing metadata")
        _, wind_bounds = _time_hours(wind)
        if wind_bounds is None or wind_bounds.shape != bounds.shape or not np.allclose(wind_bounds, bounds, rtol=0, atol=1e-6):
            raise ValueError("Rebuild winds with --rebuild: rainfall/wind windows differ")
        if not np.array_equal(wind.coord("realization").points, precip.coord("realization").points):
            raise ValueError("Rainfall and wind ensemble members differ")


def json_grid(data, decimals=None):
    """Encode missing grid cells as JSON null, never as fill values or NaN."""
    values = _masked_finite(data)
    return [None if np.ma.is_masked(value) else (
        round(float(value), decimals) if decimals is not None else float(value)
    ) for value in values.ravel(order="C")]


def remove_obsolete_daily_plots(directory, date, cube, prefix):
    """Remove only obsolete lead-time plots for a successfully rebuilt product."""
    date_label = date.strftime("%Y%m%d")
    valid_leads = {
        product_period(cube, index, date)["lead_hours"]
        for index in range(len(cube.coord("time").points))
    }
    pattern = re.compile(rf"{re.escape(prefix)}_{date_label}_T(\d+)h(?:_Pr[^/]+)?\.html")
    for path in pathlib.Path(directory).glob(f"{prefix}_{date_label}_T*h*.html"):
        match = pattern.fullmatch(path.name)
        if match and int(match.group(1)) not in valid_leads:
            path.unlink()