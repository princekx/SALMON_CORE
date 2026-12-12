import datetime
import json
from pathlib import Path
import runpy
import urllib.error
from unittest.mock import Mock, patch

import eccodes
import iris
import numpy as np
import pytest

from salmon.core.context import Context
from salmon.utils.ifs_analysis import (
    IFSAnalysis, LEVELS, TIME_UNITS, combine_history, history_cube,
    is_ifs_analysis_cache, save_cube,
)

DATE = datetime.datetime(2026, 12, 8)


@pytest.mark.parametrize("product", ["mjo", "eqwaves"])
def test_retrieval_entry_point_runs_only_the_existing_ifs_history_task(product):
    script = Path(__file__).resolve().parents[1] / "scripts" / "retrieve_ifs_analysis.py"
    entry = runpy.run_path(str(script))
    with (
        patch("sys.argv", [str(script), product, "--date", "2026-12-07"]),
        patch("salmon.core.runner.Runner.run", autospec=True) as run,
    ):
        entry["main"]()
    runner = run.call_args.args[0]
    assert runner.context.date == DATE - datetime.timedelta(days=1)
    assert runner.context.get_config("model") == "ifs"
    assert len(runner.recipe["tasks"]) == 1
    task = runner.recipe["tasks"][0]
    assert task["module"] == f"salmon.modules.{product}.tasks"
    assert task["class"] == "RetrieveIFSAnalysisData"
    if product == "mjo":
        assert task["config"]["num_prev_days"] == 201


def write_grib(path, param, levels=(0,), step=0, data_type="fc", value=10, date=DATE, start_step=0):
    with path.open("wb") as handle:
        for level in levels:
            gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2" if level == 0 else "regular_ll_pl_grib2")
            try:
                for key, setting in {
                    "Ni": 4, "Nj": 3,
                    "latitudeOfFirstGridPointInDegrees": 90,
                    "latitudeOfLastGridPointInDegrees": -90,
                    "longitudeOfFirstGridPointInDegrees": 0,
                    "longitudeOfLastGridPointInDegrees": 270,
                    "iDirectionIncrementInDegrees": 90,
                    "jDirectionIncrementInDegrees": 90,
                    "dataDate": int(date.strftime("%Y%m%d")),
                    "dataTime": date.hour * 100,
                    "dataType": data_type,
                    "shortName": param,
                }.items():
                    eccodes.codes_set(gid, key, setting)
                if level:
                    eccodes.codes_set(gid, "level", level)
                if param in ("tp", "ttr"):
                    eccodes.codes_set(gid, "stepType", "accum")
                    eccodes.codes_set(gid, "stepRange", f"{start_step}-{step}")
                else:
                    eccodes.codes_set(gid, "step", step)
                eccodes.codes_set_values(gid, np.arange(12) + value + level)
                eccodes.codes_write(gid, handle)
            finally:
                eccodes.codes_release(gid)


@pytest.mark.parametrize("param,value", [
    ("gh", 10),
    ("z", 98.0665),
    ("tp", 0.001),
])
def test_local_grib_grid_orientation_units_and_levels(tmp_path, param, value):
    step = 6 if param == "tp" else 0
    levels = None if param == "tp" else LEVELS
    path = tmp_path / f"20261208T0000Z-{param}.grib"
    write_grib(path, param, levels or (0,), step=step, value=value)
    history = IFSAnalysis({"raw": str(tmp_path)}, download=False)
    field = history.field(DATE, "gh" if param == "z" else param, step, [0, 90], [270, 0, 360], levels)
    # Target rows/columns map to source indexes [7, 4, 4], [3, 0, 0].
    source_values = np.array([[7, 4, 4], [3, 0, 0]])
    if levels:
        source_values = source_values[None] + np.array(LEVELS)[:, None, None]
    divisor = 9.80665 if param == "z" else 1
    multiplier = 1000 if param == "tp" else 1
    np.testing.assert_allclose(field, (source_values + value) / divisor * multiplier, rtol=2e-6)


def test_perturbed_local_member_is_not_used_as_analysis(tmp_path):
    write_grib(tmp_path / "20261208T0000Z-u.grib2", "u", LEVELS, data_type="pf")
    history = IFSAnalysis({"raw": str(tmp_path)}, download=False)
    with pytest.raises(FileNotFoundError, match="unperturbed u"):
        history.field(DATE, "u", 0, [0], [0], LEVELS)


def test_downloaded_grib_is_validated_and_cached_without_touching_ensemble_files(tmp_path):
    grib = tmp_path / "download.grib2"
    write_grib(grib, "u", LEVELS)
    raw = tmp_path / "analysis"
    history = IFSAnalysis({"analysis_raw": str(raw)})
    with patch("salmon.utils.ifs_analysis.fetch_step", return_value={"u": [grib.read_bytes()]}) as fetch:
        first = history.field(DATE, "u", 0, [0], [0], LEVELS)
        second = history.field(DATE, "u", 0, [0], [0], LEVELS)
    np.testing.assert_array_equal(first, second)
    assert fetch.call_count == 1
    assert fetch.call_args.args[0]["stream"] == "oper"
    assert (raw / "20261208T0000Z-u-T000.grib2").exists()
    assert not list(raw.glob("*.part*"))


def test_invalid_local_message_length_warns_and_downloads_a_replacement(tmp_path, caplog):
    source = tmp_path / "source"
    source.mkdir()
    broken = source / "20261208T0000Z-u.grib"
    broken.write_bytes(b"broken GRIB")
    downloaded = tmp_path / "download.grib2"
    write_grib(downloaded, "u", LEVELS)
    history = IFSAnalysis({"raw": str(source), "analysis_raw": str(tmp_path / "cache")})
    read = history._read

    def read_candidate(path, *args):
        if path == broken:
            raise eccodes.WrongLengthError("Wrong message length")
        return read(path, *args)

    with (
        patch.object(history, "_read", side_effect=read_candidate),
        patch("salmon.utils.ifs_analysis.fetch_step", return_value={"u": [downloaded.read_bytes()]}),
    ):
        values = history.field(DATE, "u", 0, [0], [0], LEVELS)
    assert values.shape == (2, 1, 1)
    assert str(broken) in caplog.text
    assert "Wrong message length" in caplog.text
    assert broken.read_bytes() == b"broken GRIB"
    assert (tmp_path / "cache" / "20261208T0000Z-u-T000.grib2").exists()


def test_missing_historical_data_and_invalid_download_do_not_create_caches(tmp_path):
    history = IFSAnalysis({"analysis_raw": str(tmp_path)})
    missing = urllib.error.HTTPError("https://example.invalid", 404, "missing", None, None)
    with patch("salmon.utils.ifs_analysis.fetch_step", side_effect=missing):
        with pytest.raises(FileNotFoundError, match="historical deterministic/control GRIBs"):
            history.field(DATE, "u", 0, [0], [0], LEVELS)
    with patch("salmon.utils.ifs_analysis.fetch_step", return_value={"u": [b"invalid"]}):
        with pytest.raises(ValueError, match="incomplete"):
            history.field(DATE, "u", 0, [0], [0], LEVELS)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("param,step", [("tp", 6), ("ttr", 12)])
def test_incompatible_local_accumulation_warns_and_downloads_valid_field(tmp_path, caplog, param, step):
    source = tmp_path / "source"
    source.mkdir()
    incompatible = source / f"20261208T0000Z-{param}.grib"
    write_grib(incompatible, param, step=step, start_step=3)
    downloaded = tmp_path / "download.grib2"
    write_grib(downloaded, param, step=step)
    cache = tmp_path / "cache"
    history = IFSAnalysis({"raw": str(source), "analysis_raw": str(cache)})
    with patch("salmon.utils.ifs_analysis.fetch_step", return_value={param: [downloaded.read_bytes()]}) as fetch:
        values = history.field(DATE, param, step, [0], [0])
    assert values.shape == (1, 1)
    assert fetch.call_count == 1
    assert str(incompatible) in caplog.text
    assert "expected accumulation from T+0" in caplog.text
    assert (cache / f"20261208T0000Z-{param}-T{step:03d}.grib2").exists()


@pytest.mark.parametrize("param,step", [("tp", 6), ("ttr", 12)])
def test_incompatible_downloaded_accumulation_is_rejected_without_caching(tmp_path, param, step):
    downloaded = tmp_path / "download.grib2"
    write_grib(downloaded, param, step=step, start_step=3)
    cache = tmp_path / "cache"
    history = IFSAnalysis({"analysis_raw": str(cache)})
    with patch("salmon.utils.ifs_analysis.fetch_step", return_value={param: [downloaded.read_bytes()]}):
        with pytest.raises(ValueError, match="incomplete or not unperturbed"):
            history.field(DATE, param, step, [0], [0])
    assert not list(cache.iterdir())


def test_historical_ifs_uses_aws_replica_after_primary_404_and_reuses_validated_cache(tmp_path, caplog):
    from salmon.utils.ecmwf_open import AWS_BASE, BASE

    date = datetime.datetime(2026, 5, 21)
    grib = tmp_path / "source.grib2"
    write_grib(grib, "ttr", step=12, date=date)
    cache = tmp_path / "analysis"
    history = IFSAnalysis({"analysis_raw": str(cache)})
    missing = urllib.error.HTTPError(BASE, 404, "expired", None, None)
    with patch("salmon.utils.ifs_analysis.fetch_step", side_effect=[
        missing, {"ttr": [grib.read_bytes()]},
    ]) as fetch:
        first = history.field(date, "ttr", 12, [0], [0])
        second = history.field(date, "ttr", 12, [0], [0])
    assert fetch.call_count == 2
    assert [call.args[0]["base"] for call in fetch.call_args_list] == [BASE, AWS_BASE]
    np.testing.assert_array_equal(first, second)
    assert (cache / "20260521T0000Z-ttr-T012.grib2").exists()
    assert "HTTP 404" in caplog.text


@pytest.mark.parametrize("status", [403, 500])
def test_non_404_download_errors_are_not_hidden_by_mirror_fallback(tmp_path, status):
    history = IFSAnalysis({"analysis_raw": str(tmp_path)})
    error = urllib.error.HTTPError("https://example.invalid", status, "error", None, None)
    with patch("salmon.utils.ifs_analysis.fetch_step", side_effect=error) as fetch:
        with pytest.raises(urllib.error.HTTPError) as raised:
            history.field(DATE, "u", 0, [0], [0], LEVELS)
    assert raised.value.code == status
    assert fetch.call_count == 1
    assert not list(tmp_path.iterdir())


def test_aws_service_unavailable_uses_official_cdn_and_validates_grib(tmp_path, caplog):
    from salmon.utils.ecmwf_open import AWS_BASE, AWS_CDN_BASE, BASE

    grib = tmp_path / "source.grib2"
    write_grib(grib, "u", LEVELS)
    history = IFSAnalysis({"analysis_raw": str(tmp_path / "cache")})
    errors = [
        urllib.error.HTTPError(BASE, 404, "expired", None, None),
        urllib.error.HTTPError(AWS_BASE, 503, "service unavailable", None, None),
    ]
    with patch("salmon.utils.ifs_analysis.fetch_step", side_effect=[
        *errors, {"u": [grib.read_bytes()]},
    ]) as fetch:
        values = history.field(DATE, "u", 0, [0], [0], LEVELS)
    assert values.shape == (2, 1, 1)
    assert [call.args[0]["base"] for call in fetch.call_args_list] == [BASE, AWS_BASE, AWS_CDN_BASE]
    assert "HTTP 503" in caplog.text


def test_exhausted_service_errors_are_not_reported_as_missing_history(tmp_path):
    history = IFSAnalysis({"analysis_raw": str(tmp_path)})
    error = urllib.error.HTTPError("https://example.invalid", 503, "unavailable", None, None)
    with patch("salmon.utils.ifs_analysis.fetch_step", side_effect=error):
        with pytest.raises(urllib.error.HTTPError) as raised:
            history.field(DATE, "u", 0, [0], [0], LEVELS)
    assert raised.value.code == 503
    assert not list(tmp_path.iterdir())


def test_http_503_uses_exponential_backoff_without_sleep_after_final_attempt():
    from salmon.utils.ecmwf_open import http

    error = urllib.error.HTTPError("https://example.invalid", 503, "SlowDown", None, None)
    with (
        patch("salmon.utils.ecmwf_open.urllib.request.urlopen", side_effect=error) as request,
        patch("salmon.utils.ecmwf_open.time.sleep") as sleep,
    ):
        with pytest.raises(urllib.error.HTTPError) as raised:
            http(error.url)
    assert raised.value is error
    assert request.call_count == 4
    assert [call.args[0] for call in sleep.call_args_list] == [30, 60, 120]


def test_old_met_office_derived_caches_are_not_reused_for_ifs(tmp_path):
    cube = history_cube(np.ones((1, 2, 3)), [DATE], [-1, 1], [0, 1, 2], "olr", "1")
    current = tmp_path / "ifs.nc"
    old = tmp_path / "old.nc"
    save_cube(cube, current)
    cube.attributes.clear()
    save_cube(cube, old)
    assert is_ifs_analysis_cache(str(current))
    assert not is_ifs_analysis_cache(str(old))
    assert not is_ifs_analysis_cache(str(tmp_path / "missing.nc"))


def test_mjo_daily_winds_olr_sign_intervals_and_incremental_cache(tmp_path):
    history = IFSAnalysis({"analysis_processed": str(tmp_path)}, download=False)

    def field(date, param, step, lats, lons, levels=None):
        shape = (len(lats), len(lons))
        if param == "ttr":
            assert step == 12
            return np.full(shape, -43200 * (200 + date.hour), dtype=np.float32)
        assert param == "u" and step == 0 and levels == LEVELS
        return np.stack([np.full(shape, 20 + date.hour), np.full(shape, 5 + date.hour)])

    with patch.object(history, "field", side_effect=field) as read:
        cubes = {cube.var_name: cube for cube in history.mjo_day(DATE)}
        history.mjo_day(DATE)
        assert read.call_count == 4
    np.testing.assert_allclose(cubes["olr"].data, 206)
    np.testing.assert_allclose(cubes["u200"].data, 26)
    np.testing.assert_allclose(cubes["u850"].data, 11)
    assert cubes["olr"].shape == (1, 73, 145)
    np.testing.assert_allclose(np.diff(cubes["olr"].coord("time").bounds), 24)


@pytest.mark.parametrize("product,method,names,hours", [
    ("mjo", "mjo_day", ("olr", "u850", "u200"), 24),
    ("eqwaves", "eqwaves_step", ("x_wind", "y_wind", "geopotential_height", "precipitation_amount"), 6),
])
def test_history_combines_reused_cache_and_new_sample(tmp_path, product, method, names, hours):
    history = IFSAnalysis({"analysis_processed": str(tmp_path)}, download=False)
    dates = [DATE - datetime.timedelta(hours=hours), DATE]
    prepare = getattr(history, method)

    def field(date, param, step, lats, lons, levels=None):
        shape = (len(lats), len(lons))
        if levels:
            shape = (len(levels), *shape)
        return np.ones(shape, dtype=np.float32)

    with patch.object(history, "field", side_effect=field):
        prepare(dates[0])
        combine_history(map(prepare, dates), names, dates, str(tmp_path), product)
    for name in names:
        path = (tmp_path / "mjo" / name / f"{name}_mean_nrt_{DATE:%Y%m%d}.nc" if product == "mjo"
                else tmp_path / "eqwaves" / f"{name}_analysis_{DATE:%Y%m%d_%H}.nc")
        cube = iris.load_cube(str(path))
        assert cube.shape[0] == 2
        np.testing.assert_array_equal(cube.coord("time").points, TIME_UNITS.date2num(dates))


def test_eqwaves_uses_t0_winds_and_precip_window_ending_at_analysis_time(tmp_path):
    history = IFSAnalysis({"analysis_processed": str(tmp_path)}, download=False)

    def field(date, param, step, lats, lons, levels=None):
        shape = (len(lats), len(lons))
        if param == "tp":
            assert date == DATE - datetime.timedelta(hours=6)
            assert step == 6 and levels is None
            return np.full(shape, 3, dtype=np.float32)
        assert date == DATE and step == 0 and levels == LEVELS
        return np.full((2, *shape), 10, dtype=np.float32)

    with patch.object(history, "field", side_effect=field):
        cubes = {cube.name(): cube for cube in history.eqwaves_step(DATE)}
    assert cubes["x_wind"].shape == (1, 2, 49, 360)
    np.testing.assert_array_equal(cubes["x_wind"].coord("pressure").points, LEVELS)
    precip = cubes["precipitation_amount"]
    np.testing.assert_allclose(precip.data, 3)
    np.testing.assert_allclose(
        precip.coord("time").bounds,
        TIME_UNITS.date2num([[DATE - datetime.timedelta(hours=6), DATE]]),
    )
    assert str(precip.units) == "kg m-2"


@pytest.mark.parametrize("product,count,hours", [("mjo", 201, 24), ("eqwaves", 332, 6)])
def test_retrieval_tasks_use_full_mogreps_history_lengths_and_isolated_paths(tmp_path, product, count, hours):
    if product == "mjo":
        from salmon.modules.mjo.tasks import RetrieveIFSAnalysisData
        names = ("olr", "u850", "u200")
        module = "salmon.modules.mjo.tasks"
        method = "mjo_day"
    else:
        from salmon.modules.eqwaves.tasks import RetrieveIFSAnalysisData
        names = ("x_wind", "y_wind", "geopotential_height", "precipitation_amount")
        module = "salmon.modules.eqwaves.tasks"
        method = "eqwaves_step"
    config = {"ifs": {"processed": str(tmp_path / "ifs")}, "analysis": {"processed": str(tmp_path / "uk")}}
    history = IFSAnalysis(config["ifs"], download=False)
    dates_read = []

    def sample(date):
        dates_read.append(date)
        return iris.cube.CubeList([
            history_cube(np.ones((1, 2, 3)), [date], [-1, 1], [0, 1, 2], name, "1")
            for name in names
        ])

    task = RetrieveIFSAnalysisData(Context(DATE, product, {"model": "ifs"}), {"parallel": False})
    with (
        patch(f"{module}.load_global_config", return_value=config),
        patch("salmon.utils.ifs_analysis.IFSAnalysis", return_value=history),
        patch.object(history, method, side_effect=sample),
    ):
        task.run()
    assert len(dates_read) == count
    assert dates_read == [DATE - datetime.timedelta(hours=i * hours) for i in reversed(range(count))]
    assert not (tmp_path / "uk").exists()
    path = next((tmp_path / "ifs" / "analysis" / product).rglob("*.nc"))
    cube = iris.load_cube(str(path))
    assert cube.shape[0] == count
    np.testing.assert_array_equal(cube.coord("time").points, TIME_UNITS.date2num(dates_read))


@pytest.mark.parametrize("parallel", [False, True])
def test_retrieval_failure_propagates_without_publishing_combined_history(tmp_path, parallel):
    from salmon.modules.mjo.tasks import RetrieveIFSAnalysisData

    history = IFSAnalysis({"analysis_processed": str(tmp_path)}, download=False)
    task = RetrieveIFSAnalysisData(Context(DATE, "mjo", {"model": "ifs"}), {
        "parallel": parallel, "num_prev_days": 2,
    })
    with (
        patch("salmon.utils.ifs_analysis.IFSAnalysis", return_value=history),
        patch.object(history, "mjo_day", side_effect=FileNotFoundError("missing cycle")),
    ):
        with pytest.raises(FileNotFoundError, match="missing cycle"):
            task.run()
    assert not list(tmp_path.rglob("*.nc"))


def test_eqwaves_compute_does_not_fall_back_to_met_office_history(tmp_path):
    from salmon.modules.eqwaves.tasks import ComputeEqWavesIndices

    config = {"ifs": {"processed": str(tmp_path / "ifs")}, "analysis": {"processed": str(tmp_path / "uk")}}
    task = ComputeEqWavesIndices(Context(DATE, "eqwaves", {"model": "ifs"}), {})
    with patch("salmon.modules.eqwaves.tasks.load_global_config", return_value=config):
        task._init_config_values()
    assert task.config_values["analysis_processed_dir"] == str(tmp_path / "ifs" / "analysis" / "eqwaves")
    with pytest.raises(FileNotFoundError, match="Run RetrieveIFSAnalysisData"):
        task._ensure_analysis_history(DATE, None)


def test_eqwaves_ifs_history_validation_and_precipitation_are_consistent_with_forecast(tmp_path):
    from salmon.modules.eqwaves.tasks import ComputeEqWavesIndices, EQW_VARS, NTIMES_ANALYSIS

    task = ComputeEqWavesIndices(Context(DATE, "eqwaves", {"model": "ifs"}), {})
    task.config_values = {
        "model": "ifs", "analysis_processed_dir": str(tmp_path), "output_dir": str(tmp_path),
    }
    dates = task._analysis_dates(DATE)
    forecast = {}
    for name in EQW_VARS:
        pressure = name != "precipitation_amount"
        shape = (NTIMES_ANALYSIS, 2, 2, 3) if pressure else (NTIMES_ANALYSIS, 2, 3)
        units = "m s-1" if name.endswith("wind") else "m" if pressure else "kg m-2"
        cube = history_cube(np.ones(shape), dates, [-1, 1], [0, 1, 2], name, units, pressure=pressure)
        save_cube(cube, task._analysis_file(name, "20261208_00"))
        forecast[name] = np.full((28, *shape[1:]), 2)
    task._ensure_analysis_history(DATE, None)
    task.ifs_fields = {"001": forecast}
    processor = Mock()
    processor.wave_names = ["Kelvin"]
    # Stop once all combined inputs have been written, before the unchanged FFT workflow.
    processor.uz_to_qr.side_effect = RuntimeError("stop before FFT")
    with pytest.raises(RuntimeError, match="stop before FFT"):
        task._process_member(DATE, "001", "001", None, None, processor)
    combined = iris.load_cube(str(tmp_path / "precipitation_amount_combined_20261208_00Z_001.nc"))
    np.testing.assert_allclose(combined.data[:NTIMES_ANALYSIS], 1)
    np.testing.assert_allclose(combined.data[NTIMES_ANALYSIS:], 2)
    assert str(combined.units) == "kg m-2"
    assert is_ifs_analysis_cache(str(tmp_path / "precipitation_amount_combined_20261208_00Z_001.nc"))
    # Misdated histories fail before processing; a matching filename is insufficient.
    cube.coord("time").points = cube.coord("time").points + 6
    save_cube(cube, task._analysis_file("precipitation_amount", "20261208_00"))
    with pytest.raises(ValueError, match="misdated"):
        task._ensure_analysis_history(DATE, None)


def test_mjo_compute_reads_the_ifs_history_not_the_shared_analysis(tmp_path):
    from salmon.modules.mjo.tasks import ComputeMJOIndices

    config = {
        "ifs": {"processed": str(tmp_path / "ifs"), "archive": str(tmp_path / "archive")},
        "analysis": {"processed": str(tmp_path / "uk")},
    }
    with patch("salmon.modules.mjo.native.load_obs_grid"):
        task = ComputeMJOIndices(Context(DATE, "mjo", {"model": "ifs"}), {"parallel": False})
    with (
        patch("salmon.modules.mjo.tasks.load_global_config", return_value=config),
        patch("salmon.modules.mjo.tasks.Reference.load"),
        patch("salmon.modules.mjo.ifs_data.load_ifs_mjo_fields", return_value={"001": {}}),
        patch.object(task, "_load_analysis_cubes", return_value={}) as load,
        patch.object(task, "_process_member"),
    ):
        task.run()
    load.assert_called_once_with(DATE, str(tmp_path / "ifs" / "analysis"))


def test_misdated_or_short_history_is_not_published(tmp_path):
    cube = history_cube(np.ones((1, 2, 3)), [DATE], [-1, 1], [0, 1, 2], "olr", "1")
    with pytest.raises(ValueError, match="Misdated"):
        combine_history([[cube]], ["olr"], [DATE - datetime.timedelta(days=1)], tmp_path, "mjo")
    with pytest.raises(ValueError, match="Incomplete"):
        combine_history([[cube]], ["olr"], [DATE, DATE + datetime.timedelta(days=1)], tmp_path, "mjo")
    assert not list(tmp_path.iterdir())


def test_shared_open_data_byte_ranges_preserve_ensemble_and_support_oper():
    from salmon.utils.ecmwf_open import fetch_step

    index = "\n".join(json.dumps(message) for message in (
        {"param": "u", "levelist": "200", "_offset": 0, "_length": 2},
        {"param": "u", "levelist": 850, "_offset": 2, "_length": 2},
        {"param": "u", "levelist": "925", "_offset": 4, "_length": 2},
    )).encode()
    with patch("salmon.utils.ecmwf_open.http", side_effect=[index, b"GRIB"]) as request:
        result = fetch_step({"path": "ifs/0p25/enfo", "suffix": "ef"}, "20261208T0000Z", 0, {"u": {"200", "850"}})
    assert result == {"u": [b"GRIB"], "u#n": 2}
    assert request.call_args.args[0].endswith("-0h-enfo-ef.grib2")
    assert request.call_args.args[1] == {"Range": "bytes=0-3"}
    with patch("salmon.utils.ecmwf_open.http", side_effect=[index, b"GRIB"]) as request:
        fetch_step({"path": "ifs/0p25/oper", "stream": "oper", "suffix": "fc"}, "20261208T0600Z", 0, {"u": {"200", "850"}})
    assert "/06z/ifs/0p25/oper/" in request.call_args.args[0]
    assert request.call_args.args[0].endswith("-0h-oper-fc.grib2")


def test_mirror_index_and_grib_byte_ranges_use_the_same_source():
    from salmon.utils.ecmwf_open import AWS_BASE, fetch_step

    index = json.dumps({"param": "ttr", "_offset": 42, "_length": 4}).encode()
    with patch("salmon.utils.ecmwf_open.http", side_effect=[index, b"GRIB"]) as request:
        result = fetch_step(
            {"base": AWS_BASE, "path": "ifs/0p25/oper", "stream": "oper", "suffix": "fc"},
            "20260521T0000Z", 12, {"ttr": None},
        )
    index_url = request.call_args_list[0].args[0]
    grib_url = request.call_args_list[1].args[0]
    assert index_url.startswith(AWS_BASE + "/")
    assert index_url.removesuffix(".index") == grib_url.removesuffix(".grib2")
    assert request.call_args_list[1].args[1] == {"Range": "bytes=42-45"}
    assert result == {"ttr": [b"GRIB"], "ttr#n": 1}
