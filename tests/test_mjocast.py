from datetime import datetime
from unittest.mock import patch

import iris
import iris.coords
import iris.cube
import numpy as np
import pandas as pd
import pytest

from salmon.core.context import Context
from salmon.modules.mjo.mjocast import Reference, VARIABLES, archive_directory, prepare_reference
from salmon.modules.mjo.tasks import ComputeMJOIndices
from salmon.utils.ifs_analysis import history_cube


@pytest.fixture
def reference():
    eof = np.zeros((2, 3, 145))
    eof[0, 0, 0] = 1
    eof[1, 1, 0] = 1
    return Reference(np.zeros((366, 3, 145)), eof, np.ones(3), np.ones(2), {"method": "test"})


def test_current_day_inclusive_filter_climatology_and_projection(reference):
    dates = pd.date_range("2024-01-01", periods=167)
    reference.climatology[:, 0] = np.arange(1, 367)[:, None] ** 2
    fields = reference.climatology[dates.dayofyear - 1].copy()
    fields[:, 0, 0] += np.arange(167) ** 2
    fields[:, 1, 0] = -2 * np.arange(167) ** 2
    result = reference.compute(fields, dates, analysis_days=160)
    expected = 120 ** 2 - np.mean(np.arange(1, 121) ** 2)
    np.testing.assert_allclose(result.iloc[0][["rmm1", "rmm2"]].to_numpy(dtype=float), [expected, -2 * expected])
    assert result.iloc[0]["amp"] == pytest.approx(np.hypot(expected, -2 * expected))
    assert result.iloc[0]["phase"] == 3
    assert result.label.tolist() == ["analysis"] * 40 + ["forecast"] * 7
    assert list(result) == ["year", "month", "day", "rmm1", "rmm2", "phase", "amp", "label"]


@pytest.mark.parametrize("invalid", ["short", "gap", "duplicate", "nan"])
def test_incomplete_or_invalid_daily_inputs_fail(reference, invalid):
    dates = pd.date_range("2026-07-01", periods=167)
    fields = np.zeros((167, 3, 145))
    analysis_days = 160
    if invalid == "short":
        analysis_days = 159
    elif invalid == "gap":
        dates = dates.delete(3).append(pd.DatetimeIndex([dates[-1] + pd.Timedelta(days=1)]))
    elif invalid == "duplicate":
        dates = dates[:3].append(dates[2:-1])
    else:
        fields[10, 0, 0] = np.nan
    with pytest.raises(ValueError, match="MJOcast requires"):
        reference.compute(fields, dates, analysis_days)


def test_reference_preparation_rejects_unverified_training_data(tmp_path):
    (tmp_path / "ERA5_climo.nc").write_bytes(b"not the pinned climatology")
    with pytest.raises(ValueError, match="checksum"):
        prepare_reference(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("model", ["mogreps", "ifs"])
def test_member_export_preserves_native_results_and_plot_schema(tmp_path, reference, model):
    date = datetime(2026, 12, 7)
    dates = pd.date_range("2026-07-01", periods=160).to_pydatetime()
    analysis = {
        name: history_cube(np.ones((160, 13, 145)), dates, np.arange(-15, 15.1, 2.5),
                           np.arange(0, 360.1, 2.5), name, "W m-2" if name == "olr" else "m s-1")
        for name in VARIABLES
    }
    task = ComputeMJOIndices(Context(date, "MJO", {"model": model}), {})
    task.reference = reference
    task.obs_grid = analysis["olr"][0]
    future = {name: np.full((7, 13, 145), 2.0) for name in VARIABLES}
    native_dir = tmp_path / "mjo/rmms/20261207"
    native_dir.mkdir(parents=True)
    native_file = native_dir / "createdPCs.15sn.20261207.fcast.000.txt"
    native_file.write_text("native result must stay untouched")
    output = archive_directory(tmp_path, date)
    forecast_cube = history_cube(
        future["olr"], pd.date_range("2026-12-08", periods=7).to_pydatetime(),
        np.arange(-15, 15.1, 2.5), np.arange(0, 360.1, 2.5), "olr", "W m-2",
    )

    def forecast(name, *args):
        cube = forecast_cube.copy()
        cube.units = "W m-2" if name == "olr" else "m s-1"
        return cube

    with patch.object(task, "_forecast_cube", side_effect=forecast):
        task._process_member("000", date, model, {}, analysis, str(tmp_path), output,
                             future if model == "ifs" else None)
    assert native_file.read_text() == "native result must stay untouched"
    result_file = tmp_path / "mjo/mjocast/rmms/20261207" / native_file.name
    frame = pd.read_csv(result_file)
    assert len(frame) == 47
    assert frame.label.tolist() == ["analysis"] * 40 + ["forecast"] * 7
    assert np.isfinite(frame[["rmm1", "rmm2", "amp"]]).all().all()
    assert result_file.with_suffix(".txt.json").is_file()
    assert not list(tmp_path.rglob("*.tmp"))


def test_ifs_rejects_shared_glmn_history():
    task = ComputeMJOIndices(Context(datetime(2026, 12, 7), "MJO", {"model": "ifs"}), {})
    cube = iris.cube.Cube(np.zeros((1, 1, 1)))
    with patch("salmon.modules.mjo.native.NativeMJOIndices._load_analysis_cubes", return_value={"olr": cube}):
        with pytest.raises(ValueError, match="IFS analysis history"):
            task._load_analysis_cubes(task.context.date, "unused")
