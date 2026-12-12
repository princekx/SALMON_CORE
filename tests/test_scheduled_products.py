import json
from datetime import datetime
from unittest.mock import patch

import pandas as pd
import numpy as np
import pytest

from salmon.core.context import Context


DATE = datetime(2026, 12, 1)


def test_mjo_plot_updates_persistent_index_only_after_save(tmp_path):
    from salmon.modules.mjo.tasks import DisplayMJOIndices

    archive = tmp_path / "archive"
    plots = tmp_path / "plots"
    rmm_dir = archive / "mjo" / "mjocast" / "rmms" / "20261201"
    rmm_dir.mkdir(parents=True)
    for member in range(18):
        pd.DataFrame({
            "year": [2026] * 3, "month": [11, 12, 12], "day": [30, 1, 2],
            "rmm1": [0.2, 0.3, 0.4], "rmm2": [0.5, 0.6, 0.7],
            "phase": [1, 1, 1], "amp": [0.54, 0.67, 0.81],
            "label": ["analysis", "forecast", "forecast"],
        }).to_csv(rmm_dir / f"createdPCs.15sn.20261201.fcast.{member:03d}.txt", index=False)
    config = {"mogreps": {"archive": str(archive), "plots": str(plots)}}
    task = DisplayMJOIndices(Context(DATE, "MJO", {"model": "mogreps"}), {})
    index = plots / "mjo" / "plot_ens" / "mogreps_dates.json"
    with patch("salmon.modules.mjo.tasks.load_global_config", return_value=config):
        task.run()
        assert json.loads(index.read_text()) == ["20261201"]
        html = plots / "mjo" / "plot_ens" / "MOGREPS_20261201.html"
        assert "MOGREPS MJO Forecasts 2026-12-01" in html.read_text()
        index.write_text('["20261130"]')
        with patch("bokeh.plotting.save", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                task.run()
        assert json.loads(index.read_text()) == ["20261130"]
        (rmm_dir / "createdPCs.15sn.20261201.fcast.017.txt").unlink()
        with pytest.raises(FileNotFoundError):
            task.run()
        assert json.loads(index.read_text()) == ["20261130"]


def test_mjo_parallel_member_failure_propagates(tmp_path):
    from salmon.modules.mjo.tasks import ComputeMJOIndices

    with patch("salmon.modules.mjo.native.load_obs_grid"):
        task = ComputeMJOIndices(Context(DATE, "MJO"), {"parallel": True})
    config = {"mogreps": {"processed": str(tmp_path), "archive": str(tmp_path)}}
    with (
        patch("salmon.modules.mjo.tasks.load_global_config", return_value=config),
        patch("salmon.modules.mjo.tasks.Reference.load"),
        patch.object(task, "_load_analysis_cubes", return_value={}),
        patch("salmon.modules.mjo.native.concurrent.futures.ProcessPoolExecutor") as pool,
    ):
        pool.return_value.__enter__.return_value.submit.return_value.result.side_effect = (
            RuntimeError("member failed")
        )
        with pytest.raises(RuntimeError, match="member failed"):
            task.run()


@pytest.mark.parametrize("parallel", [False, True])
def test_eqwaves_member_failure_propagates(parallel):
    from salmon.modules.eqwaves.tasks import ComputeEqWavesIndices

    task = ComputeEqWavesIndices(Context(DATE, "EqWaves"), {"parallel": parallel})
    with (
        patch.object(task, "_init_config_values"),
        patch("salmon.modules.eqwaves.tasks.create_latlon_grid"),
        patch.object(task, "_ensure_analysis_history"),
        patch.object(task, "_generate_members", return_value=(["000"], ["000"])),
        patch.object(task, "_process_member", side_effect=RuntimeError("wave failed")),
    ):
        with pytest.raises(RuntimeError, match="wave failed"):
            task.run()


def test_eqwaves_missing_inputs_do_not_publish_date(tmp_path):
    from salmon.modules.eqwaves.tasks import DisplayEqWavesMaps

    task = DisplayEqWavesMaps(Context(DATE, "EqWaves"), {})
    task.config_values = {
        "model": "mogreps",
        "mogreps_forecast_processed_dir": str(tmp_path / "missing"),
        "mogreps_plot_ens": str(tmp_path / "plots"),
    }
    with pytest.raises(FileNotFoundError, match="precipitation"):
        task.run()
    assert not list(tmp_path.rglob("*dates.json"))


def test_eqwaves_missing_wave_probability_does_not_publish_date(tmp_path):
    from salmon.modules.eqwaves.tasks import DisplayEqWavesMaps

    task = DisplayEqWavesMaps(Context(DATE, "EqWaves"), {})
    config = {"mogreps": {"processed": str(tmp_path), "plots": str(tmp_path)}}
    with patch("salmon.modules.eqwaves.tasks.load_global_config", return_value=config):
        task._init_config_values()
    source = tmp_path / "eqwaves" / "20261201_00"
    source.mkdir()
    (source / "precipitation_amount_combined_20261201_00Z_000.nc").touch()
    with (
        patch.object(task, "read_compute_ensemble_prob", side_effect=[object(), object(), None, None, None, None]),
        patch.object(task, "create_dates_dt", return_value=[DATE] * 45),
    ):
        with pytest.raises(ValueError, match="wave probability"):
            task.run()
    assert not list(tmp_path.rglob("*dates.json"))


def test_monsoon_configured_members_exclude_later_cycle_files(tmp_path):
    import iris.coords
    import iris.cube
    from salmon.modules.indices.tasks import DisplayMonsoonIndices

    raw = tmp_path / "raw"
    for member in range(36):
        directory = raw / "20261201" / f"{member:03d}"
        directory.mkdir(parents=True)
        for lead in range(0, 169, 24):
            (directory / f"englaa_pd{lead:03d}.pp").touch()
    cube = iris.cube.Cube(
        np.ones((8, 5, 8)), long_name="wind", units="m s-1",
        dim_coords_and_dims=[
            (iris.coords.DimCoord(range(0, 169, 24), standard_name="forecast_period", units="hours"), 0),
            (iris.coords.DimCoord([4, 5, 6, 10, 15], standard_name="latitude", units="degrees"), 1),
            (iris.coords.DimCoord([90, 100, 102.5, 105, 107, 110, 115, 130],
                                 standard_name="longitude", units="degrees"), 2),
        ],
    )
    config = {"mogreps": {"raw": str(raw), "processed": str(tmp_path), "plots": str(tmp_path)}}
    task = DisplayMonsoonIndices(Context(DATE, "Monsoon"), {"members": 18})
    with (
        patch("salmon.modules.indices.tasks.load_global_config", return_value=config),
        patch.object(task, "read_winds_correctly", side_effect=lambda *args, **kwargs: cube.copy()),
    ):
        task.run()
    results = pd.read_csv(tmp_path / "indices" / "20261201" / "indices_20261201.csv")
    assert len(results) == 18 * 8
    assert results["realization"].max() == 17
    index = tmp_path / "indices" / "plot_ens" / "mogreps_indices_plot_dates.json"
    assert json.loads(index.read_text()) == ["20261201"]
