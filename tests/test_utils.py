"""
Tests for SALMON utility modules:
  - salmon.utils.config   (load_global_config, expand_env_vars)
  - salmon.utils.cube     (subset_seasia, create_latlon_grid, remove_um_version)
  - salmon.utils.calculus (differentiate, cube_delta)
"""
import os
import textwrap
import tempfile
import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestDailyPrecipitation:
    def _cube(self, points, values, units="m", bounds=None):
        import iris.coords
        import iris.cube

        time = iris.coords.DimCoord(
            points, standard_name="time", units="hours since 2026-11-08 00:00:00",
            bounds=bounds,
        )
        return iris.cube.Cube(
            np.asarray(values, dtype=float), units=units,
            dim_coords_and_dims=[(time, 0)],
        )

    def test_cumulative_metres_become_complete_utc_day_mm(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([12, 24, 36, 48, 60, 72], [0, .002, .004, .006, .008, .010])
        daily = daily_precipitation(cube)
        np.testing.assert_allclose(daily.data, [4, 4])
        assert str(daily.units) == "mm"
        np.testing.assert_allclose(np.diff(daily.coord("time").bounds), 24)
        assert daily.cell_methods[0].method == "sum"

    def test_missing_cumulative_boundary_is_rejected(self):
        from salmon.utils.precipitation import daily_precipitation

        with pytest.raises(ValueError, match="boundary"):
            daily_precipitation(self._cube([24, 72], [.002, .010]))

    def test_interval_rates_are_integrated_not_summed(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([27, 33, 39, 45], [2, 2, 2, 2], "mm hour-1",
                          [[24, 30], [30, 36], [36, 42], [42, 48]])
        daily = daily_precipitation(cube, "rate", end_hours=[cube.coord("time").units.convert(48, "hours since 1970-01-01")])
        np.testing.assert_allclose(daily.data, 48)

    @pytest.mark.parametrize("units,values", [
        ("mm", [2, 6]), ("kg m-2", [2, 6]), ("m", [.002, .006]),
    ])
    def test_equivalent_amount_units(self, units, values):
        from salmon.utils.precipitation import daily_precipitation

        result = daily_precipitation(self._cube([24, 48], values, units))
        np.testing.assert_allclose(result.data, [4])
        assert result.coord_dims("time") == (0,)

    def test_interval_amounts_auto_select_first_complete_day(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([3, 9, 15, 21], [1, 2, 3, 4], "mm",
                          [[0, 6], [6, 12], [12, 18], [18, 24]])
        np.testing.assert_allclose(daily_precipitation(cube, "interval").data, [10])

    @pytest.mark.parametrize("bounds", [
        [[0, 6], [6, 12], [18, 24]],
        [[0, 12], [6, 18], [18, 24]],
    ])
    def test_missing_or_overlapping_intervals_are_rejected(self, bounds):
        from salmon.utils.precipitation import UTC_HOURS, daily_precipitation

        cube = self._cube([3, 12, 21], [1, 1, 1], "mm", bounds)
        end = cube.coord("time").units.convert(24, UTC_HOURS)
        with pytest.raises(ValueError, match="intervals"):
            daily_precipitation(cube, "interval", [end])

    def test_accumulation_reset_is_rejected(self):
        from salmon.utils.precipitation import daily_precipitation

        with pytest.raises(ValueError, match="Negative"):
            daily_precipitation(self._cube([24, 48], [.006, .002]))

    def test_changed_accumulation_origin_is_rejected(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([12, 36], [.002, .006], bounds=[[0, 24], [24, 48]])
        with pytest.raises(ValueError, match="origin"):
            daily_precipitation(cube)

    def test_masked_cells_and_tiny_negatives(self):
        from salmon.utils.precipitation import daily_precipitation, json_grid

        cube = self._cube([24, 48], [1, 1 - 1e-6], "mm")
        np.testing.assert_allclose(daily_precipitation(cube).data, [0])
        cube.data = np.ma.array([1., 2.], mask=[False, True])
        assert json_grid(daily_precipitation(cube).data) == [None]

    def test_flux_in_mass_units(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([12], [1 / 86400], "kg m-2 s-1", [[0, 24]])
        np.testing.assert_allclose(daily_precipitation(cube, "rate").data, [1])

    def test_unknown_units_and_missing_rate_bounds_are_rejected(self):
        from salmon.utils.precipitation import daily_precipitation

        with pytest.raises(ValueError, match="units"):
            daily_precipitation(self._cube([24, 48], [1, 2], "K"))
        with pytest.raises(ValueError, match="bounds"):
            daily_precipitation(self._cube([24, 48], [1, 2], "mm hour-1"), "rate")

    def test_wind_windows_match_precipitation(self):
        from salmon.utils.precipitation import UTC_HOURS, daily_wind

        cube = self._cube([30, 36, 42, 48], [1, 2, 3, 4], "m s-1")
        end = cube.coord("time").units.convert(48, UTC_HOURS)
        result = daily_wind(cube, [end])
        np.testing.assert_allclose(result.data, [2.5])
        with pytest.raises(ValueError, match="wind sample"):
            daily_wind(cube[:-1], [end])

    def test_gpm_daily_values_are_not_multiplied(self):
        import datetime
        import iris.util
        from salmon.utils.precipitation import normalise_daily_observation, product_period

        cube = self._cube([12], [25], "mm day-1", [[0, 24 - 1 / 3600]])[0]
        date = datetime.datetime(2026, 11, 8)
        result = normalise_daily_observation(cube, date)
        np.testing.assert_allclose(result.data, 25)
        period = product_period(result, 0, date)
        assert period["valid_from_utc"] == "2026-11-08T00:00:00Z"
        assert period["valid_to_utc"] == "2026-11-09T00:00:00Z"
        assert period["lead_hours"] == 24

    def test_gpm_dashboard_json_exports_daily_mean_grid(self, tmp_path):
        import datetime
        import json
        import iris.coords
        import iris.cube
        from salmon.core.context import Context
        from salmon.modules.coldsurge.gpm_tasks import DisplayGPMColdSurgeMaps
        from salmon.utils.precipitation import normalise_daily_observation

        date = datetime.datetime(2026, 12, 8)
        time = iris.coords.DimCoord(
            [12], standard_name="time",
            units="hours since 2026-12-08 00:00:00",
            bounds=[[0, 24 - 1 / 3600]],
        )
        latitude = iris.coords.DimCoord([-5, 5], standard_name="latitude", units="degrees")
        longitude = iris.coords.DimCoord([100, 110], standard_name="longitude", units="degrees")
        source = iris.cube.Cube(
            np.ma.array([[[1., 2.], [3., 4.]]], mask=[[[False, True], [False, False]]]),
            units="mm day-1",
            dim_coords_and_dims=[(time, 0), (latitude, 1), (longitude, 2)],
        )
        cube = normalise_daily_observation(source, date)
        task = DisplayGPMColdSurgeMaps(Context(date, "Cold Surge Forecast"), {})
        task.config_values = {"gpm_cs_plot_ens": str(tmp_path)}

        task.export_gpm_ensemble_mean_json(cube, date)

        output = json.loads(
            (tmp_path / "json_ensmean" / "20261208" /
             "Cold_surge_GPM_EnsMean_20261208.json").read_text()
        )
        assert output["model"] == "gpm"
        assert output["forecast_start"] == "20261208"
        assert output["products"][0]["lead_hours"] == 24
        assert output["products"][0]["valid_to"] == "20261209"
        assert output["products"][0]["grid_shape"] == [2, 2]
        assert output["products"][0]["precip_mean_flat"] == [1., None, 3., 4.]

    @pytest.mark.parametrize("boundary_dtype", [np.int64, np.float64])
    def test_daily_wind_classic_netcdf_roundtrip(self, tmp_path, boundary_dtype):
        import datetime
        import iris
        import iris.coords
        from salmon.utils.precipitation import UTC_HOURS, daily_wind, forecast_day_ends

        date = datetime.datetime(2026, 11, 8)
        points = np.arange(24, 169, 6)
        cube = self._cube(points, np.ones(len(points)), "m s-1")
        cube.add_aux_coord(iris.coords.AuxCoord(
            cube.coord("time").units.convert(12, UTC_HOURS),
            standard_name="forecast_reference_time", units=UTC_HOURS,
        ))
        ends = forecast_day_ends(date).astype(boundary_dtype)
        daily = daily_wind(cube, ends)
        for name in ("time", "forecast_period"):
            assert daily.coord(name).points.dtype == np.dtype("float64")
            assert daily.coord(name).bounds.dtype == np.dtype("float64")
        path = tmp_path / "daily_wind.nc"
        iris.save(daily, str(path), netcdf_format="NETCDF4_CLASSIC")
        loaded = iris.load_cube(str(path))
        np.testing.assert_array_equal(loaded.data, daily.data)
        np.testing.assert_array_equal(loaded.coord("time").bounds, daily.coord("time").bounds)
        np.testing.assert_array_equal(loaded.coord("forecast_period").bounds, daily.coord("forecast_period").bounds)

    def test_partial_gpm_day_is_rejected(self):
        import datetime
        from salmon.utils.precipitation import normalise_daily_observation

        cube = self._cube([6], [25], "mm day-1", [[0, 12]])[0]
        with pytest.raises(ValueError, match="complete"):
            normalise_daily_observation(cube, datetime.datetime(2026, 11, 8))

    def test_obsolete_plot_cleanup_is_date_and_product_scoped(self, tmp_path):
        import datetime
        from salmon.utils.precipitation import daily_precipitation, remove_obsolete_daily_plots

        daily = daily_precipitation(self._cube([24, 48], [2, 6], "mm"))
        obsolete = tmp_path / "Cold_surge_EnsMean_20261108_T0h.html"
        retained = tmp_path / "Cold_surge_EnsMean_20261108_T48h.html"
        unrelated = tmp_path / "Cold_surge_EnsMean_20261107_T0h.html"
        for path in (obsolete, retained, unrelated):
            path.write_text("test")
        remove_obsolete_daily_plots(tmp_path, datetime.datetime(2026, 11, 8), daily, "Cold_surge_EnsMean")
        assert not obsolete.exists()
        assert retained.exists() and unrelated.exists()

    def test_mogreps_cycles_share_utc_endpoints(self):
        from salmon.modules.coldsurge.mogreps_tasks import utc_forecast_steps

        for cycle in (12, 18):
            absolute = np.asarray(utc_forecast_steps(cycle)) + cycle
            np.testing.assert_array_equal(absolute, np.arange(24, 169, 6))

    def test_gpm_task_imports(self):
        from salmon.modules.coldsurge.gpm_tasks import DisplayGPMColdSurgeMaps

        assert callable(DisplayGPMColdSurgeMaps.run)

    def test_ifs_known_local_parameter_restores_metres(self):
        import iris.cube
        from salmon.modules.coldsurge.ifs_tasks import ComputeIFSColdSurgeIndices, VAR_SPECS

        cube = self._cube([24, 48], [.002, .006], "unknown")
        cube.attributes["GRIB_PARAM"] = "GRIB1:t128c098n228"
        task = ComputeIFSColdSurgeIndices(MagicMock(), {})
        with patch("salmon.modules.coldsurge.ifs_tasks.grib_precipitation_tolerance", return_value=.01), patch(
            "salmon.modules.coldsurge.ifs_tasks.iris.load", return_value=iris.cube.CubeList([cube]),
        ):
            result = task._build_cube_from_stream({"tp": "test.grib"}, "precip", VAR_SPECS["precip"])
        assert str(result.units) == "m"

    def test_packing_roundoff_does_not_hide_larger_resets(self):
        from salmon.utils.precipitation import daily_precipitation

        cube = self._cube([24, 48], [1, .993], "mm")
        np.testing.assert_allclose(daily_precipitation(cube, roundoff_tolerance_mm=.008).data, [0])
        cube.data = np.array([1., .98])
        with pytest.raises(ValueError, match="Negative"):
            daily_precipitation(cube, roundoff_tolerance_mm=.008)

    def test_ifs_unknown_parameter_does_not_guess_units(self):
        import iris.cube
        from salmon.modules.coldsurge.ifs_tasks import ComputeIFSColdSurgeIndices, VAR_SPECS

        cube = self._cube([24, 48], [2, 6], "unknown")
        task = ComputeIFSColdSurgeIndices(MagicMock(), {})
        with patch("salmon.modules.coldsurge.ifs_tasks.iris.load", return_value=iris.cube.CubeList([cube])):
            with pytest.raises(ValueError, match="units"):
                task._build_cube_from_stream({"tp": "test.grib"}, "precip", VAR_SPECS["precip"])

    def test_mogreps_cycle_merge_preserves_shared_days(self):
        import datetime
        import iris.coords
        import iris.cube
        from salmon.core.context import Context
        from salmon.modules.coldsurge.mogreps_tasks import ComputeMogrepsColdSurgeIndices
        from salmon.utils.precipitation import UTC_HOURS, product_period

        date = datetime.datetime(2026, 11, 8)
        task = ComputeMogrepsColdSurgeIndices(Context(date=date, recipe_name="test"), {})
        members = iris.cube.CubeList()
        for member, cycle in enumerate((12, 18)):
            ends = np.arange(24, 169, 6)
            bounds = np.column_stack([np.full(len(ends), cycle - 3), ends])
            cube = self._cube(np.mean(bounds, axis=1), ends - cycle + 3, "kg m-2")
            time = iris.coords.AuxCoord.from_coord(cube.coord("time"))
            time.bounds = bounds
            cube.remove_coord("time")
            cube.add_aux_coord(time, 0)
            cube.add_aux_coord(iris.coords.AuxCoord(
                cube.coord("time").units.convert(cycle, UTC_HOURS),
                standard_name="forecast_reference_time", units=UTC_HOURS,
            ))
            with patch("salmon.modules.coldsurge.mogreps_tasks.iris.load_cube", return_value=cube):
                with patch.object(iris.cube.Cube, "intersection", return_value=cube):
                    result = task._read_mogreps_precip_correctly(["test.pp"])
            task._normalise_for_merge(result, date)
            result.add_aux_coord(iris.coords.AuxCoord(member, standard_name="realization"))
            members.append(result)
        merged = members.merge_cube()
        np.testing.assert_allclose(merged.data, np.full((2, 6), 24))
        np.testing.assert_allclose(merged.coord("forecast_period").points, np.arange(48, 169, 24))
        assert merged.coord_dims("source_forecast_reference_time") == (0,)
        assert product_period(merged, 0, date)["valid_from_utc"] == "2026-11-09T00:00:00Z"

    def test_previous_cycle_day_prepends_t24_utc_day(self, tmp_path):
        import datetime
        import iris
        import iris.coords
        import iris.cube
        from salmon.core.context import Context
        from salmon.modules.coldsurge import mogreps_tasks as mt
        from salmon.utils.precipitation import UTC_HOURS, product_period

        date = datetime.datetime(2026, 11, 8)
        task = mt.ComputeMogrepsColdSurgeIndices(
            Context(date=date, recipe_name="test"), {"previous_cycle_day": True},
        )
        task.config_values = {"model": "mogreps", "raw_dir": str(tmp_path / "raw"),
                              "cs_processed_dir": str(tmp_path / "out")}
        members = ["000", "018"]
        for day, steps in ((date, mt.utc_forecast_steps), (date - datetime.timedelta(days=1), mt.previous_cycle_steps)):
            for mem in members:
                folder = tmp_path / "raw" / f"{day:%Y%m%d}" / mem
                folder.mkdir(parents=True)
                for fct in steps(12 if mem == "000" else 18):
                    (folder / f"englaa_pd{fct:03d}.pp").write_text("")

        def load(files, _name):
            day = datetime.datetime.strptime(files[0].split("/")[-3], "%Y%m%d")
            cycle = 12 if "/000/" in files[0] else 18
            ref = UTC_HOURS.date2num(day) + cycle
            steps = np.array([int(f[-6:-3]) for f in files], dtype=float)
            cube = self._cube(steps, steps * (2 if day == date else 1), "kg m-2")
            cube.coord("time").units = UTC_HOURS
            cube.coord("time").points = ref + steps
            cube.add_aux_coord(iris.coords.AuxCoord(ref, standard_name="forecast_reference_time", units=UTC_HOURS))
            return cube

        with patch.object(mt, "VAR_SPECS", {"precip": mt.VAR_SPECS["precip"]}), \
                patch.object(mt.iris, "load_cube", side_effect=load), \
                patch.object(iris.cube.Cube, "intersection", lambda cube, **_: cube):
            task.process_forecast_data(date, members)
        result = iris.load_cube(str(tmp_path / "out" / "precip" / "precip_ColdSurge_24h_allMember_20261108.nc"))

        np.testing.assert_allclose(result.data, [[24] + [48] * 6] * 2)
        periods = [product_period(result, i, date) for i in range(7)]
        assert [p["lead_hours"] for p in periods] == list(range(24, 169, 24))
        assert periods[0]["valid_from_utc"] == "2026-11-08T00:00:00Z"
        source = result.coord("source_forecast_reference_time").points
        assert source.shape == (2, 7)
        assert UTC_HOURS.num2date(source[1, 0]) == datetime.datetime(2026, 11, 7, 18)
        assert UTC_HOURS.num2date(source[1, 1]) == datetime.datetime(2026, 11, 8, 18)

    def test_ifs_aggregation_preserves_realization_dimension(self):
        import datetime
        import iris.coords
        from salmon.core.context import Context
        from salmon.modules.coldsurge.ifs_tasks import ComputeIFSColdSurgeIndices

        date = datetime.datetime(2026, 11, 8)
        cube = self._cube(np.arange(18, 181, 6), np.arange(6, 169, 6) / 1000)
        cube.add_aux_coord(iris.coords.AuxCoord(
            np.arange(6, 169, 6), standard_name="forecast_period", units="hours",
        ), 0)
        cube.add_aux_coord(iris.coords.AuxCoord(0, standard_name="realization"))
        other = cube.copy()
        other.coord("realization").points = [1]
        import iris.cube
        ensemble = iris.cube.CubeList([cube, other]).merge_cube()
        task = ComputeIFSColdSurgeIndices(Context(date=date, recipe_name="test"), {})
        result = task._aggregate_to_daily(ensemble, "precip")
        np.testing.assert_allclose(result.data, np.full((2, 6), 24))
        np.testing.assert_array_equal(result.coord("realization").points, [0, 1])

    @pytest.mark.parametrize("model", ["mogreps", "ifs"])
    def test_dashboard_exports_use_utc_totals_and_inclusive_thresholds(self, tmp_path, model):
        import datetime
        import json
        import iris.coords
        import iris.cube
        from salmon.core.context import Context
        from salmon.modules.coldsurge.ifs_tasks import DisplayIFSColdSurgeMaps
        from salmon.modules.coldsurge.mogreps_tasks import DisplayMogrepsColdSurgeMaps
        from salmon.utils.precipitation import PROCESSING_VERSION

        time = iris.coords.DimCoord(
            np.arange(36, 157, 24), standard_name="time",
            units="hours since 2026-11-08 00:00:00",
            bounds=np.column_stack([np.arange(24, 145, 24), np.arange(48, 169, 24)]),
        )
        values = np.ma.array(np.full((2, 6, 2, 2), 24.), mask=False)
        values.mask[:, 0, 0, 0] = True
        precip = iris.cube.Cube(
            values, standard_name="lwe_thickness_of_precipitation_amount", units="mm",
            dim_coords_and_dims=[
                (iris.coords.DimCoord([0, 1], standard_name="realization"), 0),
                (time, 1),
                (iris.coords.DimCoord([-5, 15], standard_name="latitude", units="degrees"), 2),
                (iris.coords.DimCoord([100, 120], standard_name="longitude", units="degrees"), 3),
            ], attributes={"daily_processing_version": PROCESSING_VERSION},
        )
        precip.add_aux_coord(iris.coords.AuxCoord(
            np.arange(48, 169, 24), standard_name="forecast_period", units="hours",
        ), 1)
        wind = precip.copy(data=np.zeros(precip.shape))
        wind.rename("x_wind")
        wind.units = "m s-1"
        date = datetime.datetime(2026, 11, 8)
        task_class = DisplayMogrepsColdSurgeMaps if model == "mogreps" else DisplayIFSColdSurgeMaps
        task = task_class(Context(date=date, recipe_name="test"), {})
        task.config_values = {
            "model": model,
            f"{model}_cs_plot_prob": str(tmp_path),
            f"{model}_cs_json_ensmean": str(tmp_path),
        }
        with patch.object(task, "_load_required_cubes", return_value=(precip, wind, wind, wind)):
            with patch.object(task, "cold_surge_probabilities", return_value=(np.zeros(6), np.zeros(6))):
                task.export_forecast_probability_precip_json(date, [24])
                task.export_forecast_ensemble_mean_json(date)
        outputs = [json.loads(path.read_text()) for path in (tmp_path / "20261108").glob("*.json")]
        assert len(outputs) == 2
        for output in outputs:
            assert output["precipitation_units"] == "mm/day"
            assert output["products"][0]["valid_from_utc"] == "2026-11-09T00:00:00Z"
            assert output["products"][0]["lead_hours"] == 48
            assert len(output["products"]) == 6
        probability = next(output for output in outputs if "threshold_mm_day" in output["products"][0])
        assert probability["products"][0]["probability_flat"] == [None, 1., 1., 1.]
        mean = next(output for output in outputs if "variable" in output)
        assert mean["products"][0]["precip_mean_flat"] == [None, 24., 24., 24.]


# ---------------------------------------------------------------------------
# Config utils
# ---------------------------------------------------------------------------
class TestConfig:
    """Tests for salmon.utils.config"""

    def test_expand_env_vars_string(self):
        from salmon.utils.config import expand_env_vars
        os.environ["_TEST_SALMON_VAR"] = "/some/path"
        result = expand_env_vars("$_TEST_SALMON_VAR/data")
        assert result == "/some/path/data"

    def test_expand_env_vars_dict(self):
        from salmon.utils.config import expand_env_vars
        os.environ["_SALMON_ROOT"] = "/root"
        data = {"path": "$_SALMON_ROOT/subdir", "count": 5}
        result = expand_env_vars(data)
        assert result["path"] == "/root/subdir"
        assert result["count"] == 5  # non-string unchanged

    def test_expand_env_vars_list(self):
        from salmon.utils.config import expand_env_vars
        os.environ["_SALMON_X"] = "expanded"
        result = expand_env_vars(["$_SALMON_X", "plain"])
        assert result == ["expanded", "plain"]

    def test_expand_env_vars_nested(self):
        from salmon.utils.config import expand_env_vars
        os.environ["_SALMON_DEEP"] = "deep_value"
        data = {"outer": {"inner": "$_SALMON_DEEP"}}
        result = expand_env_vars(data)
        assert result["outer"]["inner"] == "deep_value"

    def test_load_global_config_from_explicit_path(self):
        from salmon.utils.config import load_global_config
        config_content = textwrap.dedent("""\
            analysis:
              raw: /tmp/raw
              processed: /tmp/processed
            global:
              forecast_out_dir: /tmp/out
        """)
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write(config_content)
            tmp = f.name
        try:
            cfg = load_global_config(config_path=tmp)
            assert cfg["analysis"]["raw"] == "/tmp/raw"
            assert cfg["global"]["forecast_out_dir"] == "/tmp/out"
        finally:
            os.unlink(tmp)

    def test_load_global_config_returns_empty_when_no_file(self):
        from salmon.utils.config import load_global_config
        cfg = load_global_config(config_path="/nonexistent/path/salmon_config.yaml")
        assert cfg == {}

    def test_load_global_config_expands_env_vars(self):
        from salmon.utils.config import load_global_config
        os.environ["_SALMON_TEST_DIR"] = "/expanded_dir"
        config_content = "analysis:\n  raw: $_SALMON_TEST_DIR/raw\n"
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write(config_content)
            tmp = f.name
        try:
            cfg = load_global_config(config_path=tmp)
            assert cfg["analysis"]["raw"] == "/expanded_dir/raw"
        finally:
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# Cube utils (no file I/O — use in-memory iris cubes)
# ---------------------------------------------------------------------------
class TestCubeUtils:
    """Tests for salmon.utils.cube (non-I/O functions)"""

    def _make_simple_cube(self, lat_range=(-90, 90), lon_range=(0, 357.5)):
        """Helper: build a tiny 2D cube with lat/lon coords.

        Longitude spans 0–357.5° (not 360) with circular=True so that
        iris's cube.intersection() works correctly on global grids.
        """
        import iris
        import iris.coords

        lats = np.linspace(lat_range[0], lat_range[1], 7)
        lons = np.linspace(lon_range[0], lon_range[1], 13)
        data = np.ones((len(lats), len(lons)))

        lat_coord = iris.coords.DimCoord(lats, standard_name="latitude", units="degrees")
        lon_coord = iris.coords.DimCoord(
            lons, standard_name="longitude", units="degrees", circular=True
        )
        lat_coord.guess_bounds()
        lon_coord.guess_bounds()

        cube = iris.cube.Cube(
            data,
            dim_coords_and_dims=[(lat_coord, 0), (lon_coord, 1)],
        )
        return cube

    def test_remove_um_version_removes_attribute(self):
        from salmon.utils.cube import remove_um_version
        import iris
        # Pass attributes at construction time to avoid iris 3.14's lazy
        # fileformats import triggered by cube.attributes.__setitem__
        cube = iris.cube.Cube(
            np.zeros((3, 3)),
            attributes={"um_version": "11.1", "other": "keep"},
        )
        remove_um_version(cube, None, "dummy_file")
        assert "um_version" not in cube.attributes
        assert cube.attributes.get("other") == "keep"

    def test_remove_um_version_no_attribute_is_safe(self):
        from salmon.utils.cube import remove_um_version
        import iris
        cube = iris.cube.Cube(np.zeros((3, 3)))
        # Should not raise
        remove_um_version(cube, None, "dummy_file")

    def test_subset_seasia_restricts_domain(self):
        from salmon.utils.cube import subset_seasia, create_latlon_grid
        # Use create_latlon_grid (1° spacing) so grid points align with the SE
        # Asia boundaries (-10 to 25 lat, 85 to 145 lon) exactly.
        global_grid = create_latlon_grid()   # 1° global grid
        sea_cube = subset_seasia(global_grid)
        # All lat points must lie within the SE Asia window
        assert sea_cube.coord("latitude").points.min() >= -10
        assert sea_cube.coord("latitude").points.max() <= 25
        assert sea_cube.coord("longitude").points.min() >= 85
        assert sea_cube.coord("longitude").points.max() <= 145
        # Subsetting must have actually reduced the domain
        assert sea_cube.shape[0] < global_grid.shape[0]
        assert sea_cube.shape[1] < global_grid.shape[1]


    def test_create_latlon_grid_default(self):
        from salmon.utils.cube import create_latlon_grid
        grid = create_latlon_grid()
        assert "latitude" in [c.standard_name for c in grid.coords()]
        assert "longitude" in [c.standard_name for c in grid.coords()]
        # Should be 2D (lat, lon)
        assert grid.ndim == 2

    def test_create_latlon_grid_custom_spacing(self):
        from salmon.utils.cube import create_latlon_grid
        grid = create_latlon_grid(
            latitudes=(-10, 10), longitudes=(0, 30), spacing=2.5
        )
        lats = grid.coord("latitude").points
        assert lats[0] >= -10 and lats[-1] <= 10

    def test_create_latlon_grid_data_all_zeros(self):
        from salmon.utils.cube import create_latlon_grid
        grid = create_latlon_grid()
        assert np.all(grid.data == 0)


# ---------------------------------------------------------------------------
# Calculus utils
# ---------------------------------------------------------------------------
class TestCalculus:
    """Tests for salmon.utils.calculus"""

    def _make_1d_cube(self, values, coord_name="longitude", units="degrees"):
        """Build a simple 1-D cube for differentiation tests."""
        import iris
        import iris.coords
        arr = np.array(values, dtype=float)
        coord_points = np.linspace(0, 10 * (len(arr) - 1), len(arr))
        coord = iris.coords.DimCoord(coord_points, standard_name=coord_name, units=units)
        coord.guess_bounds()
        cube = iris.cube.Cube(arr, dim_coords_and_dims=[(coord, 0)])
        return cube

    def test_differentiate_linear_function(self):
        """d/dx of a linear function y = 2x should give constant ~2."""
        from salmon.utils.calculus import differentiate
        # 5-point linear function: y = 2x where x = 0, 10, 20, 30, 40
        values = [0.0, 20.0, 40.0, 60.0, 80.0]
        cube = self._make_1d_cube(values)
        dcube = differentiate(cube, "longitude")
        # All derivative values should be ≈ 2.0
        np.testing.assert_allclose(dcube.data, 2.0, rtol=1e-5)

    def test_cube_delta_output_shape(self):
        """cube_delta should return an array one shorter than input along the diff axis."""
        from salmon.utils.calculus import cube_delta
        cube = self._make_1d_cube([1.0, 4.0, 9.0, 16.0])
        result = cube_delta(cube, "longitude")
        assert result.shape[0] == len(cube.data) - 1

    def test_cube_delta_values(self):
        """Differences of [1, 4, 9, 16] should be [3, 5, 7]."""
        from salmon.utils.calculus import cube_delta
        cube = self._make_1d_cube([1.0, 4.0, 9.0, 16.0])
        result = cube_delta(cube, "longitude")
        np.testing.assert_allclose(result.data, [3.0, 5.0, 7.0])

    def test_differentiate_renames_cube(self):
        from salmon.utils.calculus import differentiate
        cube = self._make_1d_cube([0.0, 1.0, 2.0])
        cube.rename("air_temperature")
        dcube = differentiate(cube, "longitude")
        assert "derivative_of_air_temperature_wrt_longitude" in dcube.name()
