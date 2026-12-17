import numpy as np
import pandas as pd
import pytest

from eagle.tools import obs_metrics


def test_dewpoint_to_specific_humidity_matches_magnus_formula():
    q = obs_metrics._dewpoint_to_specific_humidity(np.array([273.15, 283.15]), 1013.25)

    np.testing.assert_allclose(q, [3.7605e-3, 7.5678e-3], rtol=1e-4)


@pytest.mark.parametrize(("name", "expected"), [("t", True), ("t2m", False), ("missing", False)])
def test_is_upper_air(name, expected):
    registry = {"conv-adpupa-x": {"t": {}}, "conv-adpsfc-y": {"t": {}, "t2m": {}}}

    assert obs_metrics._is_upper_air(name, registry) is expected


def test_build_variable_map_expands_levels_wind_and_derived_variables():
    config = {"vars_of_interest": ["t", "sh2", "zonal_wind", "10m_wind_speed"]}

    vmap = obs_metrics.build_variable_map(config, levels=[500, 850])

    assert sorted(vmap) == [
        "10m_wind_speed", "2m_specific_humidity", "temperature_500", "temperature_850",
        "zonal_wind_500", "zonal_wind_850",
    ]
    assert vmap["temperature_850"] == {
        "base_name": "temperature", "level": 850, "obs_col": "obs_temperature_850",
        "obs_qc_col": "obs_qc_temperature_850", "unit_conversion": None, "needs_dewpoint_conversion": False,
    }
    assert vmap["2m_specific_humidity"]["level"] is None
    assert vmap["2m_specific_humidity"]["needs_dewpoint_conversion"] is True
    assert vmap["zonal_wind_500"]["obs_wspd_col"] == "obs_wspd_uv_500"
    assert vmap["zonal_wind_500"]["obs_qc_col"] == "obs_qc_uv_500"
    assert vmap["zonal_wind_500"]["wind_component"] == "zonal_wind"
    assert vmap["10m_wind_speed"]["obs_col"] == "obs_wspd_u10m_meridional_wind"
    assert vmap["10m_wind_speed"]["forecast_components"] == {"u": "10m_zonal_wind", "v": "10m_meridional_wind"}


def test_build_variable_map_rejects_unknown_variable():
    with pytest.raises(ValueError, match="not available in any dataset"):
        obs_metrics.build_variable_map({"vars_of_interest": ["nope"]}, levels=[])


def test_apply_qc_filter_masks_values_and_wind_sources_above_threshold():
    df = pd.DataFrame({"obs_t": [1.0, 2.0, 3.0], "qc_t": [np.nan, 2, 3],
                       "wspd": [5.0, 6.0, 7.0], "wdir": [0.0, 90.0, 180.0], "qc_w": [3, 0, 0]})
    vmap = {
        "t": {"obs_col": "obs_t", "obs_qc_col": "qc_t"},
        "u": {"obs_col": "obs_u", "obs_qc_col": "qc_w", "obs_wspd_col": "wspd", "obs_wdir_col": "wdir"},
        "q": {"obs_col": "obs_t", "obs_qc_col": "absent"},
    }

    result = obs_metrics.apply_qc_filter(df, vmap)

    np.testing.assert_array_equal(result["obs_t"], [1.0, 2.0, np.nan])
    np.testing.assert_array_equal(result["wspd"], [np.nan, 6.0, 7.0])
    np.testing.assert_array_equal(result["wdir"], [np.nan, 90.0, 180.0])


def test_derive_wind_components_uses_meteorological_convention():
    df = pd.DataFrame({"wspd": [10.0, 10.0], "wdir": [0.0, 90.0]})
    wind = {"obs_wspd_col": "wspd", "obs_wdir_col": "wdir"}
    vmap = {
        "u": wind | {"obs_col": "obs_u", "wind_component": "zonal_wind"},
        "v": wind | {"obs_col": "obs_v", "wind_component": "meridional_wind"},
        "x": {"obs_col": "obs_x", "obs_wspd_col": "absent", "obs_wdir_col": "wdir", "wind_component": "zonal_wind"},
    }

    result = obs_metrics.derive_wind_components(df, vmap)

    np.testing.assert_allclose(result["obs_u"], [0.0, -10.0], atol=1e-12)
    np.testing.assert_allclose(result["obs_v"], [-10.0, 0.0], atol=1e-12)
    assert "obs_x" not in result


def test_convert_obs_units_applies_configured_conversion_only():
    df = pd.DataFrame({"gp": [98.0665], "t": [280.0]})
    vmap = {"z": {"obs_col": "gp", "unit_conversion": "gp_to_gph"}, "t": {"obs_col": "t", "unit_conversion": None},
            "m": {"obs_col": "absent", "unit_conversion": "gp_to_gph"}}

    result = obs_metrics.convert_obs_units(df, vmap, obs_metrics._get_unit_conversion_funcs(9.80665))

    np.testing.assert_allclose(result["gp"], [10.0])
    assert result["t"].item() == 280.0


def test_convert_dewpoint_to_specific_humidity_uses_level_or_surface_pressure():
    df = pd.DataFrame({"td_850": [283.15], "td_sfc": [283.15], "obs_surface_pressure": [101325.0]})
    vmap = {
        "q_850": {"base_name": "q", "level": 850, "obs_col": "td_850", "needs_dewpoint_conversion": True},
        "q2m": {"base_name": "q2m", "level": None, "obs_col": "td_sfc", "needs_dewpoint_conversion": True},
    }

    result = obs_metrics.convert_dewpoint_to_specific_humidity(df, vmap)

    assert result["td_850"].item() == pytest.approx(obs_metrics._dewpoint_to_specific_humidity(283.15, 850.0))
    assert result["td_sfc"].item() == pytest.approx(obs_metrics._dewpoint_to_specific_humidity(283.15, 1013.25))
    with pytest.raises(ValueError, match="requires 'surface_pressure'"):
        obs_metrics.convert_dewpoint_to_specific_humidity(df.drop(columns="obs_surface_pressure"), vmap)


def test_align_obs_to_forecast_times_uses_half_open_window():
    times = pd.to_datetime(["2024-01-01T11:30", "2024-01-01T12:29", "2024-01-01T12:30"], utc=True)
    df = pd.DataFrame({"OBS_TIMESTAMP": times, "value": [0, 1, 2]})
    forecast_times = np.array(["2024-01-01T12:00", "2024-01-01T18:00"], dtype="datetime64[ns]")

    result = obs_metrics.align_obs_to_forecast_times(df, forecast_times, pd.Timedelta("30min"))

    assert list(result) == [pd.Timestamp("2024-01-01T12:00", tz="UTC")]
    assert result[pd.Timestamp("2024-01-01T12:00", tz="UTC")]["value"].tolist() == [0, 1]


@pytest.mark.parametrize(
    ("forecast", "obs", "expected"),
    [
        ([2.0, 3.0, 4.0], [1.0, 2.0, 3.0], {"rmse": 1.0, "mae": 1.0, "bias": 1.0, "count": 3}),
        ([0.0, 3.0, np.nan], [1.0, 0.0, 1.0], {"rmse": np.sqrt(5), "mae": 2.0, "bias": 1.0, "count": 2}),
        ([np.nan], [1.0], {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "count": 0}),
    ],
)
def test_compute_metrics_single(forecast, obs, expected):
    result = obs_metrics._compute_metrics_single(np.array(forecast), np.array(obs))

    assert result == pytest.approx(expected, nan_ok=True)


def test_compute_obs_metrics_deterministic_adds_time_dim():
    vtime = np.datetime64("2024-01-01T12")

    result = obs_metrics.compute_obs_metrics(np.array([2.0]), np.array([1.0]), vtime)

    assert result["rmse"].dims == ("time",)
    assert result["time"].values[0] == vtime


def test_compute_obs_metrics_ensemble_values():
    forecast = np.array([[1.0, 3.0, np.nan], [3.0, 5.0, 9.0]])  # NaN in any member drops the obs
    obs = np.array([2.0, 4.0, 0.0])

    result = obs_metrics.compute_obs_metrics(forecast, obs, np.datetime64("2024-01-01T12")).isel(time=0)

    np.testing.assert_allclose(result["rmse"], [1.0, 1.0])
    np.testing.assert_allclose(result["bias"], [-1.0, 1.0])
    assert result["count"] == result["count_ensmean"] == 2
    assert result["rmse_ensmean"] == 0.0
    assert result["spread"] == 1.0
    assert result["fcrps"] == 0.5


def test_compute_obs_metrics_ensemble_all_nan():
    result = obs_metrics.compute_obs_metrics(np.full((2, 2), np.nan), np.ones(2), np.datetime64("2024-01-01"))

    assert result["count"].item() == 0
    assert np.isnan(result["spread"].item())
    assert np.isnan(result["fcrps"].item())


def test_parse_subregions_defaults_and_wraps_longitude():
    config = {"subregions": {"tropics": {"latitude": [-23, 23]}, "atlantic": {"longitude": [-80, 0]}}}

    assert obs_metrics._parse_subregions(config) == {
        "tropics": {"latitude": (-23, 23), "longitude": (0, 359.99)},
        "atlantic": {"latitude": (-90, 90), "longitude": (280, 0)},
    }
    with pytest.raises(ValueError, match="at least"):
        obs_metrics._parse_subregions({"subregions": {"empty": {}}})


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"latitude": (-45, 45), "longitude": (0, 360)}, [True, True, True, False]),
        ({"latitude": (-90, 90), "longitude": (45, 135)}, [False, True, False, False]),
        ({"latitude": (-90, 90), "longitude": (350, 10)}, [True, False, True, False]),  # wraps through 0
    ],
)
def test_subregion_mask_and_filter(bounds, expected):
    df = pd.DataFrame({"LAT": [0, 30, 0, 60], "LON": [10, 90, 350, 180]})

    np.testing.assert_array_equal(obs_metrics._subregion_mask(df, bounds), expected)
    assert obs_metrics._filter_obs_by_subregion(df, bounds).index.tolist() == list(np.flatnonzero(expected))
