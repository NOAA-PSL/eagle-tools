import csv
import json

import numpy as np
import pytest
import xarray as xr

from eagle.tools import performance_plot_utils as plot_utils


def test_load_config_expands_nested_path_values(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    config_path = tmp_path / "plot.json"
    config_path.write_text(
        json.dumps(
            {
                "output_path": "$DATA_ROOT/output",
                "models": {"candidate": {"path": "$DATA_ROOT/model"}},
                "label": "$DATA_ROOT remains unchanged",
            }
        )
    )

    config = plot_utils.load_config(str(config_path))

    assert config["output_path"] == str(tmp_path / "output")
    assert config["models"]["candidate"]["path"] == str(tmp_path / "model")
    assert config["label"] == "$DATA_ROOT remains unchanged"


def test_load_config_requires_pyyaml_for_yaml_files(tmp_path, monkeypatch):
    config_path = tmp_path / "plot.yaml"
    config_path.write_text("metric: rmse\n")
    monkeypatch.setattr(plot_utils, "yaml", None)

    with pytest.raises(ModuleNotFoundError, match="PyYAML is required"):
        plot_utils.load_config(str(config_path))


def test_get_output_path_prefers_plot_setting_and_creates_directory(tmp_path):
    output = tmp_path / "plot-output"

    result = plot_utils.get_output_path(
        {"output_path": str(tmp_path / "config-output")},
        {"output_path": str(output)},
    )

    assert result == output
    assert output.is_dir()


def test_get_model_path_uses_model_path_or_configured_subdirectory(tmp_path):
    config = {
        "input_path": str(tmp_path),
        "models": {
            "explicit": {"path": str(tmp_path / "custom")},
            "nested": {"subdir": "nested-data"},
        },
    }

    assert plot_utils.get_model_path(config, "explicit") == tmp_path / "custom"
    assert plot_utils.get_model_path(config, "nested") == tmp_path / "nested-data"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (b"valid bytes", "valid bytes"),
        (b"bad\xffbytes", "badbytes"),
        (123, "123"),
    ],
)
def test_decode_value(value, expected):
    assert plot_utils.decode_value(value) == expected


def test_name_normalization_and_slug():
    assert plot_utils.normalized_name(b" North-Hemisphere ") == "north_hemisphere"
    assert plot_utils.slug("  Model v2.1 / Global ") == "model_v2_1_global"
    assert plot_utils.find_name(["lead_time", "fhr"], ["fhr", "lead_time"]) == "fhr"
    assert plot_utils.find_name(["time"], ["fhr", "lead_time"]) is None


def test_model_helpers_merge_defaults_and_allow_region_specific_labels():
    config = {
        "models": {
            "gfs": {
                "label": "Configured GFS",
                "region_labels": {"conus": "GFS CONUS"},
            }
        }
    }

    assert plot_utils.model_info(config, "gfs")["directory"] == "gfs_2025"
    assert plot_utils.model_label(config, "gfs") == "Configured GFS"
    assert plot_utils.model_label(config, "gfs", "conus") == "GFS CONUS"
    assert plot_utils.model_color(config, "gfs") == "black"
    assert plot_utils.model_label({}, "unknown") == "unknown"
    assert plot_utils.model_color({}, "unknown") == "gray"


def test_region_helpers_resolve_defaults_custom_regions_and_aliases():
    config = {"regions": {"tropics": {"label": "Tropical Belt", "file_token": "tropical"}}}
    global_region = plot_utils.region_info(config, "global")
    custom_region = plot_utils.region_info(config, "tropics")
    supplied_region = {"key": "custom", "title": "Custom Region"}

    assert global_region["key"] == "global"
    assert "GLOBAL" in global_region["aliases"]
    assert custom_region["title"] == "Tropical Belt"
    assert custom_region["aliases"] == ["tropics", "tropical"]
    assert plot_utils.region_info(config, supplied_region) is supplied_region
    assert plot_utils.region_label(config, "tropics") == "Tropical Belt"
    assert plot_utils.region_label(config, supplied_region) == "Custom Region"
    assert plot_utils.region_aliases({"key": "Northern Hemisphere", "aliases": ["north-hemisphere"]}) == [
        "north_hemisphere",
        "northern_hemisphere",
    ]


def test_iter_variable_rows_filters_legacy_group_levels():
    config = {
        "variables": [
            {
                "rows": [
                    {"var": "temperature", "label": "Temperature", "levels": [500]},
                    {"var": "wind", "label": "Wind", "levels": [500, 850]},
                ]
            },
            {"rows": [{"var": "humidity", "label": "Humidity"}]},
        ]
    }

    rows, group_breaks = plot_utils.iter_variable_rows(config, skip_levels=[500])

    assert rows == [
        {"var": "wind", "label": "Wind", "levels": [500, 850]},
        {"var": "humidity", "label": "Humidity"},
    ]
    assert group_breaks == [0.5]


def test_iter_variable_rows_uses_v2_defaults_and_enabled_levels():
    config = {
        "variables_v2": {
            "surface": [
                {"key": "t2m", "enabled": True},
                {"key": "disabled", "enabled": False},
            ],
            "upper": [
                {"key": "wind", "label": "Wind", "levels": [500, 850]},
                {"key": "disabled_upper", "enabled": False, "levels": [250]},
            ],
        }
    }

    rows, group_breaks = plot_utils.iter_variable_rows(config, skip_levels=[500])

    assert rows == [
        {"var": "t2m", "label": "t2m", "levels": None},
        {"var": "wind", "label": "Wind 850", "levels": [850]},
    ]
    assert group_breaks == [0.5]


def test_candidate_files_formats_patterns_and_returns_sorted_unique_files(tmp_path):
    for name in ("rmse.a.nc", "rmse.b.nc"):
        (tmp_path / name).touch()
    config = {
        "input_path": str(tmp_path),
        "models": {
            "patterned": {
                "path": str(tmp_path),
                "global_patterns": ["{metric}.*.nc", "{metric}.a.nc"],
                "regional_pattern": "{metric}.{region}.nc",
            }
        },
    }

    global_files = plot_utils.candidate_files(config, "patterned", "global", "rmse")
    regional_files = plot_utils.candidate_files(config, "patterned", "conus", "rmse")

    assert global_files == [tmp_path / "rmse.a.nc", tmp_path / "rmse.b.nc"]
    assert regional_files == []


def test_open_dataset_retries_without_netcdf4_engine(monkeypatch, tmp_path):
    expected = xr.Dataset()
    calls = []

    def fake_open_dataset(path, **kwargs):
        calls.append((path, kwargs))
        if "engine" in kwargs:
            raise ValueError("netcdf4 unavailable")
        return expected

    monkeypatch.setattr(plot_utils.xr, "open_dataset", fake_open_dataset)

    result = plot_utils.open_dataset(tmp_path / "metrics.nc")

    assert result is expected
    assert calls == [
        (tmp_path / "metrics.nc", {"engine": "netcdf4", "decode_timedelta": True}),
        (tmp_path / "metrics.nc", {"decode_timedelta": True}),
    ]


def test_variable_and_dimension_normalization():
    da = xr.DataArray(
        [1.0, 2.0],
        dims="lead_time",
        coords={"lead_time": np.array([6, 12], dtype="timedelta64[h]")},
    )

    normalized = plot_utils.normalize_fhr(da, {})
    no_fhr = plot_utils.normalize_fhr(xr.DataArray([1.0], dims="x"), {})
    levels, level_name = plot_utils.normalize_level(
        xr.DataArray([1.0, 2.0], dims="pressure_level", coords={"pressure_level": [500, 850]}),
        {},
    )

    assert normalized["fhr"].values.tolist() == [6, 12]
    assert no_fhr is None
    assert level_name == "level"
    assert levels["level"].values.tolist() == [500, 850]
    assert plot_utils.find_var(xr.Dataset({"t2m": ("x", [1.0])}), {}, "2m_temperature") == "t2m"
    assert plot_utils.find_var(xr.Dataset({"other": ("x", [1.0])}), {}, "2m_temperature") is None


def test_region_and_level_selection_normalizes_aliases_and_selects_requested_levels():
    da = xr.DataArray(
        np.arange(8).reshape(2, 2, 2),
        dims=("region", "pressure_level", "fhr"),
        coords={
            "region": ["global", "North Hemisphere"],
            "pressure_level": [850, 500],
            "fhr": [6, 12],
        },
    )
    region = plot_utils.region_info({}, "northern_hemisphere")

    selected_region = plot_utils.select_region(da, {}, region, allow_no_region=False)
    selected_level = plot_utils.select_level(selected_region, {}, [500, 850])
    missing_level = plot_utils.select_level(selected_region, {}, [250])
    surface_level = plot_utils.select_level(selected_region, {}, None)

    assert selected_region.dims == ("pressure_level", "fhr")
    assert selected_level.dims == ("fhr",)
    assert selected_level["level"].item() == 500
    assert missing_level is None
    assert surface_level is None


def test_select_region_respects_allow_no_region():
    da = xr.DataArray([1.0, 2.0], dims="fhr", coords={"fhr": [6, 12]})

    assert plot_utils.select_region(da, {}, plot_utils.region_info({}, "global"), allow_no_region=True) is da
    assert plot_utils.select_region(da, {}, plot_utils.region_info({}, "global"), allow_no_region=False) is None


def test_temporal_helpers_and_filter_select_matching_dates(caplog):
    times = np.array(["2024-01-31", "2024-02-01", "2025-02-01"], dtype="datetime64[D]")
    da = xr.DataArray([1.0, 2.0, 3.0], dims="t0", coords={"t0": times})
    config = {"years": [2024], "months": [2]}

    filtered = plot_utils.apply_temporal_filter(da, config)

    assert plot_utils.temporal_filter_kwargs({"temporal": {"months": 2}}) == {
        "start_date": None,
        "end_date": None,
        "years": None,
        "months": 2,
    }
    assert plot_utils.describe_temporal_filter(config) == "years=[2024], months=[2]"
    np.testing.assert_array_equal(filtered["t0"].values, np.array(["2024-02-01"], dtype="datetime64[D]"))

    no_time = xr.DataArray([1.0], dims="x")
    assert plot_utils.apply_temporal_filter(no_time, {"years": [2024]}) is no_time
    assert "data has no t0 coordinate" in caplog.text


def test_temporal_filter_warns_for_non_1d_t0_coordinate(caplog):
    da = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("x", "y"),
        coords={"t0": (("x", "y"), np.zeros((2, 2), dtype="datetime64[D]"))},
    )

    assert plot_utils.apply_temporal_filter(da, {"years": [2024]}) is da
    assert "non-1D t0 coordinate" in caplog.text


def test_combine_and_align_metric_arrays():
    first = xr.DataArray([1.0, 2.0], dims="t0", coords={"t0": np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[D]")})
    second = xr.DataArray([0.0], dims="t0", coords={"t0": np.array(["2024-01-01"], dtype="datetime64[D]")})

    combined = plot_utils.combine_metric_arrays([first, second])
    left = xr.DataArray([1.0, 2.0], dims="fhr", coords={"fhr": [6, 12]})
    right = xr.DataArray([3.0, 4.0], dims="fhr", coords={"fhr": [12, 24]})
    exact = plot_utils.align_metric_arrays([left, right])
    outer = plot_utils.align_metric_arrays([left, right], require_exact_time_match=False)

    np.testing.assert_array_equal(
        combined["t0"].values,
        np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[D]"),
    )
    assert exact[0]["fhr"].values.tolist() == [12]
    assert exact[1]["fhr"].values.tolist() == [12]
    assert outer[0]["fhr"].values.tolist() == [6, 12, 24]
    assert np.isnan(outer[0].sel(fhr=24).item())


def test_align_metric_arrays_rejects_empty_exact_overlap():
    first = xr.DataArray([1.0], dims="fhr", coords={"fhr": [6]})
    second = xr.DataArray([2.0], dims="fhr", coords={"fhr": [12]})

    with pytest.raises(ValueError, match="No overlapping forecast hours"):
        plot_utils.align_metric_arrays([first, second])


def test_apply_common_finite_mask_masks_every_array_at_shared_invalid_points():
    first = xr.DataArray([1.0, np.nan, 3.0], dims="fhr")
    second = xr.DataArray([4.0, 5.0, np.nan], dims="fhr")

    masked = plot_utils.apply_common_finite_mask([first, second])

    np.testing.assert_allclose(masked[0].values, [1.0, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(masked[1].values, [4.0, np.nan, np.nan], equal_nan=True)
    assert plot_utils.align_metric_arrays([]) == []
    assert plot_utils.apply_common_finite_mask([]) == []


def test_load_metric_array_normalizes_and_selects_dataset_values(monkeypatch, tmp_path):
    values = np.arange(12.0).reshape(3, 2, 2)
    dataset = xr.Dataset(
        {
            "t2m": (("lead_time", "region", "pressure_level"), values),
        },
        coords={
            "lead_time": np.array([6, 12, 24], dtype="timedelta64[h]"),
            "region": ["global", "nh"],
            "pressure_level": [500, 850],
        },
    )
    monkeypatch.setattr(plot_utils, "candidate_files", lambda *_: [tmp_path / "metrics.nc"])
    monkeypatch.setattr(plot_utils, "open_dataset", lambda *_: dataset.copy(deep=True))

    result = plot_utils.load_metric_array(
        {},
        "candidate",
        "rmse",
        "2m_temperature",
        plot_utils.region_info({}, "global"),
        500,
        [6, 24],
    )

    assert result.dims == ("fhr",)
    assert result["fhr"].values.tolist() == [6, 24]
    np.testing.assert_array_equal(result.values, values[[0, 2], 0, 0])


def test_load_metric_array_returns_none_when_no_files_are_found(monkeypatch, caplog):
    monkeypatch.setattr(plot_utils, "candidate_files", lambda *_: [])

    result = plot_utils.load_metric_array(
        {},
        "candidate",
        "rmse",
        "temperature",
        {"key": "global"},
        None,
        [6],
    )

    assert result is None
    assert "No files found for model=candidate region=global" in caplog.text


def test_matched_mean_series_uses_common_finite_samples(monkeypatch):
    candidate = xr.DataArray(
        [[[1.0, 2.0], [3.0, np.nan]], [[3.0, 4.0], [5.0, 6.0]]],
        dims=("t0", "fhr", "member"),
        coords={"t0": [0, 1], "fhr": [6, 12], "member": [0, 1]},
    )
    baseline = xr.DataArray(
        [[[2.0, 2.0], [4.0, 8.0]], [[4.0, 4.0], [6.0, 6.0]]],
        dims=("t0", "fhr", "member"),
        coords={"t0": [0, 1], "fhr": [6, 12], "member": [0, 1]},
    )
    monkeypatch.setattr(plot_utils, "load_metric_array", lambda _c, model, *_args: candidate if model == "candidate" else baseline)

    candidate_mean, baseline_mean = plot_utils.matched_mean_series(
        {},
        "candidate",
        "baseline",
        "rmse",
        {"var": "temperature"},
        {"key": "global"},
        [6, 12],
    )

    np.testing.assert_allclose(candidate_mean, [2.5, 14.0 / 3.0])
    np.testing.assert_allclose(baseline_mean, [3.0, 16.0 / 3.0])


def test_matched_mean_series_returns_missing_values_when_a_model_is_unavailable(monkeypatch):
    monkeypatch.setattr(plot_utils, "load_metric_array", lambda *_: None)

    candidate_mean, baseline_mean = plot_utils.matched_mean_series(
        {},
        "candidate",
        "baseline",
        "rmse",
        {"var": "temperature"},
        {"key": "global"},
        [6, 12],
    )

    np.testing.assert_array_equal(candidate_mean, [np.nan, np.nan])
    np.testing.assert_array_equal(baseline_mean, [np.nan, np.nan])


def test_mean_and_response_helpers_filter_missing_or_nonfinite_values(monkeypatch):
    da = xr.DataArray(
        [[1.0, np.nan], [3.0, 5.0]],
        dims=("member", "fhr"),
        coords={"member": [0, 1], "fhr": [6, 12]},
    )
    monkeypatch.setattr(plot_utils, "load_metric_array", lambda *_: da)

    means = plot_utils.mean_series(
        {},
        "candidate",
        "rmse",
        {"var": "temperature"},
        {"key": "global"},
        [6, 12],
    )
    responses = plot_utils.response_values({}, "candidate", "rmse", "temperature", {"key": "global"}, None, [6, 12])

    np.testing.assert_allclose(means, [2.0, 5.0])
    np.testing.assert_array_equal(responses, [1.0, 3.0, 5.0])

    monkeypatch.setattr(plot_utils, "load_metric_array", lambda *_: None)
    np.testing.assert_array_equal(
        plot_utils.mean_series({}, "candidate", "rmse", {"var": "temperature"}, {"key": "global"}, [6, 12]),
        [np.nan, np.nan],
    )
    assert plot_utils.response_values({}, "candidate", "rmse", "temperature", {"key": "global"}, None, [6]).size == 0


def test_matched_response_values_aligns_models_and_requires_all_models(monkeypatch):
    first = xr.DataArray([1.0, np.nan, 3.0], dims="fhr", coords={"fhr": [6, 12, 24]})
    second = xr.DataArray([4.0, 5.0, 6.0], dims="fhr", coords={"fhr": [6, 12, 24]})
    arrays = {"first": first, "second": second}
    monkeypatch.setattr(plot_utils, "load_metric_array", lambda _c, model, *_args: arrays.get(model))

    matched = plot_utils.matched_response_values(
        {},
        ["first", "second"],
        "rmse",
        "temperature",
        {"key": "global"},
        None,
        [6, 12, 24],
    )

    np.testing.assert_array_equal(matched["first"], [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(matched["second"], [4.0, np.nan, 6.0])
    assert plot_utils.matched_response_values(
        {}, ["first", "missing"], "rmse", "temperature", {"key": "global"}, None, [6]
    ) == {}


def test_summarize_reports_finite_sample_statistics_and_empty_result():
    summary = plot_utils.summarize(np.array([1.0, np.nan, 3.0]))
    empty = plot_utils.summarize(np.array([np.nan]))

    assert summary == {"count": 2, "mean": 2.0, "median": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}
    assert empty["count"] == 0
    assert np.isnan(empty["mean"])
    assert np.isnan(empty["median"])
    assert np.isnan(empty["std"])


def test_write_csv_writes_header_and_rows_and_skips_empty_input(tmp_path):
    output = tmp_path / "summary.csv"
    plot_utils.write_csv(output, [{"model": "candidate", "mean": 2.5}, {"model": "baseline", "mean": 3.0}])

    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert rows == [{"model": "candidate", "mean": "2.5"}, {"model": "baseline", "mean": "3.0"}]

    empty_output = tmp_path / "empty.csv"
    plot_utils.write_csv(empty_output, [])
    assert not empty_output.exists()
