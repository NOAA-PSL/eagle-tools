from unittest import mock

import numpy as np
import pytest

from eagle.tools import performance_heatmap


@pytest.mark.parametrize(
    ("plot_config", "expected"),
    [
        ({"forecast_hours": ["6", 24]}, ([6, 24], ["D0", "D1"])),
        ({"days": [1, 3], "xlabels": ["day one", "day three"]}, ([24, 72], ["day one", "day three"])),
        ({}, ([24 * day for day in range(1, 11)], [f"D{day}" for day in range(1, 11)])),
    ],
)
def test_forecast_hours(plot_config, expected):
    assert performance_heatmap._forecast_hours(plot_config) == expected


@pytest.mark.parametrize(
    ("fhrs", "expected"),
    [
        ([24, 48, 72], "d1-d3"),
        ([6, 18, 30], "f006-f030"),
    ],
)
def test_lead_label(fhrs, expected):
    assert performance_heatmap._lead_label(fhrs) == expected


def test_default_output_filename_uses_region_keys_and_config_metric():
    config = {
        "metric": "mean absolute error",
        "regions": {"tropics": {"file_token": "Tropical Belt"}},
    }
    plot_config = {
        "candidate_model": "New Model",
        "baseline_model": "Reference Model",
        "regions": ["nh", "tropics"],
    }

    filename = performance_heatmap._default_output_filename(config, plot_config, [24, 48])

    assert filename == (
        "heatmap_regions-nh-tropics_models-new_model-vs-reference_model_"
        "mean_absolute_error_d1-d2.png"
    )


@pytest.mark.parametrize(
    ("value", "vmax", "expected"),
    [
        (np.nan, 30, "black"),
        (10, 0, "black"),
        (18, 30, "white"),
        (-18, 30, "white"),
        (17.9, 30, "black"),
    ],
)
def test_box_text_color(value, vmax, expected):
    assert performance_heatmap._box_text_color(value, vmax) == expected


def test_build_region_matrix_calculates_improvement_and_masks_invalid_values(monkeypatch):
    candidate_values = np.array([8.0, 0.0, 3.0, np.nan])
    baseline_values = np.array([10.0, 0.0, np.nan, 4.0])
    matched_mean_series = mock.Mock(return_value=(candidate_values, baseline_values))
    monkeypatch.setattr(performance_heatmap, "matched_mean_series", matched_mean_series)
    config = {"metric": "rmse"}
    plot_config = {
        "candidate_model": "candidate",
        "baseline_model": "baseline",
    }
    row = {"var": "temperature", "label": "Temperature"}
    region = performance_heatmap.region_info({}, "global")

    matrix = performance_heatmap._build_region_matrix(config, plot_config, "global", [row], [6, 12, 18, 24])

    np.testing.assert_allclose(matrix, [[20.0, np.nan, np.nan, np.nan]], equal_nan=True)
    matched_mean_series.assert_called_once_with(
        config,
        candidate_model="candidate",
        baseline_model="baseline",
        metric="rmse",
        row=row,
        region=region,
        fhrs=[6, 12, 18, 24],
    )


def test_plot_heatmap_writes_png_with_default_filename(tmp_path):
    config = {
        "output_path": str(tmp_path),
        "models": {
            "candidate": {"label": "Candidate"},
            "baseline": {"label": "Baseline"},
        },
    }
    plot_config = {
        "candidate_model": "candidate",
        "baseline_model": "baseline",
        "regions": ["global"],
        "dpi": 45,
    }

    performance_heatmap._plot_heatmap(
        config,
        plot_config,
        {"global": np.array([[10.0, np.nan], [-20.0, 0.0]])},
        [{"label": "Temperature"}, {"label": "Wind"}],
        [0.5],
        [24, 48],
        ["D1", "D2"],
    )

    output = tmp_path / "heatmap_regions-global_models-candidate-vs-baseline_rmse_d1-d2.png"
    assert output.is_file()
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_one_builds_each_region_matrix_and_plots(monkeypatch):
    config = {}
    plot_config = {"regions": ["global", "conus"]}
    rows = [{"var": "temperature", "label": "Temperature"}]
    region_info = performance_heatmap.region_info
    expected_regions = [region_info(config, region) for region in plot_config["regions"]]
    monkeypatch.setattr(performance_heatmap, "_forecast_hours", lambda _: ([24], ["D1"]))
    monkeypatch.setattr(performance_heatmap, "iter_variable_rows", lambda *_: (rows, []))
    build_matrix = mock.Mock(side_effect=[np.array([[1.0]]), np.array([[2.0]])])
    plot_heatmap = mock.Mock()
    monkeypatch.setattr(performance_heatmap, "_build_region_matrix", build_matrix)
    monkeypatch.setattr(performance_heatmap, "_plot_heatmap", plot_heatmap)

    performance_heatmap.plot_one(config, plot_config)

    assert [call.args[2] for call in build_matrix.call_args_list] == expected_regions
    plot_heatmap.assert_called_once_with(
        config,
        plot_config,
        {"global": np.array([[1.0]]), "conus": np.array([[2.0]])},
        rows,
        [],
        [24],
        ["D1"],
    )


def test_main_loads_config_and_merges_each_plot(monkeypatch):
    config = {
        "metric": "rmse",
        "baseline_model": "base",
        "plots": [
            {"candidate_model": "first"},
            {"candidate_model": "second", "metric": "mae"},
        ],
    }
    load_config = mock.Mock(return_value=config)
    plot_one = mock.Mock()
    monkeypatch.setattr(performance_heatmap, "load_config", load_config)
    monkeypatch.setattr(performance_heatmap, "plot_one", plot_one)

    performance_heatmap.main("heatmap.yaml")

    load_config.assert_called_once_with("heatmap.yaml")
    assert [{k: v for k, v in call.args[1].items() if k != "plots"} for call in plot_one.call_args_list] == [
        {"metric": "rmse", "baseline_model": "base", "candidate_model": "first"},
        {"metric": "mae", "baseline_model": "base", "candidate_model": "second"},
    ]
