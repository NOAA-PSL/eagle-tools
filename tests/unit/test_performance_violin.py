import csv
from unittest import mock

import numpy as np
import pytest

from eagle.tools import performance_violin


@pytest.mark.parametrize(
    ("plot_config", "expected"),
    [
        ({}, [24, 48, 72, 96, 120, 144, 168, 192, 216, 240]),
        ({"lead_hours": [6, 24], "lead_step": 6}, [6, 12, 18, 24]),
        ({"lead_hours": ["12", "24"], "lead_step": "12"}, [12, 24]),
    ],
)
def test_forecast_hours(plot_config, expected):
    assert performance_violin._forecast_hours(plot_config) == expected


def test_default_output_stem_uses_region_models_metric_and_lead_range():
    config = {"metric": "Mean Absolute Error"}
    plot_config = {
        "regions": ["global", "northern_hemisphere"],
        "models": ["Model A", "Model-B"],
        "lead_hours": [6, 48],
    }

    stem = performance_violin._default_output_stem(config, plot_config)

    assert stem == "violin_regions-global-northern_hemisphere_models-model_a-model_b_mean_absolute_error_f006-f048"


@pytest.mark.parametrize(
    ("equal_samples", "expected"),
    [
        (True, [0.4, 1.2]),
        (False, [1.0 / 3.0, 1.0]),
    ],
)
def test_normalized_response_values_normalizes_against_pooled_median(
    monkeypatch, equal_samples, expected
):
    row = {"var": "temperature", "label": "Temperature", "levels": ["500"]}
    matched_values = {
        "candidate": np.array([1.0, 3.0, np.nan]),
        "baseline": np.array([2.0, 4.0, 8.0]),
    }
    matched_response_values = mock.Mock(return_value=matched_values)
    monkeypatch.setattr(performance_violin, "iter_variable_rows", lambda *_: ([row], []))
    monkeypatch.setattr(performance_violin, "matched_response_values", matched_response_values)
    config = {"metric": "rmse"}
    plot_config = {
        "models": ["candidate", "baseline"],
        "equal_samples": equal_samples,
    }

    result = performance_violin._normalized_response_values(
        config, plot_config, "candidate", "global", [6, 12]
    )

    np.testing.assert_allclose(result, expected)
    matched_response_values.assert_called_once_with(
        config,
        model_keys=["candidate", "baseline"],
        metric="rmse",
        variable="temperature",
        region=performance_violin.region_info(config, "global"),
        level=500,
        fhrs=[6, 12],
    )


@pytest.mark.parametrize(
    "matched_values",
    [
        {"candidate": np.array([1.0]), "baseline": np.array([2.0, 3.0])},
        {"candidate": np.array([1.0, 2.0])},
        {"candidate": np.array([0.0, 0.0]), "baseline": np.array([0.0, 0.0])},
        {"candidate": np.array([np.nan]), "baseline": np.array([2.0, 3.0])},
    ],
)
def test_normalized_response_values_skips_rows_without_valid_normalizer(monkeypatch, matched_values):
    monkeypatch.setattr(
        performance_violin,
        "iter_variable_rows",
        lambda *_: ([{"var": "temperature", "levels": None}], []),
    )
    monkeypatch.setattr(
        performance_violin,
        "matched_response_values",
        lambda *_args, **_kwargs: matched_values,
    )

    result = performance_violin._normalized_response_values(
        {},
        {"models": ["candidate", "baseline"], "equal_samples": True},
        "candidate",
        "global",
        [24],
    )

    assert result.size == 0


def test_normalized_response_values_returns_empty_when_no_rows(monkeypatch):
    monkeypatch.setattr(performance_violin, "iter_variable_rows", lambda *_: ([], []))
    matched_response_values = mock.Mock()
    monkeypatch.setattr(performance_violin, "matched_response_values", matched_response_values)

    result = performance_violin._normalized_response_values(
        {}, {"models": ["candidate", "baseline"]}, "candidate", "global", [24]
    )

    assert result.size == 0
    matched_response_values.assert_not_called()


def test_clipped_plot_data_clips_outliers_and_negative_values():
    data = [
        np.array([-1.0, 1.0, 2.0, 100.0, np.nan]),
        np.array([3.0, 4.0, 5.0]),
    ]

    plot_data, cap = performance_violin._clipped_plot_data(data, [0, 1], 75)

    assert cap == pytest.approx(4.5)
    np.testing.assert_array_equal(plot_data[0], [1.0, 2.0])
    np.testing.assert_array_equal(plot_data[1], [3.0, 4.0])


def test_clipped_plot_data_keeps_original_values_if_clipping_leaves_too_few():
    data = [np.array([100.0]), np.array([1.0, 2.0])]

    plot_data, cap = performance_violin._clipped_plot_data(data, [0, 1], 50)

    assert cap == 2.0
    np.testing.assert_array_equal(plot_data[0], [100.0])
    np.testing.assert_array_equal(plot_data[1], [1.0, 2.0])


def test_clipped_plot_data_handles_no_finite_values():
    plot_data, cap = performance_violin._clipped_plot_data(
        [np.array([np.nan]), np.array([np.inf])], [0, 1], 98.5
    )

    assert plot_data == []
    assert cap == 1.0


def test_plot_one_writes_plot_and_summary_csv(tmp_path, monkeypatch):
    config = {
        "output_path": str(tmp_path),
        "models": {
            "candidate": {"label": "Candidate", "color": "royalblue"},
            "baseline": {"label": "Baseline", "color": "black"},
        },
    }
    plot_config = {
        "name": "model comparison",
        "title": "Normalized performance",
        "regions": ["global"],
        "models": ["candidate", "baseline"],
        "lead_hours": [6, 12],
        "lead_step": 6,
        "output": "comparison.png",
        "summary_output": "comparison.csv",
        "dpi": 45,
    }
    normalized_values = {
        "candidate": np.array([0.8, 1.0, 1.2]),
        "baseline": np.array([0.9]),
    }
    monkeypatch.setattr(
        performance_violin,
        "_normalized_response_values",
        lambda _config, _plot_config, model, _region, _fhrs: normalized_values[model],
    )

    performance_violin.plot_one(config, plot_config)

    output = tmp_path / "comparison.png"
    summary = tmp_path / "comparison.csv"
    assert output.is_file()
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["model"] for row in rows] == ["candidate", "baseline"]
    assert [row["count"] for row in rows] == ["3", "1"]
    assert [row["metric"] for row in rows] == ["rmse", "rmse"]
    assert rows[0]["mean"] == "1.0"
    assert rows[0]["median"] == "1.0"


def test_main_loads_config_and_merges_plot_overrides(monkeypatch):
    config = {
        "metric": "rmse",
        "models": ["default-a", "default-b"],
        "plots": [
            {"name": "first", "models": ["candidate", "baseline"]},
            {"name": "second", "metric": "mae"},
        ],
    }
    load_config = mock.Mock(return_value=config)
    plot_one = mock.Mock()
    monkeypatch.setattr(performance_violin, "load_config", load_config)
    monkeypatch.setattr(performance_violin, "plot_one", plot_one)

    performance_violin.main("violin.yaml")

    load_config.assert_called_once_with("violin.yaml")
    assert [call.args[1] for call in plot_one.call_args_list] == [
        {
            "metric": "rmse",
            "models": ["candidate", "baseline"],
            "plots": config["plots"],
            "name": "first",
        },
        {
            "metric": "mae",
            "models": ["default-a", "default-b"],
            "plots": config["plots"],
            "name": "second",
        },
    ]
