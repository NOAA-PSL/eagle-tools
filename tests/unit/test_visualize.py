from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("xmovie")  # visualize imports it at module level

from eagle.tools import visualize  # noqa: E402


def test_expand_env_recurses_through_dicts_and_lists(monkeypatch):
    monkeypatch.setenv("DATA_ROOT", "/data")
    config = {
        "path": "$DATA_ROOT/forecast.nc",
        "nested": [{"filename": "${DATA_ROOT}/weights.nc", "count": 3}],
        "unchanged": 7,
    }

    expanded = visualize._expand_env(config)

    assert expanded == {
        "path": "/data/forecast.nc",
        "nested": [{"filename": "/data/weights.nc", "count": 3}],
        "unchanged": 7,
    }
    assert config["path"] == "$DATA_ROOT/forecast.nc"


@pytest.mark.parametrize(
    ("bounds", "expected_extend"),
    [
        ((None, None), "neither"),
        ((0.0, 5.0), "both"),
        ((0.0, None), "min"),
        ((None, 5.0), "max"),
    ],
)
def test_get_extend_detects_values_outside_color_limits(bounds, expected_extend):
    dataset = xr.Dataset(
        {
            "first": ("cell", [-1.0, 1.0]),
            "second": ("cell", [2.0, 6.0]),
        }
    )

    extend, vmin, vmax = visualize.get_extend(dataset, *bounds)

    assert extend == expected_extend
    assert vmin == (-1.0 if bounds[0] is None else bounds[0])
    assert vmax == (6.0 if bounds[1] is None else bounds[1])


def test_get_precip_kwargs_returns_discrete_rain_colormap():
    kwargs = visualize.get_precip_kwargs()

    assert kwargs["cmap"].name == "cmo.rain"
    np.testing.assert_array_equal(kwargs["cbar_kwargs"]["ticks"], [0, 1, 10, 50])
    assert kwargs["norm"].boundaries[0] == 0.0
    assert kwargs["norm"].boundaries[-1] == 50.0


def test_add_cartopy_features_dispatches_case_insensitive_names():
    ax = mock.Mock()
    features = {"Coastlines": {"resolution": "10m"}, "BORDERS": None, "states": {"linewidth": 0.5}}

    visualize.add_cartopy_features(ax, features)

    ax.coastlines.assert_called_once_with(resolution="10m")
    assert ax.add_feature.call_count == 2
    assert ax.add_feature.call_args_list[0].args[0] is visualize.cfeature.BORDERS
    assert ax.add_feature.call_args_list[0].kwargs == {}
    assert ax.add_feature.call_args_list[1].args[0] is visualize.cfeature.STATES
    assert ax.add_feature.call_args_list[1].kwargs == {"linewidth": 0.5}


def test_add_cartopy_features_rejects_unknown_feature():
    with pytest.raises(ValueError, match="Unknown cartopy feature 'counties'"):
        visualize.add_cartopy_features(mock.Mock(), {"counties": {}})


def test_add_contours_passes_coordinates_and_optional_labels(monkeypatch):
    plate_carree = mock.sentinel.plate_carree
    monkeypatch.setattr(visualize.ccrs, "PlateCarree", lambda: plate_carree)
    ax = mock.Mock()
    contour_set = mock.sentinel.contours
    ax.contour.return_value = contour_set
    field = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("latitude", "longitude"),
        coords={"latitude": [30.0, 31.0], "longitude": [-100.0, -99.0]},
    )

    result = visualize.add_contours(
        ax,
        field,
        clabel=True,
        clabel_kwargs={"fontsize": 8},
        levels=[1, 3],
        colors="black",
    )

    assert result is contour_set
    contour_call = ax.contour.call_args
    xr.testing.assert_equal(contour_call.args[0], field["longitude"])
    xr.testing.assert_equal(contour_call.args[1], field["latitude"])
    np.testing.assert_array_equal(contour_call.args[2], field.values)
    assert contour_call.kwargs == {
        "levels": [1, 3],
        "colors": "black",
        "transform": plate_carree,
    }
    ax.clabel.assert_called_once_with(contour_set, fontsize=8)


def test_plot_nested_box_draws_four_edges_with_custom_style(monkeypatch):
    plate_carree = mock.sentinel.plate_carree
    monkeypatch.setattr(visualize.ccrs, "PlateCarree", lambda: plate_carree)
    ax = mock.Mock()
    box = {
        "longitude": np.arange(9).reshape(3, 3),
        "latitude": np.arange(9, 18).reshape(3, 3),
        "x": np.array([0, 2]),
        "y": np.array([0, 2]),
    }

    visualize.plot_nested_box(ax, box, box_kwargs={"color": "white", "lw": 3})

    assert ax.plot.call_count == 4
    for call in ax.plot.call_args_list:
        assert call.kwargs == {
            "color": "white",
            "transform": plate_carree,
            "lw": 3,
            "alpha": 0.8,
        }


def test_nested_scatter_plots_local_and_global_cells_and_returns_local_mappable(monkeypatch):
    plate_carree = mock.sentinel.plate_carree
    monkeypatch.setattr(visualize.ccrs, "PlateCarree", lambda: plate_carree)
    ax = mock.Mock()
    ax.scatter.side_effect = [mock.sentinel.local, mock.sentinel.global_]
    dataset = xr.Dataset(
        {
            "temperature": ("cell", [1.0, 2.0, 3.0, 4.0]),
            "latitude": ("cell", [30.0, 31.0, 32.0, 33.0]),
            "longitude": ("cell", [-100.0, -99.0, -98.0, -97.0]),
        }
    )
    box = {"longitude": np.zeros((2, 2)), "latitude": np.zeros((2, 2)), "x": [0, 1], "y": [0, 1]}
    plot_box = mock.Mock()
    monkeypatch.setattr(visualize, "plot_nested_box", plot_box)

    result = visualize.nested_scatter(
        ax,
        dataset,
        "temperature",
        lam_index=2,
        box=box,
        lam_size=0.5,
        global_size=10,
        box_kwargs={"color": "white"},
        cmap="viridis",
    )

    assert result is mock.sentinel.local
    assert ax.scatter.call_count == 2
    assert ax.scatter.call_args_list[0].kwargs["s"] == 0.5
    assert ax.scatter.call_args_list[1].kwargs["s"] == 10
    assert ax.scatter.call_args_list[0].kwargs["transform"] is plate_carree
    np.testing.assert_array_equal(ax.scatter.call_args_list[0].kwargs["c"].values, [1.0, 2.0])
    np.testing.assert_array_equal(ax.scatter.call_args_list[1].kwargs["c"].values, [3.0, 4.0])
    plot_box.assert_called_once_with(ax, box, box_kwargs={"color": "white"})


def test_cutout_scatter_selects_global_cells(monkeypatch):
    plate_carree = mock.sentinel.plate_carree
    monkeypatch.setattr(visualize.ccrs, "PlateCarree", lambda: plate_carree)
    ax = mock.Mock()
    dataset = xr.Dataset(
        {
            "temperature": ("cell", [1.0, 2.0, 3.0]),
            "latitude": ("cell", [30.0, 31.0, 32.0]),
            "longitude": ("cell", [-100.0, -99.0, -98.0]),
        }
    )

    result = visualize.cutout_scatter(
        ax, dataset, "temperature", lam_index=1, global_size=7, cmap="viridis"
    )

    assert result is ax.scatter.return_value
    ax.scatter.assert_called_once()
    assert ax.scatter.call_args.kwargs["s"] == 7
    assert ax.scatter.call_args.kwargs["transform"] is plate_carree
    np.testing.assert_array_equal(ax.scatter.call_args.kwargs["c"].values, [2.0, 3.0])


def test_plot_single_timestamp_renders_fields_features_contours_and_colorbar(monkeypatch):
    monkeypatch.setattr(
        xr.DataArray,
        "nice_name",
        property(lambda da: da.attrs.get("nice_name", "")),
        raising=False,
    )
    plate_carree = mock.sentinel.plate_carree
    monkeypatch.setattr(visualize.ccrs, "PlateCarree", lambda: plate_carree)
    axes = [mock.Mock(), mock.Mock()]
    for ax in axes:
        ax.spines = {"geo": mock.Mock()}
    fig = mock.Mock()
    fig.add_subplot.side_effect = axes
    times = np.array(["2024-01-01T00", "2024-01-01T06"], dtype="datetime64[h]")
    field = np.arange(8.0).reshape(2, 2, 2)
    dataset = xr.Dataset(
        {
            "target": (("time", "latitude", "longitude"), field, {"nice_name": "Target"}),
            "prediction": (("time", "latitude", "longitude"), field + 1, {"nice_name": "Prediction"}),
        },
        coords={"time": times, "latitude": [30.0, 31.0], "longitude": [-100.0, -99.0]},
        attrs={"label": "Temperature (K)"},
    )
    contour_data = {
        key: dataset[key].copy()
        for key in ("target", "prediction")
    }
    contours = mock.Mock()
    add_features = mock.Mock()
    monkeypatch.setattr(visualize, "add_contours", contours)
    monkeypatch.setattr(visualize, "add_cartopy_features", add_features)

    result = visualize.plot_single_timestamp(
        dataset,
        fig,
        1,
        st0="2024-01-01T00",
        cbar_kwargs={"ticks": [0, 1]},
        extend="both",
        cartopy_features={"borders": {}},
        contour_data=contour_data,
        contour_kwargs={"levels": [2, 4], "clabel": True, "clabel_kwargs": {"fontsize": 7}},
        cmap="viridis",
    )

    assert result == (None, None)
    assert fig.add_subplot.call_count == 2
    for ax in axes:
        ax.pcolormesh.assert_called_once()
        ax.spines["geo"].set_visible.assert_called_once_with(False)
    assert [ax.set.call_args.kwargs["title"] for ax in axes] == ["Target", "Prediction"]
    assert contours.call_count == 2
    assert add_features.call_count == 2
    fig.colorbar.assert_called_once()
    assert fig.colorbar.call_args.kwargs["label"] == (
        "Temperature (K)\nt0: 2024-01-01T00\nvalid: 2024-01-01T06"
    )
    assert fig.colorbar.call_args.kwargs["extend"] == "both"
    assert fig.colorbar.call_args.kwargs["ticks"] == [0, 1]
    fig.set_constrained_layout.assert_called_once_with(True)


def test_create_media_writes_figure_file(monkeypatch):
    fig = mock.Mock()
    figure = mock.Mock(return_value=fig)
    plot = mock.Mock()
    monkeypatch.setattr(visualize.plt, "figure", figure)
    monkeypatch.setattr(visualize, "plot_single_timestamp", plot)

    visualize.create_media(
        xr.Dataset(),
        mode="figure",
        fname="plots/map",
        dpi=120,
        width=8,
        height=4,
        options={"cmap": "viridis"},
    )

    figure.assert_called_once_with(figsize=(8, 4))
    plot.assert_called_once_with(xds=mock.ANY, fig=fig, time=0, cmap="viridis")
    fig.savefig.assert_called_once_with("plots/map.jpeg", dpi=120, bbox_inches="tight")


def make_visualize_dataset(values):
    times = np.array(["2024-01-01T00", "2024-01-01T06"], dtype="datetime64[h]")
    data = np.asarray(values, dtype=float).reshape(1, 2, 2, 2)
    return xr.Dataset(
        {"2m_temperature": (("member", "time", "latitude", "longitude"), data)},
        coords={
            "member": [0],
            "time": times,
            "latitude": [30.0, 31.0],
            "longitude": [-100.0, -99.0],
        },
    )


def test_main_renames_variable_overrides_plot_options_and_converts_temperature(
    monkeypatch, tmp_path
):
    target = make_visualize_dataset(np.full(8, 273.15))
    prediction = make_visualize_dataset(np.full(8, 275.15))
    open_target = mock.Mock(return_value=target)
    open_prediction = mock.Mock(return_value=prediction)
    create_media = mock.Mock()
    monkeypatch.setattr(visualize, "open_anemoi_dataset", open_target)
    monkeypatch.setattr(visualize, "open_anemoi_inference_dataset", open_prediction)
    monkeypatch.setattr(visualize, "create_media", create_media)
    output_dir = tmp_path / "figures"
    config = {
        "topo": mock.sentinel.topology,
        "use_mpi": False,
        "model_type": "global",
        "start_date": "2024-01-01T00",
        "end_date": "2024-01-01T06",
        "forecast_path": "forecasts",
        "lead_time": 12,
        "member": 2,
        "output_path": str(output_dir),
        "verification_dataset_kwargs": {"path": "verification.zarr"},
        "per_variable_kwargs": {"t2m": {"vmin": 0.0, "vmax": 2.0, "cmap": "viridis"}},
        "units": {"2m_temperature": "C"},
        "model_name": "Candidate",
        "target_name": "Analysis",
    }

    visualize.main(config, "figure")

    assert output_dir.is_dir()
    open_target.assert_called_once()
    open_prediction.assert_called_once_with(
        "forecasts/2024-01-01T00.12h.member002.nc",
        model_type="global",
        lam_index=None,
        trim_edge=None,
        rename_to_longnames=True,
        reshape_cell_to_2d=True,
        horizontal_regrid_kwargs=None,
        levels=None,
        vars_of_interest=None,
        lcc_info=None,
    )
    create_media.assert_called_once()
    call = create_media.call_args
    assert call.kwargs["fname"] == (
        f"{output_dir}/2m_temperature.2024-01-01T00.2024-01-01T06.member002"
    )
    assert call.kwargs["mode"] == "figure"
    assert call.kwargs["options"]["cmap"] == "viridis"
    assert call.kwargs["options"]["vmin"] == 0.0
    assert call.kwargs["options"]["vmax"] == 2.0
    assert call.kwargs["options"]["extend"] == "neither"
    assert call.kwargs["xds"]["target"].attrs["nice_name"] == "Target: Analysis"
    assert call.kwargs["xds"]["prediction"].attrs["nice_name"] == "Prediction: Candidate"
    assert call.kwargs["xds"]["target"].attrs["units"] == "degC"
    np.testing.assert_allclose(call.kwargs["xds"]["target"].values, np.zeros((1, 2, 2)))
    np.testing.assert_allclose(call.kwargs["xds"]["prediction"].values, np.full((1, 2, 2), 2.0))
    assert call.kwargs["xds"].attrs["label"] == "2m Temperature (C)"


def test_main_rejects_mpi_visualization():
    with pytest.raises(NotImplementedError):
        visualize.main({"topo": mock.sentinel.topology, "use_mpi": True}, "figure")
