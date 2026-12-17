from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import spectra


def test_get_regular_grid_uses_projected_coordinates_and_minimum_delta(monkeypatch):
    projected_lat = np.array([0.0, 0.5, 1.0, 1.5])
    projected_lon = np.array([-2.0, -1.0, 1.0, 2.0])
    projection = mock.Mock(return_value=(projected_lat, projected_lon))
    monkeypatch.setattr(spectra, "equirectangular_projection", projection)
    dataset = xr.Dataset(
        coords={
            "latitude": ("cell", [30.0, 31.0, 32.0, 33.0]),
            "longitude": ("cell", [-100.0, -99.0, -98.0, -97.0]),
        }
    )

    grid = spectra.get_regular_grid(dataset, min_delta=0.75)

    projection.assert_called_once()
    np.testing.assert_array_equal(grid["lat"], projected_lat)
    np.testing.assert_array_equal(grid["lon"], projected_lon)
    assert grid["mesh_lat"].shape == (2, 3)
    assert grid["mesh_lon"].shape == (2, 3)
    np.testing.assert_allclose(grid["mesh_lat"][:, 0], [0.0, 1.5])
    np.testing.assert_allclose(grid["mesh_lon"][0], [-2.0, 0.0, 2.0])


def test_compute_power_spectrum_selects_interpolation_method_and_masks_nans(monkeypatch):
    times = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    dataset = xr.Dataset(
        {"temperature": (("time", "cell"), [[1.0, 2.0, 3.0, 4.0], [5.0, np.nan, 7.0, 8.0]])},
        coords={"time": times, "cell": np.arange(4)},
    )
    interpolated = [
        np.array([[1.0, 2.0]]),
        np.array([[5.0, np.nan]]),
    ]
    griddata = mock.Mock(side_effect=interpolated)
    compute = mock.Mock(side_effect=[[10.0, 20.0], [30.0, 40.0]])
    monkeypatch.setattr(spectra, "griddata", griddata)
    monkeypatch.setattr(spectra, "compute_array_spectra", compute)
    monkeypatch.setattr(spectra, "postprocess", lambda result: result)
    grid = {
        "lon": np.arange(4),
        "lat": np.arange(4),
        "mesh_lon": np.array([[0.0, 1.0]]),
        "mesh_lat": np.array([[0.0, 1.0]]),
    }

    result = spectra.compute_power_spectrum(dataset, grid)

    assert [call.kwargs["method"] for call in griddata.call_args_list] == ["cubic", "linear"]
    assert all(call.kwargs["fill_value"] == 0.0 for call in griddata.call_args_list)
    np.testing.assert_array_equal(compute.call_args_list[0].args[0], [[1.0, 2.0]])
    np.testing.assert_array_equal(compute.call_args_list[1].args[0], [[5.0, 0.0]])
    assert result["temperature"].dims == ("time", "k")
    np.testing.assert_array_equal(result["temperature"].coords["time"], times)
    np.testing.assert_array_equal(result["temperature"].coords["k"], [0, 1])
    np.testing.assert_array_equal(result["temperature"].values, [[10.0, 20.0], [30.0, 40.0]])


def test_main_nested_global_resolves_target_grid(monkeypatch):
    config = {
        "topo": SimpleNamespace(size=2, rank=1, is_root=False),
        "model_type": "nested-global",
        "forecast_regrid_kwargs": {"method": "bilinear"},
        "anemoi_reference_dataset_kwargs": {"path": "reference.zarr"},
        "start_date": "2024-01-01",
        "end_date": "2024-01-01",
        "freq": "D",
        "lead_time": 6,
        "forecast1": {"model_type": "global"},
        "forecast2": {"model_type": "global"},
    }

    forwarded = {}

    def prepare_target(**kwargs):
        forwarded["reference"] = dict(kwargs["anemoi_reference_dataset_kwargs"])
        forwarded["regrid"] = dict(kwargs["horizontal_regrid_kwargs"])
        return "target-grid.nc", "mask"

    prepare = mock.Mock(side_effect=prepare_target)
    monkeypatch.setattr(spectra, "prepare_regrid_target_mask", prepare)

    with pytest.raises(ValueError, match="Cannot use more MPI ranks than initial conditions"):
        spectra.main(config)

    prepare.assert_called_once()
    assert forwarded == {
        "reference": {"path": "reference.zarr"},
        "regrid": {"method": "bilinear"},
    }
    assert config["forecast_regrid_kwargs"]["target_grid_path"] == "target-grid.nc"


@pytest.mark.parametrize("from_anemoi", [True, False])
def test_main_loads_forecasts_averages_spectra_and_writes_result(
    monkeypatch, tmp_path, from_anemoi
):
    class SerialTopology:
        size = 1
        rank = 0
        is_root = True

        def sum(self, local, result):
            result[...] = local

    dates = [
        np.array(["2024-01-01T00", "2024-01-01T06"], dtype="datetime64[h]"),
        np.array(["2024-01-02T00", "2024-01-02T06"], dtype="datetime64[h]"),
    ]
    forecasts = [
        xr.Dataset(
            {"temperature": (("time", "cell"), [[1.0, 2.0], [3.0, 4.0]])},
            coords={"time": times, "cell": [0, 1]},
        )
        for times in dates
    ]
    spectra_by_date = [
        xr.Dataset(
            {"temperature": ("k", [2.0, 4.0])},
            coords={"k": [0, 1]},
        ),
        xr.Dataset(
            {"temperature": ("k", [4.0, 6.0])},
            coords={"k": [0, 1]},
        ),
    ]
    config = {
        "topo": SerialTopology(),
        "model_type": "global",
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "freq": "D",
        "lead_time": 12,
        "forecast_path": "forecasts",
        "output_path": str(tmp_path),
        "from_anemoi": from_anemoi,
        "fhr_select": 6,
        "member": 2,
        "lam_index": 8,
        "trim_forecast_edge": 1,
        "levels": [500],
        "vars_of_interest": ["temperature"],
        "lcc_info": {"n_x": 2, "n_y": 2},
        "forecast_regrid_kwargs": {"method": "bilinear"},
    }
    anemoi_loader = mock.Mock(side_effect=forecasts)
    zarr_loader = mock.Mock(side_effect=forecasts)
    regular_grid = {"mesh_lon": np.zeros((1, 1)), "mesh_lat": np.zeros((1, 1))}
    get_grid = mock.Mock(return_value=regular_grid)
    compute = mock.Mock(side_effect=spectra_by_date)
    written = {}

    def fake_to_netcdf(dataset, path):
        written[path] = dataset.copy()

    monkeypatch.setattr(spectra, "open_anemoi_inference_dataset", anemoi_loader)
    monkeypatch.setattr(spectra, "open_forecast_zarr_dataset", zarr_loader)
    monkeypatch.setattr(spectra, "get_regular_grid", get_grid)
    monkeypatch.setattr(spectra, "compute_power_spectrum", compute)
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    spectra.main(config)

    expected_path = f"{tmp_path}/spectra.global.nc"
    assert set(written) == {expected_path}
    np.testing.assert_allclose(written[expected_path]["temperature"].values, [3.0, 5.0])
    assert get_grid.call_count == 1
    assert compute.call_count == 2
    if from_anemoi:
        assert [call.args[0] for call in anemoi_loader.call_args_list] == [
            "forecasts/2024-01-01T00.12h.member002.nc",
            "forecasts/2024-01-02T00.12h.member002.nc",
        ]
        assert anemoi_loader.call_args.kwargs == {
            "model_type": "global",
            "lam_index": 8,
            "trim_edge": 1,
            "load": True,
            "horizontal_regrid_kwargs": {"method": "bilinear"},
            "levels": [500],
            "vars_of_interest": ["temperature"],
            "lcc_info": {"n_x": 2, "n_y": 2},
        }
        zarr_loader.assert_not_called()
    else:
        assert [call.args[0] for call in zarr_loader.call_args_list] == ["forecasts", "forecasts"]
        assert [call.kwargs["t0"] for call in zarr_loader.call_args_list] == list(
            pd.date_range("2024-01-01", "2024-01-02", freq="D")
        )
        assert all(call.kwargs["trim_edge"] == 1 for call in zarr_loader.call_args_list)
        anemoi_loader.assert_not_called()


def test_main_rejects_more_ranks_than_initial_conditions(monkeypatch):
    monkeypatch.setattr(spectra, "open_anemoi_inference_dataset", mock.Mock())
    config = {
        "topo": SimpleNamespace(size=2, rank=1, is_root=False),
        "model_type": "global",
        "start_date": "2024-01-01",
        "end_date": "2024-01-01",
        "freq": "D",
        "lead_time": 12,
        "forecast_path": "forecasts",
        "forecast1": {"model_type": "global"},
        "forecast2": {"model_type": "global"},
    }

    with pytest.raises(ValueError, match="Cannot use more MPI ranks than initial conditions"):
        spectra.main(config)
