import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import spatial_forecast


def forecast_dataset(t0, value):
    return xr.Dataset(
        {"temperature": (("time", "fhr"), [[value, value + 1.0]])},
        coords={"time": [np.datetime64(t0)], "fhr": [0, 6]},
    )


def test_setup_nested_global_resolves_target_grid_path(monkeypatch):
    config = {
        "model_type": "nested-global",
        "anemoi_reference_dataset_kwargs": {"path": "reference.zarr"},
        "horizontal_regrid_kwargs": {"method": "bilinear"},
    }

    forwarded = {}

    def prepare_target(**kwargs):
        forwarded["reference"] = dict(kwargs["anemoi_reference_dataset_kwargs"])
        forwarded["regrid"] = dict(kwargs["horizontal_regrid_kwargs"])
        return "target-grid.nc", "mask"

    prepare = mock.Mock(side_effect=prepare_target)
    monkeypatch.setattr(spatial_forecast, "prepare_regrid_target_mask", prepare)

    spatial_forecast._setup_nested_global(config)

    assert config["horizontal_regrid_kwargs"]["target_grid_path"] == "target-grid.nc"
    prepare.assert_called_once()
    assert forwarded == {
        "reference": {"path": "reference.zarr"},
        "regrid": {"method": "bilinear"},
    }


def test_setup_nested_global_does_not_change_other_model_types(monkeypatch):
    config = {"model_type": "global", "horizontal_regrid_kwargs": {}}
    prepare = mock.Mock()
    monkeypatch.setattr(spatial_forecast, "prepare_regrid_target_mask", prepare)

    spatial_forecast._setup_nested_global(config)

    assert config["horizontal_regrid_kwargs"] == {}
    prepare.assert_not_called()


def test_truncate_lead_time_is_inclusive_and_none_keeps_original():
    dataset = xr.Dataset(
        {"temperature": ("time", np.arange(4.0))},
        coords={
            "time": np.array(
                ["2024-01-01T00", "2024-01-01T06", "2024-01-01T12", "2024-01-01T18"],
                dtype="datetime64[h]",
            )
        },
    )

    truncated = spatial_forecast._truncate_lead_time(dataset, 12)

    assert truncated.sizes["time"] == 3
    np.testing.assert_array_equal(truncated["temperature"], [0.0, 1.0, 2.0])
    assert spatial_forecast._truncate_lead_time(dataset, None) is dataset


@pytest.mark.parametrize("from_anemoi", [True, False])
def test_open_forecast_routes_to_configured_loader(monkeypatch, from_anemoi):
    config = {
        "path": "forecast-data",
        "model_type": "nested-global",
        "from_anemoi": from_anemoi,
        "lam_index": 8,
        "trim_edge": 2,
        "lcc_info": {"n_x": 4, "n_y": 4},
        "horizontal_regrid_kwargs": {"target_grid_path": "grid.nc"},
    }
    result = xr.Dataset()
    anemoi_loader = mock.Mock(return_value=result)
    zarr_loader = mock.Mock(return_value=result)
    monkeypatch.setattr(spatial_forecast, "open_anemoi_inference_dataset", anemoi_loader)
    monkeypatch.setattr(spatial_forecast, "open_forecast_zarr_dataset", zarr_loader)

    returned = spatial_forecast._open_forecast(
        config, "2024-02-03T06", pd.Timestamp("2024-02-03T06"), 48, [500], ["temperature"]
    )

    assert returned is result
    if from_anemoi:
        anemoi_loader.assert_called_once_with(
            "forecast-data/2024-02-03T06.48h.nc",
            model_type="nested-global",
            lam_index=8,
            trim_edge=2,
            load=True,
            reshape_cell_to_2d=True,
            horizontal_regrid_kwargs={"target_grid_path": "grid.nc"},
            levels=[500],
            vars_of_interest=["temperature"],
            lcc_info={"n_x": 4, "n_y": 4},
        )
        zarr_loader.assert_not_called()
    else:
        zarr_loader.assert_called_once_with(
            "forecast-data",
            t0=pd.Timestamp("2024-02-03T06"),
            trim_edge=2,
            load=True,
            reshape_cell_to_2d=True,
            levels=[500],
            vars_of_interest=["temperature"],
            lcc_info={"n_x": 4, "n_y": 4},
        )
        anemoi_loader.assert_not_called()


def test_decompose_from_zarr_calculates_bias_variance_and_rmse(monkeypatch):
    values = np.array([[[[[1.0]]], [[[3.0]]]], [[[[3.0]]], [[[5.0]]]]])
    dataset = xr.Dataset(
        {"temperature": (("t0", "fhr", "level", "y", "x"), values)},
        coords={
            "t0": np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"),
            "fhr": [0, 6],
            "lead_time": ("fhr", np.array([0, 6], dtype="timedelta64[h]")),
            "level": [500],
            "y": [0],
            "x": [0],
        },
    )
    monkeypatch.setattr(spatial_forecast.xr, "open_zarr", lambda _: dataset)

    result = spatial_forecast.decompose_from_zarr("differences.zarr")

    assert set(result.data_vars) == {
        "temperature_bias",
        "temperature_variance",
        "temperature_rmse",
    }
    np.testing.assert_allclose(result["temperature_bias"].values.ravel(), [2.0, 4.0])
    np.testing.assert_allclose(result["temperature_variance"].values.ravel(), [1.0, 1.0])
    np.testing.assert_allclose(result["temperature_rmse"].values.ravel(), [np.sqrt(5.0), np.sqrt(17.0)])


@pytest.mark.parametrize(
    ("groupby", "coordinate", "expected_labels"),
    [
        ("init_hour", "init_hour", [0, 12]),
        ("valid_hour", "valid_hour", [0, 6, 12, 18]),
        ("month", "month", [1, 2]),
        ("season", "season", ["DJF"]),
    ],
)
def test_decompose_from_zarr_groups_by_requested_time_attribute(
    monkeypatch, groupby, coordinate, expected_labels
):
    values = np.array([[[[[1.0]]], [[[2.0]]]], [[[[3.0]]], [[[4.0]]]]])
    dataset = xr.Dataset(
        {"temperature": (("t0", "fhr", "level", "y", "x"), values)},
        coords={
            "t0": np.array(["2024-01-01T00", "2024-02-01T12"], dtype="datetime64[h]"),
            "fhr": [0, 6],
            "lead_time": ("fhr", np.array([0, 6], dtype="timedelta64[h]")),
            "level": [500],
            "y": [0],
            "x": [0],
        },
    )
    monkeypatch.setattr(spatial_forecast.xr, "open_zarr", lambda _: dataset)

    result = spatial_forecast.decompose_from_zarr("differences.zarr", groupby=groupby)

    assert result[coordinate].values.tolist() == expected_labels
    assert "temperature_bias" in result
    assert "temperature_variance" in result
    assert "temperature_rmse" in result


def test_decompose_from_zarr_rejects_unknown_groupby(monkeypatch):
    monkeypatch.setattr(spatial_forecast.xr, "open_zarr", lambda _: xr.Dataset())

    with pytest.raises(ValueError, match="Unknown groupby='week'"):
        spatial_forecast.decompose_from_zarr("differences.zarr", groupby="week")


def test_sum_dataset_across_ranks_returns_reduced_data_on_root(monkeypatch):
    mpi = SimpleNamespace(SUM=object())
    mpi_module = ModuleType("mpi4py")
    mpi_module.MPI = mpi
    monkeypatch.setitem(sys.modules, "mpi4py", mpi_module)

    class Comm:
        def bcast(self, value, root):
            assert root == 0
            return value

        def Reduce(self, send, receive, op, root):
            assert op is mpi.SUM
            assert root == 0
            receive[...] = send

    topology = SimpleNamespace(comm=Comm(), is_root=True, root=0)
    dataset = xr.Dataset(
        {"temperature": (("fhr", "cell"), [[1.0, 2.0], [3.0, 4.0]])},
        coords={"fhr": [0, 6], "cell": [0, 1]},
    )

    result = spatial_forecast._sum_dataset_across_ranks(topology, dataset)

    xr.testing.assert_equal(result, dataset)


def test_sum_dataset_across_ranks_zero_fills_empty_non_root(monkeypatch):
    mpi = SimpleNamespace(SUM=object())
    mpi_module = ModuleType("mpi4py")
    mpi_module.MPI = mpi
    monkeypatch.setitem(sys.modules, "mpi4py", mpi_module)
    specs = [("temperature", ("fhr",), (2,), np.dtype("float64").str)]

    class Comm:
        def bcast(self, value, root):
            assert value is None
            assert root == 0
            return specs

        def Reduce(self, send, receive, op, root):
            np.testing.assert_array_equal(send, [0.0, 0.0])
            assert receive is None
            assert op is mpi.SUM
            assert root == 0

    topology = SimpleNamespace(comm=Comm(), is_root=False, root=0)

    assert spatial_forecast._sum_dataset_across_ranks(topology, None) is None


def test_write_diff_region_expands_t0_and_writes_one_region(monkeypatch, tmp_path):
    dataset = xr.Dataset(
        {"temperature": (("fhr", "y", "x"), np.arange(8.0).reshape(2, 2, 2))},
        coords={
            "fhr": [0, 6],
            "y": [0, 1],
            "x": [0, 1],
            "latitude": (("y", "x"), [[30.0, 30.0], [31.0, 31.0]]),
        },
    )
    written = {}

    def fake_to_zarr(ds, path, region):
        written["dataset"] = ds
        written["path"] = path
        written["region"] = region

    monkeypatch.setattr(xr.Dataset, "to_zarr", fake_to_zarr)

    spatial_forecast._write_diff_region(
        str(tmp_path / "diff.zarr"), dataset, np.datetime64("2024-02-03T06"), 2
    )

    assert written["path"] == str(tmp_path / "diff.zarr")
    assert written["region"] == {"t0": slice(2, 3)}
    np.testing.assert_array_equal(
        written["dataset"]["t0"].values,
        np.array(["2024-02-03T06"], dtype="datetime64[ns]"),
    )
    np.testing.assert_array_equal(written["dataset"]["temperature"].isel(t0=0), dataset["temperature"])
    assert all("t0" in written["dataset"][coord].dims for coord in written["dataset"].coords)


def test_main_rejects_keep_t0_with_mpi():
    config = {
        "topo": SimpleNamespace(size=2, rank=0, is_root=True),
        "use_mpi": True,
        "keep_t0": True,
        "lead_time": 48,
    }

    with pytest.raises(NotImplementedError, match="keep_t0=True is not supported with MPI"):
        spatial_forecast.main(config)


def test_main_serial_run_averages_metrics_across_initializations(monkeypatch, tmp_path):
    topo = SimpleNamespace(size=1, rank=0, is_root=True)
    config = {
        "topo": topo,
        "use_mpi": False,
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "freq": "D",
        "lead_time": 12,
        "output_path": str(tmp_path),
        "forecast1": {"model_type": "candidate"},
        "forecast2": {"model_type": "baseline"},
    }

    def open_forecast(fc_config, st0, t0, *_args):
        value = float(t0.day)
        if fc_config["model_type"] == "baseline":
            value += 1.0
        return forecast_dataset(t0, value)

    def metric_result(name, target, *_args, **_kwargs):
        first_value = float(target["temperature"].mean().item())
        return xr.Dataset(
            {name: ("fhr", [first_value, first_value + 2.0])},
            coords={"fhr": [0, 6]},
        )

    written = {}

    def fake_to_netcdf(dataset, path):
        written[path] = dataset.copy()

    monkeypatch.setattr(spatial_forecast, "_open_forecast", open_forecast)
    monkeypatch.setattr(spatial_forecast, "get_gridcell_area_weights", lambda *_args, **_kwargs: 1.0)
    monkeypatch.setattr(
        spatial_forecast,
        "rmse",
        lambda target, prediction, **kwargs: metric_result("rmse", target),
    )
    monkeypatch.setattr(
        spatial_forecast,
        "mae",
        lambda target, prediction, **kwargs: metric_result("mae", target),
    )
    monkeypatch.setattr(xr.Dataset, "to_netcdf", fake_to_netcdf)

    spatial_forecast.main(config)

    rmse_path = f"{tmp_path}/spatial.rmse.candidatevbaseline.fc1vfc2.nc"
    mae_path = f"{tmp_path}/spatial.mae.candidatevbaseline.fc1vfc2.nc"
    assert set(written) == {rmse_path, mae_path}
    np.testing.assert_allclose(written[rmse_path]["rmse"].values, [2.0, 4.0])
    np.testing.assert_allclose(written[mae_path]["mae"].values, [2.0, 4.0])
