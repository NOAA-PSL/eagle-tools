import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import prewxvx


@pytest.mark.parametrize("format", ["netcdf", "zarr", "grib"])
def test_write_dispatches_to_format_writer(format, tmp_path, monkeypatch):
    ds = xr.Dataset({"temperature": ("time", [1.0])})
    path = str(tmp_path / "forecast")
    calls = []

    monkeypatch.setattr(xr.Dataset, "to_netcdf", lambda self, output: calls.append(("netcdf", output)))
    monkeypatch.setattr(xr.Dataset, "to_zarr", lambda self, output, mode: calls.append(("zarr", output, mode)))
    monkeypatch.setitem(
        sys.modules,
        "eagle.tools.grib",
        SimpleNamespace(write_grib=lambda dataset, output: calls.append(("grib", output))),
    )

    prewxvx.write(ds, path, format)

    if format == "zarr":
        assert calls == [("zarr", path, "w")]
    else:
        assert calls == [(format, path)]


def test_write_chunks_only_dimensions_present(monkeypatch, tmp_path):
    ds = xr.Dataset({"temperature": ("time", [1.0])})
    chunk_calls = []
    monkeypatch.setattr(xr.Dataset, "chunk", lambda self, chunks: chunk_calls.append(chunks) or self)
    monkeypatch.setattr(xr.Dataset, "to_netcdf", lambda self, output: None)

    prewxvx.write(ds, str(tmp_path / "forecast.nc"), "netcdf", {"time": 1, "missing": 4})

    assert chunk_calls == [{"time": 1}]


@pytest.mark.parametrize(
    ("per_timestep", "per_variable"),
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_main_writes_expected_splits_and_metadata(per_timestep, per_variable, caplog):
    times = pd.date_range("2024-01-01", periods=2, freq="h")
    ds = xr.Dataset(
        {
            "b": (("time", "y", "x"), [[[np.nan]], [[2.0]]], {"diagnostic_note": "Existing note."}),
            "a": (("time", "y", "x"), [[[1.0]], [[3.0]]]),
        },
        coords={"time": times, "x": [0], "y": [0]},
    )
    config = {
        "topo": SimpleNamespace(size=1, rank=0),
        "forecast_path": "forecasts",
        "output_path": "output",
        "model_type": "lam",
        "lead_time": 12,
        "start_date": "2024-01-01T00",
        "end_date": "2024-01-01T00",
        "freq": "h",
        "per_timestep": per_timestep,
        "per_variable": per_variable,
        "attributes": {
            "dataset": {"source": "unit test"},
            "variables": {"a": {"units": "K"}, "missing": {"units": "ignored"}},
        },
    }
    written = []

    with (
        mock.patch.object(prewxvx, "open_anemoi_inference_dataset", return_value=ds) as open_dataset,
        mock.patch.object(prewxvx, "write", side_effect=lambda *args: written.append(args)) as write,
    ):
        prewxvx.main(config)

    base_path = "output/lam.2024-01-01T00.12h"
    if per_timestep and per_variable:
        expected_paths = [
            f"{base_path}.timestep_{timestep.strftime('%Y-%m-%dT%H')}.variable_{variable}.nc"
            for timestep in times
            for variable in ("a", "b")
        ]
    elif per_timestep:
        expected_paths = [
            f"{base_path}.timestep_{timestep.strftime('%Y-%m-%dT%H')}.nc" for timestep in times
        ]
    elif per_variable:
        expected_paths = [f"{base_path}.variable_{variable}.nc" for variable in ("a", "b")]
    else:
        expected_paths = [f"{base_path}.nc"]

    assert [call[1] for call in written] == expected_paths
    open_dataset.assert_called_once()
    assert open_dataset.call_args_list[0].kwargs["path"] == "forecasts/2024-01-01T00.12h.nc"
    assert open_dataset.call_args_list[0].kwargs["load"] is True
    for dataset, _, _, _ in written:
        assert list(dataset.data_vars) == sorted(dataset.data_vars)
        assert dataset.attrs["forecast_reference_time"] == str(times[0].to_datetime64())
        assert dataset.attrs["source"] == "unit test"
        assert "longitude" in dataset.dims and "latitude" in dataset.dims
        if "a" in dataset:
            assert dataset["a"].attrs["units"] == "K"
        if "b" in dataset:
            assert "Existing note." in dataset["b"].attrs["diagnostic_note"]
    assert "Variable 'missing' not found" in caplog.text


def test_main_uses_forecast_zarr_when_not_from_anemoi():
    times = pd.date_range("2024-01-01", periods=1, freq="h")
    ds = xr.Dataset({"temperature": (("time", "latitude", "longitude"), [[[1.0]]])}, coords={"time": times})
    config = {
        "topo": SimpleNamespace(size=1, rank=0),
        "forecast_path": "forecasts.zarr",
        "output_path": "output",
        "model_type": "global",
        "lead_time": 6,
        "start_date": "2024-01-01T00",
        "end_date": "2024-01-01T00",
        "freq": "h",
        "from_anemoi": False,
        "trim_forecast_edge": [1, 2, 3, 4],
    }

    with (
        mock.patch.object(prewxvx, "open_forecast_zarr_dataset", return_value=ds) as open_dataset,
        mock.patch.object(prewxvx, "open_anemoi_inference_dataset") as open_anemoi,
        mock.patch.object(prewxvx, "write") as write,
    ):
        prewxvx.main(config)

    open_dataset.assert_called_once()
    assert open_dataset.call_args.args == ("forecasts.zarr",)
    assert open_dataset.call_args.kwargs["trim_edge"] == [1, 2, 3, 4]
    open_anemoi.assert_not_called()
    assert write.call_args.args[1] == "output/global.2024-01-01T00.6h.nc"


def test_main_prepares_nested_global_mask():
    times = pd.date_range("2024-01-01", periods=1, freq="h")
    ds = xr.Dataset(
        {"temperature": (("time", "latitude", "longitude"), [[[1.0]]])},
        coords={"time": times, "latitude": [0], "longitude": [0]},
    )
    mask = xr.DataArray([[1]], dims=("lat", "lon"), coords={"lat": [0], "lon": [0]})
    regrid_kwargs = {}
    config = {
        "topo": SimpleNamespace(size=1, rank=0),
        "forecast_path": "forecasts",
        "output_path": "output",
        "model_type": "nested-global",
        "lead_time": 6,
        "start_date": "2024-01-01T00",
        "end_date": "2024-01-01T00",
        "freq": "h",
        "forecast_regrid_kwargs": regrid_kwargs,
        "anemoi_reference_dataset_kwargs": {"path": "reference"},
    }

    with (
        mock.patch.object(prewxvx, "prepare_regrid_target_mask", return_value=("target.zarr", mask)) as prepare,
        mock.patch.object(prewxvx, "open_anemoi_inference_dataset", return_value=ds),
        mock.patch.object(prewxvx, "write") as write,
    ):
        prewxvx.main(config)

    assert regrid_kwargs["target_grid_path"] == "target.zarr"
    prepare.assert_called_once_with(
        anemoi_reference_dataset_kwargs={"path": "reference"},
        horizontal_regrid_kwargs=regrid_kwargs,
    )
    output_dataset = write.call_args.args[0]
    assert "nest_mask" in output_dataset.coords
    assert output_dataset["nest_mask"].attrs["long_name"] == "Nest mask"