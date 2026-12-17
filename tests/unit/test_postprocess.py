from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import postprocess


def make_cell_dataset():
    return xr.Dataset(
        {
            "surface": (("time", "cell"), np.arange(8).reshape(2, 4)),
            "upper": (("time", "level", "cell"), np.arange(16).reshape(2, 2, 4)),
        },
        coords={
            "time": np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]"),
            "level": [500, 850],
            "cell": np.arange(4),
            "latitude": ("cell", [1.0, 0.0, 1.0, 0.0]),
            "longitude": ("cell", [11.0, 10.0, 10.0, 11.0]),
        },
    )


def test_open_raw_inference_opens_and_converts_dataset():
    raw = xr.Dataset()
    converted = xr.Dataset()

    with (
        mock.patch.object(postprocess.xr, "open_dataset", return_value=raw) as open_dataset,
        mock.patch.object(
            postprocess, "convert_anemoi_inference_dataset", return_value=converted
        ) as convert,
    ):
        result = postprocess.open_raw_inference("forecast.nc")

    assert result is converted
    open_dataset.assert_called_once_with("forecast.nc", chunks="auto")
    convert.assert_called_once_with(raw)


@pytest.mark.parametrize(
    ("area", "expected"),
    [
        ("lam", [0, 1]),
        ("global", [2, 3]),
    ],
)
def test_mask_values_selects_lam_or_global_cells(area, expected):
    dataset = xr.Dataset(
        {"temperature": ("cell", [10, 11, 12, 13])},
        coords={"cell": np.arange(4)},
    )

    result = postprocess.mask_values(area, dataset, 2)

    np.testing.assert_array_equal(result["cell"].values, expected)
    np.testing.assert_array_equal(result["temperature"].values, np.array([10, 11, 12, 13])[expected])


def test_mask_values_rejects_unknown_area():
    with pytest.raises(ValueError, match="area_to_return must be either"):
        postprocess.mask_values("conus", xr.Dataset(coords={"cell": [0]}), 1)


def test_create_2d_grid_uses_lcc_shape_and_preserves_cell_order():
    dataset = make_cell_dataset()

    result = postprocess.create_2D_grid(
        dataset,
        ["surface", "upper"],
        lcc_info={"lat_length": 2, "lon_length": 2},
    )

    assert result["surface"].dims == ("time", "y", "x")
    assert result["upper"].dims == ("time", "level", "y", "x")
    np.testing.assert_array_equal(result["surface"].values, np.arange(8).reshape(2, 2, 2))
    np.testing.assert_array_equal(result["latitude"].values, [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(result["longitude"].values, [[11.0, 10.0], [10.0, 11.0]])
    assert result["surface"].data.flags.c_contiguous
    assert result["upper"].data.flags.c_contiguous


def test_create_2d_grid_sorts_cells_into_latitude_longitude_order():
    dataset = make_cell_dataset()

    result = postprocess.create_2D_grid(dataset, ["surface", "upper"])

    assert result["surface"].dims == ("time", "latitude", "longitude")
    assert result["upper"].dims == ("time", "level", "latitude", "longitude")
    np.testing.assert_array_equal(result["latitude"].values, [0.0, 1.0])
    np.testing.assert_array_equal(result["longitude"].values, [10.0, 11.0])
    np.testing.assert_array_equal(result["surface"].values[0], [[1, 3], [2, 0]])
    np.testing.assert_array_equal(result["surface"].values[1], [[5, 7], [6, 4]])
    assert result["surface"].data.flags.c_contiguous


def test_make_contiguous_converts_noncontiguous_variables():
    values = np.arange(12.0).reshape(2, 2, 3).transpose(0, 2, 1)
    dataset = xr.Dataset({"field": (("time", "x", "y"), values)})
    assert not dataset["field"].data.flags.c_contiguous

    result = postprocess.make_contiguous(dataset)

    assert result is dataset
    assert result["field"].data.flags.c_contiguous
    np.testing.assert_array_equal(result["field"].values, values)


@pytest.mark.parametrize(
    ("horizontal_dims", "expected_dims"),
    [
        (("y", "x"), ("time", "level", "y", "x")),
        (("latitude", "longitude"), ("time", "level", "latitude", "longitude")),
    ],
)
def test_final_steps_sets_reference_time_and_dimension_order(horizontal_dims, expected_dims):
    dims = ("level", "time", *horizontal_dims)
    shape = (2, 1, 2, 3)
    dataset = xr.Dataset(
        {"field": (dims, np.zeros(shape))},
        coords={
            "time": np.array(["2024-02-03T06"], dtype="datetime64[h]"),
            "level": [500, 850],
            horizontal_dims[0]: np.arange(2),
            horizontal_dims[1]: np.arange(3),
        },
    )

    result = postprocess.final_steps(dataset, dataset["time"])

    assert result["field"].dims == expected_dims
    assert result.attrs["forecast_reference_time"] == str(dataset["time"].values[0])


def test_regrid_ds_configures_bilinear_regridder(monkeypatch):
    source = xr.Dataset()
    target = xr.Dataset()
    expected = xr.Dataset()
    regridder = mock.Mock(return_value=expected)
    factory = mock.Mock(return_value=regridder)
    monkeypatch.setattr(postprocess.xe, "Regridder", factory)

    result = postprocess.regrid_ds(source, target)

    assert result is expected
    factory.assert_called_once_with(
        source,
        target,
        method="bilinear",
        unmapped_to_nan=True,
    )
    regridder.assert_called_once_with(source)


def test_get_conus_ds_out_builds_coordinate_axes_and_units():
    result = postprocess.get_conus_ds_out(
        xr.Dataset(),
        xr.Dataset(),
        {
            "res": 0.5,
            "lat_min": 30.0,
            "lat_max": 32.0,
            "lon_min": -100.0,
            "lon_max": -99.0,
        },
    )

    np.testing.assert_allclose(result["latitude"].values, [30.0, 30.5, 31.0, 31.5])
    np.testing.assert_allclose(result["longitude"].values, [-100.0, -99.5])
    assert result["latitude"].attrs["units"] == "degrees_north"
    assert result["longitude"].attrs["units"] == "degrees_east"


def test_flatten_grid_drops_cells_missing_the_first_variable():
    dataset = xr.Dataset(
        {
            "temperature": (("time", "latitude", "longitude"), [[[1.0, np.nan], [3.0, 4.0]]]),
            "wind": (("time", "latitude", "longitude"), [[[10.0, 20.0], [30.0, 40.0]]]),
        },
        coords={"time": [0], "latitude": [30.0, 31.0], "longitude": [-100.0, -99.0]},
    )

    result = postprocess.flatten_grid(dataset, ["temperature", "wind"])

    assert result["temperature"].dims == ("time", "cell")
    assert result.sizes["cell"] == 3
    np.testing.assert_array_equal(result["cell"].values, [0, 1, 2])
    np.testing.assert_array_equal(result["temperature"].values, [[1.0, 3.0, 4.0]])
    np.testing.assert_array_equal(result["wind"].values, [[10.0, 30.0, 40.0]])


def test_combine_lam_w_global_offsets_global_cell_indices():
    global_part = xr.Dataset(
        {"temperature": (("time", "cell"), [[20.0, 30.0]])},
        coords={"time": [0], "cell": [0, 1]},
    )
    lam_part = xr.Dataset(
        {"temperature": (("time", "cell"), [[10.0, 11.0]])},
        coords={"time": [0], "cell": [0, 1]},
    )

    result = postprocess.combine_lam_w_global(global_part, lam_part)

    np.testing.assert_array_equal(result["cell"].values, [2, 3, 0, 1])
    np.testing.assert_array_equal(result["temperature"].values, [[20.0, 30.0, 10.0, 11.0]])
    np.testing.assert_array_equal(global_part["cell"].values, [2, 3])


def test_postprocess_lam_only_runs_mask_grid_and_final_steps(monkeypatch):
    nested = xr.Dataset(coords={"time": [0]})
    masked = xr.Dataset()
    gridded = xr.Dataset()
    result = xr.Dataset()
    mask = mock.Mock(return_value=masked)
    create_grid = mock.Mock(return_value=gridded)
    finalize = mock.Mock(return_value=result)
    monkeypatch.setattr(postprocess, "mask_values", mask)
    monkeypatch.setattr(postprocess, "create_2D_grid", create_grid)
    monkeypatch.setattr(postprocess, "final_steps", finalize)

    returned = postprocess.postprocess_lam_only(
        nested,
        3,
        ["temperature"],
        ["temperature"],
        [500],
        {"lat_length": 2, "lon_length": 2},
    )

    assert returned is result
    mask.assert_called_once_with(area_to_return="lam", ds_nested=nested, lam_index=3)
    create_grid.assert_called_once_with(
        ds=masked,
        vars_of_interest=["temperature"],
        lcc_info={"lat_length": 2, "lon_length": 2},
    )
    finalize.assert_called_once_with(ds=gridded, time=nested["time"])


def test_postprocess_global_wires_regridded_lam_back_into_global(monkeypatch):
    nested = xr.Dataset(coords={"time": [0]})
    lam_cutout, global_cutout = xr.Dataset(), xr.Dataset()
    lam_grid, combined_grid = xr.Dataset(), xr.Dataset()
    conus_target, regridded, flattened = xr.Dataset(), xr.Dataset(), xr.Dataset()
    combined, result = xr.Dataset(), xr.Dataset()
    mask = mock.Mock(side_effect=[lam_cutout, global_cutout])
    create_grid = mock.Mock(side_effect=[lam_grid, combined_grid])
    target_grid = mock.Mock(return_value=conus_target)
    regrid = mock.Mock(return_value=regridded)
    flatten = mock.Mock(return_value=flattened)
    combine = mock.Mock(return_value=combined)
    finalize = mock.Mock(return_value=result)
    monkeypatch.setattr(postprocess, "mask_values", mask)
    monkeypatch.setattr(postprocess, "create_2D_grid", create_grid)
    monkeypatch.setattr(postprocess, "get_conus_ds_out", target_grid)
    monkeypatch.setattr(postprocess, "regrid_ds", regrid)
    monkeypatch.setattr(postprocess, "flatten_grid", flatten)
    monkeypatch.setattr(postprocess, "combine_lam_w_global", combine)
    monkeypatch.setattr(postprocess, "final_steps", finalize)
    global_info = {"res": 0.25}

    returned = postprocess.postprocess_global(
        nested,
        4,
        ["temperature"],
        ["temperature"],
        [500],
        {"lat_length": 2, "lon_length": 2},
        global_info,
    )

    assert returned is result
    assert [call.kwargs["area_to_return"] for call in mask.call_args_list] == ["lam", "global"]
    create_grid.assert_has_calls(
        [
            mock.call(ds=lam_cutout, vars_of_interest=["temperature"], lcc_info={"lat_length": 2, "lon_length": 2}),
            mock.call(ds=combined, vars_of_interest=["temperature"]),
        ]
    )
    target_grid.assert_called_once_with(global_cutout, lam_grid, global_info=global_info)
    regrid.assert_called_once_with(ds_to_regrid=lam_grid, ds_out=conus_target)
    flatten.assert_called_once_with(ds_to_flatten=regridded, vars_of_interest=["temperature"])
    combine.assert_called_once_with(
        ds_nested_w_lam_cutout=global_cutout,
        ds_lam_w_global_res=flattened,
    )
    finalize.assert_called_once_with(ds=combined_grid, time=nested["time"])


def test_run_processes_both_products_and_writes_forecast_files(monkeypatch):
    nested = xr.Dataset()
    lam_result = mock.Mock()
    global_result = mock.Mock()
    open_raw = mock.Mock(return_value=nested)
    lam = mock.Mock(return_value=lam_result)
    global_postprocess = mock.Mock(return_value=global_result)
    monkeypatch.setattr(postprocess, "open_raw_inference", open_raw)
    monkeypatch.setattr(postprocess, "postprocess_lam_only", lam)
    monkeypatch.setattr(postprocess, "postprocess_global", global_postprocess)
    config = {
        "vars_of_interest": ["temperature"],
        "level_variables": ["temperature"],
        "levels": [500],
        "lam_index": 10,
        "lcc_info": None,
        "global_info": {"res": 0.25},
        "raw_inference_files_base_path": "raw-forecasts",
    }

    result = postprocess.run("2024-03-04T06:30:00", config)

    assert result is None
    open_raw.assert_called_once_with(
        path_to_raw_inference="raw-forecasts/2024-03-04T06.240h.nc"
    )
    lam.assert_called_once_with(
        ds_nested=nested,
        lam_index=10,
        vars_of_interest=["temperature"],
        level_variables=["temperature"],
        levels=[500],
        lcc_info=None,
    )
    global_postprocess.assert_called_once_with(
        ds_nested=nested,
        lam_index=10,
        vars_of_interest=["temperature"],
        level_variables=["temperature"],
        levels=[500],
        lcc_info=None,
        global_info={"res": 0.25},
    )
    lam_result.to_netcdf.assert_called_once_with("lam_2024-03-04T06.240h.nc")
    global_result.to_netcdf.assert_called_once_with("global_2024-03-04T06.240h.nc")


def test_main_loads_setup_config_and_runs_each_date(monkeypatch):
    config = {
        "start_date": "2024-01-01",
        "end_date": "2024-01-03",
        "freq": "D",
    }
    setup = mock.Mock(return_value=config)
    run = mock.Mock()
    monkeypatch.setattr("eagle.tools.utils.setup", setup)
    monkeypatch.setattr(postprocess, "run", run)

    postprocess.main("postprocess.yaml")

    setup.assert_called_once_with("postprocess.yaml", "postprocess")
    assert [call.kwargs["initialization"] for call in run.call_args_list] == [
        "2024-01-01 00:00:00",
        "2024-01-02 00:00:00",
        "2024-01-03 00:00:00",
    ]
    assert all(call.kwargs["config"] is config for call in run.call_args_list)
