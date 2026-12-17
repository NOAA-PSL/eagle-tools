from unittest import mock

import numpy as np
import pytest
import xarray as xr

from eagle.tools import nested

from synthetic import LAT, LON


@pytest.mark.parametrize("names", [("latitude", "longitude"), ("latitude",), ()])
def test_rename_shortens_present_coordinate_names(names):
    xds = xr.Dataset({name: ("x", [1.0]) for name in names} | {"t2m": ("x", [2.0])})

    result = nested._rename(xds)

    assert set(result) == {name[:3] for name in names} | {"t2m"}


@pytest.mark.parametrize(("n_x", "n_y", "x", "y"), [(25, 10, [0, 10, 20, 24], [0, 9]), (11, 1, [0, 10], [0])])
def test_get_nested_plot_box_takes_every_10th_index_plus_last(n_x, n_y, x, y):
    n_lam = n_x * n_y
    lon = np.arange(n_lam + 3, dtype=float)
    xds = xr.Dataset(
        {"t2m": ("cell", np.zeros(n_lam + 3))},
        coords={"latitude": ("cell", -lon), "longitude": ("cell", lon)},
    )

    box = nested.get_nested_plot_box(xds, n_lam, {"n_x": n_x, "n_y": n_y})

    np.testing.assert_array_equal(box["x"], x)
    np.testing.assert_array_equal(box["y"], y)
    np.testing.assert_array_equal(box["longitude"], lon[:n_lam].reshape(n_y, n_x))
    np.testing.assert_array_equal(box["latitude"], -box["longitude"])


@pytest.mark.parametrize("as_coord", [False, True])
def test_prepare_regrid_target_mask_uses_existing_mask(tmp_path, as_coord):
    mask = (("lat", "lon"), np.eye(4))
    tds = xr.Dataset(coords={"lat": LAT, "lon": LON})
    tds = tds.assign_coords(mask=mask) if as_coord else tds.assign(mask=mask)
    tds.to_netcdf(tmp_path / "target.nc")

    path, result = nested.prepare_regrid_target_mask({}, {"target_grid_path": str(tmp_path / "target.nc")})

    assert path == str(tmp_path / "target.nc")
    np.testing.assert_array_equal(result, np.eye(4))


def test_prepare_regrid_target_mask_computes_and_stores_missing_mask(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIDS", str(tmp_path))
    xr.Dataset(coords={"latitude": LAT, "longitude": LON}).to_netcdf(tmp_path / "target.nc")
    global_mask = np.arange(16) % 3 == 0
    ads = mock.Mock(global_mask=global_mask)

    with mock.patch.object(nested.anemoi.datasets, "open_dataset", return_value=ads) as open_dataset:
        path, mask = nested.prepare_regrid_target_mask({"dataset": "x.zarr"}, {"target_grid_path": "$GRIDS/target.nc"})

    open_dataset.assert_called_once_with(dataset="x.zarr")
    assert path == str(tmp_path / "target_with_mask.nc")
    expected = np.where(global_mask, 0, 1).reshape(4, 4)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(xr.open_dataset(path)["mask"], expected)


@pytest.mark.parametrize("kwargs", [{}, {"regridder_kwargs": {}}, {"regridder_kwargs": {"method": "bilinear"}}])
def test_regrid_nested_to_latlon_requires_conservative_normed(kwargs):
    with pytest.raises(AssertionError):
        nested.regrid_nested_to_latlon(xr.Dataset(), 0, {}, kwargs)


def test_reconstruct_nested_dataset_puts_lam_cells_before_global_cutout(tmp_path):
    global_ds = xr.Dataset(
        {"t2m": (("latitude", "longitude"), [[0.0, 1.0], [2.0, 3.0]])},
        coords={"latitude": [10.0, 0.0], "longitude": [0.0, 10.0], "nest_mask": (("latitude", "longitude"), [[1, 0], [0, 0]])},
    )
    lam_ds = xr.Dataset(
        {"t2m": (("y", "x"), [[10.0, 11.0], [12.0, 13.0]])},
        coords={
            "y": [0, 1],
            "x": [0, 1],
            "latitude": (("y", "x"), [[10.0, 10.0], [5.0, 5.0]]),
            "longitude": (("y", "x"), [[0.0, 5.0], [0.0, 5.0]]),
        },
    )
    global_ds.to_netcdf(tmp_path / "global.nc")

    result = nested.reconstruct_nested_dataset(str(tmp_path / "global.nc"), lam_ds)

    assert result.attrs["lam_index"] == 4
    np.testing.assert_array_equal(result["t2m"], [10.0, 11.0, 12.0, 13.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(result["latitude"], [10.0, 10.0, 5.0, 5.0, 10.0, 0.0, 0.0])
    assert "nest_mask" not in result.coords
