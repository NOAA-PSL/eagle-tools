"""
Unit tests for the nested module.

Tests for functions that handle nested model datasets: regridding,
reconstruction, and LAM handling.
"""

import logging
import os
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import nested
from synthetic import CELL_LAT, CELL_LON, DATES, LAT, LON, N_CELL, VARIABLES, make_cell_ds, truth_at


# --- _rename ---


class TestRename:
    """Tests for _rename function."""

    def test_rename_latitude_to_lat(self):
        """Test that 'latitude' is renamed to 'lat'."""
        xds = xr.Dataset({"latitude": ("x", np.array([1.0, 2.0]))})
        
        result = nested._rename(xds)
        
        assert "lat" in result
        assert "latitude" not in result
        np.testing.assert_array_equal(result["lat"].values, [1.0, 2.0])

    def test_rename_longitude_to_lon(self):
        """Test that 'longitude' is renamed to 'lon'."""
        xds = xr.Dataset({"longitude": ("x", np.array([10.0, 20.0]))})
        
        result = nested._rename(xds)
        
        assert "lon" in result
        assert "longitude" not in result
        np.testing.assert_array_equal(result["lon"].values, [10.0, 20.0])

    def test_rename_both_coordinates(self):
        """Test that both latitude and longitude are renamed."""
        xds = xr.Dataset({
            "latitude": ("x", np.array([1.0, 2.0])),
            "longitude": ("x", np.array([10.0, 20.0])),
        })
        
        result = nested._rename(xds)
        
        assert "lat" in result
        assert "lon" in result
        assert "latitude" not in result
        assert "longitude" not in result

    def test_rename_missing_latitude_does_not_error(self):
        """Test that missing 'latitude' does not cause an error."""
        xds = xr.Dataset({"longitude": ("x", np.array([10.0, 20.0]))})
        
        result = nested._rename(xds)
        
        assert "lon" in result
        assert "longitude" not in result

    def test_rename_missing_longitude_does_not_error(self):
        """Test that missing 'longitude' does not cause an error."""
        xds = xr.Dataset({"latitude": ("x", np.array([1.0, 2.0]))})
        
        result = nested._rename(xds)
        
        assert "lat" in result
        assert "latitude" not in result

    def test_rename_preserves_other_variables(self):
        """Test that other variables are preserved during rename."""
        xds = xr.Dataset({
            "latitude": ("x", np.array([1.0, 2.0])),
            "data": ("x", np.array([100.0, 200.0])),
        })
        
        result = nested._rename(xds)
        
        assert "data" in result
        np.testing.assert_array_equal(result["data"].values, [100.0, 200.0])

    def test_rename_idempotent(self):
        """Test that _rename is idempotent (calling twice doesn't change result)."""
        xds = xr.Dataset({
            "latitude": ("x", np.array([1.0, 2.0])),
            "longitude": ("x", np.array([10.0, 20.0])),
        })
        
        renamed_once = nested._rename(xds)
        renamed_twice = nested._rename(renamed_once)
        
        # Should be identical
        assert "lat" in renamed_twice
        assert "lon" in renamed_twice
        assert "latitude" not in renamed_twice
        assert "longitude" not in renamed_twice


# --- get_nested_plot_box ---


class TestGetNestedPlotBox:
    """Tests for get_nested_plot_box function."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample nested dataset with coordinate variables."""
        n_cell = 32
        lat = np.linspace(90, -90, n_cell)
        lon = np.linspace(0, 360, n_cell, endpoint=False)
        
        xds = xr.Dataset({
            "t2m": (("time", "cell"), np.random.randn(3, n_cell)),
        },
        coords={
            "time": DATES[:3],
            "cell": np.arange(n_cell),
            "latitude": ("cell", lat),
            "longitude": ("cell", lon),
        })
        return xds

    def test_get_nested_plot_box_selects_lam_portion(self, sample_dataset):
        """Test that LAM portion is correctly selected."""
        lam_index = 16  # 16 cells
        lcc_info = {"n_x": 4, "n_y": 4}
        
        result = nested.get_nested_plot_box(sample_dataset, lam_index, lcc_info)
        
        assert "x" in result
        assert "y" in result
        assert "longitude" in result
        assert "latitude" in result

    def test_get_nested_plot_box_includes_every_10th_index(self, sample_dataset):
        """Test that every 10th index is included in the box."""
        lam_index = 16
        lcc_info = {"n_x": 4, "n_y": 4}  # 16 cells
        
        result = nested.get_nested_plot_box(sample_dataset, lam_index, lcc_info)
        
        # Verify x and y contain expected indices
        assert len(result["x"]) > 0
        assert len(result["y"]) > 0
        assert result["x"][0] == 0  # First index
        assert result["x"][-1] == lcc_info["n_x"] - 1  # Last x index

    def test_get_nested_plot_box_returns_coordinates(self, sample_dataset):
        """Test that coordinates are returned in the box."""
        lam_index = 16
        lcc_info = {"n_x": 4, "n_y": 4}
        
        result = nested.get_nested_plot_box(sample_dataset, lam_index, lcc_info)
        
        assert isinstance(result["longitude"], np.ndarray)
        assert isinstance(result["latitude"], np.ndarray)
        # After reshape_cell_to_xy, coordinates are 2D arrays
        assert result["longitude"].ndim == 2
        assert result["latitude"].ndim == 2
        assert result["longitude"].shape == (lcc_info["n_y"], lcc_info["n_x"])

    def test_get_nested_plot_box_includes_last_index(self, sample_dataset):
        """Test that the last index is always included."""
        lam_index = 16
        lcc_info = {"n_x": 4, "n_y": 4}
        
        result = nested.get_nested_plot_box(sample_dataset, lam_index, lcc_info)
        
        # Last index in y dimension should be included
        assert result["y"][-1] == lcc_info["n_y"] - 1


# --- prepare_regrid_target_mask ---


class TestPrepareRegridTargetMask:
    """Tests for prepare_regrid_target_mask function."""

    def test_prepare_regrid_target_mask_finds_existing_mask(self, tmp_path):
        """Test that existing mask is found."""
        # Create a target dataset with mask
        target_path = tmp_path / "target.nc"
        target_ds = xr.Dataset({
            "mask": (("lat", "lon"), np.ones((4, 4))),
        },
        coords={
            "lat": LAT,
            "lon": LON,
        })
        target_ds.to_netcdf(target_path)
        
        anemoi_kwargs = {"path": "dummy.zarr"}
        regrid_kwargs = {"target_grid_path": str(target_path)}
        
        result_path, mask = nested.prepare_regrid_target_mask(anemoi_kwargs, regrid_kwargs)
        
        assert result_path == str(target_path)
        assert mask is not None
        assert mask.dims == ("lat", "lon")

    def test_prepare_regrid_target_mask_finds_mask_in_coords(self, tmp_path):
        """Test that mask in coordinates is recognized."""
        target_path = tmp_path / "target.nc"
        target_ds = xr.Dataset(
        {},
        coords={
            "lat": LAT,
            "lon": LON,
            "mask": (("lat", "lon"), np.ones((4, 4))),
        })
        target_ds.to_netcdf(target_path)
        
        anemoi_kwargs = {"path": "dummy.zarr"}
        regrid_kwargs = {"target_grid_path": str(target_path)}
        
        result_path, mask = nested.prepare_regrid_target_mask(anemoi_kwargs, regrid_kwargs)
        
        assert result_path == str(target_path)
        assert mask is not None


# --- regrid_nested_to_latlon ---


class TestRegridNestedToLatlon:
    """Tests for regrid_nested_to_latlon function."""

    def test_regrid_nested_to_latlon_validates_regridder_kwargs(self):
        """Test that regridder_kwargs validation works."""
        xds = make_cell_ds()
        lcc_info = {"n_x": 4, "n_y": 4}
        regrid_kwargs = {}  # Missing required keys
        
        with pytest.raises(AssertionError):
            nested.regrid_nested_to_latlon(xds, lam_index=10, lcc_info=lcc_info, 
                                          horizontal_regrid_kwargs=regrid_kwargs)

    def test_regrid_nested_to_latlon_validates_method(self):
        """Test that method validation requires conservative_normed."""
        xds = make_cell_ds()
        lcc_info = {"n_x": 4, "n_y": 4}
        regrid_kwargs = {
            "regridder_kwargs": {"method": "bilinear"}  # Wrong method
        }
        
        with pytest.raises(AssertionError):
            nested.regrid_nested_to_latlon(xds, lam_index=10, lcc_info=lcc_info, 
                                          horizontal_regrid_kwargs=regrid_kwargs)


# --- Integration Tests ---


class TestNestedIntegration:
    """Integration tests for nested module functions."""

    def test_rename_then_reshape_pipeline(self):
        """Test that _rename works in a typical pipeline."""
        lat_values = LAT[:4]
        lon_values = LON[:4]
        xds = xr.Dataset({
            "t2m": (("time", "cell"), np.random.randn(2, 4)),
        },
        coords={
            "time": DATES[:2],
            "cell": np.arange(4),
            "latitude": ("cell", lat_values),
            "longitude": ("cell", lon_values),
        })
        
        renamed = nested._rename(xds)
        
        assert "lat" in renamed.coords
        assert "lon" in renamed.coords
        assert "latitude" not in renamed.coords
        assert "longitude" not in renamed.coords
        assert "t2m" in renamed.data_vars
