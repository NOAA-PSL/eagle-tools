import cfgrib
import eccodes
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import grib

TIMES = pd.to_datetime(["2024-01-01T06", "2024-01-01T12"])
LAT = [10.0, 0.0]
LON = [0.0, 10.0, 20.0]


def make_ds(**attrs):
    t2m = np.arange(24.0).reshape(2, 2, 2, 3) + 250
    t2m[0, 0, 0, 0] = np.nan
    return xr.Dataset(
        {
            "t2m": (("time", "member", "latitude", "longitude"), t2m),
            "t": (("time", "level", "latitude", "longitude"), np.arange(24.0).reshape(2, 2, 2, 3) + 200),
        },
        coords={"time": TIMES, "member": [1, 2], "level": [500, 850], "latitude": LAT, "longitude": LON},
        attrs=attrs,
    )


def grib_keys(path, *keys):
    with open(path, "rb") as f:
        out = []
        while (gid := eccodes.codes_grib_new_from_file(f)) is not None:
            out.append(tuple(eccodes.codes_get(gid, k) for k in keys))
            eccodes.codes_release(gid)
    return out


@pytest.fixture
def grib_file(tmp_path):
    path = str(tmp_path / "fc.grib")
    grib.write_grib(make_ds(forecast_reference_time="2024-01-01T00"), path)
    return path


def test_round_trip_preserves_values_members_levels_and_nans(grib_file):
    src = make_ds()

    with grib.open_anemoi_grib_dataset(grib_file, "global", load=True) as out:
        assert out["time"].values.tolist() == TIMES.values.tolist()
        assert out["member"].values.tolist() == [1, 2]
        assert out["level"].attrs["units"] == "hPa"
        np.testing.assert_array_equal(out["latitude"], [10, 10, 10, 0, 0, 0])
        np.testing.assert_array_equal(out["longitude"], LON * 2)
        np.testing.assert_allclose(
            out["t2m"].transpose("time", "member", "cell"), src["t2m"].values.reshape(2, 2, 6), atol=1e-3
        )
        np.testing.assert_allclose(
            out["t"].sel(level=[500, 850]).transpose("time", "level", "cell"),
            src["t"].values.reshape(2, 2, 6),
            atol=1e-3,
        )


def test_write_grib_sets_reference_time_step_and_keys(grib_file):
    keys = grib_keys(grib_file, "shortName", "dataDate", "dataTime", "step", "typeOfLevel", "level", "bitsPerValue")

    assert len(keys) == 8
    assert {k[1:4] for k in keys} == {(20240101, 0, 6), (20240101, 0, 12)}
    assert {k[4:6] for k in keys if k[0] == "2t"} == {("heightAboveGround", 2)}
    assert {k[4:6] for k in keys if k[0] == "t"} == {("isobaricInhPa", 500), ("isobaricInhPa", 850)}
    assert {k[6] for k in keys} == {24}


def test_write_grib_defaults_reference_to_first_time_and_adds_time_dim(tmp_path):
    path = str(tmp_path / "fc.grib")
    ds = make_ds().isel(time=0)[["t"]]

    grib.write_grib(ds, path, bits_per_value=12)

    assert grib_keys(path, "dataTime", "step", "bitsPerValue") == [(600, 0, 12)] * 2


@pytest.mark.parametrize(
    ("ds", "match"),
    [
        (make_ds().rename(latitude="y"), "missing 'latitude'"),
        (make_ds().rename(longitude="x"), "missing 'longitude'"),
        (make_ds().expand_dims(extra=[0]), "unsupported dims"),
    ],
)
def test_write_grib_rejects_unsupported_layouts(tmp_path, ds, match):
    with pytest.raises(ValueError, match=match):
        grib.write_grib(ds, str(tmp_path / "fc.grib"))


def test_open_subsets_reshapes_and_passes_backend_kwargs(grib_file):
    with grib.open_anemoi_grib_dataset(
        grib_file,
        "global",
        levels=[850],
        reshape_cell_to_2d=True,
        backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},
    ) as out:
        assert list(out.data_vars) == ["t"]
        assert out["level"].values.tolist() == [850]
        assert out["t"].dims == ("time", "level", "latitude", "longitude")


def test_open_rejects_invalid_model_type(grib_file):
    with pytest.raises(ValueError, match="'global' or 'lam'"):
        grib.open_anemoi_grib_dataset(grib_file, "nested")


def test_open_rejects_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cfgrib, "open_datasets", lambda *_a, **_k: [])
    with pytest.raises(ValueError, match="No GRIB fields"):
        grib.open_anemoi_grib_dataset(str(tmp_path / "empty.grib"), "global")


def test_open_rejects_multiple_initialization_times(tmp_path):
    paths = [str(tmp_path / f"{h}.grib") for h in ("00", "06")]
    for path, ref in zip(paths, ["2024-01-01T00", "2024-01-01T06"]):
        grib.write_grib(make_ds(forecast_reference_time=ref)[["t"]], path)
    combined = tmp_path / "both.grib"
    combined.write_bytes(b"".join(open(p, "rb").read() for p in paths))

    with pytest.raises(ValueError, match="single initialization time"):
        grib.open_anemoi_grib_dataset(str(combined), "global")
