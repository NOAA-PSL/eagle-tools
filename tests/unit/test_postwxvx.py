import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import postwxvx


@pytest.mark.parametrize(
    ("lead", "expected"),
    [
        ("6", 6), ("120", 120),
        ("0600", 6), ("0630", 6.5), ("0000", 0),
        ("060000", 6), ("063030", 6 + 30 / 60 + 30 / 3600), ("1200000", 120),
    ],
)
def test_parse_lead_time(lead, expected):
    result = postwxvx.parse_lead_time(lead)

    assert result == pytest.approx(expected)
    if expected == int(expected):
        assert isinstance(result, int)


def test_met_txtfile_to_dict_splits_header_from_values_at_version_line(tmp_path):
    fname = tmp_path / "cnt.txt"
    fname.write_text("VERSION MODEL\n\n  FCST_LEAD\tFBAR\nV11.1.0 EAGLE\n060000\t1.5\n")

    assert postwxvx.met_txtfile_to_dict(fname) == {
        "VERSION": "V11.1.0", "MODEL": "EAGLE", "FCST_LEAD": "060000", "FBAR": "1.5",
    }


def test_met_dict_to_dataset_separates_metadata_and_converts_values():
    mdict = {"VERSION": "V11", "MODEL": "EAGLE", "FCST_LEAD": "063000", "FBAR": "1.5e-3", "TOTAL": "100",
             "OBAR": "NA", "XYZ": "abc"}

    xds = postwxvx.met_dict_to_dataset(mdict)

    assert xds.attrs == {"VERSION": "V11", "MODEL": "EAGLE"}
    assert set(xds) == {"FCST_LEAD", "FBAR", "TOTAL", "OBAR", "XYZ"}
    np.testing.assert_array_equal(xds["fhr"], [6.5])
    assert xds["FBAR"].item() == 1.5e-3
    assert xds["TOTAL"].item() == 100
    assert np.isnan(xds["OBAR"].item())
    assert xds["XYZ"].item() == "abc"
    assert xds["FBAR"].attrs["long_name"] == "Forecast Mean"
    assert xds["XYZ"].attrs["long_name"] == "Unknown"


def test_main_loads_yaml_and_rejects_mpi(monkeypatch):
    calls = []
    monkeypatch.setattr("eagle.tools.utils.setup", lambda *a: calls.append(a) or {"topo": None, "use_mpi": True})

    with pytest.raises(NotImplementedError):
        postwxvx.main("postwxvx.yaml")
    assert calls == [("postwxvx.yaml", "postwxvx")]


def test_main_gathers_stats_and_fills_missing_files_with_nan(tmp_path, caplog):
    varname = "2t_heightAboveGround_0002"
    stats = tmp_path / "run" / "stats" / "20230101" / "00" / "006"
    stats.mkdir(parents=True)
    (stats / f"pre_{varname}_060000L_20230101_060000V_cnt.txt").write_text(
        "VERSION FCST_LEAD FBAR\nV11 060000 25.5\n"
    )
    config = {
        "topo": None,
        "use_mpi": False,
        "start_date": "2023-01-01T00",
        "end_date": "2023-01-01T12",
        "freq": "12h",
        "leadtimes": {"start": 0, "end": 6, "step": 6},
        "stat_prefix": "pre",
        "variable_prefixes": [varname],
        "work_path": str(tmp_path),
    }

    with caplog.at_level(logging.WARNING, logger="eagle.tools"):
        postwxvx.main(config)

    result = xr.open_dataset(tmp_path / "2m_temperature.nc")
    np.testing.assert_array_equal(result["t0"], pd.to_datetime(["2023-01-01T00", "2023-01-01T12"]))
    np.testing.assert_array_equal(result["fhr"], [0, 6])
    np.testing.assert_array_equal(result["FBAR"], [[np.nan, 25.5], [np.nan, np.nan]])
    assert sum("Failure for" in r.message for r in caplog.records) == 3
