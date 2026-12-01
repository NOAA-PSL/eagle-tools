import logging
import xarray as xr
import numpy as np
import pandas as pd
from contextlib import ExitStack
from typing import Sequence
from eccodes import (
    codes_index_new_from_file,
    codes_index_get,
    codes_index_select,
    codes_new_from_index,
    codes_write,
    codes_release,
    codes_index_release,
    codes_grib_new_from_samples,
    codes_set,
    codes_set_values,
)

from eagle.tools.reshape import flatten_to_cell
from eagle.tools.reshape import reshape_cell_dim

logger = logging.getLogger("eagle.tools")

# Fallback GRIB keys (paramId, typeOfLevel, level) for variables lacking GRIB_* attributes
_GRIB_PARAMS = {
    "u10": (165, "heightAboveGround", 10),
    "v10": (166, "heightAboveGround", 10),
    "t2m": (167, "heightAboveGround", 2),
    "d2m": (168, "heightAboveGround", 2),
    "sh2": (174096, "heightAboveGround", 2),
    "u100": (228246, "heightAboveGround", 100),
    "v100": (228247, "heightAboveGround", 100),
    "u200": (228239, "heightAboveGround", 200),
    "v200": (228240, "heightAboveGround", 200),
    "sp": (134, "surface", 0),
    "skt": (235, "surface", 0),
    "msl": (151, "meanSea", 0),
    "tp": (228, "surface", 0),
}

def write_grib(ds, path, bits_per_value=24):
    """Write a regular lat/lon dataset to GRIB2 using eccodes.

    Expects dims ``(time, [member], [level], latitude, longitude)`` per variable,
    with ``time`` holding valid times. The reference time comes from
    ``ds.attrs["forecast_reference_time"]`` (falling back to the first valid time),
    and each message's step is its valid time minus the reference time.
    GRIB keys come from a variable's ``GRIB_*`` attrs when present, otherwise from
    ``_GRIB_PARAMS``, otherwise the variable name is used as the ``shortName``.
    """
    for dim in ("latitude", "longitude"):
        if dim not in ds.dims:
            raise ValueError(f"GRIB output requires a regular lat/lon grid, missing '{dim}' dimension")
    if "time" not in ds.dims:
        ds = ds.expand_dims("time")
    ds = ds.load()

    lat = ds.latitude.values
    lon = ds.longitude.values
    ref = pd.Timestamp(ds.attrs.get("forecast_reference_time", ds.time.values[0]))
    valid_times = pd.to_datetime(ds.time.values)
    missing = 9999.0

    with open(path, "wb") as f:
        for name, da in ds.data_vars.items():
            extra = [d for d in da.dims if d not in ("time", "member", "level", "latitude", "longitude")]
            if extra:
                raise ValueError(f"Cannot write {name} to GRIB, unsupported dims: {extra}")
            da = da.transpose(*[d for d in ("time", "member", "level", "latitude", "longitude") if d in da.dims])

            attrs = da.attrs
            # The level is a scalar coordinate that gets dropped on read, so it's not in the
            # attrs; take the table value first and let any GRIB_* attrs override it.
            param_id, type_of_level, level_value = _GRIB_PARAMS.get(name, (None, None, None))
            if "GRIB_paramId" in attrs:
                param_id = int(attrs["GRIB_paramId"])
            if "GRIB_typeOfLevel" in attrs and name not in _GRIB_PARAMS:
                type_of_level = attrs["GRIB_typeOfLevel"]
            if "GRIB_level" in attrs:
                level_value = attrs["GRIB_level"]
            if param_id is not None and level_value is None and "level" not in da.dims:
                logger.warning(f"No GRIB level known for {name}; add it to _GRIB_PARAMS or messages will collide")

            members = da.member.values if "member" in da.dims else [None]
            levels = da.level.values if "level" in da.dims else [None]

            for it, vt in enumerate(valid_times):
                step_hours = int((vt - ref) / pd.Timedelta(hours=1))
                for member in members:
                    for lev in levels:
                        field = da.isel(time=it)
                        if member is not None:
                            field = field.sel(member=member)
                        if lev is not None:
                            field = field.sel(level=lev)
                        values = field.values.astype("float64")
                        has_nan = bool(np.isnan(values).any())

                        gid = codes_grib_new_from_samples("regular_ll_sfc_grib2")
                        try:
                            if member is not None:
                                codes_set(gid, "productDefinitionTemplateNumber", 1)
                                codes_set(gid, "typeOfEnsembleForecast", 3)
                                codes_set(gid, "perturbationNumber", int(member))
                                codes_set(gid, "numberOfForecastsInEnsemble", int(da.member.size))
                            if param_id is not None:
                                codes_set(gid, "paramId", param_id)
                            else:
                                codes_set(gid, "shortName", name)

                            if lev is not None:
                                codes_set(gid, "typeOfLevel", "isobaricInhPa")
                                codes_set(gid, "level", int(lev))
                            elif type_of_level is not None:
                                codes_set(gid, "typeOfLevel", type_of_level)
                                codes_set(gid, "level", int(level_value or 0))

                            codes_set(gid, "dataDate", int(ref.strftime("%Y%m%d")))
                            codes_set(gid, "dataTime", int(ref.strftime("%H%M")))
                            codes_set(gid, "stepUnits", 1)
                            codes_set(gid, "step", step_hours)

                            codes_set(gid, "Ni", lon.size)
                            codes_set(gid, "Nj", lat.size)
                            codes_set(gid, "latitudeOfFirstGridPointInDegrees", float(lat[0]))
                            codes_set(gid, "latitudeOfLastGridPointInDegrees", float(lat[-1]))
                            codes_set(gid, "longitudeOfFirstGridPointInDegrees", float(lon[0]))
                            codes_set(gid, "longitudeOfLastGridPointInDegrees", float(lon[-1]))
                            codes_set(gid, "iDirectionIncrementInDegrees", float(abs(lon[1] - lon[0])))
                            codes_set(gid, "jDirectionIncrementInDegrees", float(abs(lat[1] - lat[0])))
                            codes_set(gid, "iScansNegatively", int(lon[1] < lon[0]))
                            codes_set(gid, "jScansPositively", int(lat[1] > lat[0]))

                            codes_set(gid, "bitsPerValue", bits_per_value)
                            if has_nan:
                                codes_set(gid, "bitmapPresent", 1)
                                codes_set(gid, "missingValue", missing)
                                values = np.where(np.isnan(values), missing, values)
                            codes_set_values(gid, values.ravel())
                            codes_write(gid, f)
                        finally:
                            codes_release(gid)

def open_anemoi_grib_dataset(
    path: str,
    model_type: str,
    levels: Sequence[float | int] | None = None,
    vars_of_interest: Sequence[str] | None = None,
    trim_edge: Sequence[int] | None = None,
    rename_to_longnames: bool = False,
    load: bool = False,
    reshape_cell_to_2d: bool = False,
    member: int | None = None,
    lcc_info: dict | None = None,
    backend_kwargs: dict | None = None,
    ) -> xr.Dataset:
    """
    Opens an Anemoi GRIB forecast for one initialization time using cfgrib.

    Surface and upper-air GRIB groups are merged into one dataset. Valid times
    become ``time``, pressure levels become ``level`` (hPa), and ensemble numbers
    become ``member``. Spatial dimensions are flattened to ``cell`` by default.
    Conflicting fields raise an error rather than being silently overwritten.

    Args:
        path (str): Path to the GRIB file.
        model_type (str): ``"global"`` or ``"lam"``; nested grids are not supported.
        levels (Sequence[float | int], optional): Pressure levels in hPa to select.
        vars_of_interest (Sequence[str], optional): Variables to keep, using cfgrib
            short names (e.g. ``t2m``, ``u10``, ``t``) or derived wind-speed names.
        trim_edge (Sequence[int], optional): Additional LAM boundary trimming.
        rename_to_longnames (bool, optional): Apply the standard variable renaming.
        load (bool, optional): Load the selected data into memory.
        reshape_cell_to_2d (bool, optional): Return spatial dimensions instead of cells.
        member (int, optional): Ensemble member number to select.
        lcc_info (dict, optional): Post-trim LAM grid lengths ``n_x`` and ``n_y``.
        backend_kwargs (dict, optional): Options passed to cfgrib, including
            ``filter_by_keys``. Index-file writing is disabled by default.

    Returns:
        xr.Dataset: The processed forecast. Close it when finished to release
        backend resources.
    """
    import cfgrib

    if model_type not in ("global", "lam"):
        raise ValueError("GRIB model_type must be 'global' or 'lam'")

    options = {"indexpath": "", **(backend_kwargs or {}), "errors": "raise"}
    groups = cfgrib.open_datasets(path, chunks="auto", backend_kwargs=options)
    if not groups:
        raise ValueError(f"No GRIB fields found in {path}")

    with ExitStack() as resources:
        for group in groups:
            resources.callback(group.close)

        datasets = []
        for group in groups:
            if group["time"].size != 1:
                raise ValueError("GRIB files must contain a single initialization time")
            valid_time = group["valid_time"]
            group = group.drop_vars(["time", "step"])
            if valid_time.ndim == 0:
                group = group.drop_vars("valid_time").expand_dims(
                    time=[valid_time.values]
                )
            else:
                group = group.swap_dims({valid_time.dims[0]: "valid_time"})
                group = group.rename({"valid_time": "time"})

            for coordinate in ("isobaricInhPa", "isobaricInPa"):
                if coordinate in group.coords:
                    if group[coordinate].ndim == 0:
                        group = group.expand_dims(coordinate)
                    if coordinate == "isobaricInPa":
                        group = group.assign_coords(
                            {coordinate: group[coordinate] / 100}
                        )
                    group = group.rename({coordinate: "level"})
                    group["level"].attrs["units"] = "hPa"

            # Scalar surface/height coordinates differ between otherwise
            # compatible groups and must not constrain the merge.
            scalar_coords = [
                key for key in group.coords
                if group[key].ndim == 0 and key not in ("number", "time")
            ]
            group = group.drop_vars(scalar_coords)
            if "number" in group.coords:
                if group["number"].ndim == 0:
                     group = group.expand_dims("number")
                group = group.rename({"number": "member"})
            datasets.append(group)

        xds = xr.merge(datasets, compat="no_conflicts")
        from eagle.tools.data import rename, subsample, trim_xarray_edge

        xds = subsample(xds, levels, vars_of_interest, member=member)
        if "values" in xds.dims:
            xds = xds.rename({"values": "cell"})
        if "cell" not in xds.dims:
            xds = flatten_to_cell(xds)
        else:
            xds = xds.assign_coords(cell=np.arange(xds.sizes["cell"]))

        if trim_edge is not None and model_type == "lam":
            xds = trim_xarray_edge(xds, lcc_info, trim_edge, ["y", "x"])
        if rename_to_longnames:
            xds = rename(xds)
        if reshape_cell_to_2d:
            xds = reshape_cell_dim(xds, model_type, lcc_info)
        if load:
            xds = xds.load()

        xds.set_close(resources.pop_all().close)
        return xds
