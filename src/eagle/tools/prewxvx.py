import logging

import numpy as np
import pandas as pd

from eagle.tools.data import open_anemoi_inference_dataset, open_forecast_zarr_dataset
from eagle.tools.nested import prepare_regrid_target_mask

logger = logging.getLogger("eagle.tools")

FORMAT_EXTENSIONS = {
    "netcdf": "nc",
    "grib": "grib",
    "zarr": "zarr",
}

def write(ds, path, ext, chunks=None):
    """Write ``ds`` to ``path`` in the same format as input (netcdf, zarr, or grib)."""
    if chunks is not None:
        # Chunk each subset on its own so the layout matches the subset's actual dims
        ds = ds.chunk({k: v for k, v in chunks.items() if k in ds.dims})
    if ext == "zarr":
        ds.to_zarr(path, mode="w")
    elif ext == "grib":
        from eagle.tools.grib import write_grib
        write_grib(ds, path)
    else:
        ds.to_netcdf(path)
    logger.info(f"Wrote to {path}")

def main(config):
    if isinstance(config, str):
        from eagle.tools.utils import setup
        config = setup(config, "prewxvx")

    topo = config["topo"]

    forecast_path = config["forecast_path"]
    output_path = config["output_path"]
    model_type = config["model_type"]
    from_anemoi = config.get("from_anemoi", True)
    lead_time = config["lead_time"]
    format = config.get("format", "netcdf")

    per_timestep = config.get("per_timestep", False)
    per_variable = config.get("per_variable", False)

    open_kwargs = {
        "load": True,
        "reshape_cell_to_2d": True,
        "levels": config.get("levels", None),
        "vars_of_interest": config.get("vars_of_interest", None),
        "member": config.get("member", None),
        "lcc_info": config.get("lcc_info", None),
        "rename_to_longnames": config.get("rename_to_longnames", False)
    }

    if model_type == "nested-global":
        config["forecast_regrid_kwargs"]["target_grid_path"], mask = (
            prepare_regrid_target_mask(
                anemoi_reference_dataset_kwargs=config[
                    "anemoi_reference_dataset_kwargs"
                ],
                horizontal_regrid_kwargs=config["forecast_regrid_kwargs"],
            )
        )

    dates = pd.date_range(config["start_date"], config["end_date"], freq=config["freq"])
    members = config.get("n_members", None) or [None]
    members = range(members) if isinstance(members, int) else members
    jobs = [(d, m) for d in dates for m in members]
    n_dates = len(jobs)
    n_batches = int(np.ceil(n_dates / topo.size))
    for batch_idx in range(n_batches):

        date_idx = (batch_idx * topo.size) + topo.rank
        if date_idx + 1 > n_dates:
            break # Last batch situation

        try:
            t0, member = jobs[date_idx]
        except:
            logger.error(f"Error getting this date: {date_idx} / {n_dates}")
            raise

        st0 = t0.strftime("%Y-%m-%dT%H")
        logger.info(f"Processing {st0}")

        ext = FORMAT_EXTENSIONS[format]
        msuffix = f".member{int(member):03d}" if member is not None else ""
        path_in = f"{forecast_path}/{st0}.{lead_time}h{msuffix}.{ext}"
        path_out = f"{output_path}/{model_type}.{st0}.{lead_time}h{msuffix}"
        
        logger.info(f"Opening {path_in}")
        if from_anemoi:
            xds = open_anemoi_inference_dataset(
                path=path_in,
                model_type=model_type,
                lam_index=config.get("lam_index", None),
                horizontal_regrid_kwargs=config.get("forecast_regrid_kwargs", None),
                **open_kwargs,
            )
        else:
            xds = open_forecast_zarr_dataset(
                config["forecast_path"],
                t0=t0,
                trim_edge=config.get("trim_forecast_edge", None),
                **open_kwargs,
            )

        xds.attrs = {}
        if "lam" in model_type and config.get("rename_curvilinear_coords_to_latlon", True):
            for key in ["x", "y"]:
                if key in xds.coords:
                    xds = xds.drop_vars(key)
            xds = xds.rename({"x": "longitude", "y": "latitude"})

        if model_type == "nested-global":
            xds["nest_mask"] = mask.rename({"lat": "latitude", "lon": "longitude"})
            xds["nest_mask"].attrs = {
                "long_name": "Nest mask",
                "description": "Binary mask. 1 = grid cell is in the nested region, 0 = rest of the globe",
            }
            xds = xds.set_coords("nest_mask")

        # Attributes
        xds.attrs["forecast_reference_time"] = str(xds.time.values[0])

        user_attributes = config.get("attributes", {})
        xds.attrs.update(user_attributes.get("dataset", {}))
        for varname, var_attrs in user_attributes.get("variables", {}).items():
            if varname in xds:
                xds[varname].attrs.update(var_attrs)
            else:
                logger.warning(f"Variable '{varname}' not found in dataset, skipping attributes")

        # Add descriptive meta info for diagnostic fields, which have all NaNs in the first timestamp
        for varname in xds.data_vars:
            t0 = xds[varname].isel(time=0)
            num_nans = np.isnan(t0).sum().values
            num_cell = np.prod(t0.shape)
            if num_nans == num_cell:
                logger.info(f"Found diagnostic {varname}")
                note = xds[varname].attrs.get("diagnostic_note", "")
                if len(note) > 0:
                    note += " "
                note += f"{varname} is diagnosed by the model, so the initial condition is all NaNs"
                xds[varname].attrs["diagnostic_note"] = note

        # Sort the data variables
        xds = xds[sorted(xds.data_vars)]

        # Chunking
        chunks = config.get("chunks", None)
        # Save data to one file per timestep and per variable
        if (per_timestep and per_variable):
            for timestep in xds.time.to_index():
                for variable in xds.data_vars:
                    sub_path_out = f"{path_out}.timestep_{timestep.strftime('%Y-%m-%dT%H')}.variable_{variable}.{ext}"
                    sub_xds = xds.sel(time=[timestep])[[variable]]
                    write(sub_xds, sub_path_out,ext,chunks)
        # Save data to one file per timestep
        elif per_timestep:
            for timestep in xds.time.to_index():
                sub_path_out = f"{path_out}.timestep_{timestep.strftime('%Y-%m-%dT%H')}.{ext}"
                sub_xds = xds.sel(time=[timestep])
                write(sub_xds, sub_path_out,ext,chunks)
        # Save data to one file per variable
        elif per_variable:
            for variable in xds.data_vars:
                sub_path_out = f"{path_out}.variable_{variable}.{ext}"
                sub_xds = xds[[variable]]
                write(sub_xds, sub_path_out,ext,chunks)
        # Save all data to one file
        else:
            path_out = f"{path_out}.{ext}"
            write(xds, path_out, ext, chunks)

    logger.info(f"Done with prewxvx workflow")
