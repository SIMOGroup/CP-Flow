"""Convert ERA5 and ERA5-Land netCDF4 files to Zarr format.

Run from the repository root:
    python data/convert_to_zarr.py

Outputs:
  ERA5_DIR/vn_{year}.zarr
  TARGET_DIR/vn_target_{year}_de.zarr
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import xarray as xr
from paths import ERA5_DIR, TARGET_DIR

era5_dir, target_dir = ERA5_DIR, TARGET_DIR

era5_years   = range(2016, 2026)   # 2016–2025
target_years = range(2016, 2026)   # 2020–2025 (adjust as available)

def convert(nc_path, zarr_path, time_chunk=1):
    if os.path.exists(zarr_path):
        print(f"  Already exists, skipping: {zarr_path}")
        return
    print(f"  Converting {nc_path} → {zarr_path} ...")
    ds = xr.open_dataset(nc_path, engine="netcdf4")

    # chunk: 1 timestep per chunk → fast random access
    encoding = {
        var: {"chunks": (time_chunk,
                         len(ds.latitude),
                         len(ds.longitude))}
        for var in ds.data_vars
        if ds[var].dims == ("valid_time", "latitude", "longitude")
        or ds[var].dims == ("valid_time", "longitude", "latitude")
    }
    ds.to_zarr(zarr_path, mode="w", encoding=encoding if encoding else None)
    ds.close()
    size_gb = sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, files in os.walk(zarr_path)
        for f in files
    ) / 1e9
    print(f"  Saved: {zarr_path}  ({size_gb:.2f} GB)")

print("Converting ERA5 files")
for year in era5_years:
    nc   = f"{era5_dir}/vn_{year}.nc"
    zarr = f"{era5_dir}/vn_{year}.zarr"
    if not os.path.exists(nc):
        print(f"  Missing: {nc}")
        continue
    convert(nc, zarr)

print("\nConverting ERA5-Land target file")
for year in target_years:
    nc   = f"{target_dir}/vn_target_{year}_de.nc"
    zarr = f"{target_dir}/vn_target_{year}_de.zarr"
    if not os.path.exists(nc):
        print(f"  Missing: {nc}")
        continue
    convert(nc, zarr)

print("\nDone. Update DatasetLand to use .zarr files.")
