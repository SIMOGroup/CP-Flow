"""ERA5-Land of the test year as one NetCDF file (NaN over the ocean), the
reference read by every evaluation script.

Run from the inference/ folder:
    python save_truth.py

Output: /mnt/data/minhnn3/truth_data/samples_2025-2026.nc
"""

import os
import numpy as np
import pandas as pd
import xarray as xr

year_start = 2025
year_end   = 2026

target_dir = "/mnt/data/minhnn3/target"
save_dir   = "/mnt/data/minhnn3/truth_data"
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]

all_times = []
all_data  = {v: [] for v in varnames}
for year in range(year_start, year_end):
    ds = xr.open_zarr(f"{target_dir}/vn_target_{year}_de.zarr")
    all_times.append(ds.valid_time.values)
    for v in varnames:
        all_data[v].append(ds[v].values)   # (T, lat, lon)
    lat, lon = ds.latitude.values, ds.longitude.values
    ds.close()

times  = pd.DatetimeIndex(np.concatenate(all_times))
ds_out = xr.Dataset(
    {v: (["valid_time", "latitude", "longitude"], np.concatenate(all_data[v])) for v in varnames},
    coords={"valid_time": times, "latitude": lat, "longitude": lon})

os.makedirs(save_dir, exist_ok=True)
save_path = f"{save_dir}/samples_{year_start}-{year_end}.nc"
ds_out.to_netcdf(save_path, encoding={v: {"zlib": True, "complevel": 4} for v in varnames})
print(f"Saved {save_path} ({len(times)} hours, {len(lat)} x {len(lon)})")
