import os
import numpy as np
import xarray as xr
import pandas as pd

year_start = 2025
year_end   = 2026

target_dir = "/mnt/data/minhnn3/target"
save_dir   = "/mnt/data/minhnn3/truth_data"
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]

all_times  = []
all_data   = {v: [] for v in varnames}

for year in range(year_start, year_end):
    zpath = f"{target_dir}/vn_target_{year}_de.zarr"
    print(f"Loading {zpath}...")
    ds = xr.open_zarr(zpath)

    all_times.append(ds.valid_time.values)
    for v in varnames:
        all_data[v].append(ds[v].values)   # (T, lat, lon), NaN over ocean

    if year == year_start:
        lat = ds.latitude.values
        lon = ds.longitude.values
    ds.close()

times = pd.DatetimeIndex(np.concatenate(all_times))
data  = {v: np.concatenate(all_data[v], axis=0) for v in varnames}

ds_out = xr.Dataset(
    {v: (["valid_time", "latitude", "longitude"], data[v]) for v in varnames},
    coords={"valid_time": times, "latitude": lat, "longitude": lon})

os.makedirs(save_dir, exist_ok=True)
encoding  = {v: {"zlib": True, "complevel": 4} for v in varnames}
save_path = f"{save_dir}/samples_{year_start}-{year_end}.nc"
ds_out.to_netcdf(save_path, encoding=encoding)
print(f"Saved: {save_path}  ({times.shape[0]} timesteps, {len(lat)}×{len(lon)})")
