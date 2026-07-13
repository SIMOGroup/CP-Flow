"""Compare ERA5 (coarse, already hourly) vs ERA5-Land (de-accumulated) tp.

Prints a side-by-side table for one chosen month at one land pixel.

Run from the data/ folder:
    python compare_deaccum.py

Output: printed table of ERA5 vs ERA5-Land tp (mm/hr) for chosen month/pixel
"""

import numpy as np
import xarray as xr
import pandas as pd

era5_dir   = "/mnt/data/minhnn3/full_data"
target_dir = "/mnt/data/minhnn3/target"
year       = 2021
month      = 1       # 1–12
lat_idx    = 130     # ERA5-Land 200×200 pixel (~12.0°N)
lon_idx    = 80      # ERA5-Land 200×200 pixel (~108.1°E)

# ERA5-Land de-accumulated (_de.nc)
ds_land = xr.open_dataset(f"{target_dir}/vn_target_{year}_de.nc",
                           engine="netcdf4")
times_land = pd.DatetimeIndex(ds_land.valid_time.values)
mask       = times_land.month == month
ds_land_m  = ds_land.isel(valid_time=np.where(mask)[0])
tp_land    = ds_land_m["tp"].values[:, lat_idx, lon_idx] * 1000.0  # mm
times      = pd.DatetimeIndex(ds_land_m.valid_time.values)

# nearest ERA5 lat/lon to chosen ERA5-Land pixel
land_lat = float(ds_land.latitude[lat_idx])
land_lon = float(ds_land.longitude[lon_idx])
ds_land.close()

# ERA5 (zarr, already hourly)
ds_era5    = xr.open_zarr(f"{era5_dir}/vn_{year}.zarr")
times_era5 = pd.DatetimeIndex(ds_era5.valid_time.values)
mask5      = times_era5.month == month

era5_lat   = ds_era5.latitude.values
era5_lon   = ds_era5.longitude.values
lat5_idx   = int(np.argmin(np.abs(era5_lat - land_lat)))
lon5_idx   = int(np.argmin(np.abs(era5_lon - land_lon)))

tp_era5    = ds_era5["tp"].values[mask5, lat5_idx, lon5_idx] * 1000.0  # mm
ds_era5.close()

assert len(times) == len(tp_era5), \
    f"Length mismatch: land={len(times)}, era5={len(tp_era5)}"

# print
nearest_lat = era5_lat[lat5_idx]
nearest_lon = era5_lon[lon5_idx]
print(f"Year {year}  Month {month:02d}")
print(f"ERA5-Land pixel : lat_idx={lat_idx} ({land_lat:.2f}°N), "
      f"lon_idx={lon_idx} ({land_lon:.2f}°E)")
print(f"ERA5 pixel      : lat_idx={lat5_idx} ({nearest_lat:.2f}°N), "
      f"lon_idx={lon5_idx} ({nearest_lon:.2f}°E)")
print()
print(f"{'Timestamp':<18}  {'ERA5 tp (mm)':>14}  {'ERA5-Land tp (mm)':>18}  note")
print("-" * 62)

for i in range(len(times)):
    ts   = str(times[i])[:16]
    note = ""
    if times[i].hour == 0 and times[i].day == 1 and times[i].month == 1:
        note = "<-- year boundary"
    elif times[i].hour == 1:
        note = "<-- forecast reset"
    print(f"{ts:<18}  {tp_era5[i]:>14.5f}  {tp_land[i]:>18.5f}  {note}")

print()
print(f"ERA5      mean: {tp_era5.mean():.5f} mm/hr  "
      f"max: {tp_era5.max():.5f} mm/hr")
print(f"ERA5-Land mean: {tp_land.mean():.5f} mm/hr  "
      f"max: {tp_land.max():.5f} mm/hr")
