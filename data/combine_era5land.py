"""Combine ERA5-Land monthly files into yearly vn_target_{year}.nc files.

ERA5-Land total precipitation (tp) is cumulative from the daily forecast
start (00:00 UTC), increasing through each day and resetting at 01:00 UTC
the next day.

De-accumulation rule:
  tp_hourly[t] = max(0, tp_cumul[t] - tp_cumul[t-1])
  When diff < -1 µm (true daily reset at 01:00 UTC), use tp_cumul[t] directly.
  Tiny FP negatives (> -1 µm) in dry periods are clamped to 0, not treated as resets.

Run from the repository root:
    python data/combine_era5land.py

Output: target/vn_target_{year}_de.nc (2016–2025)
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import xarray as xr
from paths import ERA5LAND_TMP, TARGET_DIR

years   = [str(y) for y in range(2016, 2026)]   # 2016–2025
months  = [f"{m:02d}" for m in range(1, 13)]
tmp_dir = ERA5LAND_TMP
out_dir = TARGET_DIR
os.makedirs(out_dir, exist_ok=True)

# 200×200 at 0.1° — lat descending, lon ascending
lat = slice(25.0, 5.1)
lon = slice(100.1, 120.0)

varnames = ["t2m", "u10", "v10", "d2m", "tp"]

for year in years:
    out_file = os.path.join(out_dir, f"vn_target_{year}_de.nc")
    if os.path.exists(out_file):
        print(f"  {out_file} already exists, skipping.")
        continue

    monthly = []
    missing = False
    for month in months:
        src = os.path.join(tmp_dir, f"{year}_{month}.nc")
        if not os.path.exists(src):
            print(f"  Missing: {src} — skipping {year}")
            missing = True
            break
        monthly.append(xr.open_dataset(src, engine="netcdf4"))

    if missing:
        continue

    print(f"  Combining {year}...")
    ds = xr.concat(monthly, dim="valid_time")

    # rename time coord if needed
    if "time" in ds.dims and "valid_time" not in ds.dims:
        ds = ds.rename({"time": "valid_time"})

    # clip and reorder
    ds = ds.sel(latitude=lat, longitude=lon)[varnames]

    print(f"    Grid: {len(ds.latitude)} × {len(ds.longitude)}  "
          f"| Time: {len(ds.valid_time)} steps")

    # De-accumulate tp: ERA5-Land gives cumulative rain from forecast start
    # (resets at 01:00 UTC daily); convert to hourly increments like ERA5.
    #
    # True daily resets drop by mm-scale (e.g. -0.1 m).
    # Floating-point rounding during a dry period produces tiny negatives (~1e-7 m)
    # that must NOT be treated as resets (would copy the large cumulative value).
    # RESET_THR = -1 µm separates the two cases.
    #
    # Year-boundary fix: Jan 1 00:00 = step 24 of the Dec 31 forecast run
    # (24-hr accumulation). Prepending 0 would make tp_diff[0] = full 24-hr
    # total, creating a spurious spike. Instead prepend Dec 31 23:00 (step 23)
    # so diff = step24 - step23 = correct last hourly rate of Dec 31.
    reset_thr = -1e-6                           # -1 µm in metres
    tp_cumul  = ds["tp"].values.copy()          # (T, H, W)

    prev_year = str(int(year) - 1)
    prev_src  = os.path.join(tmp_dir, f"{prev_year}_12.nc")
    if os.path.exists(prev_src):
        ds_prev   = xr.open_dataset(prev_src, engine="netcdf4")
        if "time" in ds_prev.dims and "valid_time" not in ds_prev.dims:
            ds_prev = ds_prev.rename({"time": "valid_time"})
        ds_prev = ds_prev.sel(latitude=lat, longitude=lon)
        # last timestep = Dec 31 23:00 = step 23 of Dec 31 forecast
        prev_last = ds_prev["tp"].values[-1:]     # (1, H, W)
        ds_prev.close()
    else:
        # No previous year available — zero out the boundary timestep by
        # making diff[0] = 0 (tp_cumul[0] - tp_cumul[0]).
        prev_last = tp_cumul[0:1]

    tp_diff   = np.diff(tp_cumul, axis=0, prepend=prev_last)
    tp_hourly = np.where(tp_diff < reset_thr, tp_cumul, tp_diff)
    tp_hourly = np.maximum(tp_hourly, 0.0)      # clamp FP noise in [-1µm, 0]
    ds["tp"] = xr.DataArray(tp_hourly,
                            dims=ds["tp"].dims,
                            coords=ds["tp"].coords,
                            attrs=ds["tp"].attrs)
    reset_frac = (tp_diff < reset_thr).mean()
    print(f"    tp de-accumulated  (reset fraction: {reset_frac:.4%}, "
          f"expect ~4.17% = 1/24)")

    ds.to_netcdf(out_file)
    print(f"    Saved: {out_file}  ({os.path.getsize(out_file)/1e9:.2f} GB)")

    for d in monthly:
        d.close()

print("Done.")
