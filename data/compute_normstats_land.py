"""Compute normalization statistics for DatasetLand.

Computes both:
  normalize_rawdata_mean/std   : ERA5 0.25° input upsampled to 200×200
  normalize_residual_mean/std  : residual (ERA5-Land 0.1° - ERA5 0.25° upsampled)

ERA5 at 0.25° (80×80→200×200)

Training years: 2016–2023

Run from the repository root:
    python data/compute_normstats_land.py

Output: printed normalization statistics for Dataset.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
import torchvision
import xarray as xr
from paths import ERA5_DIR, TARGET_DIR

era5_dir, target_dir = ERA5_DIR, TARGET_DIR
year_start  = 2016
year_end    = 2024    # exclusive → 2016–2023
out_shape   = (200, 200)
varnames    = ["t2m", "u10", "v10", "d2m", "tp"]

# Stage 2: ERA5 80×80 used directly — only upsample to 200×200 for baseline
interp_transform = torchvision.transforms.Resize(
    out_shape, interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
    antialias=True)

# online accumulators: one per variable
n_var     = len(varnames)
count     = np.zeros(n_var, dtype=np.float64)
s1        = np.zeros(n_var, dtype=np.float64)
s2        = np.zeros(n_var, dtype=np.float64)
raw_count = np.zeros(n_var, dtype=np.float64)
raw_s1    = np.zeros(n_var, dtype=np.float64)
raw_s2    = np.zeros(n_var, dtype=np.float64)

for year in range(year_start, year_end):
    era5_file   = f"{era5_dir}/vn_{year}.nc"
    target_file = f"{target_dir}/vn_target_{year}_de.nc"

    if not os.path.exists(era5_file):
        print(f"  ERA5 missing: {era5_file} — skipping {year}")
        continue
    if not os.path.exists(target_file):
        print(f"  ERA5-Land missing: {target_file} — skipping {year}")
        continue

    print(f"Processing {year}...")
    ds_e = xr.open_dataset(era5_file,   engine="netcdf4")
    ds_l = xr.open_dataset(target_file, engine="netcdf4")

    # load all variables as tensors
    t2m_e = torch.from_numpy(ds_e["t2m"].to_numpy()).float()
    u10_e = torch.from_numpy(ds_e["u10"].to_numpy()).float()
    v10_e = torch.from_numpy(ds_e["v10"].to_numpy()).float()
    d2m_e = torch.from_numpy(ds_e["d2m"].to_numpy()).float()
    tp_e  = torch.from_numpy(ds_e["tp"].to_numpy()).float()
    # clamp tp ≥ 0 before log (ERA5/ERA5-Land can have tiny negative values
    # due to deaccumulation; log1p of negative produces NaN)
    era5_log = torch.stack(
        (t2m_e, u10_e, v10_e, d2m_e,
         torch.log1p(tp_e.clamp(min=0) * 1000.0)), dim=1)

    t2m_l = torch.from_numpy(ds_l["t2m"].to_numpy()).float()
    u10_l = torch.from_numpy(ds_l["u10"].to_numpy()).float()
    v10_l = torch.from_numpy(ds_l["v10"].to_numpy()).float()
    d2m_l = torch.from_numpy(ds_l["d2m"].to_numpy()).float()
    tp_l  = torch.from_numpy(ds_l["tp"].to_numpy()).float()
    land_log = torch.stack(
        (t2m_l, u10_l, v10_l, d2m_l,
         torch.log1p(tp_l.clamp(min=0) * 1000.0)), dim=1)

    ds_e.close(); ds_l.close()

    # coarse baseline: ERA5 80×80 upsampled to 200×200 (no coarsening in Stage 2)
    coarse_200 = interp_transform(era5_log)

    # fill ERA5-Land NaN (ocean) with coarse ERA5 → residual = 0 over ocean
    ocean_mask = torch.isnan(land_log)
    land_log   = torch.where(ocean_mask, coarse_200, land_log)

    # residual
    residual = land_log - coarse_200   # (T, 5, 200, 200)

    # gap reparameterisation for d2m (channel 3)
    gap_fine   = land_log[:, 0] - land_log[:, 3]
    gap_coarse = coarse_200[:, 0] - coarse_200[:, 3]
    residual = residual.clone()
    residual[:, 3] = gap_fine - gap_coarse

    # accumulate per channel (pool over T, H, W), land pixels only
    # ocean_mask[:,v] is True where ERA5-Land had NaN → residual was forced to 0
    # including those zeros deflates the std and miscalibrates EDM's sigma_data
    for v in range(n_var):
        land_px   = ~ocean_mask[:, v].numpy().ravel()   # True = land pixel
        res_vals  = residual[:, v].numpy().ravel().astype(np.float64)
        res_vals  = res_vals[land_px]                   # land pixels only
        nan_count = np.isnan(res_vals).sum()
        if nan_count > 0:
            print(f"  WARNING: {nan_count:,} NaN in channel {varnames[v]}, skipping them")
            res_vals = res_vals[~np.isnan(res_vals)]
        count[v] += len(res_vals)
        s1[v]    += res_vals.sum()
        s2[v]    += (res_vals ** 2).sum()

        raw_vals = coarse_200[:, v].numpy().ravel().astype(np.float64)
        raw_count[v] += len(raw_vals)
        raw_s1[v]    += raw_vals.sum()
        raw_s2[v]    += (raw_vals ** 2).sum()

    print(f"  done. Accumulated {int(count[0]):,} values per channel so far.")

mean     = s1     / count
std      = np.sqrt(s2     / count     - mean     ** 2)
raw_mean = raw_s1 / raw_count
raw_std  = np.sqrt(raw_s2 / raw_count - raw_mean ** 2)

print("\n Stage 2 normalization statistics (Dataset.py)")
print(f"normalize_rawdata_mean =torch.Tensor({list(raw_mean.astype(np.float32))}),")
print(f"normalize_rawdata_std  =torch.Tensor({list(raw_std.astype(np.float32))}),")
print(f"normalize_residual_mean=torch.Tensor({list(mean.astype(np.float32))}),")
print(f"normalize_residual_std =torch.Tensor({list(std.astype(np.float32))}),")
