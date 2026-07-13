"""Compute normalization statistics for DatasetNoPhys

Training years: 2016–2023.

Run from the data/ folder:
    python compute_normstats_land_nophys.py

Output: printed normalization statistics for DatasetNoPhys.py
"""

import os
import numpy as np
import torch
import torchvision
import zarr

era5_dir   = "/mnt/data/minhnn3/full_data"
target_dir = "/mnt/data/minhnn3/target"
year_start = 2016
year_end   = 2024    # exclusive → 2016–2023
out_shape  = (200, 200)
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]
n_var      = len(varnames)

interp_transform = torchvision.transforms.Resize(
    out_shape, interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
    antialias=True)

# online accumulators: one per variable
count     = np.zeros(n_var, dtype=np.float64)
s1        = np.zeros(n_var, dtype=np.float64)
s2        = np.zeros(n_var, dtype=np.float64)
raw_count = np.zeros(n_var, dtype=np.float64)
raw_s1    = np.zeros(n_var, dtype=np.float64)
raw_s2    = np.zeros(n_var, dtype=np.float64)

for year in range(year_start, year_end):
    era5_path   = f"{era5_dir}/vn_{year}.zarr"
    target_path = f"{target_dir}/vn_target_{year}_de.zarr"

    if not os.path.exists(era5_path):
        print(f"  ERA5 zarr missing: {era5_path} — skipping {year}")
        continue
    if not os.path.exists(target_path):
        print(f"  ERA5-Land zarr missing: {target_path} — skipping {year}")
        continue

    print(f"Processing {year}...")
    era5_z = zarr.open(era5_path,   mode='r')
    land_z = zarr.open(target_path, mode='r')

    # load full year into tensors
    t2m_e = torch.from_numpy(era5_z['t2m'][:].astype(np.float32))
    u10_e = torch.from_numpy(era5_z['u10'][:].astype(np.float32))
    v10_e = torch.from_numpy(era5_z['v10'][:].astype(np.float32))
    d2m_e = torch.from_numpy(era5_z['d2m'][:].astype(np.float32))
    tp_e  = torch.from_numpy(era5_z['tp'][:].astype(np.float32))
    era5_log = torch.stack(
        (t2m_e, u10_e, v10_e, d2m_e,
         torch.log1p(tp_e.clamp(min=0) * 1000.0)), dim=1)   # (T, 5, 80, 80)

    t2m_l = torch.from_numpy(land_z['t2m'][:].astype(np.float32))
    u10_l = torch.from_numpy(land_z['u10'][:].astype(np.float32))
    v10_l = torch.from_numpy(land_z['v10'][:].astype(np.float32))
    d2m_l = torch.from_numpy(land_z['d2m'][:].astype(np.float32))
    tp_l  = torch.from_numpy(land_z['tp'][:].astype(np.float32))
    land_log = torch.stack(
        (t2m_l, u10_l, v10_l, d2m_l,
         torch.log1p(tp_l.clamp(min=0) * 1000.0)), dim=1)   # (T, 5, 200, 200)

    # coarse: ERA5 80×80 upsampled to 200×200
    coarse_200 = interp_transform(era5_log)   # (T, 5, 200, 200)

    # fill ERA5-Land NaN (ocean) with coarse ERA5 → residual = 0 over ocean
    ocean_mask = torch.isnan(land_log)
    land_log   = torch.where(ocean_mask, coarse_200, land_log)

    # plain residual — no gap reparameterisation (NoPhys ablation)
    residual = land_log - coarse_200   # (T, 5, 200, 200)

    # accumulate per channel, land pixels only
    for v in range(n_var):
        land_px  = ~ocean_mask[:, v].numpy().ravel()
        res_vals = residual[:, v].numpy().ravel().astype(np.float64)[land_px]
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

    print(f"  done. Accumulated {int(count[0]):,} land values per channel so far.")

mean     = s1     / count
std      = np.sqrt(s2     / count     - mean     ** 2)
raw_mean = raw_s1 / raw_count
raw_std  = np.sqrt(raw_s2 / raw_count - raw_mean ** 2)

print("\n=== NoPhys normalization statistics (DatasetNoPhys.py) ===")
print(f"normalize_rawdata_mean =torch.Tensor({list(raw_mean.astype(np.float32))}),")
print(f"normalize_rawdata_std  =torch.Tensor({list(raw_std.astype(np.float32))}),")
print(f"normalize_residual_mean=torch.Tensor({list(mean.astype(np.float32))}),")
print(f"normalize_residual_std =torch.Tensor({list(std.astype(np.float32))}),")
