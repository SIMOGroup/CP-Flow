"""Compute and print area-weighted MAE for deterministic models.

Run from the inference/ folder:
    python plot_deterministic.py
    
Output: printed table of area-weighted MAE
"""

import os
import numpy as np
import xarray as xr
from metrics import mae

year_start = 2025
year_end   = 2026

varnames       = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames  = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]

sample_dirs = {
    "truth":               "/mnt/data/minhnn3/truth_data/",
    "linearinterpolation": "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "unet":                "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":           "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching":        "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":             "/mnt/data/minhnn3/distill_sample_dir/",
}

single_models  = ("linearinterpolation", "unet")
ens_models     = ("diffusion", "flowmatching", "distill")
ensemble_sizes = {"diffusion": 30, "flowmatching": 30, "distill": 30}

model_labels = {
    "linearinterpolation": "Bilinear",
    "unet":                "UNet",
    "diffusion":           "Diffusion",
    "flowmatching":        "Flow Matching",
    "distill":             "Distill",
}

print("Loading truth...")
truth_ds = xr.open_dataset(
    f"{sample_dirs['truth']}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])   # (5, T, lat, lon)
truth[4] *= 1000.0   # tp: m → mm
lat = truth_ds.latitude
lon = truth_ds.longitude
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]

print("Computing mean per-member MAE...")
mae_data = {}
for key in (*single_models, *ens_models):
    if key in single_models:
        print(f"  Loading {key}...")
        ds  = xr.open_dataset(
            f"{sample_dirs[key]}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
        arr = np.stack([ds[v].to_numpy() for v in varnames])
        arr[4] *= 1000.0
        ds.close()
        mae_data[model_labels[key]] = mae(arr, truth)   # (5, lat, lon)
    else:
        n_ens = ensemble_sizes[key]
        paths = [f"{sample_dirs[key]}/samples{r}_{year_start}-{year_end}.nc"
                 for r in range(n_ens)]
        paths = [p for p in paths if os.path.exists(p)]
        print(f"  Loading {key} ({len(paths)}/{n_ens} members)...")
        acc_mae = None
        for p in paths:
            ds  = xr.open_dataset(p, engine="netcdf4")
            arr = np.stack([ds[v].to_numpy() for v in varnames]).astype(np.float32)
            arr[4] *= 1000.0
            ds.close()
            m = mae(arr, truth)
            acc_mae = m if acc_mae is None else acc_mae + m
        mae_data[model_labels[key]] = acc_mae / len(paths)

area_weights = np.cos(np.deg2rad(lat.to_numpy()))[:, None] * np.ones((1, nlon))

def wavg_spatial(metric_5latlon):
    """NaN-aware weighted spatial average for each of the 5 variables. Returns (5,)."""
    return np.array([
        np.nansum(metric_5latlon[i] * area_weights) /
        np.nansum(np.where(np.isnan(metric_5latlon[i]), 0.0, area_weights))
        for i in range(5)
    ])

row_labels = ["Bilinear", "UNet", "Diffusion", "Flow Matching", "Distill"]

print("\n--- Area-weighted MAE (mean per-member) ---")
header = f"{'Model':<22}" + "".join(f"{v:>12}" for v in plot_varnames)
print(header)
print("-" * (22 + 12 * 5))
for label in row_labels:
    mae_avg = wavg_spatial(mae_data[label])
    print(f"{label:<22}" + "".join(f"{v:12.4f}" for v in mae_avg))
