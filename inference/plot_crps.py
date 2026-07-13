"""CRPS evaluation for ensemble models

Run from the inference/ folder:
    python plot_crps.py

Output: printed table of area-weighted CRPS
"""

import gc
import os
import numpy as np
import xarray as xr
from metrics import crps_map, crps_temporal

year_start = 2025
year_end   = 2026

ensemble_sizes = {
    "diffusion":    30,
    "flowmatching": 30,
    "distill":      30,
}

varnames        = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames   = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
plot_var_labels = ["K", "m/s", "m/s", "K", "mm"]
vmax_crps       = [1, 1, 1, 1, 1]

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

ens_models   = ("diffusion", "flowmatching", "distill")
model_labels = {"diffusion": "Diffusion", "flowmatching": "Flow Matching", "distill": "Distill"}

print("Loading truth...")
truth_ds = xr.open_dataset(
    f"{sample_dirs['truth']}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])   # (5, T, lat, lon)
truth[4] *= 1000.0
lat = truth_ds.latitude
lon = truth_ds.longitude
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]

area_weights = np.cos(np.deg2rad(lat.to_numpy()))[:, None] * np.ones((1, nlon))

n_boot     = 1000
block_size = 168
rng        = np.random.default_rng(42)

def block_bootstrap_ci(crps_t, n_boot=n_boot, block_size=block_size, ci=95):
    T        = crps_t.shape[1]
    n_blocks = T // block_size
    blocks   = crps_t[:, :n_blocks * block_size].reshape(5, n_blocks, block_size)
    boot     = np.zeros((n_boot, 5))
    for b in range(n_boot):
        idx     = rng.integers(0, n_blocks, size=n_blocks)
        boot[b] = blocks[:, idx, :].reshape(5, -1).mean(axis=1)
    lo = np.percentile(boot, (100 - ci) / 2,       axis=0)
    hi = np.percentile(boot, 100 - (100 - ci) / 2, axis=0)
    return crps_t.mean(axis=1), lo, hi

time_chunk = 730

crps_map_data = {}
crps_ci       = {}

for key in ens_models:
    n_ens = ensemble_sizes[key]
    label = model_labels[key]
    print(f"\nComputing CRPS - {label} ({n_ens} members)...")

    member_ds = [
        xr.open_dataset(
            f"{sample_dirs[key]}/samples{r}_{year_start}-{year_end}.nc",
            engine="netcdf4")
        for r in range(n_ens)
    ]

    crps_map_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    crps_t_parts = []

    for t0 in range(0, ntime, time_chunk):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        print(f"  chunk {t0}-{t1}...")

        ens_c = np.zeros((5, n_ens, clen, nlat, nlon), dtype=np.float32)
        for r, ds in enumerate(member_ds):
            for i, v in enumerate(varnames):
                ens_c[i, r] = ds[v][t0:t1].to_numpy()
            ens_c[4, r] *= 1000.0

        truth_c = truth[:, t0:t1]
        crps_map_acc += crps_map(ens_c, truth_c) * clen
        crps_t_parts.append(crps_temporal(ens_c, truth_c, area_weights))

        del ens_c
        gc.collect()

    for ds in member_ds:
        ds.close()

    crps_map_data[label] = crps_map_acc / ntime
    ct = np.concatenate(crps_t_parts, axis=1)
    crps_ci[label] = block_bootstrap_ci(ct)
    del crps_map_acc, crps_t_parts
    gc.collect()
    print(f"  Done {label}.")

ens_labels = [model_labels[k] for k in ens_models]

print("\n Area-weighted CRPS")
header = f"{'Model':<14}" + "".join(f"{v:>22}" for v in plot_varnames)
print(header)
print("-" * (14 + 22 * 5))
for label in ens_labels:
    mean_, _, _ = crps_ci[label]
    cells = "".join(f"  {mean_[i]:.4f}" for i in range(5))
    print(f"{label:<14}{cells}")
