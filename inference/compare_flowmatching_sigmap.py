"""Compare CRPS across Flow matching ensemble with sigma_p in {0.1, 0.5, 1.0}.

Run from the inference/ folder:
    python compare_flowmatching_sigmap.py

Output: printed table of CRPS, plus Δ vs baseline (σ_p=1.0)
"""

import gc
import os
import numpy as np
import xarray as xr
from metrics import crps_map, crps_temporal

year_start = 2025
year_end   = 2026
n_ens      = 30
time_chunk = 730

truth_dir  = "/mnt/data/minhnn3/truth_data"
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]
var_labels = ["t2m (K)", "u10 (m/s)", "v10 (m/s)", "d2m (K)", "tp (mm)"]

configs = {
    "σ_p=0.1": "/mnt/data/minhnn3/flowmatching_sample_dir_sp0.1",
    "σ_p=0.5": "/mnt/data/minhnn3/flowmatching_sample_dir_sp0.5",
    "σ_p=1.0": "/mnt/data/minhnn3/flowmatching_sample_dir",
}

# load truth once
print("Loading truth ...")
truth_ds = xr.open_dataset(
    f"{truth_dir}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])  # (5, T, H, W)
truth[4] *= 1000.0
lat  = truth_ds["latitude"].values
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]
truth_ds.close()

area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
n_chunks     = -(-ntime // time_chunk)   # ceiling division
print(f"Truth shape: {truth.shape}  |  {n_chunks} chunks of {time_chunk}")

def wavg(x5hw):
    """Area-weighted spatial mean for each of 5 variables."""
    return np.array([
        np.nansum(x5hw[i] * area_weights) /
        np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
        for i in range(5)
    ])

def compute_crps(sample_dir):
    tag = f"{year_start}-{year_end}"
    member_paths = [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n_ens)]
    missing = [p for p in member_paths if not os.path.exists(p)]
    if missing:
        print(f"  WARNING: {len(missing)} member(s) not found — skipping")
        for p in missing:
            print(f"    {p}")
        return np.full(5, np.nan), np.full(5, np.nan)

    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in member_paths]

    crps_map_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    crps_t_parts = []

    for t0 in range(0, ntime, time_chunk):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        print(f"  chunk {t0:5d}-{t1:5d}", flush=True)

        ens_c = np.zeros((5, n_ens, clen, nlat, nlon), dtype=np.float32)
        for ri, ds in enumerate(member_ds):
            for vi, v in enumerate(varnames):
                ens_c[vi, ri] = ds[v][t0:t1].values.astype(np.float32)
            ens_c[4, ri] *= 1000.0

        truth_c = truth[:, t0:t1]
        crps_map_acc += crps_map(ens_c, truth_c) * clen
        crps_t_parts.append(crps_temporal(ens_c, truth_c, area_weights))

        del ens_c
        gc.collect()

    for ds in member_ds:
        ds.close()

    crps_spatial = crps_map_acc / ntime          # (5, H, W)
    crps_avg     = wavg(crps_spatial)            # (5,) area-weighted
    crps_t       = np.concatenate(crps_t_parts, axis=1)   # (5, T) for std

    del crps_map_acc, crps_t_parts
    gc.collect()

    return crps_avg, crps_t.std(axis=1)   # mean CRPS, temporal std

# run all configs
results = {}
for label, sample_dir in configs.items():
    print(f"\n{'='*55}")
    print(f"Config: {label}  →  {sample_dir}")
    crps_avg, crps_std = compute_crps(sample_dir)
    results[label] = {"mean": crps_avg, "std": crps_std}

# print table
labels  = list(results.keys())
col_w   = 12
label_w = 10
width   = label_w + col_w * 5 + 4

print(f"\n{'='*width}")
print("  CRPS (area-weighted, lower is better)")
print(f"{'Config':<{label_w}}" + "".join(f"{v:>{col_w}}" for v in var_labels))
print(f"{'-'*width}")
for label in labels:
    row = results[label]["mean"]
    print(f"{label:<{label_w}}" + "".join(f"{c:>{col_w}.4f}" for c in row))

print(f"{'-'*width}")
# deltas vs σ_p=1.0 baseline
baseline = labels[-1]
for label in labels[:-1]:
    delta = results[label]["mean"] - results[baseline]["mean"]
    dtag  = f"Δ vs {baseline}"
    print(f"{dtag:<{label_w}}" + "".join(f"{d:>+{col_w}.4f}" for d in delta))
    for vi, vn in enumerate(var_labels):
        if np.isnan(delta[vi]):
            continue
        winner = label if delta[vi] < 0 else baseline
        print(f"  {vn:<12}: {winner} is better  (Δ={delta[vi]:+.4f})")

print(f"{'='*width}")
