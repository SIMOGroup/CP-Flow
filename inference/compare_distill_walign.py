"""Compare CRPS and SSR between two distill sample dirs (w_align=0.01 vs w_align=0.015).

Run from the inference/ folder:
    python compare_distill_walign.py

Output: printed table of CRPS, SSR, and Δ vs baseline (w_align=0.015)
"""

import gc
import glob
import os
import sys
import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from metrics import crps_map

year_start = 2025
year_end   = 2026
n_ens      = 30
time_chunk = 730

truth_dir  = "/mnt/data/minhnn3/truth_data"
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]
var_labels = ["T2m",  "U10",  "V10",  "D2m",  "Prcp"]

configs = {
    "w_align=0.015": "/mnt/data/minhnn3/distill_sample_dir",
    "w_align=0.01":  "/mnt/data/minhnn3/distill_sample_dir_0.01",
}

# load truth once
print("Loading truth ...")
truth_ds = xr.open_dataset(
    f"{truth_dir}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth   = np.stack([truth_ds[v].to_numpy() for v in varnames])  # (5, T, H, W)
truth[4] *= 1000.0
lat  = truth_ds["latitude"].values
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]
truth_ds.close()

area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
print(f"Truth shape : {truth.shape}  |  {-(-ntime // time_chunk)} chunks of {time_chunk}")

def wavg(x5hw):
    return np.array([
        np.nansum(x5hw[i] * area_weights) /
        np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
        for i in range(5)
    ])

def discover_members(sample_dir, n_ens):
    """Return up to n_ens member file paths, auto-detecting naming pattern."""
    tag = f"{year_start}-{year_end}"

    # 1. standard pattern: samples{i}_{tag}.nc
    standard = sorted([
        p for i in range(n_ens)
        for p in [f"{sample_dir}/samples{i}_{tag}.nc"]
        if os.path.exists(p)
    ])
    if standard:
        print(f"  Naming: samples{{i}}_{tag}.nc  →  {len(standard)} members")
        return standard

    # 2. fallback: any .nc file containing the year tag
    all_nc = sorted(glob.glob(f"{sample_dir}/*.nc"))
    print(f"  Standard naming not found. All .nc files in {sample_dir}:")
    for p in all_nc:
        print(f"    {os.path.basename(p)}")

    members = [p for p in all_nc if tag in os.path.basename(p)][:n_ens]
    if members:
        print(f"  Using {len(members)} files matching '{tag}'")
    return members

def compute_metrics(sample_dir, n_ens):
    """Compute area-weighted CRPS and SSR, chunked over time.

    SSR accumulates spread (mean ens-std over time) and RMSE separately so the
    final ratio uses the full-period statistics rather than averaging per-chunk
    ratios.

    Returns: crps(5,), ssr(5,), n_loaded
    """
    member_paths = discover_members(sample_dir, n_ens)
    if not member_paths:
        return np.full(5, np.nan), np.full(5, np.nan), 0

    n_loaded  = len(member_paths)
    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in member_paths]

    crps_acc   = np.zeros((5, nlat, nlon), dtype=np.float64)
    spread_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    mse_acc    = np.zeros((5, nlat, nlon), dtype=np.float64)
    land_cnt   = np.zeros((5, nlat, nlon), dtype=np.float64)

    for t0 in range(0, ntime, time_chunk):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        print(f"  chunk {t0:5d}-{t1:5d}", flush=True)

        ens_c = np.zeros((5, n_loaded, clen, nlat, nlon), dtype=np.float32)
        for mi, ds in enumerate(member_ds):
            for vi, vn in enumerate(varnames):
                ens_c[vi, mi] = ds[vn][t0:t1].values.astype(np.float32)
            ens_c[4, mi] *= 1000.0   # tp m→mm

        truth_c = truth[:, t0:t1]

        # CRPS accumulation
        crps_acc += crps_map(ens_c, truth_c) * clen

        # SSR accumulation
        ens_mean_c  = ens_c.mean(axis=1)                              # (5, clen, H, W)
        spread_acc += ens_c.std(axis=1, ddof=0).sum(axis=1)
        mask        = ~np.isnan(truth_c)                              # (5, clen, H, W)
        mse_acc    += np.where(mask, (ens_mean_c - truth_c) ** 2, 0.0).sum(axis=1)
        land_cnt   += mask.sum(axis=1).astype(np.float64)

        del ens_c, ens_mean_c
        gc.collect()

    for ds in member_ds:
        ds.close()

    crps_spatial  = crps_acc  / ntime                                                    # (5, H, W)
    spread_spatial = spread_acc / ntime                                                   # (5, H, W)
    skill_spatial  = np.sqrt(np.where(land_cnt > 0, mse_acc / land_cnt, np.nan))
    ssr_spatial    = np.where(skill_spatial > 0, spread_spatial / skill_spatial, np.nan)

    return wavg(crps_spatial), wavg(ssr_spatial), n_loaded

# run both configs
results = {}
for label, sample_dir in configs.items():
    print(f"\n{'='*60}")
    print(f"Config: {label}  →  {sample_dir}")
    crps_avg, ssr_avg, n_loaded = compute_metrics(sample_dir, n_ens)
    results[label] = {"crps": crps_avg, "ssr": ssr_avg, "n": n_loaded}

def print_table(metric_key, metric_name, higher_is_better=False, target=None):
    labels  = list(results.keys())
    col_w   = 10
    label_w = max(len(l) + 8 for l in labels)
    width   = label_w + col_w * 5 + 4

    print(f"\n{'='*width}")
    print(f"  {metric_name}")
    print(f"{'Config':<{label_w}}" + "".join(f"{v:>{col_w}}" for v in var_labels))
    print(f"{'-'*width}")
    for label in labels:
        n   = results[label]["n"]
        row = results[label][metric_key]
        tag = f"{label}  (N={n})"
        print(f"{tag:<{label_w}}" + "".join(f"{c:>{col_w}.4f}" for c in row))

    if len(labels) == 2:
        a, b  = labels
        delta = results[b][metric_key] - results[a][metric_key]
        dtag  = f"Δ ({b} − {a})"
        print(f"{'-'*width}")
        print(f"{dtag:<{label_w}}" + "".join(f"{d:>+{col_w}.4f}" for d in delta))
        print()
        for vi, vn in enumerate(var_labels):
            if np.isnan(delta[vi]):
                continue
            if target is not None:
                dist_a = abs(results[a][metric_key][vi] - target)
                dist_b = abs(results[b][metric_key][vi] - target)
                winner = b if dist_b < dist_a else a
            elif higher_is_better:
                winner = b if delta[vi] > 0 else a
            else:
                winner = b if delta[vi] < 0 else a
            print(f"  {vn:<5}: {winner} is better  (Δ={delta[vi]:+.4f})")
    print(f"{'='*width}")

print_table("crps", "CRPS  (lower is better)", higher_is_better=False)
print_table("ssr",  "SSR   (closer to 1.0 is better — 1.0 = perfectly calibrated)",
            target=1.0)

# show distance from 1.0 for SSR
labels = list(results.keys())
col_w  = 10
label_w = max(len(l) + 8 for l in labels)
width  = label_w + col_w * 5 + 4
print(f"\n{'='*width}")
print("  SSR |distance from 1.0|  (lower = better calibrated)")
print(f"{'Config':<{label_w}}" + "".join(f"{v:>{col_w}}" for v in var_labels))
print(f"{'-'*width}")
for label in labels:
    n   = results[label]["n"]
    row = np.abs(results[label]["ssr"] - 1.0)
    tag = f"{label}  (N={n})"
    print(f"{tag:<{label_w}}" + "".join(f"{c:>{col_w}.4f}" for c in row))
print(f"{'='*width}")
