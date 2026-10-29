"""COR of Table I: anomaly correlation of the ensemble mean with ERA5-Land.

At every land pixel, both hourly series have their own (month, hour-of-day) mean
removed and are then correlated over the test year; the per-pixel values are
averaged over land with cos-latitude weights. Pixels with zero variance are
skipped. Results are cached per model.

Run from the inference/ folder:
    python compare_cor.py

Output: printed table
"""

import multiprocessing as mp
import os
import numpy as np
import pandas as pd
import xarray as xr

year_start = 2025
year_end   = 2026
n_workers  = 3       # ~5 GB each (one variable at a time)
cache_dir  = "/mnt/data/minhnn3/eval_cache"
truth_dir  = "/mnt/data/minhnn3/truth_data"

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "Bilinear": ("/mnt/data/minhnn3/linearinterpolation_sample_dir", 1),
    "U-Net":    ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":      ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":       ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow":  ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}

varnames      = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
tag           = f"{year_start}-{year_end}"

# truth on land (T, P), weights and (month, hour) groups (shared by the workers)
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
land     = ~np.isnan(truth_ds["t2m"][0].to_numpy())
truth    = {v: truth_ds[v].to_numpy()[:, land].astype(np.float64) for v in varnames}
lat      = truth_ds["latitude"].to_numpy()
times    = pd.DatetimeIndex(truth_ds["valid_time"].to_numpy())
truth_ds.close()

w2d       = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, land.shape[1]))
w_land    = w2d[land] / w2d[land].sum()                               # (P,)
groups    = ((times.month - 1) * 24 + times.hour).to_numpy()          # (T,)
group_idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]

def anomalies(a):
    """Subtract each pixel's mean for every (month, hour-of-day) group. a: (T, P)."""
    out = a.copy()
    for idx in group_idx:
        out[idx] -= out[idx].mean(axis=0)
    return out

def pixel_cor(a, b):
    """Per-pixel Pearson correlation over time of a, b: (T, P). NaN if no variance."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    den = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(axis=0) / den, np.nan)

def wmean(r):
    ok = ~np.isnan(r)
    return float((r[ok] * w_land[ok]).sum() / w_land[ok].sum())

truth_anom = {v: anomalies(truth[v]) for v in varnames}

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return f"{cache_dir}/cor_{sample_dir.strip('/').replace('/', '_')}_N{n}_{tag}.npz"

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    if float(c["mtime"]) != newest_mtime(sample_dir, n):
        return None
    return c["anom"]

def score(label, sample_dir, n):
    """Area-weighted anomaly COR per variable, (5,)."""
    paths = member_paths(sample_dir, n)
    anom = np.zeros(5)
    for vi, v in enumerate(varnames):
        mean = np.zeros_like(truth[v])
        for p in paths:                                   # ensemble mean, one member at a time
            ds = xr.open_dataset(p, engine="netcdf4")
            mean += ds[v].to_numpy()[:, land]
            ds.close()
        mean /= n
        anom[vi] = wmean(pixel_cor(anomalies(mean), truth_anom[v]))
        del mean
    print(f"  [{label}] done", flush=True)
    return label, sample_dir, n, anom

def _score_item(item):
    label, (sample_dir, n) = item
    return score(label, sample_dir, n)

def main():
    results, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        if not all(os.path.exists(p) for p in member_paths(sample_dir, n)):
            print(f"{label}: member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached COR")
            results[label] = cached
        else:
            todo[label] = (sample_dir, n)

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        os.makedirs(cache_dir, exist_ok=True)
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            # cache each model as soon as it finishes
            for label, sample_dir, n, anom in pool.imap_unordered(_score_item, todo.items()):
                results[label] = anom
                np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n), anom=anom)
                print(f"  cached {label}", flush=True)

    print(f"\n=== Anomaly COR, area-weighted mean over land, {tag} ===")
    print(f"{'Model':<10}" + "".join(f"{v:>14}" for v in plot_varnames))
    for m in [m for m in models if m in results]:
        print(f"{m:<10}" + "".join(f"{x:>14.7f}" for x in results[m]))

if __name__ == "__main__":
    main()
