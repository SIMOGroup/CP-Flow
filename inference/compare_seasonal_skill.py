"""Seasonal CRPSS and BSS (tp >= 1 mm/h) of Table I and Section IV-A, relative to
bilinear ERA5, for the dry (Nov-Apr) and wet (May-Oct) seasons and the year.

Per hour: area-weighted land CRPS of the five variables and the Brier score with
the fraction of members above the threshold as the probability. A season's
score is the mean over its hours; skill = 1 - score / score of bilinear ERA5.
Per-hour scores are cached per model.

Run from the inference/ folder:
    python compare_seasonal_skill.py

Output: printed tables
"""

import gc
import multiprocessing as mp
import os
import numpy as np
import pandas as pd
import xarray as xr
from metrics import crps_temporal

year_start = 2025
year_end   = 2026
time_chunk = 730
n_workers  = 2       # ~35 GB each at 30 members
cache_dir  = "/mnt/data/minhnn3/eval_cache"
truth_dir  = "/mnt/data/minhnn3/truth_data"

tp_thresholds = [1.0]   # mm/h

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "Bilinear": ("/mnt/data/minhnn3/linearinterpolation_sample_dir", 1),
    "U-Net":    ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":      ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":       ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow":  ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}
reference = "Bilinear"

seasons = {"Dry": [11, 12, 1, 2, 3, 4], "Wet": [5, 6, 7, 8, 9, 10], "Year": list(range(1, 13))}

varnames      = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
tag           = f"{year_start}-{year_end}"

# truth, land mask, weights (shared by the workers)
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])    # (5, T, H, W)
truth[4] *= 1000.0                                               # tp: m → mm
lat    = truth_ds["latitude"].to_numpy()
months = pd.DatetimeIndex(truth_ds["valid_time"].to_numpy()).month.to_numpy()
truth_ds.close()
ntime, nlat, nlon = truth.shape[1:]

land         = ~np.isnan(truth[0, 0])
area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
w_land       = area_weights[land] / area_weights[land].sum()    # (P,)

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return f"{cache_dir}/seasonal_{sample_dir.strip('/').replace('/', '_')}_N{n}_{tag}.npz"

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    """Cached per-hour scores; a cache with more thresholds is reused."""
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    cached = list(c["thresholds"])
    if float(c["mtime"]) != newest_mtime(sample_dir, n) or any(t not in cached for t in tp_thresholds):
        return None
    return {"crps": c["crps"], "bs": c["bs"][[cached.index(t) for t in tp_thresholds]]}

def score(label, sample_dir, n):
    """Per-hour scores: crps (5, T) and bs (n_thresholds, T)."""
    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in member_paths(sample_dir, n)]
    crps_t = np.zeros((5, ntime))
    bs_t   = np.zeros((len(tp_thresholds), ntime))
    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        print(f"  [{label}] chunk {t0:5d}-{t1:5d}", flush=True)
        ens = np.zeros((5, n, t1 - t0, nlat, nlon), dtype=np.float32)
        for r, ds in enumerate(member_ds):
            for vi, v in enumerate(varnames):
                ens[vi, r] = ds[v][t0:t1].to_numpy()
            ens[4, r] *= 1000.0

        truth_c = truth[:, t0:t1]
        crps_t[:, t0:t1] = crps_temporal(ens, truth_c, area_weights)
        obs_tp = truth_c[4][:, land]                     # (clen, P)
        ens_tp = ens[4][:, :, land]                      # (n, clen, P)
        for k, thr in enumerate(tp_thresholds):
            prob = (ens_tp >= thr).mean(axis=0)
            bs_t[k, t0:t1] = ((prob - (obs_tp >= thr)) ** 2) @ w_land
        del ens, ens_tp
        gc.collect()

    for ds in member_ds:
        ds.close()
    print(f"  [{label}] done", flush=True)
    return {"crps": crps_t, "bs": bs_t}

def main():
    results, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        if not all(os.path.exists(p) for p in member_paths(sample_dir, n)):
            print(f"{label}: member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached per-hour scores")
            results[label] = cached
        else:
            todo[label] = (sample_dir, n)
    if reference not in results and reference not in todo:
        raise FileNotFoundError(f"reference model {reference} is missing")

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        os.makedirs(cache_dir, exist_ok=True)
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            scored = pool.starmap(score, [(lab, d, n) for lab, (d, n) in todo.items()])
        for (label, (sample_dir, n)), res in zip(todo.items(), scored):
            results[label] = res
            np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n),
                     thresholds=np.array(tp_thresholds), **res)

    # season means: crps (S, 5), bs (S, n_thresholds)
    masks  = {s: np.isin(months, ms) for s, ms in seasons.items()}
    crps_s = {m: np.stack([r["crps"][:, masks[s]].mean(axis=1) for s in seasons]) for m, r in results.items()}
    bs_s   = {m: np.stack([r["bs"][:, masks[s]].mean(axis=1) for s in seasons]) for m, r in results.items()}
    others = [m for m in models if m in results and m != reference]

    head = f"{'':<16}" + "".join(f"{s:>12}" for s in seasons)
    for vi, vname in enumerate(plot_varnames):
        print(f"\n=== CRPSS vs {reference}, {vname} ===")
        print(head)
        print(f"{reference + ' CRPS':<16}" + "".join(f"{x:>12.7f}" for x in crps_s[reference][:, vi]))
        for m in others:
            skill = 1.0 - crps_s[m][:, vi] / crps_s[reference][:, vi]
            print(f"{m:<16}" + "".join(f"{x:>12.7f}" for x in skill))
    for k, thr in enumerate(tp_thresholds):
        print(f"\n=== BSS vs {reference}, tp >= {thr:g} mm/h ===")
        print(head)
        print(f"{reference + ' BS':<16}" + "".join(f"{x:>12.7f}" for x in bs_s[reference][:, k]))
        for m in others:
            skill = 1.0 - bs_s[m][:, k] / bs_s[reference][:, k]
            print(f"{m:<16}" + "".join(f"{x:>12.7f}" for x in skill))

if __name__ == "__main__":
    main()
