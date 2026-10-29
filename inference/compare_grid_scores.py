"""Grid scores of Tables I and II: area-weighted land CRPS, member-wise MAE and
spread-skill ratio (SSR) over the test year. For the single-member U-Net the
CRPS equals the MAE and there is no SSR.

Scores are cached per sample dir (keyed by member count and file mtime), so only
new or regenerated runs are scored.

Run from the inference/ folder:
    python compare_grid_scores.py

Output: printed tables of CRPS, MAE and SSR
"""

import gc
import multiprocessing as mp
import os
import numpy as np
import xarray as xr
from metrics import crps_map

year_start = 2025
year_end   = 2026
time_chunk = 365     # keeps two 30-member workers within ~70 GB
n_workers  = 2
cache_dir  = "/mnt/data/minhnn3/eval_cache"
truth_dir  = "/mnt/data/minhnn3/truth_data"

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "U-Net":          ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":            ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":             ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "lambda=0":       ("/mnt/data/minhnn3/distill_sample_dir", 30),
    "lambda=0.03":    ("/mnt/data/minhnn3/distill_crps0.03_mcdrop_sample_dir", 30),
    "CP-Flow (0.1)":  ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
    "lambda=0.3":     ("/mnt/data/minhnn3/distill_crps0.3_mcdrop_sample_dir", 30),
}

varnames      = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
tag           = f"{year_start}-{year_end}"

# truth and weights (loaded before the workers fork, so they are shared)
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])   # (5, T, H, W)
truth[4] *= 1000.0                                              # tp: m → mm
lat = truth_ds["latitude"].to_numpy()
truth_ds.close()
ntime, nlat, nlon = truth.shape[1:]
area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return f"{cache_dir}/{sample_dir.strip('/').replace('/', '_')}_N{n}_{tag}.npz"

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    if float(c["mtime"]) != newest_mtime(sample_dir, n):
        return None
    return {k: c[k] for k in ("crps", "mae", "ssr")}

def wavg(x5hw):
    """Area-weighted mean over land (NaN = ocean). Returns (5,)."""
    return np.array([np.nansum(x5hw[i] * area_weights) /
                     np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
                     for i in range(5)])

def score(label, sample_dir, n):
    member_ds  = [xr.open_dataset(p, engine="netcdf4") for p in member_paths(sample_dir, n)]
    crps_acc   = np.zeros((5, nlat, nlon))
    mae_acc    = np.zeros((5, nlat, nlon))
    spread_acc = np.zeros((5, nlat, nlon))
    sq_err_acc = np.zeros((5, nlat, nlon))
    land_cnt   = np.zeros((5, nlat, nlon))

    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        print(f"  [{label}] chunk {t0:5d}-{t1:5d}", flush=True)
        ens = np.zeros((5, n, t1 - t0, nlat, nlon), dtype=np.float32)
        for r, ds in enumerate(member_ds):
            for vi, v in enumerate(varnames):
                ens[vi, r] = ds[v][t0:t1].to_numpy()
            ens[4, r] *= 1000.0

        truth_c = truth[:, t0:t1]
        crps_acc += crps_map(ens, truth_c) * (t1 - t0)
        for v in range(5):
            e, y = ens[v], truth_c[v]                     # (N, clen, H, W), (clen, H, W)
            land = ~np.isnan(y)
            mae_acc[v]    += np.where(land[None], np.abs(e - y[None]), 0.0).sum(axis=1).mean(axis=0)
            spread_acc[v] += e.std(axis=0).sum(axis=0)
            sq_err_acc[v] += np.where(land, (e.mean(axis=0) - y) ** 2, 0.0).sum(axis=0)
            land_cnt[v]   += land.sum(axis=0)
        del ens
        gc.collect()

    for ds in member_ds:
        ds.close()
    print(f"  [{label}] done", flush=True)

    valid = land_cnt > 0
    mae   = np.where(valid, mae_acc / land_cnt.clip(min=1), np.nan)
    skill = np.sqrt(np.where(valid, sq_err_acc / land_cnt.clip(min=1), np.nan))
    ssr   = np.where(skill > 0, (spread_acc / ntime) / skill, np.nan)
    res = {"crps": wavg(crps_acc / ntime), "mae": wavg(mae), "ssr": wavg(ssr)}
    return label, sample_dir, n, res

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
            print(f"{label}: using cached scores")
            results[label] = cached
        else:
            todo[label] = (sample_dir, n)

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        os.makedirs(cache_dir, exist_ok=True)
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            # cache each model as soon as it finishes
            for label, sample_dir, n, res in pool.imap_unordered(_score_item, todo.items()):
                results[label] = res
                np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n), **res)
                print(f"  cached {label}", flush=True)

    labels = [m for m in models if m in results]
    for key, title in (("crps", "CRPS"), ("mae", "Member-wise MAE"), ("ssr", "SSR")):
        print(f"\n=== {title}, area-weighted mean over land, {tag} (tp in mm/h) ===")
        print(f"{'Model':<15}" + "".join(f"{v:>14}" for v in plot_varnames))
        for m in labels:
            if key == "ssr" and models[m][1] == 1:
                continue
            print(f"{m:<15}" + "".join(f"{x:>14.7f}" for x in results[m][key]))

if __name__ == "__main__":
    main()
