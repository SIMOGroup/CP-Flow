"""AUC of Table I for hourly precipitation events (tp >= 1 mm/h) over the test year.

Event: ERA5-Land tp >= threshold at a land pixel-hour. Forecast probability:
fraction of members with tp >= threshold (0 or 1 for single-member models).
AUC = P(event gets a higher probability than a non-event), ties counted 1/2.
Pixel-hours are area-weighted. Histograms are cached per model.

Run from the inference/ folder:
    python compare_auc.py

Output: printed table
"""

import multiprocessing as mp
import os
import numpy as np
import xarray as xr

year_start = 2025
year_end   = 2026
n_workers  = 5       # ~5 GB each (tp only)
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

tag = f"{year_start}-{year_end}"

# truth tp on land and weights (shared by the workers)
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
land     = ~np.isnan(truth_ds["t2m"][0].to_numpy())
obs_tp   = truth_ds["tp"].to_numpy()[:, land] * 1000.0                 # (T, P) mm/h
lat      = truth_ds["latitude"].to_numpy()
truth_ds.close()
w2d    = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, land.shape[1]))
w_land = w2d[land] / w2d[land].sum()

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return f"{cache_dir}/auroc_{sample_dir.strip('/').replace('/', '_')}_N{n}_{tag}.npz"

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    """Cached histograms; older caches with more thresholds or a month axis are reused."""
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    cached = list(c["thresholds"])
    if float(c["mtime"]) != newest_mtime(sample_dir, n) or any(t not in cached for t in tp_thresholds):
        return None
    k = [cached.index(t) for t in tp_thresholds]
    pos, neg = c["pos"][k], c["neg"][k]
    if pos.ndim == 3:                                   # (thresholds, months, n + 1)
        pos, neg = pos.sum(axis=1), neg.sum(axis=1)
    return {"pos": pos, "neg": neg}

def histograms(label, sample_dir, n):
    """Weighted counts of the member count k = 0..n for events and non-events,
    pos and neg: (n_thresholds, n + 1)."""
    exceed = np.zeros((len(tp_thresholds),) + obs_tp.shape, dtype=np.int16)
    for path in member_paths(sample_dir, n):
        ds = xr.open_dataset(path, engine="netcdf4")
        tp = ds["tp"].to_numpy()[:, land] * 1000.0
        ds.close()
        for k, thr in enumerate(tp_thresholds):
            exceed[k] += tp >= thr
        del tp

    w   = np.broadcast_to(w_land, obs_tp.shape)
    pos = np.zeros((len(tp_thresholds), n + 1))
    neg = np.zeros_like(pos)
    for k, thr in enumerate(tp_thresholds):
        kk, ev = exceed[k].astype(np.int64), obs_tp >= thr
        pos[k] = np.bincount(kk[ev],  weights=w[ev],  minlength=n + 1)
        neg[k] = np.bincount(kk[~ev], weights=w[~ev], minlength=n + 1)
    print(f"  [{label}] done", flush=True)
    return label, sample_dir, n, {"pos": pos, "neg": neg}

def _hist_item(item):
    label, (sample_dir, n) = item
    return histograms(label, sample_dir, n)

def auc(pos, neg):
    """Mann-Whitney AUC from weighted histograms over probability levels k = 0..n."""
    neg_below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

def main():
    hists, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        if not all(os.path.exists(p) for p in member_paths(sample_dir, n)):
            print(f"{label}: member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached histograms")
            hists[label] = cached
        else:
            todo[label] = (sample_dir, n)

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        os.makedirs(cache_dir, exist_ok=True)
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            # cache each model as soon as it finishes
            for label, sample_dir, n, h in pool.imap_unordered(_hist_item, todo.items()):
                hists[label] = h
                np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n),
                         thresholds=np.array(tp_thresholds), **h)
                print(f"  cached {label}", flush=True)

    print(f"\n=== AUC over {year_start} (0.5 = no skill, 1 = perfect) ===")
    print(f"{'Model':<10}" + "".join(f"{'tp >= ' + format(t, 'g'):>14}" for t in tp_thresholds))
    for m in [m for m in models if m in hists]:
        print(f"{m:<10}" + "".join(f"{auc(hists[m]['pos'][k], hists[m]['neg'][k]):>14.7f}"
                                   for k in range(len(tp_thresholds))))

if __name__ == "__main__":
    main()
