"""Member realism of Section IV-C: VALUE indices of every member against ERA5-Land
in the dry (Nov-Apr) and wet (May-Oct) seasons.

Indices per land pixel: mean, standard deviation and 98th, 0.5th and 99.5th
percentiles; for tp the mean, standard deviation, wet-hour frequency (R01),
wet-hour intensity (SDII) and wet-hour 98th and 99.5th percentiles (wet hour:
tp >= 0.1 mm/h). Each index is averaged over the members and compared with
ERA5-Land, area-weighted over land. Indices are cached per model.

Run from the inference/ folder:
    python compare_value_indices.py

Output: printed tables per season (signed bias with the mean absolute difference
in brackets; tp in % of the ERA5-Land index) and the number of indices where
CP-Flow has the lowest mean absolute difference
"""

import multiprocessing as mp
import os
import numpy as np
import pandas as pd
import xarray as xr

year_start      = 2025
year_end        = 2026
n_workers       = 3       # ~3 GB each (one member and variable at a time)
wet_threshold   = 0.1     # mm/h
min_wet         = 20      # wet hours a pixel needs for SDII and the wet-hour P98
min_wet_extreme = 200     # wet hours a pixel needs for the wet-hour P99.5
cache_dir       = "/mnt/data/minhnn3/eval_cache"
truth_dir       = "/mnt/data/minhnn3/truth_data"

seasons = {"Dry": [11, 12, 1, 2, 3, 4], "Wet": [5, 6, 7, 8, 9, 10]}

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

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def load_var(ds, v):
    """Land series of one variable, (T, P) float32; tp in mm/h."""
    a = ds[v].to_numpy()[:, land].astype(np.float32, copy=False)
    return a * 1000.0 if v == "tp" else a

# land mask, weights and season rows; cache=False, as each variable is read once
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4", cache=False)
land     = ~np.isnan(truth_ds["t2m"][0].to_numpy())
lat      = truth_ds["latitude"].to_numpy()
times    = pd.DatetimeIndex(truth_ds["valid_time"].to_numpy())
w2d      = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, land.shape[1]))
w_land   = w2d[land] / w2d[land].sum()                                # (P,)
season_rows = {s: np.flatnonzero(np.isin(times.month, ms)) for s, ms in seasons.items()}

def masked_quantiles(a, mask, qs, n):
    """Per-pixel quantiles qs of a: (T, P) over the times where mask is True (n per
    pixel), interpolated as in np.percentile. Pixels with n = 0 must be masked."""
    b = np.where(mask, a, np.inf)
    b.sort(axis=0)                                    # masked-out values sort to the end
    cols = np.arange(a.shape[1])
    last = np.maximum(n - 1, 0)
    out = []
    for q in qs:
        pos  = q * last
        lo   = np.floor(pos).astype(np.int64)
        hi   = np.minimum(lo + 1, last)
        frac = pos - lo
        with np.errstate(invalid="ignore"):
            out.append(b[lo, cols] * (1 - frac) + b[hi, cols] * frac)
    return out

def series_indices(a, v):
    """Per-pixel indices of one season's hourly series a: (T_s, P)."""
    out = {"mean": a.mean(axis=0, dtype=np.float64), "sd": a.std(axis=0, dtype=np.float64)}
    if v != "tp":
        out["p98"], out["p00_5"], out["p99_5"] = np.percentile(a, [98, 0.5, 99.5], axis=0)
        return out
    wet   = a >= wet_threshold
    n_wet = wet.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sdii = np.where(wet, a, 0).sum(axis=0, dtype=np.float64) / n_wet
    q98, q995 = masked_quantiles(a, wet, [0.98, 0.995], n_wet)
    out["wet_freq"]  = n_wet / a.shape[0]
    out["sdii"]      = np.where(n_wet >= min_wet, sdii, np.nan)
    out["p98_wet"]   = np.where(n_wet >= min_wet, q98, np.nan)
    out["p99_5_wet"] = np.where(n_wet >= min_wet_extreme, q995, np.nan)
    return out

def all_indices(a, v):
    """{season__var__index: (P,)} of a full-year series a: (T, P)."""
    return {f"{s}__{v}__{k}": x
            for s, rows in season_rows.items() for k, x in series_indices(a[rows], v).items()}

print("Computing ERA5-Land indices ...")
truth_idx = {}
for v in varnames:
    truth_idx.update(all_indices(load_var(truth_ds, v), v))
truth_ds.close()

def cache_path(sample_dir, n):
    return f"{cache_dir}/value_season_{sample_dir.strip('/').replace('/', '_')}_N{n}_{tag}.npz"

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    if (float(c["mtime"]) != newest_mtime(sample_dir, n)
            or float(c["wet_threshold"]) != wet_threshold or int(c["min_wet"]) != min_wet
            or int(c["min_wet_extreme"]) != min_wet_extreme or list(c["seasons"]) != list(seasons)):
        return None
    return {k: c[k] for k in truth_idx if k in c.files}

def score(label, sample_dir, n):
    """Indices averaged over the members (NaN-aware): {season__var__index: (P,)}."""
    sums, counts = {}, {}
    for r, p in enumerate(member_paths(sample_dir, n)):
        ds = xr.open_dataset(p, engine="netcdf4", cache=False)
        for v in varnames:
            for key, x in all_indices(load_var(ds, v), v).items():
                ok = ~np.isnan(x)
                sums[key]   = sums.get(key, 0.0) + np.where(ok, x, 0.0)
                counts[key] = counts.get(key, 0) + ok
        ds.close()
        print(f"  [{label}] member {r + 1}/{n} done", flush=True)
    res = {k: np.where(counts[k] > 0, sums[k] / np.maximum(counts[k], 1), np.nan) for k in sums}
    return label, sample_dir, n, res

def _score_item(item):
    label, (sample_dir, n) = item
    return score(label, sample_dir, n)

def wsum(x, ok):
    return float((x[ok] * w_land[ok]).sum())

def wmean(x, ok):
    return wsum(x, ok) / float(w_land[ok].sum())

def compare(m, o, v, k):
    """(signed, absolute) difference of model index m from ERA5-Land index o, both (P,):
    ratio for the standard deviation, % of the ERA5-Land index for tp."""
    ok = ~np.isnan(m) & ~np.isnan(o)
    if k == "sd":
        ok &= o > 0
        r = m / np.where(ok, o, 1.0)
        return wmean(r, ok), wmean(np.abs(r - 1), ok)
    if v == "tp":
        ref = wsum(o, ok)
        return 100 * (wsum(m, ok) / ref - 1), 100 * wsum(np.abs(m - o), ok) / ref
    return wmean(m - o, ok), wmean(np.abs(m - o), ok)

def main():
    results, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        if not all(os.path.exists(p) for p in member_paths(sample_dir, n)):
            print(f"{label}: member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached indices")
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
                np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n),
                         wet_threshold=wet_threshold, min_wet=min_wet,
                         min_wet_extreme=min_wet_extreme, seasons=np.array(list(seasons)),
                         **res)
                print(f"  cached {label}", flush=True)

    labels = [m for m in models if m in results]
    summ = {}
    for m in labels:
        for key, o in truth_idx.items():
            s, v, k = key.split("__")
            summ[m, s, v, k] = compare(results[m][key], o, v, k)

    pm  = lambda a, b: f"{a:+.4f} ({b:.4f})"
    pm1 = lambda a, b: f"{a:+.2f} ({b:.2f})"

    def block(title, s, cols, fmt):
        print(f"\n=== {title} ===")
        print(f"{'Model':<10}" + "".join(f"{h:>20}" for h, _, _ in cols))
        for m in labels:
            print(f"{m:<10}" + "".join(f"{fmt(*summ[m, s, v, k]):>20}" for _, v, k in cols))

    all_vars = list(zip(plot_varnames, varnames))
    tp_cols  = [("R01", "tp", "wet_freq"), ("SDII", "tp", "sdii"),
                ("P98 (wet h)", "tp", "p98_wet"), ("P99.5 (wet h)", "tp", "p99_5_wet")]
    print(f"\nArea-weighted over land, {tag}, indices averaged over the members.")
    print("Units: K, m/s; tp in % of the ERA5-Land index. Brackets: mean absolute difference.")
    for s, months in seasons.items():
        # share of land where ERA5-Land has enough wet hours for the wet-hour P99.5
        cover = 100 * float(w_land[~np.isnan(truth_idx[f"{s}__tp__p99_5_wet"])].sum())
        print(f"\n\n########## {s} season (months {months}, {len(season_rows[s])} h) ##########")
        block("Bias of the mean", s, [(h, v, "mean") for h, v in all_vars], pm)
        block("Ratio of standard deviations (brackets: mean |ratio - 1|)", s,
              [(h, v, "sd") for h, v in all_vars], pm)
        for k, name in (("p98", "98th"), ("p00_5", "0.5th"), ("p99_5", "99.5th")):
            block(f"Bias of the {name} percentile", s, [(h, v, k) for h, v in all_vars[:4]], pm)
        block(f"Precipitation indices, % (P99.5 on {cover:.0f}% of land)", s, tp_cols, pm1)

    # Section IV-C count: mean and 98th, 0.5th and 99.5th percentiles of t2m, u10,
    # v10 and d2m, plus mean, R01, SDII and wet-hour P98 and P99.5 of tp; ties at the
    # printed precision count as lowest
    if "CP-Flow" in labels:
        combos  = [(v, k) for v in varnames[:4] for k in ("mean", "p98", "p00_5", "p99_5")]
        combos += [("tp", k) for k in ("mean", "wet_freq", "sdii", "p98_wet", "p99_5_wet")]
        best, missed = 0, []
        for s in seasons:
            for v, k in combos:
                nd  = 2 if v == "tp" and k != "mean" else 4
                err = {m: round(summ[m, s, v, k][1], nd) for m in labels}
                if err["CP-Flow"] <= min(err.values()):
                    best += 1
                else:
                    missed.append(f"{s} {v} {k}")
        print(f"\nCP-Flow has the lowest or tied-lowest mean absolute difference in {best} of "
              f"{len(combos) * len(seasons)}; not in: {', '.join(missed) or 'none'}")

if __name__ == "__main__":
    main()
