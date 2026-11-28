"""Spread-skill scatter and rank histograms of EDM, FM and CP-Flow over the test year:
one figure per model, spread-skill in the top row and rank histograms in the bottom row,
one column per variable. Axis ranges are shared across the models per variable, so the
three figures can be compared directly.

Spread-skill: at every land cell, the time-mean ensemble standard deviation against the
RMSE of the ensemble mean (subsample of cells), with the area-weighted SSR of the
model, the same SSR as compare_grid_scores.py. Rank histograms: tp uses wet
ERA5-Land hours only (>= 0.1 mm/h), ties are broken at random and pixel-hours are
area-weighted over land. Results are cached per model.

Run from the inference/ folder:
    python plot_ssr_rank.py

Output: plots/spread_skill_rank_<model>.png for edm, fm and cpflow, and the printed SSR table
"""

import gc
import multiprocessing as mp
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from paths import SAMPLES, TRUTH_DIR, CACHE_DIR, PLOT_DIR
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

year_start = 2025
year_end   = 2026
time_chunk = 730
n_workers  = 3       # models scored in parallel; ~10 GB each (one variable at a time)
cache_dir  = CACHE_DIR
truth_dir  = TRUTH_DIR
plot_dir   = PLOT_DIR

wet_threshold  = 0.1    # mm/h; tp histogram over wet truth hours only
seed           = 0      # random tie-breaking and scatter subsample
max_scatter_px = 3000   # cells shown in each scatter

# label → (sample dir, members)
models = {
    "EDM":     (SAMPLES["edm"], 30),
    "FM":      (SAMPLES["fm"], 30),
    "CP-Flow": (SAMPLES["cpflow"], 30),
}

varnames       = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames  = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
plot_var_units = ["K", "m s$^{-1}$", "m s$^{-1}$", "K", "mm h$^{-1}$"]
# one colour per variable (Tableau-10, colourblind-friendly)
var_colors = ["#e15759", "#4e79a7", "#76b7b2", "#f28e2b", "#59a14f"]

tag = f"{year_start}-{year_end}"

# truth, land mask, weights (loaded before the workers fork, so they are shared)
print("Loading truth ...")
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])    # (5, T, H, W)
truth[4] *= 1000.0                                               # tp: m → mm
lat = truth_ds["latitude"].to_numpy()
truth_ds.close()
ntime = truth.shape[1]
land  = ~np.isnan(truth[0, 0])
w2d   = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, land.shape[1]))
w_cells = w2d[land] / w2d[land].sum()                            # (P,)

def member_paths(sample_dir, n):
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return (f"{cache_dir}/ssr_rank_{sample_dir.strip('/').replace('/', '_')}"
            f"_N{n}_wet{wet_threshold:g}_{tag}.npz")

def newest_mtime(sample_dir, n):
    return max(os.path.getmtime(p) for p in member_paths(sample_dir, n))

def load_cached(sample_dir, n):
    path = cache_path(sample_dir, n)
    if not os.path.exists(path):
        return None
    c = np.load(path)
    if float(c["mtime"]) != newest_mtime(sample_dir, n):
        return None
    return {k: c[k] for k in ("spread", "skill", "hist")}

def score(label, sample_dir, n):
    """Per land cell spread and skill (5, P) and the area-weighted rank histogram (5, n+1)."""
    rng       = np.random.default_rng(seed)
    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in member_paths(sample_dir, n)]
    spread    = np.zeros((5, land.sum()))
    sq_err    = np.zeros((5, land.sum()))
    count     = np.zeros((5, land.sum()))
    hist      = np.zeros((5, n + 1))

    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        print(f"  [{label}] chunk {t0:5d}-{t1:5d}", flush=True)
        for vi, v in enumerate(varnames):
            e = np.stack([ds[v][t0:t1].to_numpy()[:, land] for ds in member_ds])  # (n, clen, P)
            if v == "tp":
                e *= 1000.0
            y  = truth[vi, t0:t1][:, land]                                        # (clen, P)
            ok = ~np.isnan(y)
            spread[vi] += e.std(axis=0).sum(axis=0)
            sq_err[vi] += np.where(ok, (e.mean(axis=0) - y) ** 2, 0.0).sum(axis=0)
            count[vi]  += ok.sum(axis=0)

            sel = ok & (y >= wet_threshold) if v == "tp" else ok
            below = (e < y[None]).sum(axis=0)
            ties  = (e == y[None]).sum(axis=0)
            rank  = below + (rng.random(below.shape) * (ties + 1)).astype(np.int64)
            w     = np.broadcast_to(w_cells, y.shape)
            hist[vi] += np.bincount(rank[sel], weights=w[sel], minlength=n + 1)
            del e, below, ties, rank
        gc.collect()

    for ds in member_ds:
        ds.close()
    print(f"  [{label}] done", flush=True)
    skill = np.sqrt(np.where(count > 0, sq_err / np.maximum(count, 1), np.nan))
    return {"spread": spread / ntime, "skill": skill, "hist": hist / hist.sum(axis=1, keepdims=True)}

# cells shown in the scatters, the same for every model
scatter_idx = np.random.default_rng(seed).choice(land.sum(), min(max_scatter_px, land.sum()), replace=False)

def area_ssr(res, vi):
    """Area-weighted mean of the per-cell SSR, as in compare_grid_scores.py."""
    ratio = np.where(res["skill"][vi] > 0, res["spread"][vi] / res["skill"][vi], np.nan)
    ok = np.isfinite(ratio)
    return float((ratio[ok] * w_cells[ok]).sum() / w_cells[ok].sum())

def letter(ax, i):
    ax.text(-0.12, 1.04, f"({chr(ord('a') + i)})", fontsize=11, fontweight="bold",
            transform=ax.transAxes)

def axis_limits(results):
    """Common axis ranges per variable over the models, so the figures compare directly:
    scatter limit (5,) and rank-histogram top (5,)."""
    labels = list(results)
    scatter = [1.05 * max(np.nanmax(np.r_[results[m]["skill"][c][scatter_idx],
                                          results[m]["spread"][c][scatter_idx]]) for m in labels)
               for c in range(5)]
    rank = [1.2 * max(max(results[m]["hist"][c].max(), 2.0 / (models[m][1] + 1)) for m in labels)
            for c in range(5)]
    return scatter, rank

def plot_model(res, m, lims, out_path):
    """Spread-skill scatter (top row) and rank histogram (bottom row) of one model."""
    n = models[m][1]
    uniform = 1.0 / (n + 1)
    plt.rcParams.update({"font.size": 11})
    fig, axs = plt.subplots(2, 5, figsize=(18, 9.5), gridspec_kw={"wspace": 0.38, "hspace": 0.3})
    for c in range(5):
        ax = axs[0, c]
        rmse, sd = res["skill"][c][scatter_idx], res["spread"][c][scatter_idx]
        ok = np.isfinite(rmse) & np.isfinite(sd)
        lim = lims[0][c]
        ax.scatter(rmse[ok], sd[ok], s=4, alpha=0.4, color=var_colors[c], linewidths=0)
        ax.plot([0, lim], [0, lim], color="gray", linewidth=1.5, linestyle="--", zorder=3)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.text(0.04, 0.93, f"SSR: {area_ssr(res, c):.2f}", transform=ax.transAxes, fontsize=9,
                va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray",
                                    alpha=0.8))
        ax.set_title(plot_varnames[c], fontsize=12)
        ax.set_xlabel(f"RMSE [{plot_var_units[c]}]", fontsize=9)
        ax.set_ylabel(f"Standard deviation [{plot_var_units[c]}]", fontsize=9)

        ax = axs[1, c]
        ax.bar(np.arange(n + 1), res["hist"][c], color=var_colors[c], edgecolor="white",
               width=0.8, align="center")
        ax.axhline(uniform, color="black", linewidth=1.2, linestyle="--", label="uniform")
        ax.set_ylim(0, lims[1][c])
        ax.set_xticks([])
        ax.set_xlabel(f"Rank (wet ≥{wet_threshold:g} mm h$^{{-1}}$)" if c == 4 else "Rank", fontsize=9)
        ax.set_ylabel("Frequency", fontsize=9)
        if c == 0:
            ax.legend(fontsize=9)
    for i, ax in enumerate(axs.flat):
        letter(ax, i)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def main():
    results, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        missing = [p for p in member_paths(sample_dir, n) if not os.path.exists(p)]
        if missing:
            print(f"{label}: {len(missing)} member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached results")
            results[label] = cached
        else:
            todo[label] = (sample_dir, n)

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            scored = pool.starmap(score, [(lab, d, n) for lab, (d, n) in todo.items()])
        os.makedirs(cache_dir, exist_ok=True)
        for (label, (sample_dir, n)), res in zip(todo.items(), scored):
            results[label] = res
            np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n), **res)

    os.makedirs(plot_dir, exist_ok=True)
    lims = axis_limits(results)
    for m, res in results.items():
        out = f"{plot_dir}/spread_skill_rank_{m.replace('-', '').lower()}.png"
        plot_model(res, m, lims, out)
        print(f"Saved {out}")

    print("\n=== SSR, area-weighted mean over land ===")
    print(f"{'Model':<10}" + "".join(f"{v:>14}" for v in plot_varnames))
    for m in results:
        print(f"{m:<10}" + "".join(f"{area_ssr(results[m], c):>14.3f}" for c in range(5)))

if __name__ == "__main__":
    main()
