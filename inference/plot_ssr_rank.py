"""Spread-skill scatter and rank histograms for a single ensemble model.

Change `plot_model` to switch between models.

run from the inference/ folder:
    python plot_ssr_rank.py

Output: plots/spread_skill_rank_<model>.png
"""

import gc
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

# select model to plot
plot_model = "distill"   # "diffusion" | "flowmatching" | "distill"

year_start = 2025
year_end   = 2026

ensemble_sizes = {
    "diffusion":    30,
    "flowmatching": 30,
    "distill":      30,
}

varnames        = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames   = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precip."]
plot_var_units  = ["K", "m/s", "m/s", "K", "mm"]

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

ens_models   = ("diffusion", "flowmatching", "distill")
model_labels = {"diffusion": "Diffusion", "flowmatching": "Flow Matching", "distill": "Distill"}

# one color per variable (Tableau-10, colorblind-friendly)
var_colors = ["#e15759", "#4e79a7", "#76b7b2", "#f28e2b", "#59a14f"]

max_scatter_px = 3000       # subsample for readability

print("Loading truth...")
truth_ds = xr.open_dataset(
    f"{sample_dirs['truth']}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth = np.stack([truth_ds[v].to_numpy() for v in varnames])
truth[4] *= 1000.0
lat = truth_ds.latitude
lon = truth_ds.longitude
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]

area_weights = np.cos(np.deg2rad(lat.to_numpy()))[:, None] * np.ones((1, nlon))

def wavg(arr2d):
    """Area-weighted mean over land pixels (NaN = ocean)."""
    return (np.nansum(arr2d * area_weights) /
            np.nansum(np.where(np.isnan(arr2d), 0.0, area_weights)))

time_chunk = 730

spread_map = {}
skill_map  = {}
rank_hist  = {}

for key in (plot_model,):
    n_ens = ensemble_sizes[key]
    label = model_labels[key]

    # only open files that actually exist
    paths = [f"{sample_dirs[key]}/samples{r}_{year_start}-{year_end}.nc"
             for r in range(n_ens)]
    paths = [p for p in paths if os.path.exists(p)]
    n_loaded = len(paths)
    print(f"\nComputing spread/skill/rank - {label} ({n_loaded}/{n_ens} members)...")

    if n_loaded == 0:
        print(f"  No files found at {sample_dirs[key]} — skipping.")
        spread_map[label] = np.full((5, nlat, nlon), np.nan)
        skill_map[label]  = np.full((5, nlat, nlon), np.nan)
        rank_hist[label]  = np.zeros((5, n_ens + 1))
        continue

    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in paths]

    spread_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    sq_err_acc = np.zeros((5, nlat, nlon), dtype=np.float64)
    land_cnt   = np.zeros((5, nlat, nlon), dtype=np.float64)
    rank_cnt   = np.zeros((5, n_ens + 1),  dtype=np.int64)

    for t0 in range(0, ntime, time_chunk):
        t1   = min(t0 + time_chunk, ntime)
        clen = t1 - t0
        print(f"  chunk {t0}-{t1}...")

        ens_c = np.zeros((5, n_loaded, clen, nlat, nlon), dtype=np.float32)
        for r, ds in enumerate(member_ds):
            for i, v in enumerate(varnames):
                ens_c[i, r] = ds[v][t0:t1].to_numpy()
            ens_c[4, r] *= 1000.0

        truth_c    = truth[:, t0:t1]
        ens_mean_c = np.nanmean(ens_c, axis=1)                              # (5, clen, H, W)
        spread_acc += np.nansum(np.nanstd(ens_c, axis=1, ddof=0), axis=1) # (5, H, W)

        for v in range(5):
            mask_v = ~np.isnan(truth_c[v])
            sq_err_acc[v] += np.where(
                mask_v, (ens_mean_c[v] - truth_c[v]) ** 2, 0.0).sum(axis=0)
            land_cnt[v]   += mask_v.sum(axis=0).astype(np.float64)

            # tp: rank histogram on wet pixels only (dry hours dominate rank-0 bin)
            if v == 4:
                land_v = (~np.isnan(truth_c[v])) & (truth_c[v] >= 0.1)
            else:
                land_v = ~np.isnan(truth_c[v])
            ranks  = (ens_c[v] < truth_c[v][np.newaxis]).sum(axis=0)[land_v].ravel()
            counts, _ = np.histogram(ranks, bins=np.arange(n_ens + 2) - 0.5)
            rank_cnt[v] += counts

        del ens_c, ens_mean_c
        gc.collect()

    for ds in member_ds:
        ds.close()

    spread_map[label] = spread_acc / ntime
    skill_map[label]  = np.sqrt(
        np.where(land_cnt > 0, sq_err_acc / land_cnt.clip(min=1), np.nan))

    hists = np.zeros((5, n_ens + 1))
    for v in range(5):
        total = rank_cnt[v].sum()
        hists[v] = rank_cnt[v] / total if total > 0 else rank_cnt[v].astype(float)
    rank_hist[label] = hists

    del spread_acc, sq_err_acc, land_cnt, rank_cnt
    gc.collect()
    print(f"  Done {label}.")

rng_sub = np.random.default_rng(0)

label  = model_labels[plot_model]
n_ens  = ensemble_sizes[plot_model]
n_bins = n_ens + 1
uniform = 1.0 / n_bins

# precompute per-variable SSR maps once and reused in scatter legend and console summary
ssr_maps = [np.where(skill_map[label][v] > 0,
                     spread_map[label][v] / skill_map[label][v], np.nan)
            for v in range(5)]

plt.rcParams.update({'font.size': 11})
fig, axs = plt.subplots(2, 5, figsize=(18, 8),
                        gridspec_kw={'wspace': 0.38, 'hspace': 0.45})
for col in range(5):
    color = var_colors[col]

    # row 0: spread-skill scatter
    ax   = axs[0, col]
    rmse = skill_map[label][col].ravel()
    sd   = spread_map[label][col].ravel()
    valid = ~(np.isnan(rmse) | np.isnan(sd))
    rmse, sd = rmse[valid], sd[valid]

    if len(rmse) == 0:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", fontsize=10, color="gray")
        ax.set_title(plot_varnames[col], fontsize=12)
    else:
        if len(rmse) > max_scatter_px:
            idx  = rng_sub.choice(len(rmse), max_scatter_px, replace=False)
            rmse, sd = rmse[idx], sd[idx]

        mean_ratio = wavg(ssr_maps[col])
        lim = max(rmse.max(), sd.max()) * 1.05

        ax.scatter(rmse, sd, s=4, alpha=0.4, color=color, linewidths=0)
        ax.plot([0, lim], [0, lim], color="gray", linewidth=1.5, linestyle="--", zorder=3)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.text(0.04, 0.93, f"SSR: {mean_ratio:.2f}", transform=ax.transAxes,
                fontsize=9, va='top', bbox=dict(boxstyle='round,pad=0.3',
                facecolor='white', edgecolor='gray', alpha=0.8))
        ax.set_title(plot_varnames[col], fontsize=12)
        ax.set_xlabel(f"RMSE [{plot_var_units[col]}]", fontsize=9)
        ax.set_ylabel(f"Standard Deviation [{plot_var_units[col]}]", fontsize=9)

    # row 1: rank histogram
    ax     = axs[1, col]
    x_bins = np.arange(n_bins)
    ax.bar(x_bins, rank_hist[label][col], color=color,
           edgecolor='white', width=0.8, align='center')
    ax.axhline(uniform, color='black', linewidth=1.2, linestyle='--',
               label='uniform')
    ax.set_ylim(0, max(rank_hist[label][col].max() * 1.2, uniform * 2))
    ax.set_xticks([])
    xlabel = "Rank (wet ≥0.1 mm)" if col == 4 else "Rank"
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Frequency", fontsize=9)
    if col == 0:
        ax.legend(fontsize=9)

for idx, ax in enumerate(axs.flatten()):
    ax.text(-0.12, 1.04, f"({chr(ord('a') + idx)})", fontsize=11,
            fontweight='bold', transform=ax.transAxes)

out_name = f"spread_skill_rank_{plot_model}.png"
plt.savefig(f"{plot_dir}/{out_name}", bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"Saved: {plot_dir}/{out_name}")

# console summary
print(f"\n SSR (area-weighted) - {label}")
header = f"{'Model':<14}" + "".join(f"{v:>14}" for v in plot_varnames)
print(header)
print("-" * (14 + 14 * 5))
ratios = [wavg(ssr_maps[v]) for v in range(5)]
print(f"{label:<14}" + "".join(f"{r:14.3f}" for r in ratios))
