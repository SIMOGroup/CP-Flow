"""Fig. R1 of the response letter: rank histograms of EDM, FM and CP-Flow over the
test year, one row per model and one column per variable. tp uses wet ERA5-Land
hours only (>= 0.1 mm/h); ties are broken at random. Pixel-hours are
area-weighted over land. Histograms are cached per model.

Run from the inference/ folder:
    python plot_rank_histograms.py

Output: plots/rank_histogram.png
"""

import gc
import multiprocessing as mp
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

year_start = 2025
year_end   = 2026
time_chunk = 730
n_workers  = 3       # models scored in parallel; ~10 GB each (one variable at a time)
cache_dir  = "/mnt/data/minhnn3/eval_cache"
truth_dir  = "/mnt/data/minhnn3/truth_data"

wet_threshold = 0.1   # mm/h; tp histogram over wet truth hours only
seed = 0              # random tie-breaking

# label → (sample dir, members)
models = {
    "EDM":     ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":      ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow": ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}

varnames      = ["t2m", "u10", "v10", "d2m", "tp"]
plot_varnames = ["Temperature", "Zonal wind", "Merid. wind", "Dewpoint", "Precipitation"]

# one colour per variable (columns); rows are labelled with the model name
var_colors = ["#e34948", "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"]
text_primary, text_secondary = "#0b0b0b", "#52514e"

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
w_land = w2d[land] / w2d[land].sum()                             # (P,)

def member_paths(sample_dir, n):
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def cache_path(sample_dir, n):
    return (f"{cache_dir}/rank_{sample_dir.strip('/').replace('/', '_')}"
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
    return c["hist"]

def score(label, sample_dir, n):
    """Area-weighted, normalised rank histogram (5, n+1)."""
    rng       = np.random.default_rng(seed)
    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in member_paths(sample_dir, n)]
    hist      = np.zeros((5, n + 1))

    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        print(f"  [{label}] chunk {t0:5d}-{t1:5d}", flush=True)
        for vi, v in enumerate(varnames):
            e = np.stack([ds[v][t0:t1].to_numpy()[:, land] for ds in member_ds])  # (n, clen, P)
            if v == "tp":
                e *= 1000.0
            y   = truth[vi, t0:t1][:, land]                                       # (clen, P)
            sel = ~np.isnan(y)
            if v == "tp":
                sel &= y >= wet_threshold

            below = (e < y[None]).sum(axis=0)
            ties  = (e == y[None]).sum(axis=0)
            rank  = below + (rng.random(below.shape) * (ties + 1)).astype(np.int64)
            w     = np.broadcast_to(w_land, y.shape)
            hist[vi] += np.bincount(rank[sel], weights=w[sel], minlength=n + 1)
            del e, below, ties, rank
        gc.collect()

    for ds in member_ds:
        ds.close()
    print(f"  [{label}] done", flush=True)
    return hist / hist.sum(axis=1, keepdims=True)

def plot_figure(hists, out_path):
    labels = [m for m in models if m in hists]

    plt.rcParams.update({"font.size": 7})
    # y-axis shared within each column, so the models can be compared per variable
    fig, axs = plt.subplots(len(labels), 5, figsize=(7.16, 1.35 * len(labels) + 0.3),
                            sharey="col", squeeze=False)
    for r, m in enumerate(labels):
        n = models[m][1]
        for c in range(5):
            ax = axs[r, c]
            ax.bar(np.arange(n + 1), hists[m][c], width=0.8, color=var_colors[c],
                   linewidth=0, zorder=3)
            ax.axhline(1.0 / (n + 1), color="black", linewidth=0.8, linestyle="--",
                       zorder=4, label="uniform")
            ax.set_xlim(-1, n + 1)
            ax.set_xticks([])
            ax.tick_params(colors=text_secondary, length=2, labelsize=6)
            ax.text(-0.18, 1.06, f"({chr(ord('a') + r * 5 + c)})", transform=ax.transAxes,
                    fontsize=7, fontweight="bold", color=text_primary)
            if r == 0:
                ax.set_title(plot_varnames[c], fontsize=7.5, color=text_primary, pad=8)
            if r == len(labels) - 1:
                xlabel = f"Rank (wet ≥{wet_threshold:g} mm)" if c == 4 else "Rank"
                ax.set_xlabel(xlabel, fontsize=6.5, color=text_primary)
            if c == 0:
                ax.set_ylabel(f"{m}\nFrequency", fontsize=7, color=text_primary)
    # set each column's range after all rows are drawn, so no model's bars are clipped
    for c in range(5):
        top = max(max(hists[m][c].max(), 1.0 / (models[m][1] + 1)) for m in labels)
        axs[0, c].set_ylim(0, 1.12 * top)
    axs[0, 0].legend(loc="upper right", fontsize=6, frameon=True, framealpha=0.9,
                     edgecolor=text_secondary, handlelength=1.8)

    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def main():
    hists, todo = {}, {}
    for label, (sample_dir, n) in models.items():
        missing = [p for p in member_paths(sample_dir, n) if not os.path.exists(p)]
        if missing:
            print(f"{label}: {len(missing)} member file(s) missing in {sample_dir}, skipping")
            continue
        cached = load_cached(sample_dir, n)
        if cached is not None:
            print(f"{label}: using cached histogram")
            hists[label] = cached
        else:
            todo[label] = (sample_dir, n)

    if todo:
        print(f"\nScoring {list(todo)} with {min(n_workers, len(todo))} worker(s) ...")
        with mp.get_context("fork").Pool(min(n_workers, len(todo))) as pool:
            scored = pool.starmap(score, [(lab, d, n) for lab, (d, n) in todo.items()])
        os.makedirs(cache_dir, exist_ok=True)
        for (label, (sample_dir, n)), hist in zip(todo.items(), scored):
            hists[label] = hist
            np.savez(cache_path(sample_dir, n), mtime=newest_mtime(sample_dir, n), hist=hist)

    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_figure(hists, f"{plot_dir}/rank_histogram.png")
    print(f"\nSaved {plot_dir}/rank_histogram.png")

if __name__ == "__main__":
    main()
