"""QQ plot: tail-event comparison across models, precipitation only.
Upper-tail-only quantiles, since flood-relevant extremes are the concern:
    90, 95, 97, 99, 99.5, 99.9 %
    
Run from the inference/ folder:
    python plot_qq.py

Output: plots/qq_plot_tp_tail.png
"""

import gc
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

year_start = 2025
year_end   = 2026

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "unet":         "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

style = {
    "unet":         dict(color="#9467bd", lw=1, ls="-", marker="o", ms=4, label="UNet"),
    "diffusion":    dict(color="#e15759", lw=1, ls="-", marker="o", ms=4, label="Diffusion"),
    "flowmatching": dict(color="#4e79a7", lw=1, ls="-", marker="o", ms=4, label="Flow Matching"),
    "distill":      dict(color="#76b7b2", lw=1, ls="-", marker="o", ms=4, label="Distill"),
}

# Probabilistic models (pooled across members). U-Net is deterministic (1 member).
n_ens               = 20
prob_models         = ["diffusion", "flowmatching", "distill"]
det_models          = ["unet"]
time_chunk          = 500
max_pool_per_member = 200_000   # land-pixel values per ensemble member

# Upper-tail-only quantiles -- flood-relevant extremes.
q_levels         = np.array([90, 95, 97, 99, 99.5, 99.9]) / 100.0
wet_threshold_mm = 0.1   # consistent with rank-histogram wet convention

# land mask
print("Deriving land mask...")
truth_file = f"{sample_dirs['truth']}/samples_{year_start}-{year_end}.nc"
_ds        = xr.open_dataset(truth_file, engine="netcdf4")
land_mask  = ~np.isnan(_ds["t2m"][0].values)
_ds.close()


# helpers
def collect_tp_values(file_path):
    """Return a single flat float32 array of tp land-pixel values (mm)."""
    ds    = xr.open_dataset(file_path, engine="netcdf4")
    ntime = ds["tp"].shape[0]
    buf   = []
    for t0 in range(0, ntime, time_chunk):
        t1    = min(t0 + time_chunk, ntime)
        chunk = ds["tp"][t0:t1].values[:, land_mask].ravel().astype(np.float32)
        chunk = chunk * 1000.0   # m -> mm
        buf.append(chunk)
        gc.collect()
    ds.close()
    return np.concatenate(buf)


def subsample(arr, n, rng):
    if len(arr) <= n:
        return arr
    return rng.choice(arr, n, replace=False)


def to_quantiles(vals):
    """Upper-tail quantiles, wet pixels only."""
    v = vals[vals >= wet_threshold_mm]
    if len(v) == 0:
        return np.full(len(q_levels), np.nan)
    return np.percentile(v, q_levels * 100)


def process_deterministic(file_path):
    vals = collect_tp_values(file_path)
    q    = to_quantiles(vals)
    del vals
    gc.collect()
    return q


def process_probabilistic(dir_path, rng):
    """Pool tp values across all 20 ensemble members, then quantile."""
    pool = []
    for r in range(n_ens):
        fpath = f"{dir_path}/samples{r}_{year_start}-{year_end}.nc"
        if not os.path.exists(fpath):
            continue
        print(f"  member {r + 1}/{n_ens}", flush=True)
        vals = collect_tp_values(fpath)
        pool.append(subsample(vals, max_pool_per_member, rng))
        del vals
        gc.collect()
    if not pool:
        return None
    q = to_quantiles(np.concatenate(pool))
    del pool
    gc.collect()
    return q


# truth
print("Processing truth...")
truth_vals = collect_tp_values(truth_file)
truth_q    = to_quantiles(truth_vals)
n_wet_truth = int((truth_vals >= wet_threshold_mm).sum())
print(f"  wet-pixel count (truth): {n_wet_truth:,}")
del truth_vals
gc.collect()

# models
quantiles = {}
rng = np.random.default_rng(0)

for key in det_models:
    fpath = f"{sample_dirs[key]}/samples_{year_start}-{year_end}.nc"
    if os.path.exists(fpath):
        print(f"Processing {key}...")
        quantiles[key] = process_deterministic(fpath)
    else:
        print(f"{key} file not found, skipping.")

for key in prob_models:
    print(f"Processing {key}...")
    q = process_probabilistic(sample_dirs[key], rng)
    if q is not None:
        quantiles[key] = q
    else:
        print(f"{key} members not found, skipping.")

draw_order = [k for k in ("unet", "diffusion", "flowmatching", "distill") if k in quantiles]

# legend
legend_handles = [plt.Line2D([0], [0], color="black", lw=1.0, ls="--", label="1:1")]
legend_handles += [
    plt.Line2D([0], [0], color=style[k]["color"], lw=style[k]["lw"],
               ls=style[k]["ls"], marker=style[k]["marker"], ms=style[k]["ms"],
               label=style[k]["label"])
    for k in draw_order
]

# single panel
plt.rcParams.update({"font.size": 10})
fig, ax = plt.subplots(figsize=(5, 4.5))

ax.plot(truth_q, truth_q, color="gray", lw=1.0, ls="--", zorder=6)
for key in draw_order:
    ax.plot(truth_q, quantiles[key], **style[key])

# Label each quantile point with its percentile, placed above the 1:1 line.
# Last point (99.9) is offset below-left to avoid clipping at the top border.
q_labels  = [f"{p:g}" for p in q_levels * 100]
q_offsets = [(0, 8)] * (len(q_labels) - 1) + [(-12, 0)]
for x, y, lab, off in zip(truth_q, truth_q, q_labels, q_offsets):
    ax.annotate(lab, xy=(x, y), xytext=off, textcoords="offset points",
                ha="center", fontsize=6, color="dimgray")

ax.set_title(f"Precip. tail quantiles (wet $\\geq${wet_threshold_mm} mm)", fontsize=10)
ax.set_xlabel("ERA5-Land [mm]", fontsize=9)
ax.set_ylabel("Model [mm]", fontsize=9)
ax.grid(True, alpha=0.25, ls=":")
ax.tick_params(labelsize=8)
ax.legend(handles=legend_handles, fontsize=8, loc="upper left",
          frameon=True, framealpha=0.85, edgecolor="gray")

out = f"{plot_dir}/qq_plot_tp_tail.png"
fig.savefig(out, bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"\nSaved: {out}")