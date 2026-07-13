"""Distill ensemble probabilistic showcase: 1×3 coarse | mean | spread.

Run from the inference/ folder:
    python plot_ensemble.py

Output: /plots/ensemble_<YYYY-MM-DD>.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

# config
year_s      = 2025
year_e      = 2026
target_time = "2025-09-28T22:00"
pc          = ccrs.PlateCarree()
extent      = [100.0, 120.1, 4.9, 25.1]
n_ens       = 2

sample_dirs = {
    "truth":   "/mnt/data/minhnn3/truth_data/",
    "coarse":  "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "distill": "/mnt/data/minhnn3/distill_sample_dir/",
}

# discrete precipitation colormap
_tp_bounds = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 35.0, 50.0]
_tp_colors = [
    "#e8f4fd", "#a0c8e8", "#4096cc", "#00a0aa", "#00b450",
    "#ffff00", "#ffc800", "#ff5000", "#ff1500", "#C30000",
]
cmap_tp = ListedColormap(_tp_colors)
cmap_tp.set_under("white")
cmap_tp.set_over("#810000")
norm_tp  = BoundaryNorm(_tp_bounds, ncolors=len(_tp_colors))
tp_ticks = _tp_bounds
tp_tlbls = ["0.1", "0.5", "1", "2", "5", "10", "15", "20", "25", "35", "50"]

# helpers
def _path(key, member=None):
    d = sample_dirs[key]
    return (f"{d}/samples{member}_{year_s}-{year_e}.nc" if member is not None
            else f"{d}/samples_{year_s}-{year_e}.nc")

def load_tp(key, t, member=None):
    ds  = xr.open_dataset(_path(key, member), engine="netcdf4")
    arr = ds["tp"].isel(valid_time=t).to_numpy().astype(np.float32) * 1000.0
    ds.close()
    return arr

def maxval(arr):
    return f"{float(np.nanmax(arr)):.1f}"

def decorate(ax, left_col=False, ocean_bg=True):
    ax.set_extent(extent, crs=pc)
    if ocean_bg:
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#c7e3f4", zorder=0)
    else:
        ax.set_facecolor("white")
    ax.add_feature(cfeature.LAND.with_scale("10m"),      facecolor="white",   zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.55, edgecolor="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"),   linewidth=0.35, edgecolor="#666",
                   linestyle="--", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.18, color="gray",
                      alpha=0.35, linestyle=":", zorder=4)
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = left_col
    gl.bottom_labels = True
    gl.xlocator      = mticker.FixedLocator([105, 110, 115])
    gl.ylocator      = mticker.FixedLocator([5, 10, 15, 20, 25])
    gl.xlabel_style  = {"fontsize": 6}
    gl.ylabel_style  = {"fontsize": 6}
    kw = dict(transform=pc, ha="center", va="center", zorder=7)
    ax.text(115.5, 14.5, "Biển Đông", fontsize=6.5, color="#2166ac",
            fontweight="bold", fontstyle="italic", alpha=0.55, rotation=30, **kw)
    ax.text(112.5, 15.2, "Hoàng Sa",  fontsize=5.5, color="#555555",
            fontstyle="italic", **kw)
    ax.text(114.3,  9.5, "Trường Sa", fontsize=5.5, color="#555555",
            fontstyle="italic", **kw)

def ptp(ax, lon, lat, mm):
    return ax.pcolormesh(lon, lat, np.where(mm >= 0.1, mm, np.nan),
                         norm=norm_tp, cmap=cmap_tp, transform=pc,
                         shading="nearest", zorder=3, rasterized=True)

def tag(ax, ch):
    ax.text(-0.06, 1.01, f"({ch})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")

# load data
print("Finding timestep...")
_ds    = xr.open_dataset(_path("truth"), engine="netcdf4")
lat    = _ds.latitude.to_numpy()
lon    = _ds.longitude.to_numpy()
times  = _ds.valid_time.to_numpy()
t_idx  = int(np.where(times == np.datetime64(target_time))[0][0])
tstamp = pd.Timestamp(times[t_idx]).strftime("%d %b %Y, %H:%M UTC")
_ds.close()
print(f"  t={t_idx}  →  {tstamp}")

print("Loading data...")
truth  = load_tp("truth",  t_idx)   # ERA5-Land (land mask source)
coarse = load_tp("coarse", t_idx)   # ERA5 0.25° — keeps ocean pixels
stack  = np.stack([load_tp("distill", t_idx, r) for r in range(n_ens)])

# mask ensemble predictions to land only; coarse keeps all pixels
ocean = np.isnan(truth)
stack[:, ocean] = np.nan

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    dt_mean   = np.nanmean(stack, axis=0)
    dt_spread = np.nanstd(stack,  axis=0, ddof=0)
dt_spread[ocean] = np.nan

spread_vmax = float(np.nanpercentile(dt_spread[~ocean], 99))

# figure: 1x3 coarse | mean | spread
print("Plotting...")
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})

# Explicit axes positions: small gap (0.018) between (a)–(b), large gap (0.060)
# between (b)–(c) to fit the tp colorbar without overlap.
# [left, bottom, width, height] in figure coordinates.
W, B, H = 0.235, 0.02, 0.95   # axes: bottom=0.02, top=0.97 (matches plot_tp style)
B_cb, H_cb = 0.2, 0.59       # colorbar: bottom=0.09, top=0.88
fig = plt.figure(figsize=(15, 6))
ax_a = fig.add_axes([0.040,           B, W, H], projection=pc)
ax_b = fig.add_axes([0.040+W+0.018,   B, W, H], projection=pc)
ax_c = fig.add_axes([0.040+W+0.018+W+0.050, B, W, H], projection=pc)

# (a) coarse ERA5 — white ocean background so rain over sea is visible
decorate(ax_a, left_col=True, ocean_bg=False)
pcm_tp = ptp(ax_a, lon, lat, coarse)
ax_a.set_title(f"ERA5 0.25° (coarse)  max={maxval(coarse)} mm", fontsize=9, pad=3)
tag(ax_a, "a")

# (b) ensemble mean
decorate(ax_b)
ptp(ax_b, lon, lat, dt_mean)
ax_b.set_title(f"Distill ens. mean  max={maxval(dt_mean)} mm  (N={n_ens})", fontsize=9, pad=3)
tag(ax_b, "b")

# tp colorbar in the large gap between (b) and (c)
cax_tp = fig.add_axes([0.040+W+0.018+W+0.008, B_cb, 0.013, H_cb])
cb_tp  = fig.colorbar(pcm_tp, cax=cax_tp, extend="both", ticks=tp_ticks)
cb_tp.ax.set_yticklabels(tp_tlbls)
cb_tp.ax.tick_params(labelsize=7)
cb_tp.ax.set_title("mm", fontsize=8, pad=4)

# (c) ensemble spread
decorate(ax_c)
pcm_spread = ax_c.pcolormesh(
    lon, lat, np.where(~ocean, dt_spread, np.nan),
    cmap="YlOrRd", vmin=0, vmax=spread_vmax,
    transform=pc, shading="nearest", zorder=3, rasterized=True)
ax_c.set_title(f"Ensemble spread (std)  max={maxval(dt_spread)} mm", fontsize=9, pad=3)
tag(ax_c, "c")

# spread colorbar right of (c)
cax_spread = fig.add_axes([0.040+W+0.018+W+0.050+W+0.008, B_cb, 0.013, H_cb])
cb_spread  = fig.colorbar(pcm_spread, cax=cax_spread, extend="max")
cb_spread.ax.tick_params(labelsize=7)
cb_spread.ax.set_title("mm", fontsize=8, pad=4)

out = f"{plot_dir}/ensemble_{target_time[:10]}.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  → {out}")
