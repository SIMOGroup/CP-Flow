"""Single-timestep 2×3 all-model comparison for precipitation (tp).

Uses NWS-style discrete colormap with BoundaryNorm.
Target timestep: 2025-09-28T22:00 (peak rainfall event).

run from the inference/ folder:
    python plot_tp.py

Output: plots/colorful_tp_<YYYY-MM-DD>.png
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.gridspec import GridSpec

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

# config
year_s      = 2025
year_e      = 2026
target_time = "2025-09-28T22:00"
mae_thr     = 0.1   # wet-MAE threshold (mm)
pc          = ccrs.PlateCarree()
extent      = [100.0, 120.1, 5, 25.1]
ens_sizes   = {"diffusion": 20, "flowmatching": 20, "distill": 20}

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "coarse":       "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "unet":         "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

# NWS precipitation colormap
_tp_bounds = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 35.0, 50.0]
_tp_colors = [
    "#e8f4fd", "#a0c8e8", "#4096cc", "#00a0aa", "#00b450",
    "#ffff00", "#ffc800", "#ff5000", "#ff1500", "#C30000",
]
_cmap_tp = ListedColormap(_tp_colors)
_cmap_tp.set_under("white")
_cmap_tp.set_over("#810000")
_norm_tp  = BoundaryNorm(_tp_bounds, ncolors=len(_tp_colors))
_tp_ticks = _tp_bounds
_tp_tlbls = ["0.1", "0.5", "1", "2", "5", "10", "15", "20", "25", "35", "50"]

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

def load_ens(key, t):
    n     = ens_sizes[key]
    stack = np.stack([load_tp(key, t, r) for r in range(n)])
    return stack.mean(0), stack

def ens_mae(stack, truth):
    """Mean per-member wet-MAE = E[|X - y|] on rainy pixels. For N=1 equals regular wet-MAE."""
    m = ~np.isnan(truth) & (truth >= mae_thr)
    return float(np.mean([np.abs(stack[r][m] - truth[m]).mean()
                          for r in range(stack.shape[0])]))

def maxval(arr):
    return f"{float(np.nanmax(arr)):.1f}"

def decorate(ax, left_col=False, bottom_row=False, ocean_bg=True):
    ax.set_extent(extent, crs=pc)
    if ocean_bg:
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#c7e3f4", zorder=0)
    else:
        ax.set_facecolor("white")
    ax.add_feature(cfeature.LAND.with_scale("10m"),      facecolor="white", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.55, edgecolor="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"),   linewidth=0.35, edgecolor="#666",
                   linestyle="--", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.18, color="gray",
                      alpha=0.35, linestyle=":", zorder=4)
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = left_col
    gl.bottom_labels = bottom_row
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
                         norm=_norm_tp, cmap=_cmap_tp, transform=pc,
                         shading="nearest", zorder=3, rasterized=True)

def tag(ax, ch):
    ax.text(-0.06, 1.01, f"({ch})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")

# load data
print(f"Precipitation snapshot  |  target: {target_time}")
_ds    = xr.open_dataset(_path("truth"), engine="netcdf4")
lat    = _ds.latitude.to_numpy()
lon    = _ds.longitude.to_numpy()
times  = _ds.valid_time.to_numpy()
t_idx  = int(np.where(times == np.datetime64(target_time))[0][0])
tstamp = pd.Timestamp(times[t_idx]).strftime("%d %b %Y, %H:%M UTC")
_ds.close()
print(f"  t={t_idx}  →  {tstamp}")

print("Loading snapshots...")
truth  = load_tp("truth",  t_idx)
coarse = load_tp("coarse", t_idx)
unet   = load_tp("unet",   t_idx)
d_mean,  d_stack  = load_ens("diffusion",    t_idx)
fm_mean, fm_stack = load_ens("flowmatching", t_idx)
dt_mean, dt_stack = load_ens("distill",      t_idx)

# coarse keeps all pixels (including ocean)
ocean = np.isnan(truth)
for a in [unet, d_mean, fm_mean, dt_mean]:
    a[ocean] = np.nan
d_stack[:,  ocean] = np.nan
fm_stack[:, ocean] = np.nan
dt_stack[:, ocean] = np.nan

# plot
print("Plotting...")
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})

panels = [
    (coarse,  f"ERA5 0.25° (coarse)  max={maxval(coarse)} mm", False),
    (truth,   f"ERA5-Land (truth)  max={maxval(truth)} mm",    True),
    (unet,    f"UNet  wet-MAE={ens_mae(unet[np.newaxis], truth):.3f} mm",     True),
    (d_mean,  f"Diffusion mean  wet-MAE={ens_mae(d_stack, truth):.3f} mm",    True),
    (fm_mean, f"Flow Matching mean  wet-MAE={ens_mae(fm_stack, truth):.3f} mm", True),
    (dt_mean, f"Distill mean  wet-MAE={ens_mae(dt_stack, truth):.3f} mm",     True),
]

fig = plt.figure(figsize=(15, 10))
gs  = GridSpec(2, 3, figure=fig,
               left=0.04, right=0.87, top=0.97, bottom=0.02,
               wspace=0.10, hspace=-0.15)

first_pcm = None
for i, (data, title, ocean_bg) in enumerate(panels):
    r, c  = divmod(i, 3)
    ax    = fig.add_subplot(gs[r, c], projection=pc)
    decorate(ax, left_col=(c == 0), bottom_row=(r == 1), ocean_bg=ocean_bg)
    pcm   = ptp(ax, lon, lat, data)
    ax.set_title(title, fontsize=9, pad=3)
    tag(ax, chr(ord("a") + i))
    if first_pcm is None:
        first_pcm = pcm

cax = fig.add_axes([0.895, 0.09, 0.016, 0.81])
cb  = fig.colorbar(first_pcm, cax=cax, extend="both", ticks=_tp_ticks)
cb.ax.set_yticklabels(_tp_tlbls)
cb.ax.tick_params(labelsize=7)
cb.ax.set_title("mm", fontsize=8, pad=4)

out = f"{plot_dir}/colorful_tp_{target_time[:10]}.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  → {out}")
