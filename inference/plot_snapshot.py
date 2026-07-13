"""Single-timestep 2×3 all-model comparison (non-precip variables).

Set `varname` to choose which variable to plot.
For precipitation (tp), use plot_tp.py instead.

Best timesteps for visualization per variable:
    t2m : 2025-01-26T07:00
    d2m : 2025-02-08T22:00
    u10 : 2025-10-05T03:00
    v10 : 2025-10-05T10:00
    tp  : 2025-09-28T22:00

Run from the inference/ folder:
    python plot_snapshot.py

Output: plots/snapshot_<varname>_<YYYY-MM-DD>.png
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

# user config
varname = "t2m"   # "t2m" | "d2m" | "u10" | "v10" | "tp"

# per-variable config
var_cfg = {
    "t2m": {
        "target_time": "2025-01-26T07:00",
        "scale":       1.0,
        "cbar_label":  "K",
        "cmap": "coolwarm",
        "symmetric":   False,
    },
    "d2m": {
        "target_time": "2025-02-08T22:00",
        "scale":       1.0,
        "cbar_label":  "K",
        "cmap": "coolwarm",
        "symmetric":   False,
    },
    "u10": {
        "target_time": "2025-10-05T03:00",
        "scale":       1.0,
        "cbar_label":  "m/s",
        "cmap": "bwr",
        "symmetric":   True,
    },
    "v10": {
        "target_time": "2025-10-05T10:00",
        "scale":       1.0,
        "cbar_label":  "m/s",
        "cmap": "bwr",
        "symmetric":   True,
        "vmin_zero":   False,
    },
    "tp": {
        "target_time": "2025-09-28T22:00",
        "scale":       1000.0,   # m → mm
        "cbar_label":  "mm",
        "cmap": "Blues",
        "symmetric":   False,
        "vmin_zero":   True,     # precipitation is non-negative; fix vmin=0
        "mae_thr":     0.1,      # wet-MAE: only score rainy pixels (≥ 0.1 mm)
    },
}
cfg         = var_cfg[varname]
target_time = cfg["target_time"]

# fixed config
year_s    = 2025
year_e    = 2026
pc        = ccrs.PlateCarree()
extent    = [100.0, 120.1, 5, 25.1]
ens_sizes = {"diffusion": 20, "flowmatching": 20, "distill": 20}

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "coarse":       "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "unet":         "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

# helpers
def _path(key, member=None):
    d = sample_dirs[key]
    return (f"{d}/samples{member}_{year_s}-{year_e}.nc" if member is not None
            else f"{d}/samples_{year_s}-{year_e}.nc")

def load_var(key, t, member=None):
    ds  = xr.open_dataset(_path(key, member), engine="netcdf4")
    arr = ds[varname].isel(valid_time=t).to_numpy().astype(np.float32) * cfg["scale"]
    ds.close()
    return arr

def load_ens(key, t):
    n     = ens_sizes[key]
    stack = np.stack([load_var(key, t, r) for r in range(n)])
    return stack.mean(0), stack

def ens_mae(stack, truth):
    """Mean per-member MAE = E[|X - y|], first term of CRPS. For N=1 equals regular MAE."""
    thr = cfg.get("mae_thr")
    m   = ~np.isnan(truth)
    if thr is not None:
        m &= (truth >= thr)
    return float(np.mean([np.abs(stack[r][m] - truth[m]).mean()
                          for r in range(stack.shape[0])]))

def decorate(ax, left_col=False, bottom_row=False, ocean_bg=True):
    ax.set_extent(extent, crs=pc)
    if ocean_bg:
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#c7e3f4", zorder=0)
    else:
        ax.set_facecolor("white")
    ax.add_feature(cfeature.LAND.with_scale("10m"),     facecolor="white",   zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"),linewidth=0.55, edgecolor="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"),  linewidth=0.35, edgecolor="#666",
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

def plot_field(ax, lon, lat, data):
    return ax.pcolormesh(lon, lat, data,
                         vmin=cfg["vmin"], vmax=cfg["vmax"], cmap=cfg["cmap"],
                         transform=pc, shading="nearest", zorder=3, rasterized=True)

def tag(ax, ch):
    ax.text(-0.06, 1.01, f"({ch})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")

# load data
print(f"Variable: {varname}  |  target: {target_time}")
_ds    = xr.open_dataset(_path("truth"), engine="netcdf4")
lat    = _ds.latitude.to_numpy()
lon    = _ds.longitude.to_numpy()
times  = _ds.valid_time.to_numpy()
t_idx  = int(np.where(times == np.datetime64(target_time))[0][0])
tstamp = pd.Timestamp(times[t_idx]).strftime("%d %b %Y, %H:%M UTC")
_ds.close()
print(f"  t={t_idx}  →  {tstamp}")

print("Loading snapshots...")
truth  = load_var("truth",  t_idx)

# auto vmin/vmax from truth land pixels (2nd–98th percentile)
land_vals = truth[~np.isnan(truth)]
vmin = 0.0 if cfg.get("vmin_zero", False) else float(np.percentile(land_vals, 2))
vmax = float(np.percentile(land_vals, 98))
if cfg["symmetric"]:
    lim  = max(abs(vmin), abs(vmax))
    vmin, vmax = -lim, lim
cfg["vmin"], cfg["vmax"] = vmin, vmax
print(f"  auto vmin/vmax: {vmin:.2f} – {vmax:.2f} {cfg['cbar_label']}")

coarse = load_var("coarse", t_idx)
unet   = load_var("unet",   t_idx)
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

unit     = cfg["cbar_label"]
mae_lbl  = "wet-MAE" if cfg.get("mae_thr") is not None else "MAE"

# plot
print("Plotting...")
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})

panels = [
    (coarse,  f"ERA5 0.25° (coarse)", False),
    (truth,   f"ERA5-Land (truth)",   True),
    (unet,    f"UNet  {mae_lbl}={ens_mae(unet[np.newaxis],  truth):.3f} {unit}", True),
    (d_mean,  f"Diffusion mean  {mae_lbl}={ens_mae(d_stack,  truth):.3f} {unit}", True),
    (fm_mean, f"Flow Matching mean  {mae_lbl}={ens_mae(fm_stack, truth):.3f} {unit}", True),
    (dt_mean, f"Distill mean  {mae_lbl}={ens_mae(dt_stack,  truth):.3f} {unit}", True),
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
    pcm   = plot_field(ax, lon, lat, data)
    ax.set_title(title, fontsize=9, pad=3)
    tag(ax, chr(ord("a") + i))
    if first_pcm is None:
        first_pcm = pcm

cax = fig.add_axes([0.895, 0.09, 0.016, 0.81])
cb  = fig.colorbar(first_pcm, cax=cax, extend="both")
cb.ax.tick_params(labelsize=7)
cb.ax.set_title(cfg["cbar_label"], fontsize=8, pad=4)

out = f"{plot_dir}/snapshot_{varname}_{target_time[:10]}.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  → {out}")
