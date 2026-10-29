"""Fig. 1 and Section IV-D: one-point correlation maps of every model minus those of
ERA5-Land, for 2-m temperature and 10-m wind speed.

For a reference land pixel, the map is the correlation over the test year between
the pixel's hourly series and that of every other pixel; ensembles average their
members' maps. Temperature is correlated after removing each pixel's (month,
hour-of-day) mean. Prints the area-weighted mean |Δρ| and Δρ over land.

Run from the inference/ folder:
    python plot_bias_correlation.py

Output: printed tables, plots/bias_correlation_<var>_lat<lat>_lon<lon>.png
"""

import gc
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.ticker as mticker

year_start = 2025
year_end   = 2026
time_chunk = 730

# variable → reference pixel (lat, lon)
runs = {"t2m": (16.0, 107.3),     # central Annamite range
        "wind": (12.0, 108.4)}    # southern highlands
anomaly_vars = ("t2m",)

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "Bilinear ERA5":      ("/mnt/data/minhnn3/linearinterpolation_sample_dir", 1),
    "ERA5-Land (target)": ("/mnt/data/minhnn3/truth_data", 1),
    "U-Net":              ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":                ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":                 ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow":            ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}
truth_label = "ERA5-Land (target)"

tag      = f"{year_start}-{year_end}"
pc       = ccrs.PlateCarree()
extent   = [100.0, 120.1, 5, 25.1]
plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots")

# grid, land mask, weights and (month, hour) groups
truth_ds  = xr.open_dataset(f"{models[truth_label][0]}/samples_{tag}.nc", engine="netcdf4")
lat       = truth_ds.latitude.to_numpy()
lon       = truth_ds.longitude.to_numpy()
land      = ~np.isnan(truth_ds["t2m"][0].to_numpy())
times     = pd.DatetimeIndex(truth_ds.valid_time.to_numpy())
truth_ds.close()
ntime, nlat, nlon = len(times), lat.size, lon.size
area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))
group_id     = ((times.month - 1) * 24 + times.hour).to_numpy()
group_cnt    = np.bincount(group_id, minlength=12 * 24)

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def load_field(ds, var, t0, t1):
    """(clen, H, W) float64; 'wind' is sqrt(u10^2 + v10^2)."""
    if var == "wind":
        u = ds["u10"][t0:t1].to_numpy().astype(np.float64)
        v = ds["v10"][t0:t1].to_numpy().astype(np.float64)
        return np.sqrt(u * u + v * v)
    return ds[var][t0:t1].to_numpy().astype(np.float64)

def climatology(ds, var):
    """Per-pixel mean for every (month, hour-of-day) group, (288, H, W)."""
    clim = np.zeros((12 * 24, nlat, nlon))
    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        x, g = load_field(ds, var, t0, t1), group_id[t0:t1]
        for gid in np.unique(g):
            clim[gid] += x[g == gid].sum(axis=0)
    return clim / np.maximum(group_cnt, 1)[:, None, None]

def corr_map(path, var, i0, j0):
    """One-pass correlation of the reference pixel's series with every pixel, (H, W)."""
    ds   = xr.open_dataset(path, engine="netcdf4")
    clim = climatology(ds, var) if var in anomaly_vars else None
    Sx, Sxx, Sxy = np.zeros((nlat, nlon)), np.zeros((nlat, nlon)), np.zeros((nlat, nlon))
    Sr = Srr = 0.0
    for t0 in range(0, ntime, time_chunk):
        t1 = min(t0 + time_chunk, ntime)
        x  = load_field(ds, var, t0, t1)
        if clim is not None:
            x -= clim[group_id[t0:t1]]
        r = x[:, i0, j0]
        Sx  += x.sum(axis=0)
        Sxx += (x * x).sum(axis=0)
        Sxy += (x * r[:, None, None]).sum(axis=0)
        Sr  += r.sum()
        Srr += (r * r).sum()
        del x
        gc.collect()
    ds.close()
    num = ntime * Sxy - Sx * Sr
    den = np.sqrt((ntime * Sxx - Sx * Sx) * (ntime * Srr - Sr * Sr))
    return np.where(land & (den > 0), num / np.where(den > 0, den, 1.0), np.nan)

def wavg(x2d):
    """Area-weighted mean over land (NaN = ocean)."""
    return np.nansum(x2d * area_weights) / np.nansum(np.where(np.isnan(x2d), 0.0, area_weights))

def decorate(ax, left_col):
    ax.set_extent(extent, crs=pc)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#c7e3f4", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="white", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.55, edgecolor="#333", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.35, edgecolor="#666",
                   linestyle="--", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.18, color="gray", alpha=0.35,
                      linestyle=":", zorder=4)
    gl.top_labels = gl.right_labels = False
    gl.left_labels   = left_col
    gl.xlocator      = mticker.FixedLocator([105, 110, 115])
    gl.ylocator      = mticker.FixedLocator([5, 10, 15, 20, 25])
    gl.xlabel_style  = gl.ylabel_style = {"fontsize": 6}
    kw = dict(transform=pc, ha="center", va="center", zorder=7)
    ax.text(115.5, 14.5, "Biển Đông", fontsize=6.5, color="#2166ac", fontweight="bold",
            fontstyle="italic", alpha=0.55, rotation=30, **kw)
    ax.text(112.5, 15.2, "Hoàng Sa", fontsize=5.5, color="#555555", fontstyle="italic", **kw)
    ax.text(114.3, 9.5, "Trường Sa", fontsize=5.5, color="#555555", fontstyle="italic", **kw)

def plot(bias_maps, i0, j0, out_path):
    """One row of panels, one per model, with a shared colour bar."""
    finite = np.concatenate([b[np.isfinite(b)] for b in bias_maps.values()])
    vmax   = float(np.percentile(np.abs(finite), 98)) or 0.5
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
    fig, axs = plt.subplots(1, len(bias_maps), figsize=(22, 4.5), subplot_kw={"projection": pc})
    fig.subplots_adjust(wspace=0.08)
    for c, (label, b) in enumerate(bias_maps.items()):
        ax = axs[c]
        decorate(ax, left_col=(c == 0))
        im = ax.pcolormesh(lon, lat, b, vmin=-vmax, vmax=vmax, cmap="RdBu_r", transform=pc,
                           shading="nearest", zorder=3, rasterized=True)
        ax.plot(lon[j0], lat[i0], marker="o", color="#00e600", markersize=4,
                markeredgecolor="black", markeredgewidth=0.5, transform=pc, zorder=8)
        ax.set_title(label, fontsize=9, pad=3)
        ax.text(-0.06, 1.01, f"({chr(ord('a') + c)})", transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")
    axs[0].annotate(f"({lat[i0]:.1f}, {lon[j0]:.1f})", xy=(lon[j0], lat[i0]), xytext=(4, 4),
                    textcoords="offset points", transform=pc, fontsize=6, zorder=9)
    # colour bar next to the last map (positions are final after the first draw)
    fig.canvas.draw()
    p   = axs[-1].get_position()
    cax = fig.add_axes([p.x1 + 0.006, p.y0 + 0.01 * p.height, 0.008, 0.98 * p.height])
    fig.colorbar(im, cax=cax, extend="both").ax.tick_params(labelsize=7)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def main():
    os.makedirs(plot_dir, exist_ok=True)
    for var, (ref_lat, ref_lon) in runs.items():
        i0 = int(np.argmin(np.abs(lat - ref_lat)))
        j0 = int(np.argmin(np.abs(lon - ref_lon)))
        print(f"\n{var}: reference pixel ({lat[i0]:.1f}, {lon[j0]:.1f}), "
              f"anomalies: {var in anomaly_vars}", flush=True)

        corr = {}
        for label, (sample_dir, n) in models.items():
            print(f"  {label} ...", flush=True)
            corr[label] = np.mean([corr_map(p, var, i0, j0) for p in member_paths(sample_dir, n)],
                                  axis=0)
        bias = {label: c - corr[truth_label] for label, c in corr.items()}

        print(f"\n=== {var}: Δρ = model - ERA5-Land, area-weighted over land ===")
        print(f"{'Model':<20}{'mean |Δρ|':>12}{'mean Δρ':>12}")
        for label, b in bias.items():
            print(f"{label:<20}{wavg(np.abs(b)):>12.4f}{wavg(b):>12.4f}")

        out = f"{plot_dir}/bias_correlation_{var}_lat{lat[i0]:.1f}_lon{lon[j0]:.1f}.png"
        plot(bias, i0, j0, out)
        print(f"  saved {out}")

if __name__ == "__main__":
    main()
