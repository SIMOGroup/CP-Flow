"""Study-area figure for the Datasets section, drawn at its printed size (7.3 in wide).

  (a) ERA5-Land 0.1° orography (the static input) as hypsometric tints with a soft
      hillshade, the Red and Mekong rivers, the regions named in the text and the ISD
      stations used for evaluation (same 25 km rule as compare_stations.py)
  (b) month with the most ERA5-Land precipitation
  (c) share of annual ERA5-Land precipitation falling in May-Oct, the wet season of the
      evaluation

Climatology over the training years 2016-2023. Coastlines and borders are Natural Earth
1:10m, as in the other maps. The printed numbers check the rainy-season statements of the
text for the north, the central coast and the south.

Run from the repository root:
    python data/plot_study_area.py

Output: figures/study_area.pdf/.png, printed numbers for the text,
        figures/study_area_precip_2016-2023.npz (cache)
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import xarray as xr
import zarr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, LightSource, LinearSegmentedColormap, ListedColormap, to_rgb
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.feature_artist import FeatureArtist
from paths import TARGET_DIR, ISD_DIR, FIGURE_DIR

target_dir  = TARGET_DIR
isd_file    = os.path.join(ISD_DIR, "vietnam_2025.parquet")
out_dir     = FIGURE_DIR
clim_years  = list(range(2016, 2024))     # training period
max_snap_km = 25.0
wet_months  = [5, 6, 7, 8, 9, 10]
cache       = os.path.join(out_dir, f"study_area_precip_{clim_years[0]}-{clim_years[-1]}.npz")
os.makedirs(out_dir, exist_ok=True)

# regions for the printed rainy-season check (lat0, lat1, lon0, lon1), land cells only
regions = {"North":         (20.0, 23.5, 102.5, 108.0),
           "Central coast": (12.0, 17.0, 107.5, 109.5),
           "South":         (8.5, 11.5, 104.5, 107.5)}

# grid, orography and land cells
st   = xr.open_dataset(f"{target_dir}/land_static.nc")
lat, lon = st.latitude.values, st.longitude.values
elev = st["z"].squeeze().values / 9.80665
st.close()
tgt  = xr.open_zarr(f"{target_dir}/vn_target_{clim_years[0]}_de.zarr")
assert np.allclose(tgt.latitude.values, lat) and np.allclose(tgt.longitude.values, lon)
land = ~np.isnan(tgt["t2m"].isel(valid_time=0).values)
tgt.close()
elev_land = np.where(land, np.clip(elev, 0, None), np.nan)

# ISD stations within max_snap_km of a land cell
isd = pd.read_parquet(isd_file)
isd["time"] = pd.to_datetime(isd["time"])
isd = isd[isd["time"].dt.year == 2025]
stations = isd[["station_id", "lat", "lon"]].drop_duplicates().reset_index(drop=True)
land_ii, land_jj = np.nonzero(land)

def snap_km(la, lo):
    dy = (lat[land_ii] - la) * 111.32
    dx = (lon[land_jj] - lo) * 111.32 * np.cos(np.deg2rad(la))
    return float(np.hypot(dx, dy).min())

stations["snap_km"] = [snap_km(a, b) for a, b in zip(stations["lat"], stations["lon"])]
stations = stations[stations["snap_km"] <= max_snap_km].reset_index(drop=True)

def monthly_precip():
    """Total precipitation (mm) and number of hours per calendar month over clim_years."""
    month_sum   = np.zeros((12,) + land.shape)
    month_hours = np.zeros(12)
    for y in clim_years:
        path   = f"{target_dir}/vn_target_{y}_de.zarr"
        months = pd.DatetimeIndex(xr.open_zarr(path).valid_time.values).month.to_numpy()
        tp     = np.clip(zarr.open(path, mode="r")["tp"][:].astype(np.float32), 0, None) * 1000.0
        for m in range(1, 13):
            sel = months == m
            month_sum[m - 1]   += np.nansum(tp[sel], axis=0)
            month_hours[m - 1] += sel.sum()
        del tp
        print(f"  {y} done", flush=True)
    return month_sum, month_hours

if os.path.exists(cache):
    c = np.load(cache)
    month_sum, month_hours = c["month_sum"], c["month_hours"]
else:
    print(f"Precipitation climatology over {clim_years[0]}-{clim_years[-1]} ...")
    month_sum, month_hours = monthly_precip()
    np.savez(cache, month_sum=month_sum, month_hours=month_hours)

month_mean = np.where(land[None], 24.0 * month_sum / month_hours[:, None, None], np.nan)   # mm/day
with np.errstate(invalid="ignore"):
    peak_month = np.where(land, np.nanargmax(np.nan_to_num(month_mean, nan=-1.0), axis=0) + 1.0, np.nan)
annual = month_sum.sum(axis=0)
wet_share = np.where(land & (annual > 0), 100.0 * month_sum[[m - 1 for m in wet_months]].sum(axis=0)
                     / np.maximum(annual, 1e-9), np.nan)

# figure, drawn at its printed size (7.3 in wide), so font sizes are final
pc     = ccrs.PlateCarree()
extent = [lon.min() - 0.05, lon.max() + 0.05, lat.min() - 0.05, lat.max() + 0.05]
ocean  = "#c7e3f4"                                   # as in the other maps of the paper
halo   = [pe.withStroke(linewidth=1.6, foreground="white")]
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "axes.edgecolor": "#333333"})

# hypsometric tints: lowland green, hills tan, mountains brown, highest peaks pale
tints = LinearSegmentedColormap.from_list(
    "relief", [(0.0, "#cfe3b6"), (0.06, "#b9d49a"), (0.2, "#ddd5a0"), (0.4, "#cfae7c"),
               (0.62, "#a9825a"), (0.84, "#87684e"), (1.0, "#f1ece4")])
elev_max = 2500.0

def relief_rgb():
    """Tinted elevation with a soft-light hillshade on land, the sea colour elsewhere."""
    z   = np.nan_to_num(elev_land)
    rgb = tints(np.clip(z, 0, elev_max) / elev_max)[..., :3]
    ls  = LightSource(azdeg=315, altdeg=40)
    hs  = ls.hillshade(z, vert_exag=5, dx=11000, dy=11000)
    rgb = ls.blend_soft_light(rgb, hs[..., None])
    return np.where(land[..., None], rgb, np.array(to_rgb(ocean)))

def rivers():
    """Natural Earth rivers in the domain: (major, other). Empty if the files cannot be read."""
    try:
        path = shpreader.natural_earth(resolution="10m", category="physical",
                                       name="rivers_lake_centerlines")
    except Exception as err:
        print(f"rivers skipped: {err}")
        return [], []
    major, other = [], []
    for rec in shpreader.Reader(path).records():
        b = rec.geometry.bounds
        if b[2] > extent[0] and b[0] < extent[1] and b[3] > extent[2] and b[1] < extent[3]:
            name = rec.attributes.get("name_en") or rec.attributes.get("name") or ""
            (major if name.strip() in ("Mekong", "Red") else other).append(rec.geometry)
    return major, other

def decorate(ax, left, bottom):
    ax.set_extent(extent, crs=pc)
    ax.set_facecolor(ocean)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.4, edgecolor="#3d3d3d", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.45, edgecolor="#555555",
                   linestyle=(0, (3, 1.6)), zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#888888", alpha=0.35,
                      linestyle=(0, (4, 3)), zorder=4)
    gl.top_labels = gl.right_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlocator = mticker.FixedLocator([105, 110, 115])
    gl.ylocator = mticker.FixedLocator([5, 10, 15, 20, 25])
    gl.xlabel_style = gl.ylabel_style = {"size": 6, "color": "#333333"}
    kw = dict(transform=pc, ha="center", va="center", zorder=7)
    ax.text(115.5, 14.5, "East Sea", fontsize=6.5, color="#2166ac", fontweight="bold",
            fontstyle="italic", alpha=0.55, rotation=30, **kw)
    ax.text(112.5, 15.2, "Hoang Sa", fontsize=5.5, color="#555555", fontstyle="italic", **kw)
    ax.text(114.3, 9.5, "Truong Sa", fontsize=5.5, color="#555555", fontstyle="italic", **kw)
    for a in ax.get_children():                     # map lines as 300-dpi images: small PDF
        if isinstance(a, FeatureArtist):
            a.set_rasterized(True)

def label(ax, lo, la, text, **kw):
    kw = {"fontsize": 6.3, "color": "#2a2a2a", "ha": "center", "va": "center", **kw}
    return ax.text(lo, la, text, transform=pc, zorder=10, path_effects=halo, **kw)

def letter(ax, ch):
    ax.text(0.0, 1.015, f"({ch})", transform=ax.transAxes, fontsize=8, fontweight="bold",
            ha="left", va="bottom")

def colorbar(fig, mappable, ax, label_text, **kw):
    """Vertical colour bar right of ax, covering 95% of its height."""
    p   = ax.get_position()
    cax = fig.add_axes([p.x1 + 0.008, p.y0 + 0.025 * p.height, 0.012, 0.95 * p.height])
    cb  = fig.colorbar(mappable, cax=cax, **kw)
    cb.set_label(label_text, fontsize=6.5, labelpad=2)
    cb.ax.tick_params(labelsize=6, length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    return cb

# layout in inches: (a) large on the left, (b) and (c) stacked on the right
# (b) sits close to the elevation colour bar of (a), and (b) and (c) are 0.3 in apart
W, H = 7.3, 4.3
box_in = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
fig  = plt.figure(figsize=(W, H))
ax_a = fig.add_axes(box_in(0.45, 0.35, 3.6, 3.6), projection=pc)
ax_b = fig.add_axes(box_in(4.8, 2.3, 1.65, 1.65), projection=pc)
ax_c = fig.add_axes(box_in(4.8, 0.35, 1.65, 1.65), projection=pc)

# (a) relief, rivers, regions, cities and stations
ax_a.imshow(relief_rgb(), extent=extent, origin="upper" if lat[0] > lat[-1] else "lower",
            transform=pc, interpolation="nearest", zorder=1)
decorate(ax_a, left=True, bottom=True)
major, other = rivers()
ax_a.add_geometries(other, pc, facecolor="none", edgecolor="#86b4d6", linewidth=0.3, zorder=3)
ax_a.add_geometries(major, pc, facecolor="none", edgecolor="#2266a3", linewidth=0.9, zorder=3)
label(ax_a, 104.3, 22.65, "Red", style="italic", color="#2266a3", rotation=-38)
label(ax_a, 104.75, 16.6, "Mekong", style="italic", color="#2266a3", rotation=-80)
for lo, la, text, rot in [(103.4, 21.4, "Northern\nmountains", 0), (107.1, 20.3, "Red River\nDelta", 0),
                          (105.7, 18.0, "Truong Son (Annamite) Range", -55),
                          (108.0, 13.1, "Central\nHighlands", 0), (109.95, 13.7, "Central coast", -78),
                          (105.3, 9.55, "Mekong River\nDelta", 0)]:
    label(ax_a, lo, la, text, rotation=rot, style="italic", color="#3a3a3a")
for name, (la, lo), (tx, ty, ha) in [("Hanoi", (21.03, 105.85), (106.05, 21.1, "left")),
                                     ("Da Nang", (16.05, 108.22), (108.42, 16.1, "left")),
                                     ("Ho Chi Minh City", (10.82, 106.63), (106.83, 10.9, "left"))]:
    ax_a.plot(lo, la, "o", ms=2.4, color="#1a1a1a", mec="white", mew=0.4, transform=pc, zorder=11)
    label(ax_a, tx, ty, name, ha=ha)
ax_a.scatter(stations["lon"], stations["lat"], s=3.5, marker="^", facecolor="#111111",
             edgecolor="white", linewidth=0.25, transform=pc, zorder=9,
             label=f"ISD stations ({len(stations)})")
ax_a.legend(loc="lower right", fontsize=6, framealpha=0.9, edgecolor="#999999", handletextpad=0.3,
            borderpad=0.4, markerscale=1.6)
letter(ax_a, "a")

# (b) month with the most precipitation
month_colors = ListedColormap(plt.cm.twilight_shifted(np.linspace(0.04, 0.96, 12)))
im_b = ax_b.pcolormesh(lon, lat, peak_month, cmap=month_colors,
                       norm=BoundaryNorm(np.arange(0.5, 13.5), 12), shading="nearest",
                       transform=pc, zorder=2, rasterized=True)
decorate(ax_b, left=False, bottom=False)
letter(ax_b, "b")

# (c) share of annual precipitation in the wet season
share_bounds = [20, 30, 40, 50, 60, 70, 80, 90, 100]
share_cmap = ListedColormap(plt.cm.BrBG(np.linspace(0.08, 0.92, len(share_bounds) - 1)))
im_c = ax_c.pcolormesh(lon, lat, wet_share, cmap=share_cmap,
                       norm=BoundaryNorm(share_bounds, share_cmap.N), shading="nearest",
                       transform=pc, zorder=2, rasterized=True)
decorate(ax_c, left=False, bottom=True)
letter(ax_c, "c")

# colour bars (positions are final after the first draw)
fig.canvas.draw()
sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, elev_max), cmap=tints)
colorbar(fig, sm, ax_a, "Elevation (m)", extend="max", ticks=[0, 500, 1000, 1500, 2000, 2500])
cb = colorbar(fig, im_b, ax_b, "Wettest month", ticks=np.arange(1, 13))
cb.ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
colorbar(fig, im_c, ax_c, "May–Oct share of\nannual precipitation (%)", ticks=share_bounds)

fig.savefig(os.path.join(out_dir, "study_area.pdf"), dpi=300, facecolor="white")
fig.savefig(os.path.join(out_dir, "study_area.png"), dpi=300, facecolor="white")
print(f"Saved {out_dir}/study_area.pdf and .png")

# numbers for the text
e = elev_land[land]
print(f"\nDomain {lat.min():.1f}-{lat.max():.1f} N, {lon.min():.1f}-{lon.max():.1f} E, "
      f"{len(lat)} x {len(lon)} cells, {land.sum()} over land ({100 * land.mean():.1f}%)")
print(f"Elevation over land: mean {e.mean():.0f} m, max {e.max():.0f} m, "
      f"{100 * (e > 500).mean():.1f}% above 500 m, {100 * (e > 1000).mean():.1f}% above 1000 m")
print(f"ISD stations used: {len(stations)}")
print(f"Share of annual precipitation in May-Oct: land median {np.nanmedian(wet_share[land]):.0f}%, "
      f"{(wet_share[land] < 50).mean() * 100:.1f}% of land cells below 50%")
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
counts = np.bincount(peak_month[land].astype(int), minlength=13)[1:]
print("Wettest month, share of land cells: " +
      ", ".join(f"{m} {100 * c / land.sum():.0f}%" for m, c in zip(month_names, counts) if c > 0))
LA, LO = np.meshgrid(lat, lon, indexing="ij")
print("\nRegion          wettest month   May-Oct share   monthly mean (mm/day), Jan..Dec")
for name, (la0, la1, lo0, lo1) in regions.items():
    sel = land & (LA >= la0) & (LA <= la1) & (LO >= lo0) & (LO <= lo1)
    monthly = 24.0 * month_sum[:, sel].mean(axis=1) / month_hours
    wet_frac = month_sum[[m - 1 for m in wet_months]][:, sel].sum() / month_sum[:, sel].sum()
    print(f"{name:<16}{month_names[int(np.argmax(monthly))]:<16}{100 * wet_frac:>6.0f}%         "
          + " ".join(f"{v:.1f}" for v in monthly))
