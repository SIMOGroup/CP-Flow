"""Power spectra and marginal PDF comparison of all models vs truth.

Meridional PSD: scipy.signal.periodogram along each column (N-S direction),
averaged over columns with >= min_land land pixels and over all timesteps.
PDF uses land pixels only (truth NaN mask from t2m).

Run from the inference/ folder:
    python plot_powerspectra.py

Output: /plots/power_spectra_pdf.png
"""

import gc
import os
import ctypes
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.signal import periodogram

def release_page_cache(fpath):
    """Release OS page cache for a file (Linux posix_fadvise DONTNEED)."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        with open(fpath, "rb") as f:
            libc.posix_fadvise(f.fileno(), 0, 0, 4)
    except Exception:
        pass

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

year_start = 2025
year_end   = 2026

sample_dirs = {
    "truth":        "/mnt/data/minhnn3/truth_data/",
    "coarse":       "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "unet":         "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":    "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching": "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":      "/mnt/data/minhnn3/distill_sample_dir/",
}

style = {
    "truth":        dict(color="#fffb00", lw=3, ls="-",  label="Target (ERA5-Land)"),
    "coarse":       dict(color="black",     lw=1, ls="--", label="ERA5 (coarse)"),
    "unet":         dict(color="#9467bd", lw=1, ls="--", label="UNet"),
    "diffusion":    dict(color="#e15759", lw=1, ls="-",  label="Diffusion"),
    "flowmatching": dict(color="#4e79a7", lw=1, ls="-",  label="Flow Matching"),
    "distill":      dict(color="#76b7b2", lw=1, ls="-",  label="Distill"),
}

time_chunk = 500
n_pdf_bins = 300
n_vars     = 5
min_land   = 10   # min land pixels in a column to include it

col_titles = ["Temperature",  "Zonal Wind",   "Merid. Wind",  "Dewpoint",     "Precip."]
sp_yunits  = ["K²·km",        "m²/s²·km",     "m²/s²·km",    "K²·km",        "mm²·km"]
pdf_xunits = ["K",            "m/s",           "m/s",          "K",            "mm"]


# helpers
def load_fields(ds, t0, t1):
    """Return [t2m, u10, v10, d2m, tp_mm] as float64 arrays (T, H, W)."""
    t2m = ds["t2m"][t0:t1].values.astype(np.float64)
    u10 = ds["u10"][t0:t1].values.astype(np.float64)
    v10 = ds["v10"][t0:t1].values.astype(np.float64)
    d2m = ds["d2m"][t0:t1].values.astype(np.float64)
    tp  = ds["tp"][t0:t1].values.astype(np.float64) * 1000.0
    return [t2m, u10, v10, d2m, tp]

def make_log_pdf_from_counts(counts, edges):
    """Log-PDF from pre-accumulated histogram counts + fixed bin edges."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths   = np.diff(edges)
    total    = counts.sum()
    density  = counts / (total * widths) if total > 0 else counts
    return centers, np.where(density > 0, np.log(density), np.nan)

# land mask
truth_file = f"{sample_dirs['truth']}/samples_{year_start}-{year_end}.nc"
print("Deriving land mask ...")
_ds0      = xr.open_dataset(truth_file, engine="netcdf4")
land_mask = ~np.isnan(_ds0["t2m"][0].values)   # (H, W)
_ds0.close()

# grid and spectral setup
nlat, nlon = land_mask.shape
dy_km = 111.32 * 0.1   # N-S spacing: 0.1° ≈ 11.1 km (constant)

land_per_col = land_mask.sum(axis=0)            # (W,) land pixels per column
valid_cols   = np.where(land_per_col >= min_land)[0]

n_freq = nlat // 2 + 1
freqs  = np.fft.rfftfreq(nlat, d=dy_km)        # (n_freq,) in cycles/km
wl_km          = np.full_like(freqs, np.nan)
wl_km[freqs>0] = 1.0 / freqs[freqs > 0]             # wavelength in km

print(f"Grid: {nlat}x{nlon}  |  dy={dy_km:.2f} km")
print(f"Valid columns (≥{min_land} land px): {len(valid_cols)} / {nlon}")
print(f"Wavelength range: {wl_km[1]:.1f} - {wl_km[-1]:.1f} km  ({n_freq} frequencies)")

# meridional PSD via periodogram
def meridional_power_batch(field):
    """1D meridional PSD for a batch (T, H, W) → (n_freq,) [var·km].

    For each valid column (>= min_land land pixels):
      1. Fill NaN ocean pixels with the per-timestep column spatial mean.
      2. scipy.signal.periodogram along the meridional (H) axis.
      3. Average over time.
    Result is averaged over all valid columns.
    """
    P_sum = np.zeros(n_freq, dtype=np.float64)

    for col in valid_cols:
        col_data = field[:, :, col].copy()                      # (T, H)
        col_mean = np.nanmean(col_data, axis=1, keepdims=True)  # (T, 1)
        col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
        col_data = np.where(np.isnan(col_data), col_mean, col_data)
        _, P = periodogram(col_data, fs=1.0 / dy_km, axis=1, window='hann')  # (T, n_freq)
        P_sum += P.mean(axis=0)

    return P_sum / len(valid_cols)

# process one source file
# pdf_edges=None  → return raw flat arrays (truth only, to derive bin edges)
# pdf_edges=list  → return histogram counts per variable (memory-safe for ensembles)
def process(file_path, land_mask, pdf_edges=None):
    ds    = xr.open_dataset(file_path, engine="netcdf4")
    ntime = ds["t2m"].shape[0]

    pwr_acc = [np.zeros(n_freq) for _ in range(n_vars)]
    pwr_cnt = 0
    if pdf_edges is None:
        pdf_buf = [[] for _ in range(n_vars)]
    else:
        pdf_buf = [np.zeros(n_pdf_bins, dtype=np.float64) for _ in range(n_vars)]

    for t0 in range(0, ntime, time_chunk):
        t1     = min(t0 + time_chunk, ntime)
        fields = load_fields(ds, t0, t1)
        for vi, f in enumerate(fields):
            f_land = f.copy()
            f_land[:, ~land_mask] = np.nan
            pwr_acc[vi] += meridional_power_batch(f_land) * (t1 - t0)
            flat = f[:, land_mask].ravel()
            flat = flat[~np.isnan(flat)]
            if pdf_edges is None:
                pdf_buf[vi].append(flat)
            else:
                c, _ = np.histogram(flat, bins=pdf_edges[vi])
                pdf_buf[vi] += c
        pwr_cnt += (t1 - t0)
        gc.collect()

    ds.close()
    power = [pwr_acc[vi] / pwr_cnt for vi in range(n_vars)]
    if pdf_edges is None:
        pdf_out = [np.concatenate(pdf_buf[vi]) for vi in range(n_vars)]
    else:
        pdf_out = pdf_buf
    return power, pdf_out


# source list, ensemble models averaged over all members
ens_sizes = {"diffusion": 20, "flowmatching": 20, "distill": 20}

def model_files(key):
    if key in ("truth", "coarse", "unet"):
        return [f"{sample_dirs[key]}/samples_{year_start}-{year_end}.nc"]
    return [f"{sample_dirs[key]}/samples{r}_{year_start}-{year_end}.nc"
            for r in range(ens_sizes[key])]

# process truth with raw PDF values to derive fixed bin edges
print("Processing truth (deriving PDF bin edges)...")
truth_pwr, truth_pdf_raw = process(truth_file, land_mask, pdf_edges=None)
release_page_cache(truth_file)

pdf_edges = []
for vi in range(n_vars):
    lo = np.percentile(truth_pdf_raw[vi], 0.05)
    hi = np.percentile(truth_pdf_raw[vi], 99.95)
    pdf_edges.append(np.linspace(lo, hi, n_pdf_bins + 1))

# convert truth raw values → counts using the same edges, then free raw arrays
power, pdf_data = {}, {}
power["truth"]    = truth_pwr
pdf_data["truth"] = [np.histogram(truth_pdf_raw[vi], bins=pdf_edges[vi])[0].astype(np.float64)
                     for vi in range(n_vars)]
del truth_pdf_raw
gc.collect()
sources = ["truth"]
print("  done.")

# process all other models with histogram accumulation (no raw arrays kept)
for key in ("coarse", "unet", "diffusion", "flowmatching", "distill"):
    files = [f for f in model_files(key) if os.path.exists(f)]
    if not files:
        print(f"  Skipping {key}: no files found.")
        continue
    print(f"Processing {key} ({len(files)} member(s))...")
    pwr_acc  = [np.zeros(n_freq)               for _ in range(n_vars)]
    cnt_acc  = [np.zeros(n_pdf_bins, dtype=np.float64) for _ in range(n_vars)]
    for r, fpath in enumerate(files):
        print(f"  member {r+1}/{len(files)}", flush=True)
        pwr, counts = process(fpath, land_mask, pdf_edges=pdf_edges)
        for vi in range(n_vars):
            pwr_acc[vi] += pwr[vi]
            cnt_acc[vi] += counts[vi]
        release_page_cache(fpath)
        gc.collect()
    power[key]    = [pwr_acc[vi] / len(files) for vi in range(n_vars)]
    pdf_data[key] = cnt_acc   # accumulated counts across all members
    sources.append(key)
    print(f"  done.")

# plot
plt.rcParams.update({"font.size": 10})
fig, axs = plt.subplots(2, n_vars, figsize=(18, 6),
                        gridspec_kw={"wspace": 0.15, "hspace": 0.25})

wl_plot = wl_km[1:]   # skip DC component (freq=0, wavelength=∞)

for vi in range(n_vars):
    ax_sp  = axs[0, vi]
    ax_pdf = axs[1, vi]

    for key in sources:
        st = style[key]
        ax_sp.loglog(wl_plot, power[key][vi][1:], **st)
        x, lp = make_log_pdf_from_counts(pdf_data[key][vi], pdf_edges[vi])
        ax_pdf.plot(x, lp, **st)

    ax_sp.set_title(col_titles[vi], fontsize=10)
    ax_sp.set_xlabel("Wavelength (km)", fontsize=8)
    ax_sp.invert_xaxis()   # large scales (long wavelengths) on left
    ax_sp.grid(True, which="both", alpha=0.25, ls=":")
    if vi == 0:
        ax_sp.set_ylabel("PSD", fontsize=9)
    ax_sp.tick_params(labelsize=8)

    ax_pdf.set_xlabel(f"{col_titles[vi]}\n({pdf_xunits[vi]})", fontsize=8)
    ax_pdf.grid(True, alpha=0.25, ls=":")
    if vi == 0:
        ax_pdf.set_ylabel("log(PDF)", fontsize=9)
    ax_pdf.tick_params(labelsize=8)

# y-axis unit annotation on spectra row
for vi, unit in enumerate(sp_yunits):
    axs[0, vi].annotate(f"({unit})", xy=(0.02, 0.04),
                        xycoords="axes fraction", fontsize=7, color="gray")

# legend inside panel (a)
handles = [
    plt.Line2D([0], [0],
               color=style[k]["color"], lw=style[k]["lw"], ls=style[k]["ls"],
               label=style[k]["label"])
    for k in sources
]
axs[0, 0].legend(handles=handles, fontsize=6, loc="upper right",
                 frameon=True, framealpha=0.85, edgecolor="gray")

# panel labels
for idx, ax in enumerate(axs.flatten()):
    ax.text(-0.12, 1.04, f"({chr(ord('a') + idx)})",
            fontsize=9, fontweight="bold", transform=ax.transAxes)

out = f"{plot_dir}/power_spectra_pdf.png"
plt.savefig(out, bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"Saved: {out}")
