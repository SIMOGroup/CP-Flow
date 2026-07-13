"""Monthly CRPS over 2025 of all models vs ERA5-Land truth.

Run from the inference/ folder:
    python plot_monthly_crps.py

Output: /plots/monthly_crps.png
"""

import gc
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from metrics import crps_map

year_start = 2025
year_end   = 2026

truth_dir  = "/mnt/data/minhnn3/truth_data"
varnames   = ["t2m", "u10", "v10", "d2m", "tp"]
var_labels = ["Temperature (K)", "Zonal Wind (m/s)", "Merid. Wind (m/s)",
              "Dewpoint (K)", "Precip. (mm)"]
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

models = {
    "UNet":           {"dir": "/mnt/data/minhnn3/unet_sample_dir",         "n_ens": 1, "single": True},
    "Diffusion":      {"dir": "/mnt/data/minhnn3/diffusion_sample_dir",    "n_ens": 30, "single": False},
    "Flow Matching":  {"dir": "/mnt/data/minhnn3/flowmatching_sample_dir", "n_ens": 30, "single": False},
    "Distill":        {"dir": "/mnt/data/minhnn3/distill_sample_dir",      "n_ens": 30, "single": False},
}

style = {
    "UNet":           dict(color="#9467bd", lw=1,   ls="--"),
    "Diffusion":      dict(color="#e15759", lw=1.5, ls="-"),
    "Flow Matching":  dict(color="#4e79a7", lw=1.5, ls="-"),
    "Distill":        dict(color="#76b7b2", lw=1.5, ls="-"),
}

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
os.makedirs(plot_dir, exist_ok=True)

# load truth once
print("Loading truth ...")
truth_ds = xr.open_dataset(
    f"{truth_dir}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
truth  = np.stack([truth_ds[v].to_numpy() for v in varnames])  # (5, T, H, W)
truth[4] *= 1000.0   # tp: m → mm
lat    = truth_ds["latitude"].values
ntime, nlat, nlon = truth.shape[1], truth.shape[2], truth.shape[3]

times_era5 = pd.to_datetime(truth_ds.valid_time.values)
if times_era5.tz is not None:
    times_era5 = times_era5.tz_localize(None)
months = pd.DatetimeIndex(times_era5).month
truth_ds.close()
print(f"Truth shape: {truth.shape}")

area_weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nlon))

def wavg(x5hw):
    """Area-weighted spatial mean for each of 5 variables, NaN-safe."""
    return np.array([
        np.nansum(x5hw[i] * area_weights) /
        np.nansum(np.where(np.isnan(x5hw[i]), 0.0, area_weights))
        for i in range(5)
    ])

# compute monthly CRPS per model
monthly_crps = {}

for model_name, cfg in models.items():
    print(f"\nProcessing {model_name} ...")
    tag = f"{year_start}-{year_end}"
    if cfg["single"]:
        paths = [f"{cfg['dir']}/samples_{tag}.nc"]
    else:
        paths = [f"{cfg['dir']}/samples{r}_{tag}.nc" for r in range(cfg["n_ens"])]

    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"  Skipping — {len(missing)} file(s) not found:")
        for p in missing:
            print(f"    {p}")
        continue

    member_ds = [xr.open_dataset(p, engine="netcdf4") for p in paths]
    n_loaded  = len(member_ds)
    crps_months = np.zeros((12, 5))

    for mi, month in enumerate(range(1, 13)):
        t_indices = np.where(months == month)[0]
        t0, t1    = int(t_indices[0]), int(t_indices[-1]) + 1
        n_t       = t1 - t0

        ens_m = np.zeros((5, n_loaded, n_t, nlat, nlon), dtype=np.float32)
        for ri, ds in enumerate(member_ds):
            for vi, v in enumerate(varnames):
                ens_m[vi, ri] = ds[v][t0:t1].values.astype(np.float32)
            ens_m[4, ri] *= 1000.0   # tp: m → mm

        truth_m      = truth[:, t0:t1]
        crps_spatial = crps_map(ens_m, truth_m)          # (5, H, W)
        crps_months[mi] = wavg(crps_spatial)              # (5,)

        del ens_m
        gc.collect()
        print(f"  Month {month:2d}  T2m={crps_months[mi,0]:.4f}  "
              f"Prcp={crps_months[mi,4]:.4f}", flush=True)

    for ds in member_ds:
        ds.close()

    monthly_crps[model_name] = crps_months
    gc.collect()

# plot
x = np.arange(1, 13)
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for vi, (ax, vlab) in enumerate(zip(axes, var_labels)):
    for model_name, crps_arr in monthly_crps.items():
        st = style[model_name]
        ax.plot(x, crps_arr[:, vi], label=model_name, **st)
    ax.set_title(vlab, fontsize=10)
    ax.set_xlabel("Month", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(month_names, rotation=45, fontsize=7)
    ax.grid(True, alpha=0.25, ls=":")
    if vi == 0:
        ax.set_ylabel("CRPS", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")

plt.tight_layout()

out = os.path.join(plot_dir, "monthly_crps.png")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
