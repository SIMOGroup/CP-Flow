"""ISD station validation: ensemble CRPS against independent observations.

For each ISD station the nearest ERA5 grid point is identified and the
N-member ensemble prediction at that point is evaluated with CRPS against
the hourly station observation.  For deterministic models (N=1) CRPS = MAE.

Variables validated: t2m, u10, v10, d2m  (tp excluded — ISD hourly unreliable)

Run from the inference/ folder:
    python validate_isd.py

Output: /plots/isd_validation.png
"""

import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from metrics import crps as crps_fn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir   = os.path.join(script_dir, "..", "plots")
isd_dir    = os.path.join(script_dir, "..", "isd")
os.makedirs(plot_dir, exist_ok=True)

year_start = 2025
year_end   = 2026

truth_dir   = "/mnt/data/minhnn3/truth_data"
target_dir  = "/mnt/data/minhnn3/target"      # holds land_static.nc (lsm at 0.1°)
sample_dirs = {
    "UNet":           "/mnt/data/minhnn3/unet_sample_dir",
    "Diffusion":      "/mnt/data/minhnn3/diffusion_sample_dir",
    "Flow Matching":  "/mnt/data/minhnn3/flowmatching_sample_dir",
    "Distill":        "/mnt/data/minhnn3/distill_sample_dir",
}
ensemble_sizes = {
    "UNet":           1,
    "Diffusion":      30,
    "Flow Matching":  30,
    "Distill":        30,
}
single_models = ("ERA5 raw", "UNet")

era5_vars    = ["t2m", "u10", "v10", "d2m"]
isd_obs_cols = ["t2m_K", "u10", "v10", "d2m_K"]
var_labels   = ["t2m (K)", "u10 (m/s)", "v10 (m/s)", "d2m (K)"]

# load ISD observations
isd_path = os.path.join(isd_dir, f"vietnam_{year_start}.parquet")
if not os.path.exists(isd_path):
    raise FileNotFoundError(
        f"ISD parquet not found: {isd_path}\n"
        f"Run isd/download_isd.py first.")

isd = pd.read_parquet(isd_path)
isd["time"] = pd.to_datetime(isd["time"]).dt.floor("h")
if isd["time"].dt.tz is not None:
    isd["time"] = isd["time"].dt.tz_localize(None)
isd = isd[isd["time"].dt.year == year_start].copy()
isd["t2m_K"] = isd["t2m_C"] + 273.15
isd["d2m_K"] = isd["d2m_C"] + 273.15

all_stations = (isd[["station_id", "name", "lat", "lon"]]
               .drop_duplicates()
               .reset_index(drop=True))
print(f"ISD stations before completeness filter: {len(all_stations)}")

# ERA5 grid
truth_ds   = xr.open_dataset(
    f"{truth_dir}/samples_{year_start}-{year_end}.nc", engine="netcdf4")
lats       = truth_ds.latitude.values
lons       = truth_ds.longitude.values
times_era5 = pd.to_datetime(truth_ds.valid_time.values)
if times_era5.tz is not None:
    times_era5 = times_era5.tz_localize(None)
T_era5     = len(times_era5)
truth_ds.close()

era5_time_to_idx = {t: i for i, t in enumerate(times_era5)}
era5_time_index  = pd.DatetimeIndex(times_era5)

def nearest_grid(lat, lon):
    return int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))

# Land-mask filter (Section III-D: "After domain and land-mask filtering, N
# stations remain"). Snap each station to its nearest 0.1 deg cell and keep
# only those on land (lsm > 0.5) in the ERA5-Land static mask.
lsm_path = os.path.join(target_dir, "land_static.nc")
lsm_ds   = xr.open_dataset(lsm_path, engine="netcdf4")
lsm      = np.asarray(lsm_ds["lsm"]).squeeze()
lsm_ds.close()

def _on_land(lat, lon):
    gi, gj = nearest_grid(lat, lon)
    return bool(lsm[gi, gj] > 0.5)

land_mask = all_stations.apply(lambda r: _on_land(r["lat"], r["lon"]), axis=1)
stations  = all_stations[land_mask].reset_index(drop=True)
n_sta     = len(stations)
print(f"ISD stations after land-mask filter: {n_sta}")
print(stations[["name", "lat", "lon"]].to_string(index=False))

# main evaluation loop
# results[key] = mean (4,)
results    = {}
model_keys = list(sample_dirs.keys())

for key in model_keys:
    N = ensemble_sizes[key]
    print(f"\nEvaluating {key} (N={N})...")

    ens_sta  = np.full((N, T_era5, n_sta, 4), np.nan, dtype=np.float32)
    n_loaded = 0
    for r in range(N):
        fname = (f"{sample_dirs[key]}/samples_{year_start}-{year_end}.nc"
                 if key in single_models else
                 f"{sample_dirs[key]}/samples{r}_{year_start}-{year_end}.nc")
        if not os.path.exists(fname):
            print(f"  member {r} not found — stopping at {r} members.")
            break
        ds = xr.open_dataset(fname, engine="netcdf4")
        for si, (_, sta) in enumerate(stations.iterrows()):
            gi, gj = nearest_grid(sta["lat"], sta["lon"])
            for vi, ev in enumerate(era5_vars):
                ens_sta[r, :, si, vi] = ds[ev].values[:, gi, gj]
        ds.close()
        n_loaded += 1

    if n_loaded == 0:
        print(f"  → no files found, skipping.")
        continue
    ens_sta = ens_sta[:n_loaded]

    # Per-station CRPS  (n_sta, 4)
    per_sta_crps = np.full((n_sta, 4), np.nan)
    for si, (_, sta) in enumerate(stations.iterrows()):
        obs = (isd[isd["station_id"] == sta["station_id"]]
               .set_index("time").sort_index())
        common   = era5_time_index.intersection(obs.index)
        era5_idx = np.array([era5_time_to_idx[t] for t in common])

        for vi, col in enumerate(isd_obs_cols):
            if col not in obs.columns:
                continue
            obs_vals  = obs.loc[common, col].values
            pred_vals = ens_sta[:, era5_idx, si, vi]

            mask = ~(np.isnan(obs_vals) | np.isnan(pred_vals).any(axis=0))
            if mask.sum() < 10:
                continue

            y_true = obs_vals[mask].reshape(-1, 1)
            y_pred = pred_vals[:, mask].reshape(n_loaded, -1, 1)
            per_sta_crps[si, vi] = crps_fn(y_true, y_pred).item()

    mean_ = np.nanmean(per_sta_crps, axis=0)
    results[key] = mean_
    print(f"  CRPS: " + "  ".join(
        f"{vl}={mean_[i]:.4f}" for i, vl in enumerate(var_labels)))

all_keys = [k for k in model_keys if k in results]

# plot
model_order = [k for k in all_keys if k in results]
x      = np.arange(len(model_order))
colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
fig.suptitle(
    f"ISD Station Validation — CRPS/MAE vs. Observations  "
    f"({year_start}, N={n_sta} stations)",
    fontsize=12)
for vi, (ax, vlab) in enumerate(zip(axes, var_labels)):
    vals   = np.array([results[m][vi] for m in model_order])
    labels = [f"{m}\n(N={ensemble_sizes.get(m,1)})" for m in model_order]

    ax.bar(x, vals, 0.6, color=colors[:len(model_order)], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, fontsize=7, ha="right")
    ax.set_title(vlab)
    ax.set_ylabel("CRPS / MAE")
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(f"{plot_dir}/isd_validation.png", dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved: {plot_dir}/isd_validation.png")
