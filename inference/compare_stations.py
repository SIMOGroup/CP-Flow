"""Station comparison of Section IV-E: CRPS, member-wise MAE and the bias of the
ensemble mean against hourly ISD observations of t2m, u10, v10 and d2m.

Each station is paired with its nearest 0.1° land cell without interpolation;
stations more than 25 km from any land cell are dropped. Scores are computed per
station over the hours with an observation and then averaged over the stations.
For single-member rows the CRPS equals the MAE.

Run from the inference/ folder (needs isd/vietnam_<year>.parquet from
isd/download_isd.py):
    python compare_stations.py

Output: printed station counts and tables
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
from metrics import crps as crps_fn

year_start  = 2025
year_end    = 2026
max_snap_km = 25.0
truth_dir   = "/mnt/data/minhnn3/truth_data"
isd_dir     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isd")

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "Bilinear ERA5": ("/mnt/data/minhnn3/linearinterpolation_sample_dir", 1),
    "ERA5-Land":     (truth_dir, 1),
    "U-Net":         ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":           ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":            ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow":       ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}

era5_vars    = ["t2m", "u10", "v10", "d2m"]
isd_obs_cols = ["t2m_K", "u10", "v10", "d2m_K"]
var_labels   = ["t2m (K)", "u10 (m/s)", "v10 (m/s)", "d2m (K)"]
tag          = f"{year_start}-{year_end}"

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

# ISD observations of the test year, hourly, in K
isd = pd.read_parquet(os.path.join(isd_dir, f"vietnam_{year_start}.parquet"))
isd["time"] = pd.to_datetime(isd["time"]).dt.floor("h")
if isd["time"].dt.tz is not None:
    isd["time"] = isd["time"].dt.tz_localize(None)
isd = isd[isd["time"].dt.year == year_start].copy()
isd["t2m_K"] = isd["t2m_C"] + 273.15
isd["d2m_K"] = isd["d2m_C"] + 273.15
all_stations = isd[["station_id", "name", "lat", "lon"]].drop_duplicates().reset_index(drop=True)

# grid, land cells and hours
truth_ds = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
lats, lons = truth_ds.latitude.values, truth_ds.longitude.values
times    = pd.DatetimeIndex(pd.to_datetime(truth_ds.valid_time.values))
land     = ~np.isnan(truth_ds["t2m"][0].to_numpy())
truth_ds.close()
time_idx = {t: i for i, t in enumerate(times)}

# nearest land cell of every station
land_ii, land_jj = np.nonzero(land)

def nearest_land_cell(lat, lon):
    """(i, j) of the nearest land cell and its distance in km."""
    dy = (lats[land_ii] - lat) * 111.32
    dx = (lons[land_jj] - lon) * 111.32 * np.cos(np.deg2rad(lat))
    d  = np.hypot(dx, dy)
    k  = int(np.argmin(d))
    return int(land_ii[k]), int(land_jj[k]), float(d[k])

all_stations[["gi", "gj", "snap_km"]] = all_stations.apply(
    lambda r: nearest_land_cell(r["lat"], r["lon"]), axis=1, result_type="expand")
stations = all_stations[all_stations["snap_km"] <= max_snap_km].reset_index(drop=True)
gi, gj   = stations["gi"].to_numpy(int), stations["gj"].to_numpy(int)
moved    = ~np.array([land[np.abs(lats - la).argmin(), np.abs(lons - lo).argmin()]
                      for la, lo in zip(stations["lat"], stations["lon"])])
print(f"ISD stations: {len(all_stations)}; {len(all_stations) - len(stations)} more than "
      f"{max_snap_km:g} km from land dropped; {len(stations)} kept, {int(moved.sum())} of them "
      f"paired with a land cell other than their nearest cell")

# per-station observations at the model hours
obs = []
for sid in stations["station_id"]:
    o = isd[isd["station_id"] == sid].set_index("time").sort_index()
    common = times.intersection(o.index)
    obs.append((np.array([time_idx[t] for t in common]), o.loc[common, isd_obs_cols].to_numpy()))

scores = {}   # label → (CRPS, bias, MAE), each (stations, 4)
for label, (sample_dir, n) in models.items():
    print(f"{label} ...", flush=True)
    ens = np.empty((n, len(times), len(stations), 4), dtype=np.float32)   # members at the stations
    for r, p in enumerate(member_paths(sample_dir, n)):
        ds = xr.open_dataset(p, engine="netcdf4")
        for vi, v in enumerate(era5_vars):
            ens[r, :, :, vi] = ds[v].values[:, gi, gj]
        ds.close()

    crps_s, bias_s, mae_s = (np.full((len(stations), 4), np.nan) for _ in range(3))
    for si, (t_idx, o) in enumerate(obs):
        for vi in range(4):
            y, pred = o[:, vi], ens[:, t_idx, si, vi]
            ok = ~(np.isnan(y) | np.isnan(pred).any(axis=0))
            if ok.sum() < 10:
                continue
            y_true = y[ok].reshape(-1, 1)
            y_pred = pred[:, ok].reshape(n, -1, 1)
            crps_s[si, vi] = crps_fn(y_true, y_pred).item()
            bias_s[si, vi] = float(np.mean(y_pred.mean(axis=0) - y_true))
            mae_s[si, vi]  = float(np.mean(np.abs(y_pred - y_true[None])))
    scores[label] = (crps_s, bias_s, mae_s)

for mi, title in enumerate(("CRPS (= MAE for one member)", "Bias of the ensemble mean",
                            "Member-wise MAE")):
    print(f"\n=== {title}, mean over {len(stations)} stations ===")
    print(f"{'Model':<15}" + "".join(f"{v:>12}" for v in var_labels))
    for label, s in scores.items():
        fmt = "+12.4f" if mi == 1 else "12.4f"
        print(f"{label:<15}" + "".join(f"{x:{fmt}}" for x in np.nanmean(s[mi], axis=0)))
