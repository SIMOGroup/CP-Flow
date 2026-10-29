"""Download ISD-Lite data for Vietnam stations for a given year.

ISD-Lite is a simplified hourly format from NOAA with 12 fields:
  year, month, day, hour, air_temp(1/10 C), dew_point(1/10 C),
  SLP(1/10 hPa), wind_dir(deg), wind_speed(1/10 m/s),
  cloud_cover, precip_1hr(1/10 mm), precip_6hr(1/10 mm)
Missing values are coded as -9999.

Run from the isd/ folder:
    python download_isd.py

Outputs:
  isd-history.csv       : full station list (downloaded once)
  vietnam_stations.csv  : filtered Vietnam stations
  {USAF}{WBAN}-2025.gz  : raw ISD-Lite files per station
  vietnam_2025.parquet  : cleaned, merged hourly data for all stations
"""

import os
import gzip
import urllib.request
import pandas as pd
import numpy as np

year     = 2025
out_dir  = os.path.dirname(os.path.abspath(__file__))

# Common domain of the ERA5 and ERA5-Land grids (see data/download_era5*_train.py)
#   ERA5      : lat 5.25–25.0, lon 100.25–120.0 (0.25°)
#   ERA5-Land : lat 5.1–25.0,  lon 100.1–120.0  (0.1°)
LAT_MIN, LAT_MAX = 5.25, 25.0
LON_MIN, LON_MAX = 100.25, 120.0

NOAA_BASE   = "https://www.ncei.noaa.gov/pub/data/noaa"
LITE_BASE   = f"{NOAA_BASE}/isd-lite/{year}"
HIST_URL    = f"{NOAA_BASE}/isd-history.csv"
HIST_PATH   = os.path.join(out_dir, "isd-history.csv")
STATION_CSV = os.path.join(out_dir, "vietnam_stations.csv")
OUT_PARQUET = os.path.join(out_dir, f"vietnam_{year}.parquet")

# Step 1: station list
if not os.path.exists(HIST_PATH):
    print("Downloading isd-history.csv …")
    urllib.request.urlretrieve(HIST_URL, HIST_PATH)

hist = pd.read_csv(HIST_PATH, dtype=str)
hist["LAT"] = pd.to_numeric(hist["LAT"], errors="coerce")
hist["LON"] = pd.to_numeric(hist["LON"], errors="coerce")
hist["ELEV(M)"] = pd.to_numeric(hist["ELEV(M)"], errors="coerce")

# Filter by bounding box (covers Vietnam including EEZ buffer)
vn = hist[
    (hist["LAT"] >= LAT_MIN) & (hist["LAT"] <= LAT_MAX) &
    (hist["LON"] >= LON_MIN) & (hist["LON"] <= LON_MAX)
].copy()

# Keep stations active in 2025
vn["END"] = pd.to_numeric(vn["END"].str[:4], errors="coerce")
vn = vn[vn["END"] >= year].reset_index(drop=True)

vn["station_id"] = vn["USAF"].str.strip() + vn["WBAN"].str.strip()
vn.to_csv(STATION_CSV, index=False)
print(f"Found {len(vn)} Vietnam stations active in {year}")
print(vn[["USAF", "WBAN", "STATION NAME", "LAT", "LON", "ELEV(M)"]].to_string())

# Step 2: download ISD-Lite files
ISD_COLS = ["year", "month", "day", "hour",
            "air_temp", "dew_point", "slp",
            "wind_dir", "wind_speed", "cloud_cover",
            "precip_1hr", "precip_6hr"]

all_records = []
n_ok = 0

for _, row in vn.iterrows():
    usaf = row["USAF"].strip()
    wban = row["WBAN"].strip()
    fname = f"{usaf}-{wban}-{year}.gz"
    url   = f"{LITE_BASE}/{fname}"
    fpath = os.path.join(out_dir, fname)

    if not os.path.exists(fpath):
        try:
            urllib.request.urlretrieve(url, fpath)
        except Exception:
            continue   # station has no data for this year

    try:
        with gzip.open(fpath, "rt") as f:
            df = pd.read_csv(f, sep=r"\s+", header=None, names=ISD_COLS,
                             na_values=[-9999])
        df["station_id"] = usaf + wban
        df["lat"]        = row["LAT"]
        df["lon"]        = row["LON"]
        df["elev_m"]     = row["ELEV(M)"]
        df["name"]       = row["STATION NAME"]
        all_records.append(df)
        n_ok += 1
    except Exception as e:
        print(f"  Parse error {fname}: {e}")

print(f"\nSuccessfully loaded {n_ok} / {len(vn)} stations")

if not all_records:
    print("No data downloaded — check network or station list.")
else:
    data = pd.concat(all_records, ignore_index=True)

    # Build datetime index
    data["time"] = pd.to_datetime(
        data[["year", "month", "day", "hour"]].rename(
            columns={"year": "year", "month": "month",
                     "day": "day", "hour": "hour"}))

    # Convert units to match ERA5
    data["t2m_C"]   = data["air_temp"]   / 10.0          # °C
    data["d2m_C"]   = data["dew_point"]  / 10.0          # °C
    data["ws10"]    = data["wind_speed"]  / 10.0          # m/s
    data["wd10"]    = data["wind_dir"]                    # degrees
    data["u10"]     = -data["ws10"] * np.sin(np.radians(data["wd10"]))
    data["v10"]     = -data["ws10"] * np.cos(np.radians(data["wd10"]))
    data["tp_mm"]   = data["precip_1hr"] / 10.0          # mm/hr

    keep = ["station_id", "name", "lat", "lon", "elev_m", "time",
            "t2m_C", "d2m_C", "u10", "v10", "ws10", "tp_mm"]
    data[keep].to_parquet(OUT_PARQUET, index=False)
    print(f"Saved: {OUT_PARQUET}  ({len(data):,} records, {n_ok} stations)")
