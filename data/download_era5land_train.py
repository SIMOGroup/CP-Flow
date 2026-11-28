import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import cdsapi
from paths import ERA5LAND_TMP

client = cdsapi.Client()

dataset = "reanalysis-era5-land"
years   = [str(y) for y in range(2016, 2026)]   # 2016-2025 per paper Section III-B
months  = [f"{m:02d}" for m in range(1, 13)]
area    = [25.0, 100.1, 5.1, 120.0]             # N, W, S, E → 200×200 at 0.1°

variables = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "total_precipitation",
]

days  = [f"{d:02d}" for d in range(1, 32)]
hours = [f"{h:02d}:00" for h in range(24)]

out_dir = ERA5LAND_TMP
os.makedirs(out_dir, exist_ok=True)

for year in years:
    for month in months:
        out_file = os.path.join(out_dir, f"{year}_{month}.nc")
        if os.path.exists(out_file):
            print(f"  Exists, skipping: {out_file}")
            continue

        print(f"  Downloading {year}-{month}...")
        client.retrieve(
            dataset,
            {
                "variable":        variables,
                "year":            year,
                "month":           month,
                "day":             days,
                "time":            hours,
                "area":            area,
                "data_format":     "netcdf",
                "download_format": "unarchived",
            },
        ).download(out_file)
        print(f"    Saved: {out_file}")

print("Done.")
