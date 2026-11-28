"""Download hourly ERA5 single-level fields (0.25°) of the five model variables,
one file per year: ERA5_DIR/vn_{year}.nc (2016-2025). Needs a CDS API key.

    python data/download_era5_train.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import cdsapi
from tqdm import tqdm
from paths import ERA5_DIR

years = [str(y) for y in range(2016, 2026)]   # training 2016-2023, validation 2024, test 2025
area  = [25.0, 100.25, 5.25, 120.0]          # N, W, S, E → 80×80 at 0.25°
variables = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_dewpoint_temperature",
    "total_precipitation",
]
days  = [f"{d:02d}" for d in range(1, 32)]
hours = [f"{h:02d}:00" for h in range(24)]

os.makedirs(ERA5_DIR, exist_ok=True)
client = cdsapi.Client()
for year in tqdm(years, desc="ERA5"):
    out_file = os.path.join(ERA5_DIR, f"vn_{year}.nc")
    if os.path.exists(out_file):
        print(f"  Exists, skipping: {out_file}")
        continue
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type":    "reanalysis",
            "variable":        variables,
            "year":            year,
            "month":           [f"{m:02d}" for m in range(1, 13)],
            "day":             days,
            "time":            hours,
            "area":            area,
            "data_format":     "netcdf",
            "download_format": "unarchived",
        },
    ).download(out_file)

print("ERA5 download complete.")
