import cdsapi

client  = cdsapi.Client()
area    = [25.0, 100.1, 5.1, 120.0]   # N, W, S, E  (200×200 at 0.1°)

print("Downloading ERA5-Land static fields (lsm + geopotential) at 0.1°...")
client.retrieve(
    "reanalysis-era5-land",
    {
        "variable":        ["land_sea_mask", "geopotential"],
        "year":            "2020",
        "month":           "01",
        "day":             "01",
        "time":            "00:00",
        "area":            area,
        "data_format":     "netcdf",
        "download_format": "unarchived",
    },
).download("land_static.nc")

print("Saved: land_static.nc")
print("  lsm : ERA5-Land 0.1° (native)")
print("  z   : ERA5-Land 0.1° (native, higher-res terrain than ERA5 0.25°)")
print("Done.")
