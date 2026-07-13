import cdsapi

c = cdsapi.Client()
c.retrieve(
    "reanalysis-era5-single-levels",
    {
        "product_type": "reanalysis",
        "variable": [
            "land_sea_mask",
            "geopotential",
        ],
        "year": "1970",
        "month": "01",
        "day": "01",
        "time": "00:00",
        "area": [25.0, 100.25, 5.25, 120.0],
        "format": "netcdf",
    },
    "era5_vietnam_static.nc",
)

print("Static data download complete.")
