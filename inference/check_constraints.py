"""Constraint check of Section II-D, on land pixel-hours of the test year, averaged
over members:
  violations after reconstruction: d2m > t2m, tp < 0 (should be 0)
  constraint active (the ReLU clipped a raw output that would have violated it):
      d2m == t2m and tp == 0, read from the saved fields (stored without lossy packing)

Run from the inference/ folder:
    python compare_constraints.py

Output: printed table (% of land pixel-hours)
"""

import multiprocessing as mp
import numpy as np
import xarray as xr

year_start = 2025
year_end   = 2026
n_workers  = 4       # ~5 GB each
truth_dir  = "/mnt/data/minhnn3/truth_data"

# label → (sample dir, members); 1 member → samples_{tag}.nc, else samples{r}_{tag}.nc
models = {
    "U-Net":   ("/mnt/data/minhnn3/unet_sample_dir", 1),
    "EDM":     ("/mnt/data/minhnn3/diffusion_sample_dir", 30),
    "FM":      ("/mnt/data/minhnn3/flowmatching_sample_dir", 30),
    "CP-Flow": ("/mnt/data/minhnn3/distill_crps_mcdrop_sample_dir", 30),
}

tag     = f"{year_start}-{year_end}"
columns = ["d2m>t2m", "tp<0", "d2m=t2m (active)", "tp=0 (active)"]

ds   = xr.open_dataset(f"{truth_dir}/samples_{tag}.nc", engine="netcdf4")
land = ~np.isnan(ds["t2m"][0].to_numpy())
ds.close()

def member_paths(sample_dir, n):
    if n == 1:
        return [f"{sample_dir}/samples_{tag}.nc"]
    return [f"{sample_dir}/samples{r}_{tag}.nc" for r in range(n)]

def rates(path):
    """% of land pixel-hours for each entry of `columns`."""
    ds  = xr.open_dataset(path, engine="netcdf4")
    t2m = ds["t2m"].to_numpy()[:, land]
    d2m = ds["d2m"].to_numpy()[:, land]
    tp  = ds["tp"].to_numpy()[:, land]
    ds.close()
    counts = np.array([(d2m > t2m).sum(), (tp < 0).sum(),
                       (d2m == t2m).sum(), (tp == 0).sum()], dtype=np.float64)
    return 100.0 * counts / t2m.size

def check_model(label, sample_dir, n):
    res = np.mean([rates(p) for p in member_paths(sample_dir, n)], axis=0)
    print(f"  [{label}] done", flush=True)
    return res

with mp.get_context("fork").Pool(min(n_workers, len(models))) as pool:
    results = pool.starmap(check_model, [(lab, d, n) for lab, (d, n) in models.items()])

print(f"\n=== Constraints, {tag}, % of land pixel-hours (mean over members) ===")
print(f"{'Model':<10}" + "".join(f"{c:>18}" for c in columns))
for label, res in zip(models, results):
    print(f"{label:<10}" + "".join(f"{x:>18.4f}" for x in res))
