"""Check physical constraint violations in model predictions.

Checks:
  1. d2m > t2m 
  2. tp < 0

Run from inference/ folder:
    python check_violations.py

Output: printed table of violation counts, rates, and mean excesses 
"""
import numpy as np
import xarray as xr

year_start = 2025
year_end   = 2026

ensemble_sizes = {
    "diffusion":    30,
    "flowmatching": 30,
    "distill":      30,
}

sample_dirs = {
    "truth":               "/mnt/data/minhnn3/truth_data/",
    "linearinterpolation": "/mnt/data/minhnn3/linearinterpolation_sample_dir/",
    "unet":                "/mnt/data/minhnn3/unet_sample_dir/",
    "diffusion":           "/mnt/data/minhnn3/diffusion_sample_dir/",
    "flowmatching":        "/mnt/data/minhnn3/flowmatching_sample_dir/",
    "distill":             "/mnt/data/minhnn3/distill_sample_dir/",
}

single_models = ("linearinterpolation", "unet")
ens_models    = ("diffusion", "flowmatching", "distill")

model_labels = {
    "linearinterpolation": "Bilinear",
    "unet":                "UNet",
    "diffusion":           "Diffusion",
    "flowmatching":        "Flow Matching",
    "distill":             "Distill",
}

def load_pred(key, rng=None):
    fname = (f"{sample_dirs[key]}/samples_{year_start}-{year_end}.nc"
             if rng is None else
             f"{sample_dirs[key]}/samples{rng}_{year_start}-{year_end}.nc")
    ds  = xr.open_dataset(fname, engine="netcdf4")
    t2m = ds["t2m"].to_numpy()
    d2m = ds["d2m"].to_numpy()
    tp  = ds["tp"].to_numpy()
    ds.close()
    return t2m, d2m, tp

def check_d2m(t2m, d2m):
    viol = d2m > t2m
    n    = int(viol.sum())
    rate = n / t2m.size * 100
    mag  = float((d2m - t2m)[viol].mean()) if n > 0 else 0.0
    return {"n": n, "rate": rate, "mag_K": mag}

def check_tp(tp):
    viol = tp < 0
    n    = int(viol.sum())
    rate = n / tp.size * 100
    mag  = float(np.abs(tp[viol]).mean() * 1000) if n > 0 else 0.0  # mm
    return {"n": n, "rate": rate, "mag_mm": mag}

def print_section(title, header, rows):
    print(f"  {title}   |   test period: {year_start}-{year_end}")
    print(header)
    print("-" * 72)
    for row in rows:
        print(row)
    print("-" * 72)

rows_d2m = []
rows_tp  = []

for key in single_models:
    t2m, d2m, tp = load_pred(key)
    vd    = check_d2m(t2m, d2m)
    vt    = check_tp(tp)
    label = model_labels[key]
    rows_d2m.append(f"{label:<28} {vd['n']:>12,} {vd['rate']:>10.4f} {vd['mag_K']:>16.4f}")
    rows_tp.append( f"{label:<28} {vt['n']:>12,} {vt['rate']:>10.4f} {vt['mag_mm']:>16.6f}")

for key in ens_models:
    d2m_ns, d2m_rates, d2m_mags = [], [], []
    tp_ns,  tp_rates,  tp_mags  = [], [], []
    for r in range(ensemble_sizes.get(key, 5)):
        try:
            t2m, d2m, tp = load_pred(key, rng=r)
            vd = check_d2m(t2m, d2m)
            vt = check_tp(tp)
            d2m_ns.append(vd["n"]); d2m_rates.append(vd["rate"]); d2m_mags.append(vd["mag_K"])
            tp_ns.append(vt["n"]);  tp_rates.append(vt["rate"]);  tp_mags.append(vt["mag_mm"])
        except FileNotFoundError:
            break
    if d2m_ns:
        label = f"{model_labels[key]} ({len(d2m_ns)} ens avg)"
        rows_d2m.append(
            f"{label:<28} {np.mean(d2m_ns):>12,.0f} {np.mean(d2m_rates):>10.4f} "
            f"{np.mean(d2m_mags):>16.4f}")
        rows_tp.append(
            f"{label:<28} {np.mean(tp_ns):>12,.0f} {np.mean(tp_rates):>10.4f} "
            f"{np.mean(tp_mags):>16.6f}")

hdr_d2m = f"\n{'Model':<28} {'violations':>12} {'rate %':>10} {'mean excess (K)':>16}"
hdr_tp  = f"\n{'Model':<28} {'violations':>12} {'rate %':>10} {'mean excess (mm)':>16}"

print_section("d2m > t2m violations", hdr_d2m, rows_d2m)
print("\n")

print_section("tp < 0 violations", hdr_tp, rows_tp)
