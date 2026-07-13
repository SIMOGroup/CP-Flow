import warnings
import numpy as np
import torch
from scipy.ndimage import uniform_filter

# Ocean pixels are always NaN in ERA5-Land truth; nanmean over all-NaN slices
# is expected behaviour — suppress the resulting RuntimeWarning globally.
warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
warnings.filterwarnings('ignore', message='Degrees of freedom <= 0', category=RuntimeWarning)

def load_weights(model, path, device="cuda"):
    """Load a checkpoint that may be a plain state_dict or an EMA state_dict."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "shadow_params" in ckpt:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for param, shadow in zip(trainable, ckpt["shadow_params"]):
            param.data.copy_(shadow.to(device))
    else:
        model.load_state_dict(ckpt)

# Point metrics  (pred / ens_mean shape: (5, T, lat, lon))
def mae(pred, truth_arr):
    """Time-averaged MAE. Returns (5, lat, lon)."""
    return np.nanmean(np.abs(pred - truth_arr), axis=1)

def rmse(pred, truth_arr):
    """Time-averaged RMSE. Returns (5, lat, lon)."""
    return np.sqrt(np.nanmean((pred - truth_arr) ** 2, axis=1))

def mae_scalar(pred, truth_arr):
    """Area+time-averaged MAE. Returns (5,)."""
    return np.nanmean(np.abs(pred - truth_arr), axis=(1, 2, 3))

def rmse_scalar(pred, truth_arr):
    """Area+time-averaged RMSE. Returns (5,)."""
    return np.sqrt(np.nanmean((pred - truth_arr) ** 2, axis=(1, 2, 3)))

def mean_ssim(pred, truth_arr):
    """Mean SSIM over time for each variable. Returns (5,)."""
    nvar, ntime_ = pred.shape[0], pred.shape[1]
    scores = np.zeros((nvar, ntime_))
    for v in range(nvar):
        data_range = float(np.nanmax(truth_arr[v]) - np.nanmin(truth_arr[v]))
        for t in range(ntime_):
            scores[v, t] = ssim(truth_arr[v, t], pred[v, t], data_range=data_range)
    return scores.mean(axis=1)

# Probabilistic metrics  (ens shape: (5, N_ens, T, lat, lon))
def crps_map(ens, truth_arr, pixel_chunk=512):
    """Spatial CRPS map. Returns (5, lat, lon).

    Chunked over pixels to bound peak memory for large ensembles.
    """
    nvar, n_ens, ntime, nlat, nlon = (ens.shape[0], ens.shape[1], ens.shape[2],
                                       ens.shape[3], ens.shape[4])
    n_pixels = nlat * nlon
    out = np.zeros((nvar, n_pixels))
    for i in range(nvar):
        flat_ens   = ens[i].reshape(n_ens, ntime, n_pixels)
        flat_truth = truth_arr[i].reshape(ntime, n_pixels)
        for p0 in range(0, n_pixels, pixel_chunk):
            p1 = min(p0 + pixel_chunk, n_pixels)
            out[i, p0:p1] = crps(flat_truth[:, p0:p1], flat_ens[:, :, p0:p1])
    return out.reshape(nvar, nlat, nlon)

def ssr_map(ens, truth_arr):
    """Spread-Skill Ratio map. Returns (5, lat, lon)."""
    ens_mean = ens.mean(axis=1)
    spread   = ens.std(axis=1).mean(axis=1)
    skill    = np.sqrt(np.nanmean((ens_mean - truth_arr) ** 2, axis=1))
    return np.where(skill > 0, spread / skill, np.nan)

def rank_histogram(ens, truth_arr):
    """Normalised rank histogram. Returns (5, N_ens+1)."""
    n_ens = ens.shape[1]
    hists = np.zeros((5, n_ens + 1))
    for i in range(5):
        land = ~np.isnan(truth_arr[i])          # (T, H, W) land mask
        ranks = (ens[i] < truth_arr[i][None]).sum(axis=0)[land].ravel()
        counts, _ = np.histogram(ranks, bins=np.arange(n_ens + 2) - 0.5)
        hists[i]  = counts / counts.sum()
    return hists

# Pixel-level quality
def crps(y_true, y_pred, sample_weight=None):
    num_samples = y_pred.shape[0]
    y_pred = np.sort(y_pred, axis=0)
    diff   = y_pred[1:] - y_pred[:-1]
    weight = np.arange(1, num_samples) * np.arange(num_samples - 1, 0, -1)
    weight = np.expand_dims(weight, (-2, -1))
    y_true = np.expand_dims(y_true, 0)
    absolute_error = np.nanmean(np.abs(y_pred - y_true), axis=0)
    per_obs_crps   = absolute_error - np.sum(diff * weight, axis=0) / num_samples**2
    return np.nanmean(per_obs_crps, axis=0)

def crps_temporal(ens, truth_arr, area_weights=None, pixel_chunk=512):
    """Per-timestep area-weighted CRPS. Returns (5, T).

    area_weights : (nlat, nlon) or None (uniform)
    pixel_chunk  : process this many pixels at a time to bound memory
    """
    nvar, n_ens, ntime, nlat, nlon = ens.shape
    n_pixels = nlat * nlon

    # derive land mask from truth NaN pattern (all-NaN over time = ocean pixel)
    land_flat = ~np.isnan(truth_arr[0].reshape(ntime, n_pixels)).all(axis=0)  # (P,)
    if area_weights is None:
        aw_flat = np.where(land_flat, 1.0, 0.0)
        aw_flat /= aw_flat.sum()
    else:
        aw_flat = area_weights.ravel().astype(np.float64)
        aw_flat = np.where(land_flat, aw_flat, 0.0)
        aw_flat /= aw_flat.sum()

    w_ens = np.arange(1, n_ens) * np.arange(n_ens - 1, 0, -1)

    out = np.zeros((nvar, ntime))
    for v in range(nvar):
        flat_ens   = ens[v].reshape(n_ens, ntime, n_pixels)      # (N, T, P)
        flat_truth = truth_arr[v].reshape(ntime, n_pixels)       # (T, P)
        per_obs = np.zeros((ntime, n_pixels))
        for p0 in range(0, n_pixels, pixel_chunk):
            p1  = min(p0 + pixel_chunk, n_pixels)
            ep  = np.sort(flat_ens[:, :, p0:p1], axis=0)            # (N, T, chunk)
            tp  = flat_truth[:, p0:p1]                              # (T, chunk)
            diff = ep[1:] - ep[:-1]                                 # (N-1, T, chunk)
            ww   = w_ens[:, np.newaxis, np.newaxis]                 # (N-1, 1, 1)
            ae   = np.nanmean(np.abs(ep - tp[np.newaxis]), axis=0)  # (T, chunk)
            per_obs[:, p0:p1] = ae - np.sum(diff * ww, axis=0) / n_ens ** 2
        # area-weighted mean over pixels for each timestep
        # zero out NaN (ocean) before matmul — NaN*0=NaN in numpy
        out[v] = np.where(np.isnan(per_obs), 0.0, per_obs) @ aw_flat  # (T,)
    return out

