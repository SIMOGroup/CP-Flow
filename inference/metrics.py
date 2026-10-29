"""Shared helpers: checkpoint loading and the ensemble CRPS."""

import warnings
import numpy as np
import torch

warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)

def load_weights(model, path, device="cuda"):
    """Load a checkpoint that is a plain state_dict or an EMA state_dict."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "shadow_params" in ckpt:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for param, shadow in zip(trainable, ckpt["shadow_params"]):
            param.data.copy_(shadow.to(device))
    else:
        model.load_state_dict(ckpt)

def crps(y_true, y_pred):
    """Ensemble CRPS averaged over time. y_true: (T, ...), y_pred: (N, T, ...).
    For N = 1 it equals the MAE."""
    num_samples = y_pred.shape[0]
    y_pred = np.sort(y_pred, axis=0)
    diff   = y_pred[1:] - y_pred[:-1]
    weight = np.arange(1, num_samples) * np.arange(num_samples - 1, 0, -1)
    weight = np.expand_dims(weight, (-2, -1))
    y_true = np.expand_dims(y_true, 0)
    absolute_error = np.nanmean(np.abs(y_pred - y_true), axis=0)
    per_obs_crps   = absolute_error - np.sum(diff * weight, axis=0) / num_samples**2
    return np.nanmean(per_obs_crps, axis=0)

def crps_map(ens, truth_arr, pixel_chunk=512):
    """Time-mean CRPS per pixel. ens: (5, N, T, H, W), truth: (5, T, H, W). Returns (5, H, W)."""
    nvar, n_ens, ntime, nlat, nlon = ens.shape
    n_pixels = nlat * nlon
    out = np.zeros((nvar, n_pixels))
    for i in range(nvar):
        flat_ens   = ens[i].reshape(n_ens, ntime, n_pixels)
        flat_truth = truth_arr[i].reshape(ntime, n_pixels)
        for p0 in range(0, n_pixels, pixel_chunk):
            p1 = min(p0 + pixel_chunk, n_pixels)
            out[i, p0:p1] = crps(flat_truth[:, p0:p1], flat_ens[:, :, p0:p1])
    return out.reshape(nvar, nlat, nlon)

def crps_temporal(ens, truth_arr, area_weights, pixel_chunk=512):
    """Area-weighted land CRPS per hour. ens: (5, N, T, H, W), truth: (5, T, H, W),
    area_weights: (H, W). Returns (5, T)."""
    nvar, n_ens, ntime, nlat, nlon = ens.shape
    n_pixels = nlat * nlon

    land_flat = ~np.isnan(truth_arr[0].reshape(ntime, n_pixels)).all(axis=0)   # NaN = ocean
    aw_flat = np.where(land_flat, area_weights.ravel().astype(np.float64), 0.0)
    aw_flat /= aw_flat.sum()

    w_ens = np.arange(1, n_ens) * np.arange(n_ens - 1, 0, -1)
    out = np.zeros((nvar, ntime))
    for v in range(nvar):
        flat_ens   = ens[v].reshape(n_ens, ntime, n_pixels)      # (N, T, P)
        flat_truth = truth_arr[v].reshape(ntime, n_pixels)       # (T, P)
        per_obs = np.zeros((ntime, n_pixels))
        for p0 in range(0, n_pixels, pixel_chunk):
            p1   = min(p0 + pixel_chunk, n_pixels)
            ep   = np.sort(flat_ens[:, :, p0:p1], axis=0)
            tp   = flat_truth[:, p0:p1]
            diff = ep[1:] - ep[:-1]
            ae   = np.nanmean(np.abs(ep - tp[np.newaxis]), axis=0)
            per_obs[:, p0:p1] = ae - np.sum(diff * w_ens[:, None, None], axis=0) / n_ens ** 2
        out[v] = np.where(np.isnan(per_obs), 0.0, per_obs) @ aw_flat   # NaN * 0 = NaN, so zero first
    return out
