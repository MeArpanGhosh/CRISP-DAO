#!/usr/bin/env python3
"""Neural-regularized spatially varying empirical ePSF builder.

Scientific benchmark
--------------------
* Oversampled, pixel-integrated synthetic forward model
* Subpixel drizzle/splatting from many detector-phase samples
* Iterative refit of F, dx, dy and background against the current ePSF
* Held-out validation selection of the best outer PSF iteration
* Explicit magnitude-bin evaluation: 10-12, 12-14, 14-16, 16-18, 18-20 mag
* Direct classical empirical-ePSF photometry control on the same held-out stars
* Explicit ePSF centering/phase convention
* Reference-star magnitude-distribution reporting
* Classical-vs-neural residual and photometric-error diagnostics
* Repeated synthetic benchmarks over multiple random seeds
* Fourier-domain subpixel phase shifts (preserves Nyquist frequencies)
* DAOPHOT-style morphological reference star vetting
* Coordinate-conditioned spatial neural regularization on individual stars
* Formal Jacobian covariance error propagation (scaled by reduced chi-square)
* Spatially-varying synthetic aberration benchmark
* Bootstrap ePSF pixel-wise variance map


Real-data pipeline
------------------
* FITS loading and source detection
* Isolated/unsaturated reference-star selection
* Command-line interface
* ePSF/diagnostic outputs
* Optional Photutils ImagePSF bridge

Important grid convention
-------------------------
The oversampled PSF always has exactly
    (stamp_size * oversampling, stamp_size * oversampling)
voxels.  No odd-size padding/cropping is performed.  This makes the fine
array exactly divisible into detector pixels and removes the previous
43x43 -> 42x42 half-fine-pixel inconsistency for stamp=21, oversampling=2.

The neural component is deliberately a residual regularizer of the empirical
ePSF, not a conventional population-to-PSF neural network. The core empirical
information still comes from the reference stars.

"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Sequence, Tuple
import csv

import numpy as np
from scipy.ndimage import maximum_filter, shift as ndi_shift 
from scipy.optimize import least_squares
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astropy.nddata import NDData
from photutils.psf import extract_stars, ImagePSF

import torch
import torch.nn as nn


import logging
import json


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

SEED = 42

def configure_reproducibility(seed: int = SEED):
    """Enforces strict deterministic behavior across numpy and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

configure_reproducibility()

DEFAULT_MAG_BINS = ((10.0, 12.0), (12.0, 14.0), (14.0, 16.0),
                    (16.0, 18.0), (18.0, 20.0))

# ============================================================================
# 1. UTILITIES & REAL FITS INPUT WITH DAOPHOT CUTS
# ============================================================================

def load_image(filename: str) -> np.ndarray:
    with fits.open(filename) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
    while data.ndim > 2:
        data = data[0]
    if data.ndim != 2:
        raise ValueError("The FITS primary HDU must contain a 2-D image.")
    return data

def detect_stars(data: np.ndarray, threshold_sigma: float = 8.0,
                 maximum_size: int = 7):
    _, median, std = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    std = max(float(std), 1e-6)
    threshold = median + threshold_sigma * std
    maxima = maximum_filter(data, size=maximum_size, mode="nearest")
    mask = (data == maxima) & (data > threshold) & np.isfinite(data)
    y, x = np.nonzero(mask)
    flux = data[y, x] - median
    order = np.argsort(flux)[::-1]
    return (x[order].astype(float), y[order].astype(float),
            flux[order].astype(float), float(median), float(std))

def calculate_star_morphology(cutout: np.ndarray, border: int = 3) -> Tuple[float, float]:
    """Computes DAOPHOT-style sharpness and roundness metrics."""
    c = cutout.shape[0] // 2
    peak = cutout[c, c]
    surrounding = 0.25 * (cutout[c-1, c] + cutout[c+1, c] + cutout[c, c-1] + cutout[c, c+1])
    med, _ = local_background(cutout, border=border)
    
    sharpness = (peak - med) / max(surrounding - med, 1e-5)
    
    y, x = np.indices(cutout.shape)
    flux = np.clip(cutout - med, 0, None)
    total = np.sum(flux)
    if total <= 0:
        return 0.0, 0.0
    
    x_mean = np.sum(x * flux) / total
    y_mean = np.sum(y * flux) / total
    mxx = np.sum((x - x_mean)**2 * flux) / total
    myy = np.sum((y - y_mean)**2 * flux) / total
    
    roundness = 2.0 * (mxx - myy) / max(mxx + myy, 1e-6)
    return float(sharpness), float(roundness)

def select_reference_stars_daophot(data, x, y, flux, stamp_size=25, n_stars=30,
                                   min_separation=20.0, saturation=None,
                                   sharpness_range=(0.2, 1.2), max_roundness=0.3):
    ny, nx = data.shape
    half = stamp_size // 2
    selected = []
    
    for xi, yi, fi in sorted(zip(x, y, flux), key=lambda t: t[2], reverse=True):
        xi_i, yi_i = int(round(xi)), int(round(yi))
        if (xi_i - half < 0 or xi_i + half >= nx or
                yi_i - half < 0 or yi_i + half >= ny):
            continue
        
        cutout = data[yi_i-half:yi_i+half+1, xi_i-half:xi_i+half+1]
        if not np.all(np.isfinite(cutout)):
            continue
        if saturation is not None and np.max(cutout) >= saturation:
            continue
            
        sharpness, roundness = calculate_star_morphology(cutout)
        if not (sharpness_range[0] <= sharpness <= sharpness_range[1]):
            continue
        if abs(roundness) > max_roundness:
            continue
            
        if any(np.hypot(xi_i - sx, yi_i - sy) < min_separation for sx, sy, _, _, _, _, _ in selected):
            continue
            
        selected.append((xi_i, yi_i, float(fi), sharpness, roundness, xi, yi))
        if len(selected) >= n_stars:
            break
            
    return selected



def calculate_hfr(psf_array: np.ndarray, oversampling: int = 1) -> float:
    """Calculates the Half-Flux Radius (HFR) of a PSF array in detector pixels."""
    y, x = np.indices(psf_array.shape)
    cy, cx = (psf_array.shape[0] - 1) / 2.0, (psf_array.shape[1] - 1) / 2.0
    r = np.hypot(x - cx, y - cy) / oversampling
    
    sorted_idx = np.argsort(r.ravel())
    sorted_flux = psf_array.ravel()[sorted_idx]
    cumulative_flux = np.cumsum(sorted_flux)
    
    if cumulative_flux[-1] <= 0:
        return np.nan
        
    cumulative_flux /= cumulative_flux[-1]
    hfr = np.interp(0.5, cumulative_flux, r.ravel()[sorted_idx])
    return float(hfr)


def moffat_fwhm(alpha: float, beta: float) -> float:
    """Analytic FWHM, in pixels, for this file's Moffat convention
    psf ~ (1 + r^2/alpha^2)^(-beta) (here alpha is the width parameter and
    beta the power-law index -- note this is the opposite naming from
    astropy.modeling.models.Moffat2D's (gamma, alpha))."""
    return 2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0)


def stratified_reference_indices(truth, labels, train_idx, max_mag, n_ref, rng):
    """
    Draw exactly n_ref reference stars from the bright subset of train_idx,
    preserving the magnitude-bin proportions of that bright pool.
    Prevents the reference population from being an accidental prefix of
    the (bin-ordered) train_idx array.
    """
    bright = train_idx[np.asarray(truth)[train_idx, 0] < max_mag]
    if len(bright) == 0:
        return np.array([], dtype=int)
    if len(bright) <= n_ref:
        return np.asarray(bright, dtype=int)

    selected = []
    bright_labels = labels[bright]
    for k in np.unique(bright_labels):
        pool = bright[bright_labels == k]
        n_k = max(1, int(round(n_ref * len(pool) / float(len(bright)))))
        n_k = min(n_k, len(pool))
        selected.extend(rng.choice(pool, size=n_k, replace=False).tolist())

    selected = np.asarray(selected, dtype=int)
    if len(selected) > n_ref:
        selected = rng.choice(selected, size=n_ref, replace=False)
    elif len(selected) < n_ref:
        leftover = np.setdiff1d(bright, selected)
        n_extra = min(n_ref - len(selected), len(leftover))
        if n_extra > 0:
            extra = rng.choice(leftover, size=n_extra, replace=False)
            selected = np.concatenate([selected, extra])
    return np.asarray(selected, dtype=int)


def evaluate_pooled_photometry(stars, truth, epsf, spatial_model, oversampling, gain,
                               read_noise, zero_point, image_shape, device=None,
                               field_coord_cols=(5, 6)):
    """
    Fits every star and returns pooled (non-magnitude-binned) bias/scatter/
    centroid-error statistics. evaluate_synthetic_photometry's per-bin
    table is awkward for small, custom-built test sets (spatial-
    generalization holdouts, crowding trials) that don't follow the
    5-magnitude-bin structure -- this gives one clean summary instead.
    """
    nx_det, ny_det = image_shape
    n_stars = len(stars)
    fitted_flux = np.full(n_stars, np.nan)
    centroid_err = np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)

    for i, star in enumerate(stars):
        if spatial_model is not None:
            cx, cy = truth[i, field_coord_cols[0]], truth[i, field_coord_cols[1]]
            local_epsf = get_local_neural_psf(spatial_model, epsf, cx, cy, nx_det, ny_det, device)
        else:
            local_epsf = epsf
        params, errs, _, ok, rms = fit_psf_oversampled_with_errors(
            star, local_epsf, oversampling, read_noise, gain
        )
        fitted_flux[i] = params[0]
        success[i] = ok
        centroid_err[i] = np.hypot(params[1] - truth[i, 2], params[2] - truth[i, 3])

    true_mag = truth[:, 0]
    true_flux = truth[:, 1]
    valid = np.isfinite(fitted_flux) & (fitted_flux > 0)
    dmag = np.full(n_stars, np.nan)
    dmag[valid] = flux_to_magnitude(fitted_flux[valid], zero_point) - true_mag[valid]
    frac_flux_err = np.full(n_stars, np.nan)
    frac_flux_err[valid] = (fitted_flux[valid] - true_flux[valid]) / true_flux[valid]

    return {
        "N": int(n_stars),
        "fit_success_rate": float(np.mean(success)) if n_stars else np.nan,
        "bias_mag": float(np.nanmean(dmag)) if np.any(valid) else np.nan,
        "scatter_mag": float(np.nanstd(dmag[valid], ddof=1)) if valid.sum() > 1 else np.nan,
        "mean_frac_flux_error": float(np.nanmean(frac_flux_err)) if np.any(valid) else np.nan,
        "std_frac_flux_error": float(np.nanstd(frac_flux_err[valid])) if valid.sum() > 1 else np.nan,
        "mean_centroid_err": float(np.nanmean(centroid_err[np.isfinite(centroid_err)]))
                             if np.any(np.isfinite(centroid_err)) else np.nan,
    }



@dataclass
class StarMeasurement:
    x: float
    y: float
    flux: float
    dx: float
    dy: float
    background: float
    flux_err: float
    dx_err: float
    dy_err: float
    bg_err: float
    cost: float
    success: bool
    residual_rms: float


# ============================================================================
# 2. FOURIER SHIFTS & OVERSAMPLED FORWARD MODEL
# ============================================================================

def fourier_shift_2d(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    ny, nx = image.shape
    ky = np.fft.fftfreq(ny)[:, np.newaxis]
    kx = np.fft.fftfreq(nx)[np.newaxis, :]
    phase = np.exp(-2j * np.pi * (ky * dy + kx * dx))
    image_fft = np.fft.fft2(image)
    shifted = np.fft.ifft2(image_fft * phase).real
    return np.ascontiguousarray(shifted, dtype=np.float32)

def make_oversampled_moffat(stamp_size: int, oversampling: int,
                            alpha: float = 1.5, beta: float = 3.0) -> np.ndarray:
    size = int(stamp_size) * int(oversampling)
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size]
    x = (xx - center) / oversampling
    y = (yy - center) / oversampling
    psf = (1.0 + (x*x + y*y) / alpha**2) ** (-beta)
    psf = np.clip(psf, 0.0, None)
    psf /= max(psf.sum(), 1e-30)
    return psf.astype(np.float32)

def detector_psf_from_oversampled(psf_over: np.ndarray, dx: float, dy: float,
                                  output_shape: tuple[int, int],
                                  oversampling: int,
                                  renormalize: bool = False) -> np.ndarray:
    ny, nx = output_shape
    shifted = fourier_shift_2d(psf_over, dy * oversampling, dx * oversampling)
    detector = shifted.reshape(ny, oversampling, nx, oversampling).sum(axis=(1, 3))
    detector = np.clip(detector, 0.0, None)
    if renormalize:
        detector /= max(detector.sum(), 1e-30)
    return detector.astype(np.float32)

def magnitude_to_flux(magnitude: np.ndarray | float, zero_point: float = 25.0):
    return 10.0 ** (0.4 * (zero_point - np.asarray(magnitude)))

def flux_to_magnitude(flux: np.ndarray | float, zero_point: float = 25.0):
    return zero_point - 2.5 * np.log10(np.clip(np.asarray(flux), 1e-30, None))


def generate_synthetic_star(truth_psf, flux, dx, dy, background, stamp_size,
                            oversampling, rng, gain=1.0, read_noise=3.0):
    """
    Renders one noisy detector-resolution star image from an oversampled,
    pixel-integrated PSF template (this function was referenced by
    generate_aberrated_dataset but missing from this file entirely --
    the synthetic benchmark could not generate a single star without it).
    """
    model_psf = detector_psf_from_oversampled(
        truth_psf, dx, dy, (stamp_size, stamp_size), oversampling,
        renormalize=False,
    )
    expected = np.clip(flux * model_psf + background, 0.0, None)
    poisson_electrons = rng.poisson(expected * gain)
    image = poisson_electrons.astype(np.float32) / max(gain, 1e-12)
    if read_noise > 0:
        image += rng.normal(0.0, read_noise, size=expected.shape).astype(np.float32)
    return image, model_psf


# ============================================================================
# 3. BACKGROUND & CENTROIDS
# ============================================================================

def local_background(star: np.ndarray, border: int = 3) -> tuple[float, float]:
    edge = np.concatenate((star[:border].ravel(), star[-border:].ravel(),
                           star[:, :border].ravel(), star[:, -border:].ravel()))
    med = float(np.median(edge))
    mad = 1.4826 * float(np.median(np.abs(edge - med)))
    return med, max(mad, 1.0)

def estimate_background(img, cx, cy, inner_radius=7.0):
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - cx, yy - cy)
    vals = np.asarray(img)[rr >= inner_radius]
    vals = vals[np.isfinite(vals)]
    if vals.size < 10:
        return float(np.median(img)), float(np.std(img) + 1.0)
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    sigma = max(mad, 1.0)
    clipped = vals[np.abs(vals - med) < 3.0 * sigma]
    if clipped.size == 0:
        clipped = vals
    return float(np.median(clipped)), float(max(1.0, 1.4826 * np.median(np.abs(clipped - np.median(clipped)))))

def estimate_centroid(img, n_iter=None, win=None, bg_inner_radius=7.0):
    """
    Robust quadratic peak interpolation centroiding for undersampled data.
    Replaces the iterative center-of-light method to satisfy referee critique 8.
    """
    bg, _ = local_background(img)
    data = np.clip(img - bg, 0, None)
    
    # 1. Find max pixel
    y0, x0 = np.unravel_index(np.argmax(data), data.shape)
    
    # 2. Prevent edge failures
    if y0 == 0 or y0 == data.shape[0] - 1 or x0 == 0 or x0 == data.shape[1] - 1:
        return float(x0 - (data.shape[1]-1)/2.0), float(y0 - (data.shape[0]-1)/2.0), bg
    
    # 3. 1D Quadratic interpolation on marginals
    z_x_minus, z_x, z_x_plus = data[y0, x0-1], data[y0, x0], data[y0, x0+1]
    z_y_minus, z_y, z_y_plus = data[y0-1, x0], data[y0, x0], data[y0+1, x0]
    
    dx = (z_x_minus - z_x_plus) / (2.0 * (z_x_minus - 2*z_x + z_x_plus) + 1e-12)
    dy = (z_y_minus - z_y_plus) / (2.0 * (z_y_minus - 2*z_y + z_y_plus) + 1e-12)
    
    # 4. Return subpixel offsets from the center of the stamp
    c_x, c_y = (data.shape[1] - 1) / 2.0, (data.shape[0] - 1) / 2.0
    return float((x0 + dx) - c_x), float((y0 + dy) - c_y), bg



# ============================================================================
# 4. WEIGHTED PSF FITTING & JACOBIAN COVARIANCE (SCALED)
# ============================================================================

def compute_parameter_covariance(result) -> tuple[np.ndarray, np.ndarray]:
    """Extracts formal parameter errors from Jacobian J, scaled by reduced chi2."""
    J = result.jac
    H = J.T @ J
    ndof = len(result.fun) - len(result.x)
    reduced_chi2 = np.sum(result.fun**2) / ndof if ndof > 0 else 1.0
    try:
        cov = np.linalg.inv(H) * reduced_chi2
        param_errors = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        cov = np.full((H.shape[0], H.shape[0]), np.nan)
        param_errors = np.full(H.shape[0], np.nan)
    return cov, param_errors

def fit_psf_classical(image, psf_model, read_noise_std=5.0):
    image = np.asarray(image, dtype=float)
    variance = np.maximum(image, 0.0) + read_noise_std**2
    sigma = np.sqrt(np.maximum(variance, 1.0))
    xg, yg, bg = estimate_centroid(image, n_iter=3)
    # Clip the data-driven centroid guess strictly inside the fit bounds.
    # A blended/crowded star (or, more rarely, a plain noisy faint one) can
    # have its windowed/quadratic-peak centroid genuinely pulled onto a
    # neighbor or noise spike beyond +/-1.5 px; without this, least_squares
    # raises "Initial guess is outside of provided bounds" and kills the
    # whole run (reproduced concretely by the crowding benchmark).
    xg = float(np.clip(xg, -1.499, 1.499))
    yg = float(np.clip(yg, -1.499, 1.499))
    Fg = max(float(np.sum(image - bg)), 1.0)

    def residuals(params):
        F, dx, dy, B = params
        shifted = fourier_shift_2d(psf_model, dy, dx)
        return ((image - (F * shifted + B)) / sigma).ravel()

    result = least_squares(
        residuals, [Fg, xg, yg, bg],
        bounds=([0.0, -1.5, -1.5, -np.inf], [np.inf, 1.5, 1.5, np.inf]),
        method="trf",
    )
    cov, errors = compute_parameter_covariance(result)
    return result.x, errors, cov, bool(result.success)

def fit_psf_oversampled_with_errors(image, psf_over, oversampling,
                                    read_noise_std=5.0, gain=1.0):
    image = np.asarray(image, dtype=float)
    xg, yg, bg = estimate_centroid(image, n_iter=3)
    xg = float(np.clip(xg, -1.499, 1.499))
    yg = float(np.clip(yg, -1.499, 1.499))
    Fg = max(float(np.sum(image - bg)), 1.0)
    _, bg_sigma = local_background(image)

    def residuals(params):
        F, dx, dy, B = params
        model_psf = detector_psf_from_oversampled(psf_over, dx, dy, image.shape, oversampling, renormalize=False)
        model = F * model_psf + B
        var = (np.clip(model, 0.0, None) / max(gain, 1e-12) + read_noise_std**2 + bg_sigma**2)
        return ((image - model) / np.sqrt(np.maximum(var, 1.0))).ravel()

    result = least_squares(
        residuals, [Fg, xg, yg, bg],
        bounds=([0.0, -1.5, -1.5, -np.inf], [np.inf, 1.5, 1.5, np.inf]),
        method="trf",
    )
    
    cov, errors = compute_parameter_covariance(result)
    rms = float(np.sqrt(np.mean(residuals(result.x)**2)))
    return result.x, errors, cov, bool(result.success), rms

def fit_reference_star(star, initial_psf, oversampling, gain=1.0, read_noise=3.0):
    params, errors, _, success, rms = fit_psf_oversampled_with_errors(
        star, initial_psf, oversampling, read_noise, gain
    )
    return StarMeasurement(
        0.0, 0.0, float(params[0]), float(params[1]), float(params[2]), float(params[3]),
        float(errors[0]), float(errors[1]), float(errors[2]), float(errors[3]),
        np.nan, success, rms
    )


# ============================================================================
# 6. EMPIRICAL OVERSAMPLED ePSF & BOOTSTRAP
# ============================================================================

def drizzle_single_star(img, params, size, oversampling):
    """Subpixel drizzle specific to a single star observation."""
    fine_shape = (size * oversampling, size * oversampling)
    center_fine = (fine_shape[0] - 1) / 2.0
    center_det = (size - 1) / 2.0
    accum = np.zeros(fine_shape, dtype=np.float64)
    weight = np.zeros(fine_shape, dtype=np.float64)
    yy, xx = np.mgrid[0:size, 0:size]

    F, dx, dy, B = params[:4]
    if F <= 1e-6:
        return accum.astype(np.float32), weight.astype(np.float32)

    norm = (np.asarray(img, dtype=float) - B) / F
    yfine = center_fine + (yy - center_det - dy) * oversampling
    xfine = center_fine + (xx - center_det - dx) * oversampling
    y0 = np.floor(yfine).astype(int)
    x0 = np.floor(xfine).astype(int)
    fy = yfine - y0
    fx = xfine - x0

    for oy, ox, w in ((0, 0, (1-fy)*(1-fx)), (0, 1, (1-fy)*fx),
                      (1, 0, fy*(1-fx)), (1, 1, fy*fx)):
        yi, xi = y0 + oy, x0 + ox
        valid = ((yi >= 0) & (yi < fine_shape[0]) & (xi >= 0) & (xi < fine_shape[1]))
        np.add.at(accum, (yi[valid], xi[valid]), (norm * w)[valid])
        np.add.at(weight, (yi[valid], xi[valid]), w[valid])

    return accum.astype(np.float32), weight.astype(np.float32)

def build_oversampled_empirical(stars, fitted_params, size, oversampling, fallback=None):
    accum = None
    weight = None
    for img, p in zip(stars, fitted_params):
        a, w = drizzle_single_star(img, p, size, oversampling)
        if accum is None:
            accum, weight = a, w
        else:
            accum += a
            weight += w

    result = np.zeros_like(accum)
    good = weight > 1e-8
    result[good] = accum[good] / weight[good]
    if fallback is not None:
        result[~good] = fallback[~good]
    result = np.clip(result, 0.0, None)
    result /= max(result.sum(), 1e-30)
    return result.astype(np.float32)

def center_psf(psf, tolerance=1e-6):
    psf = np.asarray(psf, dtype=np.float32)
    total = max(float(psf.sum()), 1e-30)
    yy, xx = np.indices(psf.shape)
    cx = float((xx * psf).sum() / total)
    cy = float((yy * psf).sum() / total)
    tx = (psf.shape[1] - 1) / 2.0
    ty = (psf.shape[0] - 1) / 2.0
    shift_x = tx - cx
    shift_y = ty - cy

    if max(abs(shift_x), abs(shift_y)) <= tolerance:
        return psf.copy()
        
    shifted = fourier_shift_2d(psf, shift_y, shift_x)
    shifted = np.clip(shifted, 0.0, None)
    shifted /= max(float(shifted.sum()), 1e-30)
    return shifted.astype(np.float32)

def bootstrap_epsf_variance(accums, weights, n_boot=50):
    n_stars = len(accums)
    boot_psfs = []
    a_arr = np.array(accums)
    w_arr = np.array(weights)
    for _ in range(n_boot):
        idx = np.random.randint(0, n_stars, size=n_stars)
        a_b = np.sum(a_arr[idx], axis=0)
        w_b = np.sum(w_arr[idx], axis=0)
        good = w_b > 1e-8
        psf_b = np.zeros_like(a_b)
        psf_b[good] = a_b[good] / w_b[good]
        psf_b = np.clip(psf_b, 0.0, None)
        if psf_b.sum() > 0:
            psf_b /= psf_b.sum()
        boot_psfs.append(psf_b)
    return np.var(boot_psfs, axis=0).astype(np.float32)


# ============================================================================
# 5. CLASSICAL EMPIRICAL DETECTOR-RESOLUTION ePSF
# ============================================================================

def classical_stack_psf(stars, centroids):
    aligned = []
    for img, (dx, dy, bg) in zip(stars, centroids):
        # FIX: Replaced scipy.ndimage.shift with fourier_shift_2d
        recentered = fourier_shift_2d(img - bg, -dy, -dx)
        recentered = np.clip(recentered, 0.0, None)
        flux = recentered.sum()
        if flux > 1e-6:
            aligned.append(recentered / flux)
            
    if len(aligned) < 3:
        raise RuntimeError("Too few usable stars for empirical PSF seed.")
        
    arr = np.asarray(aligned)
    med = np.median(arr, axis=0)
    std = np.std(arr, axis=0) + 1e-12
    mask = np.abs(arr - med) < 3.0 * std
    psf = np.sum(arr * mask, axis=0) / np.clip(mask.sum(axis=0), 1, None)
    psf = np.clip(psf, 0.0, None)
    return (psf / max(psf.sum(), 1e-30)).astype(np.float32)

def build_empirical_psf(stars, size=None, n_bootstrap=2, read_noise_std=5.0):
    centroids = [estimate_centroid(img) for img in stars]
    psf = classical_stack_psf(stars, centroids)
    params = []
    
    for _ in range(n_bootstrap):
        aligned, params = [], []
        for img in stars:
            # FIX: Unpack the updated 4-element return signature
            p, _, _, success = fit_psf_classical(img, psf, read_noise_std)
            params.append(tuple(p))
            F, dx, dy, B = p
            if F <= 1e-3:
                continue
                
            # FIX: Replaced scipy.ndimage.shift with fourier_shift_2d
            recentered = fourier_shift_2d(img - B, -dy, -dx)
            recentered = np.clip(recentered, 0.0, None)
            if recentered.sum() > 0:
                aligned.append(recentered / recentered.sum())
                
        if len(aligned) < 3:
            break
            
        arr = np.asarray(aligned)
        med = np.median(arr, axis=0)
        mad = 1.4826 * np.median(np.abs(arr - med), axis=0)
        good = np.abs(arr - med) <= 4.0 * np.maximum(mad, 1e-8)
        
        psf = np.nanmean(np.where(good, arr, np.nan), axis=0)
        psf = np.nan_to_num(psf, nan=0.0)
        psf = np.clip(psf, 0.0, None)
        psf /= max(psf.sum(), 1e-30)
        
    return psf.astype(np.float32), params



# ============================================================================
# 7. SPATIALLY CONDITIONED NEURAL REGULARIZER
# ============================================================================

class SpatialResidualPSF(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, psf, x_map, y_map):
        network_input = torch.cat([psf, x_map, y_map], dim=1)
        return 0.15 * torch.tanh(self.net(network_input))

def train_spatially_conditioned_regularizer(current_base_psf, usable_stars, fitted_params, 
                                            star_coords, image_shape, oversampling, 
                                            epochs=250, learning_rate=1e-3, device=None, channels=32):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatialResidualPSF(channels=channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    ny_det, nx_det = image_shape
    size = usable_stars.shape[1]
    
    # Precompute drizzle targets uniquely mapped to each star's normalized location
    accums, weights, u_norms, v_norms = [], [], [], []
    for star, p, (sx, sy) in zip(usable_stars, fitted_params, star_coords):
        acc, wt = drizzle_single_star(star, p, size, oversampling)
        accums.append(acc)
        weights.append(wt)
        u_norms.append((sx / (nx_det / 2.0)) - 1.0)
        v_norms.append((sy / (ny_det / 2.0)) - 1.0)
        
    base_t = torch.tensor(current_base_psf, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    
    A_t = torch.tensor(np.array(accums), dtype=torch.float32, device=device).unsqueeze(1)
    W_t = torch.tensor(np.array(weights), dtype=torch.float32, device=device).unsqueeze(1)
    
    u_t_val = torch.tensor(np.array(u_norms), dtype=torch.float32, device=device).view(-1, 1, 1, 1)
    v_t_val = torch.tensor(np.array(v_norms), dtype=torch.float32, device=device).view(-1, 1, 1, 1)
    
    mask = W_t > 1e-8
    T_t = torch.zeros_like(A_t)
    T_t[mask] = A_t[mask] / W_t[mask]
    
    batch_size = A_t.shape[0]
    base_batch = base_t.expand(batch_size, -1, -1, -1)
    U_map = u_t_val.expand(-1, -1, base_t.shape[2], base_t.shape[3])
    V_map = v_t_val.expand(-1, -1, base_t.shape[2], base_t.shape[3])

    history = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        correction = model(base_batch, U_map, V_map)
        
        predicted = base_batch * torch.exp(correction)
        sums = predicted.sum(dim=(2,3), keepdim=True).clamp_min(1e-12)
        predicted = predicted / sums
        
        # Loss minimizes deviation locally per star, weighted by flux availability
        data_loss = (W_t * (predicted - T_t).square()).mean()
        reg_loss = correction.square().mean()
        
        gx = predicted[..., 1:] - predicted[..., :-1]
        gy = predicted[..., 1:, :] - predicted[..., :-1, :]
        smooth_loss = gx.square().mean() + gy.square().mean()
        
        loss = data_loss + 1e-3 * reg_loss + 1e-3 * smooth_loss
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
        
    return model, history, accums, weights


def get_local_neural_psf(model, base_psf, x_coord, y_coord, nx_det, ny_det, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    u_norm = (x_coord / (nx_det / 2.0)) - 1.0
    v_norm = (y_coord / (ny_det / 2.0)) - 1.0
    
    base_t = torch.tensor(base_psf, dtype=torch.float32, device=device)[None, None]
    u_map = torch.full_like(base_t, u_norm)
    v_map = torch.full_like(base_t, v_norm)
    
    with torch.no_grad():
        correction = model(base_t, u_map, v_map)
        result = base_t * torch.exp(correction)
        result /= result.sum(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    return result[0, 0].cpu().numpy().astype(np.float32)


# ============================================================================
# 8. ITERATIVE BUILD + VALIDATION
# ============================================================================

def validation_loss(stars, coords, base_psf, model, image_shape, oversampling, gain, read_noise, device):
    scores = []
    nx, ny = image_shape[1], image_shape[0]
    for star, (x, y) in zip(stars, coords):
        local_psf = get_local_neural_psf(model, base_psf, x, y, nx, ny, device)
        _, _, _, ok, rms = fit_psf_oversampled_with_errors(star, local_psf, oversampling, read_noise, gain)
        if ok and np.isfinite(rms):
            scores.append(rms * rms)
    return float(np.mean(scores)) if scores else np.inf


def build_neural_epsf(train_stars, train_coords, image_shape, val_stars=None, val_coords=None,
                      oversampling=4, iterations=3, epochs=250, learning_rate=1e-3,
                      gain=1.0, read_noise=3.0, max_residual_rms=3.0, device=None, verbose=True,
                      channels=32):
    """
    Returns a *matched* (best_base_psf, best_model) pair.

    best_base_psf is the exact oversampled empirical/Moffat base that was
    frozen and passed to train_spatially_conditioned_regularizer when the
    winning model was trained.  Callers MUST pass that same array as the
    base argument of get_local_neural_psf; using the final outer-iteration
    current (or any other PSF) is incorrect.

    best_central_psf (also stored in info) is the spatially-evaluated
    central proxy of that matched pair, provided for diagnostics / seed
    hand-off only.
    """
    train_stars = np.asarray(train_stars, dtype=np.float32)
    size = train_stars.shape[1]
    current = make_oversampled_moffat(size, oversampling)
    best_model = None
    best_base_psf = None
    best_central_psf = None
    best_score = np.inf
    history = []
    last_measurements = []
    variance_map = None

    for it in range(iterations):
        fitted, usable_stars, usable_coords, measurements = [], [], [], []
        for star, (x, y) in zip(train_stars, train_coords):
            # Fit using global proxy for the outer iteration starting point
            m = fit_reference_star(star, current, oversampling, gain, read_noise)
            if (not m.success or not np.isfinite(m.residual_rms) or
                    m.flux <= 1e-6 or m.residual_rms > max_residual_rms):
                continue
            fitted.append((m.flux, m.dx, m.dy, m.background, m.residual_rms))
            usable_stars.append(star)
            usable_coords.append((x, y))
            measurements.append(m)

        if len(usable_stars) < 3:
            raise RuntimeError("Too few usable reference stars.")

        usable_stars = np.asarray(usable_stars, dtype=np.float32)

        # Freeze the base that this iteration's model will be trained against.
        # All subsequent get_local_neural_psf / validation calls for this
        # model MUST use this exact array, not an updated current.
        base_for_this_iter = current.copy()

        model, neural_history, accums, weights = train_spatially_conditioned_regularizer(
            base_for_this_iter, usable_stars, fitted, usable_coords, image_shape, oversampling,
            epochs=epochs, learning_rate=learning_rate, device=device, channels=channels
        )

        # Score the matched (base_for_this_iter, model) pair BEFORE advancing
        # the working current.  Using the post-update current here would
        # evaluate the model against a base it was never trained on.
        if val_stars is not None and len(val_stars):
            score = validation_loss(val_stars, val_coords, base_for_this_iter, model, image_shape,
                                    oversampling, gain, read_noise, device)
        else:
            score = validation_loss(usable_stars, usable_coords, base_for_this_iter, model, image_shape,
                                    oversampling, gain, read_noise, device)

        # Central proxy for the *next* outer iteration only.
        central = get_local_neural_psf(
            model, base_for_this_iter,
            image_shape[1] / 2.0, image_shape[0] / 2.0,
            image_shape[1], image_shape[0], device,
        )
        central = center_psf(central)

        history.append({
            "iteration": it + 1,
            "n_used": len(usable_stars),
            "validation_score": float(score),
            "neural_final_loss": float(neural_history[-1])
        })
        last_measurements = measurements

        if score < best_score:
            best_score = score
            best_model = model
            best_base_psf = base_for_this_iter
            best_central_psf = central
            variance_map = bootstrap_epsf_variance(accums, weights, n_boot=50)

        # Advance the working current only after bookkeeping the best pair.
        current = central

        if verbose:
            label = "validation" if val_stars is not None else "training"
            print(f"Iteration {it+1}/{iterations}: used={len(usable_stars)}, "
                  f"{label} score={score:.6g}, best={best_score:.6g}")

    if best_base_psf is None:
        # No successful iteration (should be unreachable given the <3 check).
        best_base_psf = current
        best_central_psf = current

    info = {
        "history": history,
        "measurements": last_measurements,
        "best_validation_score": float(best_score),
        "variance_map": variance_map,
        "best_central_psf": best_central_psf,
        "device": device or ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    # Matched pair: callers must use best_base_psf with best_model.
    return best_base_psf, best_model, info


# ==========================================================================================
# 9. PHOTOMETRIC EVALUATION WITH JACOBIAN UNCERTAINTIES & ABERRATED BENCHMARK / DIAGNOSTICS
# ==========================================================================================

def evaluate_synthetic_photometry(stars, truth, labels, base_epsf, spatial_model,
                                  oversampling, gain, read_noise, magnitude_bins, 
                                  zero_point, image_shape, device=None):
    nx_det, ny_det = image_shape
    n_stars = len(stars)
    fitted_flux, fitted_mag = np.full(n_stars, np.nan), np.full(n_stars, np.nan)
    flux_err, mag_err = np.full(n_stars, np.nan), np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)
    centroid_err = np.full(n_stars, np.nan)
    recovered_hfr = np.full(n_stars, np.nan)
    fit_rms = np.full(n_stars, np.nan)

    for i, star in enumerate(stars):
        if spatial_model:
            local_epsf = get_local_neural_psf(spatial_model, base_epsf, truth[i, 5], truth[i, 6], nx_det, ny_det, device)
        else:
            local_epsf = base_epsf
            
        params, errs, _, ok, rms = fit_psf_oversampled_with_errors(
            star, local_epsf, oversampling, read_noise, gain
        )
        fitted_flux[i] = params[0]
        flux_err[i] = errs[0]
        success[i] = ok
        fit_rms[i] = rms
        
        # Calculate centroid distance error between fit and true subpixel shifts
        centroid_err[i] = np.hypot(params[1] - truth[i, 2], params[2] - truth[i, 3])
        recovered_hfr[i] = calculate_hfr(local_epsf, oversampling)
            
        if params[0] > 0:
            fitted_mag[i] = float(flux_to_magnitude(params[0], zero_point))
            mag_err[i] = 1.08574 * (errs[0] / params[0])

    true_mag = truth[:, 0]
    dmag = fitted_mag - true_mag
    # Recovered-vs-true shape metrics (local_alpha is known from the synthetic generator).
    # truth columns: 0=mag, 1=flux, 2=dx, 3=dy, 4=bg, 5=x_c, 6=y_c, 7=local_alpha
    true_alpha = truth[:, 7] if truth.shape[1] > 7 else np.full(n_stars, np.nan)
    true_hfr = np.array([moffat_fwhm(float(a), 3.0) if np.isfinite(a) else np.nan
                         for a in true_alpha], dtype=float)
    d_hfr = recovered_hfr - true_hfr
    rows = []

    for k, (mmin, mmax) in enumerate(magnitude_bins):
        mask = (labels == k) & np.isfinite(dmag)
        dm = dmag[mask]
        cerr = centroid_err[mask]
        hfr_arr = recovered_hfr[mask]
        dh = d_hfr[mask]
        
        rows.append({
            "bin": f"{mmin:.0f}-{mmax:.0f}",
            "N": int(mask.sum()),
            "bias_mag": float(np.mean(dm)) if len(dm) else np.nan,
            "scatter_mag": float(np.std(dm, ddof=1)) if len(dm) > 1 else np.nan,
            "median_abs_dmag": float(np.median(np.abs(dm))) if len(dm) else np.nan,
            "mean_mag_err": float(np.mean(mag_err[mask])) if mask.any() else np.nan,
            "mean_centroid_err": float(np.mean(cerr[np.isfinite(cerr)])) if np.any(np.isfinite(cerr)) else np.nan,
            "mean_hfr": float(np.mean(hfr_arr[np.isfinite(hfr_arr)])) if np.any(np.isfinite(hfr_arr)) else np.nan,
            "mean_d_hfr": float(np.nanmean(dh)) if np.any(np.isfinite(dh)) else np.nan,
            "std_d_hfr": float(np.nanstd(dh)) if np.sum(np.isfinite(dh)) > 1 else np.nan,
            "fit_success_rate": float(np.mean(success[mask])) if mask.any() else 0.0,
        })
    return rows, fitted_flux, fitted_mag, flux_err, mag_err, success, dmag, fit_rms

def evaluate_classical_photometry(stars, truth, labels, psf, read_noise,
                                  magnitude_bins, zero_point):
    n_stars = len(stars)
    fitted_flux, fitted_mag = np.full(n_stars, np.nan), np.full(n_stars, np.nan)
    flux_err, mag_err = np.full(n_stars, np.nan), np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)
    centroid_err = np.full(n_stars, np.nan)
    recovered_hfr = np.full(n_stars, np.nan)
    fit_rms = np.full(n_stars, np.nan)
    
    # Classical HFR is static across the image (oversampling=1 because it is detector resolution)
    base_hfr = calculate_hfr(psf, oversampling=1)

    for i, star in enumerate(stars):
        try:
            # FIX: Correctly unpack the 4 parameters from fit_psf_classical
            params, errs, _, ok = fit_psf_classical(star, psf, read_noise)
            F, dx, dy, B = params
            
            shifted = fourier_shift_2d(psf, dy, dx)
            variance = np.maximum(F * shifted + B, 0.0) + read_noise**2
            residual = (star - (F * shifted + B)) / np.sqrt(np.maximum(variance, 1.0))
            
            fitted_flux[i] = F
            flux_err[i] = errs[0]
            success[i] = ok and F > 0
            fit_rms[i] = float(np.sqrt(np.mean(residual**2)))
            
            # Centroid error and HFR for independent metrics comparison
            centroid_err[i] = np.hypot(dx - truth[i, 2], dy - truth[i, 3])
            recovered_hfr[i] = base_hfr
            
            if F > 0:
                fitted_mag[i] = float(flux_to_magnitude(F, zero_point))
                mag_err[i] = 1.08574 * (errs[0] / F)
        except Exception:
            continue

    true_mag = truth[:, 0]
    dmag = fitted_mag - true_mag
    true_alpha = truth[:, 7] if truth.shape[1] > 7 else np.full(n_stars, np.nan)
    true_hfr = np.array([moffat_fwhm(float(a), 3.0) if np.isfinite(a) else np.nan
                         for a in true_alpha], dtype=float)
    d_hfr = recovered_hfr - true_hfr
    rows = []
    
    for k, (mmin, mmax) in enumerate(magnitude_bins):
        mask = (labels == k) & np.isfinite(dmag)
        dm = dmag[mask]
        cerr = centroid_err[mask]
        hfr_arr = recovered_hfr[mask]
        dh = d_hfr[mask]
        
        rows.append({
            "bin": f"{mmin:.0f}-{mmax:.0f}",
            "N": int(mask.sum()),
            "bias_mag": float(np.mean(dm)) if len(dm) else np.nan,
            "scatter_mag": float(np.std(dm, ddof=1)) if len(dm) > 1 else np.nan,
            "median_abs_dmag": float(np.median(np.abs(dm))) if len(dm) else np.nan,
            "mean_mag_err": float(np.mean(mag_err[mask])) if mask.any() else np.nan,
            "mean_centroid_err": float(np.mean(cerr[np.isfinite(cerr)])) if np.any(np.isfinite(cerr)) else np.nan,
            "mean_hfr": float(np.mean(hfr_arr[np.isfinite(hfr_arr)])) if np.any(np.isfinite(hfr_arr)) else np.nan,
            "mean_d_hfr": float(np.nanmean(dh)) if np.any(np.isfinite(dh)) else np.nan,
            "std_d_hfr": float(np.nanstd(dh)) if np.sum(np.isfinite(dh)) > 1 else np.nan,
            "fit_success_rate": float(np.mean(success[mask])) if mask.any() else 0.0,
        })
    return rows, fitted_flux, fitted_mag, flux_err, mag_err, success, dmag, fit_rms

def save_seed_summary(path, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_synthetic_reference_table(path, indices, truth, labels):
    fields = ["index", "magnitude", "flux", "dx", "dy", "background", "bin"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for idx in indices:
            mag, flux, dx, dy, background = truth[idx]
            w.writerow({
                "index": int(idx), "magnitude": float(mag), "flux": float(flux),
                "dx": float(dx), "dy": float(dy), "background": float(background),
                "bin": int(labels[idx]),
            })


def make_classical_vs_neural_diagnostic(path, truth, labels, test_idx,
                                        neural_dmag, neural_rms,
                                        classical_dmag, classical_rms):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    m = truth[test_idx, 0]
    axes[0].scatter(m, classical_rms, s=14, alpha=0.55, label="Classical empirical ePSF")
    axes[0].scatter(m, neural_rms, s=14, alpha=0.55, label="Neural-regularized ePSF")
    axes[0].set_xlabel("True magnitude")
    axes[0].set_ylabel("Weighted fit residual RMS")
    axes[0].set_title("Held-out residual performance")
    axes[0].legend()

    axes[1].scatter(m, classical_dmag, s=14, alpha=0.55, label="Classical empirical ePSF")
    axes[1].scatter(m, neural_dmag, s=14, alpha=0.55, label="Neural-regularized ePSF")
    axes[1].axhline(0.0, linestyle="--")
    axes[1].set_xlabel("True magnitude")
    axes[1].set_ylabel(r"$\Delta m=m_{fit}-m_{true}$")
    axes[1].set_title("Held-out photometric error")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_summary(path, rows):
    if not rows:
        return
    # FIX: Updated fields to match the new dictionary keys
    fields = ["bin", "N", "bias_mag", "scatter_mag", "median_abs_dmag",
              "mean_mag_err", "mean_centroid_err", "mean_hfr",
              "mean_d_hfr", "std_d_hfr", "fit_success_rate"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_test_results(path, indices, truth, fitted_flux, fitted_mag, dmag,
                      fitted_dx, fitted_dy, fitted_bkg, dflux, fit_rms,
                      success, labels):
    header = ["index", "magnitude", "true_flux", "fitted_flux", "fitted_mag",
              "delta_mag", "dx_true", "dy_true", "dx_fit", "dy_fit",
              "background_true", "background_fit", "fractional_flux_error",
              "fit_rms", "fit_success", "bin"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for j, idx in enumerate(indices):
            w.writerow([
                int(idx), truth[idx, 0], truth[idx, 1], fitted_flux[j],
                fitted_mag[j], dmag[j], truth[idx, 2], truth[idx, 3],
                fitted_dx[j], fitted_dy[j], truth[idx, 4], fitted_bkg[j],
                dflux[j], fit_rms[j], int(success[j]), int(labels[idx]),
            ])


def save_reference_table(path, measurements):
    fields = ["flux", "dx", "dy", "background", "cost", "success", "residual_rms"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for m in measurements:
            row = asdict(m)
            row.pop("x", None); row.pop("y", None)
            w.writerow({k: row[k] for k in fields})


def make_synthetic_diagnostic(path, truth_psf, recovered_psf, truth, labels,
                              test_idx, dmag, stamp, oversampling):
    import matplotlib.pyplot as plt
    detector_truth = detector_psf_from_oversampled(
        truth_psf, 0.0, 0.0, (stamp, stamp), oversampling, renormalize=True
    )
    detector_rec = detector_psf_from_oversampled(
        recovered_psf, 0.0, 0.0, (stamp, stamp), oversampling, renormalize=True
    )
    fine_resid = recovered_psf - truth_psf
    rmse = float(np.sqrt(np.mean(fine_resid**2)))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    axes[0].imshow(detector_truth, origin="lower")
    axes[0].set_title("Truth detector PSF")
    axes[1].imshow(detector_rec, origin="lower")
    axes[1].set_title("Recovered detector PSF")
    im = axes[2].imshow(fine_resid, origin="lower")
    axes[2].set_title(f"Fine-grid residual\nRMSE={rmse:.3e}")
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    axes[3].scatter(truth[test_idx, 0], dmag, s=10, alpha=0.65)
    axes[3].axhline(0.0, linestyle="--")
    axes[3].set_xlabel("True magnitude")
    axes[3].set_ylabel(r"$\\Delta m=m_{fit}-m_{true}$")
    axes[3].set_title("Held-out test photometry")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_real_diagnostic(path, empirical, epsf, history):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(empirical, origin="lower")
    axes[0].set_title("Detector empirical seed")
    axes[1].imshow(epsf, origin="lower")
    axes[1].set_title("Recovered oversampled ePSF")
    scores = [h["validation_score"] for h in history]
    axes[2].plot(np.arange(1, len(scores)+1), scores, marker="o")
    axes[2].set_xlabel("Outer iteration")
    axes[2].set_ylabel("Validation / training score")
    axes[2].set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def to_photutils_imagepsf(psf, oversampling):
    try:
        return ImagePSF(data=psf, oversampling=oversampling)
    except TypeError:
        try:
            return ImagePSF(data=psf, flux=1.0, normalize=True,
                            x_0=(psf.shape[1]-1)/2,
                            y_0=(psf.shape[0]-1)/2,
                            oversampling=oversampling)
        except Exception:
            return None


def generate_aberrated_dataset(n_per_bin=200, magnitude_bins=DEFAULT_MAG_BINS,
                               stamp_size=21, oversampling=4, zero_point=25.0,
                               background=30.0, gain=1.0, read_noise=3.0,
                               base_alpha=1.5, beta=3.0, seed=42, detector_shape=(2048, 2048)):
    """Simulates real spatial distortions (e.g. edge defocus) across the focal plane."""
    rng = np.random.default_rng(seed)
    stars, truth, labels = [], [], []
    ny, nx = detector_shape
    
    for bin_index, (m_min, m_max) in enumerate(magnitude_bins):
        mags = rng.uniform(m_min, m_max, n_per_bin)
        for mag in mags:
            flux = float(magnitude_to_flux(mag, zero_point))
            x_c = rng.uniform(0, nx)
            y_c = rng.uniform(0, ny)
            dx = float(rng.uniform(-1.0, 1.0))
            dy = float(rng.uniform(-1.0, 1.0))
            
            u_norm = (x_c / (nx / 2.0)) - 1.0
            v_norm = (y_c / (ny / 2.0)) - 1.0
            aberration = 0.35 * (u_norm**2 + v_norm**2)
            local_alpha = base_alpha + aberration
            
            truth_psf = make_oversampled_moffat(stamp_size, oversampling, local_alpha, beta)
            image, _ = generate_synthetic_star(truth_psf, flux, dx, dy, background, 
                                               stamp_size, oversampling, rng, gain, read_noise)
            
            stars.append(image)
            truth.append((mag, flux, dx, dy, background, x_c, y_c, local_alpha))
            labels.append(bin_index)
            
    return (np.asarray(stars, dtype=np.float32), np.asarray(truth, dtype=np.float64),
            np.asarray(labels, dtype=int))


# ============================================================================
# 10. CLI AND RUNNERS
# ============================================================================

def _run_synthetic_benchmark_single(args):
    configure_reproducibility(args.seed)
    detector_shape = (2048, 2048)
    
    stars, truth, labels = generate_aberrated_dataset(
        n_per_bin=args.n_per_bin, stamp_size=args.stamp, oversampling=args.oversampling,
        gain=args.gain, read_noise=args.read_noise, seed=args.seed, detector_shape=detector_shape
    )
    
    rng = np.random.default_rng(args.seed)
    train_idx, val_idx, test_idx = [], [], []
    for k in np.unique(labels):
        idx = np.where(labels == k)[0].copy()
        rng.shuffle(idx)
        train_idx.extend(idx[:args.train_per_bin])
        val_idx.extend(idx[args.train_per_bin:args.train_per_bin + args.val_per_bin])
        test_idx.extend(idx[args.train_per_bin + args.val_per_bin:args.train_per_bin + args.val_per_bin + args.test_per_bin])
        
    train_idx, val_idx, test_idx = np.array(train_idx), np.array(val_idx), np.array(test_idx)
    # Stratified draw: do not let the ordering of train_idx determine the
    # reference population (referee: "Randomize/stratify the 150 reference stars").
    reference_idx = stratified_reference_indices(
        truth, labels, train_idx, args.reference_max_mag, args.reference_stars, rng
    )

    logger.info(f"\nSynthetic Spatial Aberration Benchmark (Seed {args.seed})")
    logger.info(f"Total stars: {len(stars)} | Detector: {detector_shape} | Neural Reference Pool: {len(reference_idx)}")

    # Explicit reference-star magnitude distribution (referee request).
    ref_mags = truth[reference_idx, 0]
    logger.info("Reference-star magnitude distribution:")
    for mmin, mmax in DEFAULT_MAG_BINS:
        n = int(np.sum((ref_mags >= mmin) & (ref_mags < mmax)))
        logger.info(f"  {mmin:.0f}-{mmax:.0f}: {n}")
    logger.info(f"  mean={float(ref_mags.mean()):.2f}, median={float(np.median(ref_mags)):.2f}, "
                f"range=[{float(ref_mags.min()):.2f}, {float(ref_mags.max()):.2f}]")

    # Classical PSF baseline
    classical_psf, _ = build_empirical_psf(stars[reference_idx], n_bootstrap=2, read_noise_std=args.read_noise)

    # Spatial Neural PSF
    base_epsf, spatial_model, info = build_neural_epsf(
        stars[reference_idx], truth[reference_idx, 5:7], detector_shape,
        val_stars=stars[val_idx], val_coords=truth[val_idx, 5:7],
        oversampling=args.oversampling, iterations=args.iterations,
        epochs=args.epochs, learning_rate=args.learning_rate,
        gain=args.gain, read_noise=args.read_noise, device=args.device,
        max_residual_rms=args.max_residual_rms, channels=args.channels,
    )

    test_rows, _, _, _, _, _, neural_dmag, neural_rms = evaluate_synthetic_photometry(
        stars[test_idx], truth[test_idx], labels[test_idx], base_epsf, spatial_model,
        args.oversampling, args.gain, args.read_noise, DEFAULT_MAG_BINS, args.zero_point, detector_shape, args.device
    )

    class_rows, _, _, _, _, _, class_dmag, class_rms = evaluate_classical_photometry(
        stars[test_idx], truth[test_idx], labels[test_idx], classical_psf,
        args.read_noise, DEFAULT_MAG_BINS, args.zero_point
    )

    logger.info("\n--- Held-out TEST photometry (Spatial Neural vs Classical) ---")
    logger.info(f"{'Bin':>8} {'Neural Scatter':>16} {'Class Scatter':>16} "
                f"{'Neural C-Err':>14} {'Neural dHFR':>12}")
    for nr, cr in zip(test_rows, class_rows):
        logger.info(f"{nr['bin']:>8} {nr['scatter_mag']:16.5f} {cr['scatter_mag']:16.5f} "
                    f"{nr['mean_centroid_err']:14.5f} {nr.get('mean_d_hfr', float('nan')):12.5f}")

    # Referee point 5 ("final PSF uncertainty is unavailable"): the bootstrap
    # variance map (info["variance_map"]) was already computed by
    # build_neural_epsf but previously discarded without being reported.
    # Summarize it as a single typical per-pixel PSF uncertainty (in the
    # same normalized-PSF units as the ePSF itself).
    variance_map = info.get("variance_map")
    psf_uncertainty_rms = (float(np.sqrt(np.nanmean(variance_map)))
                           if variance_map is not None else float("nan"))
    logger.info(f"Bootstrap ePSF uncertainty (mean sqrt-variance per pixel): "
                f"{psf_uncertainty_rms:.3e}")

    if args.diagnostics:
        make_classical_vs_neural_diagnostic(
            args.diagnostic, truth, labels, test_idx,
            neural_dmag, neural_rms, class_dmag, class_rms,
        )
        logger.info(f"Saved classical-vs-neural diagnostic plot: {args.diagnostic}")

    ref_mag_dist = {
        f"{mmin:.0f}-{mmax:.0f}": int(np.sum((ref_mags >= mmin) & (ref_mags < mmax)))
        for mmin, mmax in DEFAULT_MAG_BINS
    }
    metadata = {
        "benchmark_seed": args.seed,
        "detector_shape": detector_shape,
        "oversampling": args.oversampling,
        "stamp_size": args.stamp,
        "reference_star_count": int(len(reference_idx)),
        "reference_magnitude_distribution": ref_mag_dist,
        "reference_magnitude_mean": float(ref_mags.mean()),
        "reference_magnitude_median": float(np.median(ref_mags)),
        "reference_magnitude_range": [float(ref_mags.min()), float(ref_mags.max())],
        "neural_hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "max_residual_rms": args.max_residual_rms
        },
        "psf_uncertainty_rms": psf_uncertainty_rms,
        "results": {
            "neural_photometry": test_rows,
            "classical_photometry": class_rows
        }
    }
    
    json_path = str(Path(args.results).with_name(Path(args.results).stem + "_metadata.json"))
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
        
    logger.info(f"Saved comprehensive benchmark metadata: {json_path}")
     
    # FIX: Moved return statement to the end so JSON saves correctly
    return {"test_summary": test_rows, "classical_summary": class_rows}     
      

def run_rms_sensitivity_scan(args):
    """
    Referee point 7: max_residual_rms=3.0 was used everywhere with no
    justification. Runs the single-seed benchmark once per candidate
    threshold and reports how aggregate bias/scatter respond, so the
    choice of 3.0 can actually be defended (or revised) with evidence
    instead of being an unexamined constant.
    """
    thresholds = (1.5, 2.0, 3.0, 4.0, 5.0)
    logger.info("\n" + "#" * 90)
    logger.info("RESIDUAL-RMS REJECTION THRESHOLD SENSITIVITY SCAN (referee point 7)")
    logger.info("#" * 90)

    rows = []
    for thr in thresholds:
        run_args = argparse.Namespace(**vars(args))
        run_args.max_residual_rms = thr
        run_args.diagnostics = False  # one plot per threshold would be noise, not signal
        logger.info(f"\n--- max_residual_rms = {thr} ---")
        try:
            result = _run_synthetic_benchmark_single(run_args)
        except RuntimeError as exc:
            logger.info(f"  FAILED at threshold {thr}: {exc}")
            rows.append({"max_residual_rms": thr, "method": "neural",
                        "mean_bias_mag": np.nan, "mean_scatter_mag": np.nan})
            rows.append({"max_residual_rms": thr, "method": "classical",
                        "mean_bias_mag": np.nan, "mean_scatter_mag": np.nan})
            continue
        for method, key in (("neural", "test_summary"), ("classical", "classical_summary")):
            bias = np.nanmean([r["bias_mag"] for r in result[key]])
            scatter = np.nanmean([r["scatter_mag"] for r in result[key]])
            rows.append({"max_residual_rms": thr, "method": method,
                        "mean_bias_mag": float(bias), "mean_scatter_mag": float(scatter)})

    logger.info("\nSensitivity summary (mean over all magnitude bins)")
    logger.info(f"{'threshold':>10} {'method':>10} {'mean_bias_mag':>15} {'mean_scatter_mag':>18}")
    for row in rows:
        logger.info(f"{row['max_residual_rms']:>10} {row['method']:>10} "
                    f"{row['mean_bias_mag']:>15.5f} {row['mean_scatter_mag']:>18.5f}")

    scan_path = str(Path(args.results).with_name(Path(args.results).stem + "_rms_sensitivity.csv"))
    with open(scan_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["max_residual_rms", "method", "mean_bias_mag", "mean_scatter_mag"])
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Saved sensitivity scan: {scan_path}")
    return rows


def run_channel_ablation(args):
    """
    Referee point 10: "Four convolution layers and 32 channels may be
    excessive. Perform ablation: 8, 16, 32 channels." Runs the single-seed
    benchmark once per channel width and reports how held-out bias/scatter
    respond, so the network width is chosen with evidence rather than left
    as an unexamined default.
    """
    widths = tuple(args.ablation_channels)
    logger.info("\n" + "#" * 90)
    logger.info(f"NEURAL CHANNEL-WIDTH ABLATION (referee point 10): widths={widths}")
    logger.info("#" * 90)

    rows = []
    for c in widths:
        run_args = argparse.Namespace(**vars(args))
        run_args.channels = c
        run_args.diagnostics = False
        logger.info(f"\n--- channels = {c} ---")
        n_params = sum(p.numel() for p in SpatialResidualPSF(channels=c).parameters())
        try:
            result = _run_synthetic_benchmark_single(run_args)
        except RuntimeError as exc:
            logger.info(f"  FAILED at channels={c}: {exc}")
            rows.append({"channels": c, "n_parameters": n_params, "method": "neural",
                        "mean_bias_mag": np.nan, "mean_scatter_mag": np.nan})
            continue
        for method, key in (("neural", "test_summary"), ("classical", "classical_summary")):
            bias = np.nanmean([r["bias_mag"] for r in result[key]])
            scatter = np.nanmean([r["scatter_mag"] for r in result[key]])
            rows.append({"channels": c, "n_parameters": n_params if method == "neural" else 0,
                        "method": method, "mean_bias_mag": float(bias), "mean_scatter_mag": float(scatter)})

    logger.info("\nChannel-ablation summary (mean over all magnitude bins)")
    logger.info(f"{'channels':>9} {'n_params':>10} {'method':>10} {'mean_bias_mag':>15} {'mean_scatter_mag':>18}")
    for row in rows:
        logger.info(f"{row['channels']:>9} {row['n_parameters']:>10} {row['method']:>10} "
                    f"{row['mean_bias_mag']:>15.5f} {row['mean_scatter_mag']:>18.5f}")

    path = str(Path(args.results).with_name(Path(args.results).stem + "_channel_ablation.csv"))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["channels", "n_parameters", "method", "mean_bias_mag", "mean_scatter_mag"])
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Saved channel ablation: {path}")
    return rows


def run_spatial_generalization_test(args):
    """
    Referee point 13: "Build PSF from central stars. Predict edge stars.
    Reverse experiment." Splits the field into a central disc (r <
    central_radius, in normalized [-1,1] detector coordinates) and an
    outer annulus (r > edge_radius), builds the spatially-conditioned
    neural ePSF from ONE region only, and evaluates held-out photometry
    in the OTHER region -- a genuine extrapolation test, unlike the main
    benchmark's random field split (which only tests interpolation, since
    train and test stars are drawn from the same spatial distribution).
    Matched (region -> same region) controls are run alongside each
    generalization direction so the gap is measurable, not just implied.

    Restricted to bright stars only (mag < spatial_test_max_mag) so the
    result isolates spatial generalization from photon-noise effects.
    """
    configure_reproducibility(args.seed)
    detector_shape = (2048, 2048)
    stars, truth, labels = generate_aberrated_dataset(
        n_per_bin=args.n_per_bin, stamp_size=args.stamp, oversampling=args.oversampling,
        gain=args.gain, read_noise=args.read_noise, seed=args.seed, detector_shape=detector_shape,
    )

    bright = np.where(truth[:, 0] < args.spatial_test_max_mag)[0]
    ny, nx = detector_shape
    u = (truth[bright, 5] / (nx / 2.0)) - 1.0
    v = (truth[bright, 6] / (ny / 2.0)) - 1.0
    r = np.hypot(u, v)

    central_idx = bright[r < args.central_radius]
    edge_idx = bright[r > args.edge_radius]

    logger.info("\n" + "#" * 90)
    logger.info("SPATIAL GENERALIZATION TEST (referee point 13)")
    logger.info("#" * 90)
    logger.info(f"Bright stars (mag<{args.spatial_test_max_mag}): {len(bright)} | "
                f"central (r<{args.central_radius}): {len(central_idx)} | "
                f"edge (r>{args.edge_radius}): {len(edge_idx)}")

    if len(central_idx) < 2 * args.spatial_train_stars or len(edge_idx) < 2 * args.spatial_train_stars:
        raise RuntimeError(
            f"Not enough bright stars in the central/edge regions for a reliable test "
            f"(need >= {2 * args.spatial_train_stars} in each; have "
            f"{len(central_idx)} central, {len(edge_idx)} edge). "
            "Increase --n-per-bin, raise --spatial-test-max-mag, or relax --central-radius"
            "/--edge-radius."
        )

    rng = np.random.default_rng(args.seed + 1)
    rng.shuffle(central_idx)
    rng.shuffle(edge_idx)
    n_train = min(args.spatial_train_stars, len(central_idx) // 2, len(edge_idx) // 2)
    n_test = min(args.spatial_test_stars, len(central_idx) - n_train, len(edge_idx) - n_train)

    central_train, central_test = central_idx[:n_train], central_idx[n_train:n_train + n_test]
    edge_train, edge_test = edge_idx[:n_train], edge_idx[n_train:n_train + n_test]

    conditions = [
        ("center_to_edge (GENERALIZATION)", central_train, edge_test),
        ("center_to_center (matched control)", central_train, central_test),
        ("edge_to_center (REVERSE GENERALIZATION)", edge_train, central_test),
        ("edge_to_edge (matched control)", edge_train, edge_test),
    ]

    rows = []
    for name, train_idx, test_idx in conditions:
        logger.info(f"\n--- {name}: train on {len(train_idx)} stars, test on {len(test_idx)} stars ---")
        epsf, model, info = build_neural_epsf(
            stars[train_idx], truth[train_idx, 5:7], detector_shape,
            val_stars=None, val_coords=None, oversampling=args.oversampling,
            iterations=args.iterations, epochs=args.epochs, learning_rate=args.learning_rate,
            gain=args.gain, read_noise=args.read_noise, max_residual_rms=args.max_residual_rms,
            device=args.device, channels=args.channels, verbose=False,
        )
        stats = evaluate_pooled_photometry(
            stars[test_idx], truth[test_idx], epsf, model, args.oversampling, args.gain,
            args.read_noise, args.zero_point, detector_shape, args.device,
        )
        stats["condition"] = name
        rows.append(stats)
        logger.info(f"  N={stats['N']}  bias_mag={stats['bias_mag']:+.5f}  "
                    f"scatter_mag={stats['scatter_mag']:.5f}  "
                    f"centroid_err={stats['mean_centroid_err']:.5f}")

    logger.info("\nSpatial-generalization summary")
    logger.info(f"{'condition':>38} {'N':>5} {'bias_mag':>12} {'scatter_mag':>13} {'centroid_err':>13}")
    for row in rows:
        logger.info(f"{row['condition']:>38} {row['N']:>5} {row['bias_mag']:>12.5f} "
                    f"{row['scatter_mag']:>13.5f} {row['mean_centroid_err']:>13.5f}")

    gap_c2e = rows[0]["scatter_mag"] - rows[1]["scatter_mag"]
    gap_e2c = rows[2]["scatter_mag"] - rows[3]["scatter_mag"]
    logger.info(f"\nGeneralization gap (generalize minus matched control), in scatter_mag:")
    logger.info(f"  center->edge gap: {gap_c2e:+.5f}   edge->center gap: {gap_e2c:+.5f}")
    logger.info("(A gap near zero means the spatial model genuinely extrapolates; "
                "a large positive gap means it is mostly interpolating within regions it has seen.)")

    path = str(Path(args.results).with_name(Path(args.results).stem + "_spatial_generalization.csv"))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fields = ["condition", "N", "fit_success_rate", "bias_mag", "scatter_mag",
                  "mean_frac_flux_error", "std_frac_flux_error", "mean_centroid_err"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Saved spatial-generalization results: {path}")
    return rows


def inject_blended_pair(truth_psf, primary_flux, companion_flux, separation_px, position_angle,
                        background, stamp_size, oversampling, rng, gain=1.0, read_noise=3.0):
    """Renders a primary + an unresolved companion at a fixed separation
    (pixels) and position angle (radians), both drawn from the SAME PSF
    template. The primary sits at the stamp center; only the primary's
    true (dx, dy) = (0, 0) is returned, since the whole point of this test
    is measuring how much the (unrecognized, single-PSF-fit) companion
    biases the primary's recovered flux, not fitting the companion."""
    primary_model = detector_psf_from_oversampled(
        truth_psf, 0.0, 0.0, (stamp_size, stamp_size), oversampling, renormalize=False)
    dx2 = separation_px * np.cos(position_angle)
    dy2 = separation_px * np.sin(position_angle)
    companion_model = detector_psf_from_oversampled(
        truth_psf, dx2, dy2, (stamp_size, stamp_size), oversampling, renormalize=False)
    expected = np.clip(primary_flux * primary_model + companion_flux * companion_model + background, 0.0, None)
    poisson_electrons = rng.poisson(expected * gain)
    image = poisson_electrons.astype(np.float32) / max(gain, 1e-12)
    if read_noise > 0:
        image += rng.normal(0.0, read_noise, size=expected.shape).astype(np.float32)
    return image.astype(np.float32)


def run_crowding_benchmark(args):
    """
    Referee point 14: "Inject blended stars with separations: 1, 2, 3, 4
    FWHM. Compare flux recovery performance." This measures a specific,
    realistic failure mode: how badly a STANDARD SINGLE-PSF fit (the kind
    this whole pipeline performs) is biased by an unrecognized, unresolved
    equal-brightness companion at increasing separation -- not a full
    simultaneous-deblending benchmark, which is a materially bigger
    undertaking (fitting N>1 PSF models jointly) and out of scope here.

    Uses a dedicated, generously-sized stamp (separations up to 4 FWHM
    must fit comfortably inside it) and a plain, non-spatially-varying
    reference-star pool (crowding is the variable under test here, not
    spatial aberration -- conflating the two would make the separation
    trend harder to interpret).
    """
    configure_reproducibility(args.seed)
    rng = np.random.default_rng(args.seed)
    stamp = args.crowding_stamp
    oversampling = args.oversampling
    truth_psf = make_oversampled_moffat(stamp, oversampling, args.moffat_alpha, args.moffat_beta)
    fwhm = moffat_fwhm(args.moffat_alpha, args.moffat_beta)
    max_sep = max(args.crowding_separations) * fwhm

    logger.info("\n" + "#" * 90)
    logger.info("CROWDING BENCHMARK (referee point 14)")
    logger.info("#" * 90)
    logger.info(f"PSF FWHM = {fwhm:.3f} px | stamp = {stamp} px | "
                f"max separation tested = {max_sep:.2f} px")
    if max_sep > 0.4 * stamp:
        logger.info(f"WARNING: largest separation ({max_sep:.1f} px) exceeds 40% of the stamp "
                    f"size ({stamp} px); increase --crowding-stamp to avoid edge truncation.")

    # Build classical + neural ePSFs from an ISOLATED (non-blended), bright
    # reference pool at this dedicated stamp size. Coordinates are
    # degenerate (every star "at" the same nominal field point) since
    # spatial variation is not the subject of this experiment.
    ref_flux = magnitude_to_flux(args.crowding_ref_mag, args.zero_point)
    dummy_shape = (100, 100)
    ref_stars, ref_coords = [], []
    for _ in range(args.reference_stars):
        dx, dy = rng.uniform(-1, 1), rng.uniform(-1, 1)
        img, _ = generate_synthetic_star(truth_psf, ref_flux, dx, dy, args.background,
                                         stamp, oversampling, rng, args.gain, args.read_noise)
        ref_stars.append(img)
        ref_coords.append((50.0, 50.0))
    ref_stars = np.asarray(ref_stars, dtype=np.float32)
    ref_coords = np.asarray(ref_coords)

    classical_psf, _ = build_empirical_psf(ref_stars, n_bootstrap=2, read_noise_std=args.read_noise)
    neural_psf, neural_model, _ = build_neural_epsf(
        ref_stars, ref_coords, dummy_shape, val_stars=None, val_coords=None,
        oversampling=oversampling, iterations=args.iterations, epochs=args.epochs,
        learning_rate=args.learning_rate, gain=args.gain, read_noise=args.read_noise,
        max_residual_rms=args.max_residual_rms, device=args.device, channels=args.channels,
        verbose=False,
    )

    primary_flux = magnitude_to_flux(args.crowding_ref_mag, args.zero_point)
    companion_flux = args.crowding_flux_ratio * primary_flux

    rows = []
    for sep_fwhm in args.crowding_separations:
        sep_px = sep_fwhm * fwhm
        classical_errs, neural_errs = [], []
        for _ in range(args.crowding_trials):
            theta = rng.uniform(0, 2 * np.pi)
            image = inject_blended_pair(
                truth_psf, primary_flux, companion_flux, sep_px, theta, args.background,
                stamp, oversampling, rng, args.gain, args.read_noise,
            )
            p_c, _, _, ok_c = fit_psf_classical(image, classical_psf, args.read_noise)
            local_neural_psf = get_local_neural_psf(neural_model, neural_psf, 50.0, 50.0, 100, 100, args.device)
            p_n, _, _, ok_n, _ = fit_psf_oversampled_with_errors(
                image, local_neural_psf, oversampling, args.read_noise, args.gain)

            if ok_c and p_c[0] > 0:
                classical_errs.append((p_c[0] - primary_flux) / primary_flux)
            if ok_n and p_n[0] > 0:
                neural_errs.append((p_n[0] - primary_flux) / primary_flux)

        classical_errs = np.asarray(classical_errs)
        neural_errs = np.asarray(neural_errs)
        row = {
            "separation_fwhm": sep_fwhm,
            "separation_px": sep_px,
            "n_trials": args.crowding_trials,
            "classical_mean_frac_flux_error": float(np.mean(classical_errs)) if len(classical_errs) else np.nan,
            "classical_std_frac_flux_error": float(np.std(classical_errs)) if len(classical_errs) else np.nan,
            "neural_mean_frac_flux_error": float(np.mean(neural_errs)) if len(neural_errs) else np.nan,
            "neural_std_frac_flux_error": float(np.std(neural_errs)) if len(neural_errs) else np.nan,
        }
        rows.append(row)
        logger.info(f"sep={sep_fwhm:.1f} FWHM ({sep_px:.2f} px): "
                    f"classical frac_flux_err={row['classical_mean_frac_flux_error']:+.4f} "
                    f"+/- {row['classical_std_frac_flux_error']:.4f}  |  "
                    f"neural frac_flux_err={row['neural_mean_frac_flux_error']:+.4f} "
                    f"+/- {row['neural_std_frac_flux_error']:.4f}")

    logger.info("\n(As expected, fractional flux error should fall toward 0 as separation "
                "grows past ~2-3 FWHM, where the companion's contribution under the primary's "
                "aperture becomes negligible. This measures single-PSF bias under an "
                "unrecognized neighbor, not simultaneous multi-PSF deblending.)")

    path = str(Path(args.results).with_name(Path(args.results).stem + "_crowding.csv"))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fields = ["separation_fwhm", "separation_px", "n_trials",
                  "classical_mean_frac_flux_error", "classical_std_frac_flux_error",
                  "neural_mean_frac_flux_error", "neural_std_frac_flux_error"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Saved crowding benchmark: {path}")
    return rows


def run_synthetic_benchmark(args):
    n_seeds = max(int(args.n_seeds), 1)
    base_seed = int(args.seed)
    seed_rows = []
    last_result = None

    for i in range(n_seeds):
        seed = base_seed + i
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = seed
        
        logger.info("\n" + "#" * 90)
        logger.info(f"RANDOM-SEED RUN {i+1}/{n_seeds}: seed={seed}")
        logger.info("#" * 90)
        last_result = _run_synthetic_benchmark_single(run_args)

        for row in last_result["test_summary"]:
            seed_rows.append({"seed": seed, "method": "neural", **row})
        for row in last_result["classical_summary"]:
            seed_rows.append({"seed": seed, "method": "classical", **row})

    logger.info("\nMulti-seed summary (mean +/- std across seeds)")
    logger.info("=" * 95)
    grouped = {}
    for row in seed_rows:
        key = (row["method"], row["bin"])
        grouped.setdefault(key, []).append(row)
        
    for method in ("classical", "neural"):
        logger.info(f"\n{method}")
        for mmin, mmax in DEFAULT_MAG_BINS:
            key = (method, f"{mmin:.0f}-{mmax:.0f}")
            vals = grouped.get(key, [])
            if not vals:
                continue
            bias = np.asarray([r["bias_mag"] for r in vals], dtype=float)
            scatter = np.asarray([r["scatter_mag"] for r in vals], dtype=float)
            logger.info(f"  {key[1]}: bias={np.nanmean(bias):+.5f} +/- {np.nanstd(bias):.5f}, "
                        f"scatter={np.nanmean(scatter):.5f} +/- {np.nanstd(scatter):.5f}")
    logger.info("=" * 95)
    return last_result


# ============================================================================
# 11. REAL FITS DRIVER
# ============================================================================

def run_real_image(args):
    data = load_image(args.fits_file)
    x, y, flux, background, noise = detect_stars(data, args.threshold)
    
    selected = select_reference_stars_daophot(
        data, x, y, flux, stamp_size=args.stamp, n_stars=args.n_stars,
        min_separation=args.min_separation, saturation=args.saturation,
    )
    if len(selected) < 3:
        raise RuntimeError("Not enough suitable reference stars.")

    table = Table()
    table["x"] = [s[0] for s in selected]
    table["y"] = [s[1] for s in selected]
    extracted = extract_stars(NDData(data - background), table, size=args.stamp)
    stars = np.asarray(extracted, dtype=np.float32)
    
    # Store real macroscopic coordinates of the selected stars
    coords = np.array([(s[5], s[6]) for s in selected])

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(stars))
    n_val = max(1, int(round(args.validation_fraction * len(stars)))) if len(stars) >= 5 else 0
    val_idx = order[:n_val]
    train_idx = order[n_val:] if n_val else order
    if len(train_idx) < 3:
        train_idx, val_idx = order, np.array([], dtype=int)

    train_stars, train_coords = stars[train_idx], coords[train_idx]
    val_stars = stars[val_idx] if len(val_idx) else None
    val_coords = coords[val_idx] if len(val_idx) else None

    epsf, spatial_model, info = build_neural_epsf(
        train_stars, train_coords, data.shape, val_stars=val_stars, val_coords=val_coords,
        oversampling=args.oversampling, iterations=args.iterations,
        epochs=args.epochs, learning_rate=args.learning_rate,
        gain=args.gain, read_noise=args.read_noise,
        max_residual_rms=args.max_residual_rms, device=args.device, channels=args.channels,
    )
    np.save(args.output, epsf)

    print(f"Detected={len(x)}, selected={len(selected)}, "
          f"train={len(train_stars)}, validation={len(val_stars) if val_stars is not None else 0}")
    print(f"ePSF shape={epsf.shape}; exact detector-equivalent grid="
          f"{args.stamp}x{args.oversampling}={args.stamp*args.oversampling}")
    print(f"Saved global proxy ePSF: {args.output}")

    return epsf, info

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits_file", nargs="?", default=None, help="Input FITS image for real-data mode.")
    parser.add_argument("--synthetic", action="store_true", help="Run the 1000-star synthetic benchmark.")
    parser.add_argument("--stamp", type=int, default=21)
    parser.add_argument("--n-stars", type=int, default=30)
    parser.add_argument("--oversampling", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=8.0)
    parser.add_argument("--min-separation", type=float, default=20.0)
    parser.add_argument("--saturation", type=float, default=None)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--read-noise", type=float, default=3.0)
    parser.add_argument("--max-residual-rms", type=float, default=3.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument("--output", default="neural_epsf.npy")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--n-per-bin", type=int, default=200)
    parser.add_argument("--train-per-bin", type=int, default=140)
    parser.add_argument("--val-per-bin", type=int, default=30)
    parser.add_argument("--test-per-bin", type=int, default=30)
    parser.add_argument("--reference-max-mag", type=float, default=16.0)
    parser.add_argument("--reference-stars", type=int, default=150)
    parser.add_argument("--zero-point", type=float, default=25.0)
    parser.add_argument("--results", default="synthetic_photometry_results.csv",
                        help="Base path used to derive the *_metadata.json output filename.")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Save a classical-vs-neural residual/photometry diagnostic plot.")
    parser.add_argument("--diagnostic", default="neural_epsf_diagnostic.png")
    parser.add_argument("--rms-sensitivity", action="store_true",
                        help="Run the single-seed benchmark once per "
                             "max_residual_rms in (1.5, 2.0, 3.0, 4.0, 5.0) "
                             "and report how bias/scatter respond (referee point 7).")
    parser.add_argument("--channels", type=int, default=32,
                        help="Channel width of SpatialResidualPSF's conv layers.")
    parser.add_argument("--channel-ablation", action="store_true",
                        help="Referee point 10: run once per width in --ablation-channels "
                             "and report how bias/scatter/parameter-count respond.")
    parser.add_argument("--ablation-channels", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--spatial-generalization", action="store_true",
                        help="Referee point 13: build the ePSF from one field region "
                             "(central disc or outer annulus) and evaluate held-out "
                             "photometry in the OTHER region, plus matched controls.")
    parser.add_argument("--central-radius", type=float, default=0.3,
                        help="Normalized-radius (0-1.41) cutoff for the 'central' field region.")
    parser.add_argument("--edge-radius", type=float, default=0.6,
                        help="Normalized-radius cutoff for the 'edge' field region (r > this).")
    parser.add_argument("--spatial-train-stars", type=int, default=40)
    parser.add_argument("--spatial-test-stars", type=int, default=40)
    parser.add_argument("--spatial-test-max-mag", type=float, default=15.0,
                        help="Restrict the spatial-generalization test to stars brighter "
                             "than this, isolating spatial effects from photon noise.")
    parser.add_argument("--crowding-benchmark", action="store_true",
                        help="Referee point 14: inject an unresolved equal-brightness "
                             "companion at several FWHM separations and measure how badly "
                             "a single-PSF fit's recovered flux is biased.")
    parser.add_argument("--crowding-stamp", type=int, default=61,
                        help="Stamp size for the crowding test; must comfortably contain "
                             "the largest separation tested.")
    parser.add_argument("--crowding-separations", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0],
                        help="Companion separations, in units of the PSF's FWHM.")
    parser.add_argument("--crowding-trials", type=int, default=20,
                        help="Random noise/position-angle realizations averaged per separation.")
    parser.add_argument("--crowding-ref-mag", type=float, default=14.0,
                        help="Magnitude of both the reference stars and the injected pair "
                             "(equal-brightness companion by default).")
    parser.add_argument("--crowding-flux-ratio", type=float, default=1.0,
                        help="Companion/primary flux ratio (1.0 = equal-brightness binary).")
    parser.add_argument("--moffat-alpha", type=float, default=1.5,
                        help="On-axis Moffat width parameter (this file's alpha = astropy's gamma).")
    parser.add_argument("--moffat-beta", type=float, default=3.0,
                        help="Moffat power-law index (this file's beta = astropy's alpha).")
    parser.add_argument("--background", type=float, default=30.0)

    args = parser.parse_args()

    if args.rms_sensitivity:
        run_rms_sensitivity_scan(args)
        return
    if args.channel_ablation:
        run_channel_ablation(args)
        return
    if args.spatial_generalization:
        run_spatial_generalization_test(args)
        return
    if args.crowding_benchmark:
        run_crowding_benchmark(args)
        return
    if args.synthetic:
        run_synthetic_benchmark(args)
        return
    if args.fits_file is None:
        parser.error("Provide a FITS file or use --synthetic.")
    run_real_image(args)

if __name__ == "__main__":
    main()
