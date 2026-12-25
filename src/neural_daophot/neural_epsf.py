"""Core neural-regularized, spatially varying empirical ePSF engine."""

from __future__ import annotations

import logging
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares

from neural_daophot.pick import calculate_star_morphology, local_background_border

logger = logging.getLogger(__name__)

SEED = 42


class InsufficientReferenceStarsError(RuntimeError):
    """Raised when fewer than three usable reference stars pass fitting cuts."""


class NoValidatedPSFError(RuntimeError):
    """Raised when validation fails to score any candidate model cleanly."""


@dataclass
class StarMeasurement:
    """Single-star oversampled PSF fit result with formal scaled Jacobian errors."""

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


def resolve_torch_device(device: str | None = None) -> str:
    """Select CPU or CUDA device safely without triggering spurious probes for explicit CPU."""
    if device is not None:
        if device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported torch device {device!r}; choose 'cpu' or 'cuda'.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but PyTorch CUDA is unavailable.")
        return device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return "cuda" if torch.cuda.is_available() else "cpu"


def configure_reproducibility(seed: int = SEED, device: str | None = None) -> None:
    """Seed Python/NumPy/PyTorch RNGs and configure deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    req = str(device).strip().lower() if device is not None else None
    if req == "cpu":
        torch.default_generator.manual_seed(seed)
        return
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if req == "cuda" or torch.cuda.is_available():
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False


# ============================================================================
# 1. FOURIER SHIFTS & OVERSAMPLED FORWARD MODEL
# ============================================================================


def fourier_shift_2d(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2-D array by (dy, dx) pixels in Fourier space in float64 precision."""
    arr = np.asarray(image, dtype=np.float64)
    ny, nx = arr.shape
    ky = np.fft.fftfreq(ny)[:, np.newaxis]
    kx = np.fft.fftfreq(nx)[np.newaxis, :]
    phase = np.exp(-2j * np.pi * (ky * float(dy) + kx * float(dx)))
    shifted = np.fft.ifft2(np.fft.fft2(arr) * phase).real
    return np.ascontiguousarray(shifted, dtype=np.float64)


def make_oversampled_moffat(
    stamp_size: int,
    oversampling: int,
    alpha: float = 1.5,
    beta: float = 3.0,
) -> np.ndarray:
    """Construct an exact (stamp_size*oversampling, stamp_size*oversampling) Moffat PSF."""
    size = int(stamp_size) * int(oversampling)
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size]
    x = (xx - center) / float(oversampling)
    y = (yy - center) / float(oversampling)
    psf = (1.0 + (x * x + y * y) / (float(alpha) ** 2)) ** (-float(beta))
    psf = np.clip(psf, 0.0, None)
    psf /= max(float(psf.sum()), 1e-30)
    return psf.astype(np.float32)


def detector_psf_from_oversampled(
    psf_over: np.ndarray,
    dx: float,
    dy: float,
    output_shape: tuple[int, int],
    oversampling: int,
    renormalize: bool = False,
) -> np.ndarray:
    """Zero-padded Fourier-shift an oversampled PSF and bin oversampling x oversampling blocks."""
    ny, nx = output_shape
    pad = max(4, int(oversampling) * 2)
    padded = np.pad(
        np.asarray(psf_over, dtype=np.float64), pad_width=pad, mode="constant", constant_values=0.0
    )
    shifted_pad = fourier_shift_2d(padded, dy * oversampling, dx * oversampling)
    h_over, w_over = ny * oversampling, nx * oversampling
    shifted = shifted_pad[pad : pad + h_over, pad : pad + w_over]
    detector = shifted.reshape(ny, oversampling, nx, oversampling).sum(axis=(1, 3))
    detector = np.clip(detector, 0.0, None)
    if renormalize:
        detector /= max(float(detector.sum()), 1e-30)
    return np.ascontiguousarray(detector, dtype=np.float64)


def oversampled_psf_to_photutils_epsf(psf_over: np.ndarray, oversampling: int) -> np.ndarray:
    """Convert pre-pixel oversampled PSF (sum=1) into a pixel-integrated Photutils ePSF.

    Photutils ``ImagePSF`` and ``GriddedPSFModel`` sample the oversampled grid at
    detector pixel centers; linear boxcar convolution gives a total sum of
    ``oversampling ** 2`` before clipping. Minor negative Fourier ringing is
    clipped without renormalizing so unit-flux response calibration at spline knots
    matches ``detector_psf_from_oversampled`` (hence compact ringing templates
    can sum slightly above ``oversampling ** 2``). Zero-padded FFT convolution
    avoids circular wraparound.
    """
    arr = np.asarray(psf_over, dtype=np.float64)
    ovs = int(oversampling)
    if ovs <= 1:
        pad = 2
        padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=0.0)
        total = max(float(padded.sum()), 1e-30)
        return np.ascontiguousarray(np.clip(padded / total, 0.0, None), dtype=np.float64)

    ny, nx = arr.shape
    pad = max(4, ovs * 2)
    padded = np.pad(arr, pad_width=pad, mode="constant", constant_values=0.0)
    py, px = padded.shape

    ky = np.fft.fftfreq(py)[:, None]
    kx = np.fft.fftfreq(px)[:, None]
    offsets = np.arange(ovs, dtype=np.float64)[None, :] - (ovs - 1) / 2.0
    h_y = np.sum(np.exp(-2j * np.pi * ky * offsets), axis=1)[:, None]
    h_x = np.sum(np.exp(-2j * np.pi * kx * offsets), axis=1)[None, :]

    convolved = np.fft.ifft2(np.fft.fft2(padded) * h_y * h_x).real
    # Clip minor negative Fourier ringing without renormalizing so knot calibration
    # matches detector_psf_from_oversampled (preserving sum ~ oversampling ** 2).
    return np.ascontiguousarray(np.clip(convolved, 0.0, None), dtype=np.float64)


def magnitude_to_flux(magnitude: np.ndarray | float, zero_point: float = 25.0) -> np.ndarray:
    """Convert instrumental magnitude to flux in ADU."""
    return 10.0 ** (0.4 * (zero_point - np.asarray(magnitude)))


def flux_to_magnitude(flux: np.ndarray | float, zero_point: float = 25.0) -> np.ndarray:
    """Convert positive flux in ADU to instrumental magnitude."""
    return zero_point - 2.5 * np.log10(np.clip(np.asarray(flux), 1e-30, None))


def moffat_fwhm(alpha: float, beta: float) -> float:
    """Analytic FWHM in pixels for psf ~ (1 + r^2 / alpha^2)^(-beta)."""
    return float(2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0))


def calculate_hfr(psf_array: np.ndarray, oversampling: int = 1) -> float:
    """Calculate Half-Flux Radius (HFR) of a PSF array in detector pixels."""
    y, x = np.indices(psf_array.shape)
    cy, cx = (psf_array.shape[0] - 1) / 2.0, (psf_array.shape[1] - 1) / 2.0
    r = np.hypot(x - cx, y - cy) / float(oversampling)
    r_rounded = np.round(r.ravel(), 12)
    flux_flat = np.asarray(psf_array, dtype=float).ravel()
    uniq_r, inv = np.unique(r_rounded, return_inverse=True)
    radial_flux = np.bincount(inv, weights=flux_flat)
    cumulative_flux = np.cumsum(radial_flux)
    if cumulative_flux.size == 0 or cumulative_flux[-1] <= 0:
        return float(np.nan)
    cumulative_flux /= cumulative_flux[-1]
    hit_idx = int(np.searchsorted(cumulative_flux, 0.5, side="left"))
    if hit_idx <= 0:
        return float(uniq_r[0])
    if hit_idx >= len(cumulative_flux):
        return float(uniq_r[-1])
    if cumulative_flux[hit_idx] <= 0.5 + 1e-12:
        return float(uniq_r[hit_idx])
    f0 = float(cumulative_flux[hit_idx - 1])
    f1 = float(cumulative_flux[hit_idx])
    r0 = float(uniq_r[hit_idx - 1])
    r1 = float(uniq_r[hit_idx])
    return float(r0 + (0.5 - f0) / max(f1 - f0, 1e-12) * (r1 - r0))


def generate_synthetic_star(
    truth_psf: np.ndarray,
    flux: float,
    dx: float,
    dy: float,
    background: float,
    stamp_size: int,
    oversampling: int,
    rng: np.random.Generator,
    gain: float = 1.0,
    read_noise: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one noisy detector-resolution star from an oversampled pixel-integrated PSF."""
    model_psf = detector_psf_from_oversampled(
        truth_psf, dx, dy, (stamp_size, stamp_size), oversampling, renormalize=False
    )
    expected = np.clip(flux * model_psf + background, 0.0, None)
    poisson_electrons = rng.poisson(expected * gain)
    gain_safe = max(gain, 1e-12)
    image = poisson_electrons.astype(np.float32) / gain_safe
    if read_noise > 0:
        image += rng.normal(0.0, read_noise / gain_safe, size=expected.shape).astype(np.float32)
    return image, model_psf.astype(np.float32)


# ============================================================================
# 2. BACKGROUND, CENTROIDS & WEIGHTED PSF FITTING
# ============================================================================


def local_background(star: np.ndarray, border: int = 3) -> tuple[float, float]:
    """Compute robust border median and MAD-scaled noise dispersion."""
    return local_background_border(star, border=border)


def estimate_background(
    img: np.ndarray, cx: float, cy: float, inner_radius: float = 7.0
) -> tuple[float, float]:
    """Estimate background median and MAD outside `inner_radius`."""
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - cx, yy - cy)
    vals = np.asarray(img)[rr >= inner_radius]
    vals = vals[np.isfinite(vals)]
    if vals.size < 10:
        finite = np.asarray(img)[np.isfinite(img)]
        if finite.size == 0:
            return 0.0, 1.0
        return float(np.median(finite)), float(np.std(finite) + 1.0)
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    sigma = max(mad, 1.0)
    clipped = vals[np.abs(vals - med) < 3.0 * sigma]
    if clipped.size == 0:
        clipped = vals
    c_med = float(np.median(clipped))
    c_mad = 1.4826 * float(np.median(np.abs(clipped - c_med)))
    return c_med, float(max(1.0, c_mad))


def estimate_centroid(
    img: np.ndarray, n_iter: int | None = None, win: int | None = None
) -> tuple[float, float, float]:
    """Subpixel quadratic peak interpolation centroid relative to stamp center."""
    del n_iter, win
    bg, _ = local_background(img)
    data = np.clip(np.asarray(img, dtype=float) - bg, 0.0, None)
    y0, x0 = np.unravel_index(np.argmax(data), data.shape)
    c_x, c_y = (data.shape[1] - 1) / 2.0, (data.shape[0] - 1) / 2.0

    if y0 == 0 or y0 == data.shape[0] - 1 or x0 == 0 or x0 == data.shape[1] - 1:
        return float(x0 - c_x), float(y0 - c_y), bg

    zx_m, zx, zx_p = data[y0, x0 - 1], data[y0, x0], data[y0, x0 + 1]
    zy_m, zy, zy_p = data[y0 - 1, x0], data[y0, x0], data[y0 + 1, x0]

    denom_x = 2.0 * (zx_m - 2.0 * zx + zx_p)
    denom_y = 2.0 * (zy_m - 2.0 * zy + zy_p)
    dx = (zx_m - zx_p) / denom_x if abs(denom_x) > 1e-12 else 0.0
    dy = (zy_m - zy_p) / denom_y if abs(denom_y) > 1e-12 else 0.0
    dx = float(np.clip(dx, -0.5, 0.5))
    dy = float(np.clip(dy, -0.5, 0.5))
    return float((x0 + dx) - c_x), float((y0 + dy) - c_y), bg


def compute_parameter_covariance(result) -> tuple[np.ndarray, np.ndarray]:
    """Extract formal parameter covariance C = chi2_red * (J^T J)^(-1)."""
    jac = result.jac
    hess = jac.T @ jac
    ndof = len(result.fun) - len(result.x)
    reduced_chi2 = float(np.sum(result.fun**2) / ndof) if ndof > 0 else 1.0
    try:
        cov = np.linalg.inv(hess) * reduced_chi2
        param_errors = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        cov = np.full((hess.shape[0], hess.shape[0]), np.nan)
        param_errors = np.full(hess.shape[0], np.nan)
    return cov, param_errors


def fit_psf_classical(
    image: np.ndarray, psf_model: np.ndarray, read_noise_std: float = 5.0, gain: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Fit a detector-resolution PSF template with Fourier shifts and Jacobian errors."""
    img = np.asarray(image, dtype=float)
    if img.size == 0 or not np.any(np.isfinite(img)):
        fg, xg, yg, bg = float("nan"), 0.0, 0.0, 0.0
    else:
        gain_safe = max(float(gain), 1e-12)
        variance = np.maximum(img, 0.0) / gain_safe + (float(read_noise_std) / gain_safe) ** 2
        sigma = np.sqrt(np.maximum(variance, 1.0))
        xg, yg, bg = estimate_centroid(img)
        xg = float(np.clip(xg, -1.499, 1.499))
        yg = float(np.clip(yg, -1.499, 1.499))
        fg = max(float(np.sum(img - bg)), 1.0)

    if not np.all(np.isfinite([fg, xg, yg, bg])):
        return (
            np.full(4, np.nan),
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            False,
        )

    def residuals(params: np.ndarray) -> np.ndarray:
        flux, dx, dy, bkg = params
        shifted = fourier_shift_2d(psf_model, dy, dx)
        return ((img - (flux * shifted + bkg)) / sigma).ravel()

    try:
        result = least_squares(
            residuals,
            [fg, xg, yg, bg],
            bounds=([0.0, -1.5, -1.5, -np.inf], [np.inf, 1.5, 1.5, np.inf]),
            method="trf",
        )
        cov, errors = compute_parameter_covariance(result)
        return result.x, errors, cov, bool(result.success)
    except Exception:
        return (
            np.full(4, np.nan),
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            False,
        )


def fit_psf_oversampled_with_errors(
    image: np.ndarray,
    psf_over: np.ndarray,
    oversampling: int,
    read_noise_std: float = 5.0,
    gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Fit an oversampled PSF template with pixel integration and scaled covariance."""
    img = np.asarray(image, dtype=float)
    if img.size == 0 or not np.any(np.isfinite(img)):
        return (
            np.full(4, np.nan),
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            False,
            float("nan"),
        )
    xg, yg, bg = estimate_centroid(img)
    xg = float(np.clip(xg, -1.499, 1.499))
    yg = float(np.clip(yg, -1.499, 1.499))
    fg = max(float(np.sum(img - bg)), 1.0)
    _, bg_sigma = local_background(img)
    gain_safe = max(float(gain), 1e-12)

    def _build_sigma(flux_est: float, dx_est: float, dy_est: float, bg_est: float) -> np.ndarray:
        psf_est = detector_psf_from_oversampled(
            psf_over, dx_est, dy_est, img.shape, oversampling, renormalize=False
        )
        bg_var = max(
            float(bg_sigma) ** 2,
            np.maximum(float(bg_est), 0.0) / gain_safe + (float(read_noise_std) / gain_safe) ** 2,
        )
        var = np.clip(max(float(flux_est), 0.0) * psf_est, 0.0, None) / gain_safe + bg_var
        return np.sqrt(np.maximum(var, 1.0))

    init_bg_var = max(
        float(bg_sigma) ** 2,
        np.maximum(float(bg), 0.0) / gain_safe + (float(read_noise_std) / gain_safe) ** 2,
    )
    sigma_weights = np.sqrt(np.maximum(np.clip(img - bg, 0.0, None) / gain_safe + init_bg_var, 1.0))

    def residuals(params: np.ndarray) -> np.ndarray:
        flux, dx, dy, bkg = params
        model_psf = detector_psf_from_oversampled(
            psf_over, dx, dy, img.shape, oversampling, renormalize=False
        )
        return ((img - (flux * model_psf + bkg)) / sigma_weights).ravel()

    bounds = ([0.0, -1.5, -1.5, -np.inf], [np.inf, 1.5, 1.5, np.inf])
    if not np.all(np.isfinite([fg, xg, yg, bg])):
        return (
            np.full(4, np.nan),
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            False,
            float("nan"),
        )
    # Freeze weights inside each solve (2-step IRLS) so trial flux does not shrink variance
    try:
        pass1 = least_squares(residuals, [fg, xg, yg, bg], bounds=bounds, method="trf")
        sigma_weights = _build_sigma(*pass1.x)
        result = least_squares(residuals, pass1.x, bounds=bounds, method="trf")
        cov, errors = compute_parameter_covariance(result)
        rms = float(np.sqrt(np.mean(residuals(result.x) ** 2)))
        return result.x, errors, cov, bool(result.success), rms
    except Exception:
        return (
            np.full(4, np.nan),
            np.full(4, np.nan),
            np.full((4, 4), np.nan),
            False,
            float("nan"),
        )


def fit_reference_star(
    star: np.ndarray,
    initial_psf: np.ndarray,
    oversampling: int,
    gain: float = 1.0,
    read_noise: float = 3.0,
) -> StarMeasurement:
    """Fit one reference star cutout against an oversampled ePSF template."""
    params, errors, _, success, rms = fit_psf_oversampled_with_errors(
        star, initial_psf, oversampling, read_noise, gain
    )
    return StarMeasurement(
        x=0.0,
        y=0.0,
        flux=float(params[0]),
        dx=float(params[1]),
        dy=float(params[2]),
        background=float(params[3]),
        flux_err=float(errors[0]),
        dx_err=float(errors[1]),
        dy_err=float(errors[2]),
        bg_err=float(errors[3]),
        cost=np.nan,
        success=success,
        residual_rms=rms,
    )


# ============================================================================
# 3. EMPIRICAL OVERSAMPLED ePSF DRIZZLE, BOOTSTRAP & CLASSICAL BASELINE
# ============================================================================


def drizzle_single_star(
    img: np.ndarray, params: Sequence[float], size: int, oversampling: int
) -> tuple[np.ndarray, np.ndarray]:
    """Subpixel bilinear drizzle splatting for a single star observation."""
    fine_shape = (size * oversampling, size * oversampling)
    center_fine = (fine_shape[0] - 1) / 2.0
    center_det = (size - 1) / 2.0
    accum = np.zeros(fine_shape, dtype=np.float64)
    weight = np.zeros(fine_shape, dtype=np.float64)
    yy, xx = np.mgrid[0:size, 0:size]

    flux, dx, dy, bkg = params[:4]
    if flux <= 1e-6:
        return accum.astype(np.float32), weight.astype(np.float32)

    norm = (np.asarray(img, dtype=float) - bkg) / flux
    yfine = center_fine + (yy - center_det - dy) * oversampling
    xfine = center_fine + (xx - center_det - dx) * oversampling
    y0 = np.floor(yfine).astype(int)
    x0 = np.floor(xfine).astype(int)
    fy = yfine - y0
    fx = xfine - x0

    for oy, ox, w in (
        (0, 0, (1 - fy) * (1 - fx)),
        (0, 1, (1 - fy) * fx),
        (1, 0, fy * (1 - fx)),
        (1, 1, fy * fx),
    ):
        yi, xi = y0 + oy, x0 + ox
        valid = (yi >= 0) & (yi < fine_shape[0]) & (xi >= 0) & (xi < fine_shape[1])
        np.add.at(accum, (yi[valid], xi[valid]), (norm * w)[valid])
        np.add.at(weight, (yi[valid], xi[valid]), w[valid])

    return accum.astype(np.float32), weight.astype(np.float32)


def build_oversampled_empirical(
    stars: Sequence[np.ndarray],
    fitted_params: Sequence[Sequence[float]],
    size: int,
    oversampling: int,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Stack single-star subpixel drizzles into a normalized oversampled empirical ePSF."""
    accum = None
    weight = None
    for img, p in zip(stars, fitted_params, strict=False):
        a, w = drizzle_single_star(img, p, size, oversampling)
        if accum is None:
            accum, weight = a, w
        else:
            accum += a
            weight += w

    if accum is None or weight is None:
        raise RuntimeError("No stars provided to build_oversampled_empirical.")

    result = np.zeros_like(accum)
    good = weight > 1e-8
    result[good] = accum[good] / weight[good]
    if fallback is not None:
        result[~good] = fallback[~good]
    result = np.clip(result, 0.0, None)
    result /= max(float(result.sum()), 1e-30)
    return result.astype(np.float32)


def measure_psf_core_offset(
    psf: np.ndarray,
    oversampling: int | None = None,
    core_radius_px: float = 1.5,
) -> tuple[float, float]:
    """Measure `(shift_x, shift_y)` in grid pixels needed to center PSF core on `(size-1)/2`."""
    arr = np.clip(np.asarray(psf, dtype=np.float64), 0.0, None)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3 or float(arr.sum()) <= 1e-30:
        return 0.0, 0.0
    yy, xx = np.indices(arr.shape)
    tx = (arr.shape[1] - 1) / 2.0
    ty = (arr.shape[0] - 1) / 2.0
    r_core = (
        max(2.0, float(core_radius_px) * float(oversampling))
        if oversampling is not None and int(oversampling) >= 1
        else max(2.0, min(arr.shape) / 6.0)
    )
    r_core2 = r_core * r_core
    py0, px0 = np.unravel_index(int(np.argmax(arr)), arr.shape)
    cx, cy = float(px0), float(py0)
    for _ in range(3):
        in_core = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r_core2
        core_w = np.where(in_core, arr, 0.0)
        wsum = float(core_w.sum())
        if wsum <= 1e-30:
            break
        cx = float((xx * core_w).sum() / wsum)
        cy = float((yy * core_w).sum() / wsum)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return 0.0, 0.0
    return float(tx - cx), float(ty - cy)


def center_psf(
    psf: np.ndarray,
    tolerance: float = 1e-6,
    oversampling: int | None = None,
    core_radius_px: float = 1.5,
) -> np.ndarray:
    """Center an oversampled PSF on its core centroid at `(size - 1) / 2` via Fourier shift."""
    arr = np.asarray(psf, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return arr.copy()
    pad = max(8, arr.shape[0] // 2)

    for _ in range(2):
        work = np.clip(np.asarray(arr, dtype=np.float64), 0.0, None)
        if float(work.sum()) <= 1e-30:
            return arr.copy()
        shift_x, shift_y = measure_psf_core_offset(
            work, oversampling=oversampling, core_radius_px=core_radius_px
        )
        if max(abs(shift_x), abs(shift_y)) <= tolerance:
            return arr.copy()

        padded = np.pad(work, pad_width=pad, mode="constant", constant_values=0.0)
        shifted_pad = fourier_shift_2d(padded, shift_y, shift_x)
        shifted = shifted_pad[pad : pad + arr.shape[0], pad : pad + arr.shape[1]]
        shifted = np.clip(shifted, 0.0, None)
        shifted /= max(float(shifted.sum()), 1e-30)
        arr = shifted.astype(np.float32)
    return arr


def bootstrap_epsf_variance(
    accums: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    n_boot: int = 50,
    seed: int | None = None,
) -> np.ndarray | None:
    """Estimate pixel-wise ePSF variance via bootstrap resampling of reference stars."""
    if n_boot < 0 or n_boot == 1:
        raise ValueError(f"n_boot must be 0 or >= 2; got {n_boot}.")
    if n_boot == 0:
        return None
    if n_boot < 2:
        raise ValueError(f"n_boot must be 0 or >= 2; got {n_boot}.")
    n_stars = len(accums)
    a_arr = np.asarray(accums, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    ever_covered = np.any(w_arr > 1e-8, axis=0)
    a_all = np.sum(a_arr, axis=0)
    w_all = np.sum(w_arr, axis=0)
    ref_psf = np.zeros_like(a_all, dtype=np.float64)
    ref_sum = 0.0
    if np.any(ever_covered):
        ref_psf[ever_covered] = np.clip(a_all[ever_covered] / w_all[ever_covered], 0.0, None)
        ref_sum = float(ref_psf.sum())
        if ref_sum > 0.0:
            ref_psf /= ref_sum

    rng = np.random.default_rng(seed) if seed is not None else None
    boot_psfs = []

    for _ in range(n_boot):
        idx = (
            rng.integers(0, n_stars, size=n_stars)
            if rng is not None
            else np.random.randint(0, n_stars, size=n_stars)
        )
        a_b = np.sum(a_arr[idx], axis=0)
        w_b = np.sum(w_arr[idx], axis=0)
        good = w_b > 1e-8
        psf_b = np.full_like(a_b, np.nan, dtype=np.float64)
        if np.any(good):
            vals = np.clip(a_b[good] / w_b[good], 0.0, None)
            total = float(vals.sum())
            ref_mass = float(ref_psf[good].sum()) if ref_sum > 0.0 else 1.0
            if total > 0.0 and ref_mass > 1e-12:
                psf_b[good] = vals * (ref_mass / total)
            elif total == 0.0 and np.all(ref_psf[good] <= 1e-12):
                psf_b[good] = 0.0
        boot_psfs.append(psf_b)

    boot_arr = np.asarray(boot_psfs, dtype=np.float64)
    valid_counts = np.sum(np.isfinite(boot_arr), axis=0)
    var_map = np.full(a_arr.shape[1:], np.nan, dtype=np.float32)
    enough = ever_covered & (valid_counts >= 2)
    if np.any(enough):
        with np.errstate(invalid="ignore"):
            var_map[enough] = np.nanvar(boot_arr[:, enough], axis=0).astype(np.float32)
    return var_map


def classical_stack_psf(
    stars: Sequence[np.ndarray], centroids: Sequence[tuple[float, float, float]]
) -> np.ndarray:
    """Build a detector-resolution empirical PSF seed using Fourier alignment."""
    aligned = []
    for img, (dx, dy, bg) in zip(stars, centroids, strict=False):
        recentered = fourier_shift_2d(np.asarray(img, dtype=float) - bg, -dy, -dx)
        recentered = np.clip(recentered, 0.0, None)
        flux = float(recentered.sum())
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
    return (psf / max(float(psf.sum()), 1e-30)).astype(np.float32)


def build_empirical_psf(
    stars: Sequence[np.ndarray],
    size: int | None = None,
    n_bootstrap: int = 2,
    read_noise_std: float = 5.0,
    gain: float = 1.0,
) -> tuple[np.ndarray, list[tuple[float, ...]]]:
    """Build a classical detector-resolution empirical ePSF baseline."""
    del size
    centroids = [estimate_centroid(img) for img in stars]
    psf = classical_stack_psf(stars, centroids)
    params: list[tuple[float, ...]] = []

    for _ in range(n_bootstrap):
        aligned, params = [], []
        for img in stars:
            p, _, _, ok = fit_psf_classical(img, psf, read_noise_std, gain=gain)
            flux, dx, dy, bkg = p
            if (not ok) or (not np.all(np.isfinite(p))) or flux <= 1e-3:
                continue
            params.append(tuple(float(v) for v in p))
            recentered = fourier_shift_2d(np.asarray(img, dtype=float) - bkg, -dy, -dx)
            recentered = np.clip(recentered, 0.0, None)
            total = float(recentered.sum())
            if total > 0:
                aligned.append(recentered / total)

        if len(aligned) < 3:
            break

        arr = np.asarray(aligned)
        med = np.median(arr, axis=0)
        mad = 1.4826 * np.median(np.abs(arr - med), axis=0)
        good = np.abs(arr - med) <= 4.0 * np.maximum(mad, 1e-8)
        psf = np.nanmean(np.where(good, arr, np.nan), axis=0)
        psf = np.nan_to_num(psf, nan=0.0)
        psf = np.clip(psf, 0.0, None)
        psf /= max(float(psf.sum()), 1e-30)

    return psf.astype(np.float32), params


# ============================================================================
# 4. SPATIALLY CONDITIONED NEURAL REGULARIZER & MATCHED OUTER REFINEMENT
# ============================================================================


class SpatialResidualPSF(nn.Module):
    """CoordConv residual regularizer conditioned on normalized detector coordinates [-1, 1]."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, psf: torch.Tensor, x_map: torch.Tensor, y_map: torch.Tensor) -> torch.Tensor:
        network_input = torch.cat([psf, x_map, y_map], dim=1)
        return 0.15 * torch.tanh(self.net(network_input))


def _detector_psf_batch_torch(
    psf_over: torch.Tensor,
    dx_t: torch.Tensor,
    dy_t: torch.Tensor,
    stamp_size: int,
    oversampling: int,
) -> torch.Tensor:
    """Zero-padded differentiable PyTorch forward model matching detector_psf_from_oversampled."""
    batch_size, _, side, _ = psf_over.shape
    pad = max(4, int(oversampling) * 2)
    padded = torch.nn.functional.pad(psf_over, (pad, pad, pad, pad))
    p_side = padded.shape[-1]
    ky = torch.fft.fftfreq(p_side, device=psf_over.device, dtype=psf_over.dtype).view(
        1, 1, p_side, 1
    )
    kx = torch.fft.rfftfreq(p_side, device=psf_over.device, dtype=psf_over.dtype).view(
        1, 1, 1, p_side // 2 + 1
    )
    phase = torch.exp(
        -2j * np.pi * (ky * (dy_t * float(oversampling)) + kx * (dx_t * float(oversampling)))
    )
    shifted_pad = torch.fft.irfft2(torch.fft.rfft2(padded) * phase, s=(p_side, p_side))
    shifted = shifted_pad[..., pad : pad + side, pad : pad + side]
    binned = shifted.reshape(batch_size, 1, stamp_size, oversampling, stamp_size, oversampling).sum(
        dim=(3, 5)
    )
    return binned.clamp_min(0.0)


def build_prepixel_empirical_base(
    init_base: np.ndarray,
    usable_stars: np.ndarray,
    fitted_params: Sequence[Sequence[float]],
    stamp_size: int,
    oversampling: int,
    device: str,
    steps: int = 45,
    lr: float = 0.06,
) -> np.ndarray:
    """Fit a smooth global pre-pixel oversampled base PSF using exact detector projection."""
    log_base = (
        torch.log(torch.tensor(init_base, dtype=torch.float32, device=device).clamp_min(1e-12))[
            None, None
        ]
        .clone()
        .detach()
        .requires_grad_(True)
    )
    dx_t = torch.tensor(
        [float(p[1]) for p in fitted_params], dtype=torch.float32, device=device
    ).view(-1, 1, 1, 1)
    dy_t = torch.tensor(
        [float(p[2]) for p in fitted_params], dtype=torch.float32, device=device
    ).view(-1, 1, 1, 1)
    target_det = torch.tensor(
        np.stack(
            [
                (np.asarray(s, dtype=float) - float(p[3])) / max(float(p[0]), 1e-6)
                for s, p in zip(usable_stars, fitted_params, strict=False)
            ]
        ),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(1)
    peak_scale = 1.0 / max(float(target_det.max().item()) ** 2, 1e-8)

    opt = torch.optim.Adam([log_base], lr=lr)
    batch_size = len(usable_stars)
    for _ in range(steps):
        opt.zero_grad()
        base_psf = torch.softmax(log_base.view(1, -1), dim=-1).view_as(log_base)
        pred_det = _detector_psf_batch_torch(
            base_psf.expand(batch_size, -1, -1, -1), dx_t, dy_t, stamp_size, oversampling
        )
        data_loss = (pred_det - target_det).square().mean() * peak_scale
        gx = log_base[..., 1:] - log_base[..., :-1]
        gy = log_base[..., 1:, :] - log_base[..., :-1, :]
        smooth_loss = gx.square().mean() + gy.square().mean()
        loss = data_loss + 2e-3 * smooth_loss
        loss.backward()
        opt.step()

    with torch.no_grad():
        res = (
            torch.softmax(log_base.view(1, -1), dim=-1)
            .view_as(log_base)[0, 0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    return center_psf(res, oversampling=oversampling)


def train_spatially_conditioned_regularizer(
    current_base_psf: np.ndarray,
    usable_stars: np.ndarray,
    fitted_params: Sequence[Sequence[float]],
    star_coords: Sequence[tuple[float, float]],
    image_shape: tuple[int, int],
    oversampling: int,
    epochs: int = 250,
    learning_rate: float = 1e-3,
    device: str | None = None,
    channels: int = 32,
) -> tuple[SpatialResidualPSF, list[float], list[np.ndarray], list[np.ndarray]]:
    """Train SpatialResidualPSF via differentiable detector projection and compute drizzle maps."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1; got {epochs}.")
    resolved_device = resolve_torch_device(device)
    model = SpatialResidualPSF(channels=channels).to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    ny_det, nx_det = image_shape
    size = usable_stars.shape[1]

    accums: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    u_norms: list[float] = []
    v_norms: list[float] = []
    dx_vals: list[float] = []
    dy_vals: list[float] = []
    det_targets: list[np.ndarray] = []
    for star, p, (sx, sy) in zip(usable_stars, fitted_params, star_coords, strict=False):
        acc, wt = drizzle_single_star(star, p, size, oversampling)
        accums.append(acc)
        weights.append(wt)
        u_norms.append((float(sx) / (nx_det / 2.0)) - 1.0)
        v_norms.append((float(sy) / (ny_det / 2.0)) - 1.0)
        dx_vals.append(float(p[1]))
        dy_vals.append(float(p[2]))
        det_targets.append((np.asarray(star, dtype=float) - float(p[3])) / max(float(p[0]), 1e-6))

    base_t = (
        torch.tensor(current_base_psf, dtype=torch.float32, device=resolved_device)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    target_det = torch.tensor(
        np.asarray(det_targets), dtype=torch.float32, device=resolved_device
    ).unsqueeze(1)
    dx_t = torch.tensor(np.asarray(dx_vals), dtype=torch.float32, device=resolved_device).view(
        -1, 1, 1, 1
    )
    dy_t = torch.tensor(np.asarray(dy_vals), dtype=torch.float32, device=resolved_device).view(
        -1, 1, 1, 1
    )
    u_t = torch.tensor(np.asarray(u_norms), dtype=torch.float32, device=resolved_device).view(
        -1, 1, 1, 1
    )
    v_t = torch.tensor(np.asarray(v_norms), dtype=torch.float32, device=resolved_device).view(
        -1, 1, 1, 1
    )

    batch_size = target_det.shape[0]
    chunk_size = min(batch_size, 8)
    peak_scale = 1.0 / max(float(target_det.max().item()) ** 2, 1e-8)
    history: list[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        epoch_loss_t = torch.zeros((), dtype=torch.float64, device=resolved_device)
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            cur_bs = end - start
            frac = float(cur_bs) / float(batch_size)
            base_chunk = base_t.expand(cur_bs, -1, -1, -1)
            u_chunk = u_t[start:end].expand(-1, -1, base_t.shape[2], base_t.shape[3])
            v_chunk = v_t[start:end].expand(-1, -1, base_t.shape[2], base_t.shape[3])
            correction = model(base_chunk, u_chunk, v_chunk)

            predicted_over = base_chunk * torch.exp(correction)
            sums = predicted_over.sum(dim=(2, 3), keepdim=True).clamp_min(1e-12)
            predicted_over = predicted_over / sums
            predicted_det = _detector_psf_batch_torch(
                predicted_over, dx_t[start:end], dy_t[start:end], size, oversampling
            )

            data_loss = (predicted_det - target_det[start:end]).square().sum(
                dim=(1, 2, 3)
            ).mean() * peak_scale
            reg_loss = correction.square().mean()

            cgx = correction[..., 1:] - correction[..., :-1]
            cgy = correction[..., 1:, :] - correction[..., :-1, :]
            smooth_loss = cgx.square().mean() + cgy.square().mean()

            chunk_loss = (data_loss + 1e-3 * reg_loss + 1e-1 * smooth_loss) * frac
            chunk_loss.backward()
            epoch_loss_t = epoch_loss_t + chunk_loss.detach().to(torch.float64)

        optimizer.step()
        history.append(float(epoch_loss_t.item()))

    model.eval()
    return model, history, accums, weights


def get_local_neural_psf(
    model: SpatialResidualPSF,
    base_psf: np.ndarray,
    x_coord: float,
    y_coord: float,
    nx_det: int,
    ny_det: int,
    device: str | None = None,
) -> np.ndarray:
    """Evaluate the spatially conditioned oversampled ePSF at detector position (x, y)."""
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    if device is not None:
        requested = resolve_torch_device(device)
        if torch.device(requested).type != model_device.type:
            raise ValueError(
                f"Requested device {requested!r} does not match model device {model_device.type!r}."
            )
    target_device = model_device
    model_was_training = model.training
    model.eval()
    try:
        u_norm = (float(x_coord) / (nx_det / 2.0)) - 1.0
        v_norm = (float(y_coord) / (ny_det / 2.0)) - 1.0

        base_t = torch.tensor(base_psf, dtype=torch.float32, device=target_device)[None, None]
        u_map = torch.full_like(base_t, u_norm)
        v_map = torch.full_like(base_t, v_norm)

        with torch.no_grad():
            correction = model(base_t, u_map, v_map)
            result = base_t * torch.exp(correction)
            result = result / result.sum(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    finally:
        if model_was_training:
            model.train()
    return result[0, 0].cpu().numpy().astype(np.float32)


def validation_loss(
    stars: Sequence[np.ndarray],
    coords: Sequence[tuple[float, float]],
    base_psf: np.ndarray,
    model: SpatialResidualPSF,
    image_shape: tuple[int, int],
    oversampling: int,
    gain: float,
    read_noise: float,
    device: str | None,
) -> tuple[float, int]:
    """Evaluate mean squared reduced fit residuals and successful fit count on held-out stars."""
    scores = []
    ny, nx = image_shape[0], image_shape[1]
    for star, (x, y) in zip(stars, coords, strict=False):
        if not np.all(np.isfinite(star)):
            continue
        local_psf = get_local_neural_psf(model, base_psf, float(x), float(y), nx, ny, device)
        _, _, _, ok, rms = fit_psf_oversampled_with_errors(
            star, local_psf, oversampling, read_noise, gain
        )
        if ok and np.isfinite(rms):
            scores.append(rms * rms)
    if not scores:
        return float(np.inf), 0
    return float(np.mean(scores)), len(scores)


def build_neural_epsf(
    train_stars: np.ndarray,
    train_coords: Sequence[tuple[float, float]] | np.ndarray,
    image_shape: tuple[int, int],
    val_stars: np.ndarray | None = None,
    val_coords: Sequence[tuple[float, float]] | np.ndarray | None = None,
    oversampling: int = 4,
    iterations: int = 3,
    epochs: int = 250,
    learning_rate: float = 1e-3,
    gain: float = 1.0,
    read_noise: float = 3.0,
    max_residual_rms: float = 3.0,
    device: str | None = None,
    verbose: bool = True,
    channels: int = 32,
    initial_alpha: float | None = None,
    n_boot: int = 50,
    seed: int | None = None,
) -> tuple[np.ndarray, SpatialResidualPSF, dict[str, Any]]:
    """Iteratively build and validate a matched (best_base_psf, best_model) neural ePSF pair."""
    resolved_device = resolve_torch_device(device)
    train_arr = np.asarray(train_stars, dtype=np.float32)
    if len(train_arr) != len(train_coords):
        raise ValueError(
            f"train_stars ({len(train_arr)}) and train_coords ({len(train_coords)}) "
            "must have the same length."
        )
    if (val_stars is None) != (val_coords is None):
        raise ValueError("val_stars and val_coords must either both be provided or both be None.")
    if val_stars is not None and val_coords is not None and len(val_stars) != len(val_coords):
        raise ValueError(
            f"val_stars ({len(val_stars)}) and val_coords ({len(val_coords)}) "
            "must have the same length."
        )
    if n_boot < 0 or n_boot == 1:
        raise ValueError(f"n_boot must be 0 or >= 2; got {n_boot}.")
    if len(train_arr) < 3:
        raise InsufficientReferenceStarsError(
            f"Need at least 3 reference stars to build neural ePSF; got {len(train_arr)}."
        )
    if train_arr.ndim != 3 or train_arr.shape[1] < 3 or train_arr.shape[1] != train_arr.shape[2]:
        raise ValueError(
            f"train_stars must have shape (N, stamp, stamp) with stamp >= 3; got {train_arr.shape}."
        )
    if val_stars is not None:
        val_arr = np.asarray(val_stars, dtype=np.float32)
        bad_nonempty = len(val_arr) > 0 and (
            val_arr.ndim != 3 or val_arr.shape[1:] != train_arr.shape[1:]
        )
        bad_empty = (
            len(val_arr) == 0 and val_arr.ndim == 3 and val_arr.shape[1:] != train_arr.shape[1:]
        )
        if bad_nonempty or bad_empty:
            got_shape = val_arr.shape[1:] if val_arr.ndim >= 2 else val_arr.shape
            raise ValueError(
                f"val_stars stamp shape {got_shape} must match train_stars stamp shape "
                f"{train_arr.shape[1:]}."
            )
    size = train_arr.shape[1]
    alpha = 1.5 if initial_alpha is None else max(float(initial_alpha), 0.5)
    current = make_oversampled_moffat(size, oversampling, alpha=alpha, beta=3.0)

    best_model: SpatialResidualPSF | None = None
    best_base_psf: np.ndarray | None = None
    best_central_psf: np.ndarray | None = None
    best_score = float(np.inf)
    best_n_ok = -1
    best_measurements: list[StarMeasurement] = []

    history: list[dict[str, Any]] = []
    variance_map: np.ndarray | None = None

    for it in range(iterations):
        fitted, usable_stars, usable_coords, measurements = [], [], [], []
        for star, (x, y) in zip(train_arr, train_coords, strict=False):
            if not np.all(np.isfinite(star)):
                continue
            m = fit_reference_star(star, current, oversampling, gain, read_noise)
            m.x = float(x)
            m.y = float(y)
            if (
                not m.success
                or not np.isfinite(m.residual_rms)
                or m.flux <= 1e-6
                or m.residual_rms > max_residual_rms
            ):
                continue
            fitted.append((m.flux, m.dx, m.dy, m.background, m.residual_rms))
            usable_stars.append(star)
            usable_coords.append((float(x), float(y)))
            measurements.append(m)

        if len(usable_stars) < 3:
            if best_model is not None and best_base_psf is not None:
                logger.warning(
                    "Iteration %d retained only %d usable stars (<3); returning best validated "
                    "candidate from earlier iteration.",
                    it + 1,
                    len(usable_stars),
                )
                break
            raise InsufficientReferenceStarsError("Too few usable reference stars.")

        usable_arr = np.asarray(usable_stars, dtype=np.float32)
        base_for_this_iter = build_prepixel_empirical_base(
            current,
            usable_arr,
            fitted,
            stamp_size=size,
            oversampling=oversampling,
            device=resolved_device,
        )

        # Re-fit star subpixel shifts/fluxes against the refined pre-pixel base before training
        refit_params, refit_stars, refit_coords, refit_meas = [], [], [], []
        for star, (x, y) in zip(usable_arr, usable_coords, strict=False):
            m = fit_reference_star(star, base_for_this_iter, oversampling, gain, read_noise)
            m.x = float(x)
            m.y = float(y)
            if (
                m.success
                and np.isfinite(m.residual_rms)
                and m.residual_rms <= max_residual_rms
                and m.flux > 1e-6
            ):
                refit_params.append((m.flux, m.dx, m.dy, m.background, m.residual_rms))
                refit_stars.append(star)
                refit_coords.append((float(x), float(y)))
                refit_meas.append(m)

        if len(refit_stars) < 3:
            if best_model is not None and best_base_psf is not None:
                logger.warning(
                    "Iteration %d refit retained only %d usable stars (<=RMS=%.2f); returning "
                    "best validated candidate from earlier iteration.",
                    it + 1,
                    len(refit_stars),
                    max_residual_rms,
                )
                break
            raise InsufficientReferenceStarsError(
                f"Refit against base PSF retained only {len(refit_stars)} stars "
                f"within max_residual_rms={max_residual_rms}."
            )

        fitted = refit_params
        usable_arr = np.asarray(refit_stars, dtype=np.float32)
        usable_coords = refit_coords
        measurements = refit_meas

        model, neural_history, accums, weights = train_spatially_conditioned_regularizer(
            base_for_this_iter,
            usable_arr,
            fitted,
            usable_coords,
            image_shape,
            oversampling,
            epochs=epochs,
            learning_rate=learning_rate,
            device=resolved_device,
            channels=channels,
        )

        if val_stars is not None and val_coords is not None and len(val_stars) > 0:
            score, n_ok = validation_loss(
                val_stars,
                val_coords,
                base_for_this_iter,
                model,
                image_shape,
                oversampling,
                gain,
                read_noise,
                resolved_device,
            )
        else:
            score, n_ok = validation_loss(
                train_arr,
                train_coords,
                base_for_this_iter,
                model,
                image_shape,
                oversampling,
                gain,
                read_noise,
                resolved_device,
            )

        central = get_local_neural_psf(
            model,
            base_for_this_iter,
            image_shape[1] / 2.0,
            image_shape[0] / 2.0,
            image_shape[1],
            image_shape[0],
            resolved_device,
        )
        central = center_psf(central, oversampling=oversampling)

        history.append(
            {
                "iteration": it + 1,
                "n_used": len(usable_arr),
                "n_val_ok": int(n_ok),
                "validation_score": float(score),
                "neural_final_loss": float(neural_history[-1]),
            }
        )

        if (
            np.isfinite(score)
            and n_ok > 0
            and ((n_ok > best_n_ok) or (n_ok == best_n_ok and score <= best_score))
        ):
            best_score = score
            best_n_ok = n_ok
            best_model = model
            best_base_psf = base_for_this_iter
            best_central_psf = central
            best_measurements = measurements
            variance_map = bootstrap_epsf_variance(accums, weights, n_boot=n_boot, seed=seed)

        current = central

        if verbose:
            label = "validation" if val_stars is not None and len(val_stars) > 0 else "training"
            logger.info(
                "Neural ePSF iteration %d/%d: used=%d, %s score=%.6g (n_ok=%d), best=%.6g",
                it + 1,
                iterations,
                len(usable_arr),
                label,
                score,
                n_ok,
                best_score,
            )

    if best_model is None or best_base_psf is None:
        raise NoValidatedPSFError(
            "Neural ePSF builder failed to produce a valid finite validation fit."
        )

    info: dict[str, Any] = {
        "history": history,
        "measurements": best_measurements,
        "best_validation_score": float(best_score),
        "best_validation_n_ok": int(best_n_ok),
        "variance_map": variance_map,
        "best_central_psf": best_central_psf,
        "device": resolved_device,
        "oversampling": int(oversampling),
        "stamp_size": int(size),
        "exact_grid_shape": (int(size) * int(oversampling), int(size) * int(oversampling)),
    }
    return best_base_psf, best_model, info


def select_reference_stars_daophot(
    data: np.ndarray,
    x: Sequence[float],
    y: Sequence[float],
    flux: Sequence[float],
    stamp_size: int = 25,
    n_stars: int = 30,
    min_separation: float = 20.0,
    saturation: float | None = None,
    sharpness_range: tuple[float, float] = (1.02, 4.5),
    max_roundness: float = 0.3,
) -> list[tuple[int, int, float, float, float, float, float]]:
    """Select bright, isolated, morphologically vetted reference stars directly from arrays."""
    if stamp_size < 5 or stamp_size % 2 == 0:
        raise ValueError(f"stamp_size must be an odd integer >= 5; got {stamp_size}.")
    ny, nx = data.shape
    half = stamp_size // 2
    all_coords = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    selected: list[tuple[int, int, float, float, float, float, float]] = []

    order = sorted(range(len(all_coords)), key=lambda idx: float(flux[idx]), reverse=True)
    for idx in order:
        xi, yi, fi = float(x[idx]), float(y[idx]), float(flux[idx])
        xi_i, yi_i = int(round(xi)), int(round(yi))
        if xi_i - half < 0 or xi_i + half >= nx or yi_i - half < 0 or yi_i + half >= ny:
            continue
        cutout = data[yi_i - half : yi_i + half + 1, xi_i - half : xi_i + half + 1]
        if not np.all(np.isfinite(cutout)):
            continue
        if saturation is not None and float(np.max(cutout)) >= saturation:
            continue
        sharpness, roundness = calculate_star_morphology(cutout)
        if not (sharpness_range[0] <= sharpness <= sharpness_range[1]):
            continue
        if abs(roundness) > max_roundness:
            continue
        dists = np.hypot(all_coords[:, 0] - xi, all_coords[:, 1] - yi)
        dists[idx] = np.inf
        if np.any(dists < min_separation):
            continue
        selected.append((xi_i, yi_i, fi, sharpness, roundness, xi, yi))
        if len(selected) >= n_stars:
            break

    return selected
