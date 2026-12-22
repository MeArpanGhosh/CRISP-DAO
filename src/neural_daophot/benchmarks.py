"""Synthetic aberration, RMS sensitivity, ablation, spatial & crowding benchmark suites."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from neural_daophot.io_utils import sanitize_for_json
from neural_daophot.neural_epsf import (
    SpatialResidualPSF,
    build_empirical_psf,
    build_neural_epsf,
    calculate_hfr,
    configure_reproducibility,
    detector_psf_from_oversampled,
    fit_psf_classical,
    fit_psf_oversampled_with_errors,
    flux_to_magnitude,
    fourier_shift_2d,
    generate_synthetic_star,
    get_local_neural_psf,
    local_background,
    magnitude_to_flux,
    make_oversampled_moffat,
    moffat_fwhm,
)

logger = logging.getLogger(__name__)

DEFAULT_MAG_BINS: tuple[tuple[float, float], ...] = (
    (10.0, 12.0),
    (12.0, 14.0),
    (14.0, 16.0),
    (16.0, 18.0),
    (18.0, 20.0),
)


def stratified_reference_indices(
    truth: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    max_mag: float,
    n_ref: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n_ref reference stars stratified across bright magnitude bins."""
    bright = train_idx[np.asarray(truth)[train_idx, 0] < max_mag]
    if len(bright) == 0:
        return np.array([], dtype=int)
    if len(bright) <= n_ref:
        return np.asarray(bright, dtype=int)

    selected: list[int] = []
    bright_labels = labels[bright]
    unique_bins = np.unique(bright_labels)
    for k in unique_bins:
        pool = bright[bright_labels == k]
        n_k = max(1, int(round(n_ref * len(pool) / float(len(bright)))))
        n_k = min(n_k, len(pool))
        selected.extend(rng.choice(pool, size=n_k, replace=False).tolist())

    sel_arr = np.asarray(selected, dtype=int)
    if len(sel_arr) > n_ref:
        if n_ref >= len(unique_bins):
            # Keep 1 representative from every eligible bin before trimming excess
            kept = [int(sel_arr[np.flatnonzero(labels[sel_arr] == k)[0]]) for k in unique_bins]
            remaining = np.setdiff1d(sel_arr, kept)
            extra = rng.choice(remaining, size=n_ref - len(kept), replace=False)
            sel_arr = np.concatenate([kept, extra])
        else:
            sel_arr = rng.choice(sel_arr, size=n_ref, replace=False)
    elif len(sel_arr) < n_ref:
        leftover = np.setdiff1d(bright, sel_arr)
        n_extra = min(n_ref - len(sel_arr), len(leftover))
        if n_extra > 0:
            extra = rng.choice(leftover, size=n_extra, replace=False)
            sel_arr = np.concatenate([sel_arr, extra])
    return np.asarray(sel_arr, dtype=int)


def generate_aberrated_dataset(
    n_per_bin: int = 200,
    magnitude_bins: Sequence[tuple[float, float]] = DEFAULT_MAG_BINS,
    stamp_size: int = 21,
    oversampling: int = 4,
    zero_point: float = 25.0,
    background: float = 30.0,
    gain: float = 1.0,
    read_noise: float = 3.0,
    base_alpha: float = 1.5,
    beta: float = 3.0,
    seed: int = 42,
    detector_shape: tuple[int, int] = (2048, 2048),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate spatially varying radial optical aberration across a 2-D focal plane."""
    rng = np.random.default_rng(seed)
    stars, truth, labels = [], [], []
    ny, nx = detector_shape

    for bin_index, (m_min, m_max) in enumerate(magnitude_bins):
        mags = rng.uniform(m_min, m_max, n_per_bin)
        for mag in mags:
            flux = float(magnitude_to_flux(mag, zero_point))
            x_c = float(rng.uniform(0, nx))
            y_c = float(rng.uniform(0, ny))
            dx = float(rng.uniform(-1.0, 1.0))
            dy = float(rng.uniform(-1.0, 1.0))

            u_norm = (x_c / (nx / 2.0)) - 1.0
            v_norm = (y_c / (ny / 2.0)) - 1.0
            aberration = 0.35 * (u_norm**2 + v_norm**2)
            local_alpha = base_alpha + aberration

            truth_psf = make_oversampled_moffat(stamp_size, oversampling, local_alpha, beta)
            image, _ = generate_synthetic_star(
                truth_psf, flux, dx, dy, background, stamp_size, oversampling, rng, gain, read_noise
            )
            stars.append(image)
            truth.append((float(mag), flux, dx, dy, background, x_c, y_c, local_alpha))
            labels.append(bin_index)

    return (
        np.asarray(stars, dtype=np.float32),
        np.asarray(truth, dtype=np.float64),
        np.asarray(labels, dtype=int),
    )


def _summarize_magnitude_bins(
    labels: np.ndarray,
    dmag: np.ndarray,
    mag_err: np.ndarray,
    centroid_err: np.ndarray,
    recovered_hfr: np.ndarray,
    d_hfr: np.ndarray,
    success: np.ndarray,
    magnitude_bins: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Aggregate photometry and morphology error metrics across magnitude bins."""
    rows: list[dict[str, Any]] = []
    for k, (mmin, mmax) in enumerate(magnitude_bins):
        bin_mask = labels == k
        mask = bin_mask & np.isfinite(dmag)
        dm = dmag[mask]
        cerr = centroid_err[mask]
        hfr_arr = recovered_hfr[mask]
        dh = d_hfr[mask]
        rows.append(
            {
                "bin": f"{mmin:.0f}-{mmax:.0f}",
                "N": int(mask.sum()),
                "bias_mag": float(np.mean(dm)) if len(dm) else float(np.nan),
                "scatter_mag": float(np.std(dm, ddof=1)) if len(dm) > 1 else float(np.nan),
                "median_abs_dmag": float(np.median(np.abs(dm))) if len(dm) else float(np.nan),
                "mean_mag_err": float(np.mean(mag_err[mask])) if mask.any() else float(np.nan),
                "mean_centroid_err": (
                    float(np.mean(cerr[np.isfinite(cerr)]))
                    if np.any(np.isfinite(cerr))
                    else float(np.nan)
                ),
                "mean_hfr": (
                    float(np.mean(hfr_arr[np.isfinite(hfr_arr)]))
                    if np.any(np.isfinite(hfr_arr))
                    else float(np.nan)
                ),
                "mean_d_hfr": (float(np.nanmean(dh)) if np.any(np.isfinite(dh)) else float(np.nan)),
                "std_d_hfr": (
                    float(np.nanstd(dh)) if np.sum(np.isfinite(dh)) > 1 else float(np.nan)
                ),
                "fit_success_rate": float(np.mean(success[bin_mask])) if bin_mask.any() else 0.0,
            }
        )
    return rows


def evaluate_pooled_photometry(
    stars: np.ndarray,
    truth: np.ndarray,
    epsf: np.ndarray,
    spatial_model: SpatialResidualPSF | None,
    oversampling: int,
    gain: float,
    read_noise: float,
    zero_point: float,
    image_shape: tuple[int, int],
    device: str | None = None,
    field_coord_cols: tuple[int, int] = (5, 6),
) -> dict[str, Any]:
    """Compute pooled bias, scatter, fractional flux error, and centroid error."""
    ny_det, nx_det = image_shape
    n_stars = len(stars)
    fitted_flux = np.full(n_stars, np.nan)
    centroid_err = np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)

    for i, star in enumerate(stars):
        if spatial_model is not None:
            cx, cy = truth[i, field_coord_cols[0]], truth[i, field_coord_cols[1]]
            local_epsf = get_local_neural_psf(
                spatial_model, epsf, float(cx), float(cy), nx_det, ny_det, device
            )
        else:
            local_epsf = epsf
        params, _, _, ok, _ = fit_psf_oversampled_with_errors(
            star, local_epsf, oversampling, read_noise, gain
        )
        fitted_flux[i] = params[0]
        success[i] = bool(ok and np.isfinite(params[0]) and params[0] > 0)
        if success[i]:
            centroid_err[i] = np.hypot(params[1] - truth[i, 2], params[2] - truth[i, 3])

    true_mag = truth[:, 0]
    true_flux = truth[:, 1]
    valid = (
        success
        & np.isfinite(fitted_flux)
        & (fitted_flux > 0)
        & np.isfinite(true_flux)
        & (true_flux > 0)
    )
    dmag = np.full(n_stars, np.nan)
    dmag[valid] = flux_to_magnitude(fitted_flux[valid], zero_point) - true_mag[valid]
    frac_flux_err = np.full(n_stars, np.nan)
    frac_flux_err[valid] = (fitted_flux[valid] - true_flux[valid]) / true_flux[valid]

    return {
        "N": int(n_stars),
        "fit_success_rate": float(np.mean(success)) if n_stars else float(np.nan),
        "bias_mag": float(np.nanmean(dmag)) if np.any(valid) else float(np.nan),
        "scatter_mag": float(np.nanstd(dmag[valid], ddof=1)) if valid.sum() > 1 else float(np.nan),
        "mean_frac_flux_error": (
            float(np.nanmean(frac_flux_err)) if np.any(valid) else float(np.nan)
        ),
        "std_frac_flux_error": (
            float(np.nanstd(frac_flux_err[valid])) if valid.sum() > 1 else float(np.nan)
        ),
        "mean_centroid_err": (
            float(np.nanmean(centroid_err[valid & np.isfinite(centroid_err)]))
            if np.any(valid & np.isfinite(centroid_err))
            else float(np.nan)
        ),
    }


def evaluate_synthetic_photometry(
    stars: np.ndarray,
    truth: np.ndarray,
    labels: np.ndarray,
    base_epsf: np.ndarray,
    spatial_model: SpatialResidualPSF | None,
    oversampling: int,
    gain: float,
    read_noise: float,
    magnitude_bins: Sequence[tuple[float, float]],
    zero_point: float,
    image_shape: tuple[int, int],
    device: str | None = None,
    moffat_beta: float = 3.0,
):
    """Evaluate oversampled neural ePSF photometry across magnitude bins."""
    ny_det, nx_det = image_shape
    n_stars = len(stars)
    fitted_flux = np.full(n_stars, np.nan)
    fitted_mag = np.full(n_stars, np.nan)
    flux_err = np.full(n_stars, np.nan)
    mag_err = np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)
    centroid_err = np.full(n_stars, np.nan)
    recovered_hfr = np.full(n_stars, np.nan)
    fit_rms = np.full(n_stars, np.nan)

    for i, star in enumerate(stars):
        if spatial_model is not None:
            local_epsf = get_local_neural_psf(
                spatial_model, base_epsf, truth[i, 5], truth[i, 6], nx_det, ny_det, device
            )
        else:
            local_epsf = base_epsf

        params, errs, _, ok, rms = fit_psf_oversampled_with_errors(
            star, local_epsf, oversampling, read_noise, gain
        )
        fitted_flux[i] = params[0]
        flux_err[i] = errs[0]
        success[i] = bool(ok and np.isfinite(params[0]) and params[0] > 0)

        if success[i]:
            fit_rms[i] = rms
            centroid_err[i] = np.hypot(params[1] - truth[i, 2], params[2] - truth[i, 3])
            recovered_hfr[i] = calculate_hfr(local_epsf, oversampling)
            fitted_mag[i] = float(flux_to_magnitude(params[0], zero_point))
            mag_err[i] = 1.08574 * (errs[0] / params[0])

    dmag = fitted_mag - truth[:, 0]
    true_alpha = truth[:, 7] if truth.shape[1] > 7 else np.full(n_stars, np.nan)
    stamp_size = int(stars.shape[-1])
    true_hfr = np.array(
        [
            calculate_hfr(
                make_oversampled_moffat(stamp_size, oversampling, float(a), moffat_beta),
                oversampling,
            )
            if np.isfinite(a)
            else np.nan
            for a in true_alpha
        ],
        dtype=float,
    )
    d_hfr = recovered_hfr - true_hfr
    rows = _summarize_magnitude_bins(
        labels, dmag, mag_err, centroid_err, recovered_hfr, d_hfr, success, magnitude_bins
    )
    return rows, fitted_flux, fitted_mag, flux_err, mag_err, success, dmag, fit_rms


def evaluate_classical_photometry(
    stars: np.ndarray,
    truth: np.ndarray,
    labels: np.ndarray,
    psf: np.ndarray,
    read_noise: float,
    magnitude_bins: Sequence[tuple[float, float]],
    zero_point: float,
    gain: float = 1.0,
    moffat_beta: float = 3.0,
):
    """Evaluate classical detector-resolution empirical ePSF photometry baseline."""
    n_stars = len(stars)
    gain_safe = max(float(gain), 1e-12)
    fitted_flux = np.full(n_stars, np.nan)
    fitted_mag = np.full(n_stars, np.nan)
    flux_err = np.full(n_stars, np.nan)
    mag_err = np.full(n_stars, np.nan)
    success = np.zeros(n_stars, dtype=bool)
    centroid_err = np.full(n_stars, np.nan)
    recovered_hfr = np.full(n_stars, np.nan)
    fit_rms = np.full(n_stars, np.nan)
    base_hfr = calculate_hfr(psf, oversampling=1)

    for i, star in enumerate(stars):
        try:
            params, errs, _, ok = fit_psf_classical(star, psf, read_noise, gain=gain_safe)
            flux, dx, dy, bkg = params
            shifted = fourier_shift_2d(psf, dy, dx)
            _, bg_sigma = local_background(star)
            bg_var = max(
                float(bg_sigma) ** 2,
                np.maximum(float(bkg), 0.0) / gain_safe + (float(read_noise) / gain_safe) ** 2,
            )
            variance = np.clip(flux * shifted, 0.0, None) / gain_safe + bg_var
            residual = (star - (flux * shifted + bkg)) / np.sqrt(np.maximum(variance, 1.0))

            fitted_flux[i] = flux
            flux_err[i] = errs[0]
            success[i] = bool(ok and np.isfinite(flux) and flux > 0)

            if success[i]:
                fit_rms[i] = float(np.sqrt(np.mean(residual**2)))
                centroid_err[i] = np.hypot(dx - truth[i, 2], dy - truth[i, 3])
                recovered_hfr[i] = base_hfr
                fitted_mag[i] = float(flux_to_magnitude(flux, zero_point))
                mag_err[i] = 1.08574 * (errs[0] / flux)
        except Exception:
            continue

    dmag = fitted_mag - truth[:, 0]
    true_alpha = truth[:, 7] if truth.shape[1] > 7 else np.full(n_stars, np.nan)
    stamp_size = int(stars.shape[-1])
    true_hfr = np.array(
        [
            calculate_hfr(make_oversampled_moffat(stamp_size, 1, float(a), moffat_beta), 1)
            if np.isfinite(a)
            else np.nan
            for a in true_alpha
        ],
        dtype=float,
    )
    d_hfr = recovered_hfr - true_hfr
    rows = _summarize_magnitude_bins(
        labels, dmag, mag_err, centroid_err, recovered_hfr, d_hfr, success, magnitude_bins
    )
    return rows, fitted_flux, fitted_mag, flux_err, mag_err, success, dmag, fit_rms


def make_classical_vs_neural_diagnostic(
    path: str | Path,
    truth: np.ndarray,
    test_idx: np.ndarray,
    neural_dmag: np.ndarray,
    neural_rms: np.ndarray,
    classical_dmag: np.ndarray,
    classical_rms: np.ndarray,
) -> None:
    """Save held-out residual RMS and magnitude error comparison plot."""
    fig = Figure(figsize=(13, 4.5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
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
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def make_synthetic_diagnostic(
    path: str | Path,
    truth_psf: np.ndarray,
    recovered_psf: np.ndarray,
    truth: np.ndarray,
    test_idx: np.ndarray,
    dmag: np.ndarray,
    stamp: int,
    oversampling: int,
) -> None:
    """Save 4-panel synthetic PSF recovery diagnostic."""
    detector_truth = detector_psf_from_oversampled(
        truth_psf, 0.0, 0.0, (stamp, stamp), oversampling, renormalize=True
    )
    detector_rec = detector_psf_from_oversampled(
        recovered_psf, 0.0, 0.0, (stamp, stamp), oversampling, renormalize=True
    )
    fine_resid = recovered_psf - truth_psf
    rmse = float(np.sqrt(np.mean(fine_resid**2)))

    fig = Figure(figsize=(17, 4.2))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)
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
    axes[3].set_ylabel(r"$\Delta m=m_{fit}-m_{true}$")
    axes[3].set_title("Held-out test photometry")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


def save_seed_summary(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "bin",
        "N",
        "bias_mag",
        "scatter_mag",
        "median_abs_dmag",
        "mean_mag_err",
        "mean_centroid_err",
        "mean_hfr",
        "mean_d_hfr",
        "std_d_hfr",
        "fit_success_rate",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_reference_table(path: str | Path, measurements) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["flux", "dx", "dy", "background", "cost", "success", "residual_rms"]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for m in measurements:
            row = asdict(m)
            writer.writerow({k: row[k] for k in fields})


def _validate_benchmark_artifact_paths(entries: list[tuple[str, Path]]) -> None:
    """Reject non-file destinations, file-ancestors, or paths aliasing each other."""
    for label, path in entries:
        if path.exists() and not path.is_file():
            raise ValueError(f"Benchmark output {label} ({path}) exists and is not a regular file.")
        for ancestor in path.parents:
            if ancestor.exists() and not ancestor.is_dir():
                raise ValueError(
                    f"Benchmark output {label} ({path}) has non-directory ancestor ({ancestor})."
                )
    for i, (label_a, path_a) in enumerate(entries):
        res_a = path_a.resolve()
        for label_b, path_b in entries[i + 1 :]:
            res_b = path_b.resolve()
            if res_a == res_b or (path_a.exists() and path_b.exists() and path_a.samefile(path_b)):
                raise ValueError(
                    f"Benchmark output path collision: {label_a} ({path_a}) and "
                    f"{label_b} ({path_b}) refer to the same file."
                )
            if res_a in res_b.parents or res_b in res_a.parents:
                raise ValueError(
                    f"Benchmark output path conflict: {label_a} ({path_a}) and "
                    f"{label_b} ({path_b}) cannot serve as both file and directory."
                )


def _prepare_synthetic_benchmark_state(args: argparse.Namespace) -> dict[str, Any]:
    """Generate synthetic dataset, splits, reference selection, and classical baseline once."""
    if (
        args.train_per_bin <= 0
        or args.test_per_bin <= 0
        or args.val_per_bin < 0
        or (args.train_per_bin + args.val_per_bin + args.test_per_bin > args.n_per_bin)
    ):
        raise ValueError(
            "Invalid split counts: train_per_bin + val_per_bin + test_per_bin must be "
            f"<= n_per_bin ({args.n_per_bin}) with positive train/test counts."
        )
    configure_reproducibility(args.seed, device=getattr(args, "device", None))
    detector_shape = (2048, 2048)

    stars, truth, labels = generate_aberrated_dataset(
        n_per_bin=args.n_per_bin,
        stamp_size=args.stamp,
        oversampling=args.oversampling,
        zero_point=args.zero_point,
        background=args.background,
        gain=args.gain,
        read_noise=args.read_noise,
        base_alpha=args.moffat_alpha,
        beta=args.moffat_beta,
        seed=args.seed,
        detector_shape=detector_shape,
    )

    rng = np.random.default_rng(args.seed)
    train_idx_list, val_idx_list, test_idx_list = [], [], []
    for k in np.unique(labels):
        idx = np.where(labels == k)[0].copy()
        rng.shuffle(idx)
        train_idx_list.extend(idx[: args.train_per_bin])
        val_idx_list.extend(idx[args.train_per_bin : args.train_per_bin + args.val_per_bin])
        test_idx_list.extend(
            idx[
                args.train_per_bin + args.val_per_bin : args.train_per_bin
                + args.val_per_bin
                + args.test_per_bin
            ]
        )

    train_idx = np.asarray(train_idx_list, dtype=int)
    val_idx = np.asarray(val_idx_list, dtype=int)
    test_idx = np.asarray(test_idx_list, dtype=int)

    reference_idx = stratified_reference_indices(
        truth, labels, train_idx, args.reference_max_mag, args.reference_stars, rng
    )
    if len(reference_idx) < 3:
        raise RuntimeError(
            f"Only {len(reference_idx)} reference stars (< mag {args.reference_max_mag}); "
            "need at least 3 to build empirical and neural ePSFs."
        )

    classical_psf, _ = build_empirical_psf(
        stars[reference_idx], n_bootstrap=2, read_noise_std=args.read_noise, gain=args.gain
    )
    class_rows, _, _, _, _, _, class_dmag, class_rms = evaluate_classical_photometry(
        stars[test_idx],
        truth[test_idx],
        labels[test_idx],
        classical_psf,
        args.read_noise,
        DEFAULT_MAG_BINS,
        args.zero_point,
        gain=args.gain,
        moffat_beta=args.moffat_beta,
    )
    return {
        "detector_shape": detector_shape,
        "stars": stars,
        "truth": truth,
        "labels": labels,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "reference_idx": reference_idx,
        "class_rows": class_rows,
        "class_dmag": class_dmag,
        "class_rms": class_rms,
    }


def _run_synthetic_benchmark_single(
    args: argparse.Namespace,
    prepared_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one synthetic aberration experiment and export optional diagnostic outputs."""
    from neural_daophot.neural_epsf import InsufficientReferenceStarsError, NoValidatedPSFError

    state = (
        prepared_state if prepared_state is not None else _prepare_synthetic_benchmark_state(args)
    )
    detector_shape = state["detector_shape"]
    stars = state["stars"]
    truth = state["truth"]
    labels = state["labels"]
    val_idx = state["val_idx"]
    test_idx = state["test_idx"]
    reference_idx = state["reference_idx"]
    class_rows = state["class_rows"]
    class_dmag = state["class_dmag"]
    class_rms = state["class_rms"]
    ref_mags = truth[reference_idx, 0]

    configure_reproducibility(args.seed, device=getattr(args, "device", None))

    sweep_tag = getattr(args, "results_tag", "")
    seed_suffix = f"_seed{args.seed}" if getattr(args, "n_seeds", 1) > 1 else ""
    res_path = Path(args.results)
    json_path = res_path.with_name(f"{res_path.stem}{sweep_tag}{seed_suffix}_metadata.json")
    artifact_entries: list[tuple[str, Path]] = [("metadata JSON", json_path)]
    if not sweep_tag:
        artifact_entries.insert(0, ("results CSV", res_path))
    diag_path: str | None = None
    if args.diagnostics:
        diag_raw = Path(args.diagnostic)
        diag_ext = diag_raw.suffix or ".png"
        diag_path = str(diag_raw.with_name(f"{diag_raw.stem}{sweep_tag}{seed_suffix}{diag_ext}"))
        artifact_entries.append(("diagnostic plot", Path(diag_path)))
    _validate_benchmark_artifact_paths(artifact_entries)

    allow_neural_failure = bool(getattr(args, "allow_neural_failure", False))
    neural_error: str | None = None
    test_rows: list[dict[str, Any]] = []
    neural_dmag = np.full(len(test_idx), np.nan, dtype=float)
    neural_rms = np.full(len(test_idx), np.nan, dtype=float)
    variance_map: np.ndarray | None = None
    try:
        base_epsf, spatial_model, info = build_neural_epsf(
            stars[reference_idx],
            truth[reference_idx, 5:7],
            detector_shape,
            val_stars=stars[val_idx] if len(val_idx) > 0 else None,
            val_coords=truth[val_idx, 5:7] if len(val_idx) > 0 else None,
            oversampling=args.oversampling,
            iterations=args.iterations,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            gain=args.gain,
            read_noise=args.read_noise,
            device=args.device,
            max_residual_rms=args.max_residual_rms,
            channels=args.channels,
            seed=args.seed,
        )
        test_rows, _, _, _, _, _, neural_dmag, neural_rms = evaluate_synthetic_photometry(
            stars[test_idx],
            truth[test_idx],
            labels[test_idx],
            base_epsf,
            spatial_model,
            args.oversampling,
            args.gain,
            args.read_noise,
            DEFAULT_MAG_BINS,
            args.zero_point,
            detector_shape,
            args.device,
            moffat_beta=args.moffat_beta,
        )
        if not any(
            int(r.get("N", 0)) > 0 and np.isfinite(r.get("bias_mag", np.nan)) for r in test_rows
        ):
            raise NoValidatedPSFError("All held-out neural PSF fits failed.")
        variance_map = info.get("variance_map")
    except (InsufficientReferenceStarsError, NoValidatedPSFError, RuntimeError) as exc:
        if not allow_neural_failure:
            raise
        neural_error = str(exc)

    psf_uncertainty_rms = (
        float(np.sqrt(np.nanmean(variance_map))) if variance_map is not None else float("nan")
    )
    if args.diagnostics and diag_path is not None and neural_error is None:
        make_classical_vs_neural_diagnostic(
            diag_path,
            truth,
            test_idx,
            neural_dmag,
            neural_rms,
            class_dmag,
            class_rms,
        )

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
            "max_residual_rms": args.max_residual_rms,
        },
        "psf_uncertainty_rms": psf_uncertainty_rms,
        "neural_error": neural_error,
        "results": {
            "neural_photometry": test_rows,
            "classical_photometry": class_rows,
        },
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(sanitize_for_json(metadata), fh, indent=4, allow_nan=False)

    return {
        "test_summary": test_rows,
        "classical_summary": class_rows,
        "neural_error": neural_error,
    }


def run_synthetic_benchmark(args: argparse.Namespace) -> dict[str, Any] | None:
    """Run multi-seed spatially varying synthetic aberration benchmark."""
    n_seeds = max(int(args.n_seeds), 1)
    base_seed = int(args.seed)
    res_path = Path(args.results)
    diag_raw = Path(args.diagnostic)
    if args.diagnostics and diag_raw.exists() and not diag_raw.is_file():
        raise ValueError(
            f"Benchmark output diagnostic path ({diag_raw}) exists and is not a regular file."
        )
    diag_ext = diag_raw.suffix or ".png"
    planned_entries: list[tuple[str, Path]] = [("results CSV", res_path)]
    meta_targets: list[Path] = []
    diag_targets: list[Path] = []
    for i in range(n_seeds):
        seed = base_seed + i
        seed_suffix = f"_seed{seed}" if n_seeds > 1 else ""
        meta_dst = res_path.with_name(f"{res_path.stem}{seed_suffix}_metadata.json")
        meta_targets.append(meta_dst)
        planned_entries.append((f"seed {seed} metadata JSON", meta_dst))
        if args.diagnostics:
            diag_dst = diag_raw.with_name(f"{diag_raw.stem}{seed_suffix}{diag_ext}")
            diag_targets.append(diag_dst)
            planned_entries.append((f"seed {seed} diagnostic plot", diag_dst))
    _validate_benchmark_artifact_paths(planned_entries)

    res_path.parent.mkdir(parents=True, exist_ok=True)
    if args.diagnostics:
        diag_raw.parent.mkdir(parents=True, exist_ok=True)

    seed_rows: list[dict[str, Any]] = []
    last_result = None

    with tempfile.TemporaryDirectory(prefix=".bench_stage_", dir=res_path.parent) as res_stage:
        with tempfile.TemporaryDirectory(
            prefix=".diag_stage_",
            dir=diag_raw.parent if args.diagnostics else res_stage,
        ) as diag_stage:
            staged_res = Path(res_stage) / res_path.name
            staged_diag = Path(diag_stage) / diag_raw.name
            for i in range(n_seeds):
                seed = base_seed + i
                run_args = argparse.Namespace(**vars(args))
                run_args.seed = seed
                run_args.results = str(staged_res)
                run_args.diagnostic = str(staged_diag)
                logger.info("RANDOM-SEED RUN %d/%d: seed=%d", i + 1, n_seeds, seed)
                last_result = _run_synthetic_benchmark_single(run_args)
                for row in last_result["test_summary"]:
                    seed_rows.append({"seed": seed, "method": "neural", **row})
                for row in last_result["classical_summary"]:
                    seed_rows.append({"seed": seed, "method": "classical", **row})

            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for row in seed_rows:
                grouped.setdefault((row["method"], row["bin"]), []).append(row)

            for method in ("classical", "neural"):
                logger.info("Summary (%s):", method)
                for mmin, mmax in DEFAULT_MAG_BINS:
                    key = (method, f"{mmin:.0f}-{mmax:.0f}")
                    vals = grouped.get(key, [])
                    if not vals:
                        continue
                    bias = np.asarray([r["bias_mag"] for r in vals], dtype=float)
                    scatter = np.asarray([r["scatter_mag"] for r in vals], dtype=float)
                    logger.info(
                        "  %s: bias=%+.5f +/- %.5f, scatter=%.5f +/- %.5f",
                        key[1],
                        np.nanmean(bias),
                        np.nanstd(bias),
                        np.nanmean(scatter),
                        np.nanstd(scatter),
                    )
            save_seed_summary(str(staged_res), seed_rows)
            for i, meta_dst in enumerate(meta_targets):
                seed = base_seed + i
                seed_suffix = f"_seed{seed}" if n_seeds > 1 else ""
                meta_src = Path(res_stage) / f"{res_path.stem}{seed_suffix}_metadata.json"
                os.replace(meta_src, meta_dst)
            for i, diag_dst in enumerate(diag_targets):
                seed = base_seed + i
                seed_suffix = f"_seed{seed}" if n_seeds > 1 else ""
                diag_src = Path(diag_stage) / f"{diag_raw.stem}{seed_suffix}{diag_ext}"
                if diag_src.exists():
                    os.replace(diag_src, diag_dst)
            os.replace(staged_res, res_path)
    print(f"Saved synthetic benchmark results: {args.results}")
    return last_result


def _publish_staged_artifacts(pairs: Sequence[tuple[Path, Path]]) -> None:
    """Publish staged benchmark artifacts atomically once a sweep succeeds."""
    for src, dst in pairs:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)


def _sweep_method_rows(
    base_fields: dict[str, Any],
    result: dict[str, Any],
    n_params_neural: int | None = None,
) -> list[dict[str, Any]]:
    """Summarize neural and classical magnitude-bin metrics for one sweep candidate."""
    out: list[dict[str, Any]] = []
    for method, key in (("neural", "test_summary"), ("classical", "classical_summary")):
        bias_vals = [r["bias_mag"] for r in result[key] if np.isfinite(r["bias_mag"])]
        scat_vals = [r["scatter_mag"] for r in result[key] if np.isfinite(r["scatter_mag"])]
        row = dict(base_fields)
        if n_params_neural is not None:
            row["n_parameters"] = n_params_neural if method == "neural" else 0
        row.update(
            {
                "method": method,
                "mean_bias_mag": float(np.mean(bias_vals)) if bias_vals else float(np.nan),
                "mean_scatter_mag": float(np.mean(scat_vals)) if scat_vals else float(np.nan),
            }
        )
        out.append(row)
    return out


def _run_staged_sweep(
    args: argparse.Namespace,
    values: Sequence[Any],
    csv_suffix: str,
    csv_label: str,
    tag_fn: Any,
    meta_label_fn: Any,
    attr_name: str,
    stage_prefix: str,
    failure_prefix: str,
    log_label: str,
    include_n_params: bool = False,
) -> tuple[Path, list[dict[str, Any]]]:
    """Run a parameter sweep in a staging directory and publish artifacts only if accepted."""
    res_path = Path(args.results)
    csv_path = res_path.with_name(res_path.stem + csv_suffix)
    meta_targets = [
        (meta_label_fn(val), res_path.with_name(f"{res_path.stem}{tag_fn(val)}_metadata.json"))
        for val in values
    ]
    _validate_benchmark_artifact_paths([(csv_label, csv_path)] + meta_targets)
    shared_state = _prepare_synthetic_benchmark_state(args)
    res_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    n_succeeded = 0
    last_exc: Exception | None = None
    with tempfile.TemporaryDirectory(prefix=stage_prefix, dir=res_path.parent) as stage_dir:
        staged_base = Path(stage_dir) / res_path.name
        staged_csv = Path(stage_dir) / csv_path.name
        staged_metas: list[tuple[Path, Path]] = []
        for val, (_, meta_dst) in zip(values, meta_targets, strict=False):
            tag = tag_fn(val)
            run_args = argparse.Namespace(**vars(args))
            setattr(run_args, attr_name, val)
            run_args.n_seeds = 1
            run_args.diagnostics = False
            run_args.results = str(staged_base)
            run_args.results_tag = tag
            run_args.allow_neural_failure = True
            n_params = (
                sum(p.numel() for p in SpatialResidualPSF(channels=val).parameters())
                if include_n_params
                else None
            )
            base_fields = {("channels" if include_n_params else attr_name): val}
            try:
                result = _run_synthetic_benchmark_single(run_args, prepared_state=shared_state)
                staged_meta = Path(stage_dir) / f"{staged_base.stem}{tag}_metadata.json"
                staged_metas.append((staged_meta, meta_dst))
                has_usable = any(
                    int(r.get("N", 0)) > 0 and np.isfinite(r.get("bias_mag", np.nan))
                    for r in result.get("test_summary", [])
                )
                if result.get("neural_error"):
                    last_exc = RuntimeError(result["neural_error"])
                    logger.warning(
                        "%s %s failed (neural): %s", log_label, val, result["neural_error"]
                    )
                elif not has_usable:
                    last_exc = RuntimeError(
                        f"{log_label} {val} produced zero usable held-out neural fits."
                    )
                    logger.warning("%s %s had zero usable held-out neural fits.", log_label, val)
                else:
                    n_succeeded += 1
            except RuntimeError as exc:
                last_exc = exc
                logger.warning("%s %s failed: %s", log_label, val, exc)
                class_rows = list(shared_state.get("class_rows", []))
                staged_meta = Path(stage_dir) / f"{staged_base.stem}{tag}_metadata.json"
                fail_meta: dict[str, Any] = {
                    "benchmark_seed": args.seed,
                    "neural_hyperparameters": {
                        "epochs": run_args.epochs,
                        "learning_rate": run_args.learning_rate,
                        "max_residual_rms": run_args.max_residual_rms,
                    },
                    "psf_uncertainty_rms": float("nan"),
                    "neural_error": str(exc),
                    "results": {
                        "neural_photometry": [],
                        "classical_photometry": class_rows,
                    },
                }
                if "truth" in shared_state and "reference_idx" in shared_state:
                    ref_mags = shared_state["truth"][shared_state["reference_idx"], 0]
                    fail_meta.update(
                        {
                            "detector_shape": shared_state.get("detector_shape"),
                            "oversampling": run_args.oversampling,
                            "stamp_size": run_args.stamp,
                            "reference_star_count": int(len(shared_state["reference_idx"])),
                            "reference_magnitude_distribution": {
                                f"{mmin:.0f}-{mmax:.0f}": int(
                                    np.sum((ref_mags >= mmin) & (ref_mags < mmax))
                                )
                                for mmin, mmax in DEFAULT_MAG_BINS
                            },
                            "reference_magnitude_mean": float(ref_mags.mean()),
                            "reference_magnitude_median": float(np.median(ref_mags)),
                            "reference_magnitude_range": [
                                float(ref_mags.min()),
                                float(ref_mags.max()),
                            ],
                        }
                    )
                with open(staged_meta, "w", encoding="utf-8") as fh:
                    json.dump(sanitize_for_json(fail_meta), fh, indent=4, allow_nan=False)
                staged_metas.append((staged_meta, meta_dst))
                synth_result = {
                    "test_summary": [],
                    "classical_summary": class_rows,
                    "neural_error": str(exc),
                }
                rows.extend(_sweep_method_rows(base_fields, synth_result, n_params_neural=n_params))
                continue
            rows.extend(_sweep_method_rows(base_fields, result, n_params_neural=n_params))

        if n_succeeded == 0:
            raise RuntimeError(f"{failure_prefix}; last error: {last_exc}") from last_exc
        save_seed_summary(str(staged_csv), rows)
        _publish_staged_artifacts([*staged_metas, (staged_csv, csv_path)])
    return csv_path, rows


def run_rms_sensitivity_scan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Sweep max_residual_rms rejection thresholds and export CSV comparison."""
    scan_path, rows = _run_staged_sweep(
        args=args,
        values=(1.5, 2.0, 3.0, 4.0, 5.0),
        csv_suffix="_rms_sensitivity.csv",
        csv_label="RMS sensitivity CSV",
        tag_fn=lambda thr: f"_rms{thr:.1f}",
        meta_label_fn=lambda thr: f"RMS {thr:.1f} metadata JSON",
        attr_name="max_residual_rms",
        stage_prefix=".rms_stage_",
        failure_prefix="All RMS sensitivity scan settings failed",
        log_label="RMS threshold",
    )
    print(f"Saved RMS sensitivity scan: {scan_path}")
    return rows


def run_channel_ablation(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Evaluate SpatialResidualPSF channel-width ablation across --ablation-channels."""
    widths = tuple(args.ablation_channels)
    if any(int(c) < 1 for c in widths):
        raise ValueError(f"All --ablation-channels values must be >= 1; got {widths}.")
    csv_path, rows = _run_staged_sweep(
        args=args,
        values=widths,
        csv_suffix="_channel_ablation.csv",
        csv_label="channel ablation CSV",
        tag_fn=lambda c: f"_ch{c}",
        meta_label_fn=lambda c: f"ch{c} metadata JSON",
        attr_name="channels",
        stage_prefix=".ablation_stage_",
        failure_prefix="All channel ablation widths failed",
        log_label="Channel ablation",
        include_n_params=True,
    )
    print(f"Saved channel ablation: {csv_path}")
    return rows


def run_spatial_generalization_test(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Evaluate spatial extrapolation between central disc and outer detector annulus."""
    if args.n_per_bin <= 0:
        raise ValueError(f"n_per_bin ({args.n_per_bin}) must be positive.")
    if args.central_radius >= args.edge_radius:
        raise ValueError(
            f"central_radius ({args.central_radius}) must be < edge_radius ({args.edge_radius})."
        )
    configure_reproducibility(args.seed, device=getattr(args, "device", None))
    detector_shape = (2048, 2048)
    stars, truth, _ = generate_aberrated_dataset(
        n_per_bin=args.n_per_bin,
        stamp_size=args.stamp,
        oversampling=args.oversampling,
        zero_point=args.zero_point,
        background=args.background,
        gain=args.gain,
        read_noise=args.read_noise,
        base_alpha=args.moffat_alpha,
        beta=args.moffat_beta,
        seed=args.seed,
        detector_shape=detector_shape,
    )

    bright = np.where(truth[:, 0] < args.spatial_test_max_mag)[0]
    ny, nx = detector_shape
    u = (truth[bright, 5] / (nx / 2.0)) - 1.0
    v = (truth[bright, 6] / (ny / 2.0)) - 1.0
    r = np.hypot(u, v)

    central_idx = bright[r < args.central_radius]
    edge_idx = bright[r > args.edge_radius]
    n_train = int(args.spatial_train_stars)
    n_test = int(args.spatial_test_stars)
    if n_train <= 0 or n_test <= 0:
        raise ValueError(
            f"spatial_train_stars ({n_train}) and spatial_test_stars ({n_test}) must be positive."
        )
    if len(central_idx) < n_train + n_test or len(edge_idx) < n_train + n_test:
        raise RuntimeError(
            "Not enough bright stars in central/edge regions for spatial generalization test "
            f"(need >= {n_train + n_test}; got central={len(central_idx)}, edge={len(edge_idx)})."
        )

    rng = np.random.default_rng(args.seed + 1)
    rng.shuffle(central_idx)
    rng.shuffle(edge_idx)

    central_train, central_test = central_idx[:n_train], central_idx[n_train : n_train + n_test]
    edge_train, edge_test = edge_idx[:n_train], edge_idx[n_train : n_train + n_test]

    trained_models: dict[str, tuple[np.ndarray, SpatialResidualPSF]] = {}
    for region_key, tr_idx in (("center", central_train), ("edge", edge_train)):
        epsf, model, _ = build_neural_epsf(
            stars[tr_idx],
            truth[tr_idx, 5:7],
            detector_shape,
            val_stars=None,
            val_coords=None,
            oversampling=args.oversampling,
            iterations=args.iterations,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            gain=args.gain,
            read_noise=args.read_noise,
            max_residual_rms=args.max_residual_rms,
            device=args.device,
            channels=args.channels,
            verbose=False,
            seed=args.seed,
        )
        trained_models[region_key] = (epsf, model)

    conditions = [
        ("center_to_edge (GENERALIZATION)", "center", edge_test),
        ("center_to_center (matched control)", "center", central_test),
        ("edge_to_center (REVERSE GENERALIZATION)", "edge", central_test),
        ("edge_to_edge (matched control)", "edge", edge_test),
    ]

    rows: list[dict[str, Any]] = []
    for name, region_key, te_idx in conditions:
        epsf, model = trained_models[region_key]
        stats = evaluate_pooled_photometry(
            stars[te_idx],
            truth[te_idx],
            epsf,
            model,
            args.oversampling,
            args.gain,
            args.read_noise,
            args.zero_point,
            detector_shape,
            args.device,
        )
        rows.append({"condition": name, **stats})

    path = str(
        Path(args.results).with_name(Path(args.results).stem + "_spatial_generalization.csv")
    )
    save_seed_summary(path, rows)
    print(f"Saved spatial generalization results: {path}")
    return rows


def inject_blended_pair(
    truth_psf: np.ndarray,
    primary_flux: float,
    companion_flux: float,
    separation_px: float,
    position_angle: float,
    background: float,
    stamp_size: int,
    oversampling: int,
    rng: np.random.Generator,
    gain: float = 1.0,
    read_noise: float = 3.0,
) -> np.ndarray:
    """Render a primary star plus an unresolved companion at separation_px and angle."""
    primary_model = detector_psf_from_oversampled(
        truth_psf, 0.0, 0.0, (stamp_size, stamp_size), oversampling, renormalize=False
    )
    dx2 = separation_px * np.cos(position_angle)
    dy2 = separation_px * np.sin(position_angle)
    companion_model = detector_psf_from_oversampled(
        truth_psf, dx2, dy2, (stamp_size, stamp_size), oversampling, renormalize=False
    )
    expected = np.clip(
        primary_flux * primary_model + companion_flux * companion_model + background, 0.0, None
    )
    gain_safe = max(float(gain), 1e-12)
    poisson_electrons = rng.poisson(expected * gain_safe)
    image = poisson_electrons.astype(np.float32) / gain_safe
    if read_noise > 0:
        image += rng.normal(0.0, read_noise / gain_safe, size=expected.shape).astype(np.float32)
    return image.astype(np.float32)


def run_crowding_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Measure single-PSF flux bias under an unresolved companion across FWHM separations."""
    if int(args.crowding_trials) < 1:
        raise ValueError(f"crowding-trials must be at least 1; got {args.crowding_trials}.")
    if not args.crowding_separations or any(
        (not np.isfinite(float(s))) or float(s) <= 0 for s in args.crowding_separations
    ):
        raise ValueError("crowding-separations entries must be finite and positive.")
    if not np.isfinite(float(args.crowding_flux_ratio)) or float(args.crowding_flux_ratio) < 0.0:
        raise ValueError(
            f"crowding-flux-ratio must be finite and non-negative; got {args.crowding_flux_ratio}."
        )
    configure_reproducibility(args.seed, device=getattr(args, "device", None))
    rng = np.random.default_rng(args.seed)
    stamp = args.crowding_stamp
    oversampling = args.oversampling
    truth_psf = make_oversampled_moffat(stamp, oversampling, args.moffat_alpha, args.moffat_beta)
    fwhm = moffat_fwhm(args.moffat_alpha, args.moffat_beta)

    ref_flux = float(magnitude_to_flux(args.crowding_ref_mag, args.zero_point))
    dummy_shape = (100, 100)
    ref_stars_list, ref_coords_list = [], []
    for _ in range(args.reference_stars):
        dx, dy = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
        img, _ = generate_synthetic_star(
            truth_psf,
            ref_flux,
            dx,
            dy,
            args.background,
            stamp,
            oversampling,
            rng,
            args.gain,
            args.read_noise,
        )
        ref_stars_list.append(img)
        ref_coords_list.append((50.0, 50.0))

    ref_stars = np.asarray(ref_stars_list, dtype=np.float32)
    ref_coords = np.asarray(ref_coords_list, dtype=float)

    classical_psf, _ = build_empirical_psf(
        ref_stars, n_bootstrap=2, read_noise_std=args.read_noise, gain=args.gain
    )
    neural_psf, neural_model, _ = build_neural_epsf(
        ref_stars,
        ref_coords,
        dummy_shape,
        val_stars=None,
        val_coords=None,
        oversampling=oversampling,
        iterations=args.iterations,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        gain=args.gain,
        read_noise=args.read_noise,
        max_residual_rms=args.max_residual_rms,
        device=args.device,
        channels=args.channels,
        verbose=False,
        seed=args.seed,
    )

    primary_flux = float(magnitude_to_flux(args.crowding_ref_mag, args.zero_point))
    companion_flux = float(args.crowding_flux_ratio) * primary_flux
    local_neural_psf = get_local_neural_psf(
        neural_model, neural_psf, 50.0, 50.0, 100, 100, args.device
    )
    rows: list[dict[str, Any]] = []

    for sep_fwhm in args.crowding_separations:
        sep_px = float(sep_fwhm) * fwhm
        classical_errs, neural_errs = [], []
        for _ in range(args.crowding_trials):
            theta = float(rng.uniform(0, 2 * np.pi))
            image = inject_blended_pair(
                truth_psf,
                primary_flux,
                companion_flux,
                sep_px,
                theta,
                args.background,
                stamp,
                oversampling,
                rng,
                args.gain,
                args.read_noise,
            )
            p_c, _, _, ok_c = fit_psf_classical(
                image, classical_psf, args.read_noise, gain=args.gain
            )
            p_n, _, _, ok_n, _ = fit_psf_oversampled_with_errors(
                image, local_neural_psf, oversampling, args.read_noise, args.gain
            )
            if ok_c and p_c[0] > 0:
                classical_errs.append((p_c[0] - primary_flux) / primary_flux)
            if ok_n and p_n[0] > 0:
                neural_errs.append((p_n[0] - primary_flux) / primary_flux)

        rows.append(
            {
                "separation_fwhm": sep_fwhm,
                "separation_px": sep_px,
                "n_trials": args.crowding_trials,
                "classical_n_success": len(classical_errs),
                "neural_n_success": len(neural_errs),
                "classical_mean_frac_flux_error": (
                    float(np.mean(classical_errs)) if classical_errs else float(np.nan)
                ),
                "classical_std_frac_flux_error": (
                    float(np.std(classical_errs)) if len(classical_errs) >= 2 else float(np.nan)
                ),
                "neural_mean_frac_flux_error": (
                    float(np.mean(neural_errs)) if neural_errs else float(np.nan)
                ),
                "neural_std_frac_flux_error": (
                    float(np.std(neural_errs)) if len(neural_errs) >= 2 else float(np.nan)
                ),
            }
        )

    path = str(Path(args.results).with_name(Path(args.results).stem + "_crowding.csv"))
    save_seed_summary(path, rows)
    print(f"Saved crowding benchmark: {path}")
    return rows
