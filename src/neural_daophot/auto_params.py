"""Automated 2-D FITS image characterization for DAOPHOT photometry."""

from __future__ import annotations

import inspect
import logging
import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip, mad_std, sigma_clip, sigma_clipped_stats
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder, IRAFStarFinder
from scipy.ndimage import binary_dilation
from scipy.optimize import least_squares

from neural_daophot.config import AutoParamsConfig, default_finder_shape_bounds
from neural_daophot.io_utils import parse_detector_header_params

logger = logging.getLogger(__name__)


@dataclass
class AutoParams:
    """Auto-characterized frame statistics, detector parameters, and DAOPHOT limits."""

    fwhm: float
    sky: float
    sigma: float
    datamin: float
    datamax: float
    detection_threshold: float
    saturation: float
    gain: float
    readnoise: float
    n_initial_sources: int
    param_sources: dict[str, str]
    n_sky_pixels: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters into a JSON-friendly dictionary."""
        return asdict(self)


def build_star_finder(
    finder_type: str,
    fwhm: float,
    threshold: float,
    sharplo: float | None = None,
    sharphi: float | None = None,
    roundlo: float | None = None,
    roundhi: float | None = None,
    min_separation: float | None = None,
    peak_max: float | None = None,
    n_brightest: int | None = None,
    finder_cls: Any | None = None,
):
    """Construct a Photutils star finder across 2.x and 3.0+ APIs without warnings."""
    if finder_cls is None:
        if finder_type == "iraf":
            finder_cls = IRAFStarFinder
        elif finder_type == "dao":
            finder_cls = DAOStarFinder
        else:
            raise ValueError(f"Unsupported finder_type: {finder_type!r}")

    d_slo, d_shi, d_rlo, d_rhi = default_finder_shape_bounds(finder_type)
    s_lo = d_slo if sharplo is None else float(sharplo)
    s_hi = d_shi if sharphi is None else float(sharphi)
    r_lo = d_rlo if roundlo is None else float(roundlo)
    r_hi = d_rhi if roundhi is None else float(roundhi)

    params = inspect.signature(finder_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "fwhm": float(fwhm),
        "threshold": float(threshold),
    }

    if "sharpness_range" in params:
        kwargs["sharpness_range"] = (s_lo, s_hi)
    else:
        if "sharplo" in params:
            kwargs["sharplo"] = s_lo
        if "sharphi" in params:
            kwargs["sharphi"] = s_hi

    if "roundness_range" in params:
        kwargs["roundness_range"] = (r_lo, r_hi)
    else:
        if "roundlo" in params:
            kwargs["roundlo"] = r_lo
        if "roundhi" in params:
            kwargs["roundhi"] = r_hi

    if min_separation is not None:
        min_sep_px = float(min_separation)
        if not math.isfinite(min_sep_px) or min_sep_px < 0.0:
            raise ValueError(f"min_separation must be finite and >= 0; got {min_sep_px}.")
        min_sep_fwhm = min_sep_px / max(float(fwhm), 1e-6)
        if "min_separation" in params:
            kwargs["min_separation"] = min_sep_px
        elif "minsep_fwhm" in params:
            kwargs["minsep_fwhm"] = min_sep_fwhm

    if peak_max is not None:
        if "peak_max" in params:
            kwargs["peak_max"] = float(peak_max)
        elif "peakmax" in params:
            kwargs["peakmax"] = float(peak_max)

    if n_brightest is not None:
        if "n_brightest" in params:
            kwargs["n_brightest"] = int(n_brightest)
        elif "brightest" in params:
            kwargs["brightest"] = int(n_brightest)

    return finder_cls(**kwargs)


def create_source_mask(
    data: np.ndarray,
    sources: Table | None,
    fwhm: float,
    radius_mult: float = 4.0,
    dilation_iters: int = 2,
) -> np.ndarray:
    """Build a dilated circular mask covering detected sources for clean sky estimation."""
    ny, nx = data.shape
    mask = np.zeros((ny, nx), dtype=bool)
    if sources is None or len(sources) == 0:
        return mask

    radius = max(1, int(radius_mult * float(fwhm)))
    r2 = radius * radius

    x_col = next(
        (c for c in ("xcenter", "x_centroid", "xcentroid") if c in sources.colnames), "xcentroid"
    )
    y_col = next(
        (c for c in ("ycenter", "y_centroid", "ycentroid") if c in sources.colnames), "ycentroid"
    )

    for row in sources:
        xc = row[x_col]
        yc = row[y_col]
        if not (np.isfinite(xc) and np.isfinite(yc)):
            continue
        xf = float(xc)
        yf = float(yc)
        y_min = max(0, int(np.floor(yf - radius)))
        y_max = min(ny, int(np.ceil(yf + radius)) + 1)
        x_min = max(0, int(np.floor(xf - radius)))
        x_max = min(nx, int(np.ceil(xf + radius)) + 1)
        if y_min >= y_max or x_min >= x_max:
            continue
        yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
        mask[y_min:y_max, x_min:x_max] |= ((yy - yf) ** 2 + (xx - xf) ** 2) <= r2

    if dilation_iters > 0 and np.any(mask):
        mask = binary_dilation(mask, iterations=int(dilation_iters))
    return mask


def measure_cutout_fwhm(cutout: np.ndarray, initial_fwhm: float = 3.0) -> float | None:
    """Estimate PSF FWHM via 2-D elliptical Moffat fitting on a sky-subtracted cutout."""
    ny, nx = cutout.shape
    if ny < 5 or nx < 5 or not np.all(np.isfinite(cutout)):
        return None
    cy0, cx0 = (ny - 1) / 2.0, (nx - 1) / 2.0
    yy, xx = np.mgrid[:ny, :nx]
    bg0 = float(np.median(cutout))
    amp0 = float(np.max(cutout) - bg0)
    if amp0 <= 0:
        return None

    alpha0 = max(0.5, float(initial_fwhm))

    def residuals(params: np.ndarray) -> np.ndarray:
        amp, x0, y0, ax, ay, beta, bg = params
        r2 = ((xx - x0) / ax) ** 2 + ((yy - y0) / ay) ** 2
        model = amp * np.power(1.0 + r2, -beta) + bg
        return (model - cutout).ravel()

    max_shift = max(1.5, min(3.0, 0.35 * min(nx, ny)))
    x0_lo = max(0.0, min(float(nx - 1), cx0 - max_shift))
    x0_hi = max(x0_lo + 1e-6, min(float(nx - 1), cx0 + max_shift))
    y0_lo = max(0.0, min(float(ny - 1), cy0 - max_shift))
    y0_hi = max(y0_lo + 1e-6, min(float(ny - 1), cy0 + max_shift))
    x0_init = float(np.clip(cx0, x0_lo, x0_hi))
    y0_init = float(np.clip(cy0, y0_lo, y0_hi))

    try:
        res = least_squares(
            residuals,
            x0=[amp0, x0_init, y0_init, alpha0, alpha0, 3.0, bg0],
            bounds=(
                [0.0, x0_lo, y0_lo, 0.25, 0.25, 1.0, -np.inf],
                [np.inf, x0_hi, y0_hi, float(nx), float(ny), 20.0, np.inf],
            ),
            max_nfev=80,
        )
    except Exception:
        return None

    if not res.success:
        return None
    _, fit_x0, fit_y0, ax, ay, beta, _ = res.x
    if float(np.hypot(fit_x0 - cx0, fit_y0 - cy0)) > max_shift:
        return None
    a_eff = float(np.sqrt(0.5 * (ax * ax + ay * ay)))
    fwhm = float(2.0 * a_eff * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    if not np.isfinite(fwhm) or fwhm <= 0.5 or fwhm >= min(ny, nx):
        return None
    return fwhm


def _measure_median_fwhm(
    data: np.ndarray,
    sources: Table,
    sky: float,
    sky_sigma: float,
    datamax: float,
    fallback_fwhm: float,
    max_stars: int = 25,
) -> tuple[float, bool]:
    """Measure median PSF FWHM from high-S/N, unsaturated detections."""
    ny, nx = data.shape
    x_col = next(
        (c for c in ("xcenter", "x_centroid", "xcentroid") if c in sources.colnames), "xcentroid"
    )
    y_col = next(
        (c for c in ("ycenter", "y_centroid", "ycentroid") if c in sources.colnames), "ycentroid"
    )
    flux_col = "flux" if "flux" in sources.colnames else "peak"

    peaks = (
        np.asarray(sources["peak"], dtype=float)
        if "peak" in sources.colnames
        else np.asarray(sources[flux_col], dtype=float)
    )
    finite_peaks = peaks[np.isfinite(peaks)]
    max_peak = float(np.max(finite_peaks)) if finite_peaks.size > 0 else 0.0
    min_snr_peak = max(10.0 * float(sky_sigma), 0.05 * max_peak)

    order = np.argsort(np.asarray(sources[flux_col], dtype=float))[::-1]
    half = max(7, int(round(max(2.5 * fallback_fwhm, 8.0))))
    measured: list[float] = []
    unsat_cat_fwhms: list[float] = []
    seen_fit: set[int] = set()
    seen_cat: set[int] = set()
    fit_cache: dict[int, float | None] = {}
    max_fit_attempts = 60
    min_target_stars = min(5, max_stars)

    for min_peak_req in (min_snr_peak, 5.0 * float(sky_sigma), 0.0):
        if min_peak_req == 0.0 and measured:
            break
        for idx in order:
            if peaks[idx] < min_peak_req:
                continue
            idx_int = int(idx)
            if idx_int in seen_fit:
                continue
            xc = float(sources[x_col][idx])
            yc = float(sources[y_col][idx])
            xi, yi = int(round(xc)), int(round(yc))
            if xi - half < 0 or xi + half >= nx or yi - half < 0 or yi + half >= ny:
                continue
            cutout = data[yi - half : yi + half + 1, xi - half : xi + half + 1]
            if not np.all(np.isfinite(cutout)):
                continue
            if float(np.max(cutout)) >= datamax:
                continue
            if idx_int not in seen_cat and "fwhm" in sources.colnames:
                cf = float(sources["fwhm"][idx])
                if np.isfinite(cf) and cf > 0:
                    unsat_cat_fwhms.append(cf)
                seen_cat.add(idx_int)
            if idx_int not in fit_cache:
                if len(fit_cache) >= max_fit_attempts:
                    break
                fit_cache[idx_int] = measure_cutout_fwhm(cutout - sky, initial_fwhm=fallback_fwhm)
            seen_fit.add(idx_int)
            fwhm = fit_cache[idx_int]
            if fwhm is not None and fwhm >= 1.2:
                measured.append(fwhm)
            if len(measured) >= max_stars:
                break
        if len(measured) >= min_target_stars or len(fit_cache) >= max_fit_attempts:
            break

    if measured:
        return float(np.median(measured)), True
    if unsat_cat_fwhms:
        return float(np.median(unsat_cat_fwhms)), True
    return float(fallback_fwhm), False


def estimate_masked_sky(
    data: np.ndarray,
    source_mask: np.ndarray,
    clip_sigma: float = 3.0,
) -> tuple[float, float]:
    """Compute robust sky median and MAD-scaled standard deviation outside source masks."""
    valid = (~source_mask) & np.isfinite(data)
    sky_pixels = data[valid]
    if sky_pixels.size < 25:
        logger.warning(
            "Too few unmasked sky pixels (%d); falling back to sigma-clipped full frame.",
            int(sky_pixels.size),
        )
        _, sky, sigma = sigma_clipped_stats(
            data, sigma=clip_sigma, maxiters=5, mask=~np.isfinite(data)
        )
        return float(sky), max(float(sigma), 1e-6)

    sky = float(np.median(sky_pixels))
    sigma = float(mad_std(sky_pixels))
    if not np.isfinite(sigma) or sigma <= 0:
        _, _, clipped_std = sigma_clipped_stats(sky_pixels, sigma=clip_sigma, maxiters=5)
        sigma = float(clipped_std)
    return sky, max(sigma, 1e-6)


def _parse_photutils_major_version(version_str: str) -> int | None:
    """Extract leading integer major version from a Photutils version string."""
    digits: list[str] = []
    for ch in str(version_str).strip():
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    return int("".join(digits)) if digits else None


def _background2d_interp_kwargs(
    bg2d_cls: Any = Background2D,
    photutils_version: str | None = None,
) -> dict[str, Any]:
    """Select non-deprecated Background2D interpolation kwargs across Photutils 2.x/3.0+."""
    params = inspect.signature(bg2d_cls.__init__).parameters
    if "interpolator" not in params:
        return {}
    if photutils_version is None:
        import photutils

        photutils_version = getattr(photutils, "__version__", "")
    major = _parse_photutils_major_version(photutils_version)
    if major is not None and major < 3:
        from photutils.background import BkgZoomInterpolator

        return {"interpolator": BkgZoomInterpolator(order=1)}
    return {}


def estimate_smooth_background_2d(
    image: np.ndarray,
    fwhm: float,
    *,
    datamin_sub: float | None = None,
    datamax_sub: float | None = None,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray | float:
    """Estimate a coarse 2D smooth sky mesh, falling back safely on tiny/masked frames."""
    arr = np.asarray(image, dtype=np.float64)
    ny, nx = arr.shape
    base_invalid = ~np.isfinite(arr)
    if extra_mask is not None:
        base_invalid |= np.asarray(extra_mask, dtype=bool)

    bounds_invalid = base_invalid.copy()
    if datamin_sub is not None and np.isfinite(datamin_sub):
        bounds_invalid |= arr < float(datamin_sub)
    if datamax_sub is not None and np.isfinite(datamax_sub):
        bounds_invalid |= arr > float(datamax_sub)

    use_bounds = int(np.sum(~bounds_invalid)) >= max(16, int(0.05 * arr.size))
    bkg_mask = bounds_invalid if use_bounds else base_invalid
    valid_vals = arr[~bkg_mask]
    if valid_vals.size == 0:
        return 0.0
    fallback_med = float(np.median(valid_vals))
    if not np.isfinite(fallback_med):
        fallback_med = 0.0

    box_target = max(16, int(round(5.0 * float(fwhm))))
    box_h = min(ny // 2, box_target)
    box_w = min(nx // 2, box_target)
    if box_h < 12 or box_w < 12:
        return fallback_med

    try:
        bkg = Background2D(
            np.nan_to_num(arr, nan=fallback_med),
            box_size=(int(box_h), int(box_w)),
            filter_size=(1, 1),
            mask=bkg_mask,
            bkg_estimator=MedianBackground(),
            sigma_clip=SigmaClip(sigma=3.0),
            exclude_percentile=95.0,
            **_background2d_interp_kwargs(Background2D),
        )
        bkg_arr = np.asarray(bkg.background, dtype=np.float64)
        if bkg_arr.shape == arr.shape and np.all(np.isfinite(bkg_arr)):
            return bkg_arr
    except Exception:
        pass
    return fallback_med


def estimate_local_residual_sigma(
    residual_sub: np.ndarray,
    valid_mask: np.ndarray,
    global_sigma: float,
    is_cli_sigma: bool = False,
) -> float:
    """Recover true local noise RMS on locally flattened frames without perturbing flat/CLI runs."""
    g_sig = float(global_sigma)
    if is_cli_sigma or not np.isfinite(g_sig) or g_sig <= 0.0:
        return g_sig
    arr = np.asarray(residual_sub, dtype=np.float64)
    vals = arr[np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)]
    if vals.size < 25:
        return g_sig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clipped = sigma_clip(vals, sigma=3.0, maxiters=5, cenfunc="median")
    surv = np.asarray(clipped.data[~clipped.mask], dtype=np.float64)
    if surv.size < 25:
        return g_sig
    loc_sig = float(mad_std(surv))
    if np.isfinite(loc_sig) and 1e-6 < loc_sig < 0.75 * g_sig:
        return loc_sig
    return g_sig


def characterize_image(
    data: np.ndarray,
    header: fits.Header | None = None,
    primary_header: fits.Header | None = None,
    config: AutoParamsConfig | None = None,
) -> AutoParams:
    """Run two-pass source masking and characterization on a 2-D FITS image."""
    cfg = config or AutoParamsConfig()
    hdr = header if header is not None else fits.Header()
    gain, readnoise, param_sources = parse_detector_header_params(
        hdr,
        primary_header=primary_header,
        gain_override=cfg.gain,
        readnoise_override=cfg.readnoise,
        default_gain=cfg.default_gain,
        default_readnoise=cfg.default_readnoise,
    )

    finite_mask = np.isfinite(data)
    if not np.any(finite_mask):
        raise ValueError("Input image contains no finite pixels.")

    datamax = (
        float(cfg.datamax_override)
        if cfg.datamax_override is not None
        else 0.9 * float(cfg.saturation)
    )
    param_sources["datamax"] = "cli" if cfg.datamax_override is not None else "auto(0.9*saturation)"

    # Pass 1: initial sigma-clipped statistics & fast source finder
    _, init_median, init_std = sigma_clipped_stats(
        data, sigma=cfg.clip_sigma, maxiters=5, mask=~finite_mask
    )
    init_std = max(float(init_std), 1e-6)
    init_fwhm_guess = (
        float(cfg.fwhm_override) if cfg.fwhm_override is not None else cfg.initial_fwhm
    )

    finder_pass1 = build_star_finder(
        cfg.finder_type,
        fwhm=init_fwhm_guess,
        threshold=cfg.initial_threshold_sigma * init_std,
        sharplo=cfg.finder_sharplo,
        sharphi=cfg.finder_sharphi,
        roundlo=cfg.finder_roundlo,
        roundhi=cfg.finder_roundhi,
    )
    init_sub = np.nan_to_num(data - init_median, nan=0.0, posinf=0.0, neginf=0.0)
    initial_sources = finder_pass1(init_sub, mask=~finite_mask)
    if initial_sources is None or len(initial_sources) == 0:
        logger.warning(
            "Initial detection found 0 sources at %.1f*sigma; retrying with DAOStarFinder.",
            cfg.initial_threshold_sigma,
        )
        fallback_finder = build_star_finder(
            "dao",
            fwhm=init_fwhm_guess,
            threshold=max(1.5 * init_std, 1e-6),
            sharplo=cfg.finder_sharplo,
            sharphi=cfg.finder_sharphi,
            roundlo=cfg.finder_roundlo,
            roundhi=cfg.finder_roundhi,
        )
        initial_sources = fallback_finder(init_sub, mask=~finite_mask)

    n_initial = 0 if initial_sources is None else len(initial_sources)
    if cfg.fwhm_override is not None:
        fwhm_est = float(cfg.fwhm_override)
        param_sources["fwhm"] = "cli"
    elif initial_sources is not None and len(initial_sources) > 0:
        fwhm_est, fwhm_measured = _measure_median_fwhm(
            data,
            initial_sources,
            float(init_median),
            init_std,
            datamax,
            fallback_fwhm=init_fwhm_guess,
        )
        param_sources["fwhm"] = "auto" if fwhm_measured else "fallback"
    else:
        fwhm_est = float(init_fwhm_guess)
        param_sources["fwhm"] = "default"

    # Pass 2: mask sources with r = 4 * FWHM (+ dilation) and measure clean sky
    source_mask = create_source_mask(
        data,
        initial_sources,
        fwhm_est,
        radius_mult=cfg.mask_radius_fwhm_mult,
        dilation_iters=cfg.mask_dilation_iters,
    )
    sky_auto, sigma_auto = estimate_masked_sky(data, source_mask, clip_sigma=cfg.clip_sigma)
    unmasked_count = int(np.sum((~source_mask) & finite_mask))
    n_sky_pixels = unmasked_count if unmasked_count >= 25 else int(np.sum(finite_mask))

    if cfg.sky_override is not None:
        sky = float(cfg.sky_override)
        param_sources["sky"] = "cli"
    else:
        sky = sky_auto
        param_sources["sky"] = "auto"

    if cfg.sigma_override is not None:
        sigma = float(cfg.sigma_override)
        param_sources["sigma"] = "cli"
    else:
        sigma = sigma_auto
        param_sources["sigma"] = "auto"

    if cfg.datamin_override is not None:
        datamin = float(cfg.datamin_override)
        param_sources["datamin"] = "cli"
    else:
        datamin = sky - 3.0 * sigma
        param_sources["datamin"] = "auto(sky-3*sigma)"

    if datamin >= datamax:
        raise ValueError(
            f"Resolved data limits require datamin ({datamin:.2f}) < datamax ({datamax:.2f})."
        )

    detection_threshold = float(cfg.threshold_sigma) * sigma

    # Pass 3: refine FWHM on high-S/N unsaturated detections above the clean sky
    if cfg.fwhm_override is None:
        refined_finder = build_star_finder(
            cfg.finder_type,
            fwhm=fwhm_est,
            threshold=max(detection_threshold, 5.0 * sigma),
            sharplo=cfg.finder_sharplo,
            sharphi=cfg.finder_sharphi,
            roundlo=cfg.finder_roundlo,
            roundhi=cfg.finder_roundhi,
        )
        bright_sub = np.nan_to_num(data - sky, nan=0.0, posinf=0.0, neginf=0.0)
        bright_sources = refined_finder(bright_sub, mask=~finite_mask)
        if bright_sources is not None and len(bright_sources) > 0:
            refined_fwhm, refined_measured = _measure_median_fwhm(
                data,
                bright_sources,
                sky,
                sigma,
                datamax,
                fallback_fwhm=fwhm_est,
            )
            if refined_measured:
                fwhm_est = refined_fwhm
                param_sources["fwhm"] = "auto"
                refined_mask = create_source_mask(
                    data,
                    bright_sources,
                    fwhm_est,
                    radius_mult=cfg.mask_radius_fwhm_mult,
                    dilation_iters=cfg.mask_dilation_iters,
                )
                if initial_sources is not None and len(initial_sources) > 0:
                    refined_mask |= create_source_mask(
                        data,
                        initial_sources,
                        fwhm_est,
                        radius_mult=cfg.mask_radius_fwhm_mult,
                        dilation_iters=cfg.mask_dilation_iters,
                    )
                if not np.array_equal(refined_mask, source_mask):
                    source_mask = refined_mask
                    sky_auto, sigma_auto = estimate_masked_sky(
                        data, source_mask, clip_sigma=cfg.clip_sigma
                    )
                    unmasked_count = int(np.sum((~source_mask) & finite_mask))
                    n_sky_pixels = (
                        unmasked_count if unmasked_count >= 25 else int(np.sum(finite_mask))
                    )
                    if cfg.sky_override is None:
                        sky = sky_auto
                    if cfg.sigma_override is None:
                        sigma = sigma_auto
                    if cfg.datamin_override is None:
                        datamin = sky - 3.0 * sigma
                    if datamin >= datamax:
                        raise ValueError(
                            f"Resolved data limits require datamin ({datamin:.2f}) < "
                            f"datamax ({datamax:.2f})."
                        )
                    detection_threshold = float(cfg.threshold_sigma) * sigma

    params = AutoParams(
        fwhm=float(fwhm_est),
        sky=float(sky),
        sigma=float(sigma),
        datamin=float(datamin),
        datamax=float(datamax),
        detection_threshold=float(detection_threshold),
        saturation=float(cfg.saturation),
        gain=float(gain),
        readnoise=float(readnoise),
        n_initial_sources=int(n_initial),
        param_sources=param_sources,
        n_sky_pixels=n_sky_pixels,
    )

    logger.info(
        "Auto-characterized frame: fwhm=%.3f px, sky=%.3f ADU, sigma=%.3f ADU, "
        "datamin=%.3f ADU, datamax=%.3f ADU, threshold=%.3f ADU, gain=%.3f e-/ADU, "
        "readnoise=%.3f e-",
        params.fwhm,
        params.sky,
        params.sigma,
        params.datamin,
        params.datamax,
        params.detection_threshold,
        params.gain,
        params.readnoise,
    )
    return params
