"""Task 1 (FIND / daofind): refined source detection and catalog export."""

from __future__ import annotations

import logging

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree

from neural_daophot.auto_params import (
    AutoParams,
    build_star_finder,
    estimate_local_residual_sigma,
    estimate_smooth_background_2d,
    measure_cutout_fwhm,
)
from neural_daophot.config import FindConfig
from neural_daophot.diagnostics import plot_find_sources, plot_original_image
from neural_daophot.io_utils import save_table_csv

logger = logging.getLogger(__name__)

FIND_CSV_COLUMNS = [
    "id",
    "xcenter",
    "ycenter",
    "peak",
    "fwhm",
    "sharpness",
    "roundness",
    "ellipticity",
]


def _extract_raw_peak(data: np.ndarray, xc: float, yc: float) -> float:
    """Measure the maximum pixel ADU value in a 3x3 box centered at (xc, yc)."""
    ny, nx = data.shape
    if not (np.isfinite(xc) and np.isfinite(yc)):
        return np.nan
    xi = int(round(xc))
    yi = int(round(yc))
    if xi < 0 or xi >= nx or yi < 0 or yi >= ny:
        return np.nan
    if not np.isfinite(data[yi, xi]):
        return np.nan
    y_min = max(0, yi - 1)
    y_max = min(ny, yi + 2)
    x_min = max(0, xi - 1)
    x_max = min(nx, xi + 2)
    patch = data[y_min:y_max, x_min:x_max]
    if not np.all(np.isfinite(patch)):
        return np.nan
    return float(np.max(patch))


def _moment_ellipticity(
    data: np.ndarray,
    sky: float,
    xs: np.ndarray,
    ys: np.ndarray,
    fwhm: float,
) -> np.ndarray:
    """Estimate axis-ratio ellipticity (1 - b/a) from second intensity moments."""
    ny, nx = data.shape
    half = max(3, int(round(2.0 * float(fwhm))))
    r2_lim = float(half) ** 2
    out = np.full(len(xs), np.nan, dtype=float)
    for idx, (xc, yc) in enumerate(zip(xs, ys, strict=False)):
        if not (np.isfinite(xc) and np.isfinite(yc)):
            continue
        xi, yi = int(round(float(xc))), int(round(float(yc)))
        y0, y1 = max(0, yi - half), min(ny, yi + half + 1)
        x0, x1 = max(0, xi - half), min(nx, xi + half + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx - float(xc)
        dy = yy - float(yc)
        patch = np.asarray(data[y0:y1, x0:x1], dtype=float) - float(sky)
        valid = np.isfinite(patch) & ((dx * dx + dy * dy) <= r2_lim)
        w = np.where(valid & (patch > 0), patch, 0.0)
        wsum = float(np.sum(w))
        if wsum <= 0:
            continue
        mx = float(np.sum(w * dx) / wsum)
        my = float(np.sum(w * dy) / wsum)
        cxx = float(np.sum(w * (dx - mx) ** 2) / wsum)
        cyy = float(np.sum(w * (dy - my) ** 2) / wsum)
        cxy = float(np.sum(w * (dx - mx) * (dy - my)) / wsum)
        trace = cxx + cyy
        disc = float(np.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy)))
        lam1 = 0.5 * (trace + disc)
        if lam1 <= 1e-12:
            continue
        lam2 = max(0.5 * (trace - disc), 0.0)
        out[idx] = float(np.clip(1.0 - np.sqrt(lam2 / lam1), 0.0, 1.0))
    return out


def calculate_ellipticity(
    sources: Table,
    data: np.ndarray | None = None,
    sky: float = 0.0,
    fwhm: float = 3.0,
) -> np.ndarray:
    """Compute source axis-ratio ellipticity (1 - b/a) uniformly across finder modes."""
    if len(sources) == 0:
        return np.array([], dtype=float)
    if "x_stddev" in sources.colnames and "y_stddev" in sources.colnames:
        x_std = np.asarray(sources["x_stddev"], dtype=float)
        y_std = np.asarray(sources["y_stddev"], dtype=float)
        min_std = np.minimum(x_std, y_std)
        max_std = np.maximum(x_std, y_std)
        fallback = 1.0 - (min_std / np.maximum(max_std, 1e-12))
    elif "roundness" in sources.colnames:
        # IRAF roundness = (a^2 - b^2) / (a^2 + b^2) -> 1 - b/a = 1 - sqrt((1 - |r|)/(1 + |r|))
        r_abs = np.clip(np.abs(np.asarray(sources["roundness"], dtype=float)), 0.0, 1.0)
        fallback = 1.0 - np.sqrt(np.clip((1.0 - r_abs) / np.maximum(1.0 + r_abs, 1e-12), 0.0, 1.0))
    else:
        # DAO roundness1/sharpness measure symmetry, not axis ratio; report NaN when moments fail
        fallback = np.full(len(sources), np.nan, dtype=float)

    if data is not None:
        x_col = next(
            (c for c in ("xcenter", "x_centroid", "xcentroid") if c in sources.colnames), None
        )
        y_col = next(
            (c for c in ("ycenter", "y_centroid", "ycentroid") if c in sources.colnames), None
        )
        if x_col is not None and y_col is not None:
            mom = _moment_ellipticity(
                data,
                sky=sky,
                xs=np.asarray(sources[x_col], dtype=float),
                ys=np.asarray(sources[y_col], dtype=float),
                fwhm=fwhm,
            )
            return np.where(np.isfinite(mom), mom, fallback)
    return fallback


def _empty_find_table() -> Table:
    """Create an empty Table matching the FIND output schema."""
    table = Table()
    for col in FIND_CSV_COLUMNS + ["xcentroid", "ycentroid", "flux"]:
        dtype = int if col == "id" else float
        table[col] = np.array([], dtype=dtype)
    return table


def run_find(
    data: np.ndarray,
    auto_params: AutoParams,
    config: FindConfig | None = None,
    output_base: str | None = None,
    fits_label: str = "image",
) -> Table:
    """Execute Task 1 (FIND / daofind): refined detection, data-range filtering, CSV, and PNGs."""
    cfg = config or FindConfig()
    finite_mask = np.isfinite(data)
    data_arr = np.asarray(data, dtype=np.float64)

    if cfg.local_sky:
        sky_2d = estimate_smooth_background_2d(
            data_arr,
            auto_params.fwhm,
            datamin_sub=auto_params.datamin if np.isfinite(auto_params.datamin) else None,
            datamax_sub=auto_params.datamax if np.isfinite(auto_params.datamax) else None,
            extra_mask=~finite_mask,
        )
        find_sub = np.nan_to_num(data_arr - sky_2d, nan=0.0, posinf=0.0, neginf=0.0)
        in_range = (
            finite_mask
            & ((data_arr >= auto_params.datamin) if np.isfinite(auto_params.datamin) else True)
            & ((data_arr <= auto_params.datamax) if np.isfinite(auto_params.datamax) else True)
        )
        eff_sigma = estimate_local_residual_sigma(
            data_arr - sky_2d,
            in_range,
            auto_params.sigma,
            is_cli_sigma=(auto_params.param_sources.get("sigma") == "cli"),
        )
        thresh_mult = float(auto_params.detection_threshold) / max(float(auto_params.sigma), 1e-6)
        eff_threshold = min(float(auto_params.detection_threshold), thresh_mult * eff_sigma)
    else:
        find_sub = np.nan_to_num(data_arr - float(auto_params.sky), nan=0.0, posinf=0.0, neginf=0.0)
        eff_threshold = float(auto_params.detection_threshold)

    finder = build_star_finder(
        cfg.finder_type,
        fwhm=auto_params.fwhm,
        threshold=eff_threshold,
        sharplo=cfg.sharplo,
        sharphi=cfg.sharphi,
        roundlo=cfg.roundlo,
        roundhi=cfg.roundhi,
        min_separation=float(cfg.min_separation_fwhm) * float(auto_params.fwhm),
    )
    raw_sources = finder(find_sub, mask=~finite_mask)

    if raw_sources is None or len(raw_sources) == 0:
        logger.warning(
            "FIND detected 0 sources above threshold %.3f ADU.", auto_params.detection_threshold
        )
        find_table = _empty_find_table()
    else:
        raw_sources = raw_sources.copy()
        x_col = "x_centroid" if "x_centroid" in raw_sources.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in raw_sources.colnames else "ycentroid"
        xs = np.asarray(raw_sources[x_col], dtype=float)
        ys = np.asarray(raw_sources[y_col], dtype=float)
        raw_peaks = np.array(
            [_extract_raw_peak(data, xc, yc) for xc, yc in zip(xs, ys, strict=False)], dtype=float
        )
        sub_peaks = np.array(
            [_extract_raw_peak(find_sub, xc, yc) for xc, yc in zip(xs, ys, strict=False)],
            dtype=float,
        )
        min_sub_peak = 0.65 * eff_threshold

        valid_peak = (
            np.isfinite(raw_peaks)
            & (raw_peaks > auto_params.datamin)
            & (raw_peaks < auto_params.datamax)
            & np.isfinite(sub_peaks)
            & (sub_peaks >= min_sub_peak)
        )
        n_rejected = int(np.sum(~valid_peak))
        if n_rejected > 0:
            logger.info(
                "FIND rejected %d source(s) outside (datamin=%.2f, datamax=%.2f) or non-finite.",
                n_rejected,
                auto_params.datamin,
                auto_params.datamax,
            )

        filtered = raw_sources[valid_peak]
        filtered_peaks = raw_peaks[valid_peak]

        min_sep_px = float(cfg.min_separation_fwhm) * float(auto_params.fwhm)
        if min_sep_px > 0.0 and len(filtered) > 1:
            fx = np.asarray(filtered[x_col], dtype=float)
            fy = np.asarray(filtered[y_col], dtype=float)
            fsub = sub_peaks[valid_peak]
            order = np.argsort(np.nan_to_num(fsub, nan=-np.inf))[::-1]
            pts = np.column_stack([fx, fy])
            tree = cKDTree(pts)
            suppressed = np.zeros(len(filtered), dtype=bool)
            kept_idx: list[int] = []
            for idx_k in order:
                i_k = int(idx_k)
                if suppressed[i_k]:
                    continue
                kept_idx.append(i_k)
                for nbr in tree.query_ball_point(pts[i_k], r=min_sep_px * (1.0 - 1e-12)):
                    if nbr != i_k:
                        suppressed[int(nbr)] = True
            kept_idx.sort()
            filtered = filtered[kept_idx]
            filtered_peaks = filtered_peaks[kept_idx]

        if len(filtered) == 0:
            find_table = _empty_find_table()
        else:
            roundness = (
                np.asarray(filtered["roundness"], dtype=float)
                if "roundness" in filtered.colnames
                else np.asarray(filtered["roundness1"], dtype=float)
            )
            if "fwhm" in filtered.colnames:
                fwhm_vals = np.asarray(filtered["fwhm"], dtype=float)
            else:
                half = max(5, int(round(2.5 * auto_params.fwhm)))
                ny, nx = data.shape
                fwhm_vals = np.full(len(filtered), float(auto_params.fwhm), dtype=float)
                measured_mask = np.zeros(len(filtered), dtype=bool)
                max_fwhm_fits = 200
                peak_order = np.argsort(np.nan_to_num(filtered_peaks, nan=-np.inf))[::-1]
                measured_fwhms: list[float] = []
                n_fitted = 0
                for idx_f in peak_order:
                    if n_fitted >= max_fwhm_fits:
                        break
                    xc, yc = float(filtered[x_col][idx_f]), float(filtered[y_col][idx_f])
                    xi, yi = int(round(xc)), int(round(yc))
                    if xi - half >= 0 and xi + half < nx and yi - half >= 0 and yi + half < ny:
                        est = measure_cutout_fwhm(
                            data[yi - half : yi + half + 1, xi - half : xi + half + 1]
                            - auto_params.sky,
                            initial_fwhm=auto_params.fwhm,
                        )
                        n_fitted += 1
                        if est is not None:
                            fwhm_vals[idx_f] = est
                            measured_mask[idx_f] = True
                            measured_fwhms.append(est)
                if measured_fwhms:
                    med_est = float(np.median(measured_fwhms))
                    fwhm_vals[~measured_mask] = med_est

            ellip_vals = calculate_ellipticity(
                filtered, data=data, sky=auto_params.sky, fwhm=auto_params.fwhm
            )
            filtered["roundness"] = roundness

            find_table = Table()
            find_table["id"] = np.arange(1, len(filtered) + 1, dtype=int)
            find_table["xcenter"] = np.asarray(filtered[x_col], dtype=float)
            find_table["ycenter"] = np.asarray(filtered[y_col], dtype=float)
            find_table["peak"] = filtered_peaks
            find_table["fwhm"] = fwhm_vals
            find_table["sharpness"] = np.asarray(filtered["sharpness"], dtype=float)
            find_table["roundness"] = roundness
            find_table["ellipticity"] = ellip_vals
            # Preserve internal aliases used across downstream Photutils/DAOPHOT stages
            find_table["xcentroid"] = find_table["xcenter"]
            find_table["ycentroid"] = find_table["ycenter"]
            find_table["flux"] = np.asarray(filtered["flux"], dtype=float)

    logger.info("FIND final catalog count: %d sources", len(find_table))

    if output_base is not None:
        save_table_csv(
            find_table,
            f"{output_base}_find_photometry.csv",
            columns=FIND_CSV_COLUMNS,
            label="FIND photometry results",
        )
        plot_original_image(
            data, f"{output_base}_original_image.png", title=f"Original Image - {fits_label}"
        )
        plot_find_sources(
            data,
            find_table,
            fwhm=auto_params.fwhm,
            out_path=f"{output_base}_find_sources.png",
            title=f"FIND Sources - {fits_label}",
        )

    return find_table
