"""Task 5 (ALLSTAR): iterative simultaneous group-fit, subtraction, and residual refit."""

from __future__ import annotations

import inspect
import logging
from typing import Any

import numpy as np
import photutils.psf as ppsf
from astropy.io import fits
from astropy.table import Table
from photutils.detection import IRAFStarFinder

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import ALLSTAR_APCORR_COLUMNS, ALLSTAR_BASE_COLUMNS, AllstarConfig
from neural_daophot.diagnostics import plot_allstar_residual, plot_allstar_sources
from neural_daophot.io_utils import save_residual_fits, save_table_csv
from neural_daophot.psf import (
    build_accepted_residual_image,
    build_pixel_error_map,
    build_safe_source_grouper,
    normalize_photutils_result_columns,
    populate_psf_catalog_metrics,
    prepare_fit_inputs,
    resolve_fit_box_size,
    resolve_residual_box_size,
)

logger = logging.getLogger(__name__)

__all__ = ["ALLSTAR_APCORR_COLUMNS", "ALLSTAR_BASE_COLUMNS", "run_allstar"]


def _extract_table_xy(tab: Table) -> np.ndarray | None:
    """Extract valid (x, y) positions from a PSF result table using init coords as fallback."""
    if tab is None or len(tab) == 0:
        return None
    px_fit = next((c for c in ("x_fit", "x_init", "x_0") if c in tab.colnames), None)
    py_fit = next((c for c in ("y_fit", "y_init", "y_0") if c in tab.colnames), None)
    if px_fit is None or py_fit is None:
        return None
    xf = np.asarray(tab[px_fit], dtype=float)
    yf = np.asarray(tab[py_fit], dtype=float)
    px_init = "x_init" if "x_init" in tab.colnames else ("x_0" if "x_0" in tab.colnames else None)
    py_init = "y_init" if "y_init" in tab.colnames else ("y_0" if "y_0" in tab.colnames else None)
    if px_init is not None and py_init is not None:
        xf = np.where(np.isfinite(xf), xf, np.asarray(tab[px_init], dtype=float))
        yf = np.where(np.isfinite(yf), yf, np.asarray(tab[py_init], dtype=float))
    valid = np.isfinite(xf) & np.isfinite(yf)
    return np.column_stack([xf[valid], yf[valid]]) if np.any(valid) else None


def _snapshot_to_table(snap: Any) -> Table | None:
    """Convert a Table or Photutils step-fitter snapshot into a non-empty Table."""
    if snap is None:
        return None
    if isinstance(snap, Table):
        return snap if len(snap) > 0 else None
    for attr in ("results", "fit_results"):
        val = getattr(snap, attr, None)
        if isinstance(val, Table) and len(val) > 0:
            return val
    for method_name in ("results_to_init_params", "results_to_model_params"):
        fn = getattr(snap, method_name, None)
        if callable(fn):
            try:
                tab = fn()
            except Exception:
                continue
            if isinstance(tab, Table) and len(tab) > 0:
                return tab
    psfphot = getattr(snap, "_psfphot", None) or getattr(snap, "psfphot", None)
    if psfphot is not None and psfphot is not snap:
        tab = _snapshot_to_table(psfphot)
        if tab is not None:
            return tab
    fit_models = getattr(snap, "_fit_models", None) or getattr(snap, "fit_models", None)
    if fit_models:
        xs_m: list[float] = []
        ys_m: list[float] = []
        for mod in fit_models:
            xm = getattr(mod, "x_0", None) or getattr(mod, "x_mean", None)
            ym = getattr(mod, "y_0", None) or getattr(mod, "y_mean", None)
            xv = float(xm.value) if xm is not None and hasattr(xm, "value") else np.nan
            yv = float(ym.value) if ym is not None and hasattr(ym, "value") else np.nan
            if np.isfinite(xv) and np.isfinite(yv):
                xs_m.append(xv)
                ys_m.append(yv)
        if xs_m:
            return Table({"x_fit": xs_m, "y_fit": ys_m})
    return None


def _extract_known_xy(active_runner: Any, seen_xy: np.ndarray) -> np.ndarray:
    """Collect fitted source positions across Photutils 2.x results or 1.x fit_results snapshots."""
    if active_runner is None:
        return seen_xy
    psfphot = getattr(active_runner, "_psfphot", None) or getattr(active_runner, "psfphot", None)
    prev_res = (
        getattr(psfphot, "results", None)
        if psfphot is not None
        else getattr(active_runner, "results", None)
    )
    snap_tables: list[Table] = []
    if isinstance(prev_res, Table) and len(prev_res) > 0:
        snap_tables = [prev_res]
    elif getattr(active_runner, "fit_results", None):
        for raw_snap in active_runner.fit_results:
            tab = _snapshot_to_table(raw_snap)
            if tab is not None:
                snap_tables.append(tab)

    coords = [xy for xy in (_extract_table_xy(t) for t in snap_tables) if xy is not None]
    if not coords:
        return seen_xy
    latest = np.vstack(coords)
    if len(latest) >= len(seen_xy):
        return latest
    return np.vstack([seen_xy, latest]) if len(seen_xy) > 0 else latest


def _build_joint_init(
    result_tab: Table, flux_col_name: str
) -> tuple[np.ndarray, np.ndarray, Table] | None:
    """Build valid initial parameters for simultaneous ALLSTAR joint refitting."""
    if len(result_tab) == 0:
        return None
    xf = np.asarray(result_tab["x_fit"], dtype=float)
    yf = np.asarray(result_tab["y_fit"], dtype=float)
    ff = np.asarray(result_tab["flux_fit"], dtype=float)
    good = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(ff) & (ff > 0)
    if not np.any(good):
        return None
    good_idx = np.flatnonzero(good)
    seq_ids = np.arange(1, len(good_idx) + 1, dtype=int)
    joint_init = Table(
        {
            "id": seq_ids,
            "x_0": xf[good],
            "y_0": yf[good],
            flux_col_name: ff[good],
        }
    )
    return good_idx, seq_ids, joint_init


def _merge_joint_fit(
    result_tab: Table,
    joint_tab: Table,
    good_idx: np.ndarray,
    seq_ids: np.ndarray,
    niters: int,
) -> Table:
    """Merge joint-fit columns back into `result_tab` by ID, or adopt `joint_tab` on mismatch."""
    if len(joint_tab) == len(good_idx):
        by_id = {int(r["id"]): r for r in joint_tab} if "id" in joint_tab.colnames else {}
        for pos_i, orig_i in enumerate(good_idx):
            src_row = by_id.get(int(seq_ids[pos_i])) if by_id else joint_tab[pos_i]
            if src_row is None:
                continue
            for col in joint_tab.colnames:
                if col in result_tab.colnames and col not in ("id", "iter_detected"):
                    result_tab[col][orig_i] = src_row[col]
        return result_tab

    merged = joint_tab.copy()
    if "iter_detected" in result_tab.colnames and "iter_detected" not in merged.colnames:
        merged["iter_detected"] = np.full(len(merged), int(niters), dtype=int)
    return merged


def _run_iterative_photutils(
    image_sub: np.ndarray,
    error_map: np.ndarray,
    psf_model: Any,
    init_guesses: Table,
    auto_params: AutoParams,
    cfg: AllstarConfig,
    fit_size: int,
    stamp_size: int,
) -> tuple[Table, np.ndarray]:
    """Execute iterative group PSF photometry using Photutils 2.x or 1.x APIs."""
    fitshape = (fit_size, fit_size)
    grouping_radius = cfg.grouping_radius_fwhm_mult * float(auto_params.fwhm)
    aperture_radius = max(1.0, cfg.aperture_radius_fwhm_mult * float(auto_params.fwhm))

    base_finder = IRAFStarFinder(
        fwhm=float(auto_params.fwhm),
        threshold=max(float(auto_params.detection_threshold / max(auto_params.sigma, 1e-6)), 5.0),
    )
    seen_xy = np.column_stack(
        [
            np.asarray(init_guesses["x_0"], dtype=float),
            np.asarray(init_guesses["y_0"], dtype=float),
        ]
    )
    # Exclude core-mismatch residuals right on top of fitted stars while allowing close companions
    min_new_sep = max(1.5, 0.75 * float(auto_params.fwhm))
    active_runner: Any = None

    def _current_known_xy() -> np.ndarray:
        return _extract_known_xy(active_runner, seen_xy)

    def _residual_finder(residual_data: np.ndarray, mask: np.ndarray | None = None):
        nonlocal seen_xy
        # Scale residual by local pixel error (sky + source Poisson) so bright-star
        # Poisson residuals do not trigger false detections on top of fitted stars.
        snr_map = np.asarray(residual_data, dtype=float) / np.maximum(error_map, 1e-6)
        found = base_finder(snr_map, mask=mask)
        if found is None or len(found) == 0:
            return None
        known_xy = _current_known_xy()
        keep = []
        x_col = "x_centroid" if "x_centroid" in found.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in found.colnames else "ycentroid"
        for row_i, row in enumerate(found):
            xc, yc = float(row[x_col]), float(row[y_col])
            if len(known_xy) > 0:
                if np.min(np.hypot(known_xy[:, 0] - xc, known_xy[:, 1] - yc)) < min_new_sep:
                    continue
            keep.append(row_i)
        if not keep:
            return None
        kept = found[keep]
        if "id" in kept.colnames and len(kept) > 0:
            kept["id"] = np.arange(1, len(kept) + 1, dtype=int)
        new_xy = np.column_stack(
            [
                np.asarray(kept[x_col], dtype=float),
                np.asarray(kept[y_col], dtype=float),
            ]
        )
        seen_xy = np.vstack([known_xy, new_xy]) if len(known_xy) > 0 else new_xy
        return kept

    if hasattr(ppsf, "IterativePSFPhotometry") and hasattr(ppsf, "SourceGrouper"):
        grouper = build_safe_source_grouper(grouping_radius)
        sig_params = inspect.signature(ppsf.IterativePSFPhotometry).parameters
        kwargs: dict[str, Any] = {
            "psf_model": psf_model,
            "fit_shape": fitshape,
            "finder": _residual_finder,
            "grouper": grouper,
            "maxiters": int(cfg.niters),
            "aperture_radius": float(aperture_radius),
            "progress_bar": False,
        }
        if "mode" in sig_params:
            kwargs["mode"] = "all"
        if "sub_shape" in sig_params:
            kwargs["sub_shape"] = (int(stamp_size), int(stamp_size))

        runner = ppsf.IterativePSFPhotometry(**kwargs)
        active_runner = runner
        modern_init = init_guesses.copy()
        if "flux_0" in modern_init.colnames and "flux_init" not in modern_init.colnames:
            modern_init.rename_column("flux_0", "flux_init")
        result_tab = runner(image_sub, error=error_map, init_params=modern_init)
        resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
        if "mode" not in sig_params and hasattr(ppsf, "PSFPhotometry") and len(result_tab) > 0:
            # Photutils 1.9 lacks mode='all'; refit all sources together to deblend neighbors
            built = _build_joint_init(result_tab, "flux_init")
            if built is not None:
                good_idx, seq_ids, joint_init = built
                joint_fit = ppsf.PSFPhotometry(
                    psf_model=psf_model,
                    fit_shape=fitshape,
                    finder=None,
                    grouper=grouper,
                    aperture_radius=float(aperture_radius),
                    progress_bar=False,
                )
                joint_tab = joint_fit(image_sub, error=error_map, init_params=joint_init)
                result_tab = _merge_joint_fit(result_tab, joint_tab, good_idx, seq_ids, cfg.niters)
                raw_residual = joint_fit.make_residual_image(
                    image_sub, psf_shape=(resid_dim, resid_dim)
                )
                resid = build_accepted_residual_image(
                    image_sub, result_tab, psf_model, resid_dim, fallback_residual=raw_residual
                )
                return result_tab, np.asarray(resid, dtype=np.float64)
        raw_residual = runner.make_residual_image(image_sub, psf_shape=(resid_dim, resid_dim))
        resid = build_accepted_residual_image(
            image_sub, result_tab, psf_model, resid_dim, fallback_residual=raw_residual
        )
        return result_tab, np.asarray(resid, dtype=np.float64)

    if hasattr(ppsf, "IterativelySubtractedPSFPhotometry") and hasattr(ppsf, "DAOGroup"):
        from astropy.modeling.fitting import LevMarLSQFitter

        logger.warning(
            "Photutils IterativelySubtractedPSFPhotometry fallback does not support "
            "pixel error weighting."
        )
        grouper = ppsf.DAOGroup(crit_separation=float(grouping_radius))
        legacy_sig = inspect.signature(ppsf.IterativelySubtractedPSFPhotometry).parameters
        legacy_kwargs: dict[str, Any] = {
            "finder": _residual_finder,
            "group_maker": grouper,
            "bkg_estimator": None,
            "psf_model": psf_model,
            "fitter": LevMarLSQFitter(),
            "niters": int(cfg.niters),
            "fitshape": fitshape,
            "aperture_radius": max(1, int(round(aperture_radius))),
        }
        if "subshape" in legacy_sig:
            legacy_kwargs["subshape"] = (int(stamp_size), int(stamp_size))
        runner = ppsf.IterativelySubtractedPSFPhotometry(**legacy_kwargs)
        active_runner = runner
        result_tab = runner(image=image_sub, init_guesses=init_guesses)
        resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
        if hasattr(ppsf, "BasicPSFPhotometry") and len(result_tab) > 0:
            # Perform one final simultaneous group fit over all discovered + initial stars
            built = _build_joint_init(result_tab, "flux_0")
            if built is not None:
                good_idx, seq_ids, joint_init = built
                basic_sig = inspect.signature(ppsf.BasicPSFPhotometry).parameters
                basic_kwargs: dict[str, Any] = {
                    "group_maker": grouper,
                    "bkg_estimator": None,
                    "psf_model": psf_model,
                    "fitter": LevMarLSQFitter(),
                    "fitshape": fitshape,
                    "finder": None,
                    "aperture_radius": max(1, int(round(aperture_radius))),
                }
                if "subshape" in basic_sig:
                    basic_kwargs["subshape"] = (int(stamp_size), int(stamp_size))
                joint_legacy = ppsf.BasicPSFPhotometry(**basic_kwargs)
                joint_tab = joint_legacy(image=image_sub, init_guesses=joint_init)
                result_tab = _merge_joint_fit(result_tab, joint_tab, good_idx, seq_ids, cfg.niters)
                resid = build_accepted_residual_image(
                    image_sub,
                    result_tab,
                    psf_model,
                    resid_dim,
                    fallback_residual=None,
                )
                return result_tab, np.asarray(resid, dtype=np.float64)
        resid = build_accepted_residual_image(
            image_sub,
            result_tab,
            psf_model,
            resid_dim,
            fallback_residual=None,
        )
        return result_tab, np.asarray(resid, dtype=np.float64)

    raise ImportError(
        "Compatible Photutils IterativePSFPhotometry or "
        "IterativelySubtractedPSFPhotometry not found."
    )


def run_allstar(
    data: np.ndarray,
    daomag_table: Table,
    psf_model: Any,
    auto_params: AutoParams,
    config: AllstarConfig | None = None,
    stamp_size: int = 21,
    header: fits.Header | None = None,
    output_base: str | None = None,
    fits_label: str = "image",
) -> tuple[Table, np.ndarray]:
    """Execute Task 5 (ALLSTAR): iterative group fit, model subtraction, and diagnostics."""
    cfg = config or AllstarConfig()
    fit_size = resolve_fit_box_size(auto_params.fwhm, mult=cfg.fit_box_fwhm_mult)
    grouping_radius = cfg.grouping_radius_fwhm_mult * float(auto_params.fwhm)
    init_guesses = prepare_fit_inputs(
        daomag_table,
        data.shape,
        fit_size,
        stage_name="ALLSTAR",
        data=data,
        grouping_radius=grouping_radius,
    )
    image_sub = np.asarray(data, dtype=np.float64) - float(auto_params.sky)

    if len(init_guesses) == 0:
        empty = Table()
        for col in ALLSTAR_BASE_COLUMNS + ["flux_fit", "flux_err"]:
            empty[col] = np.array([], dtype=int if col == "niter" else float)
        residual_image = image_sub.copy()
        if output_base is not None:
            save_table_csv(
                empty,
                f"{output_base}_allstar_photometry.csv",
                columns=ALLSTAR_BASE_COLUMNS,
                label="ALLSTAR photometry results",
            )
            save_residual_fits(
                f"{output_base}_allstar_residual.fits", residual_image, header=header
            )
        return empty, residual_image

    error_map = build_pixel_error_map(data, auto_params)
    raw_res, residual_image = _run_iterative_photutils(
        image_sub=image_sub,
        error_map=error_map,
        psf_model=psf_model,
        init_guesses=init_guesses,
        auto_params=auto_params,
        cfg=cfg,
        fit_size=fit_size,
        stamp_size=stamp_size,
    )

    allstar_table = normalize_photutils_result_columns(raw_res)
    allstar_table = populate_psf_catalog_metrics(
        allstar_table,
        data=data,
        psf_model=psf_model,
        auto_params=auto_params,
        fit_size=fit_size,
        zero_point=cfg.zero_point,
        residual_image=residual_image,
    )

    allstar_table["chi"] = np.sqrt(
        np.maximum(np.asarray(allstar_table["chi_squared"], dtype=float), 0.0)
    )
    allstar_table["msky"] = np.full(len(allstar_table), float(auto_params.sky), dtype=float)
    if "iter_detected" in allstar_table.colnames:
        allstar_table["niter"] = np.asarray(allstar_table["iter_detected"], dtype=int)
    else:
        allstar_table["niter"] = np.full(len(allstar_table), int(cfg.niters), dtype=int)

    logger.info("ALLSTAR completed: %d sources fitted.", len(allstar_table))

    if output_base is not None:
        allstar_cols = [c for c in ALLSTAR_BASE_COLUMNS if c in allstar_table.colnames]
        save_table_csv(
            allstar_table,
            f"{output_base}_allstar_photometry.csv",
            columns=allstar_cols,
            label="ALLSTAR photometry results",
        )
        plot_allstar_sources(
            data=data,
            allstar_table=allstar_table,
            fwhm=auto_params.fwhm,
            out_path=f"{output_base}_allstar_sources.png",
            title=f"ALLSTAR Fitted Sources - {fits_label}",
        )
        save_residual_fits(f"{output_base}_allstar_residual.fits", residual_image, header=header)
        plot_allstar_residual(
            data=data,
            sky=auto_params.sky,
            residual_image=residual_image,
            out_path=f"{output_base}_allstar_residual.png",
            title=f"ALLSTAR Residual - {fits_label}",
        )

    return allstar_table, residual_image
