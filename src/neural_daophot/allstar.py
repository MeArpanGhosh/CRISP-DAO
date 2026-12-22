"""Task 5 (ALLSTAR): iterative simultaneous group-fit, subtraction, and residual refit."""

from __future__ import annotations

import inspect
import logging
import warnings
from typing import Any

import numpy as np
import photutils.psf as ppsf
from astropy.io import fits
from astropy.nddata.utils import overlap_slices
from astropy.stats import SigmaClip, sigma_clip
from astropy.table import Table, vstack
from photutils.aperture import CircularAnnulus
from photutils.background import Background2D, BkgZoomInterpolator, MedianBackground
from photutils.detection import IRAFStarFinder

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import ALLSTAR_APCORR_COLUMNS, ALLSTAR_BASE_COLUMNS, AllstarConfig
from neural_daophot.diagnostics import plot_allstar_residual, plot_allstar_sources
from neural_daophot.io_utils import save_residual_fits, save_table_csv
from neural_daophot.psf import (
    _connected_components_within_radius,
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


_HARD_QUARANTINE_FLAGS = 2 | 4 | 64 | 128 | 256 | 4096


def _col_or_fallback(tab: Table, candidates: tuple[str, ...]) -> str | None:
    """Return the first column name in `candidates` present in `tab`."""
    for name in candidates:
        if name in tab.colnames:
            return name
    return None


def _to_plain_unmasked_table(tbl: Table) -> Table:
    """Convert QTable or masked-column Table into a plain unmasked Astropy Table."""
    out = Table()
    for col_name in tbl.colnames:
        col = tbl[col_name]
        raw = col.value if hasattr(col, "value") and not hasattr(col, "filled") else col
        if hasattr(raw, "filled"):
            kind = np.asarray(raw.data).dtype.kind
            fill_val: Any = 0 if kind in ("i", "u") else (False if kind == "b" else np.nan)
            arr = np.asarray(raw.filled(fill_val))
        else:
            arr = np.asarray(raw)
        if arr.dtype.kind == "O":
            out[col_name] = np.array(
                ["" if v is np.ma.masked else v for v in arr],
                dtype=object,
            )
        else:
            out[col_name] = arr
    return out


def _attach_iter_detected(
    tab: Table,
    iter_detected: dict[int, int],
    default_iter: int = 1,
) -> Table:
    """Attach `iter_detected` strictly by unique source `id` lookup."""
    out = _to_plain_unmasked_table(tab)
    if "id" in out.colnames and len(out) > 0:
        out["iter_detected"] = np.array(
            [iter_detected.get(int(sid), int(default_iter)) for sid in out["id"]],
            dtype=int,
        )
    else:
        out["iter_detected"] = np.full(len(out), int(default_iter), dtype=int)
    return out


def _combine_result_tables(tables: list[Table]) -> Table:
    """Stack active and quarantined Photutils result tables cleanly without column mismatches."""
    non_empty = [_to_plain_unmasked_table(t) for t in tables if len(t) > 0]
    if not non_empty:
        return _to_plain_unmasked_table(tables[0]) if tables else Table()
    if len(non_empty) == 1:
        return non_empty[0]

    ordered_cols: list[str] = []
    seen_cols: set[str] = set()
    col_dtypes: dict[str, np.dtype] = {}
    for t in non_empty:
        for col in t.colnames:
            if col not in seen_cols:
                seen_cols.add(col)
                ordered_cols.append(col)
                col_dtypes[col] = np.asarray(t[col]).dtype

    aligned: list[Table] = []
    for t in non_empty:
        n_rows = len(t)
        aligned_t = Table()
        for col in ordered_cols:
            if col in t.colnames:
                aligned_t[col] = np.asarray(t[col])
            else:
                dt = col_dtypes[col]
                if dt.kind in ("i", "u"):
                    aligned_t[col] = np.zeros(n_rows, dtype=dt)
                elif dt.kind == "b":
                    aligned_t[col] = np.zeros(n_rows, dtype=bool)
                elif dt.kind in ("f", "c"):
                    aligned_t[col] = np.full(n_rows, np.nan, dtype=float)
                else:
                    aligned_t[col] = np.full(n_rows, "", dtype=object)
        aligned.append(aligned_t)
    return vstack(aligned, metadata_conflicts="silent")


def _prepare_fit_eligible_mask(
    xs: np.ndarray,
    ys: np.ndarray,
    image_sub: np.ndarray,
    fit_size: int,
    grouping_radius: float,
    extra_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Apply `prepare_fit_inputs` boundary, finite-pixel, and group-DOF checks cleanly."""
    height, width = image_sub.shape
    edge_margin = fit_size // 2 + 1
    valid_mask = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & (xs > edge_margin)
        & (xs < width - edge_margin)
        & (ys > edge_margin)
        & (ys < height - edge_margin)
    )
    if extra_valid is not None:
        valid_mask &= np.asarray(extra_valid, dtype=bool)

    fitshape = (int(fit_size), int(fit_size))
    for idx in np.flatnonzero(valid_mask):
        try:
            slc_y, slc_x = overlap_slices(
                (height, width), fitshape, (float(ys[idx]), float(xs[idx])), mode="trim"
            )[0]
        except Exception:
            valid_mask[idx] = False
            continue
        if int(np.sum(np.isfinite(image_sub[slc_y, slc_x]))) < 3:
            valid_mask[idx] = False

    if grouping_radius > 0 and np.sum(valid_mask) > 1:
        surv_idx = np.flatnonzero(valid_mask)
        coords = np.column_stack([xs[surv_idx], ys[surv_idx]])
        labels = _connected_components_within_radius(coords, float(grouping_radius))
        counts = np.bincount(labels)
        members_by_comp: dict[int, list[int]] = {}
        for pos_i in range(len(labels)):
            c_int = int(labels[pos_i])
            if counts[c_int] > 1:
                members_by_comp.setdefault(c_int, []).append(pos_i)
        for members in members_by_comp.values():
            k = len(members)
            unique_pixels: set[tuple[int, int]] = set()
            for m_pos in members:
                g_idx = int(surv_idx[m_pos])
                try:
                    slc_y, slc_x = overlap_slices(
                        (height, width),
                        fitshape,
                        (float(ys[g_idx]), float(xs[g_idx])),
                        mode="trim",
                    )[0]
                except Exception:
                    continue
                y0 = slc_y.start or 0
                x0 = slc_x.start or 0
                rel_y, rel_x = np.nonzero(np.isfinite(image_sub[slc_y, slc_x]))
                for r_idx in range(len(rel_y)):
                    unique_pixels.add((y0 + int(rel_y[r_idx]), x0 + int(rel_x[r_idx])))
            if len(unique_pixels) < 3 * k:
                valid_mask[surv_idx[members]] = False
    return valid_mask


def _normalize_modern_init(init_guesses: Table) -> tuple[Table, dict[int, int], int]:
    """Normalize initial ALLSTAR guesses to `(id, x_init, y_init, flux_init)` with unique IDs."""
    tbl = _to_plain_unmasked_table(init_guesses)
    n_rows = len(tbl)
    if "id" in tbl.colnames and n_rows > 0:
        raw_ids = [int(v) for v in tbl["id"]]
        if len(set(raw_ids)) == n_rows and min(raw_ids) > 0:
            ids = np.array(raw_ids, dtype=int)
        else:
            ids = np.arange(1, n_rows + 1, dtype=int)
    else:
        ids = np.arange(1, n_rows + 1, dtype=int)

    x_col = _col_or_fallback(tbl, ("x_init", "x_0", "xcenter"))
    y_col = _col_or_fallback(tbl, ("y_init", "y_0", "ycenter"))
    f_col = _col_or_fallback(tbl, ("flux_init", "flux_0", "flux_fit", "aperture_sum_bkgsub"))
    if x_col is None or y_col is None or f_col is None:
        raise ValueError("Initial ALLSTAR table is missing required coordinate or flux columns.")

    raw_flux = np.asarray(tbl[f_col], dtype=float)
    out = Table(
        {
            "id": ids,
            "x_init": np.asarray(tbl[x_col], dtype=float),
            "y_init": np.asarray(tbl[y_col], dtype=float),
            "flux_init": np.where(np.isfinite(raw_flux) & (raw_flux > 1.0), raw_flux, 1.0),
        }
    )
    iter_detected = {int(sid): 1 for sid in ids}
    next_id = int(max(iter_detected, default=0) + 1)
    return out, iter_detected, next_id


def _make_psf_photometry_fitter(
    psf_model: Any,
    fitshape: tuple[int, int],
    grouper: Any,
    aperture_radius: float,
    stamp_size: int,
) -> Any:
    """Instantiate Photutils `PSFPhotometry` compatibly across 1.9 / 2.x / 3.x."""
    sig_params = inspect.signature(ppsf.PSFPhotometry).parameters
    kwargs: dict[str, Any] = {
        "psf_model": psf_model,
        "fit_shape": fitshape,
        "finder": None,
        "grouper": grouper,
    }
    if "aperture_radius" in sig_params:
        kwargs["aperture_radius"] = float(aperture_radius)
    if "progress_bar" in sig_params:
        kwargs["progress_bar"] = False
    if "sub_shape" in sig_params:
        kwargs["sub_shape"] = (int(stamp_size), int(stamp_size))
    return ppsf.PSFPhotometry(**kwargs)


def _call_psf_photometry(
    fitter: Any,
    image_sub: np.ndarray,
    error_map: np.ndarray,
    nan_mask: np.ndarray,
    has_nans: bool,
    init_params: Table,
) -> Table:
    """Invoke `PSFPhotometry` cleanly across Photutils versions and mocks."""
    call_sig = inspect.signature(fitter.__call__).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_sig.values())

    fit_init = init_params.copy()
    if "x_0" in fit_init.colnames and "x_init" not in fit_init.colnames:
        fit_init.rename_column("x_0", "x_init")
    if "y_0" in fit_init.colnames and "y_init" not in fit_init.colnames:
        fit_init.rename_column("y_0", "y_init")
    if "flux_0" in fit_init.colnames and "flux_init" not in fit_init.colnames:
        fit_init.rename_column("flux_0", "flux_init")

    call_kwargs: dict[str, Any] = {"init_params": fit_init}
    if has_varkw or "error" in call_sig:
        call_kwargs["error"] = error_map
    if has_nans and (has_varkw or "mask" in call_sig):
        call_kwargs["mask"] = nan_mask
    return fitter(image_sub, **call_kwargs)


def _safe_make_residual(fitter: Any, image_sub: np.ndarray, resid_dim: int) -> np.ndarray | None:
    """Evaluate `fitter.make_residual_image` safely without subtracting local background patches."""
    make_resid = getattr(fitter, "make_residual_image", None)
    if not callable(make_resid):
        return None
    try:
        sig = inspect.signature(make_resid).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
        kwargs: dict[str, Any] = {}
        if "psf_shape" in sig or has_varkw:
            kwargs["psf_shape"] = (int(resid_dim), int(resid_dim))
        if "include_localbkg" in sig:
            kwargs["include_localbkg"] = False
        elif "include_local_bkg" in sig:
            kwargs["include_local_bkg"] = False
        raw = make_resid(image_sub, **kwargs)
        return np.asarray(raw, dtype=np.float64)
    except Exception:
        return None


def _estimate_local_sky_deltas(
    image_sub: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    r_in: float,
    r_out: float,
    *,
    datamin_sub: float | None = None,
    datamax_sub: float | None = None,
    min_pixels: int = 10,
    clip_sigma: float = 3.0,
) -> np.ndarray:
    """Estimate robust local sky residual deltas on `image_sub` around `(xs, ys)`."""
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    n_stars = len(xs_arr)
    deltas = np.zeros(n_stars, dtype=np.float64)
    if n_stars == 0:
        return deltas
    if not (np.isfinite(r_in) and np.isfinite(r_out)) or r_in <= 0.0 or r_out <= r_in:
        return deltas

    img = np.asarray(image_sub, dtype=np.float64)
    good_pix = np.isfinite(img)
    if datamin_sub is not None and np.isfinite(datamin_sub):
        good_pix &= img >= float(datamin_sub)
    if datamax_sub is not None and np.isfinite(datamax_sub):
        good_pix &= img <= float(datamax_sub)

    valid_pos = np.isfinite(xs_arr) & np.isfinite(ys_arr)
    valid_indices = np.flatnonzero(valid_pos)
    if len(valid_indices) == 0:
        return deltas

    positions = np.column_stack([xs_arr[valid_indices], ys_arr[valid_indices]])
    annuli = CircularAnnulus(positions, r_in=float(r_in), r_out=float(r_out))
    raw_masks = annuli.to_mask(method="center")
    masks = [raw_masks] if not isinstance(raw_masks, list) else raw_masks

    min_req = max(1, int(min_pixels))
    for i, m in enumerate(masks):
        orig_idx = int(valid_indices[i])
        val_cut = m.cutout(img, fill_value=np.nan)
        mask_cut = m.cutout(good_pix, fill_value=False)
        if val_cut is None or mask_cut is None:
            continue
        ann_sel = (np.asarray(m.data, dtype=np.float64) > 0.0) & np.asarray(mask_cut, dtype=bool)
        vals = np.asarray(val_cut[ann_sel], dtype=np.float64)
        if vals.size < min_req:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clipped = sigma_clip(vals, sigma=float(clip_sigma), maxiters=5, cenfunc="median")
        surviving = np.asarray(clipped.data[~clipped.mask], dtype=np.float64)
        if surviving.size < min_req:
            continue
        est = float(np.median(surviving))
        if np.isfinite(est):
            deltas[orig_idx] = est

    return deltas


def _estimate_smooth_background_2d(
    residual_data: np.ndarray,
    fwhm: float,
    *,
    datamin_sub: float | None = None,
    datamax_sub: float | None = None,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray | float:
    """Estimate coarse 2D residual sky pedestal so sloped fields don't distort hole masking."""
    resid = np.asarray(residual_data, dtype=np.float64)
    ny, nx = resid.shape
    base_invalid = ~np.isfinite(resid)
    if extra_mask is not None:
        base_invalid |= np.asarray(extra_mask, dtype=bool)

    bounds_invalid = base_invalid.copy()
    if datamin_sub is not None and np.isfinite(datamin_sub):
        bounds_invalid |= resid < float(datamin_sub)
    if datamax_sub is not None and np.isfinite(datamax_sub):
        bounds_invalid |= resid > float(datamax_sub)

    use_bounds = int(np.sum(~bounds_invalid)) >= max(16, int(0.05 * resid.size))
    bkg_mask = bounds_invalid if use_bounds else base_invalid
    valid_vals = resid[~bkg_mask]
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
            np.nan_to_num(resid, nan=fallback_med),
            box_size=(int(box_h), int(box_w)),
            filter_size=(1, 1),
            mask=bkg_mask,
            bkg_estimator=MedianBackground(),
            sigma_clip=SigmaClip(sigma=3.0),
            interpolator=BkgZoomInterpolator(order=1),
            exclude_percentile=95.0,
        )
        bkg_arr = np.asarray(bkg.background, dtype=np.float64)
        if bkg_arr.shape == resid.shape and np.all(np.isfinite(bkg_arr)):
            return bkg_arr
    except Exception:
        pass
    return fallback_med


def _collect_tab_known_xy(tab: Table, include_fitted_valid: bool = True) -> np.ndarray | None:
    """Collect known `(x, y)` from init coordinates and non-quarantined fitted coordinates."""
    if tab is None or len(tab) == 0:
        return None
    pts: list[np.ndarray] = []
    xi_col = _col_or_fallback(tab, ("x_init", "x_0", "xcenter"))
    yi_col = _col_or_fallback(tab, ("y_init", "y_0", "ycenter"))
    if xi_col is not None and yi_col is not None:
        xi = np.asarray(tab[xi_col], dtype=float)
        yi = np.asarray(tab[yi_col], dtype=float)
        ok_i = np.isfinite(xi) & np.isfinite(yi)
        if np.any(ok_i):
            pts.append(np.column_stack([xi[ok_i], yi[ok_i]]))

    if include_fitted_valid:
        xf_col = _col_or_fallback(tab, ("x_fit", "xcenter"))
        yf_col = _col_or_fallback(tab, ("y_fit", "ycenter"))
        ff_col = _col_or_fallback(tab, ("flux_fit", "flux_init"))
        if xf_col is not None and yf_col is not None:
            xf = np.asarray(tab[xf_col], dtype=float)
            yf = np.asarray(tab[yf_col], dtype=float)
            ok_f = np.isfinite(xf) & np.isfinite(yf)
            if ff_col is not None:
                ff = np.asarray(tab[ff_col], dtype=float)
                ok_f &= np.isfinite(ff) & (ff > 0.0)
            if "flags" in tab.colnames:
                ok_f &= (np.asarray(tab["flags"], dtype=int) & _HARD_QUARANTINE_FLAGS) == 0
            if np.any(ok_f):
                pts.append(np.column_stack([xf[ok_f], yf[ok_f]]))

    return np.vstack(pts) if pts else None


def _estimate_residual_adu_flux(
    residual_data: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    radius_px: float,
) -> np.ndarray:
    """Estimate positive ADU initial flux directly from the residual image around `(x, y)`."""
    ny, nx = residual_data.shape
    r_int = max(2, int(round(float(radius_px))))
    fluxes = np.empty(len(xs), dtype=float)
    for i in range(len(xs)):
        xi, yi = int(round(float(xs[i]))), int(round(float(ys[i])))
        x0, x1 = max(0, xi - r_int), min(nx, xi + r_int + 1)
        y0, y1 = max(0, yi - r_int), min(ny, yi + r_int + 1)
        patch = residual_data[y0:y1, x0:x1]
        pos = patch[np.isfinite(patch) & (patch > 0.0)]
        total = float(np.sum(pos)) if pos.size > 0 else 1.0
        fluxes[i] = max(total, 1.0)
    return fluxes


def _partition_active_and_quarantined(
    cur_tab: Table,
    image_sub: np.ndarray,
    fit_size: int,
    grouping_radius: float,
    iter_detected: dict[int, int],
) -> tuple[Table, Table | None]:
    """Split current fit table into active joint-fit survivors and quarantined failed rows."""
    plain = _to_plain_unmasked_table(cur_tab)
    if len(plain) == 0:
        empty_init = Table(
            {
                "id": np.array([], dtype=int),
                "x_init": np.array([], dtype=float),
                "y_init": np.array([], dtype=float),
                "flux_init": np.array([], dtype=float),
            }
        )
        return empty_init, None

    x_col = _col_or_fallback(plain, ("x_fit", "xcenter", "x_init", "x_0"))
    y_col = _col_or_fallback(plain, ("y_fit", "ycenter", "y_init", "y_0"))
    f_col = _col_or_fallback(plain, ("flux_fit", "flux_init", "flux_0"))
    if x_col is None or y_col is None or f_col is None:
        return Table(
            {
                "id": np.array([], dtype=int),
                "x_init": np.array([], dtype=float),
                "y_init": np.array([], dtype=float),
                "flux_init": np.array([], dtype=float),
            }
        ), _attach_iter_detected(plain, iter_detected)

    xf = np.asarray(plain[x_col], dtype=float)
    yf = np.asarray(plain[y_col], dtype=float)
    ff = np.asarray(plain[f_col], dtype=float)
    extra = np.isfinite(ff) & (ff > 0.0)
    if "flags" in plain.colnames:
        extra &= (np.asarray(plain["flags"], dtype=int) & _HARD_QUARANTINE_FLAGS) == 0

    surv_mask = _prepare_fit_eligible_mask(
        xf,
        yf,
        image_sub=image_sub,
        fit_size=fit_size,
        grouping_radius=grouping_radius,
        extra_valid=extra,
    )
    fail_mask = ~surv_mask

    quarantined = (
        _attach_iter_detected(plain[fail_mask], iter_detected) if np.any(fail_mask) else None
    )
    ids = np.asarray(plain["id"][surv_mask], dtype=int)
    survivors_init = Table(
        {
            "id": ids,
            "x_init": xf[surv_mask],
            "y_init": yf[surv_mask],
            "flux_init": ff[surv_mask],
        }
    )
    return survivors_init, quarantined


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
    """Execute iterative group PSF photometry with explicit `PSFPhotometry` or 1.x fallback."""
    fitshape = (fit_size, fit_size)
    grouping_radius = cfg.grouping_radius_fwhm_mult * float(auto_params.fwhm)
    aperture_radius = max(1.0, cfg.aperture_radius_fwhm_mult * float(auto_params.fwhm))
    r_in_sky, r_out_sky = cfg.resolve_annulus_radii(auto_params.fwhm)
    global_sky = float(auto_params.sky)
    datamin_sub = (
        float(auto_params.datamin) - global_sky if np.isfinite(auto_params.datamin) else None
    )
    datamax_sub = (
        float(auto_params.datamax) - global_sky if np.isfinite(auto_params.datamax) else None
    )
    niters = max(int(cfg.niters), 1)
    nan_mask = ~np.isfinite(image_sub)
    has_nans = bool(np.any(nan_mask))

    snr_threshold = max(float(auto_params.detection_threshold / max(auto_params.sigma, 1e-6)), 5.0)
    min_peak_snr = max(0.6 * snr_threshold, 3.0)
    base_finder = IRAFStarFinder(
        fwhm=float(auto_params.fwhm),
        threshold=snr_threshold,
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
        # Scale residual by local pixel error (sky + source Poisson) and mask deep negative holes
        # so neither bright-star wings nor hole sidelobes trigger false residual detections.
        resid_arr = np.asarray(residual_data, dtype=np.float64)
        base_mask = mask if mask is not None else (nan_mask if has_nans else None)
        if cfg.local_sky:
            pedestal = _estimate_smooth_background_2d(
                resid_arr,
                auto_params.fwhm,
                datamin_sub=datamin_sub,
                datamax_sub=datamax_sub,
                extra_mask=base_mask,
            )
            resid_for_find = resid_arr - pedestal
        else:
            resid_for_find = resid_arr
        snr_raw = resid_for_find / np.maximum(error_map, 1e-6)
        hole_mask = ~np.isfinite(snr_raw) | (snr_raw < -5.0)
        finder_mask = (base_mask | hole_mask) if base_mask is not None else hole_mask
        snr_map = np.where(finder_mask, 0.0, snr_raw)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No sources were found.*")
            found = base_finder(snr_map, mask=finder_mask)
        if found is None or len(found) == 0:
            return None
        known_xy = _current_known_xy()
        keep = []
        ny_r, nx_r = snr_map.shape
        x_col = "x_centroid" if "x_centroid" in found.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in found.colnames else "ycentroid"
        for row_i, row in enumerate(found):
            xc, yc = float(row[x_col]), float(row[y_col])
            if not (np.isfinite(xc) and np.isfinite(yc)):
                continue
            xi, yi = int(round(xc)), int(round(yc))
            if xi < 0 or xi >= nx_r or yi < 0 or yi >= ny_r:
                continue
            y0, y1 = max(0, yi - 1), min(ny_r, yi + 2)
            x0, x1 = max(0, xi - 1), min(nx_r, xi + 2)
            if float(np.max(snr_map[y0:y1, x0:x1])) < min_peak_snr:
                continue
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

    if hasattr(ppsf, "PSFPhotometry") and hasattr(ppsf, "SourceGrouper"):
        grouper = build_safe_source_grouper(grouping_radius)
        resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
        modern_init, iter_detected, next_id = _normalize_modern_init(init_guesses)
        if cfg.local_sky:
            modern_init["local_bkg"] = _estimate_local_sky_deltas(
                image_sub,
                np.asarray(modern_init["x_init"], dtype=float),
                np.asarray(modern_init["y_init"], dtype=float),
                r_in_sky,
                r_out_sky,
                datamin_sub=datamin_sub,
                datamax_sub=datamax_sub,
            )

        cur_fitter = _make_psf_photometry_fitter(
            psf_model=psf_model,
            fitshape=fitshape,
            grouper=grouper,
            aperture_radius=aperture_radius,
            stamp_size=stamp_size,
        )
        cur_tab = _call_psf_photometry(
            cur_fitter,
            image_sub=image_sub,
            error_map=error_map,
            nan_mask=nan_mask,
            has_nans=has_nans,
            init_params=modern_init,
        )
        quarantined_tables: list[Table] = []

        if niters > 1:
            for iter_num in range(2, niters + 1):
                cur_raw_resid = _safe_make_residual(cur_fitter, image_sub, resid_dim)
                cur_resid = build_accepted_residual_image(
                    image_sub,
                    cur_tab,
                    psf_model,
                    resid_dim,
                    fallback_residual=cur_raw_resid,
                )
                tab_xy = _collect_tab_known_xy(cur_tab, include_fitted_valid=True)
                if tab_xy is not None:
                    seen_xy = np.vstack([seen_xy, tab_xy]) if len(seen_xy) > 0 else tab_xy

                found_new = _residual_finder(cur_resid, mask=nan_mask if has_nans else None)
                if found_new is None or len(found_new) == 0:
                    break

                nx_col = "x_centroid" if "x_centroid" in found_new.colnames else "xcentroid"
                ny_col = "y_centroid" if "y_centroid" in found_new.colnames else "ycentroid"
                new_xs = np.asarray(found_new[nx_col], dtype=float)
                new_ys = np.asarray(found_new[ny_col], dtype=float)
                elig_new = _prepare_fit_eligible_mask(
                    new_xs,
                    new_ys,
                    image_sub=image_sub,
                    fit_size=fit_size,
                    grouping_radius=grouping_radius,
                )
                if not np.any(elig_new):
                    break
                new_xs = new_xs[elig_new]
                new_ys = new_ys[elig_new]

                survivors_init, q_tab = _partition_active_and_quarantined(
                    cur_tab,
                    image_sub=image_sub,
                    fit_size=fit_size,
                    grouping_radius=grouping_radius,
                    iter_detected=iter_detected,
                )
                if q_tab is not None and len(q_tab) > 0:
                    quarantined_tables.append(q_tab)
                    q_xy = _collect_tab_known_xy(q_tab, include_fitted_valid=False)
                    if q_xy is not None:
                        seen_xy = np.vstack([seen_xy, q_xy])

                n_new = len(new_xs)
                new_ids = np.arange(next_id, next_id + n_new, dtype=int)
                for sid in new_ids:
                    iter_detected[int(sid)] = iter_num
                next_id += n_new
                new_init = Table(
                    {
                        "id": new_ids,
                        "x_init": new_xs,
                        "y_init": new_ys,
                        "flux_init": _estimate_residual_adu_flux(
                            cur_resid, new_xs, new_ys, aperture_radius
                        ),
                    }
                )
                if cfg.local_sky:
                    survivors_init["local_bkg"] = _estimate_local_sky_deltas(
                        cur_resid,
                        np.asarray(survivors_init["x_init"], dtype=float),
                        np.asarray(survivors_init["y_init"], dtype=float),
                        r_in_sky,
                        r_out_sky,
                        datamin_sub=datamin_sub,
                        datamax_sub=datamax_sub,
                    )
                    new_init["local_bkg"] = _estimate_local_sky_deltas(
                        cur_resid,
                        new_xs,
                        new_ys,
                        r_in_sky,
                        r_out_sky,
                        datamin_sub=datamin_sub,
                        datamax_sub=datamax_sub,
                    )
                joint_init = (
                    vstack([survivors_init, new_init], metadata_conflicts="silent")
                    if len(survivors_init) > 0
                    else new_init
                )

                cur_fitter = _make_psf_photometry_fitter(
                    psf_model=psf_model,
                    fitshape=fitshape,
                    grouper=grouper,
                    aperture_radius=aperture_radius,
                    stamp_size=stamp_size,
                )
                cur_tab = _call_psf_photometry(
                    cur_fitter,
                    image_sub=image_sub,
                    error_map=error_map,
                    nan_mask=nan_mask,
                    has_nans=has_nans,
                    init_params=joint_init,
                )

        active_final = _attach_iter_detected(cur_tab, iter_detected, default_iter=1)
        result_tab = (
            _combine_result_tables([active_final, *quarantined_tables])
            if quarantined_tables
            else active_final
        )
        raw_residual = (
            _safe_make_residual(cur_fitter, image_sub, resid_dim)
            if not quarantined_tables
            else None
        )
        resid = build_accepted_residual_image(
            image_sub,
            result_tab,
            psf_model,
            resid_dim,
            fallback_residual=raw_residual,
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
    global_sky = float(auto_params.sky)
    if cfg.local_sky and "local_bkg" in allstar_table.colnames:
        local_deltas = np.asarray(allstar_table["local_bkg"], dtype=float)
        allstar_table["msky"] = np.where(
            np.isfinite(local_deltas),
            global_sky + local_deltas,
            global_sky,
        )
    elif cfg.local_sky:
        r_in_sky, r_out_sky = cfg.resolve_annulus_radii(auto_params.fwhm)
        datamin_sub = (
            float(auto_params.datamin) - global_sky if np.isfinite(auto_params.datamin) else None
        )
        datamax_sub = (
            float(auto_params.datamax) - global_sky if np.isfinite(auto_params.datamax) else None
        )
        local_deltas = _estimate_local_sky_deltas(
            residual_image,
            np.asarray(allstar_table["xcenter"], dtype=float),
            np.asarray(allstar_table["ycenter"], dtype=float),
            r_in_sky,
            r_out_sky,
            datamin_sub=datamin_sub,
            datamax_sub=datamax_sub,
        )
        allstar_table["msky"] = global_sky + local_deltas
    else:
        allstar_table["msky"] = np.full(len(allstar_table), global_sky, dtype=float)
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
