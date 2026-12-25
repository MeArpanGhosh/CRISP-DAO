"""Task 5 (ALLSTAR): iterative simultaneous group-fit, subtraction, and residual refit."""

from __future__ import annotations

import inspect
import logging
import time
import warnings
from typing import Any

import numpy as np
import photutils.psf as ppsf
from astropy.io import fits
from astropy.nddata.utils import overlap_slices
from astropy.stats import mad_std, sigma_clip
from astropy.table import Table, vstack
from photutils.aperture import CircularAnnulus
from photutils.detection import IRAFStarFinder

from neural_daophot.auto_params import (
    AutoParams,
    build_star_finder,
    estimate_local_residual_sigma,
    estimate_smooth_background_2d,
)
from neural_daophot.config import (
    ALLSTAR_APCORR_COLUMNS,
    ALLSTAR_BASE_COLUMNS,
    AllstarConfig,
    default_finder_shape_bounds,
)
from neural_daophot.diagnostics import plot_allstar_residual, plot_allstar_sources
from neural_daophot.io_utils import save_residual_fits, save_table_csv
from neural_daophot.psf import (
    FATAL_PHOTUTILS_FLAGS,
    _connected_components_within_radius,
    _extract_flags_array,
    assign_bounded_group_ids,
    build_accepted_residual_image,
    build_pixel_error_map,
    build_psf_photometry_fitter,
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
    *,
    xy_bounds: float | None = None,
    max_group_size: int | None = None,
    fitter_maxiters: int | None = None,
) -> Any:
    """Instantiate Photutils `PSFPhotometry` compatibly across 1.9 / 2.x / 3.x."""
    return build_psf_photometry_fitter(
        psf_model=psf_model,
        fitshape=fitshape,
        grouper=grouper,
        aperture_radius=aperture_radius,
        stamp_size=stamp_size,
        xy_bounds=xy_bounds,
        max_group_size=max_group_size,
        fitter_maxiters=fitter_maxiters,
        psf_photometry_cls=ppsf.PSFPhotometry,
    )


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

    # Photutils <= 2.2 assumes contiguous 1..N `id` indexing internally; normalize and remap back.
    orig_ids: np.ndarray | None = None
    if "id" in fit_init.colnames and len(fit_init) > 0:
        orig_ids = np.asarray(fit_init["id"], dtype=int).copy()
        fit_init["id"] = np.arange(1, len(fit_init) + 1, dtype=int)

    call_kwargs: dict[str, Any] = {"init_params": fit_init}
    if has_varkw or "error" in call_sig:
        call_kwargs["error"] = error_map
    if has_nans and (has_varkw or "mask" in call_sig):
        call_kwargs["mask"] = nan_mask
    res_tab = fitter(image_sub, **call_kwargs)
    if orig_ids is not None and "id" in res_tab.colnames and len(res_tab) > 0:
        remapped_ids = np.asarray(res_tab["id"], dtype=int).copy()
        for out_idx, raw_rid in enumerate(remapped_ids):
            pos = int(raw_rid) - 1
            if 0 <= pos < len(orig_ids):
                remapped_ids[out_idx] = int(orig_ids[pos])
        res_tab["id"] = remapped_ids
    return res_tab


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


def _collect_tab_known_points(
    tab: Table,
    include_fitted_valid: bool = True,
    *,
    default_sigma: float = 1.0,
    gain: float = 1.0,
    psf_unit_peak: float = 0.1,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Collect known `(x, y)`, fluxes, and SNRs from init and non-quarantined fitted rows."""
    if tab is None or len(tab) == 0:
        return None, None, None
    pts: list[np.ndarray] = []
    flxs: list[np.ndarray] = []
    snrs: list[np.ndarray] = []
    eff_area = 2.0 / max(float(psf_unit_peak), 1e-4)
    gain_safe = max(float(gain), 1e-12)

    def _approx_snr(flux_vals: np.ndarray) -> np.ndarray:
        denom = np.sqrt(
            np.maximum(flux_vals, 0.0) / gain_safe + eff_area * float(default_sigma) ** 2
        )
        return np.where(
            np.isfinite(flux_vals) & (flux_vals > 0.0),
            flux_vals / np.maximum(denom, 1e-12),
            np.nan,
        )

    xi_col = _col_or_fallback(tab, ("x_init", "x_0", "xcenter"))
    yi_col = _col_or_fallback(tab, ("y_init", "y_0", "ycenter"))
    fi_col = _col_or_fallback(tab, ("flux_init", "flux_0"))
    if xi_col is not None and yi_col is not None:
        xi = np.asarray(tab[xi_col], dtype=float)
        yi = np.asarray(tab[yi_col], dtype=float)
        ok_i = np.isfinite(xi) & np.isfinite(yi)
        if np.any(ok_i):
            pts.append(np.column_stack([xi[ok_i], yi[ok_i]]))
            if include_fitted_valid and fi_col is not None:
                fi = np.asarray(tab[fi_col], dtype=float)
                fi_sub = np.where(np.isfinite(fi) & (fi > 0.0), fi[ok_i], np.nan)
                flxs.append(fi_sub)
                snrs.append(_approx_snr(fi_sub))
            else:
                n_i = int(np.sum(ok_i))
                flxs.append(np.full(n_i, np.nan, dtype=float))
                snrs.append(np.full(n_i, np.nan, dtype=float))

    if include_fitted_valid:
        xf_col = _col_or_fallback(tab, ("x_fit", "xcenter"))
        yf_col = _col_or_fallback(tab, ("y_fit", "ycenter"))
        ff_col = _col_or_fallback(tab, ("flux_fit", "flux_init"))
        fe_col = _col_or_fallback(tab, ("flux_err", "flux_unc"))
        if xf_col is not None and yf_col is not None:
            xf = np.asarray(tab[xf_col], dtype=float)
            yf = np.asarray(tab[yf_col], dtype=float)
            ok_f = np.isfinite(xf) & np.isfinite(yf)
            ff = np.asarray(tab[ff_col], dtype=float) if ff_col is not None else None
            if ff is not None:
                ok_f &= np.isfinite(ff) & (ff > 0.0)
            flags_arr = _extract_flags_array(tab)
            if flags_arr is not None:
                ok_f &= (flags_arr & FATAL_PHOTUTILS_FLAGS) == 0
            if np.any(ok_f):
                pts.append(np.column_stack([xf[ok_f], yf[ok_f]]))
                if ff is not None:
                    ff_sub = ff[ok_f]
                    flxs.append(ff_sub)
                    if fe_col is not None:
                        fe = np.asarray(tab[fe_col], dtype=float)[ok_f]
                        snr_fit = np.where(
                            np.isfinite(fe) & (fe > 0.0),
                            ff_sub / np.maximum(fe, 1e-12),
                            _approx_snr(ff_sub),
                        )
                        snrs.append(snr_fit)
                    else:
                        snrs.append(_approx_snr(ff_sub))
                else:
                    n_f = int(np.sum(ok_f))
                    flxs.append(np.full(n_f, np.nan, dtype=float))
                    snrs.append(np.full(n_f, np.nan, dtype=float))

    if not pts:
        return None, None, None
    return np.vstack(pts), np.concatenate(flxs), np.concatenate(snrs)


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
    flags_arr = _extract_flags_array(plain)
    if flags_arr is not None:
        extra &= (flags_arr & FATAL_PHOTUTILS_FLAGS) == 0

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

    snr_threshold = max(float(auto_params.detection_threshold / max(auto_params.sigma, 1e-6)), 2.5)
    min_peak_snr = max(0.65 * snr_threshold, 2.5)
    res_slo, res_shi, res_rlo, res_rhi = default_finder_shape_bounds(
        cfg.finder_type, residual_pass=True
    )
    min_sep_px = float(cfg.min_separation_fwhm) * float(auto_params.fwhm)
    finder_cls_override = IRAFStarFinder if cfg.finder_type == "iraf" else None
    base_finder = build_star_finder(
        cfg.finder_type,
        fwhm=float(auto_params.fwhm),
        threshold=snr_threshold,
        sharplo=res_slo,
        sharphi=res_shi,
        roundlo=res_rlo,
        roundhi=res_rhi,
        min_separation=min_sep_px,
        finder_cls=finder_cls_override,
    )
    seen_xy = np.column_stack(
        [
            np.asarray(init_guesses["x_0"], dtype=float),
            np.asarray(init_guesses["y_0"], dtype=float),
        ]
    )
    ny_im, nx_im = image_sub.shape
    cy0, cx0 = (ny_im - 1) / 2.0, (nx_im - 1) / 2.0
    r_eval = max(2, int(round(1.5 * float(auto_params.fwhm))))
    gy0 = max(0, int(round(cy0)) - r_eval)
    gy1 = min(ny_im, int(round(cy0)) + r_eval + 1)
    gx0 = max(0, int(round(cx0)) - r_eval)
    gx1 = min(nx_im, int(round(cx0)) + r_eval + 1)
    psf_unit_peak = 0.0
    if gy1 > gy0 and gx1 > gx0:
        eg_y, eg_x = np.mgrid[gy0:gy1, gx0:gx1]
        try:
            psf_unit_peak = float(np.max(psf_model.evaluate(eg_x, eg_y, 1.0, cx0, cy0)))
        except Exception:
            psf_unit_peak = 0.0
    if not np.isfinite(psf_unit_peak) or psf_unit_peak <= 1e-6:
        psf_unit_peak = 0.88 / max(float(auto_params.fwhm) ** 2, 1.0)

    seen_flux = (
        np.asarray(init_guesses["flux_0"], dtype=float)
        if "flux_0" in init_guesses.colnames
        else np.full(len(seen_xy), np.nan, dtype=float)
    )
    eff_area = 2.0 / max(psf_unit_peak, 1e-4)
    gain_safe = max(float(auto_params.gain), 1e-12)
    seen_snr = np.where(
        np.isfinite(seen_flux) & (seen_flux > 0.0),
        seen_flux
        / np.sqrt(
            np.maximum(
                np.maximum(seen_flux, 0.0) / gain_safe + eff_area * float(auto_params.sigma) ** 2,
                1e-12,
            )
        ),
        np.nan,
    )
    # Protect bright cores against false splits (hard <0.85*FWHM, SNR-guarded <1.5*FWHM)
    min_new_sep = (
        max(1.0, min_sep_px, 0.85 * float(auto_params.fwhm))
        if cfg.min_separation_fwhm > 0.0
        else max(1.0, 0.85 * float(auto_params.fwhm))
    )
    wing_guard_radius = 1.5 * float(auto_params.fwhm)
    batch_guard_radius = 1.25 * float(auto_params.fwhm)
    active_runner: Any = None

    def _local_annulus_residual_sigma(
        resid_map: np.ndarray,
        hole_or_bad: np.ndarray,
        px: float,
        py: float,
        fallback_sig: float,
    ) -> float:
        r_in_loc = max(1.0, float(auto_params.fwhm))
        r_out_loc = max(r_in_loc + 2.0, 2.5 * float(auto_params.fwhm))
        xi_p, yi_p = int(round(px)), int(round(py))
        r_i = int(np.ceil(r_out_loc)) + 1
        y_lo, y_hi = max(0, yi_p - r_i), min(resid_map.shape[0], yi_p + r_i + 1)
        x_lo, x_hi = max(0, xi_p - r_i), min(resid_map.shape[1], xi_p + r_i + 1)
        if y_hi <= y_lo or x_hi <= x_lo:
            return fallback_sig
        ay, ax = np.mgrid[y_lo:y_hi, x_lo:x_hi]
        rr2 = (ax - px) ** 2 + (ay - py) ** 2
        patch = resid_map[y_lo:y_hi, x_lo:x_hi]
        bad_patch = hole_or_bad[y_lo:y_hi, x_lo:x_hi]
        ann_vals = patch[
            (rr2 >= r_in_loc**2) & (rr2 <= r_out_loc**2) & np.isfinite(patch) & (~bad_patch)
        ]
        if ann_vals.size < 8:
            return fallback_sig
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clipped = sigma_clip(ann_vals, sigma=3.0, maxiters=3, cenfunc="median")
        surv = np.asarray(clipped.data[~clipped.mask], dtype=float)
        if surv.size < 5:
            return fallback_sig
        return max(float(mad_std(surv)), fallback_sig)

    def _current_known_xy() -> np.ndarray:
        return _extract_known_xy(active_runner, seen_xy)

    def _residual_finder(residual_data: np.ndarray, mask: np.ndarray | None = None):
        nonlocal seen_xy, seen_flux, seen_snr
        # Scale residual by local pixel error (sky + source Poisson) and mask deep negative holes
        # so neither bright-star wings nor hole sidelobes trigger false residual detections.
        resid_arr = np.asarray(residual_data, dtype=np.float64)
        base_mask = mask if mask is not None else (nan_mask if has_nans else None)
        if cfg.local_sky:
            pedestal = estimate_smooth_background_2d(
                resid_arr,
                auto_params.fwhm,
                datamin_sub=datamin_sub,
                datamax_sub=datamax_sub,
                extra_mask=base_mask,
            )
            resid_for_find = resid_arr - pedestal
            bkg_valid = np.isfinite(resid_for_find)
            if base_mask is not None:
                bkg_valid &= ~np.asarray(base_mask, dtype=bool)
            if datamin_sub is not None and np.isfinite(datamin_sub):
                bkg_valid &= resid_arr >= float(datamin_sub)
            if datamax_sub is not None and np.isfinite(datamax_sub):
                bkg_valid &= resid_arr <= float(datamax_sub)
            eff_sigma = estimate_local_residual_sigma(
                resid_for_find,
                bkg_valid,
                auto_params.sigma,
                is_cli_sigma=(auto_params.param_sources.get("sigma") == "cli"),
            )
            if eff_sigma < float(auto_params.sigma):
                eff_error_map = np.sqrt(
                    np.maximum(error_map * error_map - float(auto_params.sigma) ** 2, 0.0)
                    + eff_sigma**2
                )
            else:
                eff_error_map = error_map
        else:
            resid_for_find = resid_arr
            eff_sigma = float(auto_params.sigma)
            eff_error_map = error_map
        snr_raw = resid_for_find / np.maximum(eff_error_map, 1e-6)
        hole_mask = ~np.isfinite(snr_raw) | (snr_raw < -5.0)
        finder_mask = (base_mask | hole_mask) if base_mask is not None else hole_mask
        snr_map = np.where(finder_mask, 0.0, snr_raw)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No sources were found.*")
            found = base_finder(snr_map, mask=finder_mask)
        if found is None or len(found) == 0:
            return None
        known_xy = _current_known_xy()
        if len(seen_flux) == len(known_xy) and len(seen_snr) == len(known_xy):
            known_flux = seen_flux
            known_snr = seen_snr
        elif len(known_xy) > len(seen_flux):
            pad_len = len(known_xy) - len(seen_flux)
            known_flux = np.concatenate([seen_flux, np.full(pad_len, np.nan, dtype=float)])
            known_snr = np.concatenate([seen_snr, np.full(pad_len, np.nan, dtype=float)])
        else:
            known_flux = np.full(len(known_xy), np.nan, dtype=float)
            known_snr = np.full(len(known_xy), np.nan, dtype=float)
        keep: list[int] = []
        batch_xy: list[tuple[float, float]] = []
        batch_peaks: list[float] = []
        ny_r, nx_r = snr_map.shape
        x_col = "x_centroid" if "x_centroid" in found.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in found.colnames else "ycentroid"
        if "flux" in found.colnames:
            sort_order = np.argsort(
                np.nan_to_num(np.asarray(found["flux"], dtype=float), nan=-np.inf)
            )[::-1]
        else:
            sort_order = np.arange(len(found), dtype=int)
        for row_i in sort_order:
            row = found[int(row_i)]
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
            if float(snr_map[yi, xi]) < 0.6 * min_peak_snr:
                continue
            cand_patch = resid_for_find[y0:y1, x0:x1]
            cand_peak = float(np.nanmax(cand_patch)) if np.any(np.isfinite(cand_patch)) else 0.0
            cand_center = (
                float(resid_for_find[yi, xi]) if np.isfinite(resid_for_find[yi, xi]) else 0.0
            )
            if len(known_xy) > 0:
                dists = np.hypot(known_xy[:, 0] - xc, known_xy[:, 1] - yc)
                if np.min(dists) < min_new_sep:
                    continue
                near_idx = np.flatnonzero(dists < wing_guard_radius)
                if near_idx.size > 0:
                    bright_blocked = False
                    for ki in near_idx:
                        kf = float(known_flux[int(ki)])
                        ksnr = float(known_snr[int(ki)])
                        if not (np.isfinite(kf) and kf > 0.0):
                            continue
                        p_peak = kf * psf_unit_peak
                        is_bright = (np.isfinite(ksnr) and ksnr >= 25.0) or (
                            p_peak > 25.0 * eff_sigma
                        )
                        if not is_bright:
                            continue
                        if cand_center < 0.05 * p_peak:
                            bright_blocked = True
                            break
                        loc_sig = _local_annulus_residual_sigma(
                            resid_for_find,
                            finder_mask,
                            float(known_xy[int(ki), 0]),
                            float(known_xy[int(ki), 1]),
                            eff_sigma,
                        )
                        if (cand_center / max(loc_sig, 1e-6)) < max(snr_threshold, 5.0):
                            bright_blocked = True
                            break
                    if bright_blocked:
                        continue
            if batch_xy:
                b_arr = np.asarray(batch_xy, dtype=float)
                b_dists = np.hypot(b_arr[:, 0] - xc, b_arr[:, 1] - yc)
                if np.min(b_dists) < min_new_sep:
                    continue
                near_batch = np.flatnonzero(b_dists < batch_guard_radius)
                if np.any(near_batch):
                    max_peer_peak = max(batch_peaks[int(bi)] for bi in near_batch)
                    if cand_center < 0.25 * max_peer_peak:
                        continue
            keep.append(int(row_i))
            batch_xy.append((xc, yc))
            batch_peaks.append(cand_peak)
        if not keep:
            return None
        keep.sort()
        kept = found[keep]
        if "id" in kept.colnames and len(kept) > 0:
            kept["id"] = np.arange(1, len(kept) + 1, dtype=int)
        new_xy = np.column_stack(
            [
                np.asarray(kept[x_col], dtype=float),
                np.asarray(kept[y_col], dtype=float),
            ]
        )
        new_flux = _estimate_residual_adu_flux(
            resid_for_find, new_xy[:, 0], new_xy[:, 1], aperture_radius
        )
        new_snr = new_flux / np.sqrt(
            np.maximum(
                np.maximum(new_flux, 0.0) / gain_safe + eff_area * max(eff_sigma, 1e-6) ** 2,
                1e-12,
            )
        )
        seen_xy = np.vstack([known_xy, new_xy]) if len(known_xy) > 0 else new_xy
        seen_flux = np.concatenate([known_flux, new_flux]) if len(known_xy) > 0 else new_flux
        seen_snr = np.concatenate([known_snr, new_snr]) if len(known_xy) > 0 else new_snr
        return kept

    if hasattr(ppsf, "PSFPhotometry") and hasattr(ppsf, "SourceGrouper"):
        grouper = build_safe_source_grouper(grouping_radius, max_group_size=cfg.max_group_size)
        xy_bound = max(2.0, 0.75 * float(auto_params.fwhm))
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
        modern_init = assign_bounded_group_ids(
            modern_init,
            grouper,
            stage_label="ALLSTAR iter 1",
            max_group_size=cfg.max_group_size,
            fitter_maxiters=cfg.fitter_maxiters,
        )

        cur_fitter = _make_psf_photometry_fitter(
            psf_model=psf_model,
            fitshape=fitshape,
            grouper=grouper,
            aperture_radius=aperture_radius,
            stamp_size=stamp_size,
            xy_bounds=xy_bound,
            max_group_size=cfg.max_group_size,
            fitter_maxiters=cfg.fitter_maxiters,
        )
        t0_iter1 = time.perf_counter()
        cur_tab = _call_psf_photometry(
            cur_fitter,
            image_sub=image_sub,
            error_map=error_map,
            nan_mask=nan_mask,
            has_nans=has_nans,
            init_params=modern_init,
        )
        logger.info(
            "ALLSTAR iter 1: PSFPhotometry finished in %.2fs (%d source(s)).",
            time.perf_counter() - t0_iter1,
            len(cur_tab),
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
                tab_xy, tab_flux, tab_snr = _collect_tab_known_points(
                    cur_tab,
                    include_fitted_valid=True,
                    default_sigma=auto_params.sigma,
                    gain=auto_params.gain,
                    psf_unit_peak=psf_unit_peak,
                )
                if tab_xy is not None and tab_flux is not None and tab_snr is not None:
                    seen_xy = np.vstack([seen_xy, tab_xy]) if len(seen_xy) > 0 else tab_xy
                    seen_flux = (
                        np.concatenate([seen_flux, tab_flux]) if len(seen_flux) > 0 else tab_flux
                    )
                    seen_snr = np.concatenate([seen_snr, tab_snr]) if len(seen_snr) > 0 else tab_snr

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
                    q_xy, q_flux, q_snr = _collect_tab_known_points(
                        q_tab, include_fitted_valid=False
                    )
                    if q_xy is not None and q_flux is not None and q_snr is not None:
                        seen_xy = np.vstack([seen_xy, q_xy])
                        seen_flux = np.concatenate([seen_flux, q_flux])
                        seen_snr = np.concatenate([seen_snr, q_snr])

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
                joint_init = assign_bounded_group_ids(
                    joint_init,
                    grouper,
                    stage_label=f"ALLSTAR iter {iter_num}",
                    max_group_size=cfg.max_group_size,
                    fitter_maxiters=cfg.fitter_maxiters,
                )

                cur_fitter = _make_psf_photometry_fitter(
                    psf_model=psf_model,
                    fitshape=fitshape,
                    grouper=grouper,
                    aperture_radius=aperture_radius,
                    stamp_size=stamp_size,
                    xy_bounds=xy_bound,
                    max_group_size=cfg.max_group_size,
                    fitter_maxiters=cfg.fitter_maxiters,
                )
                t0_iterk = time.perf_counter()
                cur_tab = _call_psf_photometry(
                    cur_fitter,
                    image_sub=image_sub,
                    error_map=error_map,
                    nan_mask=nan_mask,
                    has_nans=has_nans,
                    init_params=joint_init,
                )
                logger.info(
                    "ALLSTAR iter %d: PSFPhotometry finished in %.2fs (%d source(s)).",
                    iter_num,
                    time.perf_counter() - t0_iterk,
                    len(cur_tab),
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
        min_fit_snr=cfg.min_fit_snr,
    )
    image_sub = np.asarray(data, dtype=np.float64) - float(auto_params.sky)

    if len(init_guesses) == 0:
        empty = Table()
        for col in ALLSTAR_BASE_COLUMNS + ["flux_fit", "flux_err"]:
            empty[col] = np.array([], dtype=int if col in ("niter", "flags") else float)
        empty.meta["rejected_count"] = 0
        residual_image = image_sub.copy()
        if output_base is not None:
            save_table_csv(
                empty,
                f"{output_base}_allstar_photometry.csv",
                columns=ALLSTAR_BASE_COLUMNS,
                label="ALLSTAR photometry results",
            )
            save_table_csv(
                empty,
                f"{output_base}_allstar_rejected.csv",
                columns=ALLSTAR_BASE_COLUMNS,
                label="ALLSTAR rejected sources",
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

    extracted_flags = _extract_flags_array(allstar_table)
    flags_out = (
        extracted_flags if extracted_flags is not None else np.zeros(len(allstar_table), dtype=int)
    )
    allstar_table["flags"] = flags_out

    ny_img, nx_img = data.shape
    xs_out = np.asarray(allstar_table["xcenter"], dtype=float)
    ys_out = np.asarray(allstar_table["ycenter"], dtype=float)
    mags_out = np.asarray(allstar_table["mag_inst"], dtype=float)
    mag_errs_out = np.asarray(allstar_table["mag_err"], dtype=float)
    snrs_out = np.asarray(allstar_table["snr"], dtype=float)
    chis_out = np.asarray(allstar_table["chi"], dtype=float)

    base_ok = (
        ((flags_out & FATAL_PHOTUTILS_FLAGS) == 0)
        & np.isfinite(mags_out)
        & np.isfinite(xs_out)
        & np.isfinite(ys_out)
        & (xs_out >= 0.0)
        & (xs_out <= float(nx_img))
        & (ys_out >= 0.0)
        & (ys_out <= float(ny_img))
    )
    is_nonconv = (flags_out & 8) != 0
    nonconv_promoted = (
        base_ok
        & is_nonconv
        & ((flags_out & 16) == 0)
        & np.isfinite(mag_errs_out)
        & (mag_errs_out > 0.0)
        & np.isfinite(snrs_out)
        & (snrs_out >= float(cfg.min_nonconv_snr))
        & np.isfinite(chis_out)
        & (chis_out <= float(cfg.max_nonconv_chi))
    )
    valid_out_mask = base_ok & (~is_nonconv | nonconv_promoted)
    valid_table = allstar_table[valid_out_mask]
    rejected_table = allstar_table[~valid_out_mask]
    if len(rejected_table) > 0:
        rej_ff = (
            np.asarray(rejected_table["flux_fit"], dtype=float)
            if "flux_fit" in rejected_table.colnames
            else np.full(len(rejected_table), np.nan, dtype=float)
        )
        rej_xf = np.asarray(rejected_table["xcenter"], dtype=float)
        rej_yf = np.asarray(rejected_table["ycenter"], dtype=float)
        rej_flags = _extract_flags_array(rejected_table)
        rej_was_subtracted = (
            np.isfinite(rej_xf) & np.isfinite(rej_yf) & np.isfinite(rej_ff) & (rej_ff > 0.0)
        )
        if rej_flags is not None:
            rej_was_subtracted &= (rej_flags & FATAL_PHOTUTILS_FLAGS) == 0
        if np.any(rej_was_subtracted):
            resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
            rebuilt = build_accepted_residual_image(
                image_sub,
                valid_table,
                psf_model,
                resid_dim,
                fallback_residual=None,
            )
            if rebuilt is not None:
                residual_image = np.asarray(rebuilt, dtype=np.float64)
    n_nonconv_promoted = int(np.sum(nonconv_promoted))
    n_nonconv_rejected = int(np.sum(is_nonconv)) - n_nonconv_promoted
    valid_table.meta["rejected_count"] = len(rejected_table)
    valid_table.meta["nonconv_promoted"] = n_nonconv_promoted
    valid_table.meta["nonconv_rejected"] = n_nonconv_rejected

    logger.info(
        "ALLSTAR flag-8 (no_convergence) gate: %d promoted, %d rejected "
        "(min_snr=%.2f, max_chi=%.2f).",
        n_nonconv_promoted,
        n_nonconv_rejected,
        cfg.min_nonconv_snr,
        cfg.max_nonconv_chi,
    )
    logger.info(
        "ALLSTAR completed: %d valid source(s), %d rejected/non-converged source(s).",
        len(valid_table),
        len(rejected_table),
    )

    if output_base is not None:
        allstar_cols = [c for c in ALLSTAR_BASE_COLUMNS if c in valid_table.colnames]
        save_table_csv(
            valid_table,
            f"{output_base}_allstar_photometry.csv",
            columns=allstar_cols,
            label="ALLSTAR photometry results",
        )
        rejected_cols = [
            c for c in [*ALLSTAR_BASE_COLUMNS, "flux_fit"] if c in rejected_table.colnames
        ]
        save_table_csv(
            rejected_table,
            f"{output_base}_allstar_rejected.csv",
            columns=rejected_cols,
            label="ALLSTAR rejected sources",
        )
        plot_allstar_sources(
            data=data,
            allstar_table=valid_table,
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

    return valid_table, residual_image
