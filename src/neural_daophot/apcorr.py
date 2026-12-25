"""Task 6 (Curve-of-Growth & Aperture Correction): tie daomag and ALLSTAR zero points."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.stats import mad_std
from astropy.table import Table
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.spatial import cKDTree

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import ALLSTAR_APCORR_COLUMNS, ApcorrConfig
from neural_daophot.diagnostics import plot_curve_of_growth
from neural_daophot.io_utils import save_table_csv
from neural_daophot.phot import APERTURE_APCORR_COLUMNS, measure_local_annulus_sky

logger = logging.getLogger(__name__)


def _sigma_clipped_median_err(
    values: np.ndarray,
    sigma: float = 3.0,
    point_errors: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Compute sigma-clipped median and robust standard error 1.4826 * MAD / sqrt(N)."""
    vals = np.asarray(values, dtype=float)
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        return float(np.nan), float(np.nan), 0

    kept = vals[finite_mask].copy()
    kept_errs = (
        np.asarray(point_errors, dtype=float)[finite_mask].copy()
        if point_errors is not None
        else None
    )
    for _ in range(5):
        med = float(np.median(kept))
        disp = float(mad_std(kept))
        if disp <= 1e-12:
            keep_mask = np.abs(kept - med) <= 1e-9
            kept = kept[keep_mask]
            if kept_errs is not None:
                kept_errs = kept_errs[keep_mask]
            break
        next_mask = np.abs(kept - med) <= sigma * disp
        if not np.any(next_mask):
            return float(np.nan), float(np.nan), 0
        if int(np.sum(next_mask)) == kept.size:
            break
        kept = kept[next_mask]
        if kept_errs is not None:
            kept_errs = kept_errs[next_mask]

    n_used = int(kept.size)
    med = float(np.median(kept))
    if n_used == 1:
        single_err = (
            float(kept_errs[0])
            if kept_errs is not None and np.isfinite(kept_errs[0]) and kept_errs[0] >= 0.0
            else float("nan")
        )
        return med, single_err, 1
    mad = float(mad_std(kept))
    err_scatter = float(mad / math.sqrt(n_used))
    if kept_errs is not None and len(kept_errs) == n_used:
        fin_e = np.isfinite(kept_errs) & (kept_errs >= 0.0)
        if np.all(fin_e):
            scale = math.sqrt(math.pi / 2.0) if n_used >= 3 else 1.0
            prop_err = scale * float(math.sqrt(float(np.sum(kept_errs**2)))) / float(n_used)
            return med, float(max(err_scatter, prop_err)), n_used
        if err_scatter <= 1e-12:
            return med, float("nan"), n_used
    return med, err_scatter, n_used


def _star_clean_at_radius(
    data: np.ndarray,
    tree: cKDTree,
    all_x: np.ndarray,
    all_y: np.ndarray,
    all_flux: np.ndarray,
    finite_indices: np.ndarray,
    idx: int,
    r_check: float,
    auto_params: AutoParams,
    config: ApcorrConfig,
    ny: int,
    nx: int,
    strict_neighbors: bool = True,
    strict_min_floor: bool = True,
) -> bool:
    """Return True if star `idx` is isolated and unclipped within radius `r_check`."""
    xc, yc = float(all_x[idx]), float(all_y[idx])
    margin = int(np.ceil(r_check)) + 2
    if xc < margin or xc >= nx - margin or yc < margin or yc >= ny - margin:
        return False

    iso_radius = float(r_check) + max(float(config.neighbor_pad_px), 2.0 * float(auto_params.fwhm))
    neighbors = tree.query_ball_point([xc, yc], r=iso_radius)
    for tree_i in neighbors:
        n_idx = int(finite_indices[tree_i])
        if n_idx == idx:
            continue
        if (
            strict_neighbors
            or not np.isfinite(all_flux[n_idx])
            or all_flux[n_idx] >= 0.05 * all_flux[idx]
        ):
            return False

    aper = CircularAperture([(xc, yc)], r=float(r_check))
    mask_obj = aper.to_mask(method="exact")[0]
    bbox = mask_obj.bbox
    if bbox.iymin < 0 or bbox.iymax > ny or bbox.ixmin < 0 or bbox.ixmax > nx:
        return False
    sub = data[bbox.iymin : bbox.iymax, bbox.ixmin : bbox.ixmax]
    footprint = mask_obj.data > 0
    if sub.shape != footprint.shape:
        return False
    vals = sub[footprint]
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return False
    if float(np.max(vals)) >= auto_params.datamax:
        return False
    if strict_min_floor:
        if float(np.min(vals)) < auto_params.datamin:
            return False
    else:
        outer_floor = min(
            float(auto_params.datamin), float(auto_params.sky) - 5.0 * float(auto_params.sigma)
        )
        if float(np.min(vals)) < outer_floor:
            return False
        r_core2 = min(float(r_check), max(2.0, 1.5 * float(auto_params.fwhm))) ** 2
        yy, xx = np.mgrid[bbox.iymin : bbox.iymax, bbox.ixmin : bbox.ixmax]
        core_fp = footprint & (((xx - xc) ** 2 + (yy - yc) ** 2) <= r_core2)
        if np.any(core_fp) and float(np.min(sub[core_fp])) < auto_params.datamin:
            return False
    return True


def _select_clean_cog_indices(
    data: np.ndarray,
    daomag_table: Table,
    auto_params: AutoParams,
    r_max: float,
    config: ApcorrConfig,
    pick_table: Table | None = None,
) -> np.ndarray:
    """Select clean, isolated, high-S/N, unclipped stars for multi-aperture CoG."""
    ny, nx = data.shape
    all_x = np.asarray(daomag_table["xcenter"], dtype=float)
    all_y = np.asarray(daomag_table["ycenter"], dtype=float)
    all_mag = np.asarray(daomag_table["mag_inst"], dtype=float)
    all_flux = np.asarray(daomag_table["aperture_sum_bkgsub"], dtype=float)
    all_snr = np.asarray(daomag_table["snr"], dtype=float)

    if len(all_x) == 0:
        return np.array([], dtype=int)

    finite_xy = np.isfinite(all_x) & np.isfinite(all_y)
    finite_indices = np.flatnonzero(finite_xy)
    if len(finite_indices) == 0:
        return np.array([], dtype=int)

    all_coords = np.column_stack([all_x, all_y])
    tree = cKDTree(all_coords[finite_indices])

    iso_radius = float(r_max) + max(float(config.neighbor_pad_px), 2.0 * float(auto_params.fwhm))

    def _filter_pool(
        candidate_indices: np.ndarray,
        min_snr_val: float,
        strict_neighbors: bool,
        strict_min_floor: bool = True,
    ) -> list[int]:
        clean: list[int] = []
        for idx in candidate_indices:
            xc, yc = all_x[idx], all_y[idx]
            if not (
                np.isfinite(xc)
                and np.isfinite(yc)
                and np.isfinite(all_mag[idx])
                and np.isfinite(all_flux[idx])
                and all_flux[idx] > 0
                and np.isfinite(all_snr[idx])
                and all_snr[idx] >= min_snr_val
            ):
                continue
            if "partial_coverage" in daomag_table.colnames and bool(
                daomag_table["partial_coverage"][idx]
            ):
                continue
            if not _star_clean_at_radius(
                data,
                tree,
                all_x,
                all_y,
                all_flux,
                finite_indices,
                int(idx),
                r_check=r_max,
                auto_params=auto_params,
                config=config,
                ny=ny,
                nx=nx,
                strict_neighbors=strict_neighbors,
                strict_min_floor=strict_min_floor,
            ):
                continue
            clean.append(int(idx))
        return clean

    def _search_pool(candidate_indices: np.ndarray, strict_min_floor: bool = True) -> list[int]:
        sel = _filter_pool(
            candidate_indices,
            config.min_snr,
            strict_neighbors=True,
            strict_min_floor=strict_min_floor,
        )
        if len(sel) < 3:
            sel = _filter_pool(
                candidate_indices,
                0.0,
                strict_neighbors=True,
                strict_min_floor=strict_min_floor,
            )
        return sel

    # Prefer strict PICK stars, then strict full daomag, before relaxing outer floor / neighbors
    selected: list[int] = []
    pick_pool: np.ndarray | None = None
    if pick_table is not None and len(pick_table) > 0:
        px = np.asarray(pick_table["xcenter"], dtype=float)
        py = np.asarray(pick_table["ycenter"], dtype=float)
        p_valid = np.isfinite(px) & np.isfinite(py)
        if np.any(p_valid):
            dists, tree_hits = tree.query(np.column_stack([px[p_valid], py[p_valid]]))
            within = np.asarray(dists, dtype=float) <= max(1.5, 0.75 * float(auto_params.fwhm))
            if np.any(within):
                pick_pool = np.unique(finite_indices[np.asarray(tree_hits[within], dtype=int)])
                selected = _search_pool(pick_pool, strict_min_floor=True)

    if len(selected) < 3:
        full_strict = _search_pool(finite_indices, strict_min_floor=True)
        if len(full_strict) > len(selected):
            selected = full_strict
    if len(selected) < 2:
        cand_relaxed = pick_pool if pick_pool is not None else finite_indices
        relaxed_floor = _search_pool(cand_relaxed, strict_min_floor=False)
        if len(relaxed_floor) < 3 and cand_relaxed is not finite_indices:
            relaxed_floor_full = _search_pool(finite_indices, strict_min_floor=False)
            if len(relaxed_floor_full) > len(relaxed_floor):
                relaxed_floor = relaxed_floor_full
        if len(relaxed_floor) > len(selected):
            selected = relaxed_floor
    if len(selected) < 2:
        logger.warning(
            "Strict CoG isolation within %.1f px left %d star(s); "
            "relaxing faint neighbor threshold.",
            iso_radius,
            len(selected),
        )
        relaxed = _filter_pool(finite_indices, 0.0, strict_neighbors=False, strict_min_floor=False)
        if len(relaxed) > len(selected):
            selected = relaxed
    return np.asarray(selected, dtype=int)


def _paired_step_delta(
    radii_mults: np.ndarray,
    median_delta_mags: np.ndarray,
    idx_a: int,
    idx_b: int,
    per_star_delta_mags: np.ndarray | None = None,
) -> float:
    """Measure step delta between radii idx_a and idx_b on paired finite stars."""
    if per_star_delta_mags is not None and len(per_star_delta_mags) > 0:
        pair_diffs = per_star_delta_mags[:, idx_b] - per_star_delta_mags[:, idx_a]
        finite_diffs = pair_diffs[np.isfinite(pair_diffs)]
        if finite_diffs.size == 0:
            return float("nan")
        return float(np.median(finite_diffs))
    va, vb = median_delta_mags[idx_a], median_delta_mags[idx_b]
    if not (np.isfinite(va) and np.isfinite(vb)):
        return float("nan")
    return float(vb - va)


def _detect_plateau_mult(
    radii_mults: np.ndarray,
    median_delta_mags: np.ndarray,
    r_ap_mult: float,
    tol_mag: float,
    min_step_mult: float = 0.25,
    per_star_delta_mags: np.ndarray | None = None,
) -> float | None:
    """Identify the smallest confirmed plateau radius multiple above r_ap."""
    for idx in range(1, len(radii_mults)):
        if radii_mults[idx] <= r_ap_mult:
            continue
        cur = median_delta_mags[idx]
        if not np.isfinite(cur):
            continue
        prev_idx = None
        for j in range(idx - 1, -1, -1):
            if (radii_mults[idx] - radii_mults[j]) >= float(min_step_mult) - 1e-6:
                prev_idx = j
                break
        if prev_idx is None:
            continue
        next_idx = None
        for j in range(idx + 1, len(radii_mults)):
            if (radii_mults[j] - radii_mults[idx]) >= float(min_step_mult) - 1e-6:
                next_idx = j
                break
        if next_idx is None:
            continue
        if per_star_delta_mags is not None and len(per_star_delta_mags) > 0:
            triple_ok = (
                np.isfinite(per_star_delta_mags[:, prev_idx])
                & np.isfinite(per_star_delta_mags[:, idx])
                & np.isfinite(per_star_delta_mags[:, next_idx])
            )
            if not np.any(triple_ok):
                continue
            triple_rows = per_star_delta_mags[triple_ok]
            prev_step = float(np.median(triple_rows[:, idx] - triple_rows[:, prev_idx]))
            next_step = float(np.median(triple_rows[:, next_idx] - triple_rows[:, idx]))
        else:
            prev_step = _paired_step_delta(
                radii_mults, median_delta_mags, prev_idx, idx, per_star_delta_mags
            )
            next_step = _paired_step_delta(
                radii_mults, median_delta_mags, idx, next_idx, per_star_delta_mags
            )
        if not np.isfinite(prev_step) or abs(prev_step) >= tol_mag:
            continue
        if not np.isfinite(next_step) or abs(next_step) >= tol_mag:
            continue
        if idx + 1 < len(radii_mults) and np.isfinite(median_delta_mags[idx + 1]):
            adj_step = _paired_step_delta(
                radii_mults, median_delta_mags, idx, idx + 1, per_star_delta_mags
            )
            if np.isfinite(adj_step) and abs(adj_step) >= tol_mag:
                continue
        return float(radii_mults[idx])
    return None


def _match_daomag_to_allstar_with_rows(
    cog_coords: np.ndarray,
    cog_daomag_mags: np.ndarray,
    cog_ref_mags: np.ndarray,
    allstar_table: Table,
    fwhm: float,
    require_cog_ref: bool = True,
    cog_daomag_errs: np.ndarray | None = None,
    cog_ref_errs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cross-match clean CoG stars against ALLSTAR returning matched rows and pair errors."""
    if len(allstar_table) == 0 or len(cog_coords) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, np.array([], dtype=int), empty, empty

    als_x = np.asarray(allstar_table["xcenter"], dtype=float)
    als_y = np.asarray(allstar_table["ycenter"], dtype=float)
    als_mag = np.asarray(allstar_table["mag_inst"], dtype=float)
    als_err_all = (
        np.asarray(allstar_table["mag_err"], dtype=float)
        if "mag_err" in allstar_table.colnames
        else np.full(len(allstar_table), np.nan, dtype=float)
    )
    valid_als = np.isfinite(als_x) & np.isfinite(als_y) & np.isfinite(als_mag)
    if "flags" in allstar_table.colnames:
        col_flags = allstar_table["flags"]
        raw_flags = col_flags.filled(0) if hasattr(col_flags, "filled") else col_flags
        als_flags = np.asarray(raw_flags, dtype=int)
        # Exclude non-converged (8), missing-covariance (16), near-bound (32), and fatal bits.
        excluded_flags = 8 | 16 | 32 | 2 | 4 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096
        valid_als &= (als_flags & excluded_flags) == 0
    if not np.any(valid_als):
        empty = np.array([], dtype=float)
        return empty, empty, empty, np.array([], dtype=int), empty, empty

    als_coords = np.column_stack([als_x[valid_als], als_y[valid_als]])
    als_mags_valid = als_mag[valid_als]
    als_errs_valid = als_err_all[valid_als]
    match_radius = max(1.5, 0.75 * float(fwhm))

    tree = cKDTree(als_coords)
    dists, indices = tree.query(cog_coords, distance_upper_bound=match_radius)

    best_by_als: dict[int, tuple[float, int]] = {}
    for cog_i, (dist, als_i) in enumerate(zip(dists, indices, strict=False)):
        if not np.isfinite(dist) or als_i >= len(als_coords):
            continue
        if not np.isfinite(cog_daomag_mags[cog_i]):
            continue
        if require_cog_ref and not np.isfinite(cog_ref_mags[cog_i]):
            continue
        prev = best_by_als.get(int(als_i))
        if prev is None or dist < prev[0]:
            best_by_als[int(als_i)] = (float(dist), int(cog_i))

    ap_matched, ref_matched, als_matched, matched_cog_rows = [], [], [], []
    pair_errs, ref_pair_errs = [], []
    for als_i, (_, cog_i) in best_by_als.items():
        ap_matched.append(float(cog_daomag_mags[cog_i]))
        ref_matched.append(float(cog_ref_mags[cog_i]))
        als_matched.append(float(als_mags_valid[als_i]))
        matched_cog_rows.append(int(cog_i))
        ap_e = float(cog_daomag_errs[cog_i]) if cog_daomag_errs is not None else float("nan")
        ref_e = float(cog_ref_errs[cog_i]) if cog_ref_errs is not None else float("nan")
        als_e = float(als_errs_valid[als_i])
        als_valid = np.isfinite(als_e) and als_e >= 0.0
        pair_errs.append(
            float(math.hypot(ap_e, als_e))
            if als_valid and np.isfinite(ap_e) and ap_e >= 0.0
            else float("nan")
        )
        ref_pair_errs.append(
            float(math.hypot(ref_e, als_e))
            if als_valid and np.isfinite(ref_e) and ref_e >= 0.0
            else float("nan")
        )

    return (
        np.asarray(ap_matched, dtype=float),
        np.asarray(ref_matched, dtype=float),
        np.asarray(als_matched, dtype=float),
        np.asarray(matched_cog_rows, dtype=int),
        np.asarray(pair_errs, dtype=float),
        np.asarray(ref_pair_errs, dtype=float),
    )


def _match_daomag_to_allstar(
    cog_coords: np.ndarray,
    cog_daomag_mags: np.ndarray,
    cog_ref_mags: np.ndarray,
    allstar_table: Table,
    fwhm: float,
    require_cog_ref: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-match clean CoG stars against ALLSTAR catalog with unique 1-to-1 matching."""
    ap_m, ref_m, als_m, _, _, _ = _match_daomag_to_allstar_with_rows(
        cog_coords,
        cog_daomag_mags,
        cog_ref_mags,
        allstar_table,
        fwhm=fwhm,
        require_cog_ref=require_cog_ref,
    )
    return ap_m, ref_m, als_m


def _sigma_clipped_keys(offsets_by_row: dict[int, float], sigma: float) -> set[int]:
    """Return subset of row keys retained by sigma-clipping their offset values."""
    keys = [k for k, v in offsets_by_row.items() if np.isfinite(v)]
    if not keys:
        return set()
    kept = np.array([float(offsets_by_row[k]) for k in keys], dtype=float)
    kept_keys = np.array(keys, dtype=int)
    for _ in range(5):
        med = float(np.median(kept))
        disp = float(mad_std(kept))
        if disp <= 1e-12:
            keep_mask = np.abs(kept - med) <= 1e-9
            kept_keys = kept_keys[keep_mask]
            break
        next_mask = np.abs(kept - med) <= sigma * disp
        if not np.any(next_mask):
            return set()
        if int(np.sum(next_mask)) == kept.size:
            break
        kept = kept[next_mask]
        kept_keys = kept_keys[next_mask]
    return {int(k) for k in kept_keys}


def _finite_nonneg(mapping: dict[int, float] | None, key: int) -> float | None:
    if mapping is None or key not in mapping:
        return None
    val = float(mapping[key])
    return val if np.isfinite(val) and val >= 0.0 else None


def _estimate_total_tie_uncertainty(
    cog_offsets_by_row: dict[int, float],
    tie_offsets_by_row: dict[int, float],
    sigma_clip: float,
    fallback_err: float,
    n_boot: int = 500,
    shared_pair_errors: dict[int, float] | None = None,
    cog_point_errors: dict[int, float] | None = None,
    tie_point_errors: dict[int, float] | None = None,
) -> float:
    """Estimate uncertainty of (ref - phot) + (phot - ALLSTAR) resampling shared stars jointly."""
    if not cog_offsets_by_row or not tie_offsets_by_row:
        return float(fallback_err)

    shared_keys = np.array(sorted(set(cog_offsets_by_row) & set(tie_offsets_by_row)), dtype=int)
    only_a_keys = np.array(sorted(set(cog_offsets_by_row) - set(tie_offsets_by_row)), dtype=int)
    only_b_keys = np.array(sorted(set(tie_offsets_by_row) - set(cog_offsets_by_row)), dtype=int)
    if len(shared_keys) == 0:
        return float(fallback_err)

    a_shared = np.array([cog_offsets_by_row[k] for k in shared_keys], dtype=float)
    b_shared = np.array([tie_offsets_by_row[k] for k in shared_keys], dtype=float)
    a_only = np.array([cog_offsets_by_row[k] for k in only_a_keys], dtype=float)
    b_only = np.array([tie_offsets_by_row[k] for k in only_b_keys], dtype=float)

    rng = np.random.default_rng(0)
    totals: list[float] = []
    n_sh = len(shared_keys)
    n_a = len(only_a_keys)
    n_b = len(only_b_keys)
    boot_std: float | None = None
    if not (n_sh <= 1 and n_a <= 1 and n_b <= 1):
        for _ in range(n_boot):
            s_idx = rng.integers(0, n_sh, size=n_sh)
            samp_a = [a_shared[s_idx]]
            samp_b = [b_shared[s_idx]]
            if n_a > 0:
                samp_a.append(a_only[rng.integers(0, n_a, size=n_a)])
            if n_b > 0:
                samp_b.append(b_only[rng.integers(0, n_b, size=n_b)])
            d_a, _, na = _sigma_clipped_median_err(np.concatenate(samp_a), sigma=sigma_clip)
            d_b, _, nb = _sigma_clipped_median_err(np.concatenate(samp_b), sigma=sigma_clip)
            if na > 0 and nb > 0 and np.isfinite(d_a) and np.isfinite(d_b):
                totals.append(float(d_a + d_b))

        if len(totals) < 2:
            return float(fallback_err)
        boot_std = float(np.std(totals, ddof=1))

    if shared_pair_errors is None and cog_point_errors is None and tie_point_errors is None:
        return boot_std if boot_std is not None else float(fallback_err)

    kept_a_set = _sigma_clipped_keys(cog_offsets_by_row, sigma=sigma_clip)
    kept_b_set = _sigma_clipped_keys(tie_offsets_by_row, sigma=sigma_clip)
    if not kept_a_set or not kept_b_set:
        return float(fallback_err)

    n_ka = len(kept_a_set)
    n_kb = len(kept_b_set)
    w_a = (math.sqrt(math.pi / 2.0) if n_ka >= 3 else 1.0) / float(n_ka)
    w_b = (math.sqrt(math.pi / 2.0) if n_kb >= 3 else 1.0) / float(n_kb)

    total_var = 0.0
    has_error_info = False
    for k in sorted(kept_a_set & kept_b_set):
        e_sh = _finite_nonneg(shared_pair_errors, k)
        e_a = _finite_nonneg(cog_point_errors, k)
        e_b = _finite_nonneg(tie_point_errors, k)
        if e_sh is not None and e_a is not None and e_b is not None:
            has_error_info = True
            # Recover Cov(a_k, b_k) from Var(a_k + b_k) = Var(a_k) + Var(b_k) + 2*Cov
            cov_ab = max(-e_a * e_b, min(e_a * e_b, 0.5 * (e_sh**2 - e_a**2 - e_b**2)))
            total_var += (w_a * e_a) ** 2 + (w_b * e_b) ** 2 + 2.0 * w_a * w_b * cov_ab
        elif e_sh is not None:
            has_error_info = True
            w_common = min(w_a, w_b)
            total_var += (w_common * e_sh) ** 2
            if w_a > w_b and e_a is not None:
                total_var += ((w_a - w_b) * e_a) ** 2
            elif w_b > w_a and e_b is not None:
                total_var += ((w_b - w_a) * e_b) ** 2
        else:
            if e_a is not None:
                has_error_info = True
                total_var += (w_a * e_a) ** 2
            if e_b is not None:
                has_error_info = True
                total_var += (w_b * e_b) ** 2

    for k in sorted(kept_a_set - kept_b_set):
        e_a = _finite_nonneg(cog_point_errors, k)
        if e_a is not None:
            has_error_info = True
            total_var += (w_a * e_a) ** 2

    for k in sorted(kept_b_set - kept_a_set):
        e_b = _finite_nonneg(tie_point_errors, k)
        if e_b is not None:
            has_error_info = True
            total_var += (w_b * e_b) ** 2

    if not has_error_info:
        return boot_std if boot_std is not None else float(fallback_err)
    prop_err = float(math.sqrt(max(total_var, 0.0)))
    return float(max(boot_std, prop_err)) if boot_std is not None else prop_err


def run_aperture_correction(
    data: np.ndarray,
    daomag_table: Table,
    auto_params: AutoParams,
    config: ApcorrConfig | None = None,
    allstar_table: Table | None = None,
    pick_table: Table | None = None,
    output_base: str | None = None,
) -> dict[str, Any]:
    """Compute multi-aperture Curve-of-Growth and unify daomag & ALLSTAR zero points."""
    cfg = config or ApcorrConfig()
    if cfg.target == "allstar" and allstar_table is None:
        raise ValueError("apcorr target='allstar' requires ALLSTAR results.")
    fwhm = float(auto_params.fwhm)
    zero_point = float(daomag_table.meta.get("zero_point", 25.0))
    r_ap = float(daomag_table.meta.get("aperture_radius", fwhm))
    r_ap_mult = r_ap / max(fwhm, 1e-6)

    mult_set = {float(m) for m in cfg.cog_radii_mults if m > 0}
    if cfg.ref_radius_mult is not None:
        if cfg.ref_radius_mult <= 0 or not np.isfinite(cfg.ref_radius_mult):
            raise ValueError(
                f"ref_radius_mult must be finite and positive; got {cfg.ref_radius_mult}."
            )
        mult_set.add(float(cfg.ref_radius_mult))
    radii_mults = np.asarray(sorted(mult_set), dtype=float)
    radii_px = radii_mults * fwhm
    cfg.validate_against_aperture(fwhm, r_ap)

    r_max = max(float(np.max(radii_mults)) * fwhm, r_ap)
    r_sel = (
        max(float(cfg.ref_radius_mult) * fwhm, r_ap) if cfg.ref_radius_mult is not None else r_max
    )
    clean_idx = _select_clean_cog_indices(
        data, daomag_table, auto_params, r_max=r_sel, config=cfg, pick_table=pick_table
    )
    if len(clean_idx) == 0 and cfg.ref_radius_mult is None and cfg.target == "total":
        for cand_mult in sorted(
            (float(m) for m in radii_mults if float(m) * fwhm >= r_ap - 1e-6),
            reverse=True,
        ):
            cand_r = max(cand_mult * fwhm, r_ap)
            if cand_r >= r_sel - 1e-6:
                continue
            cand_clean = _select_clean_cog_indices(
                data, daomag_table, auto_params, r_max=cand_r, config=cfg, pick_table=pick_table
            )
            if len(cand_clean) > 0:
                clean_idx = cand_clean
                r_sel = cand_r
                break
    r_in = max(r_sel + 1.0, 4.0 * fwhm + 1.0)
    r_out = max(r_in + 9.0, 4.0 * fwhm + 10.0)
    native_idx = (
        _select_clean_cog_indices(
            data,
            daomag_table,
            auto_params,
            r_max=max(r_ap, 1.5 * fwhm),
            config=cfg,
            pick_table=pick_table,
        )
        if cfg.target in ("allstar", "aperture")
        else clean_idx
    )

    if len(clean_idx) == 0 and (
        cfg.target == "total" or len(native_idx) == 0 or allstar_table is None
    ):
        logger.warning(
            "APCORR: 0 clean isolated CoG stars found; unavailable corrections set to NaN."
        )
        daomag_mag = np.asarray(daomag_table["mag_inst"], dtype=float)
        daomag_err = np.asarray(daomag_table["mag_err"], dtype=float)
        if cfg.target == "aperture":
            daomag_table["mag_apcorr"] = daomag_mag
            daomag_table["mag_apcorr_err"] = daomag_err
        else:
            daomag_table["mag_apcorr"] = np.full(len(daomag_table), np.nan, dtype=float)
            daomag_table["mag_apcorr_err"] = np.full(len(daomag_table), np.nan, dtype=float)

        if allstar_table is not None:
            if cfg.target == "allstar":
                allstar_table["mag_apcorr"] = np.asarray(allstar_table["mag_inst"], dtype=float)
                allstar_table["mag_apcorr_err"] = np.asarray(allstar_table["mag_err"], dtype=float)
            else:
                allstar_table["mag_apcorr"] = np.full(len(allstar_table), np.nan, dtype=float)
                allstar_table["mag_apcorr_err"] = np.full(len(allstar_table), np.nan, dtype=float)

        if output_base is not None:
            save_table_csv(
                daomag_table,
                f"{output_base}_aperture_photometry.csv",
                columns=APERTURE_APCORR_COLUMNS,
                label="Aperture photometry (apcorr) results",
            )
            if allstar_table is not None:
                save_table_csv(
                    allstar_table,
                    f"{output_base}_allstar_photometry.csv",
                    columns=[c for c in ALLSTAR_APCORR_COLUMNS if c in allstar_table.colnames],
                    label="ALLSTAR photometry (apcorr) results",
                )
            empty_cog = Table(
                names=[
                    "radius_fwhm_mult",
                    "radius_px",
                    "median_delta_mag",
                    "mad_delta_mag",
                    "n_stars",
                    "is_reference",
                    "is_plateau",
                ],
                dtype=[float, float, float, float, int, bool, bool],
            )
            save_table_csv(
                empty_cog,
                f"{output_base}_curve_of_growth.csv",
                label="Curve-of-Growth table",
            )
            cog_png = Path(f"{output_base}_curve_of_growth.png")
            if cog_png.exists():
                cog_png.unlink()
        ref_idx_empty = len(radii_mults) - 1
        if cfg.ref_radius_mult is not None:
            ref_idx_empty = int(np.argmin(np.abs(radii_mults - float(cfg.ref_radius_mult))))
        ref_mult_empty = float(radii_mults[ref_idx_empty])
        nan_val = float("nan")
        return {
            "n_cog_stars": 0,
            "n_matched_stars": 0,
            "n_tie_residual_stars": 0,
            "r_ap_px": float(r_ap),
            "r_ap_fwhm_mult": float(r_ap_mult),
            "ref_radius_mult": ref_mult_empty,
            "ref_radius_px": float(ref_mult_empty * fwhm),
            "plateau_radius_mult": None,
            "delta_m_cog": nan_val,
            "sigma_cog": nan_val,
            "delta_m_phot_to_tot": nan_val,
            "sigma_phot_to_tot": nan_val,
            "delta_m_ap_psf": nan_val,
            "sigma_ap_psf": nan_val,
            "delta_m_psf_to_tot": nan_val,
            "sigma_psf_to_tot": nan_val,
            "post_tie_median_residual": nan_val,
            "has_allstar": allstar_table is not None,
            "target": cfg.target,
            "radii_mults": radii_mults.tolist(),
            "median_delta_mags": [nan_val] * len(radii_mults),
            "per_star_delta_mags": np.empty((0, len(radii_mults)), dtype=float),
            "matched_ref_mag": None,
            "matched_raw_diff": None,
            "matched_tied_diff": None,
            "cog_table": Table(
                names=[
                    "radius_fwhm_mult",
                    "radius_px",
                    "median_delta_mag",
                    "mad_delta_mag",
                    "n_stars",
                    "is_reference",
                    "is_plateau",
                ],
                dtype=[float, float, float, float, int, bool, bool],
            ),
        }

    if len(clean_idx) > 0:
        cog_coords = np.column_stack(
            [
                np.asarray(daomag_table["xcenter"][clean_idx], dtype=float),
                np.asarray(daomag_table["ycenter"][clean_idx], dtype=float),
            ]
        )
        sky_per_pix, _ = measure_local_annulus_sky(
            data, cog_coords, r_in=r_in, r_out=r_out, fallback_sky=auto_params.sky
        )

        # Selected clean stars are guaranteed on-frame and finite inside r_sel >= r_ap
        ap_base = CircularAperture(cog_coords, r=r_ap)
        if r_ap <= r_sel + 1e-9:
            phot_ap = aperture_photometry(data, ap_base)
            area_ap = np.pi * (r_ap**2)
        else:
            finite_mask = np.isfinite(data)
            phot_ap = aperture_photometry(data, ap_base, mask=~finite_mask)
            area_ap = np.asarray(
                aperture_photometry(finite_mask.astype(float), ap_base)["aperture_sum"],
                dtype=float,
            )
        flux_ap = np.asarray(phot_ap["aperture_sum"], dtype=float) - sky_per_pix * area_ap
        mag_ap_cog = np.full(len(clean_idx), np.nan, dtype=float)
        good_ap = np.isfinite(flux_ap) & (flux_ap > 0)
        mag_ap_cog[good_ap] = zero_point - 2.5 * np.log10(flux_ap[good_ap])

        # Measure concentric apertures; enforce larger diagnostic checks only above r_sel
        ny_d, nx_d = data.shape
        cat_x = np.asarray(daomag_table["xcenter"], dtype=float)
        cat_y = np.asarray(daomag_table["ycenter"], dtype=float)
        cat_flux = np.asarray(daomag_table["aperture_sum_bkgsub"], dtype=float)
        fin_cat_idx = np.flatnonzero(np.isfinite(cat_x) & np.isfinite(cat_y))
        cat_tree = (
            cKDTree(np.column_stack([cat_x[fin_cat_idx], cat_y[fin_cat_idx]]))
            if len(fin_cat_idx) > 0
            else None
        )
        cog_mags = np.full((len(clean_idx), len(radii_mults)), np.nan, dtype=float)
        cog_fluxes = np.full((len(clean_idx), len(radii_mults)), np.nan, dtype=float)
        for k, mult in enumerate(radii_mults):
            rk = float(mult) * fwhm
            if rk > r_sel + 1e-6 and cat_tree is not None:
                rad_ok = np.array(
                    [
                        _star_clean_at_radius(
                            data,
                            cat_tree,
                            cat_x,
                            cat_y,
                            cat_flux,
                            fin_cat_idx,
                            int(row_idx),
                            r_check=rk,
                            auto_params=auto_params,
                            config=cfg,
                            ny=ny_d,
                            nx=nx_d,
                            strict_neighbors=True,
                            strict_min_floor=True,
                        )
                        for row_idx in clean_idx
                    ],
                    dtype=bool,
                )
            else:
                rad_ok = np.ones(len(clean_idx), dtype=bool)
            if not np.any(rad_ok):
                continue
            sel_coords_k = cog_coords[rad_ok]
            aper_k = CircularAperture(sel_coords_k, r=rk)
            phot_k = aperture_photometry(data, aper_k)
            area_k = np.pi * (rk**2)
            # Use an outer sky annulus whenever a diagnostic aperture approaches/exceeds r_in
            if rk >= r_in - 0.5:
                sky_k, _ = measure_local_annulus_sky(
                    data,
                    sel_coords_k,
                    r_in=rk + 1.0,
                    r_out=rk + 10.0,
                    fallback_sky=auto_params.sky,
                )
            else:
                sky_k = sky_per_pix[rad_ok]
            flux_k = np.asarray(phot_k["aperture_sum"], dtype=float) - sky_k * area_k
            good_k = np.isfinite(flux_k) & (flux_k > 0)
            valid_rows_k = np.flatnonzero(rad_ok)[good_k]
            cog_fluxes[valid_rows_k, k] = flux_k[good_k]
            cog_mags[valid_rows_k, k] = zero_point - 2.5 * np.log10(flux_k[good_k])

        per_star_delta_mags = cog_mags - mag_ap_cog[:, None]
        median_delta_mags = np.array(
            [
                float(np.median(col[np.isfinite(col)]))
                if np.any(np.isfinite(col))
                else float("nan")
                for col in per_star_delta_mags.T
            ],
            dtype=float,
        )
        mad_delta_mags = np.array(
            [
                float(mad_std(per_star_delta_mags[:, k], ignore_nan=True))
                if np.sum(np.isfinite(per_star_delta_mags[:, k])) > 1
                else (0.0 if np.sum(np.isfinite(per_star_delta_mags[:, k])) == 1 else float("nan"))
                for k in range(len(radii_mults))
            ],
            dtype=float,
        )

        plateau_mult = _detect_plateau_mult(
            radii_mults,
            median_delta_mags,
            r_ap_mult=r_ap_mult,
            tol_mag=cfg.plateau_tol_mag,
            per_star_delta_mags=per_star_delta_mags,
        )
        usable_cols = np.any(np.isfinite(cog_mags), axis=0)
        if cfg.ref_radius_mult is not None:
            ref_idx = int(np.argmin(np.abs(radii_mults - float(cfg.ref_radius_mult))))
        else:
            eligible_ref = np.flatnonzero((radii_px >= r_ap - 1e-6) & usable_cols)
            if cfg.auto_plateau and plateau_mult is not None:
                cand_idx = int(np.argmin(np.abs(radii_mults - plateau_mult)))
                ref_idx = (
                    cand_idx
                    if (radii_px[cand_idx] >= r_ap - 1e-6 and usable_cols[cand_idx])
                    else (int(eligible_ref[-1]) if len(eligible_ref) > 0 else cand_idx)
                )
            else:
                eligible_any = np.flatnonzero(radii_px >= r_ap - 1e-6)
                ref_idx = (
                    int(eligible_ref[-1])
                    if len(eligible_ref) > 0
                    else (int(eligible_any[-1]) if len(eligible_any) > 0 else len(radii_mults) - 1)
                )
        ref_mult = float(radii_mults[ref_idx])

        cog_ref_mags = cog_mags[:, ref_idx]
        cog_ref_fluxes = cog_fluxes[:, ref_idx]
        r_ref_px = float(radii_px[ref_idx])
        area_ref = math.pi * (r_ref_px**2)
        gain_safe = max(float(auto_params.gain), 1e-12)
        daomag_clean_errs = (
            np.asarray(daomag_table["mag_err"][clean_idx], dtype=float)
            if "mag_err" in daomag_table.colnames
            else np.full(len(clean_idx), np.nan, dtype=float)
        )
        cog_pair_errs = np.full(len(clean_idx), np.nan, dtype=float)
        cog_ref_mag_errs = np.full(len(clean_idx), np.nan, dtype=float)
        for s_i in range(len(clean_idx)):
            f_ap_s = float(flux_ap[s_i])
            f_ref_s = float(cog_ref_fluxes[s_i])
            if not (np.isfinite(f_ap_s) and f_ap_s > 0 and np.isfinite(f_ref_s) and f_ref_s > 0):
                continue
            ap_area_s = float(area_ap[s_i] if np.ndim(area_ap) > 0 else area_ap)
            ap_e = daomag_clean_errs[s_i]
            if np.isfinite(ap_e) and ap_e >= 0.0:
                ap_sig_flux = float(ap_e) * f_ap_s / 1.0857362047581294
            else:
                ap_sig_flux = math.sqrt(
                    f_ap_s / gain_safe + ap_area_s * (float(auto_params.sigma) ** 2)
                )
            d_area = area_ref - ap_area_s
            if abs(d_area) <= 1e-6:
                cog_pair_errs[s_i] = 0.0
                cog_ref_mag_errs[s_i] = 1.0857362047581294 * ap_sig_flux / f_ref_s
                continue
            if d_area > 0.0:
                d_flux_pos = max(f_ref_s - f_ap_s, 0.0)
                d_flux_signed = f_ref_s - f_ap_s
                ring_var = d_flux_pos / gain_safe + d_area * (float(auto_params.sigma) ** 2)
                cog_pair_errs[s_i] = 1.0857362047581294 * math.sqrt(
                    ring_var / (f_ref_s**2)
                    + (ap_sig_flux**2) * (d_flux_signed / (f_ap_s * f_ref_s)) ** 2
                )
                ref_flux_var = ap_sig_flux**2 + ring_var
                cog_ref_mag_errs[s_i] = 1.0857362047581294 * math.sqrt(ref_flux_var) / f_ref_s
            else:
                # Reference aperture smaller than PHOT aperture: propagate reference error cleanly
                ref_flux_var = f_ref_s / gain_safe + area_ref * (float(auto_params.sigma) ** 2)
                cog_ref_mag_errs[s_i] = 1.0857362047581294 * math.sqrt(ref_flux_var) / f_ref_s
                cog_pair_errs[s_i] = 0.0

        delta_m_cog, sigma_cog, n_cog_used = _sigma_clipped_median_err(
            cog_ref_mags - mag_ap_cog, sigma=cfg.sigma_clip, point_errors=cog_pair_errs
        )
        daomag_cog_table_mags = np.asarray(daomag_table["mag_inst"][clean_idx], dtype=float)
        delta_m_phot_to_tot, sigma_phot_to_tot, _ = _sigma_clipped_median_err(
            cog_ref_mags - daomag_cog_table_mags,
            sigma=cfg.sigma_clip,
            point_errors=cog_pair_errs,
        )
        if np.isfinite(delta_m_phot_to_tot):
            cog_offsets_arr = cog_ref_mags - daomag_cog_table_mags
        else:
            delta_m_phot_to_tot, sigma_phot_to_tot = delta_m_cog, sigma_cog
            cog_offsets_arr = cog_ref_mags - mag_ap_cog
        cog_offsets_by_row = {
            int(row_idx): float(off)
            for row_idx, off in zip(clean_idx, cog_offsets_arr, strict=False)
            if np.isfinite(off)
        }
        cog_pair_errs_by_row = {
            int(row_idx): float(ce)
            for row_idx, ce in zip(clean_idx, cog_pair_errs, strict=False)
            if np.isfinite(ce) and ce >= 0.0
        }
    else:
        n_cog_used = 0
        delta_m_cog, sigma_cog = float("nan"), float("nan")
        delta_m_phot_to_tot, sigma_phot_to_tot = float("nan"), float("nan")
        plateau_mult = None
        ref_idx = len(radii_mults) - 1
        if cfg.ref_radius_mult is not None:
            ref_idx = int(np.argmin(np.abs(radii_mults - float(cfg.ref_radius_mult))))
        ref_mult = float(radii_mults[ref_idx])
        per_star_delta_mags = np.empty((0, len(radii_mults)), dtype=float)
        median_delta_mags = np.full(len(radii_mults), np.nan, dtype=float)
        mad_delta_mags = np.full(len(radii_mults), np.nan, dtype=float)
        cog_coords = np.empty((0, 2), dtype=float)
        cog_ref_mags = np.empty(0, dtype=float)
        cog_ref_mag_errs = np.empty(0, dtype=float)
        daomag_cog_table_mags = np.empty(0, dtype=float)
        cog_offsets_by_row = {}
        cog_pair_errs_by_row = {}

    # Zero-point tie with ALLSTAR using native isolated footprint when target != 'total'
    n_matched = 0
    n_tie_residual_stars = 0
    delta_m_ap_psf, sigma_ap_psf = float("nan"), float("nan")
    delta_m_psf_to_tot, sigma_psf_to_tot = float("nan"), float("nan")
    ap_matched = np.array([], dtype=float)
    als_matched = np.array([], dtype=float)
    matched_tie_rows = np.array([], dtype=int)
    tie_source_row_indices = clean_idx
    raw_diff = np.array([], dtype=float)
    tied_diff = np.array([], dtype=float)
    post_tie_residual = float("nan")

    if cfg.target == "total":
        tie_coords, tie_phot_mags, tie_ref_mags = cog_coords, daomag_cog_table_mags, cog_ref_mags
        tie_phot_errs = (
            np.asarray(daomag_table["mag_err"][clean_idx], dtype=float)
            if len(clean_idx) > 0 and "mag_err" in daomag_table.colnames
            else np.full(len(clean_idx), np.nan, dtype=float)
        )
    else:
        tie_coords = np.column_stack(
            [
                np.asarray(daomag_table["xcenter"][native_idx], dtype=float),
                np.asarray(daomag_table["ycenter"][native_idx], dtype=float),
            ]
        )
        tie_phot_mags = np.asarray(daomag_table["mag_inst"][native_idx], dtype=float)
        tie_phot_errs = (
            np.asarray(daomag_table["mag_err"][native_idx], dtype=float)
            if len(native_idx) > 0 and "mag_err" in daomag_table.colnames
            else np.full(len(native_idx), np.nan, dtype=float)
        )
        tie_ref_mags = np.full(len(native_idx), np.nan, dtype=float)
        tie_source_row_indices = native_idx

    matched_pair_errs = np.array([], dtype=float)
    matched_ref_pair_errs = np.array([], dtype=float)
    if allstar_table is not None and len(allstar_table) > 0:
        if len(tie_coords) > 0:
            (
                ap_matched,
                ref_matched,
                als_matched,
                m_pos,
                matched_pair_errs,
                matched_ref_pair_errs,
            ) = _match_daomag_to_allstar_with_rows(
                tie_coords,
                tie_phot_mags,
                tie_ref_mags,
                allstar_table,
                fwhm=fwhm,
                require_cog_ref=(cfg.target == "total"),
                cog_daomag_errs=tie_phot_errs,
                cog_ref_errs=cog_ref_mag_errs if cfg.target == "total" else None,
            )
            matched_tie_rows = (
                tie_source_row_indices[m_pos] if len(m_pos) > 0 else np.array([], dtype=int)
            )
        if len(ap_matched) == 0 and (
            cfg.target in ("allstar", "aperture")
            or (cfg.target == "total" and np.isfinite(delta_m_phot_to_tot))
        ):
            if cfg.target == "total" and len(cog_coords) > 0:
                (
                    ap_matched,
                    ref_matched,
                    als_matched,
                    m_pos,
                    matched_pair_errs,
                    matched_ref_pair_errs,
                ) = _match_daomag_to_allstar_with_rows(
                    cog_coords,
                    daomag_cog_table_mags,
                    cog_ref_mags,
                    allstar_table,
                    fwhm=fwhm,
                    require_cog_ref=False,
                    cog_daomag_errs=tie_phot_errs,
                    cog_ref_errs=cog_ref_mag_errs,
                )
                matched_tie_rows = clean_idx[m_pos] if len(m_pos) > 0 else np.array([], dtype=int)
            if len(ap_matched) == 0:
                tie_native_idx = _select_clean_cog_indices(
                    data,
                    daomag_table,
                    auto_params,
                    r_max=max(r_ap, 1.5 * fwhm),
                    config=cfg,
                    pick_table=None,
                )
                if len(tie_native_idx) > 0:
                    native_coords = np.column_stack(
                        [
                            np.asarray(daomag_table["xcenter"][tie_native_idx], dtype=float),
                            np.asarray(daomag_table["ycenter"][tie_native_idx], dtype=float),
                        ]
                    )
                    nat_errs = (
                        np.asarray(daomag_table["mag_err"][tie_native_idx], dtype=float)
                        if "mag_err" in daomag_table.colnames
                        else np.full(len(tie_native_idx), np.nan, dtype=float)
                    )
                    (
                        ap_matched,
                        ref_matched,
                        als_matched,
                        m_pos,
                        matched_pair_errs,
                        matched_ref_pair_errs,
                    ) = _match_daomag_to_allstar_with_rows(
                        native_coords,
                        np.asarray(daomag_table["mag_inst"][tie_native_idx], dtype=float),
                        np.full(len(tie_native_idx), np.nan, dtype=float),
                        allstar_table,
                        fwhm=fwhm,
                        require_cog_ref=False,
                        cog_daomag_errs=nat_errs,
                    )
                    matched_tie_rows = (
                        tie_native_idx[m_pos] if len(m_pos) > 0 else np.array([], dtype=int)
                    )
        if len(ap_matched) > 0:
            delta_m_ap_psf, sigma_ap_psf, n_ap_psf = _sigma_clipped_median_err(
                ap_matched - als_matched,
                sigma=cfg.sigma_clip,
                point_errors=matched_pair_errs,
            )
            if cfg.target == "total":
                if np.isfinite(delta_m_phot_to_tot) and np.isfinite(delta_m_ap_psf):
                    delta_m_psf_to_tot = float(delta_m_ap_psf + delta_m_phot_to_tot)
                    tie_offsets_by_row = {
                        int(row_idx): float(ap_m - als_m)
                        for row_idx, ap_m, als_m in zip(
                            matched_tie_rows, ap_matched, als_matched, strict=False
                        )
                        if np.isfinite(ap_m - als_m)
                    }
                    shared_pair_errs = {
                        int(row_idx): float(rpe)
                        for row_idx, rpe in zip(
                            matched_tie_rows, matched_ref_pair_errs, strict=False
                        )
                        if np.isfinite(rpe) and rpe >= 0.0
                    }
                    tie_pair_errs_by_row = {
                        int(row_idx): float(pe)
                        for row_idx, pe in zip(matched_tie_rows, matched_pair_errs, strict=False)
                        if np.isfinite(pe) and pe >= 0.0
                    }
                    sigma_psf_to_tot = _estimate_total_tie_uncertainty(
                        cog_offsets_by_row,
                        tie_offsets_by_row,
                        sigma_clip=cfg.sigma_clip,
                        fallback_err=float(np.hypot(sigma_ap_psf, sigma_phot_to_tot)),
                        shared_pair_errors=shared_pair_errs,
                        cog_point_errors=cog_pair_errs_by_row,
                        tie_point_errors=tie_pair_errs_by_row,
                    )
                    n_matched = int(n_ap_psf)
                else:
                    delta_m_psf_to_tot, sigma_psf_to_tot, n_psf_tot = _sigma_clipped_median_err(
                        ref_matched - als_matched,
                        sigma=cfg.sigma_clip,
                        point_errors=matched_ref_pair_errs,
                    )
                    n_matched = int(n_psf_tot)
            else:
                n_matched = int(n_ap_psf)

    # Apply unified zero point according to cfg.target
    daomag_mag = np.asarray(daomag_table["mag_inst"], dtype=float)
    daomag_err = np.asarray(daomag_table["mag_err"], dtype=float)
    partial_mask = (
        np.asarray(daomag_table["partial_coverage"], dtype=bool)
        if "partial_coverage" in daomag_table.colnames
        else np.zeros(len(daomag_table), dtype=bool)
    )

    if cfg.target == "total":
        if np.isfinite(delta_m_phot_to_tot):
            mag_ap_out = daomag_mag + delta_m_phot_to_tot
            err_ap_out = np.hypot(daomag_err, sigma_phot_to_tot)
            if np.any(partial_mask):
                mag_ap_out = np.where(partial_mask, np.nan, mag_ap_out)
                err_ap_out = np.where(partial_mask, np.nan, err_ap_out)
            daomag_table["mag_apcorr"] = mag_ap_out
            daomag_table["mag_apcorr_err"] = err_ap_out
        else:
            logger.warning(
                "APCORR: no finite reference aperture flux; leaving daomag mag_apcorr as NaN."
            )
            daomag_table["mag_apcorr"] = np.full(len(daomag_table), np.nan, dtype=float)
            daomag_table["mag_apcorr_err"] = np.full(len(daomag_table), np.nan, dtype=float)
        if allstar_table is not None:
            als_mag = np.asarray(allstar_table["mag_inst"], dtype=float)
            als_err = np.asarray(allstar_table["mag_err"], dtype=float)
            if np.isfinite(delta_m_psf_to_tot):
                allstar_table["mag_apcorr"] = als_mag + delta_m_psf_to_tot
                allstar_table["mag_apcorr_err"] = np.hypot(als_err, sigma_psf_to_tot)
                if np.isfinite(delta_m_phot_to_tot):
                    raw_diff = ap_matched - als_matched
                    tied_diff = (ap_matched + delta_m_phot_to_tot) - (
                        als_matched + delta_m_psf_to_tot
                    )
            else:
                logger.warning(
                    "APCORR: 0 matched ALLSTAR stars; leaving ALLSTAR mag_apcorr as NaN."
                )
                allstar_table["mag_apcorr"] = np.full(len(allstar_table), np.nan, dtype=float)
                allstar_table["mag_apcorr_err"] = np.full(len(allstar_table), np.nan, dtype=float)
    elif cfg.target == "allstar":
        if allstar_table is None:
            raise ValueError("apcorr target='allstar' requires ALLSTAR results.")
        if np.isfinite(delta_m_ap_psf):
            mag_ap_out = daomag_mag - delta_m_ap_psf
            err_ap_out = np.hypot(daomag_err, sigma_ap_psf)
            if np.any(partial_mask):
                mag_ap_out = np.where(partial_mask, np.nan, mag_ap_out)
                err_ap_out = np.where(partial_mask, np.nan, err_ap_out)
            daomag_table["mag_apcorr"] = mag_ap_out
            daomag_table["mag_apcorr_err"] = err_ap_out
            raw_diff = ap_matched - als_matched
            tied_diff = (ap_matched - delta_m_ap_psf) - als_matched
        else:
            logger.warning(
                "APCORR: 0 matched ALLSTAR stars for target='allstar'; "
                "setting daomag mag_apcorr to NaN."
            )
            daomag_table["mag_apcorr"] = np.full(len(daomag_table), np.nan, dtype=float)
            daomag_table["mag_apcorr_err"] = np.full(len(daomag_table), np.nan, dtype=float)
        allstar_table["mag_apcorr"] = np.asarray(allstar_table["mag_inst"], dtype=float)
        allstar_table["mag_apcorr_err"] = np.asarray(allstar_table["mag_err"], dtype=float)
    elif cfg.target == "aperture":
        daomag_table["mag_apcorr"] = daomag_mag
        daomag_table["mag_apcorr_err"] = daomag_err
        if allstar_table is not None:
            als_mag = np.asarray(allstar_table["mag_inst"], dtype=float)
            als_err = np.asarray(allstar_table["mag_err"], dtype=float)
            if np.isfinite(delta_m_ap_psf):
                allstar_table["mag_apcorr"] = als_mag + delta_m_ap_psf
                allstar_table["mag_apcorr_err"] = np.hypot(als_err, sigma_ap_psf)
                raw_diff = ap_matched - als_matched
                tied_diff = ap_matched - (als_matched + delta_m_ap_psf)
            else:
                logger.warning(
                    "APCORR: 0 matched ALLSTAR stars for target='aperture'; "
                    "leaving ALLSTAR mag_apcorr as NaN."
                )
                allstar_table["mag_apcorr"] = np.full(len(allstar_table), np.nan, dtype=float)
                allstar_table["mag_apcorr_err"] = np.full(len(allstar_table), np.nan, dtype=float)

    if len(tied_diff) > 0 and np.any(np.isfinite(tied_diff)):
        post_tie_residual, _, n_tie_residual_stars = _sigma_clipped_median_err(
            tied_diff, sigma=cfg.sigma_clip
        )

    cog_table = Table()
    cog_table["radius_fwhm_mult"] = radii_mults
    cog_table["radius_px"] = radii_mults * fwhm
    cog_table["median_delta_mag"] = median_delta_mags
    cog_table["mad_delta_mag"] = mad_delta_mags
    cog_table["n_stars"] = [
        int(np.sum(np.isfinite(per_star_delta_mags[:, k]))) for k in range(len(radii_mults))
    ]
    cog_table["is_reference"] = [idx == ref_idx for idx in range(len(radii_mults))]
    cog_table["is_plateau"] = [
        plateau_mult is not None and abs(float(m) - float(plateau_mult)) < 1e-6 for m in radii_mults
    ]

    result: dict[str, Any] = {
        "n_cog_stars": int(n_cog_used),
        "n_matched_stars": int(n_matched),
        "n_tie_residual_stars": int(n_tie_residual_stars),
        "r_ap_px": float(r_ap),
        "r_ap_fwhm_mult": float(r_ap_mult),
        "ref_radius_mult": float(ref_mult),
        "ref_radius_px": float(ref_mult * fwhm),
        "plateau_radius_mult": plateau_mult,
        "delta_m_cog": float(delta_m_cog),
        "sigma_cog": float(sigma_cog),
        "delta_m_phot_to_tot": float(delta_m_phot_to_tot),
        "sigma_phot_to_tot": float(sigma_phot_to_tot),
        "delta_m_ap_psf": float(delta_m_ap_psf),
        "sigma_ap_psf": float(sigma_ap_psf),
        "delta_m_psf_to_tot": float(delta_m_psf_to_tot),
        "sigma_psf_to_tot": float(sigma_psf_to_tot),
        "post_tie_median_residual": float(post_tie_residual),
        "has_allstar": allstar_table is not None,
        "target": cfg.target,
        "radii_mults": radii_mults.tolist(),
        "median_delta_mags": median_delta_mags.tolist(),
        "per_star_delta_mags": per_star_delta_mags,
        "matched_ref_mag": als_matched if len(als_matched) > 0 else None,
        "matched_raw_diff": raw_diff if len(raw_diff) > 0 else None,
        "matched_tied_diff": tied_diff if len(tied_diff) > 0 else None,
        "cog_table": cog_table,
    }

    logger.info(
        "APCORR (%s): N_cog=%d, r_ap=%.2f px -> r_ref=%.2f*FWHM (%.2f px), "
        "delta_m_cog=%+.4f +/- %.4f mag | N_matched=%d, delta_m_ap_psf=%+.4f +/- %.4f mag, "
        "delta_m_psf_to_tot=%+.4f +/- %.4f mag, post-tie residual=%+.5f mag",
        cfg.target,
        n_cog_used,
        r_ap,
        ref_mult,
        ref_mult * fwhm,
        delta_m_cog,
        sigma_cog,
        n_matched,
        delta_m_ap_psf,
        sigma_ap_psf,
        delta_m_psf_to_tot,
        sigma_psf_to_tot,
        post_tie_residual,
    )

    if output_base is not None:
        save_table_csv(
            cog_table,
            f"{output_base}_curve_of_growth.csv",
            label="Curve-of-Growth table",
        )
        plot_curve_of_growth(result, f"{output_base}_curve_of_growth.png")
        save_table_csv(
            daomag_table,
            f"{output_base}_aperture_photometry.csv",
            columns=APERTURE_APCORR_COLUMNS,
            label="Aperture photometry (apcorr) results",
        )
        if allstar_table is not None:
            allstar_cols = [c for c in ALLSTAR_APCORR_COLUMNS if c in allstar_table.colnames]
            save_table_csv(
                allstar_table,
                f"{output_base}_allstar_photometry.csv",
                columns=allstar_cols,
                label="ALLSTAR photometry (apcorr) results",
            )

    return result
