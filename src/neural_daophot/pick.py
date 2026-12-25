"""Task 3 (PICK / PSTSELECT): select clean, bright, isolated PSF stars from daomag."""

from __future__ import annotations

import logging

import numpy as np
from astropy.stats import mad_std
from astropy.table import Table
from scipy.spatial import cKDTree

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import PickConfig
from neural_daophot.diagnostics import plot_aperture_sources
from neural_daophot.io_utils import save_table_csv

logger = logging.getLogger(__name__)

PICK_CSV_COLUMNS = [
    "id",
    "xcenter",
    "ycenter",
    "mag_inst",
    "mag_err",
    "snr",
    "aperture_sum_bkgsub",
    "fwhm",
    "ellipticity",
    "sharpness",
    "roundness",
]


def _border_median_and_raw_mad(star: np.ndarray, border: int = 3) -> tuple[float, float]:
    """Return border median and raw MAD-scaled std dispersion (without positive floor)."""
    b = min(int(border), max(1, star.shape[0] // 4)) if star.shape[0] < 13 else int(border)
    border_mask = np.zeros(star.shape, dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True
    edge = np.asarray(star[border_mask], dtype=float)
    med = float(np.median(edge))
    mad = 1.4826 * float(np.median(np.abs(edge - med)))
    return med, mad


def local_background_border(star: np.ndarray, border: int = 3) -> tuple[float, float]:
    """Estimate robust local background median and MAD-scaled dispersion from stamp borders."""
    med, mad = _border_median_and_raw_mad(star, border=border)
    return med, max(mad, 1.0)


def validate_cutout_pixels(
    cutout: np.ndarray,
    datamin: float,
    datamax: float,
    sky: float,
    sigma: float,
    core_half: int,
) -> tuple[bool, bool]:
    """Check finite/unsaturated pixels and return (strict_ok, relaxed_outer_dip_ok)."""
    if cutout.ndim != 2 or cutout.shape[0] < 3 or cutout.shape[1] < 3:
        return False, False
    if not np.all(np.isfinite(cutout)):
        return False, False
    if float(np.max(cutout)) >= datamax:
        return False, False
    min_val = float(np.min(cutout))
    if min_val >= datamin:
        return True, True
    if min_val < (float(sky) - 5.0 * float(sigma)):
        return False, False
    cy, cx = cutout.shape[0] // 2, cutout.shape[1] // 2
    ch = min(int(core_half), cy, cx)
    core = cutout[cy - ch : cy + ch + 1, cx - ch : cx + ch + 1]
    return False, (core.size > 0 and float(np.min(core)) >= datamin)


def calculate_star_morphology(cutout: np.ndarray, border: int = 3) -> tuple[float, float]:
    """Compute DAOPHOT-style sharpness and rotation-invariant roundness on a square cutout."""
    arr = np.asarray(cutout, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 3:
        raise ValueError(f"Expected square >=3x3 star cutout; got shape {arr.shape}.")
    c = arr.shape[0] // 2
    peak = float(arr[c, c])
    surrounding = 0.25 * (
        float(arr[c - 1, c]) + float(arr[c + 1, c]) + float(arr[c, c - 1]) + float(arr[c, c + 1])
    )
    med, raw_mad = _border_median_and_raw_mad(arr, border=border)

    peak_net = peak - med
    denom = surrounding - med
    min_denom = max(1e-4, 0.1 * raw_mad, 1e-3 * max(peak_net, 0.0))
    if not (np.isfinite(peak_net) and np.isfinite(denom)) or peak_net <= 0.0 or denom <= min_denom:
        sharpness = float("nan")
    else:
        sharpness = float(peak_net / denom)

    y, x = np.indices(arr.shape)
    flux = np.clip(arr - med, 0.0, None)
    total = float(np.sum(flux))
    if total <= 0:
        return float("nan"), 0.0

    x_mean = float(np.sum(x * flux)) / total
    y_mean = float(np.sum(y * flux)) / total
    dx = x - x_mean
    dy = y - y_mean
    mxx = float(np.sum((dx * dx) * flux)) / total
    myy = float(np.sum((dy * dy) * flux)) / total
    mxy = float(np.sum((dx * dy) * flux)) / total

    trace = mxx + myy
    diff = mxx - myy
    disc = float(np.sqrt(max(diff * diff + 4.0 * mxy * mxy, 0.0)))
    lam1 = max(0.5 * (trace + disc), 0.0)
    lam2 = max(0.5 * (trace - disc), 0.0)
    sig1 = float(np.sqrt(lam1))
    sig2 = float(np.sqrt(lam2))
    roundness = 2.0 * (sig1 - sig2) / max(sig1 + sig2, 1e-6)
    return float(sharpness), float(roundness)


def _is_negligible_neighbor(
    cand_flux: float,
    nbr_flux: float,
    nbr_snr: float | None,
    flux_ratio: float,
    min_snr: float,
) -> bool:
    """Return True if a catalog neighbor is faint/noisy background junk safe to ignore in PICK."""
    if not np.isfinite(cand_flux) or cand_flux <= 0.0 or not np.isfinite(nbr_flux):
        return False
    if nbr_flux <= 0.0:
        return True
    if nbr_flux < float(flux_ratio) * float(cand_flux):
        return True
    if nbr_snr is not None and np.isfinite(nbr_snr) and float(nbr_snr) < float(min_snr):
        return True
    return False


def _select_isolated_candidates(
    candidate_indices: np.ndarray,
    all_coords: np.ndarray,
    all_flux: np.ndarray,
    min_separation: float,
    max_stars: int,
    strict_neighbors: bool = True,
    neighbor_flux_ratio: float = 0.1,
    inner_exclusion: float = 0.0,
    cutout_half: int | None = None,
    all_snr: np.ndarray | None = None,
    noise_flux_ratio: float = 0.015,
    noise_min_snr: float = 5.0,
) -> list[int]:
    """Greedily pick brightest isolated candidates without catalog neighbors inside separation."""
    if len(candidate_indices) == 0 or len(all_coords) == 0:
        return []

    finite_mask = np.isfinite(all_coords[:, 0]) & np.isfinite(all_coords[:, 1])
    finite_orig_indices = np.flatnonzero(finite_mask)
    if len(finite_orig_indices) == 0:
        return []

    tree = cKDTree(all_coords[finite_orig_indices])
    search_radius = (
        max(float(min_separation), float(np.hypot(cutout_half + 1.0, cutout_half + 1.0)))
        if cutout_half is not None
        else float(min_separation)
    )
    selected: list[int] = []
    selected_coords: list[np.ndarray] = []

    for idx in candidate_indices:
        xy = all_coords[idx]
        if not (np.isfinite(xy[0]) and np.isfinite(xy[1])):
            continue
        if selected_coords:
            dists = np.hypot(
                np.asarray(selected_coords)[:, 0] - xy[0],
                np.asarray(selected_coords)[:, 1] - xy[1],
            )
            if np.any(dists < min_separation):
                continue

        neighbors = tree.query_ball_point(xy, r=search_radius)
        contaminated = False
        for tree_i in neighbors:
            n_idx = int(finite_orig_indices[tree_i])
            if n_idx == idx:
                continue
            nbr_snr = float(all_snr[n_idx]) if all_snr is not None else None
            if _is_negligible_neighbor(
                float(all_flux[idx]),
                float(all_flux[n_idx]),
                nbr_snr,
                flux_ratio=noise_flux_ratio,
                min_snr=noise_min_snr,
            ):
                continue
            dist = float(np.hypot(all_coords[n_idx, 0] - xy[0], all_coords[n_idx, 1] - xy[1]))
            in_cutout = False
            if cutout_half is not None:
                c_xi, c_yi = int(round(float(xy[0]))), int(round(float(xy[1])))
                n_xi, n_yi = (
                    int(round(float(all_coords[n_idx, 0]))),
                    int(round(float(all_coords[n_idx, 1]))),
                )
                in_cutout = (
                    abs(n_xi - c_xi) <= cutout_half and abs(n_yi - c_yi) <= cutout_half
                ) or (
                    abs(all_coords[n_idx, 0] - xy[0]) <= cutout_half
                    and abs(all_coords[n_idx, 1] - xy[1]) <= cutout_half
                )
            if strict_neighbors:
                if dist < min_separation or in_cutout:
                    contaminated = True
                    break
            elif in_cutout:
                contaminated = True
                break
            elif dist < min_separation and (
                dist < inner_exclusion
                or not np.isfinite(all_flux[idx])
                or all_flux[idx] <= 0.0
                or not np.isfinite(all_flux[n_idx])
                or all_flux[n_idx] >= neighbor_flux_ratio * float(all_flux[idx])
            ):
                contaminated = True
                break
        if contaminated:
            continue

        selected.append(int(idx))
        selected_coords.append(xy)
        if len(selected) >= max_stars:
            break

    return selected


def run_pick(
    data: np.ndarray,
    daomag_table: Table,
    auto_params: AutoParams,
    config: PickConfig | None = None,
    output_base: str | None = None,
    fits_label: str = "image",
) -> Table:
    """Execute Task 3 (PICK / PSTSELECT): vet clean, isolated PSF stars from daomag."""
    cfg = config or PickConfig()
    ny, nx = data.shape
    stamp_size = cfg.resolve_stamp_size(auto_params.fwhm)
    min_separation = cfg.resolve_min_separation(auto_params.fwhm)
    half = stamp_size // 2
    margin = half + 1

    if len(daomag_table) == 0:
        raise RuntimeError("PICK received an empty daomag catalog.")

    xs = np.asarray(daomag_table["xcenter"], dtype=float)
    ys = np.asarray(daomag_table["ycenter"], dtype=float)
    fluxes = np.asarray(daomag_table["aperture_sum_bkgsub"], dtype=float)
    mags = np.asarray(daomag_table["mag_inst"], dtype=float)
    snrs = np.asarray(daomag_table["snr"], dtype=float)
    fwhms = (
        np.asarray(daomag_table["fwhm"], dtype=float)
        if "fwhm" in daomag_table.colnames
        else np.full(len(daomag_table), auto_params.fwhm, dtype=float)
    )
    ellips = (
        np.asarray(daomag_table["ellipticity"], dtype=float)
        if "ellipticity" in daomag_table.colnames
        else np.zeros(len(daomag_table), dtype=float)
    )

    base_valid = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & np.isfinite(mags)
        & np.isfinite(fluxes)
        & (fluxes > 0)
        & (xs >= margin)
        & (xs < nx - margin)
        & (ys >= margin)
        & (ys < ny - margin)
    )

    snr_valid = base_valid & np.isfinite(snrs) & (snrs >= cfg.min_snr)
    sharp_arr = np.full(len(daomag_table), np.nan, dtype=float)
    round_arr = np.full(len(daomag_table), np.nan, dtype=float)
    core_half = min(half, max(2, int(round(1.5 * auto_params.fwhm))))
    all_coords = np.column_stack([xs, ys])

    def _select_from_mask(candidate_mask: np.ndarray) -> tuple[list[int], float]:
        morph_valid = np.zeros(len(daomag_table), dtype=bool)
        morph_relaxed_min = np.zeros(len(daomag_table), dtype=bool)
        for idx in np.flatnonzero(candidate_mask):
            xi = int(round(xs[idx]))
            yi = int(round(ys[idx]))
            if xi - half < 0 or xi + half >= nx or yi - half < 0 or yi + half >= ny:
                continue
            cutout = data[yi - half : yi + half + 1, xi - half : xi + half + 1]
            if cutout.shape != (stamp_size, stamp_size):
                continue
            strict_pix, relaxed_pix = validate_cutout_pixels(
                cutout,
                datamin=auto_params.datamin,
                datamax=auto_params.datamax,
                sky=auto_params.sky,
                sigma=auto_params.sigma,
                core_half=core_half,
            )
            if not relaxed_pix:
                continue

            sharpness, roundness = calculate_star_morphology(cutout)
            sharp_arr[idx] = sharpness
            round_arr[idx] = roundness
            if not (
                cfg.sharpness_range[0] <= sharpness <= cfg.sharpness_range[1]
                and abs(roundness) <= cfg.max_roundness
            ):
                continue

            if strict_pix:
                morph_valid[idx] = True
            else:
                morph_relaxed_min[idx] = True

        def _run_pool_selection(mask_pool: np.ndarray) -> tuple[list[int], float]:
            orig_p_idx = np.flatnonzero(mask_pool)
            orig_p_idx = orig_p_idx[np.argsort(fluxes[orig_p_idx])[::-1]]
            candidate_pools: list[np.ndarray] = []
            if len(orig_p_idx) >= 4:
                f_sub = fwhms[orig_p_idx]
                e_sub = ellips[orig_p_idx]
                med_fwhm = (
                    float(np.nanmedian(f_sub)) if np.any(np.isfinite(f_sub)) else float("nan")
                )
                mad_fwhm = (
                    max(float(mad_std(f_sub, ignore_nan=True)), 0.1 * med_fwhm, 0.25)
                    if np.isfinite(med_fwhm)
                    else 1.0
                )
                med_ellip = (
                    float(np.nanmedian(e_sub)) if np.any(np.isfinite(e_sub)) else float("nan")
                )
                mad_ellip = (
                    max(float(mad_std(e_sub, ignore_nan=True)), 0.05)
                    if np.isfinite(med_ellip)
                    else 1.0
                )

                fwhm_ok = (
                    (~np.isfinite(f_sub))
                    | (np.abs(f_sub - med_fwhm) <= cfg.fwhm_mad_sigma * mad_fwhm)
                    if np.isfinite(med_fwhm)
                    else np.ones(len(orig_p_idx), dtype=bool)
                )
                ellip_ok = (
                    (~np.isfinite(e_sub)) | (e_sub <= med_ellip + cfg.ellip_mad_sigma * mad_ellip)
                    if np.isfinite(med_ellip)
                    else np.ones(len(orig_p_idx), dtype=bool)
                )
                mad_mask = fwhm_ok & ellip_ok
                trimmed_p_idx = orig_p_idx[mad_mask]
                if len(trimmed_p_idx) >= 3:
                    candidate_pools.append(trimmed_p_idx)
                    if len(trimmed_p_idx) < len(orig_p_idx):
                        candidate_pools.append(orig_p_idx)
                else:
                    candidate_pools.append(orig_p_idx)
            else:
                candidate_pools.append(orig_p_idx)

            best_sel: list[int] = []
            best_sep = float(min_separation)
            for pool in candidate_pools:
                sel_idx = _select_isolated_candidates(
                    pool,
                    all_coords,
                    fluxes,
                    min_separation=min_separation,
                    max_stars=cfg.max_stars,
                    strict_neighbors=True,
                    cutout_half=half,
                    all_snr=snrs,
                    noise_flux_ratio=cfg.neighbor_noise_flux_ratio,
                    noise_min_snr=cfg.neighbor_noise_min_snr,
                )
                if len(sel_idx) < 3:
                    logger.warning(
                        "Strict isolation (r=%.1f px) yielded only %d PICK stars; "
                        "relaxing faint-wing neighbor check.",
                        min_separation,
                        len(sel_idx),
                    )
                    faint_sel = _select_isolated_candidates(
                        pool,
                        all_coords,
                        fluxes,
                        min_separation=min_separation,
                        max_stars=cfg.max_stars,
                        strict_neighbors=False,
                        neighbor_flux_ratio=0.1,
                        inner_exclusion=max(float(half), 2.0 * auto_params.fwhm),
                        cutout_half=half,
                        all_snr=snrs,
                        noise_flux_ratio=cfg.neighbor_noise_flux_ratio,
                        noise_min_snr=cfg.neighbor_noise_min_snr,
                    )
                    if len(faint_sel) > len(sel_idx):
                        sel_idx = faint_sel
                if len(sel_idx) > len(best_sel):
                    best_sel = sel_idx
                    best_sep = float(min_separation)
                if len(best_sel) >= 3:
                    return best_sel, best_sep

            for pool in candidate_pools:
                if len(pool) < 3:
                    continue
                relaxed_sep = min(float(min_separation), max(4.0, 2.0 * auto_params.fwhm))
                relaxed_inner = min(float(min_separation), max(3.0, 1.5 * auto_params.fwhm))
                logger.warning(
                    "Crowded field: relaxing PICK mutual separation to %.1f px for >=3 PSF stars.",
                    relaxed_sep,
                )
                crowd_sel = _select_isolated_candidates(
                    pool,
                    all_coords,
                    fluxes,
                    min_separation=relaxed_sep,
                    max_stars=cfg.max_stars,
                    strict_neighbors=False,
                    neighbor_flux_ratio=0.5,
                    inner_exclusion=relaxed_inner,
                    cutout_half=half,
                    all_snr=snrs,
                    noise_flux_ratio=cfg.neighbor_noise_flux_ratio,
                    noise_min_snr=cfg.neighbor_noise_min_snr,
                )
                if len(crowd_sel) > len(best_sel):
                    best_sel = crowd_sel
                    best_sep = relaxed_sep
                if len(best_sel) >= 3:
                    break
            return best_sel, best_sep

        sel_idx, applied_sep = _run_pool_selection(morph_valid)
        if len(sel_idx) < 3 and np.any(morph_relaxed_min):
            logger.warning(
                "Strict stamp min >= datamin yielded %d isolated PICK stars (<3); retrying with "
                "outer-corner noise dip fallback while enforcing core >= datamin.",
                len(sel_idx),
            )
            relaxed_sel, relaxed_sep = _run_pool_selection(morph_valid | morph_relaxed_min)
            if len(relaxed_sel) > len(sel_idx):
                sel_idx, applied_sep = relaxed_sel, relaxed_sep
        return sel_idx, applied_sep

    selected_idx, applied_sep = _select_from_mask(snr_valid)
    positive_snr_valid = base_valid & np.isfinite(snrs) & (snrs > 0)
    if len(selected_idx) < 3 and np.any(positive_snr_valid & ~snr_valid):
        logger.warning(
            "PICK yielded only %d star(s) with min_snr=%.1f; retrying with SNR > 0.",
            len(selected_idx),
            cfg.min_snr,
        )
        fallback_idx, fallback_sep = _select_from_mask(positive_snr_valid)
        if len(fallback_idx) > len(selected_idx):
            selected_idx, applied_sep = fallback_idx, fallback_sep

    pick_table = Table()
    if len(selected_idx) == 0:
        for col in PICK_CSV_COLUMNS:
            pick_table[col] = np.array([], dtype=int if col == "id" else float)
    else:
        sel = np.asarray(selected_idx, dtype=int)
        pick_table["id"] = (
            np.asarray(daomag_table["id"][sel], dtype=int)
            if "id" in daomag_table.colnames
            else sel + 1
        )
        pick_table["xcenter"] = xs[sel]
        pick_table["ycenter"] = ys[sel]
        pick_table["mag_inst"] = mags[sel]
        pick_table["mag_err"] = np.asarray(daomag_table["mag_err"][sel], dtype=float)
        pick_table["snr"] = snrs[sel]
        pick_table["aperture_sum_bkgsub"] = fluxes[sel]
        pick_table["fwhm"] = fwhms[sel]
        pick_table["ellipticity"] = ellips[sel]
        pick_table["sharpness"] = sharp_arr[sel]
        pick_table["roundness"] = round_arr[sel]
        pick_table["xcentroid"] = pick_table["xcenter"]
        pick_table["ycentroid"] = pick_table["ycenter"]

    pick_table.meta["stamp_size"] = stamp_size
    pick_table.meta["min_separation"] = applied_sep

    logger.info(
        "PICK selected %d clean PSF star(s) out of %d daomag sources "
        "(stamp=%d px, min_separation=%.1f px).",
        len(pick_table),
        len(daomag_table),
        stamp_size,
        applied_sep,
    )

    if output_base is not None:
        save_table_csv(
            pick_table,
            f"{output_base}_pick_psf_stars.csv",
            columns=PICK_CSV_COLUMNS,
            label="PICK PSF stars",
        )
        # Refresh aperture photometry plot with cyan PICK star highlights
        ap_r = daomag_table.meta.get("aperture_radius")
        plot_aperture_sources(
            data,
            daomag_table,
            fwhm=auto_params.fwhm,
            out_path=f"{output_base}_aperture_photometry_sources.png",
            pick_table=pick_table,
            aperture_radius=ap_r,
            title=f"Aperture Photometry Sources in {fits_label}",
        )

    return pick_table
