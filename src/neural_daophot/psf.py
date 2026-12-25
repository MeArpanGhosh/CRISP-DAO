"""Task 4 (PSF): spatially varying neural ePSF training, Photutils bridge, and single-pass fit."""

from __future__ import annotations

import inspect
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import photutils.psf as ppsf
import torch
from astropy.nddata import NDData
from astropy.nddata.utils import overlap_slices
from astropy.table import Table
from photutils.psf import GriddedPSFModel, extract_stars
from scipy.spatial import cKDTree

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import NeuralPSFConfig, PickConfig
from neural_daophot.diagnostics import plot_neural_epsf_diagnostic, plot_psf_results
from neural_daophot.io_utils import save_table_csv
from neural_daophot.neural_epsf import (
    InsufficientReferenceStarsError,
    NoValidatedPSFError,
    SpatialResidualPSF,
    build_neural_epsf,
    center_psf,
    configure_reproducibility,
    fourier_shift_2d,
    get_local_neural_psf,
    make_oversampled_moffat,
    measure_psf_core_offset,
    oversampled_psf_to_photutils_epsf,
    resolve_torch_device,
)
from neural_daophot.phot import calculate_flux_error, fluxes_to_mag_and_err
from neural_daophot.pick import calculate_star_morphology, validate_cutout_pixels

logger = logging.getLogger(__name__)

PSF_CSV_COLUMNS = [
    "xcenter",
    "ycenter",
    "mag_inst",
    "mag_err",
    "chi_squared",
    "sharpness",
    "snr",
    "flags",
]


@dataclass
class PSFResult:
    """Artifacts and fitted single-pass catalog returned by Task 4 (PSF)."""

    psf_table: Table
    psf_model: Any
    best_base_psf: np.ndarray
    best_model: SpatialResidualPSF
    best_central_psf: np.ndarray
    variance_map: np.ndarray | None
    info: dict[str, Any]
    stamp_size: int
    oversampling: int


def build_pixel_error_map(data: np.ndarray, auto_params: AutoParams) -> np.ndarray:
    """Compute per-pixel 1-sigma ADU uncertainty combining sky noise and source Poisson variance."""
    gain_safe = max(float(auto_params.gain), 1e-12)
    source_adu = np.maximum(np.nan_to_num(data, nan=auto_params.sky) - auto_params.sky, 0.0)
    variance = float(auto_params.sigma) ** 2 + source_adu / gain_safe
    return np.sqrt(np.maximum(variance, 1e-12))


def resolve_fit_box_size(fwhm: float, mult: float = 2.5) -> int:
    """Return an odd PSF fit-box dimension >= 5 px."""
    size = max(5, int(round(float(fwhm) * float(mult))))
    if size % 2 == 0:
        size += 1
    return size


# Photutils 3.x fatal fit flags (excludes bit 1 partial-box, 8 no_convergence, 16 no_covariance,
# and 32 param_near_bound; bit 8/16/32 gating is handled downstream).
FATAL_PHOTUTILS_FLAGS = 2 | 4 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096


def _extract_flags_array(tab: Table) -> np.ndarray | None:
    """Return integer Photutils `flags` array from `tab`, or `None` if absent."""
    if "flags" not in tab.colnames:
        return None
    col = tab["flags"]
    raw = col.filled(0) if hasattr(col, "filled") else col
    return np.asarray(raw, dtype=int)


def _connected_components_within_radius(coords: np.ndarray, radius: float) -> np.ndarray:
    """Group 2-D coordinates within `radius` in O(N log N) time and O(N) peak memory."""
    pts = np.asarray(coords, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)

    finite_mask = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    fin_idx = np.flatnonzero(finite_mask)
    labels = np.full(n, -1, dtype=int)

    def _assign_singletons(start_gid: int) -> np.ndarray:
        gid = start_gid
        for idx in np.flatnonzero(~finite_mask):
            labels[idx] = gid
            gid += 1
        return labels

    if len(fin_idx) == 0 or radius < 0 or not math.isfinite(float(radius)):
        for gid, idx in enumerate(range(n)):
            labels[idx] = gid
        return labels

    fpts = pts[fin_idx]
    if radius == 0:
        seen_exact: dict[tuple[float, float], int] = {}
        next_gid = 0
        for pos_i, orig_i in enumerate(fin_idx):
            key = (float(fpts[pos_i, 0]), float(fpts[pos_i, 1]))
            gid = seen_exact.get(key)
            if gid is None:
                gid = next_gid
                seen_exact[key] = gid
                next_gid += 1
            labels[orig_i] = gid
        return _assign_singletons(next_gid)

    r_val = float(radius)
    # Square cells of side r / sqrt(2.0001) ensure every intra-cell pair has distance < r_val
    h = r_val / math.sqrt(2.0001)
    origin = np.min(fpts, axis=0)
    scaled = (fpts - origin) / h
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled)) >= 1e15:
        # Coordinate dynamic range overflows integer cell buckets: run exact cKDTree BFS
        unique_map: dict[tuple[float, float], list[int]] = {}
        for pos_i, orig_i in enumerate(fin_idx):
            key = (float(fpts[pos_i, 0]), float(fpts[pos_i, 1]))
            unique_map.setdefault(key, []).append(int(orig_i))
        u_keys = list(unique_map.keys())
        u_pts = np.asarray(u_keys, dtype=np.float64)
        u_tree = cKDTree(u_pts)
        visited = [False] * len(u_pts)
        next_gid = 0
        for start_u in range(len(u_pts)):
            if visited[start_u]:
                continue
            visited[start_u] = True
            stack = [start_u]
            while stack:
                cur_u = stack.pop()
                for orig_row in unique_map[u_keys[cur_u]]:
                    labels[orig_row] = next_gid
                for nbr_u in u_tree.query_ball_point(u_pts[cur_u], r=r_val):
                    if not visited[nbr_u]:
                        visited[nbr_u] = True
                        stack.append(nbr_u)
            next_gid += 1
        return _assign_singletons(next_gid)

    cell_ix = np.floor(scaled[:, 0]).astype(np.int64)
    cell_iy = np.floor(scaled[:, 1]).astype(np.int64)
    order = np.lexsort((cell_iy, cell_ix))
    sx = cell_ix[order]
    sy = cell_iy[order]

    boundaries = np.flatnonzero((sx[1:] != sx[:-1]) | (sy[1:] != sy[:-1])) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))
    n_cells = len(starts)

    cell_pts: list[np.ndarray] = []
    cell_bbox: list[tuple[float, float, float, float]] = []
    cell_map: dict[tuple[int, int], int] = {}
    cell_keys: list[tuple[int, int]] = []
    for cid in range(n_cells):
        pos_slice = order[starts[cid] : ends[cid]]
        c_pts = fpts[pos_slice]
        cell_pts.append(c_pts)
        cell_bbox.append(
            (
                float(np.min(c_pts[:, 0])),
                float(np.max(c_pts[:, 0])),
                float(np.min(c_pts[:, 1])),
                float(np.max(c_pts[:, 1])),
            )
        )
        key = (int(sx[starts[cid]]), int(sy[starts[cid]]))
        cell_map[key] = cid
        cell_keys.append(key)

    parent = list(range(n_cells))
    rank = [0] * n_cells

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    def _cells_touch(cid1: int, cid2: int) -> bool:
        b1, b2 = cell_bbox[cid1], cell_bbox[cid2]
        min_dx = max(0.0, b2[0] - b1[1], b1[0] - b2[1])
        min_dy = max(0.0, b2[2] - b1[3], b1[2] - b2[3])
        if math.hypot(min_dx, min_dy) > r_val:
            return False
        max_dx = max(abs(b2[1] - b1[0]), abs(b1[1] - b2[0]))
        max_dy = max(abs(b2[3] - b1[2]), abs(b1[3] - b2[2]))
        if math.hypot(max_dx, max_dy) <= r_val:
            return True
        p1, p2 = cell_pts[cid1], cell_pts[cid2]
        small, large = (p1, p2) if len(p1) <= len(p2) else (p2, p1)
        tree_s = cKDTree(small)
        chunk = 1024
        for off in range(0, len(large), chunk):
            dists, _ = tree_s.query(large[off : off + chunk], k=1)
            if np.any(dists <= r_val):
                return True
        return False

    forward_offsets = (
        (0, 1),
        (0, 2),
        (1, -2),
        (1, -1),
        (1, 0),
        (1, 1),
        (1, 2),
        (2, -2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    )
    for cid1, (ix1, iy1) in enumerate(cell_keys):
        for dx, dy in forward_offsets:
            cid2 = cell_map.get((ix1 + dx, iy1 + dy))
            if cid2 is None or _find(cid1) == _find(cid2):
                continue
            if _cells_touch(cid1, cid2):
                _union(cid1, cid2)

    root_to_gid: dict[int, int] = {}
    next_gid = 0
    for cid in range(n_cells):
        root = _find(cid)
        gid = root_to_gid.get(root)
        if gid is None:
            gid = next_gid
            root_to_gid[root] = gid
            next_gid += 1
        orig_rows = fin_idx[order[starts[cid] : ends[cid]]]
        labels[orig_rows] = gid

    return _assign_singletons(next_gid)


def prepare_fit_inputs(
    daomag_table: Table,
    image_shape: tuple[int, int],
    fit_size: int,
    stage_name: str = "PSF",
    data: np.ndarray | None = None,
    grouping_radius: float | None = None,
    min_fit_snr: float | None = 1.0,
) -> Table:
    """Filter invalid/low-SNR, edge, and underdetermined sources into initial fit guesses."""
    if len(daomag_table) == 0:
        return Table(
            {
                "x_0": np.array([], dtype=float),
                "y_0": np.array([], dtype=float),
                "flux_0": np.array([], dtype=float),
            }
        )

    height, width = image_shape
    edge_margin = fit_size // 2 + 1
    xs = np.asarray(daomag_table["xcenter"], dtype=float)
    ys = np.asarray(daomag_table["ycenter"], dtype=float)

    phot_ok = np.ones(len(daomag_table), dtype=bool)
    raw_flux_col = (
        "aperture_sum_bkgsub"
        if "aperture_sum_bkgsub" in daomag_table.colnames
        else ("flux" if "flux" in daomag_table.colnames else None)
    )
    if raw_flux_col is not None:
        raw_flux_all = np.asarray(daomag_table[raw_flux_col], dtype=float)
        phot_ok &= np.isfinite(raw_flux_all) & (raw_flux_all > 0.0)
    if "mag_inst" in daomag_table.colnames:
        phot_ok &= np.isfinite(np.asarray(daomag_table["mag_inst"], dtype=float))
    if "snr" in daomag_table.colnames and min_fit_snr is not None and float(min_fit_snr) > 0.0:
        snr_all = np.asarray(daomag_table["snr"], dtype=float)
        phot_ok &= np.isfinite(snr_all) & (snr_all >= float(min_fit_snr))
    n_phot_rejected = int(np.sum(~phot_ok))
    if n_phot_rejected > 0:
        logger.info(
            "%s: pre-filtered %d invalid/negative-flux/low-SNR PHOT source(s) (min_fit_snr=%s).",
            stage_name,
            n_phot_rejected,
            min_fit_snr,
        )

    valid_mask = (
        phot_ok
        & np.isfinite(xs)
        & np.isfinite(ys)
        & (xs > edge_margin)
        & (xs < width - edge_margin)
        & (ys > edge_margin)
        & (ys < height - edge_margin)
    )
    if data is not None:
        fitshape = (int(fit_size), int(fit_size))
        for idx in np.flatnonzero(valid_mask):
            try:
                slc_y, slc_x = overlap_slices(
                    (height, width), fitshape, (float(ys[idx]), float(xs[idx])), mode="trim"
                )[0]
            except Exception:
                valid_mask[idx] = False
                continue
            if int(np.sum(np.isfinite(data[slc_y, slc_x]))) < 3:
                valid_mask[idx] = False
        if grouping_radius is not None and grouping_radius > 0 and np.sum(valid_mask) > 1:
            surv_idx = np.flatnonzero(valid_mask)
            coords = np.column_stack([xs[surv_idx], ys[surv_idx]])
            labels = _connected_components_within_radius(coords, float(grouping_radius))
            counts = np.bincount(labels)
            members_by_comp: dict[int, list[int]] = {}
            for pos_i, cid in enumerate(labels):
                c_int = int(cid)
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
                    rel_y, rel_x = np.nonzero(np.isfinite(data[slc_y, slc_x]))
                    for ry, rx in zip(rel_y, rel_x, strict=False):
                        unique_pixels.add((y0 + int(ry), x0 + int(rx)))
                n_unique = len(unique_pixels)
                if n_unique < 3 * k:
                    logger.warning(
                        "%s: excluding underdetermined grouped sources (%d sources share only "
                        "%d finite pixels < %d parameters).",
                        stage_name,
                        k,
                        n_unique,
                        3 * k,
                    )
                    valid_mask[surv_idx[members]] = False
    n_excluded = int(np.sum(phot_ok & ~valid_mask))
    if n_excluded > 0:
        logger.info(
            "%s: excluding %d edge/masked source(s) within %d px of frame boundary.",
            stage_name,
            n_excluded,
            edge_margin,
        )
        print(
            f"{stage_name}: excluding {n_excluded} edge/masked source(s) within "
            f"{edge_margin} px of the frame edge"
        )

    fit_sources = daomag_table[valid_mask]
    init_guesses = Table()
    if len(fit_sources) == 0:
        init_guesses["x_0"] = np.array([], dtype=float)
        init_guesses["y_0"] = np.array([], dtype=float)
        init_guesses["flux_0"] = np.array([], dtype=float)
        return init_guesses

    flux_col = "aperture_sum_bkgsub" if "aperture_sum_bkgsub" in fit_sources.colnames else "flux"
    raw_flux = np.asarray(fit_sources[flux_col], dtype=float)
    init_guesses["x_0"] = np.asarray(fit_sources["xcenter"], dtype=float)
    init_guesses["y_0"] = np.asarray(fit_sources["ycenter"], dtype=float)
    init_guesses["flux_0"] = np.where(np.isfinite(raw_flux) & (raw_flux > 1.0), raw_flux, 1.0)
    return init_guesses


def build_static_photutils_model(epsf_data: np.ndarray, oversampling: int):
    """Build a static Photutils PSF model supporting both Photutils 2.x and 1.x."""
    if hasattr(ppsf, "ImagePSF"):
        try:
            return ppsf.ImagePSF(data=epsf_data, oversampling=int(oversampling))
        except TypeError:
            return ppsf.ImagePSF(
                data=epsf_data,
                flux=1.0,
                x_0=0.0,
                y_0=0.0,
                oversampling=int(oversampling),
            )
    if hasattr(ppsf, "FittableImageModel"):
        return ppsf.FittableImageModel(data=epsf_data, oversampling=int(oversampling))
    raise ImportError(
        "Installed Photutils version provides neither ImagePSF nor FittableImageModel."
    )


def _split_oversized_component(
    coords: np.ndarray,
    members: np.ndarray,
    cap: int,
) -> list[np.ndarray]:
    """Recursively bisect an oversized group along its PCA major axis until all <= `cap`."""
    if len(members) <= cap:
        return [members]

    pts = np.asarray(coords[members], dtype=np.float64)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    if float(np.ptp(centered[:, 0])) < 1e-12 and float(np.ptp(centered[:, 1])) < 1e-12:
        return [members[start : start + cap] for start in range(0, len(members), cap)]

    cov = centered.T @ centered
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    proj_major = centered @ major
    proj_minor = centered @ minor
    order = np.lexsort((members, proj_minor, proj_major))
    ordered = members[order]
    mid = len(ordered) // 2
    return _split_oversized_component(coords, ordered[:mid], cap) + _split_oversized_component(
        coords, ordered[mid:], cap
    )


def build_safe_source_grouper(grouping_radius: float, max_group_size: int | None = None):
    """Build O(N log N) sparse SourceGrouper with optional PCA bisection cap on group size."""

    class _CompatSourceGrouper(ppsf.SourceGrouper):
        def __call__(self, x, y):
            x_arr = np.atleast_1d(np.asarray(x, dtype=float))
            y_arr = np.atleast_1d(np.asarray(y, dtype=float))
            if x_arr.shape != y_arr.shape:
                raise ValueError("x and y must have the same shape.")
            n = len(x_arr)
            if n == 0:
                return np.array([], dtype=int)
            if n == 1:
                return np.array([1], dtype=int)
            coords = np.column_stack([x_arr, y_arr])
            labels = _connected_components_within_radius(coords, float(self.min_separation))
            if max_group_size is not None and int(max_group_size) >= 1:
                cap = int(max_group_size)
                counts = np.bincount(labels)
                if np.any(counts > cap):
                    new_labels = np.full(n, -1, dtype=int)
                    next_gid = 0
                    for cid in np.unique(labels):
                        members = np.flatnonzero(labels == cid)
                        if len(members) <= cap:
                            new_labels[members] = next_gid
                            next_gid += 1
                            continue
                        for sub in _split_oversized_component(coords, members, cap):
                            new_labels[sub] = next_gid
                            next_gid += 1
                    labels = new_labels
            return np.asarray(labels + 1, dtype=int)

    return _CompatSourceGrouper(min_separation=float(grouping_radius))


def assign_bounded_group_ids(
    init_tbl: Table,
    grouper: Any,
    *,
    stage_label: str,
    max_group_size: int | None = None,
    fitter_maxiters: int | None = None,
) -> Table:
    """Compute bounded `group_id`s on `init_tbl` and log group size summary before fitting."""
    out = init_tbl.copy()
    if len(out) == 0:
        out["group_id"] = np.array([], dtype=int)
        return out
    x_col = next((c for c in ("x_init", "x_0", "xcenter") if c in out.colnames), None)
    y_col = next((c for c in ("y_init", "y_0", "ycenter") if c in out.colnames), None)
    if x_col is None or y_col is None:
        return out
    group_ids = np.asarray(grouper(out[x_col], out[y_col]), dtype=int)
    out["group_id"] = group_ids
    g_sizes = np.bincount(group_ids)[1:]
    n_groups = int(np.unique(group_ids).size)
    obs_max = int(np.max(g_sizes)) if g_sizes.size > 0 else 0
    obs_p95 = float(np.percentile(g_sizes, 95)) if g_sizes.size > 0 else 0.0
    logger.info(
        "%s: fitting %d source(s) across %d group(s) "
        "(max=%d, p95=%.1f, cap=%s, fitter_maxiters=%s).",
        stage_label,
        len(out),
        n_groups,
        obs_max,
        obs_p95,
        max_group_size,
        fitter_maxiters,
    )
    return out


def build_psf_photometry_fitter(
    psf_model: Any,
    fitshape: tuple[int, int],
    grouper: Any,
    aperture_radius: float,
    stamp_size: int,
    *,
    xy_bounds: float | None = None,
    max_group_size: int | None = None,
    fitter_maxiters: int | None = None,
    psf_photometry_cls: Any | None = None,
) -> Any:
    """Instantiate Photutils `PSFPhotometry` compatibly across 1.9 / 2.x / 3.x."""
    target_cls = psf_photometry_cls if psf_photometry_cls is not None else ppsf.PSFPhotometry
    sig_params = inspect.signature(target_cls).parameters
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
    if "xy_bounds" in sig_params and xy_bounds is not None:
        kwargs["xy_bounds"] = float(xy_bounds)
    if "fitter_maxiters" in sig_params and fitter_maxiters is not None:
        kwargs["fitter_maxiters"] = int(fitter_maxiters)
    if "group_warning_threshold" in sig_params and max_group_size is not None:
        kwargs["group_warning_threshold"] = max(25, int(max_group_size))
    return target_cls(**kwargs)


def _sinc_upsample_for_photutils(psf_1x: np.ndarray, bridge_ovs: int = 5) -> np.ndarray:
    """Sinc-upsample a 1x-sampled ePSF with nonnegative response for Photutils."""
    arr = np.asarray(psf_1x, dtype=np.float64)
    padded = np.pad(arr, pad_width=4, mode="constant", constant_values=0.0)
    grid = np.zeros((padded.shape[0] * bridge_ovs, padded.shape[1] * bridge_ovs), dtype=np.float64)
    offsets = (np.arange(bridge_ovs, dtype=np.float64) - (bridge_ovs - 1) / 2.0) / float(bridge_ovs)
    for iy, dy in enumerate(offsets):
        for ix, dx in enumerate(offsets):
            grid[iy::bridge_ovs, ix::bridge_ovs] = np.clip(
                fourier_shift_2d(padded, -dy, -dx), 0.0, None
            )
    return np.ascontiguousarray(grid, dtype=np.float64)


def build_photutils_psf_model(
    best_base_psf: np.ndarray,
    best_model: SpatialResidualPSF,
    image_shape: tuple[int, int],
    oversampling: int,
    grid_size: int = 5,
    static_psf: bool = False,
    device: str | None = None,
):
    """Bridge the neural ePSF to Photutils GriddedPSFModel (or ImagePSF when static)."""
    ny, nx = image_shape
    bridge_ovs = 5 if int(oversampling) <= 1 else int(oversampling)

    def _to_epsf(over_arr: np.ndarray) -> np.ndarray:
        if int(oversampling) <= 1:
            return _sinc_upsample_for_photutils(over_arr, bridge_ovs=bridge_ovs)
        return oversampled_psf_to_photutils_epsf(over_arr, bridge_ovs)

    def _center_local(over_arr: np.ndarray) -> tuple[np.ndarray, float]:
        if int(oversampling) <= 1:
            sx, sy = measure_psf_core_offset(over_arr, oversampling=1)
            centered = center_psf(over_arr, oversampling=1)
            return centered, float(math.hypot(sx, sy))
        sx, sy = measure_psf_core_offset(over_arr, oversampling=bridge_ovs)
        centered = center_psf(over_arr, oversampling=bridge_ovs)
        return centered, float(math.hypot(sx, sy)) / float(bridge_ovs)

    if static_psf:
        central = get_local_neural_psf(
            best_model, best_base_psf, nx / 2.0, ny / 2.0, nx, ny, device=device
        )
        central, det_shift = _center_local(central)
        logger.info("Static neural ePSF core zero-centered (shift=%.4f px).", det_shift)
        return build_static_photutils_model(_to_epsf(central), bridge_ovs)

    n_grid = max(int(grid_size), 2)
    x_nodes = np.linspace(0.0, float(max(nx - 1, 1)), n_grid)
    y_nodes = np.linspace(0.0, float(max(ny - 1, 1)), n_grid)

    grid_xypos = []
    epsf_stack = []
    max_det_shift = 0.0
    for gy in y_nodes:
        for gx in x_nodes:
            local_over = get_local_neural_psf(
                best_model, best_base_psf, float(gx), float(gy), nx, ny, device=device
            )
            local_over, det_shift = _center_local(local_over)
            max_det_shift = max(max_det_shift, det_shift)
            epsf_stack.append(_to_epsf(local_over))
            grid_xypos.append((float(gx), float(gy)))

    logger.info(
        "Gridded neural ePSF (%dx%d) core zero-centered (max core shift=%.4f px).",
        n_grid,
        n_grid,
        max_det_shift,
    )

    nddata = NDData(
        data=np.asarray(epsf_stack, dtype=np.float64),
        meta={"grid_xypos": grid_xypos, "oversampling": bridge_ovs},
    )
    return GriddedPSFModel(nddata)


def normalize_photutils_result_columns(result_tab: Table) -> Table:
    """Normalize Photutils output coordinate column names to xcenter / ycenter."""
    out = result_tab.copy()
    if "x_fit" in out.colnames and "xcenter" not in out.colnames:
        out.rename_column("x_fit", "xcenter")
    if "y_fit" in out.colnames and "ycenter" not in out.colnames:
        out.rename_column("y_fit", "ycenter")
    return out


def populate_psf_catalog_metrics(
    result_tab: Table,
    data: np.ndarray,
    psf_model: Any,
    auto_params: AutoParams,
    fit_size: int,
    zero_point: float,
    residual_image: np.ndarray | None = None,
) -> Table:
    """Compute chi-squared, DAOPHOT sharpness, CCD flux errors, magnitudes, and SNR."""
    ny, nx = data.shape
    n_sources = len(result_tab)
    chi_sq = np.full(n_sources, np.nan, dtype=float)
    sharpness = np.full(n_sources, np.nan, dtype=float)
    half = fit_size // 2
    gain_safe = max(float(auto_params.gain), 1e-12)

    has_reduced_chi2 = "reduced_chi2" in result_tab.colnames
    has_x_init = "x_init" in result_tab.colnames and "y_init" in result_tab.colnames
    xf_arr = np.asarray(result_tab["xcenter"], dtype=float)
    yf_arr = np.asarray(result_tab["ycenter"], dtype=float)
    ff_arr = np.asarray(result_tab["flux_fit"], dtype=float)
    accepted_fit = np.isfinite(xf_arr) & np.isfinite(yf_arr) & np.isfinite(ff_arr) & (ff_arr > 0)
    flags_arr = _extract_flags_array(result_tab)
    if flags_arr is not None:
        accepted_fit &= (flags_arr & FATAL_PHOTUTILS_FLAGS) == 0

    for i, row in enumerate(result_tab):
        xc = float(row["xcenter"])
        yc = float(row["ycenter"])
        flux_fit = float(row["flux_fit"])
        if not (np.isfinite(xc) and np.isfinite(yc) and np.isfinite(flux_fit)):
            continue

        chi_done = False
        if has_reduced_chi2:
            rchi2 = float(row["reduced_chi2"])
            if np.isfinite(rchi2):
                chi_sq[i] = rchi2
                chi_done = True

        x_box_c = float(row["x_init"]) if has_x_init and np.isfinite(row["x_init"]) else xc
        y_box_c = float(row["y_init"]) if has_x_init and np.isfinite(row["y_init"]) else yc
        if not chi_done:
            try:
                slc_y, slc_x = overlap_slices(
                    (ny, nx), (int(fit_size), int(fit_size)), (y_box_c, x_box_c), mode="trim"
                )[0]
                by0 = int(slc_y.start or 0)
                by1 = int((slc_y.stop or ny) - 1)
                bx0 = int(slc_x.start or 0)
                bx1 = int((slc_x.stop or nx) - 1)
            except Exception:
                bx0, bx1, by0, by1 = 0, -1, 0, -1
            if bx0 < bx1 and by0 < by1:
                y_bg, x_bg = np.mgrid[by0 : by1 + 1, bx0 : bx1 + 1]
                mod_box = np.asarray(psf_model.evaluate(x_bg, y_bg, flux_fit, xc, yc), dtype=float)
                if residual_image is not None and bool(accepted_fit[i]):
                    res_box = residual_image[by0 : by1 + 1, bx0 : bx1 + 1]
                else:
                    res_box = (data[by0 : by1 + 1, bx0 : bx1 + 1] - auto_params.sky) - mod_box
                valid_pix = np.isfinite(res_box) & np.isfinite(mod_box)
                dof = int(np.sum(valid_pix)) - 3
                if dof > 0:
                    data_box = data[by0 : by1 + 1, bx0 : bx1 + 1]
                    var_box = (
                        float(auto_params.sigma) ** 2
                        + np.maximum(
                            np.nan_to_num(data_box, nan=auto_params.sky) - auto_params.sky, 0.0
                        )
                        / gain_safe
                    )
                    chi_sq[i] = float(
                        np.sum((res_box[valid_pix] ** 2) / np.maximum(var_box[valid_pix], 1e-12))
                        / dof
                    )

        if not bool(accepted_fit[i]):
            continue

        xi, yi = int(round(xc)), int(round(yc))
        x_min, x_max = max(0, xi - half), min(nx - 1, xi + half)
        y_min, y_max = max(0, yi - half), min(ny - 1, yi + half)
        if x_min >= x_max or y_min >= y_max:
            continue

        img_cutout = data[y_min : y_max + 1, x_min : x_max + 1]
        y_grid, x_grid = np.mgrid[y_min : y_max + 1, x_min : x_max + 1]
        model_cutout = np.asarray(psf_model.evaluate(x_grid, y_grid, flux_fit, xc, yc), dtype=float)

        if residual_image is not None:
            resid_cutout = residual_image[y_min : y_max + 1, x_min : x_max + 1]
            # Reconstruct deblended single-star stamp when residual_image subtracts neighbors
            star_cutout = resid_cutout + model_cutout
        else:
            star_cutout = img_cutout - auto_params.sky

        if (
            star_cutout.shape == (fit_size, fit_size)
            and star_cutout.shape[0] >= 5
            and np.all(np.isfinite(star_cutout))
        ):
            sharp, _ = calculate_star_morphology(
                star_cutout, border=min(3, star_cutout.shape[0] // 3)
            )
            sharpness[i] = sharp

    result_tab["chi_squared"] = chi_sq
    result_tab["sharpness"] = sharpness

    psf_flux = np.asarray(result_tab["flux_fit"], dtype=float)
    effective_area = np.pi * (float(auto_params.fwhm) ** 2)
    fallback_err = calculate_flux_error(
        flux=psf_flux,
        bkg_sum=float(auto_params.sky) * effective_area,
        bkg_std=float(auto_params.sigma),
        area=effective_area,
        gain=auto_params.gain,
        readnoise=auto_params.readnoise,
    )
    err_col = (
        "flux_err"
        if "flux_err" in result_tab.colnames
        else ("flux_unc" if "flux_unc" in result_tab.colnames else None)
    )
    if err_col is not None:
        fitted_err = np.asarray(result_tab[err_col], dtype=float)
        use_fitted = np.isfinite(fitted_err) & (fitted_err > 0)
        psf_flux_err = np.where(use_fitted, fitted_err, fallback_err)
    else:
        psf_flux_err = fallback_err.copy()

    if flags_arr is not None:
        # Bit 16 (no_covariance): keep valid flux/mag_inst intact, but do not synthesize errors.
        no_cov = (flags_arr & 16) != 0
        if np.any(no_cov):
            psf_flux_err = np.asarray(psf_flux_err, dtype=float).copy()
            psf_flux_err[no_cov] = np.nan

    mag_inst, mag_err, snr = fluxes_to_mag_and_err(psf_flux, psf_flux_err, zero_point=zero_point)
    if flags_arr is not None:
        suspect = (flags_arr & FATAL_PHOTUTILS_FLAGS) != 0
        if np.any(suspect):
            mag_inst = mag_inst.copy()
            mag_err = mag_err.copy()
            snr = snr.copy()
            mag_inst[suspect] = np.nan
            mag_err[suspect] = np.nan
            snr[suspect] = np.nan

    result_tab["flux_err"] = psf_flux_err
    result_tab["mag_inst"] = mag_inst
    result_tab["mag_err"] = mag_err
    result_tab["snr"] = snr
    return result_tab


def build_accepted_residual_image(
    image_sub: np.ndarray,
    res_tab: Table,
    psf_model: Any,
    resid_dim: int,
    fallback_residual: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return residual image subtracting only accepted positive-flux fits (skip negative ones)."""
    if len(res_tab) == 0:
        return (
            np.asarray(fallback_residual, dtype=np.float64)
            if fallback_residual is not None
            else np.asarray(image_sub, dtype=np.float64).copy()
        )
    x_col = (
        "x_fit"
        if "x_fit" in res_tab.colnames
        else ("xcenter" if "xcenter" in res_tab.colnames else "x_0")
    )
    y_col = (
        "y_fit"
        if "y_fit" in res_tab.colnames
        else ("ycenter" if "ycenter" in res_tab.colnames else "y_0")
    )
    f_col = "flux_fit" if "flux_fit" in res_tab.colnames else "flux_0"
    xf = np.asarray(res_tab[x_col], dtype=float)
    yf = np.asarray(res_tab[y_col], dtype=float)
    ff = np.asarray(res_tab[f_col], dtype=float)
    accepted = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(ff) & (ff > 0)
    flags_arr = _extract_flags_array(res_tab)
    if flags_arr is not None:
        accepted &= (flags_arr & FATAL_PHOTUTILS_FLAGS) == 0
    if np.all(accepted) and fallback_residual is not None:
        return np.asarray(fallback_residual, dtype=np.float64)

    resid = np.asarray(image_sub, dtype=np.float64).copy()
    box_shape = (int(resid_dim), int(resid_dim))
    for i in np.flatnonzero(accepted):
        try:
            slc_y, slc_x = overlap_slices(
                resid.shape, box_shape, (float(yf[i]), float(xf[i])), mode="trim"
            )[0]
        except Exception:
            continue
        gy, gx = np.mgrid[slc_y, slc_x]
        resid[slc_y, slc_x] -= np.asarray(
            psf_model.evaluate(gx, gy, float(ff[i]), float(xf[i]), float(yf[i])),
            dtype=np.float64,
        )
    return resid


def resolve_residual_box_size(psf_model: Any, stamp_size: int, fit_size: int) -> int:
    """Compute an odd subtraction box size covering the bridged PSF model's full support."""
    resid_dim = max(int(stamp_size) + 4, int(fit_size))
    model_data = getattr(psf_model, "data", None)
    if model_data is not None and getattr(model_data, "ndim", 0) >= 2:
        ovs = getattr(psf_model, "oversampling", 1)
        try:
            ovs_scalar = float(np.max(ovs))
        except (TypeError, ValueError):
            ovs_scalar = 1.0
        support_px = int(math.ceil(max(model_data.shape[-2:]) / max(ovs_scalar, 1.0))) + 4
        resid_dim = max(resid_dim, support_px)
    if resid_dim % 2 == 0:
        resid_dim += 1
    return resid_dim


def _run_single_pass_photutils(
    image_sub: np.ndarray,
    error_map: np.ndarray,
    psf_model: Any,
    init_guesses: Table,
    grouping_radius: float,
    fit_size: int,
    aperture_radius: float,
    stamp_size: int,
    fwhm: float = 3.0,
    max_group_size: int = 8,
    fitter_maxiters: int = 200,
) -> tuple[Table, np.ndarray | None]:
    """Run single-pass PSF photometry and return results plus joint residual image."""
    fitshape = (fit_size, fit_size)
    nan_mask = ~np.isfinite(image_sub)
    has_nans = bool(np.any(nan_mask))
    if hasattr(ppsf, "PSFPhotometry") and hasattr(ppsf, "SourceGrouper"):
        grouper = build_safe_source_grouper(grouping_radius, max_group_size=max_group_size)
        xy_bound = max(2.0, 0.75 * float(fwhm))
        runner = build_psf_photometry_fitter(
            psf_model=psf_model,
            fitshape=fitshape,
            grouper=grouper,
            aperture_radius=aperture_radius,
            stamp_size=stamp_size,
            xy_bounds=xy_bound,
            max_group_size=max_group_size,
            fitter_maxiters=fitter_maxiters,
        )
        modern_init = init_guesses.copy()
        if "flux_0" in modern_init.colnames and "flux_init" not in modern_init.colnames:
            modern_init.rename_column("flux_0", "flux_init")
        modern_init = assign_bounded_group_ids(
            modern_init,
            grouper,
            stage_label="PSF",
            max_group_size=max_group_size,
            fitter_maxiters=fitter_maxiters,
        )
        t0 = time.perf_counter()
        res = runner(
            image_sub,
            mask=nan_mask if has_nans else None,
            error=error_map,
            init_params=modern_init,
        )
        elapsed = time.perf_counter() - t0
        logger.info("PSF: PSFPhotometry completed in %.2fs (%d source(s)).", elapsed, len(res))
        resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
        raw_residual = runner.make_residual_image(image_sub, psf_shape=(resid_dim, resid_dim))
        residual_image = build_accepted_residual_image(
            image_sub, res, psf_model, resid_dim, fallback_residual=raw_residual
        )
        return res, residual_image

    if hasattr(ppsf, "BasicPSFPhotometry") and hasattr(ppsf, "DAOGroup"):
        from astropy.modeling.fitting import LevMarLSQFitter

        logger.warning(
            "Photutils BasicPSFPhotometry fallback does not support pixel error weighting."
        )
        grouper = ppsf.DAOGroup(crit_separation=float(grouping_radius))
        runner = ppsf.BasicPSFPhotometry(
            group_maker=grouper,
            bkg_estimator=None,
            psf_model=psf_model,
            fitter=LevMarLSQFitter(),
            fitshape=fitshape,
            finder=None,
            aperture_radius=max(1, int(round(aperture_radius))),
        )
        call_sig = inspect.signature(runner.__call__).parameters
        if has_nans and "mask" in call_sig:
            res = runner(image=image_sub, init_guesses=init_guesses, mask=nan_mask)
        else:
            res = runner(image=image_sub, init_guesses=init_guesses)
        resid_dim = resolve_residual_box_size(psf_model, stamp_size, fit_size)
        # Rebuild legacy residual across full resid_dim (BasicPSFPhotometry clips to fitshape)
        resid = build_accepted_residual_image(
            image_sub, res, psf_model, resid_dim, fallback_residual=None
        )
        return res, resid

    raise ImportError("Compatible Photutils PSFPhotometry / BasicPSFPhotometry class not found.")


def run_psf(
    data: np.ndarray,
    daomag_table: Table,
    pick_table: Table,
    auto_params: AutoParams,
    psf_config: NeuralPSFConfig | None = None,
    pick_config: PickConfig | None = None,
    output_base: str | None = None,
) -> PSFResult:
    """Execute Task 4 (PSF): train neural spatially varying ePSF and run single-pass fit."""
    cfg = psf_config or NeuralPSFConfig()
    p_cfg = pick_config or PickConfig()
    device = resolve_torch_device(cfg.device)
    configure_reproducibility(cfg.seed, device=device)

    stamp_size = (
        int(cfg.stamp_size)
        if cfg.stamp_size is not None
        else int(pick_table.meta.get("stamp_size") or p_cfg.resolve_stamp_size(auto_params.fwhm))
    )
    if stamp_size % 2 == 0:
        stamp_size += 1

    if len(pick_table) < 3:
        raise RuntimeError(f"PSF task requires >=3 PICK reference stars; found {len(pick_table)}.")

    # Extract star cutouts at integer-rounded centers while tracking original subpixel coords
    star_cat = Table()
    star_cat["id"] = np.arange(len(pick_table), dtype=int)
    star_cat["x"] = [int(round(float(v))) for v in pick_table["xcenter"]]
    star_cat["y"] = [int(round(float(v))) for v in pick_table["ycenter"]]
    x_orig_arr = np.asarray(pick_table["xcenter"], dtype=float)
    y_orig_arr = np.asarray(pick_table["ycenter"], dtype=float)
    star_cat["x_orig"] = x_orig_arr
    star_cat["y_orig"] = y_orig_arr
    # Extract raw cutouts so reference fits include full sky shot noise in variance weights
    extracted = extract_stars(NDData(data), star_cat, size=stamp_size)
    strict_stars: list[np.ndarray] = []
    strict_coords: list[tuple[float, float]] = []
    relaxed_stars: list[np.ndarray] = []
    relaxed_coords: list[tuple[float, float]] = []
    pick_stamp = pick_table.meta.get("stamp_size")
    stamp_changed = pick_stamp is None or int(pick_stamp) != int(stamp_size)
    core_half = min(stamp_size // 2, max(2, int(round(1.5 * auto_params.fwhm))))
    half_stamp = stamp_size // 2
    cat_coords: np.ndarray | None = None
    cat_tree: cKDTree | None = None
    stamp_search_r = float(np.hypot(half_stamp + 1.0, half_stamp + 1.0))
    if stamp_changed and len(daomag_table) > 0:
        cx_all = np.asarray(daomag_table["xcenter"], dtype=float)
        cy_all = np.asarray(daomag_table["ycenter"], dtype=float)
        c_ok = np.isfinite(cx_all) & np.isfinite(cy_all)
        if np.any(c_ok):
            cat_coords = np.column_stack([cx_all[c_ok], cy_all[c_ok]])
            cat_tree = cKDTree(cat_coords)

    for star_obj in extracted:
        arr = np.asarray(star_obj.data, dtype=np.float32)
        if arr.shape != (stamp_size, stamp_size) or not np.all(np.isfinite(arr)):
            continue
        strict_pix, relaxed_pix = validate_cutout_pixels(
            arr,
            datamin=auto_params.datamin,
            datamax=auto_params.datamax,
            sky=auto_params.sky,
            sigma=auto_params.sigma,
            core_half=core_half,
        )
        if not relaxed_pix:
            continue
        row_id = getattr(star_obj, "id_label", None)
        if row_id is not None and 0 <= int(row_id) < len(x_orig_arr):
            coord_pair = (float(x_orig_arr[int(row_id)]), float(y_orig_arr[int(row_id)]))
        else:
            cx, cy = star_obj.center
            coord_pair = (float(cx), float(cy))
        if stamp_changed:
            if cat_tree is not None and cat_coords is not None:
                c_xi, c_yi = int(round(coord_pair[0])), int(round(coord_pair[1]))
                has_comp = False
                for nbr_i in cat_tree.query_ball_point(coord_pair, r=stamp_search_r):
                    nx_c, ny_c = float(cat_coords[nbr_i, 0]), float(cat_coords[nbr_i, 1])
                    if np.hypot(nx_c - coord_pair[0], ny_c - coord_pair[1]) <= 1.0:
                        continue
                    n_xi, n_yi = int(round(nx_c)), int(round(ny_c))
                    if (abs(n_xi - c_xi) <= half_stamp and abs(n_yi - c_yi) <= half_stamp) or (
                        abs(nx_c - coord_pair[0]) <= half_stamp
                        and abs(ny_c - coord_pair[1]) <= half_stamp
                    ):
                        has_comp = True
                        break
                if has_comp:
                    continue
            sharp, roundness = calculate_star_morphology(arr)
            if not (
                p_cfg.sharpness_range[0] <= sharp <= p_cfg.sharpness_range[1]
                and abs(roundness) <= p_cfg.max_roundness
            ):
                continue
        relaxed_stars.append(arr)
        relaxed_coords.append(coord_pair)
        if strict_pix:
            strict_stars.append(arr)
            strict_coords.append(coord_pair)

    if len(strict_stars) >= 3:
        stars_list, coords_list = strict_stars, strict_coords
    else:
        stars_list, coords_list = relaxed_stars, relaxed_coords
    stars = np.asarray(stars_list, dtype=np.float32)
    coords = np.asarray(coords_list, dtype=float)

    if len(stars) < 3:
        raise RuntimeError(
            f"Only {len(stars)} PICK star cutouts extracted cleanly at stamp_size={stamp_size}."
        )

    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(stars))
    n_val = (
        max(1, int(round(cfg.validation_fraction * len(stars))))
        if (cfg.validation_fraction > 0 and len(stars) >= 5)
        else 0
    )
    val_idx = order[:n_val]
    train_idx = order[n_val:] if n_val else order
    if len(train_idx) < 3:
        train_idx, val_idx = order, np.array([], dtype=int)

    train_stars, train_coords = stars[train_idx], coords[train_idx]
    val_stars = stars[val_idx] if len(val_idx) > 0 else None
    val_coords = coords[val_idx] if len(val_idx) > 0 else None

    init_alpha = max(0.5, float(auto_params.fwhm) / (2.0 * np.sqrt(2.0 ** (1.0 / 3.0) - 1.0)))
    readnoise_eff = float(auto_params.readnoise)

    def _try_build(
        tr_s: np.ndarray,
        tr_c: np.ndarray,
        v_s: np.ndarray | None,
        v_c: np.ndarray | None,
        rms_lim: float,
    ) -> tuple[np.ndarray, SpatialResidualPSF, dict[str, Any]]:
        return build_neural_epsf(
            tr_s,
            tr_c,
            data.shape,
            val_stars=v_s,
            val_coords=v_c,
            oversampling=cfg.oversampling,
            iterations=cfg.iterations,
            epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            gain=auto_params.gain,
            read_noise=readnoise_eff,
            max_residual_rms=rms_lim,
            device=device,
            channels=cfg.channels,
            initial_alpha=init_alpha,
            n_boot=cfg.n_boot,
            seed=cfg.seed,
        )

    try:
        best_base_psf, best_model, info = _try_build(
            train_stars, train_coords, val_stars, val_coords, cfg.max_residual_rms
        )
    except (InsufficientReferenceStarsError, NoValidatedPSFError) as exc:
        relaxed_rms = max(12.0, 4.0 * cfg.max_residual_rms)
        logger.warning(
            "Neural ePSF build hit %s at max_residual_rms=%.2f; retrying at %.2f.",
            exc,
            cfg.max_residual_rms,
            relaxed_rms,
        )
        try:
            best_base_psf, best_model, info = _try_build(
                train_stars, train_coords, val_stars, val_coords, relaxed_rms
            )
        except (InsufficientReferenceStarsError, NoValidatedPSFError):
            if val_stars is not None and len(stars) >= 3:
                logger.warning(
                    "Retrying neural ePSF on all %d PICK stars without validation holdout.",
                    len(stars),
                )
                try:
                    best_base_psf, best_model, info = _try_build(
                        stars, coords, None, None, relaxed_rms
                    )
                except (InsufficientReferenceStarsError, NoValidatedPSFError):
                    if len(relaxed_stars) <= len(stars):
                        raise
                    stars = np.asarray(relaxed_stars, dtype=np.float32)
                    coords = np.asarray(relaxed_coords, dtype=float)
                    logger.warning(
                        "Retrying neural ePSF with relaxed outer-wing stars (%d stars).",
                        len(stars),
                    )
                    best_base_psf, best_model, info = _try_build(
                        stars, coords, None, None, relaxed_rms
                    )
            elif len(relaxed_stars) > len(stars):
                stars = np.asarray(relaxed_stars, dtype=np.float32)
                coords = np.asarray(relaxed_coords, dtype=float)
                logger.warning(
                    "Retrying neural ePSF with relaxed outer-wing stars (%d stars).",
                    len(stars),
                )
                best_base_psf, best_model, info = _try_build(stars, coords, None, None, relaxed_rms)
            else:
                raise

    best_central_psf = info["best_central_psf"]
    variance_map = info.get("variance_map")

    psf_model = build_photutils_psf_model(
        best_base_psf=best_base_psf,
        best_model=best_model,
        image_shape=data.shape,
        oversampling=cfg.oversampling,
        grid_size=cfg.grid_size,
        static_psf=cfg.static_psf,
        device=device,
    )

    psf_table = Table()
    for col in PSF_CSV_COLUMNS + ["flux_fit", "flux_err"]:
        psf_table[col] = np.array([], dtype=int if col == "flags" else float)

    if cfg.fit_all_sources:
        fit_size = resolve_fit_box_size(auto_params.fwhm, mult=cfg.fit_box_fwhm_mult)
        grouping_radius = cfg.grouping_radius_fwhm_mult * float(auto_params.fwhm)
        init_guesses = prepare_fit_inputs(
            daomag_table,
            data.shape,
            fit_size,
            stage_name="PSF",
            data=data,
            grouping_radius=grouping_radius,
            min_fit_snr=cfg.min_fit_snr,
        )
        error_map = build_pixel_error_map(data, auto_params)

        if len(init_guesses) > 0:
            raw_res, psf_residual = _run_single_pass_photutils(
                image_sub=data - auto_params.sky,
                error_map=error_map,
                psf_model=psf_model,
                init_guesses=init_guesses,
                grouping_radius=cfg.grouping_radius_fwhm_mult * auto_params.fwhm,
                fit_size=fit_size,
                aperture_radius=max(1.0, 1.5 * auto_params.fwhm),
                stamp_size=stamp_size,
                fwhm=auto_params.fwhm,
                max_group_size=cfg.max_group_size,
                fitter_maxiters=cfg.fitter_maxiters,
            )
            psf_table = normalize_photutils_result_columns(raw_res)
            psf_table = populate_psf_catalog_metrics(
                psf_table,
                data=data,
                psf_model=psf_model,
                auto_params=auto_params,
                fit_size=fit_size,
                zero_point=cfg.zero_point,
                residual_image=psf_residual,
            )
            extracted_flags = _extract_flags_array(psf_table)
            psf_table["flags"] = (
                extracted_flags
                if extracted_flags is not None
                else np.zeros(len(psf_table), dtype=int)
            )
    else:
        logger.info("PSF: skipping single-pass full-field PSFPhotometry (--skip-psf-full-fit).")

    if output_base is not None:
        if cfg.fit_all_sources:
            save_table_csv(
                psf_table,
                f"{output_base}_psf_photometry.csv",
                columns=PSF_CSV_COLUMNS,
                label="PSF photometry results",
            )
        epsf_npy_path = Path(f"{output_base}_neural_epsf.npy")
        np.save(epsf_npy_path, best_central_psf)
        print(f"Neural ePSF array saved to {epsf_npy_path}")

        var_npy_path = Path(f"{output_base}_epsf_variance.npy")
        if variance_map is not None:
            np.save(var_npy_path, variance_map)
            print(f"Drizzle-stack bootstrap variance map saved to {var_npy_path}")
        elif var_npy_path.exists():
            var_npy_path.unlink()

        pt_path = Path(f"{output_base}_neural_epsf_model.pt")
        torch.save(
            {
                "model_state_dict": best_model.state_dict(),
                "base_psf": torch.from_numpy(np.asarray(best_base_psf, dtype=np.float32)),
                "central_psf": torch.from_numpy(np.asarray(best_central_psf, dtype=np.float32)),
                "channels": int(cfg.channels),
                "oversampling": int(cfg.oversampling),
                "stamp_size": int(stamp_size),
                "image_shape": tuple(int(v) for v in data.shape),
            },
            pt_path,
        )
        print(f"Neural ePSF model checkpoint saved to {pt_path}")

        seed_for_plot = make_oversampled_moffat(
            stamp_size, cfg.oversampling, alpha=init_alpha, beta=3.0
        )
        plot_neural_epsf_diagnostic(
            base_seed=seed_for_plot,
            epsf=best_central_psf,
            history=info["history"],
            out_path=f"{output_base}_neural_epsf_diagnostic.png",
            variance_map=variance_map,
        )
        if cfg.fit_all_sources:
            plot_psf_results(
                data=data,
                psf_table=psf_table,
                fwhm=auto_params.fwhm,
                out_path=f"{output_base}_psf_photometry_results.png",
            )

    return PSFResult(
        psf_table=psf_table,
        psf_model=psf_model,
        best_base_psf=best_base_psf,
        best_model=best_model,
        best_central_psf=best_central_psf,
        variance_map=variance_map,
        info=info,
        stamp_size=stamp_size,
        oversampling=cfg.oversampling,
    )
