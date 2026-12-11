"""FITS loading, header parsing, path helpers, and CSV/FITS/JSON output writers."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

logger = logging.getLogger(__name__)


def derive_output_base(fits_path: str | Path) -> str:
    """Derive a safe output file prefix by stripping only recognized FITS suffixes."""
    path = Path(fits_path)
    lower_name = path.name.lower()
    for suffix in (
        ".fits.gz",
        ".fit.gz",
        ".fts.gz",
        ".fits.fz",
        ".fits",
        ".fit",
        ".fts",
        ".fz",
    ):
        if lower_name.endswith(suffix):
            stem = path.name[: -len(suffix)]
            if stem:
                return str(path.with_name(stem))
            break
    return str(path)


def _plan_2d_slice(
    shape: tuple[int, ...],
    cube_index: int | None,
) -> tuple[tuple[int | slice, ...], list[int], int, dict[int, int]]:
    """Plan a 2-D slice over `shape` without reading or decompressing array data."""
    orig_ndim = int(len(shape))
    if orig_ndim == 2:
        if cube_index is not None and cube_index != 0:
            raise ValueError(
                f"cube_index={cube_index} out of bounds for 2-D image (plane axis size 1)."
            )
        return (slice(None), slice(None)), [0, 1], 2, {}

    if orig_ndim < 2:
        raise ValueError(f"FITS data has ndim={orig_ndim}; expected a 2-D image.")

    non_singleton_axes = [ax for ax, size in enumerate(shape) if size != 1]
    fixed_axes: dict[int, int] = {}

    if cube_index is not None and len(non_singleton_axes) > 2:
        cube_ax = non_singleton_axes[0]
        if cube_index < 0 or cube_index >= shape[cube_ax]:
            raise ValueError(
                f"cube_index={cube_index} out of bounds for axis {cube_ax} size {shape[cube_ax]}."
            )
        fixed_axes[cube_ax] = int(cube_index)
        rem_non_singleton = [ax for ax in non_singleton_axes if ax != cube_ax]
    elif cube_index is not None and any(shape[ax] > 1 for ax in range(orig_ndim - 2)):
        cube_ax = next(ax for ax in range(orig_ndim - 2) if shape[ax] > 1)
        if cube_index < 0 or cube_index >= shape[cube_ax]:
            raise ValueError(
                f"cube_index={cube_index} out of bounds for axis {cube_ax} size {shape[cube_ax]}."
            )
        fixed_axes[cube_ax] = int(cube_index)
        rem_non_singleton = [ax for ax in non_singleton_axes if ax != cube_ax]
    else:
        if cube_index is not None and cube_index != 0:
            raise ValueError(f"cube_index={cube_index} out of bounds for singleton extra axes.")
        rem_non_singleton = non_singleton_axes

    if len(rem_non_singleton) > 2:
        raise ValueError(
            f"FITS data has {len(non_singleton_axes)} non-singleton axes {shape}; "
            "expected a 2-D image (extract a 2-D plane or pass cube_index=)."
        )

    kept_set = set(rem_non_singleton)
    for ax in reversed(range(orig_ndim)):
        if len(kept_set) >= 2:
            break
        if ax not in fixed_axes:
            kept_set.add(ax)
    kept_axes = sorted(kept_set)
    for ax in range(orig_ndim):
        if ax not in kept_set and ax not in fixed_axes:
            fixed_axes[ax] = 0

    idx_tuple = tuple(
        fixed_axes[ax] if ax in fixed_axes else slice(None) for ax in range(orig_ndim)
    )
    return idx_tuple, kept_axes, orig_ndim, fixed_axes


def _reduce_to_2d(
    raw_data: np.ndarray,
    cube_index: int | None,
) -> tuple[np.ndarray, list[int], int, dict[int, int]]:
    """Select an explicit cube plane or squeeze singleton axes without full float64 copy."""
    idx_tuple, kept_axes, orig_ndim, fixed_axes = _plan_2d_slice(raw_data.shape, cube_index)
    return raw_data[idx_tuple], kept_axes, orig_ndim, fixed_axes


def _remove_matching_cards(header: fits.Header, pattern: re.Pattern[str]) -> None:
    """Safely remove all FITS header cards (including duplicate keywords) matching `pattern`."""
    for key in list(dict.fromkeys(str(k) for k in header.keys())):
        if pattern.match(key):
            header.remove(key, ignore_missing=True, remove_all=True)


def _analyze_axis_coupling(
    header: fits.Header,
    orig_ndim: int,
    fits_axes: list[int],
    wcs_key: str,
) -> tuple[bool, bool, np.ndarray, np.ndarray, list[int], list[int], bool, bool]:
    """Inspect PC/CD axis coupling between kept pixel axes and dropped world rows."""
    suf = "" if wcs_key.strip() == "" else wcs_key.strip()
    kept_p = {int(ax) for ax in fits_axes}
    drop_p = [p for p in range(1, orig_ndim + 1) if p not in kept_p]
    has_cd = any(
        f"CD{w}_{p}{suf}" in header
        for w in range(1, orig_ndim + 1)
        for p in range(1, orig_ndim + 1)
    )
    has_pc = any(
        f"PC{w}_{p}{suf}" in header
        for w in range(1, orig_ndim + 1)
        for p in range(1, orig_ndim + 1)
    )
    pc = np.eye(orig_ndim, dtype=float)
    cd = np.zeros((orig_ndim, orig_ndim), dtype=float)
    for w in range(1, orig_ndim + 1):
        for p in range(1, orig_ndim + 1):
            if has_pc and f"PC{w}_{p}{suf}" in header:
                pc[w - 1, p - 1] = float(header[f"PC{w}_{p}{suf}"])
            if has_cd and f"CD{w}_{p}{suf}" in header:
                cd[w - 1, p - 1] = float(header[f"CD{w}_{p}{suf}"])
    kept_w = [
        w
        for w in range(1, orig_ndim + 1)
        if not any(
            (not (has_cd and not has_pc) and abs(pc[w - 1, d - 1]) > 0.0)
            or (has_cd and abs(cd[w - 1, d - 1]) > 0.0)
            for d in drop_p
        )
    ]
    drop_w = [w for w in range(1, orig_ndim + 1) if w not in kept_w]
    drop_inv = False
    if len(kept_w) == 2 and len(drop_w) == len(drop_p) and drop_w:
        ref_mat = cd if has_cd and not has_pc else pc
        drop_inv = (
            abs(
                float(
                    np.linalg.det(ref_mat[np.ix_([w - 1 for w in drop_w], [p - 1 for p in drop_p])])
                )
            )
            > 1e-12
        )
    has_drop_row_coupling = any(
        (has_pc and abs(pc[wd - 1, kp - 1]) > 0.0) or (has_cd and abs(cd[wd - 1, kp - 1]) > 0.0)
        for wd in drop_w
        for kp in kept_p
    )
    return has_pc, has_cd, pc, cd, kept_w, drop_w, drop_inv, has_drop_row_coupling


def _decouple_dropped_world_rows(
    header: fits.Header,
    orig_ndim: int,
    fits_axes: list[int],
    wcs_key: str,
) -> fits.Header | None:
    """Clear off-diagonal PC/CD terms in dropped world rows when kept world axes are independent."""
    suf = "" if wcs_key.strip() == "" else wcs_key.strip()
    if int(header.get(f"WCSAXES{suf}", orig_ndim)) != orig_ndim:
        return None
    kept_p = sorted(int(ax) for ax in fits_axes)
    drop_p = [p for p in range(1, orig_ndim + 1) if p not in set(kept_p)]
    if len(kept_p) != 2 or not drop_p:
        return None

    has_pc, has_cd, _, _, kept_w, drop_w, drop_inv, has_drop_row_coupling = _analyze_axis_coupling(
        header, orig_ndim, fits_axes, wcs_key
    )
    if not (has_cd or has_pc) or len(kept_w) != 2 or not drop_inv or not has_drop_row_coupling:
        return None

    sep = header.copy()
    for wd in drop_w:
        for kp in kept_p:
            sep.remove(f"PC{wd}_{kp}{suf}", ignore_missing=True, remove_all=True)
            sep.remove(f"CD{wd}_{kp}{suf}", ignore_missing=True, remove_all=True)
    return sep


def _decouple_coupled_linear_wcs(
    orig_wcs: WCS,
    orig_ndim: int,
    fits_axes: list[int],
    fixed_axes: dict[int, int],
) -> tuple[WCS, np.ndarray, list[int]]:
    """Decouple dropped pixel axes in linear WCS and return (comp_wcs, shift, kept_fits_0)."""
    kept_fits_0 = [ax_fits - 1 for ax_fits in fits_axes]
    drop_fits_0 = [j for j in range(orig_wcs.naxis) if j not in kept_fits_0]
    if orig_wcs.naxis != orig_ndim or not drop_fits_0:
        raise ValueError("Cannot extract WCS subspace: mismatched NAXIS or no dropped axes.")
    if not all((orig_ndim - 1 - j) in fixed_axes for j in drop_fits_0):
        raise ValueError("Cannot decouple cube WCS without fixed plane indices.")
    d_fixed = np.array(
        [
            float(fixed_axes[orig_ndim - 1 - j] + 1) - float(orig_wcs.wcs.crpix[j])
            for j in drop_fits_0
        ],
        dtype=float,
    )
    comp_wcs = orig_wcs.deepcopy()
    if comp_wcs.wcs.has_cd():
        mat = comp_wcs.wcs.cd.copy()
        m_kept = mat[np.ix_(kept_fits_0, kept_fits_0)]
        m_drop = mat[np.ix_(kept_fits_0, drop_fits_0)]
        shift = np.linalg.solve(m_kept, m_drop @ d_fixed)
        new_mat = np.eye(comp_wcs.naxis, dtype=float)
        new_mat[np.ix_(kept_fits_0, kept_fits_0)] = m_kept
        comp_wcs.wcs.cd = new_mat
    else:
        mat = comp_wcs.wcs.get_pc().copy()
        m_kept = mat[np.ix_(kept_fits_0, kept_fits_0)]
        m_drop = mat[np.ix_(kept_fits_0, drop_fits_0)]
        shift = np.linalg.solve(m_kept, m_drop @ d_fixed)
        new_mat = np.eye(comp_wcs.naxis, dtype=float)
        new_mat[np.ix_(kept_fits_0, kept_fits_0)] = m_kept
        comp_wcs.wcs.pc = new_mat
    return comp_wcs, shift, kept_fits_0


def _prepare_plane_source_header(
    header: fits.Header,
    orig_ndim: int,
    fits_axes: list[int],
    wcs_key: str,
) -> fits.Header:
    """Sanitize header for plane WCS extraction while preserving sky axes over dropped -TAB."""
    suf = "" if wcs_key.strip() == "" else wcs_key.strip()
    work_header = _sanitize_single_hdu_wcs(header, strip_tab=False)
    tab_axes = [
        w
        for w in range(1, orig_ndim + 1)
        if str(work_header.get(f"CTYPE{w}{suf}", "")).strip().upper().endswith("-TAB")
    ]
    if not tab_axes:
        return work_header

    kept_p = sorted(int(ax) for ax in fits_axes)
    _, _, _, _, kept_w, drop_w, drop_inv, _ = _analyze_axis_coupling(
        work_header, orig_ndim, fits_axes, wcs_key
    )
    if len(kept_w) == 2 and all(t in drop_w for t in tab_axes) and (drop_inv or not drop_w):
        stub = work_header.copy()
        for wd in tab_axes:
            stub[f"CTYPE{wd}{suf}"] = "LINEAR"
            stub.remove(f"CUNIT{wd}{suf}", ignore_missing=True, remove_all=True)
            _remove_matching_cards(stub, re.compile(rf"^(?:PS|PV){wd}_\d+{re.escape(suf)}$"))
            for kp in kept_p:
                stub.remove(f"PC{wd}_{kp}{suf}", ignore_missing=True, remove_all=True)
                stub.remove(f"CD{wd}_{kp}{suf}", ignore_missing=True, remove_all=True)
        return stub

    return _sanitize_single_hdu_wcs(work_header, strip_tab=True)


def _build_plane_wcs_header(
    header: fits.Header,
    orig_ndim: int,
    kept_axes: list[int],
    fixed_axes: dict[int, int],
    wcs_key: str = " ",
) -> fits.Header:
    """Extract a 2-D WCS header, preserving SIP distortions or compensating coupled axes."""
    fits_axes = [orig_ndim - kept_axes[-1], orig_ndim - kept_axes[0]]
    work_header = _prepare_plane_source_header(header, orig_ndim, fits_axes, wcs_key)
    suf = "" if wcs_key.strip() == "" else wcs_key.strip()
    # Check again for empty WCS after -TAB stripping on kept axes
    has_kept_axis = any(
        f"CTYPE{ax}{suf}" in work_header or f"CRVAL{ax}{suf}" in work_header for ax in fits_axes
    )
    if not has_kept_axis:
        return fits.Header()
    try:
        return WCS(work_header, key=wcs_key, naxis=fits_axes).to_header(key=wcs_key, relax=True)
    except Exception:
        pass
    sep_header = _decouple_dropped_world_rows(work_header, orig_ndim, fits_axes, wcs_key)
    if sep_header is not None:
        try:
            return WCS(sep_header, key=wcs_key, naxis=fits_axes).to_header(key=wcs_key, relax=True)
        except Exception:
            pass

    suf = "" if wcs_key.strip() == "" else wcs_key.strip()
    sip_re = re.compile(rf"^([AB]P?_ORDER|[AB]P?_\d+_\d+){re.escape(suf)}$")
    has_sip_cards = any(sip_re.match(str(k)) for k in work_header.keys()) or any(
        str(work_header.get(f"CTYPE{ax}{suf}", "")).endswith("-SIP") for ax in fits_axes
    )
    if not has_sip_cards:
        orig_wcs = WCS(work_header, key=wcs_key)
        try:
            return orig_wcs.sub(fits_axes).to_header(key=wcs_key, relax=True)
        except Exception:
            comp_wcs, shift, kept_fits_0 = _decouple_coupled_linear_wcs(
                orig_wcs, orig_ndim, fits_axes, fixed_axes
            )
            for local_i, kf_0 in enumerate(kept_fits_0):
                comp_wcs.wcs.crpix[kf_0] = float(comp_wcs.wcs.crpix[kf_0]) - float(shift[local_i])
            return comp_wcs.sub(fits_axes).to_header(key=wcs_key, relax=True)

    # Higher-D SIP fails WCS(3D): decouple linear core and absorb fixed-plane shift in A/B_0_0
    lin_header = work_header.copy()
    _remove_matching_cards(lin_header, sip_re)
    for ax in range(1, orig_ndim + 1):
        ct_k = f"CTYPE{ax}{suf}"
        if ct_k in lin_header and str(lin_header[ct_k]).endswith("-SIP"):
            lin_header[ct_k] = str(lin_header[ct_k])[:-4]
    lin_wcs = WCS(lin_header, key=wcs_key)
    comp_wcs, shift, _ = _decouple_coupled_linear_wcs(lin_wcs, orig_ndim, fits_axes, fixed_axes)
    out_hdr = comp_wcs.sub(fits_axes).to_header(key=wcs_key, relax=True)
    for local_i, _ in enumerate(fits_axes):
        ct_out = f"CTYPE{local_i + 1}{suf}"
        if ct_out in out_hdr and not str(out_hdr[ct_out]).endswith("-SIP"):
            out_hdr[ct_out] = f"{out_hdr[ct_out]}-SIP"
    fwd_sip_re = re.compile(rf"^[AB](?:_ORDER|_\d+_\d+){re.escape(suf)}$")
    for k in list(work_header.keys()):
        if fwd_sip_re.match(str(k)):
            out_hdr[str(k)] = work_header[k]
    if abs(float(shift[0])) > 0.0:
        out_hdr[f"A_0_0{suf}"] = float(out_hdr.get(f"A_0_0{suf}", 0.0)) + float(shift[0])
    if abs(float(shift[1])) > 0.0:
        out_hdr[f"B_0_0{suf}"] = float(out_hdr.get(f"B_0_0{suf}", 0.0)) + float(shift[1])
    if f"A_ORDER{suf}" not in out_hdr:
        out_hdr[f"A_ORDER{suf}"] = 0
    if f"B_ORDER{suf}" not in out_hdr:
        out_hdr[f"B_ORDER{suf}"] = 0
    return out_hdr


def _wcs_keys_in_header(header: fits.Header, orig_ndim: int) -> list[str]:
    """Identify primary and alternate ('A'..'Z') WCS keys present for `orig_ndim`."""
    alt_re = re.compile(
        r"^(?:(?:CTYPE|CRPIX|CRVAL|CDELT|CUNIT|CROTA)\d+|"
        r"(?:PC|CD|PV)\d+_\d+|WCSAXES|WCSNAME)([A-Z])$"
    )
    alts: set[str] = set()
    for card_key in header.keys():
        match = alt_re.match(str(card_key))
        if match:
            alts.add(match.group(1))
    keys_out: list[str] = []
    for alt in (" ", *sorted(alts)):
        suf = "" if alt == " " else alt
        has_cards = any(
            f"{p}{k}{suf}" in header
            for p in ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CUNIT", "CROTA")
            for k in range(1, orig_ndim + 1)
        ) or any(
            f"{mat}{k}_{j}{suf}" in header
            for mat in ("PC", "CD", "PV")
            for k in range(1, orig_ndim + 1)
            for j in range(1, orig_ndim + 1)
        )
        if has_cards:
            keys_out.append(alt)
    return keys_out


def _prune_and_update_header_wcs(
    header: fits.Header,
    orig_ndim: int,
    kept_axes: list[int],
    shape_2d: tuple[int, int],
    fixed_axes: dict[int, int] | None = None,
) -> None:
    """Update 2-D FITS header and preserve WCS (primary + alternates) for surviving axes."""
    if orig_ndim <= 2 or len(kept_axes) != 2:
        return

    wcs_headers: list[tuple[str, fits.Header]] = []
    for wcs_key in _wcs_keys_in_header(header, orig_ndim):
        try:
            plane_hdr = _build_plane_wcs_header(
                header,
                orig_ndim=orig_ndim,
                kept_axes=kept_axes,
                fixed_axes=fixed_axes or {},
                wcs_key=wcs_key,
            )
            if len(plane_hdr) > 0:
                wcs_headers.append((wcs_key, plane_hdr))
        except Exception as exc:
            label = "primary" if wcs_key == " " else f"alternate {wcs_key!r}"
            logger.warning(
                "Could not reduce %s %d-D WCS transform to the 2-D plane (%s); "
                "removing incompatible higher-dimensional WCS cards.",
                label,
                orig_ndim,
                exc,
            )

    axis_wcs_re = re.compile(
        r"^(?:(?:CTYPE|CNAME|CRPIX|CRVAL|CDELT|CUNIT|CROTA|CPDIS|CQDIS|CPERR|CQERR)(\d+)[A-Z]?|"
        r"(?:PC|CD|PV|PS)\d+_\d+[A-Z]?|(?:DP|DQ)\d+\..*|D[24]IM.*|"
        r"WCSAXES[A-Z]?|WCSNAME[A-Z]?|LONPOLE[A-Z]?|LATPOLE[A-Z]?|"
        r"[AB]P?_ORDER[A-Z]?|[AB]P?_\d+_\d+[A-Z]?)$"
    )
    for k in range(3, orig_ndim + 1):
        header.remove(f"NAXIS{k}", ignore_missing=True, remove_all=True)
    _remove_matching_cards(header, axis_wcs_re)

    header["NAXIS"] = 2
    header["NAXIS1"] = int(shape_2d[1])
    header["NAXIS2"] = int(shape_2d[0])
    primary_has_sip = any(
        wk == " " and any(str(k).startswith(("A_", "B_")) for k in wh.keys())
        for wk, wh in wcs_headers
    )
    unsuffixed_sip_re = re.compile(r"^[AB]P?(?:_ORDER|_\d+_\d+)$")
    for w_key, w_hdr in reversed(wcs_headers):
        merged = w_hdr
        if w_key != " " and primary_has_sip:
            merged = w_hdr.copy()
            _remove_matching_cards(merged, unsuffixed_sip_re)
        header.update(merged)


def _hdu_shape(hdu: fits.hdu.base.ExtensionHDU | fits.PrimaryHDU) -> tuple[int, ...]:
    """Inspect an image HDU's dimensions via header/shape without decompressing its pixels."""
    if not getattr(hdu, "is_image", False):
        return ()
    try:
        shape = tuple(int(dim) for dim in getattr(hdu, "shape", ()))
    except Exception:
        return ()
    return shape if shape and all(dim > 0 for dim in shape) else ()


def load_fits_image(
    fits_path: str | Path,
    hdu_index: int | None = None,
    cube_index: int | None = None,
) -> tuple[np.ndarray, fits.Header, fits.Header]:
    """Load a 2-D FITS image (squeezing singleton axes cleanly) and return data + headers."""
    path = Path(fits_path)
    if not path.is_file():
        raise FileNotFoundError(f"FITS file not found: {fits_path}")

    with fits.open(path) as hdul:
        primary_header = hdul[0].header.copy()
        if hdu_index is not None:
            selected_hdu = hdul[hdu_index]
            if not getattr(selected_hdu, "is_image", False):
                raise ValueError(
                    f"Requested HDU {hdu_index} is not an image HDU in FITS file: {fits_path}"
                )
            if not _hdu_shape(selected_hdu):
                raise ValueError(
                    f"Requested HDU {hdu_index} has no image data in FITS file: {fits_path}"
                )
        else:

            def _can_provide_2d(hdu: fits.hdu.base.ExtensionHDU | fits.PrimaryHDU) -> bool:
                shape = _hdu_shape(hdu)
                if not shape:
                    return False
                try:
                    _, kept, _, _ = _plan_2d_slice(shape, cube_index=cube_index)
                    return len(kept) == 2
                except ValueError:
                    return False

            selected_hdu = hdul[0]
            if not _can_provide_2d(selected_hdu):
                for idx, hdu in enumerate(hdul):
                    if _can_provide_2d(hdu):
                        selected_hdu = hdu
                        if idx > 0:
                            logger.info("Primary HDU cannot supply a 2-D plane; using HDU %d.", idx)
                        break
        original_shape = _hdu_shape(selected_hdu)
        if not original_shape:
            raise ValueError(f"No image data found in FITS file: {fits_path}")

        header = selected_hdu.header.copy()
        idx_tuple, kept_axes, orig_ndim, fixed_axes = _plan_2d_slice(
            original_shape, cube_index=cube_index
        )
        if orig_ndim > 2:
            section = getattr(selected_hdu, "section", None)
            if section is not None:
                try:
                    reduced_raw = np.asarray(section[idx_tuple])
                    if reduced_raw.ndim == orig_ndim:
                        squeeze_axes = tuple(
                            ax for ax in sorted(fixed_axes) if reduced_raw.shape[ax] == 1
                        )
                        if squeeze_axes:
                            reduced_raw = np.squeeze(reduced_raw, axis=squeeze_axes)
                except Exception:
                    reduced_raw = np.asarray(selected_hdu.data[idx_tuple])
            else:
                reduced_raw = np.asarray(selected_hdu.data[idx_tuple])
        else:
            raw_data = selected_hdu.data
            if raw_data is None:
                raise ValueError(f"No image data found in FITS file: {fits_path}")
            reduced_raw = raw_data
        if reduced_raw.ndim != 2:
            raise ValueError(
                f"FITS image must be 2-D after squeezing; got shape {reduced_raw.shape}."
            )
        if orig_ndim > 2:
            logger.info("Reduced FITS data from shape %s to %s.", original_shape, reduced_raw.shape)
            _prune_and_update_header_wcs(
                header, orig_ndim, kept_axes, reduced_raw.shape, fixed_axes=fixed_axes
            )

        data = np.ascontiguousarray(reduced_raw, dtype=np.float64)

    return data, header, primary_header


def _read_valid_header_float(
    headers: Sequence[fits.Header],
    keys: Sequence[str],
    validator: Callable[[float], bool],
) -> tuple[float | None, str | None]:
    """Return the first finite float matching `keys` and satisfying `validator`."""
    for header in headers:
        for key in keys:
            if key in header:
                try:
                    val = float(header[key])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val) and validator(val):
                    return val, key
    return None, None


def parse_detector_header_params(
    header: fits.Header,
    primary_header: fits.Header | None = None,
    gain_override: float | None = None,
    readnoise_override: float | None = None,
    default_gain: float = 1.0,
    default_readnoise: float = 0.0,
) -> tuple[float, float, dict[str, str]]:
    """Resolve CCD gain (e-/ADU) and read noise (e-) from CLI overrides or FITS headers."""
    headers = [header]
    if primary_header is not None and primary_header is not header:
        headers.append(primary_header)

    sources: dict[str, str] = {}

    if gain_override is not None:
        gain = float(gain_override)
        sources["gain"] = "cli"
    else:
        hdr_gain, gain_key = _read_valid_header_float(
            headers, ("GAIN", "EGAIN", "CCDGAIN"), lambda v: v > 0
        )
        if hdr_gain is not None:
            gain = hdr_gain
            sources["gain"] = f"header:{gain_key}"
            logger.info("Using gain from FITS header (%s): %.4g e-/ADU", gain_key, gain)
        else:
            gain = float(default_gain)
            sources["gain"] = "default"
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(f"CCD gain must be positive and finite; got {gain}.")

    if readnoise_override is not None:
        readnoise = float(readnoise_override)
        sources["readnoise"] = "cli"
    else:
        hdr_rn, rn_key = _read_valid_header_float(
            headers, ("READNOIS", "RDNOISE", "READNOISE", "ENOISE"), lambda v: v >= 0
        )
        if hdr_rn is not None:
            readnoise = hdr_rn
            sources["readnoise"] = f"header:{rn_key}"
            logger.info("Using read noise from FITS header (%s): %.4g e-", rn_key, readnoise)
        else:
            readnoise = float(default_readnoise)
            sources["readnoise"] = "default"
    if not np.isfinite(readnoise) or readnoise < 0:
        raise ValueError(f"CCD read noise must be non-negative and finite; got {readnoise}.")

    return gain, readnoise, sources


def save_table_csv(
    table: Table,
    path: str | Path,
    columns: Sequence[str] | None = None,
    label: str = "Catalog",
) -> Path:
    """Write an Astropy Table to CSV with optional column selection and user confirmation."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if columns is not None:
        present = [col for col in columns if col in table.colnames]
        out_table = table[present]
    else:
        out_table = table
    out_table.write(out_path, format="csv", overwrite=True)
    logger.info("%s saved to %s (%d rows)", label, out_path, len(out_table))
    print(f"{label} saved to {out_path}")
    return out_path


def _sanitize_single_hdu_wcs(header: fits.Header, *, strip_tab: bool = True) -> fits.Header:
    """Warn and drop dangling FITS lookup/-TAB WCS cards in single-HDU outputs."""
    out = header.copy()
    has_lookup = any(
        isinstance(out[k], str) and out[k].strip().upper() == "LOOKUP"
        for k in out.keys()
        if re.match(r"^(?:CPDIS|CQDIS|D[24]IMDIS)\d+[A-Z]?$", str(k))
    )
    tab_alts = (
        {
            str(k)[-1] if re.match(r"^CTYPE\d+[A-Z]$", str(k)) else " "
            for k in out.keys()
            if re.match(r"^CTYPE\d+[A-Z]?$", str(k))
            and isinstance(out[k], str)
            and out[k].strip().upper().endswith("-TAB")
        }
        if strip_tab
        else set()
    )
    if not has_lookup and not tab_alts:
        return out

    if has_lookup:
        logger.warning(
            "Single-HDU residual FITS output cannot embed WCSDVARR/D2IMARR lookup extensions; "
            "removing dangling LOOKUP distortion cards from residual header."
        )
        lookup_re = re.compile(
            r"^(?:(?:CPDIS|CQDIS|CPERR|CQERR|D[24]IMDIS|D[24]IMERR)\d+[A-Z]?|"
            r"(?:DP|DQ)\d+(?:\..*)?[A-Z]?|D[24]IM.*)$"
        )
        _remove_matching_cards(out, lookup_re)

    if tab_alts:
        logger.warning(
            "Single-HDU residual FITS output cannot embed WCS-TAB coordinate tables; "
            "removing -TAB WCS transform cards from residual header."
        )
        for alt in tab_alts:
            suf = "" if alt == " " else alt
            tab_re = re.compile(
                rf"^(?:(?:CTYPE|CRPIX|CRVAL|CDELT|CUNIT|CROTA)\d+|"
                rf"(?:PC|CD|PV|PS)\d+_\d+|WCSAXES|WCSNAME|LONPOLE|LATPOLE){re.escape(suf)}$"
            )
            _remove_matching_cards(out, tab_re)
    return out


def save_residual_fits(
    path: str | Path,
    residual_image: np.ndarray,
    header: fits.Header | None = None,
) -> Path:
    """Write the ALLSTAR residual frame to FITS while preserving the original header."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_header = _sanitize_single_hdu_wcs(header) if header is not None else None
    if out_header is not None:
        out_header.remove("CHECKSUM", ignore_missing=True, remove_all=True)
        out_header.remove("DATASUM", ignore_missing=True, remove_all=True)
    fits.writeto(
        out_path, np.asarray(residual_image, dtype=np.float32), header=out_header, overwrite=True
    )
    logger.info("ALLSTAR residual image saved to %s", out_path)
    print(f"ALLSTAR residual image saved to {out_path}")
    return out_path


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy objects, Paths, and non-finite floats into strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_metadata_json(path: str | Path, metadata: dict[str, Any]) -> Path:
    """Persist structured run parameters and summary diagnostics to strict JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = sanitize_for_json(metadata)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(clean_payload, fh, indent=2, allow_nan=False)
    logger.info("Run metadata saved to %s", out_path)
    print(f"Run metadata saved to {out_path}")
    return out_path
