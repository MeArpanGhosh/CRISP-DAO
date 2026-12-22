"""Headless (Agg) publication-quality diagnostic plots for every DAOPHOT task."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle

MarkerSpec = (
    tuple[Table | None, float, str, float, str] | tuple[Table | None, float, str, float, str, float]
)


def _compute_stretch(
    image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0
) -> tuple[float, float]:
    """Compute finite percentile display bounds safe for constant or all-NaN arrays."""
    finite = np.asarray(image, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.percentile(finite, [low_pct, high_pct])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if vmax <= vmin:
            vmax = vmin + 1.0
    return float(vmin), float(vmax)


def _draw_circles(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    radius: float,
    color: str,
    lw: float = 1.4,
    alpha: float = 0.85,
    label: str | None = None,
    min_radius: float = 1.0,
) -> None:
    """Overlay circular source markers on a 2-D image axis."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(valid):
        return
    r = max(float(radius), min_radius)
    patches = [
        Circle((float(xi), float(yi)), radius=r)
        for xi, yi in zip(x_arr[valid], y_arr[valid], strict=False)
    ]
    coll = PatchCollection(
        patches,
        facecolor="none",
        edgecolor=color,
        linewidths=lw,
        alpha=alpha,
    )
    ax.add_collection(coll)
    if label is not None:
        ax.plot(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=lw,
            markersize=7,
            alpha=alpha,
            label=label,
        )


def _get_xy(table: Table | None) -> tuple[np.ndarray, np.ndarray]:
    """Extract (x, y) arrays cleanly from an Astropy Table."""
    if table is None or len(table) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    x_col = next(
        (c for c in ("xcenter", "x_centroid", "xcentroid") if c in table.colnames), "xcentroid"
    )
    y_col = next(
        (c for c in ("ycenter", "y_centroid", "ycentroid") if c in table.colnames), "ycentroid"
    )
    return np.asarray(table[x_col], dtype=float), np.asarray(table[y_col], dtype=float)


def _save_marked_frame(
    data: np.ndarray,
    out_path: str | Path,
    title: str,
    markers: Sequence[MarkerSpec] = (),
    dpi: int = 220,
) -> Path:
    """Plot a grayscale FITS frame with optional circular marker overlays."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vmin, vmax = _compute_stretch(data)

    fig = Figure(figsize=(10, 8.5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    im = ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
    fig.colorbar(im, ax=ax, label="Flux (ADU)", fraction=0.046, pad=0.04)

    has_labels = False
    for entry in markers:
        table, radius, color, lw, label = entry[:5]
        min_r = entry[5] if len(entry) > 5 else 1.0
        xs, ys = _get_xy(table)
        if xs.size > 0:
            _draw_circles(
                ax, xs, ys, radius=radius, color=color, lw=lw, label=label, min_radius=min_r
            )
            if label:
                has_labels = True

    if has_labels:
        ax.legend(loc="upper right", framealpha=0.85)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.set_title(title, parse_math=False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Saved plot to {path}")
    return path


def plot_original_image(
    data: np.ndarray, out_path: str | Path, title: str = "Original Image"
) -> Path:
    """Save the raw input FITS image with 1st-99th percentile gray stretch."""
    return _save_marked_frame(data, out_path, title=title)


def plot_find_sources(
    data: np.ndarray,
    find_table: Table,
    fwhm: float,
    out_path: str | Path,
    title: str = "FIND Detected Sources",
) -> Path:
    """Mark every FIND star with r = 1.5 * FWHM circles."""
    return _save_marked_frame(
        data,
        out_path,
        title=f"{title} (N={len(find_table)})",
        markers=[(find_table, 1.5 * float(fwhm), "lime", 1.3, f"FIND sources ({len(find_table)})")],
    )


def plot_aperture_sources(
    data: np.ndarray,
    daomag_table: Table,
    fwhm: float,
    out_path: str | Path,
    pick_table: Table | None = None,
    aperture_radius: float | None = None,
    title: str = "Aperture Photometry (daomag) Sources",
) -> Path:
    """Mark aperture photometry targets and optionally highlight PICK PSF stars."""
    r_ap = float(aperture_radius) if aperture_radius is not None else 1.0 * float(fwhm)
    markers: list[tuple[Any, ...]] = [
        (
            daomag_table,
            r_ap,
            "red",
            1.3,
            f"PHOT apertures (N={len(daomag_table)}, r={r_ap:.2f} px)",
            1e-3,
        ),
    ]
    if pick_table is not None and len(pick_table) > 0:
        markers.append(
            (
                pick_table,
                1.5 * float(fwhm),
                "cyan",
                1.8,
                f"PICK PSF stars (N={len(pick_table)})",
                1.0,
            )
        )
    return _save_marked_frame(data, out_path, title=title, markers=markers)


def plot_neural_epsf_diagnostic(
    base_seed: np.ndarray,
    epsf: np.ndarray,
    history: Sequence[dict[str, Any]],
    out_path: str | Path,
    variance_map: np.ndarray | None = None,
) -> Path:
    """Plot empirical seed, recovered oversampled ePSF, uncertainty map, and validation history."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ncols = 4 if variance_map is not None else 3
    fig = Figure(figsize=(4.3 * ncols, 4.0))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, ncols)
    im0 = axes[0].imshow(base_seed, origin="lower", cmap="viridis")
    axes[0].set_title("Oversampled Base Seed")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(epsf, origin="lower", cmap="viridis")
    axes[1].set_title("Recovered Neural ePSF")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    idx = 2
    if variance_map is not None:
        std_map = np.sqrt(np.maximum(np.asarray(variance_map, dtype=float), 0.0))
        im2 = axes[idx].imshow(std_map, origin="lower", cmap="magma")
        axes[idx].set_title("Bootstrap Drizzle Std")
        fig.colorbar(im2, ax=axes[idx], fraction=0.046, pad=0.04)
        idx += 1

    iters = [int(h["iteration"]) for h in history]
    scores = [float(h["validation_score"]) for h in history]
    axes[idx].plot(iters, scores, marker="o", linewidth=1.8)
    axes[idx].set_xlabel("Outer Iteration")
    axes[idx].set_ylabel("Validation Score (RMS^2)")
    if all(np.isfinite(s) and s > 0 for s in scores) and scores:
        axes[idx].set_yscale("log")
    axes[idx].set_title("ePSF Outer Refinement")
    axes[idx].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to {path}")
    return path


def plot_psf_results(
    data: np.ndarray,
    psf_table: Table,
    fwhm: float,
    out_path: str | Path,
    title: str = "Single-Pass Neural PSF Photometry Results",
) -> Path:
    """Mark successfully fitted single-pass PSF stars on the FITS frame."""
    return _save_marked_frame(
        data,
        out_path,
        title=f"{title} (N={len(psf_table)})",
        markers=[(psf_table, float(fwhm), "lime", 1.4, f"PSF fitted (N={len(psf_table)})")],
    )


def plot_allstar_sources(
    data: np.ndarray,
    allstar_table: Table,
    fwhm: float,
    out_path: str | Path,
    title: str = "ALLSTAR Iterative PSF Photometry Sources",
) -> Path:
    """Mark every successfully fitted ALLSTAR star on the input FITS frame."""
    return _save_marked_frame(
        data,
        out_path,
        title=f"{title} (N={len(allstar_table)})",
        markers=[
            (allstar_table, float(fwhm), "gold", 1.4, f"ALLSTAR fitted (N={len(allstar_table)})")
        ],
    )


def plot_allstar_residual(
    data: np.ndarray,
    sky: float,
    residual_image: np.ndarray,
    out_path: str | Path,
    title: str = "ALLSTAR Subtraction Diagnostic",
) -> Path:
    """Plot sky-subtracted input frame alongside the ALLSTAR residual frame."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_sub = np.asarray(data, dtype=float) - float(sky)
    resid = np.asarray(residual_image, dtype=float)
    vmin, vmax = _compute_stretch(orig_sub)

    fig = Figure(figsize=(13, 5.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    im0 = axes[0].imshow(orig_sub, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
    axes[0].set_title("Sky-Subtracted Original")
    axes[0].set_xlabel("X (pixels)")
    axes[0].set_ylabel("Y (pixels)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Flux (ADU)")

    rmin, rmax = _compute_stretch(resid)
    im1 = axes[1].imshow(resid, cmap="gray", vmin=rmin, vmax=rmax, origin="lower")
    axes[1].set_title("ALLSTAR Subtracted Residual")
    axes[1].set_xlabel("X (pixels)")
    axes[1].set_ylabel("Y (pixels)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Residual (ADU)")

    fig.suptitle(title, parse_math=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    print(f"Saved plot to {path}")
    return path


def plot_curve_of_growth(cog_result: dict[str, Any], out_path: str | Path) -> Path:
    """Save 2-panel Curve-of-Growth and daomag-ALLSTAR zero-point tie diagnostic plot."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(12.5, 4.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    # Left panel: multi-aperture CoG profile
    radii_mults = np.asarray(cog_result["radii_mults"], dtype=float)
    per_star_curves = np.asarray(cog_result["per_star_delta_mags"], dtype=float)
    med_curve = np.asarray(cog_result["median_delta_mags"], dtype=float)
    ref_mult = float(cog_result["ref_radius_mult"])
    plateau_mult = cog_result.get("plateau_radius_mult")

    has_cog = int(cog_result.get("n_cog_stars", 0)) > 0 and np.isfinite(
        float(cog_result.get("delta_m_cog", np.nan))
    )
    if has_cog:
        for row in per_star_curves:
            axes[0].plot(radii_mults, row, color="steelblue", alpha=0.25, lw=1.0)
        if np.any(np.isfinite(med_curve)):
            axes[0].plot(
                radii_mults,
                med_curve,
                color="navy",
                marker="o",
                lw=2.2,
                label="Median CoG",
            )
        axes[0].axvline(
            ref_mult, color="crimson", ls="--", lw=1.5, label=f"r_ref = {ref_mult:.2f} FWHM"
        )
        if plateau_mult is not None:
            axes[0].axvline(
                float(plateau_mult),
                color="darkorange",
                ls=":",
                lw=1.6,
                label=f"Plateau = {float(plateau_mult):.2f} FWHM",
            )
        axes[0].axhline(cog_result["delta_m_cog"], color="crimson", ls="-.", alpha=0.6, lw=1.2)
        axes[0].set_title(
            f"Curve of Growth (N={cog_result['n_cog_stars']}, "
            f"$\\Delta m_{{\\mathrm{{CoG}}}}={cog_result['delta_m_cog']:+.4f}$)"
        )
        axes[0].legend(loc="best", fontsize=9)
    else:
        axes[0].text(
            0.5,
            0.5,
            "No usable CoG measurements",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
        axes[0].set_title(f"Curve of Growth (N={int(cog_result.get('n_cog_stars', 0))})")
    axes[0].set_xlabel("Aperture Radius (FWHM)")
    axes[0].set_ylabel(r"$m(r) - m(r_{\mathrm{ap}})$ (mag)")
    axes[0].grid(alpha=0.3)

    # Right panel: zero-point tie between daomag and ALLSTAR
    matched_mag = cog_result.get("matched_ref_mag")
    raw_diff = cog_result.get("matched_raw_diff")
    tied_diff = cog_result.get("matched_tied_diff")
    has_scatter = (
        matched_mag is not None
        and raw_diff is not None
        and tied_diff is not None
        and len(matched_mag) > 0
        and len(raw_diff) == len(matched_mag)
        and len(tied_diff) == len(matched_mag)
    )
    if has_scatter:
        m = np.asarray(matched_mag, dtype=float)
        raw = np.asarray(raw_diff, dtype=float)
        tied = np.asarray(tied_diff, dtype=float)
        axes[1].scatter(
            m, raw, s=24, alpha=0.65, color="tab:orange", label="Before tie (daomag - ALLSTAR)"
        )
        axes[1].scatter(m, tied, s=24, alpha=0.75, color="tab:green", label="After tie (apcorr)")
        axes[1].axhline(0.0, color="black", ls="--", lw=1.2)
        axes[1].set_xlabel("Instrumental Magnitude (mag)")
        axes[1].set_ylabel(r"$m_{\mathrm{ap}} - m_{\mathrm{ALLSTAR}}$ (mag)")
        axes[1].set_title(
            f"Zero-Point Tie (N={cog_result['n_matched_stars']}, "
            f"resid={cog_result.get('post_tie_median_residual', 0.0):+.4f} mag)"
        )
        axes[1].grid(alpha=0.3)
        axes[1].legend(loc="best", fontsize=9)
    else:
        fallback_msg = (
            "No usable ALLSTAR zero-point tie"
            if cog_result.get("has_allstar", False)
            else "Aperture-only CoG\n(no ALLSTAR catalog)"
        )
        axes[1].text(
            0.5,
            0.5,
            fallback_msg,
            ha="center",
            va="center",
            transform=axes[1].transAxes,
            fontsize=11,
        )
        axes[1].set_title("Zero-Point Tie")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved plot to {path}")
    return path
