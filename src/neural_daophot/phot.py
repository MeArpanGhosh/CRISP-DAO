"""Task 2 (PHOT / daomag): circular aperture photometry and formal CCD error propagation."""

from __future__ import annotations

import logging
import math

import numpy as np
from astropy.stats import sigma_clip
from astropy.table import Table
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

from neural_daophot.auto_params import AutoParams
from neural_daophot.config import PhotConfig
from neural_daophot.diagnostics import plot_aperture_sources
from neural_daophot.io_utils import save_table_csv

logger = logging.getLogger(__name__)

APERTURE_BASE_COLUMNS = [
    "xcenter",
    "ycenter",
    "aperture_sum",
    "aperture_sum_bkgsub",
    "bkg_sum",
    "mag_inst",
    "mag_err",
    "snr",
]
APERTURE_APCORR_COLUMNS = [*APERTURE_BASE_COLUMNS, "mag_apcorr", "mag_apcorr_err"]


def calculate_flux_error(
    flux: float | np.ndarray,
    bkg_sum: float | np.ndarray,
    bkg_std: float | np.ndarray,
    area: float | np.ndarray,
    gain: float = 1.0,
    readnoise: float = 0.0,
    n_sky: float | np.ndarray | None = None,
    weights_sq_sum: float | np.ndarray | None = None,
    source_var_adu: float | np.ndarray | None = None,
    fallback_sky_n: int | None = None,
) -> np.ndarray:
    """Propagate formal CCD Poisson source + background/readnoise + sky-median errors in ADU."""
    gain_safe = max(float(gain), 1e-12)
    flux_arr = np.asarray(flux, dtype=float)
    bkg_arr = np.asarray(bkg_sum, dtype=float)
    area_arr = np.asarray(area, dtype=float)
    area_safe = np.maximum(area_arr, 1e-12)
    indep_area = np.asarray(weights_sq_sum, dtype=float) if weights_sq_sum is not None else area_arr

    bkg_per_pix = np.maximum(bkg_arr, 0.0) / area_safe
    var_pix_theoretical = bkg_per_pix / gain_safe + (float(readnoise) / gain_safe) ** 2
    bkg_std_arr = np.asarray(bkg_std, dtype=float)
    var_pix = np.maximum(bkg_std_arr * bkg_std_arr, var_pix_theoretical)

    source_signal_adu = (
        np.maximum(np.asarray(source_var_adu, dtype=float), 0.0)
        if source_var_adu is not None
        else np.maximum(flux_arr, 0.0)
    )
    source_var = source_signal_adu / gain_safe
    aperture_bkg_var = indep_area * var_pix
    if n_sky is not None:
        n_sky_arr = np.asarray(n_sky, dtype=float)
        valid_nsky = np.isfinite(n_sky_arr) & (n_sky_arr > 0)
        if fallback_sky_n is not None and int(fallback_sky_n) > 0:
            eff_nsky = np.where(valid_nsky, n_sky_arr, float(fallback_sky_n))
            sky_est_var = (math.pi / 2.0) * (area_arr**2) * var_pix / np.maximum(eff_nsky, 1.0)
        else:
            sky_est_var = np.where(
                valid_nsky,
                (math.pi / 2.0) * (area_arr**2) * var_pix / np.maximum(n_sky_arr, 1.0),
                0.0,
            )
    else:
        sky_est_var = 0.0

    variance = source_var + aperture_bkg_var + sky_est_var
    return np.sqrt(np.maximum(variance, 1e-12))


def fluxes_to_mag_and_err(
    flux: np.ndarray,
    flux_err: np.ndarray,
    zero_point: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert net fluxes and 1-sigma flux errors to instrumental magnitudes, errors, and SNR."""
    flux_arr = np.asarray(flux, dtype=float)
    err_arr = np.asarray(flux_err, dtype=float)
    n = len(flux_arr)

    mag_inst = np.full(n, np.nan, dtype=float)
    mag_err = np.full(n, np.nan, dtype=float)
    snr = np.full(n, np.nan, dtype=float)

    good_flux = np.isfinite(flux_arr) & (flux_arr > 0)
    mag_inst[good_flux] = float(zero_point) - 2.5 * np.log10(flux_arr[good_flux])

    good_err = good_flux & np.isfinite(err_arr) & (err_arr > 0)
    mag_err[good_err] = 1.0857362047581294 * err_arr[good_err] / flux_arr[good_err]

    valid_snr = np.isfinite(flux_arr) & np.isfinite(err_arr) & (err_arr > 0)
    snr[valid_snr] = flux_arr[valid_snr] / err_arr[valid_snr]
    return mag_inst, mag_err, snr


def _measure_local_annulus_sky_with_std(
    data: np.ndarray,
    positions: np.ndarray,
    r_in: float,
    r_out: float,
    fallback_sky: float,
    fallback_std: float,
    clip_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate local sigma-clipped sky median, valid pixel count, and robust sky scatter."""
    n = len(positions)
    if n == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    from astropy.stats import mad_std

    annuli = CircularAnnulus(positions, r_in=float(r_in), r_out=float(r_out))
    masks = annuli.to_mask(method="center")
    bkg_per_pixel = np.full(n, float(fallback_sky), dtype=float)
    n_sky_pixels = np.full(n, np.nan, dtype=float)
    bkg_std_local = np.full(n, float(fallback_std), dtype=float)

    for idx, mask_obj in enumerate(masks):
        cutout = mask_obj.get_values(data)
        valid = cutout[np.isfinite(cutout)]
        if valid.size < 5:
            continue
        clipped = sigma_clip(valid, sigma=clip_sigma, maxiters=5)
        surviving = valid[~np.asarray(clipped.mask, dtype=bool)]
        if surviving.size < 5:
            continue
        med = float(np.median(surviving))
        if np.isfinite(med):
            bkg_per_pixel[idx] = med
            n_sky_pixels[idx] = float(surviving.size)
            disp = float(mad_std(surviving))
            if not np.isfinite(disp) or disp <= 0:
                disp = float(np.std(surviving))
            if np.isfinite(disp) and disp > 0:
                bkg_std_local[idx] = disp
    return bkg_per_pixel, n_sky_pixels, bkg_std_local


def measure_local_annulus_sky(
    data: np.ndarray,
    positions: np.ndarray,
    r_in: float,
    r_out: float,
    fallback_sky: float,
    clip_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate robust per-pixel sky and valid sample count via sigma-clipped annulus median."""
    bkg_per_pixel, n_sky_pixels, _ = _measure_local_annulus_sky_with_std(
        data,
        positions,
        r_in=r_in,
        r_out=r_out,
        fallback_sky=fallback_sky,
        fallback_std=0.0,
        clip_sigma=clip_sigma,
    )
    return bkg_per_pixel, n_sky_pixels


def run_phot(
    data: np.ndarray,
    find_table: Table,
    auto_params: AutoParams,
    config: PhotConfig | None = None,
    output_base: str | None = None,
    fits_label: str = "image",
    save_plot: bool = True,
) -> Table:
    """Execute Task 2 (PHOT / daomag): circular aperture photometry and exact CSV export."""
    cfg = config or PhotConfig()
    aperture_radius = cfg.resolve_aperture_radius(auto_params.fwhm)
    r_in, r_out = cfg.resolve_annulus_radii(auto_params.fwhm, aperture_radius)

    logger.info(
        "PHOT (daomag): aperture_radius=%.3f px (FWHM=%.3f), sky annulus=[%.2f, %.2f] px",
        aperture_radius,
        auto_params.fwhm,
        r_in,
        r_out,
    )

    if len(find_table) == 0:
        daomag_table = Table()
        for col in APERTURE_BASE_COLUMNS:
            daomag_table[col] = np.array([], dtype=float)
        daomag_table["id"] = np.array([], dtype=int)
        for col in ("xcentroid", "ycentroid", "flux_err", "bkg_per_pixel", "coverage_frac"):
            daomag_table[col] = np.array([], dtype=float)
        daomag_table["partial_coverage"] = np.array([], dtype=bool)
        daomag_table.meta["aperture_radius"] = aperture_radius
        daomag_table.meta["annulus_r_in"] = r_in
        daomag_table.meta["annulus_r_out"] = r_out
        daomag_table.meta["zero_point"] = float(cfg.zero_point)
        if output_base is not None:
            save_table_csv(
                daomag_table,
                f"{output_base}_aperture_photometry.csv",
                columns=APERTURE_BASE_COLUMNS,
                label="Aperture photometry results",
            )
        return daomag_table

    positions = np.column_stack(
        [
            np.asarray(find_table["xcenter"], dtype=float),
            np.asarray(find_table["ycenter"], dtype=float),
        ]
    )
    apertures = CircularAperture(positions, r=aperture_radius)
    finite_mask = np.isfinite(data)
    phot_res = aperture_photometry(data, apertures, mask=~finite_mask)
    valid_area_res = aperture_photometry(finite_mask.astype(float), apertures)

    aperture_sum = np.asarray(phot_res["aperture_sum"], dtype=float)
    effective_area = np.asarray(valid_area_res["aperture_sum"], dtype=float)
    bkg_per_pixel, n_sky_pixels, bkg_std_local = _measure_local_annulus_sky_with_std(
        data,
        positions,
        r_in=r_in,
        r_out=r_out,
        fallback_sky=auto_params.sky,
        fallback_std=auto_params.sigma,
    )
    weights_sq_list: list[float] = []
    for mask_obj in apertures.to_mask(method="exact"):
        sl_img, sl_mask = mask_obj.get_overlap_slices(data.shape)
        if sl_img is None or sl_mask is None:
            weights_sq_list.append(0.0)
            continue
        w = mask_obj.data[sl_mask]
        sub = data[sl_img]
        w_ok = np.where(np.isfinite(sub), w, 0.0)
        weights_sq_list.append(float(np.sum(w_ok * w_ok)))
    weights_sq_sum = np.asarray(weights_sq_list, dtype=float)
    unmeasured = (~np.isfinite(effective_area)) | (effective_area <= 0)
    full_area = math.pi * (float(aperture_radius) ** 2)
    coverage_frac = np.clip(
        np.where(unmeasured, 0.0, effective_area) / max(full_area, 1e-12), 0.0, 1.0
    )
    partial_coverage = (~unmeasured) & ((full_area - effective_area) > 1e-6)
    if np.any(partial_coverage):
        logger.warning(
            "PHOT: %d aperture(s) have partial finite pixel coverage (<100%% of area).",
            int(np.sum(partial_coverage)),
        )
    bkg_sum = bkg_per_pixel * effective_area
    flux = aperture_sum - bkg_sum
    # Conservative full-flux source Poisson variance (weights^2 applies to background)
    source_var_adu = np.maximum(flux, 0.0)

    flux_err = calculate_flux_error(
        flux=flux,
        bkg_sum=bkg_sum,
        bkg_std=bkg_std_local,
        area=effective_area,
        gain=auto_params.gain,
        readnoise=auto_params.readnoise,
        n_sky=n_sky_pixels,
        weights_sq_sum=weights_sq_sum,
        source_var_adu=source_var_adu,
        fallback_sky_n=auto_params.n_sky_pixels,
    )
    if np.any(unmeasured):
        aperture_sum = np.where(unmeasured, np.nan, aperture_sum)
        bkg_sum = np.where(unmeasured, np.nan, bkg_sum)
        flux = np.where(unmeasured, np.nan, flux)
        flux_err = np.where(unmeasured, np.nan, flux_err)
    mag_inst, mag_err, snr = fluxes_to_mag_and_err(flux, flux_err, zero_point=cfg.zero_point)

    daomag_table = Table()
    daomag_table["xcenter"] = positions[:, 0]
    daomag_table["ycenter"] = positions[:, 1]
    daomag_table["aperture_sum"] = aperture_sum
    daomag_table["aperture_sum_bkgsub"] = flux
    daomag_table["bkg_sum"] = bkg_sum
    daomag_table["mag_inst"] = mag_inst
    daomag_table["mag_err"] = mag_err
    daomag_table["snr"] = snr

    # Carry forward FIND metadata for downstream PICK, PSF, ALLSTAR, and APCORR
    for col in ("id", "peak", "fwhm", "sharpness", "roundness", "ellipticity"):
        if col in find_table.colnames:
            daomag_table[col] = find_table[col]
    daomag_table["xcentroid"] = daomag_table["xcenter"]
    daomag_table["ycentroid"] = daomag_table["ycenter"]
    daomag_table["flux_err"] = flux_err
    daomag_table["bkg_per_pixel"] = bkg_per_pixel
    daomag_table["coverage_frac"] = coverage_frac
    daomag_table["partial_coverage"] = partial_coverage
    daomag_table.meta["aperture_radius"] = aperture_radius
    daomag_table.meta["annulus_r_in"] = r_in
    daomag_table.meta["annulus_r_out"] = r_out
    daomag_table.meta["zero_point"] = float(cfg.zero_point)

    if output_base is not None:
        save_table_csv(
            daomag_table,
            f"{output_base}_aperture_photometry.csv",
            columns=APERTURE_BASE_COLUMNS,
            label="Aperture photometry results",
        )
        if save_plot:
            plot_aperture_sources(
                data,
                daomag_table,
                fwhm=auto_params.fwhm,
                out_path=f"{output_base}_aperture_photometry_sources.png",
                aperture_radius=aperture_radius,
                title=f"Aperture Photometry Sources in {fits_label}",
            )

    return daomag_table
