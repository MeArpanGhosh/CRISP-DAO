"""Tests for Task 2 (PHOT / daomag), early aperture-only exit, and Task 3 (PICK)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

from neural_daophot.auto_params import characterize_image
from neural_daophot.cli import main as cli_main
from neural_daophot.config import PhotConfig, PickConfig
from neural_daophot.find import run_find
from neural_daophot.phot import APERTURE_APCORR_COLUMNS, APERTURE_BASE_COLUMNS, run_phot
from neural_daophot.pick import (
    PICK_CSV_COLUMNS,
    _select_isolated_candidates,
    calculate_star_morphology,
    run_pick,
    validate_cutout_pixels,
)


def _build_field_with_artifacts(seed=7):
    rng = np.random.default_rng(seed)
    shape = (220, 220)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    fwhm = 3.0
    sigma_psf = fwhm / 2.354820045
    sky = 50.0
    image = rng.normal(sky, 2.5, size=shape)

    clean_stars = [
        (35.2, 40.4, 25000.0),
        (100.6, 45.1, 22000.0),
        (170.3, 50.8, 28000.0),
        (42.7, 115.3, 24000.0),
        (115.4, 120.2, 26000.0),
        (175.1, 130.6, 20000.0),
        (55.5, 180.2, 23000.0),
        (140.8, 178.9, 27000.0),
    ]
    for xc, yc, flux in clean_stars:
        psf = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        psf /= psf.sum()
        image += flux * psf

    # Inject a blended neighbor 6 px from (175.1, 130.6) -> PICK must reject that pair
    psf_blend = np.exp(-((xx - 181.0) ** 2 + (yy - 130.6) ** 2) / (2.0 * sigma_psf**2))
    psf_blend /= psf_blend.sum()
    image += 15000.0 * psf_blend

    # Inject a sharp 1-pixel cosmic ray at (80, 90) -> PICK morphology must reject it
    image[90, 80] += 8000.0

    header = fits.Header()
    header["GAIN"] = 1.5
    header["READNOIS"] = 3.0
    return image.astype(np.float32), header, clean_stars


def test_phot_default_1fwhm_and_custom_overrides(tmp_path):
    image, header, _ = _build_field_with_artifacts()
    auto_params = characterize_image(image, header=header)
    find_tbl = run_find(image, auto_params=auto_params)

    # Default 1.0 * FWHM
    phot_default = run_phot(image, find_tbl, auto_params, config=PhotConfig(), save_plot=False)
    assert np.isclose(phot_default.meta["aperture_radius"], 1.0 * auto_params.fwhm)

    # Custom FWHM multiplier
    phot_mult = run_phot(
        image,
        find_tbl,
        auto_params,
        config=PhotConfig(aperture_fwhm_mult=1.8),
        save_plot=False,
    )
    assert np.isclose(phot_mult.meta["aperture_radius"], 1.8 * auto_params.fwhm)
    assert np.nanmedian(phot_mult["aperture_sum_bkgsub"]) > np.nanmedian(
        phot_default["aperture_sum_bkgsub"]
    )

    # Explicit pixel radius overrides multiplier
    phot_px = run_phot(
        image,
        find_tbl,
        auto_params,
        config=PhotConfig(aperture_fwhm_mult=1.8, aperture_radius=6.2),
        save_plot=False,
    )
    assert np.isclose(phot_px.meta["aperture_radius"], 6.2)


def test_aperture_only_skips_torch_and_preserves_schema(tmp_path):
    image, header, _ = _build_field_with_artifacts()
    fits_path = tmp_path / "ap_only.fits"
    fits.writeto(fits_path, image, header, overwrite=True)

    # Run in a fresh subprocess to prove torch is never imported in --aperture-only mode
    code = (
        "import sys; "
        "from neural_daophot.cli import main; "
        f"rc = main([{str(fits_path)!r}, '--aperture-only', '--quiet']); "
        "sys.exit(0 if (rc == 0 and 'torch' not in sys.modules) else 1)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    ap_csv = tmp_path / "ap_only_aperture_photometry.csv"
    ap_png = tmp_path / "ap_only_aperture_photometry_sources.png"
    meta_json = tmp_path / "ap_only_run_metadata.json"
    assert ap_csv.is_file()
    assert ap_png.is_file()
    assert meta_json.is_file()
    assert not (tmp_path / "ap_only_pick_psf_stars.csv").exists()
    assert not (tmp_path / "ap_only_psf_photometry.csv").exists()
    assert not (tmp_path / "ap_only_allstar_photometry.csv").exists()

    tab = Table.read(ap_csv, format="csv")
    assert tab.colnames == APERTURE_BASE_COLUMNS
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["stop_after"] == "phot"


def test_aperture_only_with_apcorr_appends_columns_and_skips_torch(tmp_path):
    image, header, _ = _build_field_with_artifacts()
    fits_path = tmp_path / "ap_cog.fits"
    fits.writeto(fits_path, image, header, overwrite=True)

    code = (
        "import sys; "
        "from neural_daophot.cli import main; "
        f"rc = main([{str(fits_path)!r}, '--aperture-only', '--aperture-correction', '--quiet']); "
        "sys.exit(0 if (rc == 0 and 'torch' not in sys.modules) else 1)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    tab = Table.read(tmp_path / "ap_cog_aperture_photometry.csv", format="csv")
    assert tab.colnames == APERTURE_APCORR_COLUMNS
    assert (tmp_path / "ap_cog_curve_of_growth.csv").is_file()
    assert (tmp_path / "ap_cog_curve_of_growth.png").is_file()
    assert not (tmp_path / "ap_cog_allstar_photometry.csv").exists()


def test_run_pick_rejects_injected_cosmic_ray_directly():
    image, header, _ = _build_field_with_artifacts()
    auto_params = characterize_image(image, header=header)
    find_tbl = run_find(image, auto_params=auto_params)
    daomag = run_phot(image, find_tbl, auto_params, config=PhotConfig(), save_plot=False)

    # Inject an isolated cosmic ray at empty (145, 82) with clean stamp above datamin
    assert np.all(np.hypot(daomag["xcenter"] - 145.0, daomag["ycenter"] - 82.0) > 20.0)
    img_cr = image.copy()
    img_cr[71:94, 134:157] = auto_params.sky
    img_cr[82, 145] += 8000.0
    cr_row = {
        "xcenter": 145.0,
        "ycenter": 82.0,
        "aperture_sum": 8500.0,
        "aperture_sum_bkgsub": 8000.0,
        "bkg_sum": 500.0,
        "mag_inst": 15.24,
        "mag_err": 0.015,
        "snr": 80.0,
    }
    if "fwhm" in daomag.colnames:
        cr_row["fwhm"] = float(auto_params.fwhm)
    if "ellipticity" in daomag.colnames:
        cr_row["ellipticity"] = 0.0
    daomag.add_row(cr_row)

    picked = run_pick(
        img_cr,
        daomag,
        auto_params=auto_params,
        config=PickConfig(stamp_size=21),
    )
    assert len(picked) >= 5
    assert np.all(np.hypot(picked["xcenter"] - 145.0, picked["ycenter"] - 82.0) > 3.0)

    # Verify 45-deg elongated binary / galaxy is caught by eigenvalue roundness
    yy, xx = np.mgrid[:21, :21]
    xr = (xx - 10.0) * np.cos(np.pi / 4) + (yy - 10.0) * np.sin(np.pi / 4)
    yr = -(xx - 10.0) * np.sin(np.pi / 4) + (yy - 10.0) * np.cos(np.pi / 4)
    elongated = 100.0 + 5000.0 * np.exp(-0.5 * ((xr / 3.0) ** 2 + (yr / 1.2) ** 2))
    _, roundness_45 = calculate_star_morphology(elongated)
    assert abs(roundness_45) > 0.3

    # Faint-neighbor cutoff compares against measured candidate flux (not a 1 ADU floor)
    assert (
        _select_isolated_candidates(
            candidate_indices=np.array([0], dtype=int),
            all_coords=np.array([[30.0, 30.0], [43.0, 43.0]]),
            all_flux=np.array([0.2, 0.2]),
            min_separation=20.0,
            max_stars=5,
            strict_neighbors=False,
            neighbor_flux_ratio=0.1,
            inner_exclusion=4.5,
            cutout_half=10,
        )
        == []
    )

    # Verify outer-corner low-pixel fallback picks a dipped star only via relaxed validation
    img_dip = image.copy()
    # Match each clean source to its daomag row and place the dip at the rounded cutout corner
    cat_xy = np.column_stack([daomag["xcenter"], daomag["ycenter"]])
    clean_coords = [(c[0], c[1]) for c in _build_field_with_artifacts()[2]]
    dipped_indices: list[int] = []
    for sx, sy in clean_coords[2:]:
        row_k = int(np.argmin(np.hypot(cat_xy[:, 0] - sx, cat_xy[:, 1] - sy)))
        dipped_indices.append(row_k)
        xi, yi = (
            int(round(float(daomag["xcenter"][row_k]))),
            int(round(float(daomag["ycenter"][row_k]))),
        )
        img_dip[yi - 10, xi - 10] = auto_params.datamin - 0.5
        cut_test = img_dip[yi - 10 : yi + 11, xi - 10 : xi + 11]
        strict_ok, relaxed_ok = validate_cutout_pixels(
            cut_test,
            datamin=auto_params.datamin,
            datamax=auto_params.datamax,
            sky=auto_params.sky,
            sigma=auto_params.sigma,
            core_half=max(2, int(round(1.5 * auto_params.fwhm))),
        )
        assert (not strict_ok) and relaxed_ok
    dipped_target = (
        float(daomag["xcenter"][dipped_indices[0]]),
        float(daomag["ycenter"][dipped_indices[0]]),
    )
    picked_dip = run_pick(
        img_dip,
        daomag,
        auto_params=auto_params,
        config=PickConfig(stamp_size=21, max_stars=8),
    )
    assert len(picked_dip) >= 3
    assert (
        np.min(
            np.hypot(
                picked_dip["xcenter"] - dipped_target[0], picked_dip["ycenter"] - dipped_target[1]
            )
        )
        < 1.0
    )


def test_pick_rejects_cosmic_ray_and_blended_pair(tmp_path):
    image, header, _ = _build_field_with_artifacts()
    fits_path = tmp_path / "pick_test.fits"
    fits.writeto(fits_path, image, header, overwrite=True)

    rc = cli_main([str(fits_path), "--stop-after", "pick", "--stamp", "21", "--quiet"])
    assert rc == 0

    pick_csv = tmp_path / "pick_test_pick_psf_stars.csv"
    assert pick_csv.is_file()
    assert not (tmp_path / "pick_test_psf_photometry.csv").exists()

    pick_tab = Table.read(pick_csv, format="csv")
    assert pick_tab.colnames == PICK_CSV_COLUMNS
    assert len(pick_tab) >= 5

    # Cosmic ray at (80, 90) must be absent
    assert np.all(np.hypot(pick_tab["xcenter"] - 80.0, pick_tab["ycenter"] - 90.0) > 3.0)
    # Blended pair near (175.1, 130.6) and (181.0, 130.6) must be excluded by isolation cut
    assert np.all(np.hypot(pick_tab["xcenter"] - 175.1, pick_tab["ycenter"] - 130.6) > 3.0)
    assert np.all(np.hypot(pick_tab["xcenter"] - 181.0, pick_tab["ycenter"] - 130.6) > 3.0)


def test_pick_crowded_fallback_vetoes_companion_inside_stamp():
    shape = (200, 200)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    fwhm = 3.0
    sigma_psf = fwhm / 2.354820045
    rng = np.random.default_rng(19)
    sky = 50.0
    image = rng.normal(sky, 1.0, size=shape)

    def _add_star(xc: float, yc: float, flux: float) -> None:
        p = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        p /= p.sum()
        image[:] += flux * p

    # Three primaries have a modest companion outside the 21x21 stamp (13 px on each axis ->
    # dist=18.4 < min_sep=20.0, flux=0.2x) forcing crowded fallback; fourth passes morphology
    # cleanly (symmetric corners keep roundness <= 0.3) yet has (+8, +8) companions inside
    # the 21x21 stamp (>6 px mutual sep, <0.5x flux ratio) that MUST still be vetoed.
    outer_primaries = [(35.0, 40.0), (140.0, 40.0), (40.0, 150.0)]
    for px, py in outer_primaries:
        _add_star(px, py, 20000.0)
        _add_star(px + 13.0, py + 13.0, 4000.0)
    contam_xy = (145.0, 145.0)
    _add_star(contam_xy[0], contam_xy[1], 50000.0)
    for sx in (-8.0, 8.0):
        for sy in (-8.0, 8.0):
            _add_star(contam_xy[0] + sx, contam_xy[1] + sy, 2000.0)

    auto_params = characterize_image(image)
    auto_params.fwhm = fwhm
    find_tbl = run_find(image, auto_params=auto_params)
    daomag = run_phot(
        image, find_tbl, auto_params=auto_params, config=PhotConfig(), save_plot=False
    )
    ci_x, ci_y = int(round(contam_xy[0])), int(round(contam_xy[1]))
    _, contam_round = calculate_star_morphology(image[ci_y - 10 : ci_y + 11, ci_x - 10 : ci_x + 11])
    assert abs(contam_round) <= 0.3
    picked = run_pick(
        image,
        daomag,
        auto_params=auto_params,
        config=PickConfig(stamp_size=21, min_separation=20.0),
    )
    assert len(picked) >= 3
    assert np.all(
        np.hypot(picked["xcenter"] - contam_xy[0], picked["ycenter"] - contam_xy[1]) > 2.0
    )

    # Also verify _select_isolated_candidates vetoes a single (+8, +8) neighbor inside stamp
    # even when min_separation=6.0 < hypot(8, 8) and neighbor_flux_ratio=0.5.
    sel = _select_isolated_candidates(
        candidate_indices=np.array([0, 1, 2], dtype=int),
        all_coords=np.array([[30.0, 30.0], [38.0, 38.0], [100.0, 100.0]]),
        all_flux=np.array([20000.0, 2000.0, 15000.0]),
        min_separation=6.0,
        max_stars=10,
        strict_neighbors=False,
        neighbor_flux_ratio=0.5,
        inner_exclusion=4.5,
        cutout_half=10,
    )
    assert sel == [2]

    # Non-finite (NaN) outer neighbor flux vetoes candidate in faint-wing retry
    sel_nan = _select_isolated_candidates(
        candidate_indices=np.array([0, 1, 2], dtype=int),
        all_coords=np.array([[30.0, 30.0], [43.0, 43.0], [100.0, 100.0]]),
        all_flux=np.array([20000.0, np.nan, 15000.0]),
        min_separation=20.0,
        max_stars=10,
        strict_neighbors=False,
        neighbor_flux_ratio=0.5,
        inner_exclusion=4.5,
        cutout_half=10,
    )
    assert sel_nan == [2]

    # Large explicit aperture pushing r_in outward preserves adequate local sky annulus area
    from neural_daophot.phot import measure_local_annulus_sky

    grad = np.tile(np.linspace(100.0, 200.0, 128), (128, 1))
    r_in, r_out = PhotConfig(aperture_radius=20.99).resolve_annulus_radii(3.0, 20.99)
    assert (r_out - r_in) >= 4.0
    loc_bkg, loc_n = measure_local_annulus_sky(grad, np.array([[64.0, 64.0]]), r_in, r_out, 50.0)
    assert np.isfinite(loc_n[0]) and loc_n[0] >= 20 and abs(loc_bkg[0] - 150.0) < 5.0


def test_pick_resilience_under_deep_noise_flooding():
    shape = (360, 360)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    fwhm = 3.0
    sigma_psf = fwhm / 2.354820045
    sky = 100.0
    rng = np.random.default_rng(73)
    image = rng.normal(sky, 1.5, size=shape)

    def _inject(xc: float, yc: float, flux: float) -> None:
        p = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        image[:] += flux * (p / np.sum(p))

    bright_stars = [(40.0 + 68.0 * (k % 5), 45.0 + 70.0 * (k // 5), 25000.0) for k in range(10)]
    for xc, yc, flx in bright_stars:
        _inject(xc, yc, flx)

    blended_pairs = [
        ((70.0, 260.0, 25000.0), (76.0, 260.0, 12000.0)),
        ((230.0, 265.0, 25000.0), (235.0, 270.0, 6000.0)),
    ]
    for s1, s2 in blended_pairs:
        _inject(*s1)
        _inject(*s2)

    from neural_daophot.auto_params import AutoParams

    ap = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=1.5,
        datamin=sky - 6.0 * 1.5,
        datamax=55000.0,
        detection_threshold=3.0,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=14,
        param_sources={},
    )

    real_rows = [
        *bright_stars,
        blended_pairs[0][0],
        blended_pairs[0][1],
        blended_pairs[1][0],
        blended_pairs[1][1],
    ]
    find_tbl = Table(
        {
            "xcenter": [r[0] for r in real_rows],
            "ycenter": [r[1] for r in real_rows],
        }
    )
    daomag = run_phot(image, find_tbl, ap, config=PhotConfig(), save_plot=False)

    # Flood daomag with 100 faint 2-3 sigma noise detections inside min_separation (3..18 px)
    angles = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    for k, (bx, by, _) in enumerate(bright_stars):
        for j in range(10):
            r = 4.0 + 1.4 * j
            ang = angles[(k + j) % len(angles)]
            nx = float(bx + r * np.cos(ang))
            ny = float(by + r * np.sin(ang))
            snr_noise = 2.0 + 0.1 * j  # 2.0 .. 2.9 sigma
            daomag.add_row(
                {
                    "xcenter": nx,
                    "ycenter": ny,
                    "aperture_sum": sky * 28.0 + 15.0 * snr_noise,
                    "aperture_sum_bkgsub": 15.0 * snr_noise,
                    "bkg_sum": sky * 28.0,
                    "mag_inst": 22.5,
                    "mag_err": 0.4,
                    "snr": snr_noise,
                }
            )

    picked = run_pick(
        image,
        daomag,
        auto_params=ap,
        config=PickConfig(stamp_size=21, min_separation=20.0, max_stars=30),
    )
    assert len(picked) == 10
    for s1, s2 in blended_pairs:
        assert np.all(np.hypot(picked["xcenter"] - s1[0], picked["ycenter"] - s1[1]) > 3.0)
        assert np.all(np.hypot(picked["xcenter"] - s2[0], picked["ycenter"] - s2[1]) > 3.0)
