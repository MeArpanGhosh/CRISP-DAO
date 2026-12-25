"""Tests for Task 6 (Curve-of-Growth & Aperture Correction zero-point tie)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import linear_sum_assignment

from neural_daophot.apcorr import (
    _detect_plateau_mult,
    _estimate_total_tie_uncertainty,
    _match_daomag_to_allstar,
    _sigma_clipped_median_err,
    run_aperture_correction,
)
from neural_daophot.auto_params import AutoParams, characterize_image
from neural_daophot.config import ApcorrConfig, PhotConfig
from neural_daophot.find import run_find
from neural_daophot.neural_epsf import detector_psf_from_oversampled, make_oversampled_moffat
from neural_daophot.phot import APERTURE_APCORR_COLUMNS, run_phot


def _make_cog_test_image(seed: int = 99):
    rng = np.random.default_rng(seed)
    shape = (240, 240)
    sky = 80.0
    image = rng.normal(sky, 2.0, size=shape)
    stamp, ovs = 25, 4
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=2.2, beta=3.0)
    half = stamp // 2

    stars = [
        (45.2, 48.6, 40000.0),
        (120.7, 52.3, 30000.0),
        (190.4, 58.1, 25000.0),
        (52.8, 125.4, 35000.0),
        (125.1, 132.8, 45000.0),
        (192.6, 138.2, 22000.0),
        (60.3, 195.7, 28000.0),
        (155.9, 192.4, 38000.0),
    ]
    for xc, yc, flux in stars:
        xi, yi = int(round(xc)), int(round(yc))
        det = detector_psf_from_oversampled(psf_over, xc - xi, yc - yi, (stamp, stamp), ovs)
        image[yi - half : yi + half + 1, xi - half : xi + half + 1] += flux * det

    header = fits.Header()
    header["GAIN"] = 1.0
    header["READNOIS"] = 2.0
    return image.astype(np.float64), header, stars


@pytest.fixture(scope="module")
def cog_context():
    """Shared synthetic frame, auto-params, FIND/PHOT tables, and mock ALLSTAR table."""
    image, header, stars = _make_cog_test_image()
    auto_params = characterize_image(image, header=header)
    find_tbl = run_find(image, auto_params=auto_params)
    daomag = run_phot(
        image,
        find_tbl,
        auto_params=auto_params,
        config=PhotConfig(aperture_fwhm_mult=1.0, zero_point=25.0),
        save_plot=False,
    )
    allstar = Table()
    allstar["xcenter"] = [s[0] for s in stars]
    allstar["ycenter"] = [s[1] for s in stars]
    true_mags = np.array([25.0 - 2.5 * np.log10(s[2]) for s in stars])
    allstar["mag_inst"] = true_mags + 0.18
    allstar["mag_err"] = np.full(len(stars), 0.005)
    allstar["msky"] = np.full(len(stars), auto_params.sky)
    allstar["niter"] = np.full(len(stars), 2)
    allstar["chi"] = np.ones(len(stars))
    allstar["sharpness"] = np.full(len(stars), 0.7)
    allstar["snr"] = np.full(len(stars), 200.0)
    return {
        "image": image,
        "auto_params": auto_params,
        "find_tbl": find_tbl,
        "daomag": daomag,
        "allstar": allstar,
        "stars": stars,
        "true_mags": true_mags,
    }


def test_cog_convergence_and_zero_point_tie(tmp_path, cog_context):
    image = cog_context["image"]
    auto_params = cog_context["auto_params"]
    daomag = cog_context["daomag"].copy()
    allstar = cog_context["allstar"].copy()
    stars = cog_context["stars"]
    true_mags = cog_context["true_mags"]

    base = str(tmp_path / "cog_tie")
    res_total = run_aperture_correction(
        data=image,
        daomag_table=daomag,
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        allstar_table=allstar,
        output_base=base,
    )

    # CoG delta must be strictly negative (larger aperture captures more wing flux -> brighter mag)
    assert res_total["delta_m_cog"] < -0.1
    assert res_total["plateau_radius_mult"] is not None
    # Unified total zero point must tie daomag and ALLSTAR to ~0.000 mag
    assert abs(res_total["post_tie_median_residual"]) < 0.01
    med_curve = np.asarray(res_total["median_delta_mags"])
    assert med_curve[-1] <= med_curve[0]
    assert np.all(np.diff(med_curve) <= 0.005)

    # Check output files, preserved column order, 1-to-1 source presence, and total tie
    ap_csv = Table.read(f"{base}_aperture_photometry.csv", format="csv")
    assert ap_csv.colnames == APERTURE_APCORR_COLUMNS
    assert len(ap_csv) >= len(stars)
    star_xy = np.array([(s[0], s[1]) for s in stars], dtype=float)
    ap_xy = np.column_stack([ap_csv["xcenter"], ap_csv["ycenter"]])
    dmat = np.hypot(
        star_xy[:, None, 0] - ap_xy[None, :, 0], star_xy[:, None, 1] - ap_xy[None, :, 1]
    )
    row_ind, col_ind = linear_sum_assignment(dmat)
    assert len(row_ind) == len(stars)
    assert np.max(dmat[row_ind, col_ind]) < 0.5
    assert np.max(np.abs(ap_csv["mag_apcorr"][col_ind] - true_mags[row_ind])) < 0.08
    assert (tmp_path / "cog_tie_curve_of_growth.csv").is_file()
    assert (tmp_path / "cog_tie_curve_of_growth.png").is_file()


def test_apcorr_modes_validation_and_fallbacks(tmp_path, cog_context):
    image = cog_context["image"]
    auto_params = cog_context["auto_params"]
    find_tbl = cog_context["find_tbl"]
    daomag = cog_context["daomag"]
    allstar = cog_context["allstar"]
    stars = cog_context["stars"]

    with pytest.raises(ValueError, match="target='allstar' requires"):
        run_aperture_correction(
            data=image,
            daomag_table=daomag.copy(),
            auto_params=auto_params,
            config=ApcorrConfig(target="allstar"),
            allstar_table=None,
        )

    wide_daomag = run_phot(
        image,
        find_tbl,
        auto_params=auto_params,
        config=PhotConfig(aperture_radius=15.0, zero_point=25.0),
        save_plot=False,
    )
    with pytest.raises(ValueError, match="smaller than PHOT aperture"):
        run_aperture_correction(
            data=image,
            daomag_table=wide_daomag,
            auto_params=auto_params,
            config=ApcorrConfig(target="total", cog_radii_mults=(1.0, 2.0, 3.0, 4.0)),
            allstar_table=allstar.copy(),
        )

    # Zero ALLSTAR matches in total mode must leave ALLSTAR calibration NaN, not 0.0
    unmatched_als = allstar.copy()
    unmatched_als["xcenter"] = -50.0
    res_unm = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        allstar_table=unmatched_als,
    )
    assert res_unm["n_matched_stars"] == 0
    assert np.all(np.isnan(unmatched_als["mag_apcorr"]))
    assert np.isnan(res_unm["post_tie_median_residual"])

    # Explicit --apcorr-ref-mult off the default grid must actually be measured
    res_ref38 = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total", ref_radius_mult=3.8),
        allstar_table=allstar.copy(),
    )
    assert np.isclose(res_ref38["ref_radius_mult"], 3.8)
    assert any(np.isclose(r, 3.8) for r in np.asarray(res_ref38["cog_table"]["radius_fwhm_mult"]))
    daomag_38 = run_phot(
        image,
        find_tbl,
        auto_params=auto_params,
        config=PhotConfig(aperture_radius=3.8 * auto_params.fwhm, zero_point=25.0),
        save_plot=False,
    )
    assert (
        abs(float(np.median(daomag_38["mag_inst"] - daomag["mag_inst"])) - res_ref38["delta_m_cog"])
        < 0.02
    )

    # Check target="allstar" and target="aperture" ties
    daomag_copy = daomag.copy()
    allstar_copy = allstar.copy()
    res_als = run_aperture_correction(
        data=image,
        daomag_table=daomag_copy,
        auto_params=auto_params,
        config=ApcorrConfig(target="allstar"),
        allstar_table=allstar_copy,
    )
    assert np.allclose(allstar_copy["mag_apcorr"], allstar_copy["mag_inst"])
    assert abs(res_als["post_tie_median_residual"]) < 0.01
    dm_als = np.hypot(
        np.asarray(daomag_copy["xcenter"])[:, None] - np.asarray(allstar_copy["xcenter"])[None, :],
        np.asarray(daomag_copy["ycenter"])[:, None] - np.asarray(allstar_copy["ycenter"])[None, :],
    )
    r_i, c_i = linear_sum_assignment(dm_als)
    assert (
        abs(float(np.median(daomag_copy["mag_apcorr"][r_i] - allstar_copy["mag_apcorr"][c_i])))
        < 0.01
    )

    daomag_copy2 = daomag.copy()
    allstar_copy2 = allstar.copy()
    res_ap = run_aperture_correction(
        data=image,
        daomag_table=daomag_copy2,
        auto_params=auto_params,
        config=ApcorrConfig(target="aperture"),
        allstar_table=allstar_copy2,
    )
    assert np.allclose(daomag_copy2["mag_apcorr"], daomag_copy2["mag_inst"])
    assert abs(res_ap["post_tie_median_residual"]) < 0.01
    assert (
        abs(float(np.median(daomag_copy2["mag_apcorr"][r_i] - allstar_copy2["mag_apcorr"][c_i])))
        < 0.01
    )

    # Native zero-point tie works even when ref_radius_mult margin exceeds frame size
    res_huge_cog = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="aperture", ref_radius_mult=40.0),
        allstar_table=allstar.copy(),
    )
    assert res_huge_cog["n_cog_stars"] == 0
    assert np.all(np.isnan(res_huge_cog["cog_table"]["mad_delta_mag"]))
    assert res_huge_cog["n_matched_stars"] >= 5
    assert abs(res_huge_cog["post_tie_median_residual"]) < 0.01

    # Full clean catalog fallback ties ALLSTAR when PICK subset has no ALLSTAR matches
    allstar_non_pick = allstar[5:8].copy()
    d_to_nonpick = np.hypot(
        np.asarray(daomag["xcenter"], dtype=float)[:, None]
        - np.asarray(allstar_non_pick["xcenter"], dtype=float)[None, :],
        np.asarray(daomag["ycenter"], dtype=float)[:, None]
        - np.asarray(allstar_non_pick["ycenter"], dtype=float)[None, :],
    )
    disjoint_idx = np.flatnonzero(np.min(d_to_nonpick, axis=1) > 5.0)[:3]
    pick_subset = daomag[disjoint_idx].copy()
    assert len(pick_subset) >= 1
    zero_ap, _, _ = _match_daomag_to_allstar(
        np.column_stack([pick_subset["xcenter"], pick_subset["ycenter"]]),
        np.asarray(pick_subset["mag_inst"], dtype=float),
        np.full(len(pick_subset), np.nan, dtype=float),
        allstar_non_pick,
        fwhm=auto_params.fwhm,
        require_cog_ref=False,
    )
    assert len(zero_ap) == 0
    res_pick_fallback = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        allstar_table=allstar_non_pick,
        pick_table=pick_subset,
    )
    assert res_pick_fallback["n_matched_stars"] >= 1
    assert abs(res_pick_fallback["post_tie_median_residual"]) < 0.01
    assert np.all(np.isfinite(allstar_non_pick["mag_apcorr"]))
    true_mags_all = np.array([25.0 - 2.5 * np.log10(s[2]) for s in stars])
    assert np.max(np.abs(allstar_non_pick["mag_apcorr"] - true_mags_all[5:8])) < 0.08

    # Coordinate-matched 2-star pair exercises sigma-clipping and renders fallback CoG panel
    pair_dmat = np.hypot(
        np.asarray(stars[:2], dtype=float)[:, None, 0] - np.asarray(daomag["xcenter"])[None, :],
        np.asarray(stars[:2], dtype=float)[:, None, 1] - np.asarray(daomag["ycenter"])[None, :],
    )
    _, dm_cols = linear_sum_assignment(pair_dmat)
    two_daomag = daomag[dm_cols].copy()
    two_allstar = allstar[:2].copy()
    two_allstar["mag_inst"] = [two_daomag["mag_inst"][0] - 0.1, two_daomag["mag_inst"][1] - 0.3]
    pre_m, _, _ = _match_daomag_to_allstar(
        np.column_stack([two_daomag["xcenter"], two_daomag["ycenter"]]),
        np.asarray(two_daomag["mag_inst"], dtype=float),
        np.full(2, np.nan, dtype=float),
        two_allstar,
        fwhm=auto_params.fwhm,
        require_cog_ref=False,
    )
    assert len(pre_m) == 2
    res_clipped = run_aperture_correction(
        data=image,
        daomag_table=two_daomag,
        auto_params=auto_params,
        config=ApcorrConfig(target="allstar", sigma_clip=0.1),
        allstar_table=two_allstar,
        output_base=str(tmp_path / "clipped_tie"),
    )
    assert res_clipped["n_matched_stars"] == 0
    assert (tmp_path / "clipped_tie_curve_of_growth.png").is_file()
    with pytest.raises(ValueError, match="sigma_clip"):
        ApcorrConfig(sigma_clip=float("nan"))


def test_apcorr_selects_stars_for_requested_ref_radius():
    """Equal-brightness 13 px stars pass ref_radius_mult=2.0 (6 px) even though 4.0*FWHM rejects."""
    shape = (100, 100)
    fwhm = 3.0
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    sigma_psf = fwhm / 2.354820045
    rng = np.random.default_rng(7)
    img = rng.normal(50.0, 1.0, size=shape)
    tri_xy = [(40.0, 40.0), (53.0, 40.0), (46.5, 51.258)]
    for xc, yc in tri_xy:
        p = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        img += 30000.0 * p / p.sum()
    ap = AutoParams(
        fwhm=fwhm,
        sky=50.0,
        sigma=1.0,
        datamin=45.0,
        datamax=60000.0,
        detection_threshold=5.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=1.0,
        n_initial_sources=3,
        param_sources={},
    )
    find_tbl = Table({"xcenter": [p[0] for p in tri_xy], "ycenter": [p[1] for p in tri_xy]})
    daomag = run_phot(img, find_tbl, ap, PhotConfig(aperture_fwhm_mult=1.0), save_plot=False)
    res_ref2 = run_aperture_correction(
        data=img,
        daomag_table=daomag,
        auto_params=ap,
        config=ApcorrConfig(
            target="total", ref_radius_mult=2.0, cog_radii_mults=(1.0, 1.5, 2.0, 3.0, 4.0)
        ),
    )
    assert res_ref2["per_star_delta_mags"].shape == (3, 5)
    assert np.all(np.isfinite(res_ref2["per_star_delta_mags"][:, :3]))
    assert np.all(np.isnan(res_ref2["per_star_delta_mags"][:, 3:]))
    assert res_ref2["n_cog_stars"] >= 2
    assert np.isfinite(res_ref2["delta_m_cog"]) and res_ref2["delta_m_cog"] < -0.05
    assert np.all(np.isfinite(daomag["mag_apcorr"]))
    # Diagnostic radii beyond 2.0 FWHM are excluded for these 13-px separated stars (stay NaN)
    meds = np.asarray(res_ref2["median_delta_mags"])
    assert np.isnan(meds[-1])

    # Edge-near stars (9 px from edge) step down from 12 px to 6 px when ref_radius_mult is None
    edge_img = rng.normal(50.0, 1.0, size=(80, 80))
    edge_xy = [(9.0, 40.0), (70.0, 40.0), (40.0, 9.0)]
    for xc, yc in edge_xy:
        p = np.exp(-((xx[:80, :80] - xc) ** 2 + (yy[:80, :80] - yc) ** 2) / (2.0 * sigma_psf**2))
        edge_img += 25000.0 * p / p.sum()
    edge_find = Table({"xcenter": [p[0] for p in edge_xy], "ycenter": [p[1] for p in edge_xy]})
    edge_dm = run_phot(edge_img, edge_find, ap, PhotConfig(aperture_fwhm_mult=1.0), save_plot=False)
    res_stepdown = run_aperture_correction(
        data=edge_img,
        daomag_table=edge_dm,
        auto_params=ap,
        config=ApcorrConfig(target="total", cog_radii_mults=(1.0, 2.0, 4.0)),
    )
    assert res_stepdown["n_cog_stars"] >= 2
    assert np.isfinite(res_stepdown["delta_m_cog"]) and res_stepdown["delta_m_cog"] < -0.05
    assert np.all(np.isfinite(edge_dm["mag_apcorr"]))

    # Diagnostic radius exceeding default r_in=13 px uses an outer sky annulus outside the aperture
    wing_img = np.full((120, 120), 50.0, dtype=float)
    yw, xw = np.mgrid[:120, :120]
    broad_wing = 10000.0 * np.exp(-((xw - 60.0) ** 2 + (yw - 60.0) ** 2) / (2.0 * 6.5**2))
    core_raw = np.exp(-((xw - 60.0) ** 2 + (yw - 60.0) ** 2) / (2.0 * sigma_psf**2))
    core_star = 30000.0 * core_raw / core_raw.sum()
    wing_img += core_star + broad_wing / broad_wing.sum() * 10000.0
    wing_ap = run_phot(
        wing_img, Table({"xcenter": [60.0], "ycenter": [60.0]}), ap, PhotConfig(), save_plot=False
    )
    res_wing = run_aperture_correction(
        data=wing_img,
        daomag_table=wing_ap,
        auto_params=ap,
        config=ApcorrConfig(target="total", ref_radius_mult=2.0, cog_radii_mults=(1.0, 2.0, 8.0)),
    )
    # With true background=50, net flux inside 8*FWHM=24 px captures all ~40,000 ADU -> dmag ~ -0.3
    assert (
        np.isfinite(res_wing["median_delta_mags"][-1]) and res_wing["median_delta_mags"][-1] < -0.25
    )

    # One-star tie never reports zero uncertainty
    als_one = Table(
        {
            "xcenter": [40.0],
            "ycenter": [40.0],
            "mag_inst": [14.0],
            "mag_err": [0.03],
        }
    )
    dm_one = daomag[:1].copy()
    dm_one["mag_err"] = [0.02]
    res_one = run_aperture_correction(
        data=img,
        daomag_table=dm_one,
        auto_params=ap,
        config=ApcorrConfig(target="allstar"),
        allstar_table=als_one,
    )
    assert res_one["n_matched_stars"] == 1
    assert (
        np.isfinite(res_one["sigma_ap_psf"])
        and res_one["sigma_ap_psf"] >= np.hypot(0.02, 0.03) - 1e-6
    )

    # Multi-star agreeing tie keeps propagated measurement uncertainty (while exact inputs keep 0.0)
    exact_m, exact_e, exact_n = _sigma_clipped_median_err(np.array([0.2, 0.2]))
    assert np.isclose(exact_m, 0.2) and exact_e == 0.0 and exact_n == 2
    prop_m, prop_e, prop_n = _sigma_clipped_median_err(
        np.array([0.2, 0.2]), point_errors=np.array([0.02, 0.03])
    )
    assert (
        prop_n == 2 and np.isclose(prop_m, 0.2) and np.isclose(prop_e, np.hypot(0.02, 0.03) / 2.0)
    )


def test_apcorr_plateau_detection_and_uncertainty():
    micro_radii = np.array([1.0, 1.001, 1.002, 4.0], dtype=float)
    micro_dm = np.array([0.0, -0.001, -0.002, -0.35], dtype=float)
    assert _detect_plateau_mult(micro_radii, micro_dm, r_ap_mult=1.0, tol_mag=0.005) is None
    assert (
        _detect_plateau_mult(
            np.array([1.0, 1.5, 2.0]), np.array([0.0, -0.2, -0.202]), r_ap_mult=1.0, tol_mag=0.005
        )
        is None
    )

    fine_radii = np.array([1.0, 1.5, 2.0, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6], dtype=float)
    fine_dm = np.array([0.0, -0.15, -0.25, -0.340, -0.341, -0.3415, -0.342, -0.342, -0.342, -0.342])
    assert np.isclose(_detect_plateau_mult(fine_radii, fine_dm, r_ap_mult=1.0, tol_mag=0.005), 3.3)
    # Floating-point step 2.05 - 1.8 = 0.24999999999999978 satisfies 0.25-FWHM spacing
    fp_radii = np.array([1.0, 1.8, 2.05, 2.3], dtype=float)
    fp_dm = np.array([0.0, -0.15, -0.151, -0.151], dtype=float)
    assert np.isclose(_detect_plateau_mult(fp_radii, fp_dm, r_ap_mult=1.0, tol_mag=0.005), 2.05)

    # Without point_errors, single-element median_err returns NaN uncertainty (not 0.0)
    one_med, one_err, one_n = _sigma_clipped_median_err(np.array([1.2]))
    assert np.isclose(one_med, 1.2) and np.isnan(one_err) and one_n == 1

    clipped_med, _, clipped_n = _sigma_clipped_median_err(np.array([0.0, 1.0]), sigma=0.5)
    assert np.isnan(clipped_med) and clipped_n == 0
    sub_r = np.array([1.0, 1.5, 2.0, 2.5], dtype=float)
    per_star = np.array(
        [
            [0.0, -0.10, -0.20, -0.20],
            [0.0, -0.20, np.nan, np.nan],
            [0.0, -0.30, np.nan, np.nan],
        ],
        dtype=float,
    )
    med_sub = np.nanmedian(per_star, axis=0)
    assert _detect_plateau_mult(sub_r, med_sub, 1.0, 0.005, per_star_delta_mags=per_star) is None

    # Triplet continuity: adjacent pairs intersect, yet no star is finite across all 3 radii
    tri_r = np.array([1.0, 1.5, 2.0], dtype=float)
    tri_star = np.array([[0.0, -0.001, np.nan], [np.nan, -0.001, -0.002]], dtype=float)
    assert (
        _detect_plateau_mult(
            tri_r, np.nanmedian(tri_star, axis=0), 1.0, 0.01, per_star_delta_mags=tri_star
        )
        is None
    )

    # Shared-star anticorrelated PHOT offsets cancel out in sigma_psf_to_tot
    cog_map = {0: 0.3, 1: 0.2, 2: 0.1}
    tie_map = {0: -0.1, 1: 0.0, 2: 0.1}
    assert np.isclose(
        _estimate_total_tie_uncertainty(cog_map, tie_map, sigma_clip=3.0, fallback_err=0.5),
        0.0,
        atol=1e-12,
    )
    assert np.isclose(
        _estimate_total_tie_uncertainty(
            {0: 0.0, 1: 0.2}, {0: 0.0, 2: 0.4}, sigma_clip=3.0, fallback_err=0.5
        ),
        0.5,
    )


def test_apcorr_partial_coverage_and_noise_propagation(cog_context):
    image = cog_context["image"]
    auto_params = cog_context["auto_params"]
    find_tbl = cog_context["find_tbl"]
    daomag = cog_context["daomag"]
    allstar = cog_context["allstar"]

    res_micro = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(
            target="total",
            auto_plateau=True,
            cog_radii_mults=(1.0, 1.001, 1.002, 4.0),
        ),
        allstar_table=allstar.copy(),
    )
    assert res_micro["plateau_radius_mult"] is None
    assert np.isclose(res_micro["ref_radius_mult"], 4.0)

    masked_data = image.copy()
    masked_data[0:20, 0:20] = np.nan
    one_masked = find_tbl[:1].copy()
    one_masked["xcenter"] = [5.0]
    one_masked["ycenter"] = [5.0]
    phot_nan = run_phot(masked_data, one_masked, auto_params, PhotConfig(), save_plot=False)
    assert np.isnan(phot_nan["aperture_sum_bkgsub"][0])
    assert np.isnan(phot_nan["flux_err"][0])

    part_img = image.copy()
    pcx, pcy = int(round(float(daomag["xcenter"][0]))), int(round(float(daomag["ycenter"][0])))
    part_img[pcy, pcx] = np.nan
    part_phot = run_phot(part_img, find_tbl, auto_params, PhotConfig(), save_plot=False)
    assert bool(part_phot["partial_coverage"][0]) and 0.0 < part_phot["coverage_frac"][0] < 1.0
    part_apcorr = part_phot.copy()
    res_part = run_aperture_correction(
        data=part_img,
        daomag_table=part_apcorr,
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        pick_table=part_phot[0:1].copy(),
    )
    assert res_part["n_cog_stars"] >= 1
    assert np.all(np.isfinite(part_phot["flux_err"]))
    assert np.isnan(part_apcorr["mag_apcorr"][0]) and np.isnan(part_apcorr["mag_apcorr_err"][0])
    assert np.all(np.isfinite(part_apcorr["mag_apcorr"][1:]))

    res_only_partial = run_aperture_correction(
        data=part_img,
        daomag_table=part_phot[0:1].copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
    )
    assert res_only_partial["n_cog_stars"] == 0
    assert np.isnan(res_only_partial["delta_m_cog"])

    big_img = np.full((64, 64), 100.0, dtype=float)
    big_img[32, 32] = np.nan
    big_phot = run_phot(
        big_img,
        Table({"xcenter": [32.0], "ycenter": [32.0]}),
        auto_params,
        PhotConfig(aperture_radius=21.0),
        save_plot=False,
    )
    assert bool(big_phot["partial_coverage"][0]) is True
    assert 0.99 < float(big_phot["coverage_frac"][0]) < 1.0

    quiet_err = float(daomag["flux_err"][0])
    noisy_img = image.copy()
    yy_n, xx_n = np.mgrid[: image.shape[0], : image.shape[1]]
    rn = np.hypot(xx_n - daomag["xcenter"][0], yy_n - daomag["ycenter"][0])
    ann_mask = (rn >= daomag.meta["annulus_r_in"]) & (rn <= daomag.meta["annulus_r_out"])
    noisy_img[ann_mask] += np.random.default_rng(77).normal(0.0, 40.0, size=int(np.sum(ann_mask)))
    noisy_phot = run_phot(noisy_img, find_tbl[:1], auto_params, PhotConfig(), save_plot=False)
    assert float(noisy_phot["flux_err"][0]) > quiet_err + 40.0


def test_apcorr_total_tie_ref_sky_noise_and_partial_overlap_floor():
    # Partial CoG/ALLSTAR overlap retains positive propagated floor when bootstrap scatter is zero
    cog_equal = {0: 0.2, 1: 0.2, 2: 0.2}
    tie_equal = {0: -0.05, 1: -0.05}
    mixed_err = _estimate_total_tie_uncertainty(
        cog_equal,
        tie_equal,
        sigma_clip=3.0,
        fallback_err=0.5,
        shared_pair_errors={0: 0.04, 1: 0.04},
        cog_point_errors={0: 0.02, 1: 0.02, 2: 0.03},
        tie_point_errors={0: 0.03, 1: 0.03},
    )
    w_a = np.sqrt(np.pi / 2.0) / 3.0
    w_b = 0.5
    cov_ab = 0.5 * (0.04**2 - 0.02**2 - 0.03**2)
    expected_var = (
        2 * ((w_a * 0.02) ** 2 + (w_b * 0.03) ** 2 + 2 * w_a * w_b * cov_ab) + (w_a * 0.03) ** 2
    )
    assert np.isclose(mixed_err, np.sqrt(expected_var), rtol=1e-12)
    # Mixed sample with only shared_pair_errors still keeps nonzero shared error
    assert (
        _estimate_total_tie_uncertainty(
            cog_equal,
            tie_equal,
            sigma_clip=3.0,
            fallback_err=0.5,
            shared_pair_errors={0: 0.04, 1: 0.04},
        )
        > 0.0
    )
    # Full overlap preserves shared-star covariance scaling
    full_err = _estimate_total_tie_uncertainty(
        {0: 0.2, 1: 0.2, 2: 0.2},
        {0: -0.05, 1: -0.05, 2: -0.05},
        sigma_clip=3.0,
        fallback_err=0.5,
        shared_pair_errors={0: 0.04, 1: 0.04, 2: 0.04},
        cog_point_errors={0: 0.02, 1: 0.02, 2: 0.02},
        tie_point_errors={0: 0.03, 1: 0.03, 2: 0.03},
    )
    assert np.isclose(full_err, np.sqrt(np.pi / 2.0) * np.sqrt(3 * 0.04**2) / 3.0, rtol=1e-12)

    # Larger reference aperture sky noise enters total-tie uncertainty even with tiny native errors
    fwhm = 3.0
    shape = (120, 120)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    sigma_psf = fwhm / 2.354820045
    coords = [(35.0, 35.0), (85.0, 35.0), (35.0, 85.0)]
    sky_img = np.full(shape, 100.0, dtype=float)
    for xc, yc in coords:
        prof = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        sky_img += 10000.0 * prof / prof.sum()
    ap_noisy_sky = AutoParams(
        fwhm=fwhm,
        sky=100.0,
        sigma=25.0,
        datamin=0.0,
        datamax=60000.0,
        detection_threshold=5.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=1.0,
        n_initial_sources=3,
        param_sources={},
    )
    dm_base = run_phot(
        sky_img,
        Table({"xcenter": [c[0] for c in coords], "ycenter": [c[1] for c in coords]}),
        ap_noisy_sky,
        PhotConfig(aperture_fwhm_mult=1.0),
        save_plot=False,
    )
    dm_base["mag_err"] = np.full(len(coords), 0.001)
    als_full = Table(
        {
            "xcenter": [c[0] for c in coords],
            "ycenter": [c[1] for c in coords],
            "mag_inst": [15.0, 15.0, 15.0],
            "mag_err": [0.001, 0.001, 0.001],
        }
    )
    res_r1 = run_aperture_correction(
        data=sky_img,
        daomag_table=dm_base.copy(),
        auto_params=ap_noisy_sky,
        config=ApcorrConfig(target="total", ref_radius_mult=1.0, cog_radii_mults=(1.0, 4.0)),
        allstar_table=als_full.copy(),
    )
    res_r4 = run_aperture_correction(
        data=sky_img,
        daomag_table=dm_base.copy(),
        auto_params=ap_noisy_sky,
        config=ApcorrConfig(target="total", ref_radius_mult=4.0, cog_radii_mults=(1.0, 4.0)),
        allstar_table=als_full.copy(),
    )
    assert res_r4["sigma_psf_to_tot"] > 0.015
    assert res_r4["sigma_psf_to_tot"] > 5.0 * res_r1["sigma_psf_to_tot"]

    # End-to-end partial overlap (3 CoG stars vs 2 ALLSTAR matches, equal offsets) stays > 0
    als_partial = als_full[:2].copy()
    res_partial = run_aperture_correction(
        data=sky_img,
        daomag_table=dm_base.copy(),
        auto_params=ap_noisy_sky,
        config=ApcorrConfig(target="total", ref_radius_mult=4.0, cog_radii_mults=(1.0, 4.0)),
        allstar_table=als_partial,
    )
    assert res_partial["n_cog_stars"] == 3 and res_partial["n_matched_stars"] == 2
    assert res_partial["sigma_psf_to_tot"] > 0.015
    assert np.all(np.isfinite(als_partial["mag_apcorr_err"]))

    # Single shared star with point errors uses shared uncertainty instead of fallback quadrature
    single_err = _estimate_total_tie_uncertainty(
        {0: 0.2},
        {0: -0.05},
        sigma_clip=3.0,
        fallback_err=0.5,
        shared_pair_errors={0: 0.05},
        cog_point_errors={0: 0.04},
        tie_point_errors={0: 0.03},
    )
    assert np.isclose(single_err, 0.05)
    assert np.isclose(
        _estimate_total_tie_uncertainty({0: 0.2}, {0: -0.05}, sigma_clip=3.0, fallback_err=0.5), 0.5
    )

    # Signed CoG flux difference keeps positive uncertainty even if noisy ring yields f_ref < f_ap
    dip_ring_img = sky_img.copy()
    rn0 = np.hypot(xx - 35.0, yy - 35.0)
    dip_ring_img[(rn0 > 3.5) & (rn0 <= 12.0)] -= 8.0
    dm_dip = run_phot(
        dip_ring_img,
        Table({"xcenter": [35.0], "ycenter": [35.0]}),
        ap_noisy_sky,
        PhotConfig(aperture_fwhm_mult=1.0),
        save_plot=False,
    )
    res_dip = run_aperture_correction(
        data=dip_ring_img,
        daomag_table=dm_dip,
        auto_params=ap_noisy_sky,
        config=ApcorrConfig(target="total", ref_radius_mult=4.0, cog_radii_mults=(1.0, 4.0)),
    )
    assert res_dip["sigma_cog"] > 0.0

    with pytest.raises(ValueError, match="omit it"):
        ApcorrConfig(target="total", ref_radius_mult=1.0).validate_against_aperture(3.0, 15.0)

    # Zero-CoG diagnostic plot renders clean fallback message instead of +nan marker
    import tempfile as _tf

    from matplotlib.axes import Axes

    from neural_daophot.diagnostics import plot_curve_of_growth

    captured_texts: list[str] = []
    res_zero_cog = run_aperture_correction(
        data=sky_img,
        daomag_table=dm_base.copy(),
        auto_params=ap_noisy_sky,
        config=ApcorrConfig(target="aperture", ref_radius_mult=60.0),
        allstar_table=als_full.copy(),
    )
    orig_ax_text = Axes.text

    def _spy_text(self, *a, **kw):
        if len(a) >= 3 and isinstance(a[2], str):
            captured_texts.append(a[2])
        return orig_ax_text(self, *a, **kw)

    with _tf.TemporaryDirectory() as _td:
        Axes.text = _spy_text
        try:
            plot_curve_of_growth(res_zero_cog, f"{_td}/zero_cog.png")
            assert any("No usable CoG measurements" in t for t in captured_texts)
        finally:
            Axes.text = orig_ax_text


def test_apcorr_excludes_nonconv_nocov_and_nearbound_allstar_flags(cog_context):
    image = cog_context["image"]
    auto_params = cog_context["auto_params"]
    daomag = cog_context["daomag"]
    als_no_flags = cog_context["allstar"].copy()

    # Legacy table without `flags` column keeps all matched stars cleanly
    res_no_flags = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        allstar_table=als_no_flags,
    )
    assert res_no_flags["n_matched_stars"] == 8

    # Stars with flags 8, 16, or 32 are excluded from calibration tie even if bright/matched
    als_flagged = cog_context["allstar"].copy()
    als_flagged["mag_inst"][0] += 2.0
    als_flagged["mag_inst"][1] -= 1.5
    als_flagged["mag_inst"][2] += 1.8
    als_flagged["flags"] = np.array([8, 16, 32, 0, 0, 0, 0, 0], dtype=int)

    res_flagged = run_aperture_correction(
        data=image,
        daomag_table=daomag.copy(),
        auto_params=auto_params,
        config=ApcorrConfig(target="total"),
        allstar_table=als_flagged,
    )
    assert res_flagged["n_matched_stars"] == 5
    assert abs(res_flagged["delta_m_psf_to_tot"] - (-0.18)) < 0.03
    assert np.all(np.isfinite(als_flagged["mag_apcorr"]))
