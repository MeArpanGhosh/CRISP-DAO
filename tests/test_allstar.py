"""Tests for Task 5 (ALLSTAR) multi-iteration PSFPhotometry loop and artifact resilience."""

from __future__ import annotations

import numpy as np
import photutils.psf as ppsf
from astropy.table import Table

from neural_daophot import allstar as allstar_mod
from neural_daophot.allstar import (
    _estimate_local_sky_deltas,
    _run_iterative_photutils,
    run_allstar,
)
from neural_daophot.auto_params import AutoParams
from neural_daophot.cli import _config_from_args, build_parser
from neural_daophot.config import AllstarConfig
from neural_daophot.neural_epsf import make_oversampled_moffat, oversampled_psf_to_photutils_epsf
from neural_daophot.psf import build_static_photutils_model


def _make_allstar_fixture(shape: tuple[int, int] = (96, 96)):
    stamp, ovs = 15, 2
    fwhm = 3.0
    sky, sigma = 100.0, 2.0
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(123)
    img = rng.normal(sky, sigma, size=shape)
    auto_params = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=sigma,
        datamin=sky - 3.0 * sigma,
        datamax=55000.0,
        detection_threshold=5.0 * sigma,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=3,
        param_sources={},
    )
    return img, xx, yy, psf_model, auto_params


def test_allstar_quarantines_diverged_iter1_and_refits_iter2_companion():
    img, xx, yy, psf_model, auto_params = _make_allstar_fixture()
    # Two clean primaries (one blended with an unseeded companion at ~4.8 px) + 1 bad hole seed
    stars = [
        (26.4, 28.7, 22000.0),
        (64.0, 62.0, 24000.0),
        (68.2, 64.3, 6000.0),
    ]
    for xc, yc, flux in stars:
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)
    # Deep negative hole seeded in daomag so iteration 1 fails/diverges on it
    img[20:25, 43:48] -= 3000.0

    daomag = Table(
        {
            "xcenter": [26.4, 64.0, 45.0],
            "ycenter": [28.7, 62.0, 22.0],
            "aperture_sum_bkgsub": [21000.0, 25000.0, 500.0],
        }
    )

    tab, resid = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=2, zero_point=25.0),
        stamp_size=15,
    )

    # All 3 initial guesses + 1 newly found companion = 4 rows; failed hole is quarantined & flagged
    assert len(tab) == 4
    n_finite = int(np.sum(np.isfinite(tab["mag_inst"])))
    assert n_finite == 3
    bad_rows = tab[~np.isfinite(tab["mag_inst"])]
    assert len(bad_rows) == 1
    assert int(bad_rows["niter"][0]) == 1

    good = tab[np.isfinite(tab["mag_inst"])]
    d_comp = np.hypot(good["xcenter"] - 68.2, good["ycenter"] - 64.3)
    comp_idx = int(np.argmin(d_comp))
    assert float(d_comp[comp_idx]) < 0.7
    assert int(good["niter"][comp_idx]) == 2
    true_comp_mag = 25.0 - 2.5 * np.log10(6000.0)
    assert abs(float(good["mag_inst"][comp_idx]) - true_comp_mag) < 0.25

    d_pri = np.hypot(good["xcenter"] - 64.0, good["ycenter"] - 62.0)
    pri_idx = int(np.argmin(d_pri))
    assert int(good["niter"][pri_idx]) == 1
    true_pri_mag = 25.0 - 2.5 * np.log10(24000.0)
    assert abs(float(good["mag_inst"][pri_idx]) - true_pri_mag) < 0.1

    # Also check synthetic ID-tracked survivor + quarantine handling with reordered PSFPhotometry
    orig_phot = ppsf.PSFPhotometry
    call_ids: list[list[int]] = []

    class _ReorderingPhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            call_ids.append([int(v) for v in init_params["id"]])
            out = super().__call__(data, mask=mask, error=error, init_params=init_params)
            if len(out) > 1:
                # Reverse row order by group_id simulation to ensure ID lookup is position-free
                out = out[::-1]
            return out

    allstar_mod.ppsf.PSFPhotometry = _ReorderingPhot
    try:
        reordered_tab, _ = run_allstar(
            data=img,
            daomag_table=daomag,
            psf_model=psf_model,
            auto_params=auto_params,
            config=AllstarConfig(niters=2, zero_point=25.0),
            stamp_size=15,
        )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot

    # Iteration 2 omitted the quarantined ID=3 and added new companion ID=4 cleanly
    assert len(call_ids) == 2
    assert set(call_ids[0]) == {1, 2, 3}
    assert set(call_ids[1]) == {1, 2, 4}
    good_reord = reordered_tab[np.isfinite(reordered_tab["mag_inst"])]
    assert int(np.sum(good_reord["niter"] == 1)) == 2
    assert int(np.sum(good_reord["niter"] == 2)) == 1
    assert np.isfinite(resid[28, 26])


def test_allstar_nir_negative_hole_and_nan_patch_resilience():
    img, xx, yy, psf_model, auto_params = _make_allstar_fixture((110, 110))
    # Bright star, blended companion, isolated star, plus NIR bad patches (deep hole + NaNs)
    stars = [
        (30.2, 30.8, 20000.0),
        (34.7, 32.1, 7000.0),
        (80.5, 78.3, 18000.0),
    ]
    for xc, yc, flux in stars:
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)
    img[72:78, 24:30] -= 3000.0
    img[22:36, 72:86] = np.nan

    # Seed includes real primaries plus one marginal boundary star grazing the NaN corner
    daomag = Table(
        {
            "xcenter": [30.2, 80.5, 73.0],
            "ycenter": [30.8, 78.3, 23.0],
            "aperture_sum_bkgsub": [19000.0, 17000.0, 400.0],
        }
    )

    tab, resid = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=2, zero_point=25.0),
        stamp_size=15,
    )

    good = tab[np.isfinite(tab["mag_inst"])]
    assert len(good) >= 3
    for xc, yc, flux in stars:
        dists = np.hypot(good["xcenter"] - xc, good["ycenter"] - yc)
        best = int(np.argmin(dists))
        assert float(dists[best]) < 0.7
        expected_mag = 25.0 - 2.5 * np.log10(flux)
        assert abs(float(good["mag_inst"][best]) - expected_mag) < 0.25

    valid_bg = np.isfinite(img) & ~((xx >= 24) & (xx < 30) & (yy >= 72) & (yy < 78))
    assert np.all(np.isfinite(resid[valid_bg]))
    assert float(np.std(resid[valid_bg])) < 6.0


def test_allstar_niters3_early_stop_and_niters1_fast_path():
    img, xx, yy, psf_model, auto_params = _make_allstar_fixture()
    # Two initial stars plus one isolated fainter residual star detected on iter 2; iter 3 stops
    stars = [
        (25.5, 25.5, 18000.0),
        (70.5, 26.5, 16000.0),
        (48.2, 68.4, 3000.0),
    ]
    for xc, yc, flux in stars:
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)

    init_guesses = Table(
        {
            "x_0": [25.5, 70.5],
            "y_0": [25.5, 26.5],
            "flux_0": [17000.0, 15000.0],
        }
    )

    orig_phot = ppsf.PSFPhotometry
    orig_finder = allstar_mod.IRAFStarFinder
    phot_calls = 0
    finder_calls = 0

    class _CountingPhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            nonlocal phot_calls
            phot_calls += 1
            return super().__call__(data, mask=mask, error=error, init_params=init_params)

    class _CountingFinder(orig_finder):
        def __call__(self, data, mask=None):
            nonlocal finder_calls
            finder_calls += 1
            return super().__call__(data, mask=mask)

    allstar_mod.ppsf.PSFPhotometry = _CountingPhot
    allstar_mod.IRAFStarFinder = _CountingFinder
    try:
        # niters=1 fast path skips residual finding cleanly
        tab1, _ = _run_iterative_photutils(
            image_sub=img - auto_params.sky,
            error_map=np.full_like(img, auto_params.sigma),
            psf_model=psf_model,
            init_guesses=init_guesses,
            auto_params=auto_params,
            cfg=AllstarConfig(niters=1),
            fit_size=7,
            stamp_size=15,
        )
        assert phot_calls == 1 and finder_calls == 0
        assert list(tab1["iter_detected"]) == [1, 1]

        # niters=3 detects 3rd star on iter 2 residual, then breaks before a 3rd PSFPhotometry pass
        phot_calls = 0
        finder_calls = 0
        tab3, resid3 = _run_iterative_photutils(
            image_sub=img - auto_params.sky,
            error_map=np.full_like(img, auto_params.sigma),
            psf_model=psf_model,
            init_guesses=init_guesses,
            auto_params=auto_params,
            cfg=AllstarConfig(niters=3),
            fit_size=7,
            stamp_size=15,
        )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot
        allstar_mod.IRAFStarFinder = orig_finder

    assert phot_calls == 2
    assert finder_calls == 2
    assert len(tab3) == 3
    by_id = {int(r["id"]): int(r["iter_detected"]) for r in tab3}
    assert by_id == {1: 1, 2: 1, 3: 2}
    assert float(np.std(resid3)) < 4.0


def test_estimate_local_sky_deltas_masking_and_min_pixels():
    img_sub = np.full((60, 60), 7.5, dtype=float)
    img_sub[10:25, 10:25] = -3000.0
    img_sub[10:20, 40:55] = np.nan

    deltas = _estimate_local_sky_deltas(
        img_sub,
        xs=np.array([30.0, 15.0, 47.0]),
        ys=np.array([30.0, 15.0, 15.0]),
        r_in=8.0,
        r_out=13.0,
        datamin_sub=-50.0,
        datamax_sub=500.0,
        min_pixels=10,
    )
    assert np.isclose(deltas[0], 7.5, atol=1e-6)
    assert np.isclose(deltas[1], 7.5, atol=1e-6)
    assert np.isclose(deltas[2], 7.5, atol=1e-6)

    mostly_masked = np.full((40, 40), np.nan, dtype=float)
    mostly_masked[20, 29] = 42.0
    deltas_sparse = _estimate_local_sky_deltas(
        mostly_masked,
        xs=np.array([20.0]),
        ys=np.array([20.0]),
        r_in=7.0,
        r_out=11.0,
        min_pixels=10,
    )
    assert deltas_sparse[0] == 0.0


def test_allstar_local_sky_eliminates_gradient_photometric_drift():
    shape = (160, 160)
    stamp, ovs = 15, 2
    fwhm = 3.0
    global_sky = 1000.0
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(77)

    # Strong 0.5 ADU/px linear gradient (-40 .. +40 ADU across 160 px)
    slope = 0.5
    true_sky_map = global_sky + slope * (yy - 79.5)
    img = true_sky_map + rng.normal(0.0, 1.8, size=shape)

    # Bright + faint stars spanning the gradient, plus deep hole in (35, 28)'s annulus
    faint_coords = [(35.0, 28.0), (120.0, 32.0), (40.0, 128.0), (125.0, 132.0)]
    bright_coords = [(75.0, 35.0), (78.0, 125.0)]
    faint_flux = 1000.0
    bright_flux = 15000.0
    all_stars = [(x, y, faint_flux) for x, y in faint_coords] + [
        (x, y, bright_flux) for x, y in bright_coords
    ]
    for xc, yc, flux in all_stars:
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)

    # Deep negative NIR sky-subtraction hole intersecting faint (35, 28)'s sky annulus (r=13..22)
    img[41:47, 32:38] -= 3000.0

    auto_params = AutoParams(
        fwhm=fwhm,
        sky=global_sky,
        sigma=24.0,
        datamin=global_sky - 3.0 * 24.0,
        datamax=55000.0,
        detection_threshold=5.0 * 24.0,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=len(all_stars),
        param_sources={},
    )
    daomag = Table(
        {
            "xcenter": [s[0] for s in all_stars],
            "ycenter": [s[1] for s in all_stars],
            "aperture_sum_bkgsub": [s[2] for s in all_stars],
        }
    )

    tab_local, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=1, local_sky=True),
        stamp_size=stamp,
    )
    tab_global, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=1, local_sky=False),
        stamp_size=stamp,
    )

    # msky tracks true local sky even with -3000 hole in the annulus
    ys_local = np.asarray(tab_local["ycenter"], dtype=float)
    expected_sky = global_sky + slope * (ys_local - 79.5)
    assert np.allclose(np.asarray(tab_local["msky"], dtype=float), expected_sky, atol=2.0)
    assert np.allclose(np.asarray(tab_global["msky"], dtype=float), global_sky)

    # Compare faint-star magnitude gradient along Y with vs. without local sky
    faint_local = tab_local[: len(faint_coords)]
    faint_global = tab_global[: len(faint_coords)]
    slope_local = float(
        np.polyfit(
            np.asarray(faint_local["ycenter"], dtype=float),
            np.asarray(faint_local["mag_inst"], dtype=float),
            1,
        )[0]
    )
    slope_global = float(
        np.polyfit(
            np.asarray(faint_global["ycenter"], dtype=float),
            np.asarray(faint_global["mag_inst"], dtype=float),
            1,
        )[0]
    )
    assert abs(slope_local) < 0.002
    assert abs(slope_global) > 0.006
    assert abs(slope_local) < 0.2 * abs(slope_global)
    assert np.allclose(np.asarray(faint_local["flux_fit"], dtype=float), faint_flux, rtol=0.12)


def test_allstar_crowded_pair_and_iter2_companion_on_sloped_sky():
    shape = (140, 140)
    stamp, ovs = 15, 2
    fwhm = 3.0
    global_sky = 500.0
    slope = 0.65
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(99)

    img = global_sky + slope * (yy - 69.5) + rng.normal(0.0, 1.8, size=shape)
    # Crowded pair in positive sky region + faint iter-2 companion on the negative sky side
    crowded_1 = (70.0, 102.0, 14000.0)
    crowded_2 = (73.8, 104.2, 5000.0)
    iter2_star = (45.0, 32.0, 1800.0)
    for xc, yc, flux in (crowded_1, crowded_2, iter2_star):
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)

    auto_params = AutoParams(
        fwhm=fwhm,
        sky=global_sky,
        sigma=2.0,
        datamin=global_sky - 150.0,
        datamax=55000.0,
        detection_threshold=10.0,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=2,
        param_sources={},
    )
    daomag = Table(
        {
            "xcenter": [crowded_1[0], crowded_2[0]],
            "ycenter": [crowded_1[1], crowded_2[1]],
            "aperture_sum_bkgsub": [13500.0, 4800.0],
        }
    )

    tab, resid = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=2, local_sky=True),
        stamp_size=stamp,
    )

    assert len(tab) == 3
    xf = np.asarray(tab["xcenter"], dtype=float)
    yf = np.asarray(tab["ycenter"], dtype=float)

    for tx, ty, tf, exp_niter in [
        (*crowded_1, 1),
        (*crowded_2, 1),
        (*iter2_star, 2),
    ]:
        idx = int(np.argmin(np.hypot(xf - tx, yf - ty)))
        assert np.hypot(xf[idx] - tx, yf[idx] - ty) < 0.5
        assert np.isclose(float(tab["flux_fit"][idx]), tf, rtol=0.10)
        assert int(tab["niter"][idx]) == exp_niter
        expected_local = global_sky + slope * (float(yf[idx]) - 69.5)
        assert abs(float(tab["msky"][idx]) - expected_local) < 2.5

    # Residual must subtract PSFs only and preserve the global sky gradient across top vs. bottom
    top_med = float(np.median(resid[115:130, 15:125]))
    bot_med = float(np.median(resid[10:25, 15:125]))
    assert (top_med - bot_med) > 55.0


def test_allstar_no_local_sky_cli_flag_disables_local_sky():
    parser = build_parser()
    default_cfg = _config_from_args(parser.parse_args(["dummy.fits"]))
    opt_out_cfg = _config_from_args(parser.parse_args(["dummy.fits", "--no-local-sky"]))
    assert default_cfg.allstar.local_sky is True
    assert opt_out_cfg.allstar.local_sky is False
    assert opt_out_cfg.allstar.annulus_r_in_fwhm_mult == opt_out_cfg.phot.annulus_r_in_fwhm_mult
    assert opt_out_cfg.allstar.annulus_r_out_offset == opt_out_cfg.phot.annulus_r_out_offset
