"""Tests for Task 5 (ALLSTAR) multi-iteration PSFPhotometry loop and artifact resilience."""

from __future__ import annotations

import logging
import time

import numpy as np
import photutils.psf as ppsf
import pytest
from astropy.table import Table

from neural_daophot import allstar as allstar_mod
from neural_daophot.allstar import (
    _estimate_local_sky_deltas,
    _run_iterative_photutils,
    run_allstar,
)
from neural_daophot.apcorr import run_aperture_correction
from neural_daophot.auto_params import AutoParams
from neural_daophot.cli import _config_from_args, build_parser
from neural_daophot.config import (
    AllstarConfig,
    ApcorrConfig,
    FindConfig,
    PhotConfig,
    PickConfig,
    PipelineConfig,
)
from neural_daophot.find import run_find
from neural_daophot.neural_epsf import make_oversampled_moffat, oversampled_psf_to_photutils_epsf
from neural_daophot.phot import run_phot
from neural_daophot.pick import calculate_star_morphology, run_pick
from neural_daophot.psf import (
    build_safe_source_grouper,
    build_static_photutils_model,
    prepare_fit_inputs,
)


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


def test_allstar_quarantines_diverged_iter1_and_refits_iter2_companion(tmp_path):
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
        output_base=str(tmp_path / "quar"),
    )

    # All 3 valid detections are returned cleanly while failed hole is written to rejected CSV
    assert len(tab) == 3
    assert bool(np.all(np.isfinite(tab["mag_inst"])))
    assert int(tab.meta["rejected_count"]) == 1

    phot_tbl = Table.read(tmp_path / "quar_allstar_photometry.csv", format="csv")
    assert len(phot_tbl) == 3
    assert bool(np.all(np.isfinite(phot_tbl["mag_inst"])))

    rej_tbl = Table.read(tmp_path / "quar_allstar_rejected.csv", format="csv")
    assert len(rej_tbl) == 1
    assert int(rej_tbl["niter"][0]) == 1
    assert not np.isfinite(float(rej_tbl["mag_inst"][0]))

    d_comp = np.hypot(tab["xcenter"] - 68.2, tab["ycenter"] - 64.3)
    comp_idx = int(np.argmin(d_comp))
    assert float(d_comp[comp_idx]) < 0.7
    assert int(tab["niter"][comp_idx]) == 2
    true_comp_mag = 25.0 - 2.5 * np.log10(6000.0)
    assert abs(float(tab["mag_inst"][comp_idx]) - true_comp_mag) < 0.25

    d_pri = np.hypot(tab["xcenter"] - 64.0, tab["ycenter"] - 62.0)
    pri_idx = int(np.argmin(d_pri))
    assert int(tab["niter"][pri_idx]) == 1
    true_pri_mag = 25.0 - 2.5 * np.log10(24000.0)
    assert abs(float(tab["mag_inst"][pri_idx]) - true_pri_mag) < 0.1

    # Also check synthetic ID-tracked survivor + quarantine handling with reordered PSFPhotometry
    orig_phot = ppsf.PSFPhotometry
    orig_call = allstar_mod._call_psf_photometry
    outer_ids: list[list[int]] = []
    call_ids: list[list[int]] = []

    def _spy_call(fitter, *args, init_params=None, **kwargs):
        if init_params is not None and "id" in init_params.colnames:
            outer_ids.append([int(v) for v in init_params["id"]])
        return orig_call(fitter, *args, init_params=init_params, **kwargs)

    class _ReorderingPhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            call_ids.append([int(v) for v in init_params["id"]])
            out = super().__call__(data, mask=mask, error=error, init_params=init_params)
            if len(out) > 1:
                # Reverse row order by group_id simulation to ensure ID lookup is position-free
                out = out[::-1]
            return out

    allstar_mod.ppsf.PSFPhotometry = _ReorderingPhot
    allstar_mod._call_psf_photometry = _spy_call
    try:
        reordered_tab, _ = run_allstar(
            data=img,
            daomag_table=daomag,
            psf_model=psf_model,
            auto_params=auto_params,
            config=AllstarConfig(niters=2, zero_point=25.0),
            stamp_size=15,
            output_base=str(tmp_path / "reord"),
        )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot
        allstar_mod._call_psf_photometry = orig_call

    # Outer IDs omitted quarantined ID=3 while inner PSFPhotometry received contiguous 1..N IDs
    assert len(outer_ids) == 2
    assert set(outer_ids[0]) == {1, 2, 3}
    assert set(outer_ids[1]) == {1, 2, 4}
    assert len(call_ids) == 2
    assert call_ids[0] == [1, 2, 3]
    assert call_ids[1] == [1, 2, 3]
    assert len(reordered_tab) == 3
    assert bool(np.all(np.isfinite(reordered_tab["mag_inst"])))
    assert int(reordered_tab.meta["rejected_count"]) == 1
    assert int(np.sum(reordered_tab["niter"] == 1)) == 2
    assert int(np.sum(reordered_tab["niter"] == 2)) == 1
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
        assert np.isclose(float(tab["flux_fit"][idx]), tf, rtol=0.12)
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


def test_close_pair_detection_and_isolation_audits():
    shape = (180, 180)
    stamp, ovs = 15, 2
    fwhm = 3.0
    sky, sigma = 100.0, 2.0
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=2.2, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(17)
    img = rng.normal(sky, sigma, size=shape)

    # 4 isolated bright references + 1 close pair at 4.6 px (1.53 * FWHM)
    isolated = [
        (30.0, 30.0, 22000.0),
        (145.0, 32.0, 21000.0),
        (32.0, 145.0, 20000.0),
        (145.0, 145.0, 19000.0),
    ]
    pair_1 = (90.0, 90.0, 9500.0)
    pair_2 = (94.6, 90.0, 7500.0)
    for xc, yc, flux in [*isolated, pair_1, pair_2]:
        img += np.asarray(psf_model.evaluate(xx, yy, flux, xc, yc), dtype=float)

    ap = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=sigma,
        datamin=sky - 3.0 * sigma,
        datamax=55000.0,
        detection_threshold=5.0 * sigma,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=6,
        param_sources={},
    )

    find_default = run_find(img, auto_params=ap, config=FindConfig(min_separation_fwhm=0.75))
    find_old_sep = run_find(img, auto_params=ap, config=FindConfig(min_separation_fwhm=2.5))

    def _pair_hits(tab):
        d1 = np.hypot(tab["xcenter"] - pair_1[0], tab["ycenter"] - pair_1[1])
        d2 = np.hypot(tab["xcenter"] - pair_2[0], tab["ycenter"] - pair_2[1])
        return (len(d1) > 0 and float(np.min(d1)) < 1.0), (len(d2) > 0 and float(np.min(d2)) < 1.0)

    assert _pair_hits(find_default) == (True, True)
    assert _pair_hits(find_old_sep) == (True, False)

    daomag = run_phot(img, find_table=find_default, auto_params=ap, config=PhotConfig())
    pick_tbl = run_pick(img, daomag_table=daomag, auto_params=ap, config=PickConfig())
    assert len(pick_tbl) >= 3
    for px, py in (pair_1[:2], pair_2[:2]):
        d_pick = np.hypot(
            np.asarray(pick_tbl["xcenter"], dtype=float) - px,
            np.asarray(pick_tbl["ycenter"], dtype=float) - py,
        )
        assert float(np.min(d_pick)) > 15.0

    als_tab, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=ap,
        config=AllstarConfig(niters=3, min_separation_fwhm=0.75),
        stamp_size=stamp,
    )
    for tx, ty, tf in (*isolated, pair_1, pair_2):
        dists = np.hypot(als_tab["xcenter"] - tx, als_tab["ycenter"] - ty)
        idx = int(np.argmin(dists))
        assert float(dists[idx]) < 0.45
        assert np.isclose(float(als_tab["flux_fit"][idx]), tf, rtol=0.12)

    apcorr_res = run_aperture_correction(
        data=img,
        daomag_table=daomag,
        auto_params=ap,
        allstar_table=als_tab,
        pick_table=pick_tbl,
    )
    assert 3 <= apcorr_res["n_cog_stars"] <= 4
    assert np.isfinite(apcorr_res["delta_m_cog"])

    # Bounded SourceGrouper keeps mega-clumps <= max_group_size while defaulting to exact grouping
    chain_x = np.linspace(10.0, 90.0, 20)
    chain_y = np.full(20, 50.0)
    unbounded = build_safe_source_grouper(8.0)(chain_x, chain_y)
    bounded = build_safe_source_grouper(8.0, max_group_size=6)(chain_x, chain_y)
    assert len(np.unique(unbounded)) == 1
    assert np.max(np.bincount(bounded)[1:]) <= 6


def test_allstar_faint_wing_companion_and_bright_ghost_guard():
    shape = (120, 120)
    stamp, ovs = 15, 2
    fwhm = 3.0
    sky, sigma = 100.0, 2.0
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=2.0, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(31)
    img = rng.normal(sky, sigma, size=shape)

    # Primary + unseeded faint wing companion at ~1.78 * FWHM
    primary = (72.0, 68.0, 35000.0)
    wing_comp = (77.2, 69.2, 1800.0)
    # Very bright primary + weak (<4% peak) mismatch ghost inside < 1.0 * FWHM
    ultra_bright = (32.0, 34.0, 120000.0)
    img += np.asarray(psf_model.evaluate(xx, yy, primary[2], primary[0], primary[1]), dtype=float)
    img += np.asarray(
        psf_model.evaluate(xx, yy, wing_comp[2], wing_comp[0], wing_comp[1]), dtype=float
    )
    img += np.asarray(
        psf_model.evaluate(xx, yy, ultra_bright[2], ultra_bright[0], ultra_bright[1]), dtype=float
    )
    # Inject a weak PSF mismatch ghost (peak ~ 140 ADU < 4% of ultra_bright core) at d = 2.6 px
    img += 140.0 * np.exp(-((xx - 34.6) ** 2 + (yy - 34.0) ** 2) / (2.0 * 1.1**2))

    ap = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=sigma,
        datamin=sky - 3.0 * sigma,
        datamax=55000.0,
        detection_threshold=5.0 * sigma,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=2,
        param_sources={},
    )
    daomag = Table(
        {
            "xcenter": [primary[0], ultra_bright[0]],
            "ycenter": [primary[1], ultra_bright[1]],
            "aperture_sum_bkgsub": [primary[2], ultra_bright[2]],
        }
    )

    tab, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=ap,
        config=AllstarConfig(niters=3, min_separation_fwhm=0.75),
        stamp_size=stamp,
    )

    xf = np.asarray(tab["xcenter"], dtype=float)
    yf = np.asarray(tab["ycenter"], dtype=float)

    # Wing companion recovered on iter 2 and jointly refitted accurately
    d_comp = np.hypot(xf - wing_comp[0], yf - wing_comp[1])
    comp_idx = int(np.argmin(d_comp))
    assert float(d_comp[comp_idx]) < 0.55
    assert int(tab["niter"][comp_idx]) == 2
    assert np.isclose(float(tab["flux_fit"][comp_idx]), wing_comp[2], rtol=0.15)

    # Ultra-bright star does not spuriously multiply into its weak <1 FWHM wing ghost
    near_ultra = np.hypot(xf - ultra_bright[0], yf - ultra_bright[1]) < 4.0
    assert int(np.sum(near_ultra)) == 1
    assert len(tab) == 3


def test_percolated_dense_cluster_respects_max_group_size_and_runtime(caplog):
    shape = (110, 140)
    stamp, ovs = 15, 2
    fwhm = 3.0
    sky, sigma = 100.0, 2.0
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    psf_model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.random.default_rng(55).normal(sky, sigma, size=shape)

    gx, gy = np.meshgrid(np.arange(24.0, 104.0, 4.0), np.arange(24.0, 64.0, 4.0))
    pts_x = gx.ravel()
    pts_y = gy.ravel()
    assert len(pts_x) == 200

    # Verify PCA bisection deterministically splits a single percolated mega-group <= cap
    grouping_radius = 2.0 * fwhm  # 6.0 px > 4.0 px spacing -> 1 connected component of 200
    assert len(np.unique(build_safe_source_grouper(grouping_radius)(pts_x, pts_y))) == 1
    capped_a = build_safe_source_grouper(grouping_radius, max_group_size=12)(pts_x, pts_y)
    capped_b = build_safe_source_grouper(grouping_radius, max_group_size=12)(pts_x, pts_y)
    assert np.array_equal(capped_a, capped_b)
    assert int(np.max(np.bincount(capped_a)[1:])) <= 12
    assert len(np.unique(capped_a)) >= 17

    # CLI --max-group-size propagates cleanly to Psf and Allstar configs
    parsed_cfg = _config_from_args(
        build_parser().parse_args(["dummy.fits", "--max-group-size", "12"])
    )
    assert parsed_cfg.psf.max_group_size == 12
    assert parsed_cfg.allstar.max_group_size == 12

    for xc, yc in zip(pts_x, pts_y, strict=True):
        img += np.asarray(psf_model.evaluate(xx, yy, 2500.0, float(xc), float(yc)), dtype=float)

    ap = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=sigma,
        datamin=sky - 3.0 * sigma,
        datamax=55000.0,
        detection_threshold=5.0 * sigma,
        saturation=65000.0,
        gain=2.0,
        readnoise=3.0,
        n_initial_sources=200,
        param_sources={},
    )
    daomag = Table(
        {
            "xcenter": pts_x,
            "ycenter": pts_y,
            "aperture_sum_bkgsub": np.full(200, 2200.0),
            "mag_inst": np.full(200, 16.6),
            "snr": np.full(200, 25.0),
        }
    )

    with caplog.at_level(logging.INFO, logger="neural_daophot"):
        t0 = time.perf_counter()
        tab, _ = run_allstar(
            data=img,
            daomag_table=daomag,
            psf_model=psf_model,
            auto_params=ap,
            config=AllstarConfig(niters=1, max_group_size=12),
            stamp_size=stamp,
        )
        elapsed = time.perf_counter() - t0

    assert elapsed < 20.0
    assert len(tab) == 200
    assert int(np.max(np.bincount(np.asarray(tab["group_id"], dtype=int))[1:])) <= 12
    info_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    assert any(
        "200 source(s)" in msg
        and "group(s)" in msg
        and "max=12" in msg
        and "p95=" in msg
        and "cap=12" in msg
        for msg in info_msgs
    )


def test_prepare_fit_inputs_filters_invalid_and_low_snr_phot_junk():
    tbl = Table(
        {
            "xcenter": [30.0, 34.5, 50.0, 60.0, 70.0, 80.0],
            "ycenter": [30.0, 30.0, 50.0, 50.0, 50.0, 50.0],
            "aperture_sum_bkgsub": [5000.0, 2200.0, -40.0, 0.0, 15.0, 2000.0],
            "mag_inst": [15.7, 16.6, np.nan, np.nan, 22.0, np.nan],
            "snr": [45.0, 22.0, -2.0, 0.0, 0.4, 15.0],
        }
    )
    init = prepare_fit_inputs(tbl, (100, 100), fit_size=7, min_fit_snr=1.0)
    # Only the two valid positive-flux, finite-mag, SNR >= 1.0 blended pair components survive
    assert len(init) == 2
    assert np.allclose(np.asarray(init["x_0"], dtype=float), [30.0, 34.5])


def test_allstar_dense_crowded_cluster_max_group_size_8_fast():
    default_als = AllstarConfig()
    default_pipe = PipelineConfig()
    assert default_als.max_group_size == 8
    assert default_als.fitter_maxiters == 200
    assert default_pipe.psf.max_group_size == 8
    assert default_pipe.psf.fitter_maxiters == 200

    img, xx, yy, psf_model, auto_params = _make_allstar_fixture(shape=(140, 140))
    rng = np.random.default_rng(77)
    gx, gy = np.meshgrid(np.linspace(30.0, 90.2, 15), np.linspace(30.0, 68.7, 10))
    xs = gx.ravel() + rng.uniform(-0.35, 0.35, size=150)
    ys = gy.ravel() + rng.uniform(-0.35, 0.35, size=150)
    fluxes = np.full(150, 10000.0, dtype=float)
    for xc, yc, flx in zip(xs, ys, fluxes, strict=True):
        img += np.asarray(psf_model.evaluate(xx, yy, float(flx), float(xc), float(yc)), dtype=float)

    gids = build_safe_source_grouper(2.0 * auto_params.fwhm, max_group_size=8)(xs, ys)
    _, counts = np.unique(gids, return_counts=True)
    assert len(counts) >= 19
    assert int(counts.max()) <= 8

    daomag = Table(
        {
            "xcenter": xs,
            "ycenter": ys,
            "aperture_sum_bkgsub": fluxes * rng.uniform(0.9, 1.1, size=150),
        }
    )

    t0 = time.perf_counter()
    tab, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=psf_model,
        auto_params=auto_params,
        config=AllstarConfig(niters=1, max_group_size=8, fitter_maxiters=200, zero_point=25.0),
        stamp_size=15,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 20.0
    assert len(tab) >= 145
    assert bool(np.all(np.isfinite(tab["mag_inst"])))


def test_allstar_protects_bright_core_from_splitting_while_recovering_companion(tmp_path):
    shape = (160, 160)
    stamp, ovs = 15, 2
    fwhm = 3.0
    sky, sigma = 100.0, 2.0
    psf_nom = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    psf_pert = make_oversampled_moffat(stamp, ovs, alpha=1.8 * 1.05, beta=3.0)
    model_nom = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_nom, ovs), ovs)
    model_pert = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_pert, ovs), ovs)

    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(515)
    img = rng.normal(sky, sigma, size=shape)

    bright = (60.3, 60.4, 90000.0)
    companion = (60.3 + 2.0 * fwhm, 60.4, 4500.0)
    isolated = [
        (25.0, 25.0, 30000.0),
        (130.0, 30.0, 30000.0),
        (30.0, 130.0, 30000.0),
    ]
    img += np.asarray(model_pert.evaluate(xx, yy, bright[2], bright[0], bright[1]), dtype=float)
    img += np.asarray(
        model_nom.evaluate(xx, yy, companion[2], companion[0], companion[1]), dtype=float
    )
    for ix, iy, iflux in isolated:
        img += np.asarray(model_nom.evaluate(xx, yy, iflux, ix, iy), dtype=float)

    ap = AutoParams(
        fwhm=fwhm,
        sky=sky,
        sigma=sigma,
        datamin=sky - 3.0 * sigma,
        datamax=60000.0,
        detection_threshold=4.0 * sigma,
        saturation=65000.0,
        gain=1.0,
        readnoise=2.0,
        n_initial_sources=4,
        param_sources={},
    )
    seeded = [bright, *isolated]
    seed_find = Table(
        {
            "id": np.arange(1, len(seeded) + 1),
            "xcenter": [s[0] for s in seeded],
            "ycenter": [s[1] for s in seeded],
        }
    )
    daomag = run_phot(img, find_table=seed_find, auto_params=ap, config=PhotConfig(zero_point=25.0))
    pick_tbl = run_pick(img, daomag_table=daomag, auto_params=ap, config=PickConfig())

    als_tab, _ = run_allstar(
        data=img,
        daomag_table=daomag,
        psf_model=model_nom,
        auto_params=ap,
        config=AllstarConfig(niters=2, zero_point=25.0),
        stamp_size=stamp,
        output_base=str(tmp_path / "core"),
    )

    d_core = np.hypot(als_tab["xcenter"] - bright[0], als_tab["ycenter"] - bright[1])
    near_core_idx = np.where(d_core < 1.0 * fwhm)[0]
    assert len(near_core_idx) == 1
    assert int(als_tab["niter"][near_core_idx[0]]) == 1
    true_bright_mag = 25.0 - 2.5 * np.log10(bright[2])
    assert abs(float(als_tab["mag_inst"][near_core_idx[0]]) - true_bright_mag) < 0.05

    d_comp = np.hypot(als_tab["xcenter"] - companion[0], als_tab["ycenter"] - companion[1])
    comp_idx = int(np.argmin(d_comp))
    assert float(d_comp[comp_idx]) < 0.7
    assert int(als_tab["niter"][comp_idx]) == 2
    true_comp_mag = 25.0 - 2.5 * np.log10(companion[2])
    assert abs(float(als_tab["mag_inst"][comp_idx]) - true_comp_mag) < 0.25

    apcorr_res = run_aperture_correction(
        data=img,
        daomag_table=daomag,
        auto_params=ap,
        config=ApcorrConfig(enabled=True),
        allstar_table=als_tab,
        pick_table=pick_tbl,
        output_base=str(tmp_path / "core"),
    )
    assert apcorr_res["sigma_cog"] < 0.04
    assert apcorr_res["sigma_ap_psf"] < 0.04
    assert float(np.median(als_tab["mag_apcorr_err"])) < 0.05


def test_sharpness_guard_and_allstar_rejected_csv_split(tmp_path):
    # Guarded sharpness never explodes to +-1e4/1e5 when surrounding denominator is <= 0 or tiny
    flat_neg_ring = np.full((15, 15), 100.0, dtype=float)
    flat_neg_ring[7, 7] = 100.5
    sharp_zero, _ = calculate_star_morphology(flat_neg_ring, border=3)
    assert np.isnan(sharp_zero)

    noisy_tiny_denom = np.full((15, 15), 100.0, dtype=float)
    noisy_tiny_denom[:3, ::2] = 105.0
    noisy_tiny_denom[:3, 1::2] = 95.0
    noisy_tiny_denom[6:9, 6:9] = 100.0 + 1e-5
    noisy_tiny_denom[7, 7] = 102.0
    sharp_tiny, _ = calculate_star_morphology(noisy_tiny_denom, border=3)
    assert np.isnan(sharp_tiny)

    psf_over = make_oversampled_moffat(15, 2, alpha=1.8, beta=3.0)
    model = build_static_photutils_model(oversampled_psf_to_photutils_epsf(psf_over, 2), 2)
    yy, xx = np.mgrid[:15, :15]
    valid_cutout = 100.0 + np.asarray(model.evaluate(xx, yy, 10000.0, 7.0, 7.0), dtype=float)
    sharp_ok, _ = calculate_star_morphology(valid_cutout, border=3)
    assert np.isfinite(sharp_ok)
    assert 0.1 < sharp_ok < 5.0

    # Mixed ALLSTAR outcome: NaN magnitude + out-of-bounds rows go strictly to rejected CSV
    img, xx_f, yy_f, psf_model, auto_params = _make_allstar_fixture()
    stars = [
        (26.0, 26.0, 18000.0),
        (70.0, 70.0, 16000.0),
        (45.0, 45.0, 5000.0),
        (12.0, 48.0, 5000.0),
    ]
    for xc, yc, flx in stars:
        img += np.asarray(psf_model.evaluate(xx_f, yy_f, flx, xc, yc), dtype=float)
    daomag = Table(
        {
            "xcenter": [s[0] for s in stars],
            "ycenter": [s[1] for s in stars],
            "aperture_sum_bkgsub": [s[2] for s in stars],
        }
    )

    orig_phot = ppsf.PSFPhotometry

    class _MixedOutcomePhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            out = super().__call__(data, mask=mask, error=error, init_params=init_params)
            flux_col = "flux_fit" if "flux_fit" in out.colnames else "flux"
            x_col = "x_fit" if "x_fit" in out.colnames else "xcenter"
            y_col = "y_fit" if "y_fit" in out.colnames else "ycenter"
            if "id" in out.colnames:
                mask_zero = np.asarray(out["id"], dtype=int) == 3
                mask_oob = np.asarray(out["id"], dtype=int) == 4
            else:
                mask_zero = np.arange(len(out)) == 2
                mask_oob = np.arange(len(out)) == 3
            out[flux_col][mask_zero] = 0.0
            out[x_col][mask_oob] = -2.5
            out[y_col][mask_oob] = 48.0
            return out

    allstar_mod.ppsf.PSFPhotometry = _MixedOutcomePhot
    try:
        tab, _ = run_allstar(
            data=img,
            daomag_table=daomag,
            psf_model=psf_model,
            auto_params=auto_params,
            config=AllstarConfig(niters=1, zero_point=25.0),
            stamp_size=15,
            output_base=str(tmp_path / "split"),
        )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot

    assert len(tab) == 2
    assert int(tab.meta["rejected_count"]) == 2
    assert bool(np.all(np.isfinite(tab["mag_inst"])))

    phot_tbl = Table.read(tmp_path / "split_allstar_photometry.csv", format="csv")
    assert len(phot_tbl) == 2
    assert bool(np.all(np.isfinite(phot_tbl["mag_inst"])))
    xs_out = np.asarray(phot_tbl["xcenter"], dtype=float)
    ys_out = np.asarray(phot_tbl["ycenter"], dtype=float)
    assert bool(np.all((xs_out >= 0.0) & (xs_out <= 96.0) & (ys_out >= 0.0) & (ys_out <= 96.0)))
    sharp_vals = np.asarray(phot_tbl["sharpness"], dtype=float)
    finite_sharp = sharp_vals[np.isfinite(sharp_vals)]
    assert bool(np.all(np.abs(finite_sharp) < 1e3))

    rej_tbl = Table.read(tmp_path / "split_allstar_rejected.csv", format="csv")
    assert len(rej_tbl) == 2
    rej_mags = np.asarray(rej_tbl["mag_inst"], dtype=float)
    rej_xs = np.asarray(rej_tbl["xcenter"], dtype=float)
    assert int(np.sum(~np.isfinite(rej_mags))) == 1
    assert int(np.sum(rej_xs < 0.0)) == 1


def test_allstar_constructs_fresh_fitter_for_each_iteration():
    img, xx, yy, psf_model, auto_params = _make_allstar_fixture()
    stars = [
        (26.4, 28.7, 22000.0),
        (64.0, 62.0, 24000.0),
        (68.2, 64.3, 6000.0),
    ]
    for xc, yc, flx in stars:
        img += np.asarray(psf_model.evaluate(xx, yy, flx, xc, yc), dtype=float)

    daomag = Table(
        {
            "xcenter": [26.4, 64.0],
            "ycenter": [28.7, 62.0],
            "aperture_sum_bkgsub": [21000.0, 24000.0],
        }
    )

    orig_make_fitter = allstar_mod._make_psf_photometry_fitter
    orig_call_fitter = allstar_mod._call_psf_photometry
    created_ids: list[int] = []
    called_ids: list[int] = []
    invoke_counts: dict[int, int] = {}

    def _spy_make_fitter(*args, **kwargs):
        fitter = orig_make_fitter(*args, **kwargs)
        fid = id(fitter)
        created_ids.append(fid)
        invoke_counts[fid] = 0
        return fitter

    def _spy_call_fitter(fitter, *args, **kwargs):
        fid = id(fitter)
        invoke_counts[fid] = invoke_counts.get(fid, 0) + 1
        if invoke_counts[fid] > 1:
            raise RuntimeError(f"Reused PSFPhotometry instance across iterations (id={fid})")
        called_ids.append(fid)
        return orig_call_fitter(fitter, *args, **kwargs)

    allstar_mod._make_psf_photometry_fitter = _spy_make_fitter
    allstar_mod._call_psf_photometry = _spy_call_fitter
    try:
        tab, _ = run_allstar(
            data=img,
            daomag_table=daomag,
            psf_model=psf_model,
            auto_params=auto_params,
            config=AllstarConfig(niters=3, zero_point=25.0),
            stamp_size=15,
        )
    finally:
        allstar_mod._make_psf_photometry_fitter = orig_make_fitter
        allstar_mod._call_psf_photometry = orig_call_fitter

    assert len(created_ids) == 2
    assert len(called_ids) == 2
    assert len(set(called_ids)) == 2
    assert created_ids == called_ids
    assert len(tab) == 3
    assert int(np.sum(tab["niter"] == 1)) == 2
    assert int(np.sum(tab["niter"] == 2)) == 1


def test_call_psf_photometry_normalizes_and_restores_noncontiguous_ids():
    class _StrictContiguousFitter:
        def __init__(self):
            self.seen_ids: list[int] = []

        def __call__(self, data, *, init_params=None, error=None, mask=None):
            ids = [int(v) for v in init_params["id"]]
            self.seen_ids = ids
            if ids != list(range(1, len(ids) + 1)):
                raise ValueError(f"Non-contiguous IDs rejected: {ids}")
            # Return rows in reordered group sequence [3, 1, 2]
            order = [2, 0, 1]
            return Table(
                {
                    "id": np.array([ids[i] for i in order], dtype=int),
                    "x_fit": np.array([float(init_params["x_init"][i]) + 0.1 for i in order]),
                    "y_fit": np.array([float(init_params["y_init"][i]) - 0.1 for i in order]),
                    "flux_fit": np.array([float(init_params["flux_init"][i]) for i in order]),
                }
            )

    init = Table(
        {
            "id": np.array([1, 2, 4], dtype=int),
            "x_init": np.array([10.0, 20.0, 30.0]),
            "y_init": np.array([15.0, 25.0, 35.0]),
            "flux_init": np.array([1000.0, 2000.0, 4000.0]),
        }
    )
    fitter = _StrictContiguousFitter()
    img = np.zeros((50, 50), dtype=float)
    err = np.ones((50, 50), dtype=float)
    nan_mask = np.zeros((50, 50), dtype=bool)

    res = allstar_mod._call_psf_photometry(
        fitter,
        image_sub=img,
        error_map=err,
        nan_mask=nan_mask,
        has_nans=False,
        init_params=init,
    )

    assert fitter.seen_ids == [1, 2, 3]
    assert list(res["id"]) == [4, 1, 2]
    assert np.allclose(res["flux_fit"], [4000.0, 1000.0, 2000.0])
    assert list(init["id"]) == [1, 2, 4]


def test_allstar_flag8_gate_and_csv_flags_column(tmp_path, caplog):
    default_cfg = AllstarConfig()
    assert default_cfg.fitter_maxiters == 200
    assert default_cfg.min_nonconv_snr == 5.0
    assert default_cfg.max_nonconv_chi == 5.0
    with pytest.raises(ValueError, match="min_nonconv_snr"):
        AllstarConfig(min_nonconv_snr=-0.1)
    with pytest.raises(ValueError, match="max_nonconv_chi"):
        AllstarConfig(max_nonconv_chi=0.0)

    parsed = _config_from_args(
        build_parser().parse_args(
            [
                "dummy.fits",
                "--fitter-maxiters",
                "250",
                "--min-nonconv-snr",
                "6.5",
                "--max-nonconv-chi",
                "3.5",
            ]
        )
    )
    assert parsed.allstar.fitter_maxiters == 250
    assert parsed.psf.fitter_maxiters == 250
    assert parsed.allstar.min_nonconv_snr == 6.5
    assert parsed.allstar.max_nonconv_chi == 3.5

    img, xx, yy, psf_model, auto_params = _make_allstar_fixture(shape=(140, 140))
    coords = [
        (25.0, 25.0),
        (70.0, 25.0),
        (115.0, 25.0),
        (25.0, 110.0),
        (70.0, 110.0),
        (115.0, 110.0),
    ]
    sim_fluxes = [1200.0, 15000.0, 1200.0, 15000.0, 15000.0, 15000.0]
    for (xc, yc), flx in zip(coords, sim_fluxes, strict=True):
        img += np.asarray(psf_model.evaluate(xx, yy, flx, xc, yc), dtype=float)

    daomag = Table(
        {
            "xcenter": [c[0] for c in coords],
            "ycenter": [c[1] for c in coords],
            "aperture_sum_bkgsub": sim_fluxes,
            "snr": [4.0, 50.0, 4.0, 50.0, 50.0, 50.0],
        }
    )

    orig_phot = ppsf.PSFPhotometry

    class _FlagSimPhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            out = super().__call__(data, mask=mask, error=error, init_params=init_params)
            # Assign deterministic fluxes, errors, chi2, and Photutils flags by source row
            out["flux_fit"] = np.array(sim_fluxes, dtype=float)
            out["flux_err"] = np.array([340.0, 300.0, 400.0, 300.0, np.nan, np.nan], dtype=float)
            out["reduced_chi2"] = np.array([1.1, 1.4, 1.2, 36.0, 1.2, 1.2], dtype=float)
            out["flags"] = np.array([0, 8, 8, 8, 8 | 16, 16], dtype=int)
            return out

    allstar_mod.ppsf.PSFPhotometry = _FlagSimPhot
    try:
        with caplog.at_level(logging.INFO, logger="neural_daophot"):
            valid_tab, resid_gate = run_allstar(
                data=img,
                daomag_table=daomag,
                psf_model=psf_model,
                auto_params=auto_params,
                config=AllstarConfig(niters=1, zero_point=25.0),
                stamp_size=15,
                output_base=str(tmp_path / "fgate"),
            )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot

    # Accepted: row 0 (flags=0 faint SNR~3.5), row 1 (flags=8 high-SNR low-chi), row 5 (flags=16)
    assert len(valid_tab) == 3
    assert int(valid_tab.meta["rejected_count"]) == 3
    assert int(valid_tab.meta["nonconv_promoted"]) == 1
    assert int(valid_tab.meta["nonconv_rejected"]) == 3

    # Residual excludes rejected bit-8 rows while subtracting promoted bit-8 & flags=16 stars
    assert abs(float(resid_gate[25, 70])) < 15.0
    assert abs(float(resid_gate[110, 115])) < 15.0
    assert float(resid_gate[25, 115]) > 40.0
    assert float(resid_gate[110, 25]) > 500.0
    assert float(resid_gate[110, 70]) > 500.0

    phot_csv = Table.read(tmp_path / "fgate_allstar_photometry.csv", format="csv")
    rej_csv = Table.read(tmp_path / "fgate_allstar_rejected.csv", format="csv")
    assert "flags" in phot_csv.colnames and "flags" in rej_csv.colnames
    assert phot_csv["flags"].dtype.kind in ("i", "u")
    assert rej_csv["flags"].dtype.kind in ("i", "u")
    assert sorted(int(v) for v in phot_csv["flags"]) == [0, 8, 16]
    assert sorted(int(v) for v in rej_csv["flags"]) == [8, 8, 24]

    faint_ok = phot_csv[np.asarray(phot_csv["flags"], dtype=int) == 0]
    assert 3.0 < float(faint_ok["snr"][0]) < 5.0
    nocov_ok = phot_csv[np.asarray(phot_csv["flags"], dtype=int) == 16]
    assert np.isfinite(float(nocov_ok["mag_inst"][0]))
    assert not np.isfinite(float(nocov_ok["mag_err"][0]))
    assert not np.isfinite(float(nocov_ok["snr"][0]))

    info_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    assert any("1 promoted, 3 rejected" in msg for msg in info_msgs)

    # Multi-iteration run: bit-8 in iter 1 survives into iter 2 joint refit (not quarantined)
    seen_iter_counts: list[int] = []

    class _Iter1Bit8ThenConvergedPhot(orig_phot):
        def __call__(self, data, *, mask=None, error=None, init_params=None):
            seen_iter_counts.append(len(init_params))
            out = super().__call__(data, mask=mask, error=error, init_params=init_params)
            if len(seen_iter_counts) == 1:
                out["flags"] = np.full(len(out), 8, dtype=int)
            else:
                out["flags"] = np.zeros(len(out), dtype=int)
            return out

    # Isolated 2-primary + 1-companion frame so iter 2 runs on bit-8 survivors + 1 new companion
    img_iter2, xx2, yy2, psf_model2, ap2 = _make_allstar_fixture(shape=(140, 140))
    for xc, yc, flx in ((25.0, 25.0, 15000.0), (70.0, 25.0, 15000.0), (74.2, 27.3, 5500.0)):
        img_iter2 += np.asarray(psf_model2.evaluate(xx2, yy2, flx, xc, yc), dtype=float)
    dm_sub = Table(
        {
            "xcenter": [25.0, 70.0],
            "ycenter": [25.0, 25.0],
            "aperture_sum_bkgsub": [15000.0, 15000.0],
            "snr": [50.0, 50.0],
        }
    )
    allstar_mod.ppsf.PSFPhotometry = _Iter1Bit8ThenConvergedPhot
    try:
        tab_multi, _ = run_allstar(
            data=img_iter2,
            daomag_table=dm_sub,
            psf_model=psf_model2,
            auto_params=ap2,
            config=AllstarConfig(niters=2, zero_point=25.0),
            stamp_size=15,
        )
    finally:
        allstar_mod.ppsf.PSFPhotometry = orig_phot

    assert seen_iter_counts == [2, 3]
    assert len(tab_multi) == 3
    assert np.all(np.asarray(tab_multi["flags"], dtype=int) == 0)
