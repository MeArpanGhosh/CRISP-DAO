"""Tests for the neural-regularized spatially varying ePSF engine and Photutils bridge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from astropy.io import fits
from astropy.nddata import NDData
from astropy.table import Table
from photutils.psf import GriddedPSFModel

from neural_daophot import allstar as allstar_mod
from neural_daophot import psf as psf_mod
from neural_daophot.cli import main as cli_main
from neural_daophot.config import ApcorrConfig, NeuralPSFConfig, PipelineConfig
from neural_daophot.neural_epsf import (
    SpatialResidualPSF,
    bootstrap_epsf_variance,
    build_empirical_psf,
    build_neural_epsf,
    calculate_hfr,
    center_psf,
    compute_parameter_covariance,
    configure_reproducibility,
    detector_psf_from_oversampled,
    estimate_background,
    fit_psf_classical,
    fit_psf_oversampled_with_errors,
    fourier_shift_2d,
    generate_synthetic_star,
    get_local_neural_psf,
    make_oversampled_moffat,
    measure_psf_core_offset,
    oversampled_psf_to_photutils_epsf,
)
from neural_daophot.psf import (
    FATAL_PHOTUTILS_FLAGS,
    PSF_CSV_COLUMNS,
    build_photutils_psf_model,
    build_safe_source_grouper,
    build_static_photutils_model,
)


def test_exact_grid_invariant_and_fourier_shift_conservation():
    for stamp, ovs in ((21, 2), (21, 4), (25, 3)):
        psf = make_oversampled_moffat(stamp, ovs, alpha=1.5, beta=3.0)
        assert psf.shape == (stamp * ovs, stamp * ovs)
        assert np.isclose(psf.sum(), 1.0, atol=1e-5)

        shifted = fourier_shift_2d(psf, dy=0.37 * ovs, dx=-0.42 * ovs)
        assert shifted.shape == psf.shape
        assert np.isclose(shifted.sum(), psf.sum(), rtol=1e-5)

        det = detector_psf_from_oversampled(
            psf, dx=0.25, dy=-0.15, output_shape=(stamp, stamp), oversampling=ovs
        )
        assert det.shape == (stamp, stamp)
        assert np.isclose(det.sum(), 1.0, atol=1e-3)


def test_spatial_residual_psf_zero_init_and_bounded_output():
    model = SpatialResidualPSF(channels=16)
    base = torch.rand(2, 1, 42, 42)
    x_map = torch.full_like(base, 0.5)
    y_map = torch.full_like(base, -0.5)
    out_init = model(base, x_map, y_map)
    assert torch.allclose(out_init, torch.zeros_like(out_init), atol=1e-7)

    with torch.no_grad():
        for p in model.parameters():
            p.fill_(5.0)
        out_sat = model(base, x_map, y_map)
        assert float(out_sat.abs().max()) <= 0.15 + 1e-6


def test_matched_pair_spatial_conditioning_and_covariance():
    configure_reproducibility(42)
    rng = np.random.default_rng(42)
    stamp = 17
    ovs = 3
    image_shape = (512, 512)

    stars, coords = [], []
    for _ in range(18):
        xc = float(rng.uniform(20, 490))
        yc = float(rng.uniform(20, 490))
        u = (xc / 256.0) - 1.0
        v = (yc / 256.0) - 1.0
        alpha = 1.4 + 0.35 * (u * u + v * v)
        psf_true = make_oversampled_moffat(stamp, ovs, alpha=alpha, beta=3.0)
        img, _ = generate_synthetic_star(
            psf_true,
            flux=20000.0,
            dx=float(rng.uniform(-0.8, 0.8)),
            dy=float(rng.uniform(-0.8, 0.8)),
            background=20.0,
            stamp_size=stamp,
            oversampling=ovs,
            rng=rng,
            gain=1.0,
            read_noise=2.5,
        )
        stars.append(img)
        coords.append((xc, yc))

    stars_arr = np.asarray(stars, dtype=np.float32)
    coords_arr = np.asarray(coords, dtype=float)
    best_base, best_model, info = build_neural_epsf(
        stars_arr[:14],
        coords_arr[:14],
        image_shape=image_shape,
        val_stars=stars_arr[14:],
        val_coords=coords_arr[14:],
        oversampling=ovs,
        iterations=2,
        epochs=40,
        device="cpu",
        verbose=False,
        channels=8,
        n_boot=10,
        seed=42,
    )

    assert best_base.shape == (stamp * ovs, stamp * ovs)
    assert info["exact_grid_shape"] == (stamp * ovs, stamp * ovs)
    assert info["variance_map"].shape == (stamp * ovs, stamp * ovs)
    finite_var = info["variance_map"][np.isfinite(info["variance_map"])]
    assert finite_var.size > 0 and np.all(finite_var >= 0.0)
    assert np.isfinite(info["best_validation_score"])

    # Unsampled phase pixels in bootstrap_epsf_variance are marked NaN; identical covered stay 0
    a_id = np.zeros((3, 4, 4), dtype=np.float32)
    w_id = np.zeros((3, 4, 4), dtype=np.float32)
    a_id[:, 1, 1] = 2.0
    w_id[:, 1, 1] = 1.0
    var_id = bootstrap_epsf_variance(a_id, w_id, n_boot=5, seed=7)
    assert np.isclose(var_id[1, 1], 0.0)
    assert np.isnan(var_id[0, 0])

    center_psf = get_local_neural_psf(best_model, best_base, 256.0, 256.0, 512, 512, device="cpu")
    corner_psf = get_local_neural_psf(best_model, best_base, 10.0, 10.0, 512, 512, device="cpu")
    assert np.isclose(center_psf.sum(), 1.0, atol=1e-4)
    assert np.isclose(corner_psf.sum(), 1.0, atol=1e-4)
    assert np.max(np.abs(center_psf - corner_psf)) > 1e-6

    # Check scaled Jacobian covariance helper
    class _DummyRes:
        jac = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0], [0.5, -0.5]])
        fun = np.array([1.0, -1.0, 0.5, -0.5])
        x = np.array([1.0, 2.0])

    cov, errs = compute_parameter_covariance(_DummyRes())
    # dof = 4 - 2 = 2, chi2_red = (1 + 1 + 0.25 + 0.25) / 2 = 1.25
    expected_cov = 1.25 * np.linalg.inv(_DummyRes.jac.T @ _DummyRes.jac)
    assert cov.shape == (2, 2)
    assert np.allclose(cov, expected_cov)
    assert np.allclose(errs, np.sqrt(np.diag(expected_cov)))


def test_photutils_gridded_bridge_unbiased_flux_recovery():
    ppsf = pytest.importorskip("photutils.psf")
    if not hasattr(ppsf, "PSFPhotometry") or not hasattr(ppsf, "SourceGrouper"):
        pytest.skip("Photutils PSFPhotometry/SourceGrouper requires photutils >= 1.9")
    stamp, ovs = 21, 4
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.5, beta=3.0)
    epsf_conv = oversampled_psf_to_photutils_epsf(psf_over, ovs)
    assert np.isclose(epsf_conv.sum(), float(ovs**2), rtol=5e-3)

    grid_xy = [(gx, gy) for gy in (0.0, 40.0, 80.0) for gx in (0.0, 40.0, 80.0)]
    nd = NDData(
        np.stack([epsf_conv] * 9, axis=0), meta={"grid_xypos": grid_xy, "oversampling": ovs}
    )
    model = GriddedPSFModel(nd)

    dx, dy = 0.32, -0.24
    det = detector_psf_from_oversampled(psf_over, dx, dy, (stamp, stamp), ovs, renormalize=False)
    img = np.zeros((81, 81), dtype=np.float64)
    true_flux = 15000.0
    img[40 - 10 : 40 + 11, 40 - 10 : 40 + 11] = true_flux * det

    # Preserve edge & spline-knot response on compact 5x5 stamp across half/quarter shifts
    for ovs_chk, sx_chk, sy_chk, abs_tol, shape_tol in (
        (4, 0.5, -0.5, 1e-4, 1e-4),
        (2, 0.25, -0.25, 1e-12, 1e-12),
    ):
        edge_over = make_oversampled_moffat(5, ovs_chk, alpha=1.8, beta=3.0)
        edge_conv = oversampled_psf_to_photutils_epsf(edge_over, ovs_chk)
        assert np.isclose(edge_conv.sum(), float(ovs_chk**2) * float(edge_over.sum()), rtol=5e-3)
        yy_e, xx_e = np.mgrid[:5, :5]
        edge_det = detector_psf_from_oversampled(
            edge_over, sx_chk, sy_chk, (5, 5), ovs_chk, renormalize=False
        )
        edge_phot = build_static_photutils_model(edge_conv, ovs_chk).evaluate(
            xx_e, yy_e, 1.0, 2.0 + sx_chk, 2.0 + sy_chk
        )
        assert np.max(np.abs(edge_phot / edge_phot.sum() - edge_det / edge_det.sum())) < shape_tol
        assert np.max(np.abs(edge_phot - edge_det)) < abs_tol

    # Oversampling=1 bridge maintains nonnegative response and matches Fourier shifts across stamp
    class _ZeroModel(torch.nn.Module):
        def forward(self, psf, x_map, y_map):
            return torch.zeros_like(psf)

    from neural_daophot.psf import resolve_residual_box_size

    imp5 = np.zeros((5, 5), dtype=np.float32)
    imp5[2, 2] = 1.0
    imp_model = build_photutils_psf_model(
        imp5, _ZeroModel(), image_shape=(64, 64), oversampling=1, static_psf=True, device="cpu"
    )
    assert np.all(np.asarray(imp_model.data) >= 0.0)
    assert resolve_residual_box_size(imp_model, stamp_size=5, fit_size=5) >= 17
    for px, py in ((0.0, 0.0), (0.5, 0.0), (0.35, -0.4)):
        imp_det = detector_psf_from_oversampled(imp5, px, py, (5, 5), 1, renormalize=False)
        imp_eval = imp_model.evaluate(xx_e, yy_e, 1.0, 2.0 + px, 2.0 + py)
        assert np.allclose(imp_eval, imp_det, atol=0.005)
    assert np.array_equal(build_safe_source_grouper(6.0)([40.0], [40.0]), np.array([1]))

    # HFR stays invariant across 90-degree rotations and picks FIRST crossing at 0.5
    asym_psf = np.zeros((5, 5), dtype=float)
    asym_psf[2, 2] = 0.40
    asym_psf[2, 3] = 0.20
    asym_psf[1, 2] = asym_psf[3, 2] = asym_psf[2, 1] = 0.05
    asym_psf[0, 2] = 0.25
    assert np.isclose(calculate_hfr(asym_psf, 1), calculate_hfr(np.rot90(asym_psf), 1))
    flat_half = np.zeros((5, 5), dtype=float)
    flat_half[2, 2] = 0.50
    flat_half[0, 2] = 0.50
    assert np.isclose(calculate_hfr(flat_half, 1), 0.0)

    phot = ppsf.PSFPhotometry(
        model, (9, 9), grouper=build_safe_source_grouper(6.0), progress_bar=False
    )
    res = phot(img, init_params=Table({"x_0": [40.2], "y_0": [39.8], "flux_init": [14000.0]}))
    assert np.isclose(float(res["flux_fit"][0]), true_flux, rtol=5e-3)
    assert abs(float(res["x_fit"][0]) - (40.0 + dx)) < 0.02
    assert abs(float(res["y_fit"][0]) - (40.0 + dy)) < 0.02


def test_neural_epsf_core_zero_centering_removes_astrometric_shift():
    ppsf = pytest.importorskip("photutils.psf")
    if not hasattr(ppsf, "PSFPhotometry") or not hasattr(ppsf, "SourceGrouper"):
        pytest.skip("Photutils PSFPhotometry/SourceGrouper requires photutils >= 1.9")

    stamp, ovs = 19, 3
    core = make_oversampled_moffat(stamp, ovs, alpha=1.6, beta=3.0)
    wing = fourier_shift_2d(
        make_oversampled_moffat(stamp, ovs, alpha=2.4, beta=2.5),
        dy=1.6 * ovs,
        dx=1.3 * ovs,
    )
    raw_comatic = np.clip(core + 0.18 * wing, 0.0, None)
    raw_comatic /= float(raw_comatic.sum())

    centered_true = center_psf(raw_comatic, oversampling=ovs)
    dy0, dx0 = measure_psf_core_offset(centered_true, oversampling=ovs)
    assert np.hypot(dx0, dy0) < 0.05

    # Deliberately bias neural base PSF by ~0.4 detector pixels before wrapping into Photutils
    biased_base = fourier_shift_2d(centered_true, dy=0.42 * ovs, dx=-0.36 * ovs)
    biased_base = np.clip(biased_base, 0.0, None)
    biased_base /= float(biased_base.sum())
    dy_b, dx_b = measure_psf_core_offset(biased_base, oversampling=ovs)
    assert np.hypot(dx_b, dy_b) > 0.3

    recentered = center_psf(biased_base, oversampling=ovs)
    dy_c, dx_c = measure_psf_core_offset(recentered, oversampling=ovs)
    assert np.hypot(dx_c, dy_c) < 0.08 * np.hypot(dx_b, dy_b)

    zero_model = SpatialResidualPSF(channels=8)
    shape = (120, 120)
    rng = np.random.default_rng(202)
    img = rng.normal(50.0, 2.0, size=shape)
    true_stars = [
        (32.23, 35.71, 24000.0),
        (86.64, 38.18, 22000.0),
        (34.81, 88.42, 26000.0),
        (88.12, 84.55, 25000.0),
    ]
    half = stamp // 2
    for xc, yc, flx in true_stars:
        xi, yi = int(round(xc)), int(round(yc))
        det = detector_psf_from_oversampled(centered_true, xc - xi, yc - yi, (stamp, stamp), ovs)
        img[yi - half : yi + half + 1, xi - half : xi + half + 1] += flx * det

    for is_static in (False, True):
        psf_model = build_photutils_psf_model(
            biased_base,
            zero_model,
            shape,
            oversampling=ovs,
            grid_size=3,
            static_psf=is_static,
        )
        phot = ppsf.PSFPhotometry(
            psf_model,
            (9, 9),
            grouper=build_safe_source_grouper(8.0),
            progress_bar=False,
        )
        init = Table(
            {
                "x_0": [round(s[0]) for s in true_stars],
                "y_0": [round(s[1]) for s in true_stars],
                "flux_init": [s[2] for s in true_stars],
            }
        )
        res = phot(img - 50.0, init_params=init)
        x_col = "x_fit" if "x_fit" in res.colnames else "xcenter"
        y_col = "y_fit" if "y_fit" in res.colnames else "ycenter"
        dx_fits = np.asarray(res[x_col], dtype=float) - np.array([s[0] for s in true_stars])
        dy_fits = np.asarray(res[y_col], dtype=float) - np.array([s[1] for s in true_stars])
        assert np.all(np.abs(dx_fits) < 0.05)
        assert np.all(np.abs(dy_fits) < 0.05)
        assert abs(float(np.mean(dx_fits))) < 0.03
        assert abs(float(np.mean(dy_fits))) < 0.03


def test_cli_skip_psf_full_fit_runs_allstar_without_psf_csv(tmp_path: Path):
    shape = (180, 180)
    sky, readnoise, gain = 50.0, 2.5, 1.5
    stamp, ovs = 15, 2
    half = stamp // 2
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.9, beta=3.0)
    expected = np.full(shape, sky, dtype=np.float64)
    stars = [
        (36.3, 38.7, 30000.0),
        (92.6, 36.2, 28000.0),
        (144.4, 42.1, 32000.0),
        (38.8, 94.4, 26000.0),
        (142.2, 98.8, 34000.0),
        (40.1, 145.6, 29000.0),
        (96.5, 144.3, 31000.0),
        (145.8, 142.9, 27000.0),
    ]
    for xc, yc, flx in stars:
        xi, yi = int(round(xc)), int(round(yc))
        det = detector_psf_from_oversampled(psf_over, xc - xi, yc - yi, (stamp, stamp), ovs)
        expected[yi - half : yi + half + 1, xi - half : xi + half + 1] += flx * det

    rng = np.random.default_rng(707)
    data = rng.poisson(np.clip(expected, 0.1, None) * gain) / gain
    data = (data + rng.normal(0.0, readnoise, size=shape)).astype(np.float32)

    fits_path = tmp_path / "skip_psf_fit.fits"
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["GAIN"] = gain
    hdu.header["READNOIS"] = readnoise
    hdu.writeto(fits_path)

    rc = cli_main(
        [
            str(fits_path),
            "--stamp",
            str(stamp),
            "--oversampling",
            str(ovs),
            "--iterations",
            "1",
            "--epochs",
            "15",
            "--channels",
            "8",
            "--device",
            "cpu",
            "--skip-psf-full-fit",
            "--quiet",
        ]
    )
    assert rc == 0

    base = tmp_path / "skip_psf_fit"
    assert not Path(f"{base}_psf_photometry.csv").exists()
    assert Path(f"{base}_neural_epsf.npy").is_file()
    assert Path(f"{base}_allstar_photometry.csv").is_file()

    als_tbl = Table.read(f"{base}_allstar_photometry.csv", format="csv")
    assert len(als_tbl) >= len(stars)
    assert bool(np.all(np.isfinite(als_tbl["mag_inst"])))

    meta = json.loads(Path(f"{base}_run_metadata.json").read_text(encoding="utf-8"))
    assert meta["neural_epsf"]["fit_all_sources"] is False
    assert meta["stage_counts"]["psf"] == 0


def test_trained_neural_epsf_multiphase_flux_recovery():
    ppsf = pytest.importorskip("photutils.psf")
    if not hasattr(ppsf, "PSFPhotometry") or not hasattr(ppsf, "SourceGrouper"):
        pytest.skip("Photutils PSFPhotometry/SourceGrouper requires photutils >= 1.9")
    configure_reproducibility(42)
    rng = np.random.default_rng(42)
    stamp, ovs = 21, 3
    image_shape = (256, 256)
    true_psf = make_oversampled_moffat(stamp, ovs, alpha=1.5, beta=3.0)

    stars, coords = [], []
    for _ in range(16):
        xc = float(rng.uniform(30, 226))
        yc = float(rng.uniform(30, 226))
        img, _ = generate_synthetic_star(
            true_psf,
            flux=25000.0,
            dx=float(rng.uniform(-0.8, 0.8)),
            dy=float(rng.uniform(-0.8, 0.8)),
            background=20.0,
            stamp_size=stamp,
            oversampling=ovs,
            rng=rng,
            gain=1.0,
            read_noise=2.0,
        )
        stars.append(img)
        coords.append((xc, yc))

    stars_arr = np.asarray(stars, dtype=np.float32)
    coords_arr = np.asarray(coords, dtype=float)
    best_base, best_model, _ = build_neural_epsf(
        stars_arr[:12],
        coords_arr[:12],
        image_shape=image_shape,
        val_stars=stars_arr[12:],
        val_coords=coords_arr[12:],
        oversampling=ovs,
        iterations=2,
        epochs=40,
        device="cpu",
        verbose=False,
        channels=8,
        n_boot=4,
        seed=42,
    )
    model = build_photutils_psf_model(
        best_base, best_model, image_shape=image_shape, oversampling=ovs, grid_size=3, device="cpu"
    )

    test_img = np.zeros(image_shape, dtype=np.float64)
    true_flux = 18000.0
    half = stamp // 2
    phases = [(60.0, 60.0, 0.0, 0.0), (128.0, 128.0, 0.45, -0.35), (190.0, 190.0, -0.3, 0.4)]
    init_rows = []
    for cx, cy, dx, dy in phases:
        det = detector_psf_from_oversampled(
            true_psf, dx, dy, (stamp, stamp), ovs, renormalize=False
        )
        xi, yi = int(cx), int(cy)
        test_img[yi - half : yi + half + 1, xi - half : xi + half + 1] = true_flux * det
        init_rows.append((cx + dx, cy + dy, true_flux * 0.9))

    phot = ppsf.PSFPhotometry(
        model, (11, 11), grouper=build_safe_source_grouper(6.0), progress_bar=False
    )
    init_tbl = Table(rows=init_rows, names=["x_0", "y_0", "flux_init"])
    res = phot(test_img, init_params=init_tbl)
    flux_fits = np.asarray(res["flux_fit"], dtype=float)
    assert np.all(np.abs(flux_fits - true_flux) / true_flux < 0.02)

    # Asymmetric 1-axis variation test verifies (x, y) orientation of GriddedPSFModel bridge
    class _XOnlyModel(torch.nn.Module):
        def forward(self, psf, x_map, y_map):
            r2 = torch.linspace(-1.0, 1.0, psf.shape[-1], device=psf.device).pow(2)[
                None, None, None
            ]
            return 0.1 * x_map * (r2 - 0.5)

    asym_model = build_photutils_psf_model(
        best_base,
        _XOnlyModel(),
        image_shape=image_shape,
        oversampling=ovs,
        grid_size=3,
        device="cpu",
    )
    # Hold x fixed and vary y -> response stays invariant; hold y fixed and vary x -> changes
    val_x40_y40 = asym_model.evaluate(np.array([[40.0]]), np.array([[40.0]]), 1.0, 40.0, 40.0)
    val_x40_y220 = asym_model.evaluate(np.array([[40.0]]), np.array([[220.0]]), 1.0, 40.0, 220.0)
    val_x220_y40 = asym_model.evaluate(np.array([[220.0]]), np.array([[40.0]]), 1.0, 220.0, 40.0)
    assert np.allclose(val_x40_y40, val_x40_y220)
    assert not np.allclose(val_x40_y40, val_x220_y40)

    with pytest.raises(ValueError, match="validation_fraction"):
        NeuralPSFConfig(validation_fraction=1.0)

    # Static bridge must preserve exact same flux calibration as GriddedPSFModel
    static_model = build_photutils_psf_model(
        best_base,
        best_model,
        image_shape=image_shape,
        oversampling=ovs,
        static_psf=True,
        device="cpu",
    )
    phot_static = ppsf.PSFPhotometry(
        static_model, (11, 11), grouper=build_safe_source_grouper(6.0), progress_bar=False
    )
    res_static = phot_static(test_img, init_params=init_tbl)
    assert np.all(np.abs(np.asarray(res_static["flux_fit"]) - true_flux) / true_flux < 0.02)

    with pytest.raises(ValueError, match="n_boot"):
        build_neural_epsf(stars_arr[:4], coords_arr[:4], image_shape, epochs=2, n_boot=1)
    with pytest.raises(ValueError, match="val_stars and val_coords"):
        build_neural_epsf(stars_arr[:4], coords_arr[:4], image_shape, val_stars=stars_arr[:1])
    with pytest.raises(ValueError, match="stamp shape"):
        build_neural_epsf(
            stars_arr[:4],
            coords_arr[:4],
            image_shape,
            val_stars=np.ones((2, 9, 9), dtype=np.float32),
            val_coords=coords_arr[:2],
        )

    # bootstrap_epsf_variance does not treat missing coverage as 0 and marks <2 draws NaN
    p_ref = np.full((3, 3), 1.0 / 9.0, dtype=np.float32)
    w_full = np.ones((3, 3), dtype=np.float32)
    a_miss = p_ref.copy()
    w_miss = w_full.copy()
    a_miss[0, 0] = 0.0
    w_miss[0, 0] = 0.0
    var_consistent = bootstrap_epsf_variance(
        [p_ref, p_ref, a_miss], [w_full, w_full, w_miss], n_boot=30, seed=7
    )
    assert np.allclose(var_consistent, 0.0, atol=1e-12)
    a_rare = np.zeros_like(p_ref)
    a_rare[0, 0] = p_ref[0, 0]
    w_rare = np.zeros((3, 3), dtype=np.float32)
    w_rare[0, 0] = 1.0
    var_sparse = bootstrap_epsf_variance(
        [a_miss] * 5 + [a_rare], [w_miss] * 5 + [w_rare], n_boot=2, seed=2
    )
    assert np.isnan(var_sparse[0, 0])
    assert np.allclose(var_sparse.ravel()[1:], 0.0, atol=1e-12)


def test_psf_fit_inputs_background_and_grouper():
    from photutils.psf import SourceGrouper

    from neural_daophot.psf import prepare_fit_inputs

    mask_img = np.full((64, 64), np.nan, dtype=float)
    mask_img[20, 20] = 200.0
    mask_img[20, 21] = 200.0
    mask_img[21, 20] = 100.0
    # Photutils fit_size=5 box at x=20.5 covers cols 18..22 (col 18 valid, col 23-only invalid);
    # at x=21.5 it covers cols 19..23 (cols 19..23 valid, col 24-only invalid).
    mask_img[35:38, 18] = 100.0
    mask_img[41:44, 23] = 100.0
    mask_img[47:50, 24] = 100.0
    mask_img[53:58, 19:24] = 80.0
    mask_img[45:55, 45:55] = 50.0
    grp_tbl = Table(
        {
            "xcenter": [20.0, 21.0, 20.5, 20.5, 21.5, 21.5, 50.0],
            "ycenter": [20.0, 20.0, 36.5, 42.5, 48.5, 55.0, 50.0],
            "aperture_sum_bkgsub": [500.0, 500.0, 300.0, 300.0, 300.0, 400.0, 1000.0],
        }
    )
    kept_grp = prepare_fit_inputs(grp_tbl, (64, 64), fit_size=5, data=mask_img, grouping_radius=6.0)
    kept_pairs = set(zip(np.round(kept_grp["x_0"], 3), np.round(kept_grp["y_0"], 3), strict=False))
    assert kept_pairs == {(20.5, 36.5), (21.5, 55.0), (50.0, 50.0)}

    # Background fallback must stay finite when cutout is mostly NaN
    nan_stamp = np.full((9, 9), np.nan, dtype=float)
    nan_stamp[0, :3] = [10.0, 12.0, 14.0]
    bg_nan, std_nan = estimate_background(nan_stamp, 4.0, 4.0, inner_radius=4.5)
    assert np.isfinite(bg_nan) and np.isfinite(std_nan) and np.isclose(bg_nan, 12.0)

    # Sparse cKDTree SourceGrouper matches Photutils SourceGrouper and scales cleanly
    g_rng = np.random.default_rng(11)
    gx = g_rng.uniform(0.0, 50.0, size=25)
    gy = g_rng.uniform(0.0, 50.0, size=25)
    fast_groups = build_safe_source_grouper(8.0)(gx, gy)
    ref_groups = SourceGrouper(8.0)(gx, gy)
    for idx in range(len(gx)):
        assert np.array_equal(fast_groups == fast_groups[idx], ref_groups == ref_groups[idx])

    d_rng = np.random.default_rng(23)
    c1 = d_rng.uniform(20.0, 24.0, size=(5000, 2))
    c2 = d_rng.uniform(120.0, 124.0, size=(5000, 2))
    dense_xy = np.vstack([c1, c2])
    dense_groups = build_safe_source_grouper(8.0)(dense_xy[:, 0], dense_xy[:, 1])
    assert len(dense_groups) == 10000
    assert len(np.unique(dense_groups[:5000])) == 1 and len(np.unique(dense_groups[5000:])) == 1
    assert dense_groups[0] != dense_groups[5000]

    # Dynamic-range cKDTree BFS fallback preserves distance test (never auto-merges cell)
    tiny_groups = build_safe_source_grouper(1e-16)(
        np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 0.0])
    )
    assert len(np.unique(tiny_groups)) == 3


def test_psf_metrics_residual_rejection_and_phot_pick_edges():
    from neural_daophot.auto_params import AutoParams
    from neural_daophot.config import PickConfig
    from neural_daophot.neural_epsf import InsufficientReferenceStarsError
    from neural_daophot.phot import run_phot
    from neural_daophot.pick import local_background_border, run_pick
    from neural_daophot.psf import (
        build_accepted_residual_image,
        populate_psf_catalog_metrics,
        resolve_residual_box_size,
    )

    stamp, ovs = 21, 3
    best_base = make_oversampled_moffat(stamp, ovs, alpha=1.5, beta=3.0)
    static_model = build_static_photutils_model(
        oversampled_psf_to_photutils_epsf(best_base, ovs), ovs
    )

    assert bootstrap_epsf_variance([best_base], [np.ones_like(best_base)], n_boot=0) is None
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_epsf_variance([best_base], [np.ones_like(best_base)], n_boot=1)
    with pytest.raises(InsufficientReferenceStarsError, match="3 reference stars"):
        build_neural_epsf(np.array([]), [], (64, 64))

    empty_c_p, empty_c_errs, empty_c_cov, empty_c_ok = fit_psf_classical(
        np.empty((0, 0)), np.ones((5, 5))
    )
    assert (
        (not empty_c_ok)
        and empty_c_p.shape == (4,)
        and np.all(np.isnan(empty_c_errs))
        and empty_c_cov.shape == (4, 4)
    )
    empty_p, _, _, empty_ok, empty_rms = fit_psf_oversampled_with_errors(
        np.empty((0, 0)), best_base, ovs, 1.0, 1.0
    )
    assert (not empty_ok) and empty_p.shape == (4,) and np.isnan(empty_rms)
    bad_params, bad_errs, _, bad_ok, bad_rms = fit_psf_oversampled_with_errors(
        np.full((stamp, stamp), np.nan, dtype=np.float32), best_base, ovs, 1.0, 1.0
    )
    assert (
        (not bad_ok) and bad_params.shape == (4,) and bad_errs.shape == (4,) and np.isnan(bad_rms)
    )

    cls_star = detector_psf_from_oversampled(best_base, 0.0, 0.0, (stamp, stamp), ovs) * 5000.0
    psf_cls, cls_params = build_empirical_psf(
        [cls_star] * 4 + [np.zeros((stamp, stamp))], size=stamp, n_bootstrap=2
    )
    assert np.all(np.isfinite(psf_cls)) and len(cls_params) == 4

    # build_accepted_residual_image ignores negative and flagged fits; metrics keep sharpness NaN
    yy, xx = np.mgrid[:64, :64]
    test_res_img = 1000.0 * static_model.evaluate(xx, yy, 1.0, 30.0, 30.0)
    mixed_fit_tab = Table(
        {
            "xcenter": [30.0, 34.0, 45.0],
            "ycenter": [30.0, 30.0, 45.0],
            "flux_fit": [1000.0, -500.0, 800.0],
            "flags": [0, 0, 4096],
        }
    )
    resid_box = resolve_residual_box_size(static_model, stamp, 11)
    clean_res = build_accepted_residual_image(test_res_img, mixed_fit_tab, static_model, resid_box)
    assert np.max(np.abs(clean_res)) < 1e-6

    ap_m = AutoParams(
        fwhm=2.0,
        sky=0.0,
        sigma=1.0,
        datamin=-50.0,
        datamax=60000.0,
        detection_threshold=5.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=1.0,
        n_initial_sources=3,
        param_sources={},
    )
    populate_psf_catalog_metrics(
        mixed_fit_tab,
        test_res_img,
        static_model,
        ap_m,
        fit_size=9,
        zero_point=25.0,
        residual_image=clean_res,
    )
    assert np.isfinite(mixed_fit_tab["sharpness"][0])
    assert np.isnan(mixed_fit_tab["sharpness"][1]) and np.isnan(mixed_fit_tab["sharpness"][2])

    # Fallback chi_squared matches Photutils overlap_slices footprint at half-pixel x_init=21.5
    chi_img = np.zeros((40, 40), dtype=float)
    chi_img[18:23, 19] = 50.0  # col 19 inside cols 19..23 box, outside round(21.5)=20..24
    chi_tbl = Table(
        {
            "xcenter": [21.5],
            "ycenter": [20.0],
            "x_init": [21.5],
            "y_init": [20.0],
            "flux_fit": [1e-6],
        }
    )
    populate_psf_catalog_metrics(chi_tbl, chi_img, static_model, ap_m, fit_size=5, zero_point=25.0)
    assert float(chi_tbl["chi_squared"][0]) > 10.0

    # Rejected fit omitted from residual_image does not score near-zero chi_squared
    rej_tbl = Table({"xcenter": [19.0], "ycenter": [20.0], "flux_fit": [-50.0], "flags": [8]})
    populate_psf_catalog_metrics(
        rej_tbl,
        chi_img,
        static_model,
        ap_m,
        fit_size=5,
        zero_point=25.0,
        residual_image=np.zeros_like(chi_img),
    )
    assert float(rej_tbl["chi_squared"][0]) > 10.0

    # PHOT (n_sky_pixels=0 & <5 annulus pixels) keeps finite err; PICK treats NaN ellip neutrally
    sparse_img = np.full((60, 60), np.nan, dtype=float)
    for px in (15.0, 45.0):
        for py in (15.0, 45.0):
            yy_s, xx_s = np.mgrid[int(py) - 11 : int(py) + 12, int(px) - 11 : int(px) + 12]
            sparse_img[int(py) - 11 : int(py) + 12, int(px) - 11 : int(px) + 12] = (
                20.0 + 20000.0 * np.exp(-((xx_s - px) ** 2 + (yy_s - py) ** 2) / (2.0 * 1.27**2))
            )
    sparse_ap = AutoParams(
        fwhm=3.0,
        sky=20.0,
        sigma=1.0,
        datamin=10.0,
        datamax=60000.0,
        detection_threshold=5.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=1.0,
        n_initial_sources=4,
        param_sources={"sky": "cli"},
        n_sky_pixels=0,
    )
    one_phot = run_phot(
        sparse_img,
        Table({"xcenter": [15.0, 45.0, 15.0, 45.0], "ycenter": [15.0, 15.0, 45.0, 45.0]}),
        sparse_ap,
        save_plot=False,
    )
    assert np.all(np.isfinite(one_phot["flux_err"])) and np.all(np.isfinite(one_phot["snr"]))
    one_phot["fwhm"] = [3.0, 3.0, 3.0, 3.0]
    one_phot["ellipticity"] = [0.05, 0.06, 0.04, np.nan]
    picked_nan_e = run_pick(
        sparse_img, one_phot, sparse_ap, config=PickConfig(stamp_size=21, min_separation=15.0)
    )
    assert len(picked_nan_e) == 4

    # local_background_border counts corners once (7 of 16 border px at 100 -> median 0)
    corner_stamp = np.zeros((5, 5), dtype=float)
    corner_stamp[0, 0] = corner_stamp[0, 4] = corner_stamp[4, 0] = corner_stamp[4, 4] = 100.0
    corner_stamp[0, 1] = corner_stamp[0, 2] = corner_stamp[0, 3] = 100.0
    assert local_background_border(corner_stamp, border=1)[0] == 0.0


def test_config_reproducibility_and_validation_guards():
    # Explicit CPU reproducibility avoids CUDA availability probes AND cuda.manual_seed_all
    orig_cuda_avail = torch.cuda.is_available
    orig_cuda_seed = torch.cuda.manual_seed_all
    try:
        torch.cuda.is_available = lambda: (_ for _ in ()).throw(
            AssertionError("CUDA probed in CPU mode")
        )
        torch.cuda.manual_seed_all = lambda *_: (_ for _ in ()).throw(
            AssertionError("CUDA manual_seed_all called in CPU mode")
        )
        configure_reproducibility(42, device="cpu")
    finally:
        torch.cuda.is_available = orig_cuda_avail
        torch.cuda.manual_seed_all = orig_cuda_seed

    with pytest.raises(ValueError, match="validation_fraction"):
        NeuralPSFConfig(validation_fraction=1.0)
    with pytest.raises(ValueError, match="ref_radius_mult"):
        ApcorrConfig(ref_radius_mult=-1.0)
    assert PipelineConfig(stop_after="phot").apcorr.enabled is False
    assert (
        PipelineConfig(stop_after="phot", apcorr=ApcorrConfig(enabled=True)).apcorr.enabled is True
    )
    shared_full = PipelineConfig()
    _ = PipelineConfig(stop_after="phot", apcorr=shared_full.apcorr)
    assert shared_full.apcorr.enabled is True
    assert PipelineConfig(stop_after="psf").apcorr.enabled is False
    with pytest.raises(ValueError, match="apcorr cannot be enabled"):
        PipelineConfig(stop_after="psf", apcorr=ApcorrConfig(enabled=True))


def test_shared_fatal_flags_bit8_nonfatal_bit16_no_covariance_and_psf_csv_flags(tmp_path: Path):
    from neural_daophot.auto_params import AutoParams
    from neural_daophot.pick import run_pick
    from neural_daophot.psf import (
        build_accepted_residual_image,
        populate_psf_catalog_metrics,
        resolve_residual_box_size,
        run_psf,
    )

    expected_fatal = 2 | 4 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096
    assert FATAL_PHOTUTILS_FLAGS == expected_fatal
    assert psf_mod.FATAL_PHOTUTILS_FLAGS == expected_fatal
    assert allstar_mod.FATAL_PHOTUTILS_FLAGS is FATAL_PHOTUTILS_FLAGS
    assert not hasattr(allstar_mod, "_HARD_QUARANTINE_FLAGS")
    assert (FATAL_PHOTUTILS_FLAGS & 8) == 0
    assert (FATAL_PHOTUTILS_FLAGS & 16) == 0

    stamp, ovs = 15, 2
    psf_over = make_oversampled_moffat(stamp, ovs, alpha=1.8, beta=3.0)
    static_model = build_static_photutils_model(
        oversampled_psf_to_photutils_epsf(psf_over, ovs), ovs
    )
    shape = (96, 96)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    coords = [
        (20.0, 20.0),
        (48.0, 20.0),
        (76.0, 20.0),
        (20.0, 72.0),
        (48.0, 72.0),
        (76.0, 72.0),
    ]
    img = np.zeros(shape, dtype=float)
    for xc, yc in coords:
        img += np.asarray(static_model.evaluate(xx, yy, 5000.0, xc, yc), dtype=float)

    ap = AutoParams(
        fwhm=3.0,
        sky=0.0,
        sigma=1.0,
        datamin=-50.0,
        datamax=60000.0,
        detection_threshold=5.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=1.0,
        n_initial_sources=6,
        param_sources={},
    )
    tbl = Table(
        {
            "xcenter": [c[0] for c in coords],
            "ycenter": [c[1] for c in coords],
            "flux_fit": np.full(6, 5000.0),
            "flux_err": [50.0, 50.0, np.nan, 50.0, 50.0, 50.0],
            "flags": [0, 8, 16, 512, 1024, 2048],
        }
    )
    resid_box = resolve_residual_box_size(static_model, stamp, 9)
    resid = build_accepted_residual_image(img, tbl, static_model, resid_box)
    # Rows 0 (flags=0), 1 (flags=8), 2 (flags=16) subtracted cleanly; fatal 512/1024/2048 skipped
    assert abs(float(resid[20, 48])) < 1e-3
    assert abs(float(resid[20, 76])) < 1e-3
    assert float(resid[72, 20]) > 100.0
    assert float(resid[72, 48]) > 100.0
    assert float(resid[72, 76]) > 100.0

    populate_psf_catalog_metrics(
        tbl,
        img,
        static_model,
        ap,
        fit_size=9,
        zero_point=25.0,
        residual_image=resid,
    )
    assert np.isfinite(tbl["mag_inst"][1]) and np.isfinite(tbl["snr"][1])
    assert np.isfinite(tbl["sharpness"][1])
    # Bit 16 (no_covariance): valid flux & mag_inst intact, uncertainties NaN
    assert np.isclose(float(tbl["flux_fit"][2]), 5000.0)
    assert np.isfinite(tbl["mag_inst"][2])
    assert np.isnan(tbl["flux_err"][2]) and np.isnan(tbl["mag_err"][2]) and np.isnan(tbl["snr"][2])
    # Fatal 512/1024/2048 rows invalidated cleanly
    for idx in (3, 4, 5):
        assert np.isnan(tbl["mag_inst"][idx]) and np.isnan(tbl["mag_err"][idx])
        assert np.isnan(tbl["snr"][idx]) and np.isnan(tbl["sharpness"][idx])

    # Run Task 4 PSF end-to-end and verify integer `flags` column is saved in CSV
    field_shape = (140, 140)
    rng = np.random.default_rng(12)
    fy, fx = np.mgrid[: field_shape[0], : field_shape[1]]
    field = rng.normal(50.0, 2.0, size=field_shape)
    field_stars = [(30.0, 30.0), (105.0, 32.0), (32.0, 105.0), (105.0, 105.0), (68.0, 68.0)]
    for xc, yc in field_stars:
        field += np.asarray(static_model.evaluate(fx, fy, 15000.0, xc, yc), dtype=float)
    ap_field = AutoParams(
        fwhm=3.0,
        sky=50.0,
        sigma=2.0,
        datamin=40.0,
        datamax=60000.0,
        detection_threshold=10.0,
        saturation=65000.0,
        gain=1.0,
        readnoise=2.0,
        n_initial_sources=5,
        param_sources={},
    )
    dm_tbl = Table(
        {
            "xcenter": [s[0] for s in field_stars],
            "ycenter": [s[1] for s in field_stars],
            "aperture_sum_bkgsub": np.full(len(field_stars), 14000.0),
            "mag_inst": np.full(len(field_stars), 14.6),
            "mag_err": np.full(len(field_stars), 0.01),
            "snr": np.full(len(field_stars), 100.0),
        }
    )
    pick_tbl = run_pick(field, dm_tbl, ap_field)
    out_base = str(tmp_path / "psf_flags")
    psf_res = run_psf(
        data=field,
        daomag_table=dm_tbl,
        pick_table=pick_tbl,
        auto_params=ap_field,
        psf_config=NeuralPSFConfig(
            stamp_size=15,
            oversampling=2,
            iterations=1,
            epochs=5,
            channels=8,
            grid_size=2,
            device="cpu",
            fit_all_sources=True,
        ),
        output_base=out_base,
    )
    assert "flags" in PSF_CSV_COLUMNS
    psf_csv = Table.read(f"{out_base}_psf_photometry.csv", format="csv")
    assert psf_csv.colnames == PSF_CSV_COLUMNS
    assert psf_csv["flags"].dtype.kind in ("i", "u")
    assert len(psf_res.psf_table) == len(field_stars)
