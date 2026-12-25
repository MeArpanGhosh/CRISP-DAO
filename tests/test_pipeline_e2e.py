"""End-to-end synthetic FITS test verifying the complete DAOPHOT workflow and outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import linear_sum_assignment

from neural_daophot.allstar import ALLSTAR_APCORR_COLUMNS, _extract_known_xy
from neural_daophot.benchmarks import (
    _run_synthetic_benchmark_single,
    generate_aberrated_dataset,
    inject_blended_pair,
)
from neural_daophot.cli import main as cli_main
from neural_daophot.cli import run_pipeline
from neural_daophot.config import PipelineConfig
from neural_daophot.find import FIND_CSV_COLUMNS
from neural_daophot.neural_epsf import detector_psf_from_oversampled, make_oversampled_moffat
from neural_daophot.phot import APERTURE_APCORR_COLUMNS
from neural_daophot.pick import PICK_CSV_COLUMNS
from neural_daophot.psf import PSF_CSV_COLUMNS


def _create_full_field_fits(fits_path, seed=101):
    rng = np.random.default_rng(seed)
    shape = (240, 240)
    ny, nx = shape
    sky = 60.0
    readnoise = 3.0
    gain = 1.5

    expected = np.full(shape, sky, dtype=np.float64)
    stamp, ovs = 21, 4
    half = stamp // 2

    psf_over = make_oversampled_moffat(stamp, ovs, alpha=2.1, beta=3.0)
    stars = [
        (42.3, 45.7, 32000.0),
        (110.8, 48.2, 24000.0),
        (195.4, 52.6, 28000.0),
        (48.1, 122.9, 36000.0),
        (122.4, 128.3, 42000.0),
        (198.7, 134.1, 21000.0),
        (55.2, 194.6, 26000.0),
        (145.6, 198.2, 34000.0),
        # Close blended pair separated by ~3.8 px to test ALLSTAR simultaneous group deblending
        (165.0, 90.0, 18000.0),
        (168.6, 91.2, 11000.0),
    ]
    for xc, yc, flux in stars:
        xi, yi = int(round(xc)), int(round(yc))
        det = detector_psf_from_oversampled(psf_over, xc - xi, yc - yi, (stamp, stamp), ovs)
        expected[yi - half : yi + half + 1, xi - half : xi + half + 1] += flux * det

    electrons = rng.poisson(np.clip(expected * gain, 0.0, None))
    noisy = electrons.astype(np.float64) / gain + rng.normal(0.0, readnoise / gain, size=shape)

    header = fits.Header()
    header["GAIN"] = gain
    header["READNOIS"] = readnoise
    header["OBJECT"] = "M13_SYNTH"
    fits.writeto(fits_path, noisy.astype(np.float32), header, overwrite=True)
    return stars, expected


def test_full_pipeline_e2e_outputs_and_residual(tmp_path):
    fits_path = tmp_path / "m13_field.v1.fits"
    stars, _ = _create_full_field_fits(fits_path)
    base = str(Path(fits_path).with_suffix(""))

    rc = cli_main(
        [
            str(fits_path),
            "--stamp",
            "21",
            "--oversampling",
            "3",
            "--iterations",
            "2",
            "--epochs",
            "40",
            "--channels",
            "8",
            "--grid-size",
            "3",
            "--device",
            "cpu",
            "--log-file",
            str(tmp_path / "pipeline.log"),
        ]
    )
    assert rc == 0

    expected_files = [
        f"{base}_find_photometry.csv",
        f"{base}_original_image.png",
        f"{base}_find_sources.png",
        f"{base}_aperture_photometry.csv",
        f"{base}_aperture_photometry_sources.png",
        f"{base}_pick_psf_stars.csv",
        f"{base}_neural_epsf.npy",
        f"{base}_neural_epsf_model.pt",
        f"{base}_epsf_variance.npy",
        f"{base}_neural_epsf_diagnostic.png",
        f"{base}_psf_photometry.csv",
        f"{base}_psf_photometry_results.png",
        f"{base}_allstar_photometry.csv",
        f"{base}_allstar_sources.png",
        f"{base}_allstar_residual.fits",
        f"{base}_allstar_residual.png",
        f"{base}_curve_of_growth.csv",
        f"{base}_curve_of_growth.png",
        f"{base}_run_metadata.json",
    ]
    for path in expected_files:
        assert Path(path).is_file(), f"Missing output artifact: {path}"

    find_csv = Table.read(f"{base}_find_photometry.csv", format="csv")
    assert find_csv.colnames == FIND_CSV_COLUMNS

    ap_csv = Table.read(f"{base}_aperture_photometry.csv", format="csv")
    assert ap_csv.colnames == APERTURE_APCORR_COLUMNS

    pick_csv = Table.read(f"{base}_pick_psf_stars.csv", format="csv")
    assert pick_csv.colnames == PICK_CSV_COLUMNS
    assert len(pick_csv) >= 4

    psf_csv = Table.read(f"{base}_psf_photometry.csv", format="csv")
    assert psf_csv.colnames == PSF_CSV_COLUMNS

    als_csv = Table.read(f"{base}_allstar_photometry.csv", format="csv")
    assert als_csv.colnames == ALLSTAR_APCORR_COLUMNS
    assert len(als_csv) >= 9

    # Check both isolated AND blended pair recovery in ALLSTAR + residual flatness
    star_xy = np.array([(s[0], s[1]) for s in stars], dtype=float)
    als_xy = np.column_stack([als_csv["xcenter"], als_csv["ycenter"]])
    dmat = np.hypot(
        star_xy[:, None, 0] - als_xy[None, :, 0], star_xy[:, None, 1] - als_xy[None, :, 1]
    )
    row_ind, col_ind = linear_sum_assignment(dmat)
    assert len(row_ind) == len(stars)
    assert np.max(dmat[row_ind, col_ind]) < 0.7

    with open(f"{base}_run_metadata.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    assert abs(meta["apcorr"]["post_tie_median_residual"]) < 0.015

    # Check ALLSTAR residual noise stays close to sky sigma across Photutils/CPU variants
    with fits.open(f"{base}_allstar_residual.fits") as hdul:
        resid_data = np.asarray(hdul[0].data, dtype=np.float64)
        assert hdul[0].header["OBJECT"] == "M13_SYNTH"
    sky_sigma = float(meta["auto_params"]["sigma"])
    assert float(np.std(resid_data)) < max(9.0, 1.45 * sky_sigma)

    # Saved model checkpoint loads cleanly and logs exist
    ckpt = torch.load(f"{base}_neural_epsf_model.pt", map_location="cpu", weights_only=True)
    assert "model_state_dict" in ckpt
    assert (tmp_path / "pipeline.log").stat().st_size > 0


def test_static_psf_and_stop_after_psf(tmp_path):
    fits_path = tmp_path / "static_test.fits"
    _create_full_field_fits(fits_path, seed=202)
    rc = cli_main(
        [
            str(fits_path),
            "--stop-after",
            "psf",
            "--static-psf",
            "--stamp",
            "21",
            "--oversampling",
            "2",
            "--iterations",
            "1",
            "--epochs",
            "20",
            "--channels",
            "8",
            "--device",
            "cpu",
            "--quiet",
        ]
    )
    assert rc == 0
    assert (tmp_path / "static_test_psf_photometry.csv").is_file()
    assert not (tmp_path / "static_test_allstar_photometry.csv").exists()


def test_benchmark_helpers_smoke():
    stars, truth, labels = generate_aberrated_dataset(n_per_bin=4, stamp_size=15, oversampling=2)
    assert stars.shape == (20, 15, 15)
    assert truth.shape == (20, 8)
    assert labels.shape == (20,)

    psf = make_oversampled_moffat(21, 2)
    blended = inject_blended_pair(
        psf,
        primary_flux=10000.0,
        companion_flux=10000.0,
        separation_px=4.0,
        position_angle=0.5,
        background=20.0,
        stamp_size=21,
        oversampling=2,
        rng=np.random.default_rng(1),
    )
    assert blended.shape == (21, 21)


def test_benchmark_crowding_validation_guard():
    with pytest.raises(ValueError, match="crowding-trials"):
        cli_main(["--crowding-benchmark", "--crowding-trials", "0"])
    with pytest.raises(ValueError, match="crowding-flux-ratio"):
        cli_main(["--crowding-benchmark", "--crowding-flux-ratio", "-0.5"])


def test_benchmark_alias_and_ancestor_guards(tmp_path):
    sentinel_a = '{"sentinel": "keep_alias_a"}'
    meta_target = tmp_path / "bench_metadata.json"
    meta_target.write_text(sentinel_a, encoding="utf-8")
    csv_alias = tmp_path / "bench.csv"
    csv_alias.symlink_to(meta_target)
    with pytest.raises(ValueError, match="collision"):
        cli_main(
            [
                "--synthetic",
                "--n-seeds",
                "1",
                "--epochs",
                "2",
                "--iterations",
                "1",
                "--reference-stars",
                "10",
                "--train-per-bin",
                "2",
                "--val-per-bin",
                "1",
                "--test-per-bin",
                "2",
                "--results",
                str(csv_alias),
            ]
        )
    assert meta_target.read_text(encoding="utf-8") == sentinel_a

    # Cross-seed artifact alias (seed-43 diagnostic aliasing seed-42 metadata) fails upfront
    sentinel_b = '{"sentinel": "keep_seed42"}'
    res_multi = tmp_path / "multi_res.csv"
    seed42_meta = tmp_path / "multi_res_seed42_metadata.json"
    seed43_diag = tmp_path / "multi_diag_seed43.png"
    seed42_meta.write_text(sentinel_b, encoding="utf-8")
    seed43_diag.symlink_to(seed42_meta)
    with pytest.raises(ValueError, match="collision"):
        cli_main(
            [
                "--synthetic",
                "--seed",
                "42",
                "--n-seeds",
                "2",
                "--diagnostics",
                "--diagnostic",
                str(tmp_path / "multi_diag.png"),
                "--results",
                str(res_multi),
            ]
        )
    assert seed42_meta.read_text(encoding="utf-8") == sentinel_b

    # Planned destination path acting as ancestor directory for another planned output fails upfront
    out_root = tmp_path / "fresh_out"
    with pytest.raises(ValueError, match="both file and directory"):
        cli_main(
            [
                "--synthetic",
                "--n-seeds",
                "1",
                "--diagnostics",
                "--diagnostic",
                str(out_root / "plot.png"),
                "--results",
                str(out_root / "plot.png" / "results.csv"),
            ]
        )
    assert not (out_root / "plot.png").exists()


@pytest.mark.parametrize("bad_name", ["existing_diag.png", "existing_diag_dir"])
def test_benchmark_directory_target_rejected(tmp_path, bad_name):
    bad_dir = tmp_path / bad_name
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        cli_main(
            [
                "--synthetic",
                "--n-seeds",
                "1",
                "--diagnostics",
                "--diagnostic",
                str(bad_dir),
                "--results",
                str(tmp_path / "dir_guard_res.csv"),
            ]
        )
    assert not (tmp_path / "dir_guard_res_metadata.json").exists()


def test_allstar_extract_known_xy_photutils_shims():
    class _Runner19:
        fit_results = [
            Table(
                {
                    "x_fit": [31.2, np.nan],
                    "y_fit": [30.0, np.nan],
                    "x_init": [30.0, 50.0],
                    "y_init": [30.0, 50.0],
                }
            )
        ]

    known = _extract_known_xy(_Runner19(), np.array([[30.0, 30.0], [50.0, 50.0]]))
    assert np.allclose(known, np.array([[31.2, 30.0], [50.0, 50.0]]))

    class _StepFitter13:
        def results_to_init_params(self):
            return Table({"x_init": [41.5], "y_init": [22.0]})

    class _Runner13:
        fit_results = [_StepFitter13()]

    known_13 = _extract_known_xy(_Runner13(), np.array([[40.0, 22.0]]))
    assert np.allclose(known_13, np.array([[41.5, 22.0]]))

    class _Model19:
        class _Param:
            def __init__(self, v):
                self.value = v

        def __init__(self, x, y):
            self.x_0 = self._Param(x)
            self.y_0 = self._Param(y)

    class _Snap19:
        _fit_models = [_Model19(101.4, 25.0)]

    class _Runner19Models:
        fit_results = [_Snap19()]

    assert np.allclose(
        _extract_known_xy(_Runner19Models(), np.array([[100.0, 25.0]])),
        np.array([[101.4, 25.0]]),
    )


def test_benchmark_classical_fallback_on_neural_failure(tmp_path):
    sweep_args = argparse.Namespace(
        n_per_bin=6,
        train_per_bin=2,
        val_per_bin=1,
        test_per_bin=2,
        reference_max_mag=16.5,
        reference_stars=8,
        stamp=15,
        oversampling=2,
        iterations=1,
        epochs=2,
        learning_rate=1e-2,
        channels=4,
        max_residual_rms=1e-4,
        zero_point=25.0,
        background=50.0,
        gain=1.0,
        read_noise=3.0,
        moffat_alpha=1.5,
        moffat_beta=3.0,
        device="cpu",
        seed=42,
        n_seeds=1,
        results=str(tmp_path / "cls_fallback.csv"),
        diagnostics=False,
        diagnostic=str(tmp_path / "cls_diag.png"),
        allow_neural_failure=True,
    )
    fallback_out = _run_synthetic_benchmark_single(sweep_args)
    assert fallback_out["neural_error"] is not None
    assert fallback_out["test_summary"] == [] and len(fallback_out["classical_summary"]) > 0
    assert all(
        np.isfinite(row[key])
        for row in fallback_out["classical_summary"]
        for key in (
            "bias_mag",
            "scatter_mag",
            "median_abs_dmag",
            "mean_centroid_err",
            "fit_success_rate",
        )
    )


def test_cli_apcorr_guard_and_log_nesting(tmp_path):
    mutated_cfg = PipelineConfig(stop_after="find")
    mutated_cfg.apcorr.enabled = True
    with pytest.raises(ValueError, match="apcorr cannot be enabled"):
        run_pipeline(tmp_path / "should_not_be_read.fits", mutated_cfg)

    # Reject --log-file nested beneath a reserved artifact path before creating directories
    log_nest_fits = tmp_path / "nested_log.fits"
    fits.writeto(log_nest_fits, np.ones((16, 16), dtype=np.float32), overwrite=True)
    with pytest.raises(SystemExit) as log_exc:
        cli_main(
            [
                str(log_nest_fits),
                "--stop-after",
                "find",
                "--log-file",
                str(tmp_path / "nested_log_run_metadata.json" / "run.log"),
            ]
        )
    assert log_exc.value.code == 2
    assert not (tmp_path / "nested_log_run_metadata.json").exists()

    # Pipeline rejects an existing directory at a planned output path before running FIND
    dir_fits = tmp_path / "dir_collision.fits"
    fits.writeto(dir_fits, np.ones((16, 16), dtype=np.float32), overwrite=True)
    (tmp_path / "dir_collision_original_image.png").mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        run_pipeline(str(dir_fits), PipelineConfig(stop_after="find"))
    with pytest.raises(SystemExit) as exc_info:
        cli_main([str(dir_fits), "--stop-after", "find"])
    assert exc_info.value.code == 2
    assert not (tmp_path / "dir_collision_find_photometry.csv").exists()

    # Zero usable held-out neural fits raises when allow_neural_failure=False
    from neural_daophot import benchmarks as bench_mod
    from neural_daophot.neural_epsf import NoValidatedPSFError

    strict_args = argparse.Namespace(
        n_per_bin=6,
        train_per_bin=2,
        val_per_bin=1,
        test_per_bin=2,
        reference_max_mag=16.5,
        reference_stars=8,
        stamp=15,
        oversampling=2,
        iterations=1,
        epochs=2,
        learning_rate=1e-2,
        channels=4,
        max_residual_rms=3.0,
        zero_point=25.0,
        background=50.0,
        gain=1.0,
        read_noise=3.0,
        moffat_alpha=1.5,
        moffat_beta=3.0,
        device="cpu",
        seed=42,
        n_seeds=1,
        results=str(tmp_path / "zero_usable.csv"),
        diagnostics=False,
        diagnostic=str(tmp_path / "zero_usable_diag.png"),
        allow_neural_failure=False,
    )
    orig_eval = bench_mod.evaluate_synthetic_photometry
    try:
        bench_mod.evaluate_synthetic_photometry = lambda *a, **kw: (
            [{"bin": "10-12", "N": 0, "bias_mag": float("nan"), "scatter_mag": float("nan")}],
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([], dtype=bool),
            np.array([]),
            np.array([]),
        )
        with pytest.raises(NoValidatedPSFError, match="held-out"):
            _run_synthetic_benchmark_single(strict_args)
    finally:
        bench_mod.evaluate_synthetic_photometry = orig_eval

    # Invalid total-mode APCORR aperture radius rejects before FIND writes artifacts
    early_ap_fits = tmp_path / "early_apcorr.fits"
    _create_full_field_fits(early_ap_fits, seed=303)
    with pytest.raises(ValueError, match="Maximum CoG radius"):
        cli_main(
            [
                str(early_ap_fits),
                "--fwhm",
                "3.0",
                "--aperture-radius",
                "15.0",
            ]
        )
    assert not (tmp_path / "early_apcorr_find_photometry.csv").exists()
    assert not (tmp_path / "early_apcorr_find_sources.png").exists()


def test_benchmark_sweeps_stage_metadata_and_preserve_on_failure(tmp_path):
    from neural_daophot import benchmarks as bench_mod

    res_base = tmp_path / "sweep.csv"
    rms_csv = tmp_path / "sweep_rms_sensitivity.csv"
    rms_fail_meta = tmp_path / "sweep_rms1.5_metadata.json"
    rms_ok_meta = tmp_path / "sweep_rms5.0_metadata.json"
    ch_csv = tmp_path / "sweep_channel_ablation.csv"
    ch4_meta = tmp_path / "sweep_ch4_metadata.json"
    ch8_meta = tmp_path / "sweep_ch8_metadata.json"

    for p, content in (
        (rms_csv, "PRIOR_RMS_CSV\n"),
        (rms_fail_meta, '{"prior": "rms1.5"}'),
        (ch_csv, "PRIOR_CH_CSV\n"),
        (ch4_meta, '{"prior": "ch4"}'),
    ):
        p.write_text(content, encoding="utf-8")

    sweep_args = argparse.Namespace(
        n_per_bin=6,
        train_per_bin=2,
        val_per_bin=1,
        test_per_bin=2,
        reference_max_mag=16.5,
        reference_stars=8,
        stamp=15,
        oversampling=2,
        iterations=1,
        epochs=2,
        learning_rate=1e-2,
        channels=4,
        ablation_channels=[4, 8],
        max_residual_rms=3.0,
        zero_point=25.0,
        background=50.0,
        gain=1.0,
        read_noise=3.0,
        moffat_alpha=1.5,
        moffat_beta=3.0,
        device="cpu",
        seed=42,
        n_seeds=1,
        results=str(res_base),
        diagnostics=False,
        diagnostic=str(tmp_path / "sweep_diag.png"),
    )

    orig_prep = bench_mod._prepare_synthetic_benchmark_state
    orig_single = bench_mod._run_synthetic_benchmark_single
    try:
        bench_mod._prepare_synthetic_benchmark_state = lambda _args: {"stub": True}

        def _write_staged_single(run_args, prepared_state=None):
            rp = Path(run_args.results)
            tag = getattr(run_args, "results_tag", "")
            meta_p = rp.with_name(f"{rp.stem}{tag}_metadata.json")
            mode = _mode[0]
            if mode == "all_fail":
                err = f"failed {tag}"
                meta_p.write_text(json.dumps({"neural_error": err}), encoding="utf-8")
                return {
                    "test_summary": [],
                    "classical_summary": [
                        {"bin": "10-12", "N": 2, "bias_mag": 0.0, "scatter_mag": 0.01}
                    ],
                    "neural_error": err,
                }
            partial_fail = tag in ("_rms1.5", "_ch4")
            if partial_fail:
                err = f"partial failed {tag}"
                meta_p.write_text(json.dumps({"neural_error": err}), encoding="utf-8")
                return {
                    "test_summary": [],
                    "classical_summary": [
                        {"bin": "10-12", "N": 2, "bias_mag": 0.0, "scatter_mag": 0.01}
                    ],
                    "neural_error": err,
                }
            meta_p.write_text(json.dumps({"neural_error": None, "tag": tag}), encoding="utf-8")
            return {
                "test_summary": [{"bin": "10-12", "N": 2, "bias_mag": 0.0, "scatter_mag": 0.01}],
                "classical_summary": [
                    {"bin": "10-12", "N": 2, "bias_mag": 0.01, "scatter_mag": 0.02}
                ],
                "neural_error": None,
            }

        bench_mod._run_synthetic_benchmark_single = _write_staged_single

        # Total failure leaves pre-existing CSV and metadata completely untouched
        _mode = ["all_fail"]
        with pytest.raises(RuntimeError, match="All RMS sensitivity scan settings failed"):
            bench_mod.run_rms_sensitivity_scan(sweep_args)
        assert rms_csv.read_text(encoding="utf-8") == "PRIOR_RMS_CSV\n"
        assert rms_fail_meta.read_text(encoding="utf-8") == '{"prior": "rms1.5"}'
        assert not rms_ok_meta.exists()

        with pytest.raises(RuntimeError, match="All channel ablation widths failed"):
            bench_mod.run_channel_ablation(sweep_args)
        assert ch_csv.read_text(encoding="utf-8") == "PRIOR_CH_CSV\n"
        assert ch4_meta.read_text(encoding="utf-8") == '{"prior": "ch4"}'
        assert not ch8_meta.exists()

        # Partial failure publishes both accepted CSV and failure metadata alongside succeeded runs
        _mode = ["partial"]
        bench_mod.run_rms_sensitivity_scan(sweep_args)
        assert "PRIOR_RMS_CSV" not in rms_csv.read_text(encoding="utf-8")
        assert json.loads(rms_fail_meta.read_text(encoding="utf-8"))["neural_error"] == (
            "partial failed _rms1.5"
        )
        assert json.loads(rms_ok_meta.read_text(encoding="utf-8"))["neural_error"] is None

        bench_mod.run_channel_ablation(sweep_args)
        assert "PRIOR_CH_CSV" not in ch_csv.read_text(encoding="utf-8")
        assert json.loads(ch4_meta.read_text(encoding="utf-8"))["neural_error"] == (
            "partial failed _ch4"
        )
        assert json.loads(ch8_meta.read_text(encoding="utf-8"))["neural_error"] is None
        assert not list(tmp_path.glob(".*stage*"))

        # Candidate RuntimeError still stages failure metadata and keeps classical baseline
        bench_mod._prepare_synthetic_benchmark_state = lambda _args: {
            "class_rows": [{"bin": "10-12", "N": 2, "bias_mag": 0.012, "scatter_mag": 0.025}]
        }

        def _raising_partial(run_args, prepared_state=None):
            rp = Path(run_args.results)
            tag = getattr(run_args, "results_tag", "")
            if tag in ("_rms1.5", "_ch4"):
                raise RuntimeError(f"raised {tag}")
            meta_p = rp.with_name(f"{rp.stem}{tag}_metadata.json")
            meta_p.write_text(json.dumps({"neural_error": None, "tag": tag}), encoding="utf-8")
            return {
                "test_summary": [{"bin": "10-12", "N": 2, "bias_mag": 0.0, "scatter_mag": 0.01}],
                "classical_summary": prepared_state["class_rows"],
                "neural_error": None,
            }

        rms_fail_meta.write_text('{"neural_error": null, "stale": true}', encoding="utf-8")
        ch4_meta.write_text('{"neural_error": null, "stale": true}', encoding="utf-8")
        bench_mod._run_synthetic_benchmark_single = _raising_partial

        rms_rows = bench_mod.run_rms_sensitivity_scan(sweep_args)
        assert json.loads(rms_fail_meta.read_text(encoding="utf-8"))["neural_error"] == (
            "raised _rms1.5"
        )
        cls_rms_15 = [
            r for r in rms_rows if r["max_residual_rms"] == 1.5 and r["method"] == "classical"
        ][0]
        assert np.isclose(cls_rms_15["mean_bias_mag"], 0.012)

        ch_rows = bench_mod.run_channel_ablation(sweep_args)
        assert json.loads(ch4_meta.read_text(encoding="utf-8"))["neural_error"] == "raised _ch4"
        ch4_methods = {r["method"]: r for r in ch_rows if r["channels"] == 4}
        assert ch4_methods["neural"]["n_parameters"] > 0
        assert ch4_methods["classical"]["n_parameters"] == 0
        assert np.isclose(ch4_methods["classical"]["mean_bias_mag"], 0.012)
    finally:
        bench_mod._prepare_synthetic_benchmark_state = orig_prep
        bench_mod._run_synthetic_benchmark_single = orig_single
