"""Unified CLI orchestrating the Stetson / IRAF DAOPHOT workflow and benchmarks."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from neural_daophot.auto_params import characterize_image
from neural_daophot.config import (
    VALID_APCORR_TARGETS,
    VALID_FINDERS,
    VALID_STOP_STAGES,
    AllstarConfig,
    ApcorrConfig,
    AutoParamsConfig,
    FindConfig,
    NeuralPSFConfig,
    PhotConfig,
    PickConfig,
    PipelineConfig,
)
from neural_daophot.find import run_find
from neural_daophot.io_utils import derive_output_base, load_fits_image, save_metadata_json
from neural_daophot.phot import run_phot
from neural_daophot.pick import run_pick

logger = logging.getLogger("neural_daophot")


def _configure_logging(log_file: str | None = None, quiet: bool = False) -> None:
    """Configure structured logging with console verbosity controlled independently by `--quiet`."""
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING if quiet else logging.INFO)
    handlers: list[logging.Handler] = [console]
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        handlers.append(file_handler)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the neural-daophot argument parser."""
    parser = argparse.ArgumentParser(
        prog="neural-daophot",
        description=(
            "Automated stellar photometry following IRAF DAOPHOT "
            "(FIND -> PHOT/daomag -> PICK -> PSF -> ALLSTAR -> APCORR) "
            "powered by a spatially varying neural-regularized empirical ePSF."
        ),
    )
    parser.add_argument(
        "fits_file",
        nargs="?",
        default=None,
        help="Input 2-D FITS image path (optional when running --benchmark modes).",
    )

    # Stage control
    stage = parser.add_argument_group("Pipeline stage control")
    stage.add_argument(
        "--stop-after",
        choices=VALID_STOP_STAGES,
        default=None,
        help="Terminate cleanly after the specified DAOPHOT stage (default: allstar).",
    )
    stage.add_argument(
        "--aperture-only",
        action="store_true",
        help="Exact alias for --stop-after phot (runs FIND + PHOT and skips PSF/ALLSTAR).",
    )

    # Auto-characterization & detector parameters
    det = parser.add_argument_group("Detector & automated characterization")
    det.add_argument(
        "--saturation", type=float, default=65000.0, help="Saturation ADU (default: 65000)."
    )
    det.add_argument(
        "--gain", type=float, default=None, help="CCD gain e-/ADU (default: header GAIN or 1.0)."
    )
    det.add_argument(
        "--readnoise",
        "--read-noise",
        dest="readnoise",
        type=float,
        default=None,
        help="CCD read noise e- (default: header READNOIS or 0.0).",
    )
    det.add_argument(
        "--threshold-sigma", type=float, default=5.0, help="Detection threshold in sky sigmas."
    )
    det.add_argument(
        "--fwhm", type=float, default=None, help="Override auto-detected FWHM (pixels)."
    )
    det.add_argument(
        "--sky", type=float, default=None, help="Override auto-measured sky median (ADU)."
    )
    det.add_argument(
        "--sigma", type=float, default=None, help="Override auto-measured sky sigma (ADU)."
    )
    det.add_argument(
        "--datamin", type=float, default=None, help="Override low_good_data = sky - 3*sigma."
    )
    det.add_argument(
        "--datamax", type=float, default=None, help="Override high_good_data = 0.9*saturation."
    )
    det.add_argument(
        "--finder", choices=VALID_FINDERS, default="iraf", help="Star finder algorithm."
    )
    det.add_argument(
        "--min-separation-fwhm",
        type=float,
        default=0.75,
        help=(
            "Minimum separation between detected peaks in units of FWHM for FIND and "
            "ALLSTAR residual detection (default: 0.75; 0 disables separation filtering)."
        ),
    )

    # PHOT / daomag
    phot_grp = parser.add_argument_group("PHOT / daomag aperture photometry")
    phot_grp.add_argument(
        "--aperture-fwhm-mult",
        type=float,
        default=1.0,
        help="Circular aperture radius as multiple of FWHM (default: 1.0).",
    )
    phot_grp.add_argument(
        "--aperture-radius",
        type=float,
        default=None,
        help="Explicit circular aperture radius in pixels (overrides --aperture-fwhm-mult).",
    )
    phot_grp.add_argument(
        "--zero-point", type=float, default=25.0, help="Instrumental magnitude zero point."
    )

    # PICK & Neural PSF
    psf_grp = parser.add_argument_group("PICK & Neural ePSF")
    psf_grp.add_argument(
        "--stamp", type=int, default=None, help="Odd cutout stamp size in pixels (auto if omitted)."
    )
    psf_grp.add_argument(
        "--n-stars", type=int, default=30, help="Max PICK PSF reference stars (default: 30)."
    )
    psf_grp.add_argument(
        "--min-separation", type=float, default=None, help="Min neighbor separation for PICK (px)."
    )
    psf_grp.add_argument(
        "--oversampling", type=int, default=4, help="Oversampling factor (default: 4)."
    )
    psf_grp.add_argument(
        "--iterations", type=int, default=3, help="Outer ePSF refinement cycles (default: 3)."
    )
    psf_grp.add_argument(
        "--epochs", type=int, default=250, help="Neural training epochs per cycle (default: 250)."
    )
    psf_grp.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Adam learning rate (default: 1e-3)."
    )
    psf_grp.add_argument(
        "--channels", type=int, default=32, help="SpatialResidualPSF conv channels (default: 32)."
    )
    psf_grp.add_argument(
        "--max-residual-rms", type=float, default=3.0, help="Reference star RMS rejection cut."
    )
    psf_grp.add_argument(
        "--validation-fraction", type=float, default=0.2, help="Held-out PICK validation fraction."
    )
    psf_grp.add_argument(
        "--grid-size", type=int, default=5, help="Detector grid dimension for GriddedPSFModel."
    )
    psf_grp.add_argument(
        "--static-psf", action="store_true", help="Use static ImagePSF instead of GriddedPSFModel."
    )
    psf_grp.add_argument(
        "--device", default=None, choices=["cpu", "cuda"], help="PyTorch compute device."
    )
    psf_grp.add_argument(
        "--seed", type=int, default=42, help="Random seed for deterministic execution."
    )
    psf_grp.add_argument(
        "--max-group-size",
        type=int,
        default=8,
        help=(
            "Maximum simultaneous sources per PSF/ALLSTAR fitting group before spatial "
            "splitting (default: 8)."
        ),
    )
    psf_grp.add_argument(
        "--fitter-maxiters",
        type=int,
        default=200,
        help="Maximum optimizer iterations per PSF/ALLSTAR group fit (default: 200).",
    )
    psf_grp.add_argument(
        "--skip-psf-full-fit",
        action="store_true",
        default=False,
        help=(
            "Skip single-pass full-catalog PSF photometry in Task 4 when running full pipeline "
            "through ALLSTAR."
        ),
    )

    # ALLSTAR & APCORR
    als_grp = parser.add_argument_group("ALLSTAR & Aperture Correction (CoG)")
    als_grp.add_argument(
        "--allstar-niters", type=int, default=3, help="ALLSTAR subtraction cycles (default: 3)."
    )
    als_grp.add_argument(
        "--min-nonconv-snr",
        type=float,
        default=5.0,
        help=(
            "Minimum SNR required to retain a non-converged (flags & 8) ALLSTAR fit (default: 5.0)."
        ),
    )
    als_grp.add_argument(
        "--max-nonconv-chi",
        type=float,
        default=5.0,
        help=(
            "Maximum chi required to retain a non-converged (flags & 8) ALLSTAR fit (default: 5.0)."
        ),
    )
    als_grp.add_argument(
        "--no-local-sky",
        action="store_false",
        dest="local_sky",
        default=True,
        help="Disable smooth/local sky estimation in FIND and ALLSTAR (use global sky only).",
    )
    als_grp.add_argument(
        "--aperture-correction",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Compute CoG aperture correction & tie zero points "
            "(enabled by default in full pipeline)."
        ),
    )
    als_grp.add_argument(
        "--cog-radii-mults",
        type=float,
        nargs="+",
        default=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        help="Curve-of-growth aperture radii in units of FWHM.",
    )
    als_grp.add_argument(
        "--apcorr-ref-mult", type=float, default=None, help="Explicit CoG reference radius (FWHM)."
    )
    als_grp.add_argument(
        "--apcorr-auto-plateau", action="store_true", help="Use automatic CoG plateau (<0.005 mag)."
    )
    als_grp.add_argument(
        "--apcorr-target",
        choices=VALID_APCORR_TARGETS,
        default="total",
        help="Target zero point for mag_apcorr (default: total).",
    )

    # Logging
    log_grp = parser.add_argument_group("Logging")
    log_grp.add_argument("--log-file", default=None, help="Optional log file path.")
    log_grp.add_argument("--quiet", action="store_true", help="Reduce console log verbosity.")

    # Benchmarks
    bench = parser.add_argument_group("Synthetic benchmarks")
    bench.add_argument(
        "--benchmark", action="store_true", help="Run default synthetic benchmark suite."
    )
    bench.add_argument(
        "--synthetic", action="store_true", help="Run multi-seed spatial aberration benchmark."
    )
    bench.add_argument(
        "--rms-sensitivity",
        action="store_true",
        help="Run residual-RMS threshold sensitivity scan.",
    )
    bench.add_argument(
        "--channel-ablation", action="store_true", help="Run SpatialResidualPSF channel ablation."
    )
    bench.add_argument(
        "--spatial-generalization",
        action="store_true",
        help="Run center-vs-edge extrapolation test.",
    )
    bench.add_argument(
        "--crowding-benchmark",
        action="store_true",
        help="Run blended-companion crowding benchmark.",
    )
    bench.add_argument("--n-seeds", type=int, default=5)
    bench.add_argument("--n-per-bin", type=int, default=200)
    bench.add_argument("--train-per-bin", type=int, default=140)
    bench.add_argument("--val-per-bin", type=int, default=30)
    bench.add_argument("--test-per-bin", type=int, default=30)
    bench.add_argument("--reference-max-mag", type=float, default=16.0)
    bench.add_argument("--reference-stars", type=int, default=150)
    bench.add_argument("--results", default="synthetic_photometry_results.csv")
    bench.add_argument("--diagnostics", action="store_true")
    bench.add_argument("--diagnostic", default="neural_epsf_diagnostic.png")
    bench.add_argument("--ablation-channels", type=int, nargs="+", default=[8, 16, 32])
    bench.add_argument("--central-radius", type=float, default=0.45)
    bench.add_argument("--edge-radius", type=float, default=0.65)
    bench.add_argument("--spatial-train-stars", type=int, default=25)
    bench.add_argument("--spatial-test-stars", type=int, default=25)
    bench.add_argument("--spatial-test-max-mag", type=float, default=15.0)
    bench.add_argument("--crowding-stamp", type=int, default=61)
    bench.add_argument(
        "--crowding-separations", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0]
    )
    bench.add_argument("--crowding-trials", type=int, default=20)
    bench.add_argument("--crowding-ref-mag", type=float, default=14.0)
    bench.add_argument("--crowding-flux-ratio", type=float, default=1.0)
    bench.add_argument("--moffat-alpha", type=float, default=1.5)
    bench.add_argument("--moffat-beta", type=float, default=3.0)
    bench.add_argument("--background", type=float, default=30.0)

    return parser


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Translate parsed CLI arguments into a PipelineConfig instance."""
    if args.aperture_only and args.stop_after is not None and args.stop_after != "phot":
        raise ValueError("--aperture-only conflicts with --stop-after values other than 'phot'.")
    stop_after = "phot" if args.aperture_only else (args.stop_after or "allstar")

    apcorr_enabled = (
        (stop_after == "allstar")
        if args.aperture_correction is None
        else bool(args.aperture_correction)
    )
    if stop_after == "phot" and apcorr_enabled and args.apcorr_target == "allstar":
        raise ValueError(
            "--apcorr-target allstar requires ALLSTAR and cannot be used with "
            "--stop-after phot or --aperture-only."
        )
    if stop_after in ("find", "pick", "psf") and args.aperture_correction is True:
        raise ValueError(f"--aperture-correction cannot be run with --stop-after {stop_after}.")

    phot_cfg = PhotConfig(
        aperture_fwhm_mult=args.aperture_fwhm_mult,
        aperture_radius=args.aperture_radius,
        zero_point=args.zero_point,
    )

    local_sky_enabled = bool(getattr(args, "local_sky", True))
    min_sep_fwhm = float(getattr(args, "min_separation_fwhm", 0.75))
    max_group_size = int(getattr(args, "max_group_size", 8))
    fitter_maxiters = int(getattr(args, "fitter_maxiters", 200))
    fit_all_psf_sources = not bool(getattr(args, "skip_psf_full_fit", False))

    return PipelineConfig(
        auto_params=AutoParamsConfig(
            threshold_sigma=args.threshold_sigma,
            saturation=args.saturation,
            gain=args.gain,
            readnoise=args.readnoise,
            finder_type=args.finder,
            fwhm_override=args.fwhm,
            sky_override=args.sky,
            sigma_override=args.sigma,
            datamin_override=args.datamin,
            datamax_override=args.datamax,
        ),
        find=FindConfig(
            finder_type=args.finder,
            min_separation_fwhm=min_sep_fwhm,
            local_sky=local_sky_enabled,
        ),
        phot=phot_cfg,
        pick=PickConfig(
            max_stars=args.n_stars,
            stamp_size=args.stamp,
            min_separation=args.min_separation,
        ),
        psf=NeuralPSFConfig(
            stamp_size=args.stamp,
            oversampling=args.oversampling,
            iterations=args.iterations,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            channels=args.channels,
            max_residual_rms=args.max_residual_rms,
            validation_fraction=args.validation_fraction,
            grid_size=args.grid_size,
            static_psf=args.static_psf,
            device=args.device,
            seed=args.seed,
            max_group_size=max_group_size,
            fitter_maxiters=fitter_maxiters,
            fit_all_sources=fit_all_psf_sources,
            zero_point=args.zero_point,
        ),
        allstar=AllstarConfig(
            niters=args.allstar_niters,
            local_sky=local_sky_enabled,
            min_separation_fwhm=min_sep_fwhm,
            finder_type=args.finder,
            max_group_size=max_group_size,
            fitter_maxiters=fitter_maxiters,
            min_nonconv_snr=float(getattr(args, "min_nonconv_snr", 5.0)),
            max_nonconv_chi=float(getattr(args, "max_nonconv_chi", 5.0)),
            annulus_r_in_fwhm_mult=phot_cfg.annulus_r_in_fwhm_mult,
            annulus_r_in_offset=phot_cfg.annulus_r_in_offset,
            annulus_r_out_fwhm_mult=phot_cfg.annulus_r_out_fwhm_mult,
            annulus_r_out_offset=phot_cfg.annulus_r_out_offset,
            zero_point=args.zero_point,
        ),
        apcorr=ApcorrConfig(
            enabled=apcorr_enabled,
            cog_radii_mults=tuple(args.cog_radii_mults),
            ref_radius_mult=args.apcorr_ref_mult,
            auto_plateau=args.apcorr_auto_plateau,
            target=args.apcorr_target,
        ),
        stop_after=stop_after,
        log_file=args.log_file,
        verbose=not args.quiet,
    )


def _apcorr_metadata_summary(apcorr_res: dict[str, Any]) -> dict[str, Any]:
    """Extract JSON-serializable scalar APCORR diagnostics for run metadata."""
    omit = {
        "per_star_delta_mags",
        "cog_table",
        "matched_ref_mag",
        "matched_raw_diff",
        "matched_tied_diff",
    }
    return {k: v for k, v in apcorr_res.items() if k not in omit}


def _pipeline_output_paths(fits_file: str | Path, config: PipelineConfig) -> list[Path]:
    """Return every stage output artifact path expected for `fits_file` and `config`."""
    base = derive_output_base(fits_file)
    paths: list[Path] = [Path(f"{base}_run_metadata.json")]
    stage_order = ("find", "phot", "pick", "psf", "allstar")
    max_stage = stage_order.index(config.stop_after)
    if max_stage >= 0:
        paths.extend(
            [
                Path(f"{base}_find_photometry.csv"),
                Path(f"{base}_original_image.png"),
                Path(f"{base}_find_sources.png"),
            ]
        )
    if max_stage >= 1:
        paths.extend(
            [
                Path(f"{base}_aperture_photometry.csv"),
                Path(f"{base}_aperture_photometry_sources.png"),
            ]
        )
    if max_stage >= 2:
        paths.append(Path(f"{base}_pick_psf_stars.csv"))
    if max_stage >= 3:
        paths.extend(
            [
                Path(f"{base}_psf_photometry.csv"),
                Path(f"{base}_neural_epsf.npy"),
                Path(f"{base}_epsf_variance.npy"),
                Path(f"{base}_neural_epsf_model.pt"),
                Path(f"{base}_neural_epsf_diagnostic.png"),
                Path(f"{base}_psf_photometry_results.png"),
            ]
        )
    if max_stage >= 4:
        paths.extend(
            [
                Path(f"{base}_allstar_photometry.csv"),
                Path(f"{base}_allstar_sources.png"),
                Path(f"{base}_allstar_residual.fits"),
                Path(f"{base}_allstar_residual.png"),
            ]
        )
    if config.apcorr.enabled:
        paths.extend(
            [
                Path(f"{base}_curve_of_growth.csv"),
                Path(f"{base}_curve_of_growth.png"),
            ]
        )
    return paths


def _validate_pipeline_paths(fits_file: str | Path, config: PipelineConfig) -> None:
    """Reject pipeline output artifacts that alias the input, each other, or directories."""
    out_paths = _pipeline_output_paths(fits_file, config)
    for out_path in out_paths:
        if _same_file_path(fits_file, out_path):
            raise ValueError(
                f"Output artifact ({out_path}) cannot alias the input FITS file ({fits_file})."
            )
        if out_path.exists() and not out_path.is_file():
            raise ValueError(f"Planned output path ({out_path}) exists and is not a regular file.")
        for ancestor in out_path.parents:
            if ancestor.exists() and not ancestor.is_dir():
                raise ValueError(
                    f"Planned output path ({out_path}) has non-directory ancestor ({ancestor})."
                )
    for idx, path_a in enumerate(out_paths):
        for path_b in out_paths[idx + 1 :]:
            if _same_file_path(path_a, path_b):
                raise ValueError(
                    f"Output artifacts ({path_a}) and ({path_b}) cannot alias each other."
                )


def run_pipeline(fits_file: str, config: PipelineConfig) -> dict[str, Any]:
    """Run the DAOPHOT pipeline up to `config.stop_after` on `fits_file`."""
    if config.apcorr.enabled and config.stop_after in ("find", "pick", "psf"):
        raise ValueError(
            f"apcorr cannot be enabled with stop_after={config.stop_after!r}; "
            "it only applies to 'phot' (--aperture-only) or 'allstar'."
        )
    if config.stop_after == "phot" and config.apcorr.enabled and config.apcorr.target == "allstar":
        raise ValueError("apcorr target='allstar' cannot be used with stop_after='phot'.")
    _validate_pipeline_paths(fits_file, config)
    output_base = derive_output_base(fits_file)
    fits_label = Path(fits_file).name
    data, header, primary_header = load_fits_image(fits_file)

    auto_params = characterize_image(
        data, header=header, primary_header=primary_header, config=config.auto_params
    )
    if config.apcorr.enabled and config.apcorr.target == "total":
        r_ap_check = config.phot.resolve_aperture_radius(auto_params.fwhm)
        config.apcorr.validate_against_aperture(auto_params.fwhm, r_ap_check)

    metadata: dict[str, Any] = {
        "fits_file": str(fits_file),
        "output_base": output_base,
        "image_shape": list(data.shape),
        "stop_after": config.stop_after,
        "auto_params": auto_params.to_dict(),
        "stage_counts": {},
    }

    # Task 1: FIND / daofind
    find_table = run_find(
        data,
        auto_params=auto_params,
        config=config.find,
        output_base=output_base,
        fits_label=fits_label,
    )
    metadata["stage_counts"]["find"] = len(find_table)
    metadata["find"] = {
        "finder_type": config.find.finder_type,
        "min_separation_fwhm": config.find.min_separation_fwhm,
        "min_separation_px": float(config.find.min_separation_fwhm * auto_params.fwhm),
        "local_sky": config.find.local_sky,
    }
    if config.stop_after == "find":
        save_metadata_json(f"{output_base}_run_metadata.json", metadata)
        return {"auto_params": auto_params, "find": find_table, "metadata": metadata}

    # Task 2: PHOT / daomag
    will_run_pick = config.stop_after in ("pick", "psf", "allstar")
    daomag_table = run_phot(
        data,
        find_table=find_table,
        auto_params=auto_params,
        config=config.phot,
        output_base=output_base,
        fits_label=fits_label,
        save_plot=not will_run_pick,
    )
    metadata["stage_counts"]["phot"] = len(daomag_table)
    metadata["aperture_radius_px"] = float(
        daomag_table.meta.get("aperture_radius", auto_params.fwhm)
    )

    if config.stop_after == "phot":
        if config.apcorr.enabled:
            from neural_daophot.apcorr import run_aperture_correction

            apcorr_res = run_aperture_correction(
                data=data,
                daomag_table=daomag_table,
                auto_params=auto_params,
                config=config.apcorr,
                allstar_table=None,
                pick_table=None,
                output_base=output_base,
            )
            metadata["apcorr"] = _apcorr_metadata_summary(apcorr_res)
        save_metadata_json(f"{output_base}_run_metadata.json", metadata)
        return {
            "auto_params": auto_params,
            "find": find_table,
            "phot": daomag_table,
            "metadata": metadata,
        }

    # Task 3: PICK / PSTSELECT
    pick_table = run_pick(
        data,
        daomag_table=daomag_table,
        auto_params=auto_params,
        config=config.pick,
        output_base=output_base,
        fits_label=fits_label,
    )
    metadata["stage_counts"]["pick"] = len(pick_table)
    if config.stop_after == "pick":
        save_metadata_json(f"{output_base}_run_metadata.json", metadata)
        return {
            "auto_params": auto_params,
            "find": find_table,
            "phot": daomag_table,
            "pick": pick_table,
            "metadata": metadata,
        }

    # Task 4: PSF (lazy import keeps early-exit modes PyTorch-free)
    from neural_daophot.psf import run_psf

    psf_result = run_psf(
        data=data,
        daomag_table=daomag_table,
        pick_table=pick_table,
        auto_params=auto_params,
        psf_config=config.psf,
        pick_config=config.pick,
        output_base=output_base,
    )
    metadata["stage_counts"]["psf"] = len(psf_result.psf_table)
    metadata["neural_epsf"] = {
        "stamp_size": psf_result.stamp_size,
        "oversampling": psf_result.oversampling,
        "exact_grid_shape": list(psf_result.info["exact_grid_shape"]),
        "best_validation_score": psf_result.info["best_validation_score"],
        "device": psf_result.info["device"],
        "static_psf": config.psf.static_psf,
        "grid_size": config.psf.grid_size,
        "max_group_size": config.psf.max_group_size,
        "fitter_maxiters": config.psf.fitter_maxiters,
        "fit_all_sources": config.psf.fit_all_sources,
    }
    if config.stop_after == "psf":
        save_metadata_json(f"{output_base}_run_metadata.json", metadata)
        return {
            "auto_params": auto_params,
            "find": find_table,
            "phot": daomag_table,
            "pick": pick_table,
            "psf": psf_result,
            "metadata": metadata,
        }

    # Task 5: ALLSTAR
    from neural_daophot.allstar import run_allstar

    allstar_table, residual_image = run_allstar(
        data=data,
        daomag_table=daomag_table,
        psf_model=psf_result.psf_model,
        auto_params=auto_params,
        config=config.allstar,
        stamp_size=psf_result.stamp_size,
        header=header,
        output_base=output_base,
        fits_label=fits_label,
    )
    metadata["stage_counts"]["allstar"] = len(allstar_table)
    metadata["stage_counts"]["allstar_rejected"] = int(allstar_table.meta.get("rejected_count", 0))
    r_in_allstar, r_out_allstar = config.allstar.resolve_annulus_radii(auto_params.fwhm)
    metadata["allstar"] = {
        "niters": config.allstar.niters,
        "local_sky": config.allstar.local_sky,
        "min_separation_fwhm": config.allstar.min_separation_fwhm,
        "max_group_size": config.allstar.max_group_size,
        "fitter_maxiters": config.allstar.fitter_maxiters,
        "min_nonconv_snr": config.allstar.min_nonconv_snr,
        "max_nonconv_chi": config.allstar.max_nonconv_chi,
        "annulus_r_in_px": float(r_in_allstar),
        "annulus_r_out_px": float(r_out_allstar),
    }

    # Task 6: Curve-of-Growth & Aperture Correction
    if config.apcorr.enabled:
        from neural_daophot.apcorr import run_aperture_correction

        apcorr_res = run_aperture_correction(
            data=data,
            daomag_table=daomag_table,
            auto_params=auto_params,
            config=config.apcorr,
            allstar_table=allstar_table,
            pick_table=pick_table,
            output_base=output_base,
        )
        metadata["apcorr"] = _apcorr_metadata_summary(apcorr_res)

    save_metadata_json(f"{output_base}_run_metadata.json", metadata)
    return {
        "auto_params": auto_params,
        "find": find_table,
        "phot": daomag_table,
        "pick": pick_table,
        "psf": psf_result,
        "allstar": allstar_table,
        "residual_image": residual_image,
        "metadata": metadata,
    }


def _same_file_path(path_a: str | Path, path_b: str | Path) -> bool:
    """Return True if two paths refer to the same file via symlink resolution or hard link."""
    pa = Path(path_a)
    pb = Path(path_b)
    if pa.resolve() == pb.resolve():
        return True
    return pa.exists() and pb.exists() and pa.samefile(pb)


def _reserved_artifact_paths(
    args: argparse.Namespace,
    is_benchmark: bool,
    config: PipelineConfig | None = None,
) -> list[Path]:
    """Collect active input/output paths that `--log-file` must not overwrite or corrupt."""
    paths: list[Path] = []
    if is_benchmark:
        res_p = Path(args.results)
        diag_raw = Path(args.diagnostic)
        diag_ext = diag_raw.suffix or ".png"
        base_seed = int(getattr(args, "seed", 42))
        n_seeds = max(int(getattr(args, "n_seeds", 1)), 1)

        if args.rms_sensitivity:
            paths.append(res_p.with_name(f"{res_p.stem}_rms_sensitivity.csv"))
            for thr in (1.5, 2.0, 3.0, 4.0, 5.0):
                paths.append(res_p.with_name(f"{res_p.stem}_rms{thr:.1f}_metadata.json"))
        elif args.channel_ablation:
            paths.append(res_p.with_name(f"{res_p.stem}_channel_ablation.csv"))
            for c in getattr(args, "ablation_channels", []):
                paths.append(res_p.with_name(f"{res_p.stem}_ch{c}_metadata.json"))
        elif args.spatial_generalization:
            paths.append(res_p.with_name(f"{res_p.stem}_spatial_generalization.csv"))
        elif args.crowding_benchmark:
            paths.append(res_p.with_name(f"{res_p.stem}_crowding.csv"))
        else:
            paths.append(res_p)
            seeds = [base_seed + i for i in range(n_seeds)]
            seed_suffixes = [f"_seed{s}" if n_seeds > 1 else "" for s in seeds]
            for suf in seed_suffixes:
                paths.append(res_p.with_name(f"{res_p.stem}{suf}_metadata.json"))
                if getattr(args, "diagnostics", False):
                    paths.append(diag_raw.with_name(f"{diag_raw.stem}{suf}{diag_ext}"))
        return paths

    if args.fits_file is not None and config is not None:
        paths.append(Path(args.fits_file))
        paths.extend(_pipeline_output_paths(args.fits_file, config))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `neural-daophot`."""
    import matplotlib

    matplotlib.use("Agg")
    parser = build_parser()
    args = parser.parse_args(argv)

    specific_modes = (
        args.rms_sensitivity,
        args.channel_ablation,
        args.spatial_generalization,
        args.crowding_benchmark,
        args.synthetic or args.benchmark,
    )
    active_modes = sum(bool(flag) for flag in specific_modes)
    if active_modes > 1:
        parser.error(
            "Benchmark mode flags (--synthetic/--benchmark, --rms-sensitivity, "
            "--channel-ablation, --spatial-generalization, --crowding-benchmark) "
            "are mutually exclusive."
        )

    config: PipelineConfig | None = None
    if active_modes == 1:
        if args.fits_file is not None:
            parser.error("Do not provide a FITS file when running a synthetic benchmark mode.")
    else:
        if args.fits_file is None:
            parser.error("Provide a FITS file or specify a --benchmark / --synthetic mode.")
        try:
            config = _config_from_args(args)
        except ValueError as exc:
            parser.error(str(exc))

    if config is not None and args.fits_file is not None:
        try:
            _validate_pipeline_paths(args.fits_file, config)
        except ValueError as exc:
            parser.error(str(exc))
    if args.log_file is not None:
        log_res = Path(args.log_file).resolve()
        for reserved in _reserved_artifact_paths(
            args, is_benchmark=(active_modes == 1), config=config
        ):
            res_res = Path(reserved).resolve()
            if (
                _same_file_path(args.log_file, reserved)
                or res_res in log_res.parents
                or log_res in res_res.parents
            ):
                parser.error(
                    f"--log-file ({args.log_file}) cannot alias or nest with reserved "
                    f"artifact ({reserved})."
                )
    _configure_logging(log_file=args.log_file, quiet=args.quiet)

    if active_modes == 1:
        if args.stamp is None:
            args.stamp = 21
        if args.gain is None:
            args.gain = 1.0
        if args.readnoise is None:
            args.readnoise = 3.0
        args.read_noise = args.readnoise

        from neural_daophot import benchmarks

        if args.rms_sensitivity:
            benchmarks.run_rms_sensitivity_scan(args)
            return 0
        if args.channel_ablation:
            benchmarks.run_channel_ablation(args)
            return 0
        if args.spatial_generalization:
            benchmarks.run_spatial_generalization_test(args)
            return 0
        if args.crowding_benchmark:
            benchmarks.run_crowding_benchmark(args)
            return 0
        benchmarks.run_synthetic_benchmark(args)
        return 0

    assert config is not None
    run_pipeline(args.fits_file, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
