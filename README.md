# CRISP-DAO

[![CI](https://github.com/MeArpanGhosh/CRISP-DAO/actions/workflows/ci.yml/badge.svg)](https://github.com/MeArpanGhosh/CRISP-DAO/actions/workflows/ci.yml)

> [!WARNING]
> **WORK IN PROGRESS:** Development and validation of **CRISP-DAO** (`neural-daophot`) are still actively ongoing. End-to-end verification on real observational FITS datasets is still in progress. Users should carefully inspect all intermediate products (`FIND`/`PHOT`/`PICK`/`PSF`/`ALLSTAR` CSV catalogs, neural ePSF diagnostic plots, curve-of-growth fits, residual FITS frames, and run metadata logs) before using outputs for scientific analysis or publication.

**Coordinate-Regularized Iterative Stellar Photometry** (`neural-daophot`) — Automated, publication-grade stellar photometry mirroring the classic **IRAF DAOPHOT / Stetson** workflow, where the `PSF` task is powered by a **neural-regularized, spatially varying empirical ePSF**.

## Workflow Overview

```text
FITS Frame (+ Header GAIN/READNOIS)
  │
  ▼
[Auto-Characterization] ──▶ Initial pass -> 4*FWHM dilated mask -> sky median, MAD sigma
  │                         datamin = sky - 3*sigma, datamax = 0.9*saturation
  ▼
[1. FIND / daofind] ──────▶ <base>_find_photometry.csv, <base>_find_sources.png
  │                         (--stop-after find)
  ▼
[2. PHOT / daomag] ───────▶ 1.0*FWHM default aperture, CCD error propagation
  │                         <base>_aperture_photometry.csv, <base>_aperture_photometry_sources.png
  │                         (--aperture-only / --stop-after phot)
  ▼
[3. PICK / PSTSELECT] ────▶ Isolated, unsaturated, MAD+morphology vetted PSF stars
  │                         <base>_pick_psf_stars.csv (--stop-after pick)
  ▼
[4. PSF (Neural ePSF)] ───▶ Exact (stamp*oversampling)^2 grid, Fourier shifts,
  │                         CoordConv SpatialResidualPSF -> GriddedPSFModel bridge
  │                         <base>_neural_epsf.{npy,pt}, <base>_psf_photometry.csv
  │                         (--stop-after psf)
  ▼
[5. ALLSTAR] ─────────────▶ Iterative simultaneous group fit, subtraction & refit
  │                         <base>_allstar_photometry.csv, <base>_allstar_residual.fits
  │                         <base>_allstar_sources.png, <base>_allstar_residual.png
  ▼
[6. APCORR (CoG Tie)] ────▶ Multi-aperture Curve-of-Growth + zero-point tie
                            <base>_curve_of_growth.{csv,png}, updates mag_apcorr
```

## Installation

```bash
git clone https://github.com/MeArpanGhosh/CRISP-DAO.git
cd CRISP-DAO
pip install -e ".[dev]"
```

## CLI Usage

### Full Automated DAOPHOT Pipeline
```bash
neural-daophot field.fits
```

### Early-Termination & Aperture-Only Modes
```bash
# Stop immediately after source detection (FIND)
neural-daophot field.fits --stop-after find

# Classic aperture-only mode (1.0*FWHM default, skips PyTorch/PSF/ALLSTAR)
neural-daophot field.fits --aperture-only

# Custom aperture + Curve-of-Growth aperture correction in aperture-only mode
neural-daophot field.fits --aperture-only --aperture-fwhm-mult 1.5 --aperture-correction

# Explicit pixel radius override (overrides --aperture-fwhm-mult)
neural-daophot field.fits --aperture-only --aperture-radius 5.0

# Stop after PICK or single-pass PSF
neural-daophot field.fits --stop-after pick
neural-daophot field.fits --stop-after psf --static-psf
```

### Custom Detector, Neural ePSF & Zero-Point Tie Options
```bash
neural-daophot field.fits \
  --gain 1.5 --readnoise 4.2 --saturation 60000 \
  --oversampling 4 --iterations 3 --epochs 250 \
  --allstar-niters 3 --apcorr-target total --log-file run.log
```

### Synthetic Benchmark Suites
```bash
neural-daophot --synthetic --diagnostics
neural-daophot --rms-sensitivity
neural-daophot --channel-ablation
neural-daophot --spatial-generalization
neural-daophot --crowding-benchmark
```

## Output Files & CSV Schemas

For an input path `<base>.fits` (where `<base>` safely preserves dots in parent directories):

- **`<base>_find_photometry.csv`**: `id, xcenter, ycenter, peak, fwhm, sharpness, roundness, ellipticity`
- **`<base>_aperture_photometry.csv`**: `xcenter, ycenter, aperture_sum, aperture_sum_bkgsub, bkg_sum, mag_inst, mag_err, snr` (plus `mag_apcorr, mag_apcorr_err` when aperture correction runs)
- **`<base>_pick_psf_stars.csv`**: `id, xcenter, ycenter, mag_inst, mag_err, snr, aperture_sum_bkgsub, fwhm, ellipticity, sharpness, roundness`
- **`<base>_psf_photometry.csv`**: `xcenter, ycenter, mag_inst, mag_err, chi_squared, sharpness, snr`
- **`<base>_allstar_photometry.csv`**: `xcenter, ycenter, mag_inst, mag_err, msky, niter, chi, sharpness, snr` (plus `mag_apcorr, mag_apcorr_err` when aperture correction runs)
- **`<base>_curve_of_growth.csv`**: `radius_fwhm_mult, radius_px, median_delta_mag, mad_delta_mag, n_stars, is_reference, is_plateau`
- **Artifacts & Plots**: `<base>_neural_epsf.npy`, `<base>_epsf_variance.npy`, `<base>_neural_epsf_model.pt`, `<base>_allstar_residual.fits`, `<base>_run_metadata.json`, and publication PNGs for every stage.

## Scientific Design Invariants

- **Exact Oversampled Grid**: Always `(stamp_size * oversampling, stamp_size * oversampling)` with no odd-size cropping so fine cells divide cleanly into detector pixels.
- **Fourier Phase Shifting**: Subpixel shifts use exact 2-D DFT phase ramps (`fourier_shift_2d`) to avoid spline kernel broadening.
- **Matched Validation Selection**: Tracks the exact `(best_base_psf, best_model)` pair across outer refinement iterations.
- **Pixel-Integrated Photutils Bridge**: Converts the pre-pixel oversampled PSF into an ePSF via zero-padded Fourier boxcar integration before building `GriddedPSFModel` / `ImagePSF`, ensuring zero systematic flux bias.

## License

MIT License — see [LICENSE](LICENSE).
