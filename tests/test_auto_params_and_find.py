"""Tests for automated image characterization and Task 1 (FIND / daofind)."""

from __future__ import annotations

import json
import os
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from scipy.optimize import linear_sum_assignment

from neural_daophot.auto_params import (
    _background2d_interp_kwargs,
    characterize_image,
    estimate_smooth_background_2d,
)
from neural_daophot.cli import main as cli_main
from neural_daophot.config import AutoParamsConfig, FindConfig
from neural_daophot.find import FIND_CSV_COLUMNS, run_find
from neural_daophot.io_utils import (
    derive_output_base,
    load_fits_image,
    parse_detector_header_params,
    save_residual_fits,
)


def _make_synthetic_frame(
    shape=(160, 160),
    fwhm=3.2,
    sky=120.0,
    noise_std=4.0,
    gain=1.8,
    readnoise=3.5,
    seed=123,
):
    rng = np.random.default_rng(seed)
    ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    sigma_psf = fwhm / 2.354820045
    image = rng.normal(sky, noise_std, size=shape)

    positions = [
        (30.4, 35.7, 15000.0),
        (80.2, 42.1, 25000.0),
        (120.6, 55.3, 18000.0),
        (45.8, 110.2, 22000.0),
        (95.1, 125.9, 30000.0),
        (130.3, 118.4, 12000.0),
    ]
    for xc, yc, flux in positions:
        psf = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        psf /= psf.sum()
        image += flux * psf

    header = fits.Header()
    header["GAIN"] = gain
    header["READNOIS"] = readnoise
    return image.astype(np.float32), header, positions


def test_auto_characterization_and_cube_squeeze(tmp_path):
    image, header, _ = _make_synthetic_frame(
        fwhm=3.2, sky=120.0, noise_std=4.0, gain=1.8, readnoise=3.5
    )
    cube = image[np.newaxis, :, :]  # 3-D cube (1, ny, nx)
    fits_path = tmp_path / "obs.v1" / "cube_field.fits"
    fits_path.parent.mkdir(parents=True)
    fits.writeto(fits_path, cube, header, overwrite=True)

    loaded, hdr, primary_hdr = load_fits_image(fits_path)
    assert loaded.ndim == 2
    assert loaded.shape == image.shape

    params = characterize_image(
        loaded,
        header=hdr,
        primary_header=primary_hdr,
        config=AutoParamsConfig(saturation=65000.0),
    )
    assert abs(params.fwhm - 3.2) < 0.35
    assert abs(params.sky - 120.0) < 1.5
    assert abs(params.sigma - 4.0) < 0.8
    assert np.isclose(params.datamin, params.sky - 3.0 * params.sigma)
    assert np.isclose(params.datamax, 0.9 * 65000.0)
    assert np.isclose(params.gain, 1.8)
    assert np.isclose(params.readnoise, 3.5)


def test_multiplane_cube_rejection_and_invalid_header_params(tmp_path):
    image, _, _ = _make_synthetic_frame()
    cube = np.stack([image, image + 10.0], axis=0)  # (2, ny, nx) non-singleton cube
    cube_path = tmp_path / "multi_plane.fits"
    fits.writeto(cube_path, cube, overwrite=True)

    with pytest.raises(ValueError, match="non-singleton axes"):
        load_fits_image(cube_path)

    plane1, _, _ = load_fits_image(cube_path, cube_index=1)
    assert plane1.shape == image.shape
    assert np.allclose(plane1, image + 10.0)

    hdr = fits.Header()
    hdr["GAIN"] = 0.0
    hdr["EGAIN"] = 2.4
    hdr["READNOIS"] = -1.0
    prim = fits.Header()
    prim["RDNOISE"] = 4.1
    gain, rn, sources = parse_detector_header_params(header=hdr, primary_header=prim)
    assert np.isclose(gain, 2.4)
    assert np.isclose(rn, 4.1)
    assert sources["gain"] == "header:EGAIN"
    assert sources["readnoise"] == "header:RDNOISE"

    # Resolved datamin >= datamax must raise even if only datamin was overridden
    with pytest.raises(ValueError, match="datamin .* < datamax"):
        characterize_image(
            image,
            header=hdr,
            config=AutoParamsConfig(datamin_override=60000.0, saturation=65000.0),
        )

    # Empty primary + unsupported cube before valid 2-D HDU falls forward to 2-D SCI image
    mef_path = tmp_path / "mef_skip_cube.fits"
    sci_distinct = image + 42.0
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(data=cube),
            fits.ImageHDU(data=sci_distinct, name="SCI"),
        ]
    ).writeto(mef_path, overwrite=True)
    sci_img, sci_hdr, _ = load_fits_image(mef_path)
    assert sci_img.shape == image.shape
    assert sci_hdr.get("EXTNAME") == "SCI"
    assert np.allclose(sci_img, sci_distinct)

    # Verify squeezed (64, 128, 1) cube with Stokes on FITS axis 1 keeps RA/DEC WCS axes
    stokes_hdr = fits.Header()
    stokes_hdr["NAXIS"] = 3
    stokes_hdr["NAXIS1"] = 1
    stokes_hdr["NAXIS2"] = 128
    stokes_hdr["NAXIS3"] = 64
    stokes_hdr["CTYPE1"] = "STOKES"
    stokes_hdr["CTYPE2"] = "RA---TAN"
    stokes_hdr["CTYPE3"] = "DEC--TAN"
    stokes_hdr["CRPIX1"] = 1.0
    stokes_hdr["CRPIX2"] = 64.0
    stokes_hdr["CRPIX3"] = 32.0
    stokes_hdr["CRVAL2"] = 180.0
    stokes_hdr["CRVAL3"] = -20.0
    stokes_hdr["CDELT2"] = -0.0001
    stokes_hdr["CDELT3"] = 0.0001
    stokes_path = tmp_path / "stokes_wcs.fits"
    fits.writeto(
        stokes_path,
        np.zeros((64, 128, 1), dtype=np.float32),
        stokes_hdr,
        overwrite=True,
    )
    sq_data, sq_hdr, _ = load_fits_image(stokes_path)
    assert sq_data.shape == (64, 128)
    assert sq_hdr.get("CTYPE1") == "RA---TAN"
    assert sq_hdr.get("CTYPE2") == "DEC--TAN"
    expected_world = WCS(stokes_hdr).sub([2, 3]).pixel_to_world([10.0, 80.0], [15.0, 50.0])
    actual_world = WCS(sq_hdr).pixel_to_world([10.0, 80.0], [15.0, 50.0])
    assert np.all(actual_world.separation(expected_world) < 1e-6 * u.arcsec)

    # Explicit empty hdu_index must raise instead of falling through silently
    with pytest.raises(ValueError, match="Requested HDU 0 has no image data"):
        load_fits_image(mef_path, hdu_index=0)

    # BinTableHDU must be rejected cleanly before array conversion
    tbl_hdu = fits.BinTableHDU(Table({"x": [1.0, 2.0]}))
    tbl_fits = tmp_path / "bintable.fits"
    fits.HDUList([fits.PrimaryHDU(), tbl_hdu]).writeto(tbl_fits, overwrite=True)
    with pytest.raises(ValueError, match="not an image HDU"):
        load_fits_image(tbl_fits, hdu_index=1)

    # Coupled 3-D WCS (PC1_3 != 0) + (2, 1, 64, 128) singleton-wrapped cube_index=1
    coupled_hdr = fits.Header(
        {
            "NAXIS": 3,
            "NAXIS1": 128,
            "NAXIS2": 64,
            "NAXIS3": 2,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "FREQ",
            "CRPIX1": 64.0,
            "CRPIX2": 32.0,
            "CRPIX3": 1.0,
            "CRVAL1": 180.0,
            "CRVAL2": -20.0,
            "CRVAL3": 1e9,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1e6,
            "PC1_3": 0.01,
            "PC2_3": -0.02,
            "PC3_1": 0.05,
        }
    )
    coupled_path = tmp_path / "coupled_cube.fits"
    fits.writeto(
        coupled_path, np.zeros((2, 64, 128), dtype=np.float32), coupled_hdr, overwrite=True
    )
    c_img, c_hdr, _ = load_fits_image(coupled_path, cube_index=1)
    assert c_img.shape == (64, 128)
    sliced_world = (
        WCS(coupled_hdr)
        .slice((1, slice(None), slice(None)))
        .pixel_to_world([10.0, 80.0], [15.0, 50.0])
    )
    expected_c = sliced_world[0] if isinstance(sliced_world, list) else sliced_world
    actual_c = WCS(c_hdr).pixel_to_world([10.0, 80.0], [15.0, 50.0])
    assert np.all(actual_c.separation(expected_c) < 1e-6 * u.arcsec)

    wrap_path = tmp_path / "wrapped_cube.fits"
    wrap_data = np.zeros((2, 1, 64, 128), dtype=np.float32)
    wrap_data[1, 0] = 7.0
    fits.writeto(wrap_path, wrap_data, overwrite=True)
    w_img, _, _ = load_fits_image(wrap_path, cube_index=1)
    assert w_img.shape == (64, 128) and np.allclose(w_img, 7.0)

    # Length-1 spatial axis in (1, 1, 128) is preserved as 2-D (1, 128) instead of collapsing
    strip_path = tmp_path / "strip_cube.fits"
    fits.writeto(strip_path, np.ones((1, 1, 128), dtype=np.float32), overwrite=True)
    strip_img, _, _ = load_fits_image(strip_path)
    assert strip_img.shape == (1, 128)

    # Nonzero cube_index=4 skips a 2-D preview HDU and reaches the 3-D cube
    mef_cube = tmp_path / "mef_preview_then_cube.fits"
    cube5 = np.stack([image + float(k) for k in range(6)], axis=0)
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(data=image), fits.ImageHDU(data=cube5, name="SCI")]
    ).writeto(mef_cube, overwrite=True)
    loaded4, _, _ = load_fits_image(mef_cube, cube_index=4)
    assert np.allclose(loaded4, image + 4.0)

    # Celestial SIP distortion preserved when squeezing a singleton axis
    sip_hdr = fits.Header(
        {
            "NAXIS": 3,
            "NAXIS1": 128,
            "NAXIS2": 64,
            "NAXIS3": 1,
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "CTYPE3": "STOKES",
            "CRPIX1": 64.0,
            "CRPIX2": 32.0,
            "CRPIX3": 1.0,
            "CRVAL1": 180.0,
            "CRVAL2": -20.0,
            "CRVAL3": 1.0,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1.0,
            "A_ORDER": 2,
            "A_2_0": 1e-6,
            "B_ORDER": 2,
            "B_0_2": 1e-6,
        }
    )
    sip_path = tmp_path / "sip_cube.fits"
    fits.writeto(sip_path, np.zeros((1, 64, 128), dtype=np.float32), sip_hdr, overwrite=True)
    _, sip_out_hdr, _ = load_fits_image(sip_path)
    assert WCS(sip_out_hdr).sip is not None
    expected_sip = WCS(sip_hdr, naxis=[1, 2]).pixel_to_world([10.0, 80.0], [15.0, 50.0])
    actual_sip = WCS(sip_out_hdr).pixel_to_world([10.0, 80.0], [15.0, 50.0])
    assert np.all(actual_sip.separation(expected_sip) < 1e-6 * u.arcsec)

    # Unrecognized file suffixes (.v1/.v2) stay in derive_output_base prefix
    assert derive_output_base("/tmp/frame.v1") == "/tmp/frame.v1"
    assert derive_output_base("/tmp/frame.v1.fits.gz") == "/tmp/frame.v1"

    # Linear WCS without CTYPE/CRPIX + alternate WCS 'A' preserved across cube squeeze
    lin_alt_hdr = fits.Header(
        {
            "NAXIS": 3,
            "NAXIS1": 1,
            "NAXIS2": 128,
            "NAXIS3": 64,
            "CRVAL1": 0.0,
            "CRVAL2": 100.0,
            "CRVAL3": 200.0,
            "CDELT1": 1.0,
            "CDELT2": 2.0,
            "CDELT3": 3.0,
            "CTYPE1A": "STOKES",
            "CTYPE2A": "LINEAR",
            "CTYPE3A": "PIXEL",
            "CRPIX1A": 1.0,
            "CRPIX2A": 1.0,
            "CRPIX3A": 1.0,
            "CRVAL1A": 1.0,
            "CRVAL2A": 10.0,
            "CRVAL3A": 20.0,
            "CDELT1A": 1.0,
            "CDELT2A": 2.0,
            "CDELT3A": 3.0,
        }
    )
    lin_alt_path = tmp_path / "lin_alt_cube.fits"
    fits.writeto(
        lin_alt_path, np.zeros((64, 128, 1), dtype=np.float32), lin_alt_hdr, overwrite=True
    )
    _, lin_out_hdr, _ = load_fits_image(lin_alt_path)
    assert np.isclose(lin_out_hdr["CRVAL1"], 100.0)
    assert np.isclose(lin_out_hdr["CDELT1"], 2.0)
    assert lin_out_hdr.get("CTYPE1A") == "LINEAR" and lin_out_hdr.get("CTYPE2A") == "PIXEL"
    assert lin_out_hdr.get("WCSAXESA") == 2 and "CRVAL3A" not in lin_out_hdr


def test_find_csv_schema_saturation_filter_and_stop_after(tmp_path):
    image, header, positions = _make_synthetic_frame(fwhm=3.0, sky=100.0, noise_std=3.0)
    # Inject a saturated artifact that FIND must reject
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    image += 80000.0 * np.exp(-((xx - 65.0) ** 2 + (yy - 80.0) ** 2) / (2.0 * 1.3**2))

    fits_path = tmp_path / "dot.dir" / "find_test.fits"
    fits_path.parent.mkdir(parents=True)
    fits.writeto(fits_path, image, header, overwrite=True)

    rc = cli_main(
        [
            str(fits_path),
            "--stop-after",
            "find",
            "--saturation",
            "65000",
            "--threshold-sigma",
            "6.0",
        ]
    )
    assert rc == 0

    find_csv = tmp_path / "dot.dir" / "find_test_find_photometry.csv"
    orig_png = tmp_path / "dot.dir" / "find_test_original_image.png"
    find_png = tmp_path / "dot.dir" / "find_test_find_sources.png"
    meta_json = tmp_path / "dot.dir" / "find_test_run_metadata.json"

    assert find_csv.is_file()
    assert orig_png.is_file()
    assert find_png.is_file()
    assert meta_json.is_file()
    assert not (tmp_path / "dot.dir" / "find_test_aperture_photometry.csv").exists()

    tab = Table.read(find_csv, format="csv")
    assert tab.colnames == FIND_CSV_COLUMNS
    assert len(tab) == len(positions)
    # Verify 1-to-1 coordinate recovery against ground-truth positions
    truth_xy = np.array([(p[0], p[1]) for p in positions], dtype=float)
    det_xy = np.column_stack([tab["xcenter"], tab["ycenter"]])
    cost = np.hypot(
        truth_xy[:, None, 0] - det_xy[None, :, 0],
        truth_xy[:, None, 1] - det_xy[None, :, 1],
    )
    row_ind, col_ind = linear_sum_assignment(cost)
    assert np.max(cost[row_ind, col_ind]) < 0.35
    # Ensure saturated star at (65, 80) was excluded
    dists_sat = np.hypot(tab["xcenter"] - 65.0, tab["ycenter"] - 80.0)
    assert np.all(dists_sat > 5.0)
    assert np.all(tab["peak"] < 0.9 * 65000.0)

    # Reject --log-file pointing to the input FITS file (including via hard link) without mutation
    raw_bytes = fits_path.read_bytes()
    with pytest.raises(SystemExit) as exc_direct:
        cli_main([str(fits_path), "--stop-after", "find", "--log-file", str(fits_path)])
    assert exc_direct.value.code != 0
    assert fits_path.read_bytes() == raw_bytes

    hard_link = tmp_path / "dot.dir" / "log_alias.dat"
    os.link(fits_path, hard_link)
    with pytest.raises(SystemExit) as exc_link:
        cli_main([str(fits_path), "--stop-after", "find", "--log-file", str(hard_link)])
    assert exc_link.value.code != 0
    assert fits_path.read_bytes() == raw_bytes

    # Reject --log-file aliasing an output metadata artifact
    with pytest.raises(SystemExit) as exc_out:
        cli_main([str(fits_path), "--stop-after", "find", "--log-file", str(meta_json)])
    assert exc_out.value.code != 0

    # Benchmark outputs aren't reserved in FITS find mode; benchmark mode reserves seed metadata
    assert (
        cli_main(
            [
                str(fits_path),
                "--stop-after",
                "find",
                "--log-file",
                str(tmp_path / "synthetic_photometry_results.csv"),
            ]
        )
        == 0
    )
    with pytest.raises(SystemExit) as exc_bench_meta:
        cli_main(
            [
                "--synthetic",
                "--seed",
                "42",
                "--n-seeds",
                "1",
                "--results",
                str(tmp_path / "run.csv"),
                "--log-file",
                str(tmp_path / "run_metadata.json"),
            ]
        )
    assert exc_bench_meta.value.code != 0

    # Inferred .png suffix on --diagnostic is also reserved against --log-file
    with pytest.raises(SystemExit) as exc_diag_ext:
        cli_main(
            [
                "--synthetic",
                "--n-seeds",
                "1",
                "--diagnostics",
                "--diagnostic",
                str(tmp_path / "report"),
                "--results",
                str(tmp_path / "run_ext.csv"),
                "--log-file",
                str(tmp_path / "report.png"),
            ]
        )
    assert exc_diag_ext.value.code != 0

    # DAO mode leaves unmeasurable ellipticity as NaN rather than converting roundness1
    dao_img = np.zeros((35, 35), dtype=float)
    dao_img[17, 17] = 100.0
    dao_img[16, 17] = dao_img[18, 17] = 60.0
    dao_img[17, 16] = dao_img[17, 18] = 50.0
    dao_ap = characterize_image(image, header=header)
    dao_ap.sky = 200.0
    dao_ap.sigma = 2.0
    dao_ap.datamin = -50.0
    dao_ap.datamax = 1000.0
    dao_ap.detection_threshold = 20.0
    dao_res = run_find(dao_img, auto_params=dao_ap, config=FindConfig(finder_type="dao"))
    assert len(dao_res) >= 1 and np.all(np.isnan(dao_res["ellipticity"]))

    # save_residual_fits drops dangling LOOKUP distortion cards so WCS opens cleanly
    lookup_hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 20,
            "NAXIS2": 20,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRPIX1": 10.0,
            "CRPIX2": 10.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CD1_1": -1e-4,
            "CD2_2": 1e-4,
            "CPDIS1": "LOOKUP",
            "DP1.EXTVER": 1,
            "DP1.NAXES": 2,
            "DP1.AXIS.1": 1,
            "DP1.AXIS.2": 2,
        }
    )
    resid_out = tmp_path / "lookup_resid.fits"
    save_residual_fits(resid_out, np.zeros((20, 20), dtype=np.float32), header=lookup_hdr)
    with fits.open(resid_out) as hdul:
        parsed = WCS(hdul[0].header, hdul)
        assert list(parsed.wcs.ctype) == ["RA---TAN", "DEC--TAN"]

    # save_residual_fits drops -TAB WCS cards cleanly when writing single-HDU residual FITS
    tab_hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 20,
            "NAXIS2": 20,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAB",
            "CRPIX1": 10.0,
            "CRPIX2": 10.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "PS2_0": "WCS-TAB",
        }
    )
    tab_out = tmp_path / "tab_resid.fits"
    save_residual_fits(tab_out, np.zeros((20, 20), dtype=np.float32), header=tab_hdr)
    with fits.open(tab_out) as hdul:
        assert WCS(hdul[0].header, hdul).pixel_n_dim == 2

    # 1-D primary HDU automatically falls back to valid 2-D science extension
    mef_1d_path = tmp_path / "mef_1d_primary.fits"
    fits.HDUList(
        [fits.PrimaryHDU(data=np.arange(10, dtype=np.float32)), fits.ImageHDU(data=image)]
    ).writeto(mef_1d_path, overwrite=True)
    loaded_sci, _, _ = load_fits_image(mef_1d_path)
    assert loaded_sci.shape == image.shape

    # Zero spatial extent (single positive pixel) in DAO mode leaves ellipticity NaN
    from neural_daophot.find import _moment_ellipticity

    single_px = np.zeros((15, 15), dtype=float)
    single_px[7, 7] = 500.0
    assert np.isnan(_moment_ellipticity(single_px, sky=0.0, xs=[7.0], ys=[7.0], fwhm=3.0)[0])

    # Literal filename containing Matplotlib MathText tokens renders without crash
    math_fits = tmp_path / "visit_$x^$.fits"
    fits.writeto(math_fits, image.astype(np.float32), header, overwrite=True)
    assert cli_main([str(math_fits), "--stop-after", "find", "--quiet"]) == 0

    # run_pipeline rejects planned outputs aliasing input FITS OR each other before writes
    from neural_daophot.cli import run_pipeline
    from neural_daophot.config import PipelineConfig

    alias_target = tmp_path / "alias_src.fits"
    fits.writeto(alias_target, image.astype(np.float32), header, overwrite=True)
    alias_bytes = alias_target.read_bytes()
    (tmp_path / "alias_src_run_metadata.json").symlink_to(alias_target)
    with pytest.raises(ValueError, match="alias"):
        run_pipeline(str(alias_target), PipelineConfig(stop_after="find"))
    assert alias_target.read_bytes() == alias_bytes

    inter_src = tmp_path / "inter_src.fits"
    fits.writeto(inter_src, image.astype(np.float32), header, overwrite=True)
    (tmp_path / "inter_src_find_sources.png").symlink_to(tmp_path / "inter_src_original_image.png")
    with pytest.raises(ValueError, match="alias each other"):
        run_pipeline(str(inter_src), PipelineConfig(stop_after="find"))
    assert not (tmp_path / "inter_src_find_photometry.csv").exists()

    # derive_output_base keeps nonempty prefix when filename equals suffix
    assert derive_output_base(tmp_path / ".fits") == str(tmp_path / ".fits")

    # Tile-compressed CompImageHDU cube extracts plane via .section; duplicate LOOKUP keeps WCS
    comp_cube = np.stack([np.round(image).astype(np.int32) + k for k in range(4)], axis=0)
    comp_path = tmp_path / "comp_cube.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data=comp_cube)]).writeto(
        comp_path, overwrite=True
    )
    comp_plane, _, _ = load_fits_image(comp_path, cube_index=2)
    assert np.allclose(comp_plane, comp_cube[2], atol=1e-6)

    dup_hdr = fits.Header(
        {
            "NAXIS": 3,
            "NAXIS1": 64,
            "NAXIS2": 64,
            "NAXIS3": 1,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "STOKES",
            "CRPIX1": 32.0,
            "CRPIX2": 32.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
        }
    )
    dup_hdr.append(("CPDIS1", "LOOKUP"))
    dup_hdr.append(("CPDIS1", "LOOKUP"))
    dup_path = tmp_path / "dup_lookup.fits"
    fits.writeto(dup_path, np.zeros((1, 64, 64), dtype=np.float32), dup_hdr, overwrite=True)
    _, clean_dup_hdr, _ = load_fits_image(dup_path)
    assert WCS(clean_dup_hdr).wcs.ctype[0] == "RA---TAN"

    # --quiet limits console verbosity only while --log-file still captures INFO records
    q_fits = tmp_path / "quiet_log.fits"
    q_log = tmp_path / "quiet_run.log"
    fits.writeto(q_fits, image.astype(np.float32), header, overwrite=True)
    assert cli_main([str(q_fits), "--stop-after", "find", "--quiet", "--log-file", str(q_log)]) == 0
    assert "INFO" in q_log.read_text(encoding="utf-8")

    # calculate_ellipticity prefers 2-D moment elongation over equal marginal x_stddev/y_stddev
    from neural_daophot.find import calculate_ellipticity

    yy_d, xx_d = np.mgrid[:21, :21]
    xr = (xx_d - 10.0) * np.cos(np.pi / 4) + (yy_d - 10.0) * np.sin(np.pi / 4)
    yr = -(xx_d - 10.0) * np.sin(np.pi / 4) + (yy_d - 10.0) * np.cos(np.pi / 4)
    diag_star = 1000.0 * np.exp(-0.5 * ((xr / 3.0) ** 2 + (yr / 1.0) ** 2))
    diag_tbl = Table({"xcenter": [10.0], "ycenter": [10.0], "x_stddev": [2.2], "y_stddev": [2.2]})
    assert calculate_ellipticity(diag_tbl, data=diag_star, sky=0.0, fwhm=3.0)[0] > 0.3

    # measure_cutout_fwhm stays anchored on the target rather than jumping to a brighter corner star
    from neural_daophot.auto_params import measure_cutout_fwhm

    yy_m, xx_m = np.mgrid[:15, :15]
    alpha_t = 3.0 / (2.0 * np.sqrt(2.0 ** (1.0 / 3.0) - 1.0))
    target_star = 500.0 * (1.0 + ((xx_m - 7.0) ** 2 + (yy_m - 7.0) ** 2) / alpha_t**2) ** (-3.0)
    corner_comp = 1800.0 * (1.0 + ((xx_m - 12.0) ** 2 + (yy_m - 12.0) ** 2) / 0.8**2) ** (-3.0)
    fwhm_fit = measure_cutout_fwhm(10.0 + target_star + corner_comp, initial_fwhm=3.0)
    assert fwhm_fit is not None and abs(fwhm_fit - 3.0) < 0.8

    # Dropped degenerate 3rd WCS axis strips stale CNAME3 alongside CTYPE3/CRPIX3
    hdr_3d = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 32,
            "NAXIS2": 32,
            "WCSAXES": 3,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "FREQ",
            "CNAME1": "RA",
            "CNAME2": "Dec",
            "CNAME3": "Spectral",
            "CRPIX1": 16.0,
            "CRPIX2": 16.0,
            "CRPIX3": 1.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CRVAL3": 1.4e9,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1e6,
        }
    )
    wcs3_path = tmp_path / "cname3_cube.fits"
    fits.writeto(wcs3_path, np.zeros((1, 32, 32), dtype=np.float32), hdr_3d, overwrite=True)
    _, clean_3d_hdr, _ = load_fits_image(wcs3_path)
    assert "CNAME3" not in clean_3d_hdr and WCS(clean_3d_hdr).wcs.naxis == 2

    # 3-D TAN-SIP cube with PC3_1 coupling (sky independent of axis 3) preserves full SIP WCS
    sip_3d_hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 64,
            "NAXIS2": 64,
            "WCSAXES": 3,
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "CTYPE3": "FREQ",
            "CRPIX1": 32.0,
            "CRPIX2": 32.0,
            "CRPIX3": 1.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CRVAL3": 1.4e9,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1e6,
            "PC1_1": 1.0,
            "PC2_2": 1.0,
            "PC3_1": 0.05,
            "PC3_3": 1.0,
            "A_ORDER": 2,
            "A_2_0": 1.5e-5,
            "B_ORDER": 2,
            "B_0_2": -1.2e-5,
        }
    )
    sip3d_path = tmp_path / "tansip_pc31_cube.fits"
    fits.writeto(sip3d_path, np.zeros((1, 64, 64), dtype=np.float32), sip_3d_hdr, overwrite=True)
    _, clean_sip3d_hdr, _ = load_fits_image(sip3d_path)
    out_sip_wcs = WCS(clean_sip3d_hdr)
    assert out_sip_wcs.wcs.ctype[0] == "RA---TAN-SIP"
    assert out_sip_wcs.sip is not None and np.isclose(clean_sip3d_hdr["A_2_0"], 1.5e-5)

    # Coupling INTO a retained sky world axis (PC1_3 != 0) compensates CRPIX on sliced plane
    sky_coupled_hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 64,
            "NAXIS2": 64,
            "WCSAXES": 3,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "FREQ",
            "CRPIX1": 32.0,
            "CRPIX2": 32.0,
            "CRPIX3": 1.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CRVAL3": 1.4e9,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1e6,
            "PC1_1": 1.0,
            "PC1_3": 0.25,
            "PC2_2": 1.0,
            "PC3_3": 1.0,
        }
    )
    coupled_path = tmp_path / "pc13_cube.fits"
    fits.writeto(
        coupled_path, np.zeros((4, 64, 64), dtype=np.float32), sky_coupled_hdr, overwrite=True
    )
    _, clean_coupled_hdr, _ = load_fits_image(coupled_path, cube_index=2)
    # Pixel (32 - 0.25*(3-1)) = 31.5 maps to CRVAL in plane 2 (1-based z=3)
    ra_plane2, dec_plane2 = WCS(clean_coupled_hdr).pixel_to_world_values(30.5, 31.0)
    assert np.isclose(ra_plane2, 150.0, rtol=0.0, atol=1e-6) and np.isclose(
        dec_plane2, 2.0, rtol=0.0, atol=1e-6
    )

    # 3-D TAN-SIP with PC1_3=0.25 preserves SIP distortion and matches exact forward transform
    sip_coupled_hdr = sky_coupled_hdr.copy()
    sip_coupled_hdr["CTYPE1"] = "RA---TAN-SIP"
    sip_coupled_hdr["CTYPE2"] = "DEC--TAN-SIP"
    sip_coupled_hdr["A_ORDER"] = 2
    sip_coupled_hdr["A_2_0"] = 1.5e-5
    sip_coupled_hdr["B_ORDER"] = 2
    sip_coupled_hdr["B_0_2"] = -1.2e-5
    sip_coupled_path = tmp_path / "tansip_pc13_cube.fits"
    fits.writeto(
        sip_coupled_path, np.zeros((2, 64, 64), dtype=np.float32), sip_coupled_hdr, overwrite=True
    )
    _, clean_sip_coupled_hdr, _ = load_fits_image(sip_coupled_path, cube_index=1)
    sip_out_wcs = WCS(clean_sip_coupled_hdr)
    assert sip_out_wcs.wcs.ctype[0] == "RA---TAN-SIP" and sip_out_wcs.sip is not None
    ra_s, dec_s = sip_out_wcs.pixel_to_world_values(15.0, 20.0)
    # Linear core reference with PC1_3=0.25 shift at cube_index=1 (z=2 -> d_fixed=1, shift=0.25)
    core_ref = WCS(
        fits.Header(
            {
                "NAXIS": 2,
                "NAXIS1": 64,
                "NAXIS2": 64,
                "CTYPE1": "RA---TAN",
                "CTYPE2": "DEC--TAN",
                "CRPIX1": 32.0,
                "CRPIX2": 32.0,
                "CRVAL1": 150.0,
                "CRVAL2": 2.0,
                "CDELT1": -1e-4,
                "CDELT2": 1e-4,
                "PC1_1": 1.0,
                "PC2_2": 1.0,
            }
        )
    )
    u0, v0 = (15.0 + 1.0) - 32.0, (20.0 + 1.0) - 32.0
    ra_ref, dec_ref = core_ref.pixel_to_world_values(
        31.0 + u0 + 1.5e-5 * u0**2 + 0.25, 31.0 + v0 - 1.2e-5 * v0**2
    )
    assert np.isclose(ra_s, ra_ref, rtol=0.0, atol=1e-9)
    assert np.isclose(dec_s, dec_ref, rtol=0.0, atol=1e-9)

    # Primary TAN-SIP shift is preserved even when a separable alternate WCS also has SIP
    sip_alt_hdr = sip_coupled_hdr.copy()
    sip_alt_hdr["CTYPE1A"] = "RA---TAN"
    sip_alt_hdr["CTYPE2A"] = "DEC--TAN"
    sip_alt_hdr["CTYPE3A"] = "FREQ"
    sip_alt_hdr["CRPIX1A"] = 32.0
    sip_alt_hdr["CRPIX2A"] = 32.0
    sip_alt_hdr["CRPIX3A"] = 1.0
    sip_alt_hdr["CRVAL1A"] = 140.0
    sip_alt_hdr["CRVAL2A"] = 1.0
    sip_alt_hdr["CRVAL3A"] = 1.0e9
    sip_alt_hdr["CDELT1A"] = -1e-4
    sip_alt_hdr["CDELT2A"] = 1e-4
    sip_alt_hdr["CDELT3A"] = 1e6
    sip_alt_path = tmp_path / "tansip_alt.fits"
    fits.writeto(sip_alt_path, np.zeros((2, 64, 64), dtype=np.float32), sip_alt_hdr, overwrite=True)
    _, clean_alt_hdr, _ = load_fits_image(sip_alt_path, cube_index=1)
    ra_s_alt, dec_s_alt = WCS(clean_alt_hdr).pixel_to_world_values(15.0, 20.0)
    assert np.isclose(ra_s_alt, ra_s, rtol=0.0, atol=1e-9)
    assert np.isclose(dec_s_alt, dec_s, rtol=0.0, atol=1e-9)

    # Dropped -TAB 3rd axis preserves celestial WCS on surviving 2-D plane
    tab_cube_hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 32,
            "NAXIS2": 32,
            "WCSAXES": 3,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CTYPE3": "WAVE-TAB",
            "CUNIT3": "m",
            "PS3_0": "WCS-TAB",
            "CRPIX1": 16.0,
            "CRPIX2": 16.0,
            "CRPIX3": 1.0,
            "CRVAL1": 150.0,
            "CRVAL2": 2.0,
            "CRVAL3": 0.0,
            "CDELT1": -1e-4,
            "CDELT2": 1e-4,
            "CDELT3": 1.0,
        }
    )
    tab_cube_path = tmp_path / "wave_tab_cube.fits"
    fits.writeto(
        tab_cube_path, np.zeros((2, 32, 32), dtype=np.float32), tab_cube_hdr, overwrite=True
    )
    _, clean_tab_hdr, _ = load_fits_image(tab_cube_path, cube_index=0)
    tab_sky_wcs = WCS(clean_tab_hdr)
    assert tab_sky_wcs.wcs.ctype[0] == "RA---TAN"
    assert np.allclose(
        tab_sky_wcs.pixel_to_world_values(15.0, 15.0), (150.0, 2.0), rtol=0.0, atol=1e-8
    )

    # create_source_mask centers on floating centroid rather than truncating integer coordinates
    from neural_daophot.auto_params import create_source_mask

    m_src = create_source_mask(
        np.zeros((25, 25), dtype=float),
        Table({"xcenter": [10.8], "ycenter": [10.0]}),
        fwhm=2.0,
        radius_mult=2.0,
        dilation_iters=0,
    )
    assert bool(m_src[11, 14]) is True

    # save_residual_fits strips stale CHECKSUM/DATASUM from preserved input headers
    ck_hdr = header.copy()
    ck_hdr["CHECKSUM"] = "0000000000000000"
    ck_hdr["DATASUM"] = "123456"
    res_ck_path = tmp_path / "resid_nock.fits"
    save_residual_fits(res_ck_path, np.zeros((16, 16), dtype=np.float32), header=ck_hdr)
    with fits.open(res_ck_path) as hdul:
        assert "CHECKSUM" not in hdul[0].header and "DATASUM" not in hdul[0].header

    # DAO retry on initial detection forwards configured sharpness and roundness limits
    from neural_daophot import auto_params as ap_mod

    finder_calls: list[dict[str, object]] = []
    orig_bsf = ap_mod.build_star_finder

    def _spy_bsf(finder_type, fwhm, threshold, sharplo=0.2, sharphi=1.0, roundlo=-1.0, roundhi=1.0):
        finder_calls.append(
            {
                "finder_type": finder_type,
                "sharplo": sharplo,
                "sharphi": sharphi,
                "roundlo": roundlo,
                "roundhi": roundhi,
            }
        )
        return orig_bsf(
            finder_type,
            fwhm=fwhm,
            threshold=threshold,
            sharplo=sharplo,
            sharphi=sharphi,
            roundlo=roundlo,
            roundhi=roundhi,
        )

    ap_mod.build_star_finder = _spy_bsf
    try:
        characterize_image(
            np.full((32, 32), 100.0, dtype=float)
            + np.random.default_rng(11).normal(0.0, 1.0, size=(32, 32)),
            config=AutoParamsConfig(
                initial_threshold_sigma=100.0,
                finder_sharplo=0.35,
                finder_sharphi=0.85,
                finder_roundlo=-0.4,
                finder_roundhi=0.4,
            ),
        )
    finally:
        ap_mod.build_star_finder = orig_bsf
    assert len(finder_calls) >= 2
    assert finder_calls[1] == {
        "finder_type": "dao",
        "sharplo": 0.35,
        "sharphi": 0.85,
        "roundlo": -0.4,
        "roundhi": 0.4,
    }


def test_build_star_finder_photutils_2x_and_3x_adapters():
    from neural_daophot.auto_params import build_star_finder

    captured: dict[str, object] = {}

    class _MockFinder2x:
        def __init__(
            self,
            threshold,
            fwhm,
            sharplo=0.5,
            sharphi=2.0,
            roundlo=0.0,
            roundhi=0.2,
            minsep_fwhm=2.5,
            peakmax=None,
            brightest=None,
        ):
            captured["2x"] = {
                "threshold": threshold,
                "fwhm": fwhm,
                "sharplo": sharplo,
                "sharphi": sharphi,
                "roundlo": roundlo,
                "roundhi": roundhi,
                "minsep_fwhm": minsep_fwhm,
                "peakmax": peakmax,
                "brightest": brightest,
            }

    class _MockFinder3x:
        def __init__(
            self,
            threshold,
            fwhm,
            sharpness_range=(0.2, 2.0),
            roundness_range=(-1.0, 1.0),
            min_separation=0.0,
            peak_max=None,
            n_brightest=None,
        ):
            captured["3x"] = {
                "threshold": threshold,
                "fwhm": fwhm,
                "sharpness_range": sharpness_range,
                "roundness_range": roundness_range,
                "min_separation": min_separation,
                "peak_max": peak_max,
                "n_brightest": n_brightest,
            }

    build_star_finder(
        "iraf",
        fwhm=3.0,
        threshold=10.0,
        sharplo=0.15,
        sharphi=2.5,
        roundlo=-1.0,
        roundhi=1.0,
        min_separation=2.25,
        peak_max=50000.0,
        n_brightest=25,
        finder_cls=_MockFinder2x,
    )
    build_star_finder(
        "iraf",
        fwhm=3.0,
        threshold=10.0,
        sharplo=0.15,
        sharphi=2.5,
        roundlo=-1.0,
        roundhi=1.0,
        min_separation=2.25,
        peak_max=50000.0,
        n_brightest=25,
        finder_cls=_MockFinder3x,
    )

    assert captured["2x"] == {
        "threshold": 10.0,
        "fwhm": 3.0,
        "sharplo": 0.15,
        "sharphi": 2.5,
        "roundlo": -1.0,
        "roundhi": 1.0,
        "minsep_fwhm": 0.75,
        "peakmax": 50000.0,
        "brightest": 25,
    }
    assert captured["3x"] == {
        "threshold": 10.0,
        "fwhm": 3.0,
        "sharpness_range": (0.15, 2.5),
        "roundness_range": (-1.0, 1.0),
        "min_separation": 2.25,
        "peak_max": 50000.0,
        "n_brightest": 25,
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        real_iraf = build_star_finder("iraf", fwhm=3.0, threshold=10.0, min_separation=2.25)
        real_dao = build_star_finder("dao", fwhm=3.0, threshold=10.0, min_separation=0.0)
    assert len(caught) == 0
    assert float(real_iraf.min_separation) == 2.25
    assert float(real_dao.min_separation) == 0.0


def test_find_on_sloped_negative_sky_and_cli_min_sep(tmp_path):
    shape = (160, 160)
    fwhm = 3.0
    sigma_psf = fwhm / 2.354820045
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rng = np.random.default_rng(42)

    # Strong sloped background (-80 .. +80 ADU) + noise + stars including faint negative-half source
    img = 500.0 + 1.0 * (yy - 79.5) + rng.normal(0.0, 2.0, size=shape)
    bright_stars = [(40.0, 125.0, 12000.0), (110.0, 130.0, 12000.0), (115.0, 45.0, 12000.0)]
    faint_neg_star = (42.0, 28.0, 380.0)  # local peak ~ 37 ADU sitting at sky ~ 448 (< 500!)
    for xc, yc, flux in [*bright_stars, faint_neg_star]:
        psf = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_psf**2))
        img += flux * (psf / np.sum(psf))

    ap = characterize_image(img, config=AutoParamsConfig(saturation=65000.0))
    res_local = run_find(img, auto_params=ap, config=FindConfig(local_sky=True))
    res_global = run_find(img, auto_params=ap, config=FindConfig(local_sky=False))

    d_local = np.hypot(
        np.asarray(res_local["xcenter"], dtype=float) - faint_neg_star[0],
        np.asarray(res_local["ycenter"], dtype=float) - faint_neg_star[1],
    )
    assert np.min(d_local) < 0.6

    if len(res_global) > 0:
        d_global = np.hypot(
            np.asarray(res_global["xcenter"], dtype=float) - faint_neg_star[0],
            np.asarray(res_global["ycenter"], dtype=float) - faint_neg_star[1],
        )
        assert np.min(d_global) > 5.0

    fits_path = tmp_path / "sloped_find.fits"
    fits.writeto(fits_path, img.astype(np.float32), overwrite=True)
    rc = cli_main([str(fits_path), "--stop-after", "find", "--min-separation-fwhm", "0.5"])
    assert rc == 0
    meta = json.loads((tmp_path / "sloped_find_run_metadata.json").read_text(encoding="utf-8"))
    assert meta["find"]["min_separation_fwhm"] == 0.5
    assert np.isclose(
        meta["find"]["min_separation_px"],
        0.5 * meta["auto_params"]["fwhm"],
    )


def test_background2d_interpolator_compat_and_zero_warnings():
    class _BgWithInterpolator:
        def __init__(self, data, box_size, *, interpolator=None):
            self.data = data

    class _Bg4xWithoutInterpolator:
        def __init__(self, data, box_size):
            self.data = data

    kw_2x = _background2d_interp_kwargs(_BgWithInterpolator, photutils_version="2.3.0")
    assert "interpolator" in kw_2x
    assert kw_2x["interpolator"].order == 1

    assert _background2d_interp_kwargs(_BgWithInterpolator, photutils_version="3.0.0") == {}
    assert _background2d_interp_kwargs(_BgWithInterpolator, photutils_version="3.1.0") == {}
    assert _background2d_interp_kwargs(_Bg4xWithoutInterpolator, photutils_version="2.3.0") == {}

    yy, xx = np.mgrid[:96, :96]
    grad = 120.0 + 0.4 * xx + 0.25 * yy
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        mesh = estimate_smooth_background_2d(grad, fwhm=3.0)
    assert len(caught) == 0
    assert isinstance(mesh, np.ndarray)
    assert mesh.shape == grad.shape
    assert np.all(np.isfinite(mesh))
