import matplotlib
matplotlib.use('Agg')  # non-interactive backend: avoids the Qt/xcb crash when saving figures headlessly
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from astropy.io import fits
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats, mad_std
from astropy.table import Table, hstack
from astropy.modeling import fitting
from astropy.modeling.models import Gaussian2D
from astropy.wcs import WCS
from photutils.detection import DAOStarFinder, IRAFStarFinder
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
from photutils.background import Background2D, MedianBackground
from photutils.psf import (BasicPSFPhotometry, IterativelySubtractedPSFPhotometry,
                            DAOGroup, IntegratedGaussianPRF, EPSFBuilder, extract_stars)
from photutils.centroids import centroid_com
from scipy.ndimage import binary_dilation
from scipy import ndimage
from astropy.modeling.fitting import LevMarLSQFitter



def calculate_ellipticity(sources):
    """
    Calculate ellipticity for each source
    
    Parameters
    ----------
    sources : Table
        Table of detected sources
        
    Returns
    -------
    ellipticity : ndarray
        Array of ellipticity values
    """
    # If x/y_stddev are available (from Gaussian fitting)
    if 'x_stddev' in sources.colnames and 'y_stddev' in sources.colnames:
        x_std = sources['x_stddev']
        y_std = sources['y_stddev']
        # Ellipticity defined as 1 - min(x,y)/max(x,y)
        min_std = np.minimum(x_std, y_std)
        max_std = np.maximum(x_std, y_std)
        return 1.0 - (min_std / max_std)
    
    # If roundness measures are available (from DAOStarFinder)
    elif 'roundness1' in sources.colnames:
        # Convert roundness to ellipticity
        return np.abs(sources['roundness1'])
    
    # Fallback method using sharpness as a proxy
    else:
        return np.abs(sources['sharpness'])

def refine_sources(data, sources, saturation_value=65000, sky_value=0, sigma=1):
    """
    Filter sources based on criteria:
    - Counts between lower_good_data and upper_good_data
    - Ellipticity threshold based on MAD
    - FWHM within median ± 3*MAD
    
    Parameters
    ----------
    data : ndarray
        Image data
    sources : Table
        Table of detected sources
    saturation_value : float, optional
        Saturation value for the detector
    sky_value : float, optional
        Sky background value
    sigma : float, optional
        Sky background standard deviation
        
    Returns
    -------
    good_sources : Table
        Filtered sources
    median_fwhm : float
        Median FWHM of good sources
    """
    # Calculate ellipticity for each source
    sources['ellipticity'] = calculate_ellipticity(sources)
    
    # Calculate statistics for selection criteria
    median_ellipticity = np.median(sources['ellipticity'])
    ellipticity_mad = mad_std(sources['ellipticity'])
    
    median_fwhm = np.median(sources['fwhm'])
    fwhm_mad = mad_std(sources['fwhm'])
    
    # Define thresholds as requested
    upper_good_data = 0.9 * saturation_value
    lower_good_data = sky_value - 3 * sigma
    ellipticity_threshold = median_ellipticity + 3 * ellipticity_mad
    
    print(f"Upper good data threshold: {upper_good_data:.2f}")
    print(f"Lower good data threshold: {lower_good_data:.2f}")
    print(f"Ellipticity threshold: {ellipticity_threshold:.4f}")
    print(f"FWHM range: {median_fwhm-3*fwhm_mad:.2f} - {median_fwhm+3*fwhm_mad:.2f}")
    
    # Filter sources
    mask_brightness_upper = sources['peak'] < upper_good_data
    mask_brightness_lower = sources['peak'] > lower_good_data
    mask_ellipticity = sources['ellipticity'] <= ellipticity_threshold
    mask_fwhm = np.abs(sources['fwhm'] - median_fwhm) <= (3 * fwhm_mad)
    
    good_sources = sources[mask_brightness_upper & mask_brightness_lower & 
                          mask_ellipticity & mask_fwhm]
    
    print(f"Initial sources: {len(sources)}")
    print(f"Sources below upper brightness threshold: {np.sum(mask_brightness_upper)}")
    print(f"Sources above lower brightness threshold: {np.sum(mask_brightness_lower)}")
    print(f"Sources with good ellipticity: {np.sum(mask_ellipticity)}")
    print(f"Sources with FWHM within median±3*MAD: {np.sum(mask_fwhm)}")
    print(f"Final good sources: {len(good_sources)}")
    
    return good_sources, median_fwhm

def create_source_mask(data, sources, fwhm):
    """
    Create a mask for all detected sources
    
    Parameters
    ----------
    data : ndarray
        Image data
    sources : Table
        Table of detected sources
    fwhm : float
        FWHM of sources
        
    Returns
    -------
    mask : ndarray
        Boolean mask where sources are True
    """
    mask = np.zeros_like(data, dtype=bool)
    
    for source in sources:
        x, y = int(source['xcentroid']), int(source['ycentroid'])
        radius = int(4 * fwhm)  # Use 4*FWHM as the radius
        
        # Ensure coordinates are within image bounds
        y_min = max(0, y - radius)
        y_max = min(data.shape[0], y + radius + 1)
        x_min = max(0, x - radius)
        x_max = min(data.shape[1], x + radius + 1)
        
        # Create a circular mask
        for i in range(y_min, y_max):
            for j in range(x_min, x_max):
                if ((i - y) ** 2 + (j - x) ** 2) <= radius ** 2:
                    mask[i, j] = True
    
    # Dilate the mask to ensure complete coverage
    mask = binary_dilation(mask, iterations=2)
    
    return mask

def calculate_psf_model(data, good_sources, fwhm):
    """
    Calculate PSF model using good sources
    
    Parameters
    ----------
    data : ndarray
        Image data
    good_sources : Table
        Table of filtered sources
    fwhm : float
        FWHM of sources
        
    Returns
    -------
    psf_model : Model
        PSF model
    """
    # Extract small cutouts around each star
    size = int(4 * fwhm)
    if size % 2 == 0:
        size += 1  # extract_stars requires an odd cutout size

    # extract_stars requires the image as an NDData object, and a catalog
    # with columns literally named 'x' and 'y'
    nddata = NDData(data=data)
    star_catalog = Table()
    star_catalog['x'] = good_sources['xcentroid']
    star_catalog['y'] = good_sources['ycentroid']
    stars = extract_stars(nddata, star_catalog, size=size)
    
    # Build empirical PSF
    epsf_builder = EPSFBuilder(oversampling=2, maxiters=3, 
                              progress_bar=False)
    
    try:
        epsf, fitted_stars = epsf_builder(stars)
        return epsf
    except Exception as e:
        print(f"Error building ePSF: {e}")
        
        # Fallback to Gaussian PSF
        x, y = np.mgrid[:size, :size]
        sigma = fwhm / 2.35482  # Convert FWHM to sigma
        psf_model = Gaussian2D(amplitude=1, x_mean=size//2, y_mean=size//2, 
                              x_stddev=sigma, y_stddev=sigma)
        return psf_model

def calculate_flux_error(flux, bkg_sum, bkg_std, area, gain=1.0, readnoise=0.0):
    """
    Calculate flux error with proper error propagation including 
    CCD gain and read noise.
    
    Parameters
    ----------
    flux : float or ndarray
        Source flux (ADU or electrons)
    bkg_sum : float or ndarray
        Background sum within aperture (ADU or electrons)
    bkg_std : float
        Background standard deviation (ADU or electrons)
    area : float
        Aperture area in pixels
    gain : float
        CCD gain in electrons/ADU
    readnoise : float
        CCD read noise in electrons
        
    Returns
    -------
    error : float or ndarray
        Flux error
    """
    # Convert ADU to electrons if needed
    source_electrons = flux * gain
    bkg_electrons = bkg_sum * gain
    bkg_std_electrons = bkg_std * gain
    
    # Read noise contribution (in electrons)
    readnoise_electrons = readnoise**2 * area
    
    # Calculate error (Poisson noise + background noise + read noise)
    # For Poisson statistics, variance = N for electron counts
    variance = source_electrons + bkg_electrons + readnoise_electrons + (bkg_std_electrons**2 * area)
    error_electrons = np.sqrt(variance)
    
    # Convert back to ADU for consistency with input
    error = error_electrons / gain
    
    return error

def perform_allstar_photometry(data, sources, psf_model, final_fwhm, bkg_median, bkg_mad,
                                gain=1.0, readnoise=0.0, niters=3, zero_point=25):
    """
    DAOPHOT ALLSTAR equivalent.

    Takes the PSF model already built by the PSF task (calculate_psf_model)
    and the full star list from detection, and does what ALLSTAR does:
    group overlapping stars and fit them simultaneously, subtract the fitted
    models, re-fit the residual flux, and repeat for `niters` cycles. This
    is the DAOPHOT-style iterative refinement that BasicPSFPhotometry's
    single-pass fit does NOT do.

    Parameters
    ----------
    data : ndarray
        Original (not background-subtracted) image data.
    sources : Table
        Full star list to fit — 'xcentroid', 'ycentroid', 'flux' columns
        (e.g. the refined-detection source list). Plays the role of
        ALLSTAR's input star list from FIND/PHOT.
    psf_model : Model
        PSF model already built from the PSF task (EPSFModel or Gaussian2D).
    final_fwhm : float
        FWHM used for grouping radius and fit-box sizing.
    bkg_median, bkg_mad : float
        Sky background level and dispersion.
    gain, readnoise : float
        CCD parameters for flux error propagation.
    niters : int
        Number of ALLSTAR-style fit/subtract/refit cycles.
    zero_point : float
        Photometric zero point for instrumental magnitudes.

    Returns
    -------
    allstar_table : Table
        Final photometry with ALLSTAR-style columns: xcenter, ycenter,
        mag_inst, mag_err, msky, niter, chi, sharpness, flux_fit,
        flux_err, snr.
    residual_image : ndarray
        Image with every fitted star subtracted — the ALLSTAR .sub.fits
        equivalent.
    """
    height, width = data.shape

    grouper = DAOGroup(crit_separation=final_fwhm * 2)
    fitter = LevMarLSQFitter()

    fit_size = int(final_fwhm * 2.5)
    if fit_size % 2 == 0:
        fit_size += 1
    fitshape = (fit_size, fit_size)

    # Exclude sources whose fit box would be clipped by the frame edge,
    # same reasoning as the PSF task
    edge_margin = fit_size // 2 + 1
    edge_mask = ((sources['xcentroid'] > edge_margin) &
                 (sources['xcentroid'] < width - edge_margin) &
                 (sources['ycentroid'] > edge_margin) &
                 (sources['ycentroid'] < height - edge_margin))
    n_excluded = np.sum(~edge_mask)
    if n_excluded > 0:
        print(f"ALLSTAR: excluding {n_excluded} edge source(s) from fit "
              f"(within {edge_margin} px of the frame boundary)")
    fit_sources = sources[edge_mask]

    init_guesses = Table()
    init_guesses['x_0'] = fit_sources['xcentroid']
    init_guesses['y_0'] = fit_sources['ycentroid']
    init_guesses['flux_0'] = fit_sources['flux']

    # This IS the ALLSTAR algorithm: simultaneous group fit -> subtract ->
    # re-detect/re-fit residual flux -> repeat, for `niters` cycles.
    allstar_runner = IterativelySubtractedPSFPhotometry(
        finder=None,             # we already have the star list; no new detection
        group_maker=grouper,
        bkg_estimator=None,      # sky already subtracted below
        psf_model=psf_model,
        fitter=fitter,
        niters=niters,
        fitshape=fitshape,
        aperture_radius=int(final_fwhm * 1.5)
    )

    result_tab = allstar_runner(
        image=data - bkg_median,
        init_guesses=init_guesses
    )

    # The subtracted (residual) frame -- ALLSTAR's .sub.fits equivalent
    residual_image = allstar_runner.get_residual_image()

    if 'x_fit' in result_tab.colnames:
        result_tab.rename_column('x_fit', 'xcenter')
    if 'y_fit' in result_tab.colnames:
        result_tab.rename_column('y_fit', 'ycenter')

    n_sources = len(result_tab)
    chi = np.full(n_sources, np.nan)
    sharpness = np.full(n_sources, np.nan)

    for i, row in enumerate(result_tab):
        if not (np.isfinite(row['xcenter']) and np.isfinite(row['ycenter'])):
            continue

        x, y = int(row['xcenter']), int(row['ycenter'])
        half = fit_size // 2
        x_min, x_max = max(0, x - half), min(width - 1, x + half)
        y_min, y_max = max(0, y - half), min(height - 1, y + half)

        if x_min >= x_max or y_min >= y_max:
            continue

        # residual_image already equals (data - sky - all fitted models),
        # so the cutout directly gives the fit residuals for this star
        resid_cutout = residual_image[y_min:y_max + 1, x_min:x_max + 1]
        dof = resid_cutout.size - 3
        if dof > 0:
            chi[i] = np.sqrt(np.sum((resid_cutout ** 2) / (bkg_mad ** 2 + 1e-10)) / dof)

        sharpness[i] = (row['flux_fit'] - bkg_median) / (bkg_mad + 1e-10)

    result_tab['chi'] = chi
    result_tab['sharpness'] = sharpness
    result_tab['msky'] = bkg_median

    # ALLSTAR reports how many iterations each star took to converge;
    # IterativelySubtractedPSFPhotometry exposes this as 'iter_detected'
    # when available, otherwise fall back to the fixed cycle count
    if 'iter_detected' in result_tab.colnames:
        result_tab['niter'] = result_tab['iter_detected']
    else:
        result_tab['niter'] = niters

    # Flux errors, instrumental magnitude, SNR -- same propagation used
    # elsewhere in the pipeline
    flux = result_tab['flux_fit']
    effective_area = np.pi * (final_fwhm ** 2)
    flux_err = calculate_flux_error(
        flux=flux,
        bkg_sum=bkg_median * effective_area,
        bkg_std=bkg_mad,
        area=effective_area,
        gain=gain,
        readnoise=readnoise
    )
    result_tab['flux_err'] = flux_err

    mag_inst = np.full(n_sources, np.nan)
    mag_err = np.full(n_sources, np.nan)
    good = np.isfinite(flux) & (flux > 0)
    mag_inst[good] = zero_point - 2.5 * np.log10(flux[good])
    mag_err[good] = 1.085736 * flux_err[good] / flux[good]
    result_tab['mag_inst'] = mag_inst
    result_tab['mag_err'] = mag_err
    result_tab['snr'] = flux / flux_err

    return result_tab, residual_image

def perform_photometry(fits_file, saturation_value=65000, gain=1.0, readnoise=0.0):
    """
    Perform photometry on a FITS image with automatic parameter refinement.
    
    Parameters
    ----------
    fits_file : str
        Path to the FITS file
    saturation_value : float, optional
        Saturation value for the detector in ADU
    gain : float, optional
        CCD gain in electrons/ADU
    readnoise : float, optional
        CCD read noise in electrons
        
    Returns
    -------
    aperture_phot_table : Table
        Table of aperture photometry results
    psf_phot_table : Table
        Table of PSF photometry results
    """
    print(f"Processing {fits_file} with gain={gain} e-/ADU, readnoise={readnoise} e-")
    
    # Open the FITS file
    hdul = fits.open(fits_file)
    data = hdul[0].data
    header = hdul[0].header
    
    # Try to get gain and readnoise from header if not provided
    if gain == 1.0 and 'GAIN' in header:
        try:
            gain = float(header['GAIN'])
            print(f"Using gain from FITS header: {gain} e-/ADU")
        except (ValueError, TypeError):
            pass
    
    if readnoise == 0.0 and 'READNOIS' in header:
        try:
            readnoise = float(header['READNOIS'])
            print(f"Using read noise from FITS header: {readnoise} e-")
        except (ValueError, TypeError):
            pass
    
    # Get WCS information if available
    try:
        wcs = WCS(header)
        has_wcs = True
    except:
        has_wcs = False
        print("WCS information not found in the FITS header.")
    
    # First round of source detection with initial guesses
    initial_fwhm = 3.0
    initial_threshold = 2.0
    
    # Calculate statistics
    initial_mean, initial_median, initial_std = sigma_clipped_stats(data, sigma=3.0)
    
    # Initial source detection
    print("Performing initial source detection...")
    daofind = IRAFStarFinder(fwhm=initial_fwhm, threshold=initial_threshold*initial_std,
                            roundlo=-1.0, roundhi=1.0, sharplo=0.2, sharphi=1.0)
    initial_sources = daofind(data - initial_median)
    
    if initial_sources is None or len(initial_sources) == 0:
        print("No sources detected in initial pass. Try adjusting parameters.")
        hdul.close()
        return None, None, None
    
    # Get refined FWHM from initial sources
    refined_fwhm = np.median(initial_sources['fwhm'])
    print(f"Initial sources detected: {len(initial_sources)}")
    print(f"Refined FWHM: {refined_fwhm:.2f} pixels")
    
    # Create source mask for background estimation
    source_mask = create_source_mask(data, initial_sources, refined_fwhm)
    
    # Estimate background from source-free regions
    masked_data = np.ma.array(data, mask=source_mask)
    bkg_median = np.ma.median(masked_data)
    bkg_mad = mad_std(masked_data.compressed())
    
    print(f"Background median (sky value): {bkg_median:.2f} ADU")
    print(f"Background MAD (sigma): {bkg_mad:.2f} ADU")
    
    # Set the refined threshold using 3*sigma
    refined_threshold = 2 * bkg_mad
    print(f"Refined detection threshold: {refined_threshold:.2f} ADU")
    
    # Set the lower good data threshold
    lower_good_data = bkg_median - 3 * bkg_mad
    print(f"Lower good data threshold: {lower_good_data:.2f} ADU")
    
    # Second round of source detection with refined parameters
    print("Performing refined source detection...")
    refined_daofind = IRAFStarFinder(fwhm=refined_fwhm, threshold=refined_threshold,
                                    roundlo=-1.0, roundhi=1.0, sharplo=0.2, sharphi=1.0)
    sources = refined_daofind(data - bkg_median)
    
    if sources is None or len(sources) == 0:
        print("No sources detected in refined pass. Try adjusting parameters.")
        hdul.close()
        return None, None, None
    
    print(f"Refined sources detected: {len(sources)}")
    
    # Filter sources for PSF modeling
    good_sources, final_fwhm = refine_sources(data, sources, 
                                             saturation_value=saturation_value,
                                             sky_value=bkg_median, 
                                             sigma=bkg_mad)
    
    # Calculate annulus radii based on FWHM
    inner_radius = 4 * final_fwhm + 1
    outer_radius = 4 * final_fwhm + 10
    
    print(f"Aperture inner radius: {inner_radius:.2f} pixels")
    print(f"Aperture outer radius: {outer_radius:.2f} pixels")
    
    # Positions for aperture photometry
    positions = np.transpose((sources['xcentroid'], sources['ycentroid']))
    
    # Set up apertures for photometry
    apertures = CircularAperture(positions, r=final_fwhm * 1.5)  # typical aperture is ~1.5*FWHM
    annuli = CircularAnnulus(positions, r_in=inner_radius, r_out=outer_radius)
    
    # Perform aperture photometry
    print("Performing aperture photometry...")
    phot_table = aperture_photometry(data, apertures)
    annulus_phot = aperture_photometry(data, annuli)
    
    # Calculate background per pixel
    annulus_area = annuli.area
    aperture_area = apertures.area
    bkg_per_pixel = annulus_phot['aperture_sum'] / annulus_area
    bkg_sum = bkg_per_pixel * aperture_area
    
    # Calculate background-subtracted flux
    phot_table['bkg_sum'] = bkg_sum
    phot_table['aperture_sum_bkgsub'] = phot_table['aperture_sum'] - bkg_sum
    
    # Calculate flux errors with gain and read noise
    flux = phot_table['aperture_sum_bkgsub']
    flux_err = calculate_flux_error(
        flux=flux,
        bkg_sum=bkg_sum,
        bkg_std=bkg_mad,
        area=aperture_area,
        gain=gain,
        readnoise=readnoise
    )
    phot_table['flux_err'] = flux_err
    
    # Calculate instrumental magnitudes and errors
    zero_point = 25 # Photometric zero point is set to 25
   
    flux = phot_table['aperture_sum_bkgsub']
    mag_inst = np.full(len(flux), np.nan)
    good = np.isfinite(flux) & (flux > 0)
    mag_inst[good] = zero_point - 2.5 * np.log10(flux[good])
    phot_table['mag_inst'] = mag_inst

    mag_err = np.full(len(flux), np.nan)
    good = (np.isfinite(flux) & np.isfinite(flux_err) & (flux > 0))
    mag_err[good] = 1.085736 * flux_err[good] / flux[good]
    phot_table['mag_err'] = mag_err



    # Add position columns for easier reference
    phot_table['xcenter'] = [pos[0] for pos in positions]
    phot_table['ycenter'] = [pos[1] for pos in positions]
    
    # Add signal-to-noise ratio
    phot_table['snr'] = flux / flux_err
    
    # Perform PSF photometry
    print("Performing PSF photometry...")
    try:
        # Build PSF model using good sources
        psf_model = calculate_psf_model(data, good_sources, final_fwhm)
        
        # Group stars for PSF fitting
        grouper = DAOGroup(crit_separation=final_fwhm * 2)
        
        # fit_shape must be odd in each axis
        fit_size = int(final_fwhm * 2.5)
        if fit_size % 2 == 0:
            fit_size += 1
        fitshape=(fit_size,fit_size)
        fitter = LevMarLSQFitter()

        # Exclude sources whose fit box would be clipped by the frame edge —
        # these are the ones most likely to fail to converge (too few pixels
        # for 3 free params) and to trigger the chi-squared/covariance warnings.
        edge_margin = fit_size // 2 + 1
        height, width = data.shape
        edge_mask = ((sources['xcentroid'] > edge_margin) &
                     (sources['xcentroid'] < width - edge_margin) &
                     (sources['ycentroid'] > edge_margin) &
                     (sources['ycentroid'] < height - edge_margin))
        n_excluded = np.sum(~edge_mask)
        if n_excluded > 0:
            print(f"Excluding {n_excluded} source(s) within {edge_margin} px of the "
                  f"frame edge from PSF fitting (fit box would be truncated)")
        fit_sources = sources[edge_mask]

        # Perform PSF photometry
        psf_photometry_runner = BasicPSFPhotometry(
            group_maker = grouper,
            bkg_estimator = None,
            psf_model = psf_model,
            fitter=fitter,
            fitshape=fitshape,#(fit_size, fit_size),
            finder=None,
            aperture_radius=int(final_fwhm * 1.5)
        )
        
        # Initial guesses table needs x_init/y_init (and optionally flux_init)
        init_guesses = Table()
        init_guesses['x_0'] = fit_sources['xcentroid']
        init_guesses['y_0'] = fit_sources['ycentroid']
        init_guesses['flux_0'] = fit_sources['flux']
        
        # Perform PSF photometry with our already detected sources
        psf_phot_table = psf_photometry_runner(
            image = data - bkg_median,  # Background-subtracted image
            init_guesses=init_guesses
        )
        
        #psf_phot_table.rename_columns(['x_fit','y_fit','flux_fit'],['xcenter','ycenter','flux_fit'])
        if 'x_fit' in psf_phot_table.colnames:
            psf_phot_table.rename_column('x_fit', 'xcenter')
        if 'y_fit' in psf_phot_table.colnames:
            psf_phot_table.rename_column('y_fit', 'ycenter')
        if 'flux_fit' in psf_phot_table.colnames:
            psf_phot_table.rename_column('flux_fit', 'flux_fit')
        # Calculate chi-squared for each source
        psf_phot_table['chi_squared'] = np.zeros(len(psf_phot_table))
        psf_phot_table['sharpness'] = np.zeros(len(psf_phot_table))
        
        for i, row in enumerate(psf_phot_table):
        
            if not (np.isfinite(row['xcenter']) and np.isfinite(row['ycenter'])):
               psf_phot_table['chi_squared'][i] = np.nan
               psf_phot_table['sharpness'][i] = np.nan
               continue
            x, y = int(row['xcenter']), int(row['ycenter'])
            size = int(final_fwhm * 2.5)
            x_min = max(0, x - size//2)
            x_max = min(data.shape[1] - 1, x + size//2)
            y_min = max(0, y - size//2)
            y_max = min(data.shape[0] - 1, y + size//2)
           
            if x_min > x_max or y_min > y_max:
                psf_phot_table['chi_squared'][i] = np.nan
                psf_phot_table['sharpness'][i] = np.nan
                continue

            # Extract image region
            img_cutout = data[y_min:y_max+1, x_min:x_max+1]
            
            if img_cutout.size > 0:
                # Local background
                local_bkg = bkg_median
                local_std = bkg_mad
                
                # Calculate model in this region
                y_grid, x_grid = np.mgrid[y_min:y_max+1, x_min:x_max+1]
                if hasattr(psf_model, 'evaluate'):
                    model_cutout = psf_model.evaluate(
                        x_grid, y_grid,
                        row['flux_fit'],
                        row['xcenter'], row['ycenter']
                    )
                else:
                    # For EPSFModel, need to adjust to the center
                    dx = size//2 - (row['xcenter'] - x_min)
                    dy = size//2 - (row['ycenter'] - y_min)
                    model_cutout = ndimage.shift(
                        psf_model.data * row['flux_fit'],
                        (dy, dx),
                        mode='constant'
                    )
                    # Resize if needed
                    if model_cutout.shape != img_cutout.shape:
                        model_cutout = model_cutout[:img_cutout.shape[0], :img_cutout.shape[1]]
                
                # Compute residuals
                residuals = img_cutout - model_cutout - local_bkg
                
                # Compute chi-squared (guard against degenerate, near-corner cutouts
                # that leave too few pixels for the 3 free params: flux, x, y)
                dof = img_cutout.size - 3
                if dof > 0:
                    chi2 = np.sum((residuals**2) / (local_std**2 + 1e-10))
                    psf_phot_table['chi_squared'][i] = chi2 / dof  # Reduced chi-squared
                else:
                    psf_phot_table['chi_squared'][i] = np.nan
                
                # Compute sharpness as requested: (flux - mean background)/standard deviation of background
                psf_phot_table['sharpness'][i] = (row['flux_fit'] - local_bkg) / (local_std + 1e-10)
        
        # Calculate improved flux errors with gain and read noise
        psf_flux = psf_phot_table['flux_fit']
        
        # Estimate effective area for PSF (typically ~ pi * FWHM^2)
        effective_area = np.pi * (final_fwhm ** 2)
        
        # Calculate errors with CCD parameters
        psf_flux_err = calculate_flux_error(
            flux=psf_flux,
            bkg_sum=bkg_median * effective_area,  # Approximate background contribution
            bkg_std=bkg_mad,
            area=effective_area,
            gain=gain,
            readnoise=readnoise
        )
        
        # Store improved error estimates
        psf_phot_table['flux_err'] = psf_flux_err
        
        # Calculate instrumental magnitudes and corresponding magnitude errors
        psf_flux = psf_phot_table['flux_fit']
        psf_mag = np.full(len(psf_flux), np.nan)
        good = np.isfinite(psf_flux) & (psf_flux > 0)
        psf_mag[good] = zero_point - 2.5 * np.log10(psf_flux[good])
        psf_phot_table['mag_inst'] = psf_mag
        psf_mag_err = np.full(len(psf_flux), np.nan)
        good = ( np.isfinite(psf_flux) & np.isfinite(psf_flux_err) & (psf_flux > 0))
        psf_mag_err[good] = 1.085736 * psf_flux_err[good] / psf_flux[good]
        psf_phot_table['mag_err'] = psf_mag_err


        # Add signal-to-noise ratio
        psf_phot_table['snr'] = psf_flux / psf_flux_err
        
    
    except Exception as e:
        print(f"Error during PSF photometry: {e}")
        import traceback
        traceback.print_exc()
        psf_phot_table = None

    # Perform ALLSTAR-equivalent iterative photometry (uses the PSF model
    # built above, fits + subtracts every star, and produces a residual image)
    allstar_table = None
    residual_image = None
    if psf_phot_table is not None:
        print("Performing ALLSTAR-equivalent iterative photometry...")
        try:
            allstar_table, residual_image = perform_allstar_photometry(
                data, sources, psf_model, final_fwhm, bkg_median, bkg_mad,
                gain=gain, readnoise=readnoise, niters=3, zero_point=zero_point
            )
            print(f"ALLSTAR: {len(allstar_table)} sources fit")

            resid_file = f"{fits_file.split('.')[0]}_allstar_residual.fits"
            fits.writeto(resid_file, residual_image, header, overwrite=True)
            print(f"ALLSTAR residual image saved to {resid_file}")
        except Exception as e:
            print(f"Error during ALLSTAR photometry: {e}")
            import traceback
            traceback.print_exc()
            allstar_table = None
    
    # Create a plot showing the original image with sources
    plt.figure(figsize=(12, 10))
    plt.imshow(data, cmap='gray', vmin=np.percentile(data, 1),vmax=np.percentile(data,99),origin="lower")#       origin='lower', norm=LogNorm())
    plt.colorbar(label='Flux (ADU)')
    plt.title(f'Original Image - {fits_file}')
    plt.savefig('original_image.png', dpi=300, bbox_inches='tight')
    
    # Plot the image with all detected sources from aperture photometry
    plt.figure(figsize=(12, 10))
    plt.imshow(data, cmap='gray', vmin=np.percentile(data, 1),vmax=np.percentile(data,99), origin="lower") #origin='lower', norm=LogNorm())
    plt.colorbar(label='Flux (ADU)')
    plt.title(f'Aperture Photometry Sources in {fits_file}')
    
    # Mark all detected sources
    apertures.plot(color='red', lw=1.5, alpha=0.7)
    
    # Highlight PSF model sources
    if good_sources is not None and len(good_sources) > 0:
        good_positions = np.transpose((good_sources['xcentroid'], good_sources['ycentroid']))
        good_apertures = CircularAperture(good_positions, r=final_fwhm*1.5)
        good_apertures.plot(color='cyan', lw=2.0, alpha=0.7)
    
    plt.savefig('aperture_photometry_sources.png', dpi=300, bbox_inches='tight')
    
    # Create a separate plot for PSF photometry results if available
    if psf_phot_table is not None:
        plt.figure(figsize=(12, 10))
        plt.imshow(data, cmap='gray', vmin=np.percentile(data, 1),vmax=np.percentile(data,99),origin="lower") # origin='lower', norm=LogNorm())
        plt.colorbar(label='Flux (ADU)')
        plt.title(f'PSF Photometry Results in {fits_file}')
        
        psf_positions = np.transpose((psf_phot_table['xcenter'], psf_phot_table['ycenter']))
        psf_apertures = CircularAperture(psf_positions, r=final_fwhm)
        psf_apertures.plot(color='green', lw=1.5, alpha=0.7)
        
        plt.savefig('psf_photometry_results.png', dpi=300, bbox_inches='tight')
    
    plt.close('all')
    
    hdul.close()
    return phot_table, psf_phot_table, allstar_table

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Perform advanced photometry on a FITS image.')
    parser.add_argument('fits_file', type=str, help='Path to the FITS file')
    parser.add_argument('--saturation', type=float, default=65000, 
                        help='Saturation value for the detector in ADU')
    parser.add_argument('--gain', type=float, default=1.0, 
                        help='CCD gain in electrons/ADU')
    parser.add_argument('--readnoise', type=float, default=0.0, 
                        help='CCD read noise in electrons')
    
    args = parser.parse_args()
    
    aperture_phot_table, psf_phot_table, allstar_table = perform_photometry(
        args.fits_file, 
        saturation_value=args.saturation,
        gain=args.gain,
        readnoise=args.readnoise
    )
    
    # Save aperture photometry results if available
    if aperture_phot_table is not None:
        # Select columns to output
        aperture_cols = ['xcenter', 'ycenter', 'aperture_sum', 'aperture_sum_bkgsub', 
                        'bkg_sum', 'mag_inst', 'mag_err', 'snr']
        
        
        out_file = f"{args.fits_file.split('.')[0]}_aperture_photometry.csv"
        aperture_phot_table[aperture_cols].write(out_file, format='csv', overwrite=True)
        print(f"Aperture photometry results saved to {out_file}")
    
    # Save PSF photometry results if available
    if psf_phot_table is not None:
        # Select columns to output according to requirements
        psf_cols = ['xcenter', 'ycenter', 'mag_inst', 'mag_err', 'chi_squared', 'sharpness', 'snr']
        
        
        out_file = f"{args.fits_file.split('.')[0]}_psf_photometry.csv"
        psf_phot_table[psf_cols].write(out_file, format='csv', overwrite=True)
        print(f"PSF photometry results saved to {out_file}")

    # Save ALLSTAR photometry results if available (DAOPHOT .als-style columns)
    if allstar_table is not None:
        allstar_cols = ['xcenter', 'ycenter', 'mag_inst', 'mag_err', 'msky',
                        'niter', 'chi', 'sharpness', 'snr']
        allstar_cols = [c for c in allstar_cols if c in allstar_table.colnames]


        out_file = f"{args.fits_file.split('.')[0]}_allstar_photometry.csv"
        allstar_table[allstar_cols].write(out_file, format='csv', overwrite=True)
        print(f"ALLSTAR photometry results saved to {out_file}")
