"""Configuration dataclasses for every stage of the neural-daophot pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

VALID_STOP_STAGES = ("find", "phot", "pick", "psf", "allstar")
VALID_APCORR_TARGETS = ("total", "allstar", "aperture")
VALID_FINDERS = ("iraf", "dao")

ALLSTAR_BASE_COLUMNS = [
    "xcenter",
    "ycenter",
    "mag_inst",
    "mag_err",
    "msky",
    "niter",
    "chi",
    "sharpness",
    "snr",
    "flags",
]
ALLSTAR_APCORR_COLUMNS = [*ALLSTAR_BASE_COLUMNS, "mag_apcorr", "mag_apcorr_err"]


def default_finder_shape_bounds(
    finder_type: str,
    *,
    residual_pass: bool = False,
) -> tuple[float, float, float, float]:
    """Return sensible `(sharplo, sharphi, roundlo, roundhi)` bounds for `finder_type`."""
    if finder_type == "iraf":
        if residual_pass:
            return (0.15, 2.5, -1.0, 1.0)
        return (0.2, 2.0, -1.0, 1.0)
    if finder_type == "dao":
        if residual_pass:
            return (0.15, 1.4, -1.5, 1.5)
        return (0.2, 1.0, -1.0, 1.0)
    raise ValueError(f"Unsupported finder_type={finder_type!r}; choose from {VALID_FINDERS}.")


@dataclass
class AutoParamsConfig:
    """Parameters controlling automated frame characterization and DAOPHOT limits."""

    initial_fwhm: float = 3.0
    initial_threshold_sigma: float = 5.0
    threshold_sigma: float = 5.0
    saturation: float = 65000.0
    gain: float | None = None
    readnoise: float | None = None
    default_gain: float = 1.0
    default_readnoise: float = 0.0
    mask_radius_fwhm_mult: float = 4.0
    mask_dilation_iters: int = 2
    clip_sigma: float = 3.0
    finder_type: str = "iraf"
    finder_sharplo: float | None = None
    finder_sharphi: float | None = None
    finder_roundlo: float | None = None
    finder_roundhi: float | None = None
    fwhm_override: float | None = None
    sky_override: float | None = None
    sigma_override: float | None = None
    datamin_override: float | None = None
    datamax_override: float | None = None

    def __post_init__(self) -> None:
        if self.finder_type not in VALID_FINDERS:
            raise ValueError(
                f"Unsupported finder_type={self.finder_type!r}; choose from {VALID_FINDERS}."
            )
        if self.initial_fwhm <= 0 or not math.isfinite(self.initial_fwhm):
            raise ValueError("initial_fwhm must be finite and positive.")
        if self.threshold_sigma <= 0 or not math.isfinite(self.threshold_sigma):
            raise ValueError("threshold_sigma must be finite and positive.")
        if self.saturation <= 0 or not math.isfinite(self.saturation):
            raise ValueError("saturation must be finite and positive.")
        if self.fwhm_override is not None and (
            not math.isfinite(self.fwhm_override) or self.fwhm_override <= 0
        ):
            raise ValueError("fwhm_override must be finite and positive.")
        if self.sigma_override is not None and (
            not math.isfinite(self.sigma_override) or self.sigma_override <= 0
        ):
            raise ValueError("sigma_override must be finite and positive.")
        if self.sky_override is not None and not math.isfinite(self.sky_override):
            raise ValueError("sky_override must be finite.")
        if self.datamin_override is not None and not math.isfinite(self.datamin_override):
            raise ValueError("datamin_override must be finite.")
        if self.datamax_override is not None and not math.isfinite(self.datamax_override):
            raise ValueError("datamax_override must be finite.")
        if (
            self.datamin_override is not None
            and self.datamax_override is not None
            and self.datamin_override >= self.datamax_override
        ):
            raise ValueError("datamin_override must be strictly less than datamax_override.")
        d_slo, d_shi, d_rlo, d_rhi = default_finder_shape_bounds(self.finder_type)
        if self.finder_sharplo is None:
            self.finder_sharplo = d_slo
        if self.finder_sharphi is None:
            self.finder_sharphi = d_shi
        if self.finder_roundlo is None:
            self.finder_roundlo = d_rlo
        if self.finder_roundhi is None:
            self.finder_roundhi = d_rhi


@dataclass
class FindConfig:
    """Parameters for Task 1 (FIND / daofind)."""

    finder_type: str = "iraf"
    sharplo: float | None = None
    sharphi: float | None = None
    roundlo: float | None = None
    roundhi: float | None = None
    min_separation_fwhm: float = 0.75
    local_sky: bool = True

    def __post_init__(self) -> None:
        if self.finder_type not in VALID_FINDERS:
            raise ValueError(
                f"Unsupported finder_type={self.finder_type!r}; choose from {VALID_FINDERS}."
            )
        if not math.isfinite(self.min_separation_fwhm) or self.min_separation_fwhm < 0.0:
            raise ValueError(
                f"min_separation_fwhm must be finite and >= 0; got {self.min_separation_fwhm}."
            )
        d_slo, d_shi, d_rlo, d_rhi = default_finder_shape_bounds(self.finder_type)
        if self.sharplo is None:
            self.sharplo = d_slo
        if self.sharphi is None:
            self.sharphi = d_shi
        if self.roundlo is None:
            self.roundlo = d_rlo
        if self.roundhi is None:
            self.roundhi = d_rhi


def _resolve_sky_annulus_radii(
    fwhm: float,
    aperture_radius: float,
    r_in_fwhm_mult: float,
    r_in_offset: float,
    r_out_fwhm_mult: float,
    r_out_offset: float,
) -> tuple[float, float]:
    """Return validated inner and outer sky annulus radii in pixels."""
    r_in_raw = float(r_in_fwhm_mult) * float(fwhm) + float(r_in_offset)
    r_out_raw = float(r_out_fwhm_mult) * float(fwhm) + float(r_out_offset)
    if not (math.isfinite(r_in_raw) and math.isfinite(r_out_raw)):
        raise ValueError(f"Annulus radii must be finite; got r_in={r_in_raw}, r_out={r_out_raw}.")
    configured_width = r_out_raw - r_in_raw
    fallback_width = configured_width if configured_width > 0 else 9.0
    r_in = max(r_in_raw, float(aperture_radius) + 1.0)
    if r_in > r_in_raw or r_out_raw <= r_in:
        r_out = max(r_out_raw, r_in + max(fallback_width, 4.0))
    else:
        r_out = r_out_raw
    # Guarantee enough annulus area (>= 25 px^2) so local sky estimation never starves
    min_r_out = math.sqrt(r_in * r_in + 25.0 / math.pi)
    r_out = max(r_out, min_r_out)
    return r_in, r_out


@dataclass
class PhotConfig:
    """Parameters for Task 2 (PHOT / daomag)."""

    aperture_fwhm_mult: float = 1.0
    aperture_radius: float | None = None
    annulus_r_in_fwhm_mult: float = 4.0
    annulus_r_in_offset: float = 1.0
    annulus_r_out_fwhm_mult: float = 4.0
    annulus_r_out_offset: float = 10.0
    zero_point: float = 25.0

    def resolve_aperture_radius(self, fwhm: float) -> float:
        """Return aperture radius in pixels, honoring explicit pixel overrides."""
        radius = (
            float(self.aperture_radius)
            if self.aperture_radius is not None
            else float(self.aperture_fwhm_mult) * float(fwhm)
        )
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"Aperture radius must be finite and positive; got {radius}.")
        return radius

    def resolve_annulus_radii(self, fwhm: float, aperture_radius: float) -> tuple[float, float]:
        """Return inner and outer sky annulus radii in pixels."""
        return _resolve_sky_annulus_radii(
            fwhm=fwhm,
            aperture_radius=aperture_radius,
            r_in_fwhm_mult=self.annulus_r_in_fwhm_mult,
            r_in_offset=self.annulus_r_in_offset,
            r_out_fwhm_mult=self.annulus_r_out_fwhm_mult,
            r_out_offset=self.annulus_r_out_offset,
        )


@dataclass
class PickConfig:
    """Parameters for Task 3 (PICK / PSTSELECT)."""

    max_stars: int = 30
    stamp_size: int | None = None
    min_separation: float | None = None
    sharpness_range: tuple[float, float] = (1.02, 4.5)
    max_roundness: float = 0.3
    fwhm_mad_sigma: float = 3.0
    ellip_mad_sigma: float = 3.0
    min_snr: float = 3.0
    neighbor_noise_flux_ratio: float = 0.015
    neighbor_noise_min_snr: float = 5.0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.neighbor_noise_flux_ratio)
            or self.neighbor_noise_flux_ratio < 0.0
        ):
            raise ValueError("neighbor_noise_flux_ratio must be finite and >= 0.")
        if not math.isfinite(self.neighbor_noise_min_snr) or self.neighbor_noise_min_snr < 0.0:
            raise ValueError("neighbor_noise_min_snr must be finite and >= 0.")

    def resolve_stamp_size(self, fwhm: float) -> int:
        """Return an odd stamp size in pixels covering the PSF wings."""
        if self.stamp_size is not None:
            size = int(self.stamp_size)
        else:
            size = max(21, int(round(5.0 * float(fwhm))))
        if size < 7:
            raise ValueError(f"stamp_size must be at least 7 pixels; got {size}.")
        if size % 2 == 0:
            size += 1
        return size

    def resolve_min_separation(self, fwhm: float) -> float:
        """Return minimum star separation in pixels."""
        if self.min_separation is not None:
            return float(self.min_separation)
        return max(20.0, 4.0 * float(fwhm))


@dataclass
class NeuralPSFConfig:
    """Parameters for Task 4 (Neural spatially varying ePSF & single-pass PSF photometry)."""

    stamp_size: int | None = None
    oversampling: int = 4
    iterations: int = 3
    epochs: int = 250
    learning_rate: float = 1e-3
    channels: int = 32
    max_residual_rms: float = 3.0
    validation_fraction: float = 0.2
    n_boot: int = 50
    grid_size: int = 5
    static_psf: bool = False
    device: str | None = None
    seed: int = 42
    grouping_radius_fwhm_mult: float = 2.0
    fit_box_fwhm_mult: float = 2.5
    max_group_size: int = 8
    fitter_maxiters: int = 200
    fit_all_sources: bool = True
    min_fit_snr: float = 1.0
    zero_point: float = 25.0

    def __post_init__(self) -> None:
        if self.oversampling < 1:
            raise ValueError("oversampling must be >= 1.")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.n_boot < 0:
            raise ValueError("n_boot must be >= 0.")
        if self.max_group_size < 1:
            raise ValueError("max_group_size must be >= 1.")
        if self.fitter_maxiters < 1:
            raise ValueError("fitter_maxiters must be >= 1.")
        if not math.isfinite(self.min_fit_snr) or self.min_fit_snr < 0.0:
            raise ValueError("min_fit_snr must be finite and >= 0.")
        if not math.isfinite(self.validation_fraction) or not (
            0.0 <= self.validation_fraction < 1.0
        ):
            raise ValueError(
                f"validation_fraction must be in [0.0, 1.0); got {self.validation_fraction}."
            )
        if self.grid_size < 2 and not self.static_psf:
            raise ValueError("grid_size must be >= 2 for GriddedPSFModel.")


@dataclass
class AllstarConfig:
    """Parameters for Task 5 (ALLSTAR iterative group fit & subtraction)."""

    niters: int = 3
    grouping_radius_fwhm_mult: float = 2.0
    fit_box_fwhm_mult: float = 2.5
    aperture_radius_fwhm_mult: float = 1.5
    local_sky: bool = True
    min_separation_fwhm: float = 0.75
    finder_type: str = "iraf"
    max_group_size: int = 8
    fitter_maxiters: int = 200
    min_fit_snr: float = 1.0
    min_nonconv_snr: float = 5.0
    max_nonconv_chi: float = 5.0
    annulus_r_in_fwhm_mult: float = 4.0
    annulus_r_in_offset: float = 1.0
    annulus_r_out_fwhm_mult: float = 4.0
    annulus_r_out_offset: float = 10.0
    zero_point: float = 25.0

    def resolve_annulus_radii(
        self, fwhm: float, aperture_radius: float | None = None
    ) -> tuple[float, float]:
        """Return inner and outer sky annulus radii in pixels for local sky estimation."""
        clearance = (
            float(aperture_radius)
            if aperture_radius is not None
            else float(self.aperture_radius_fwhm_mult) * float(fwhm)
        )
        return _resolve_sky_annulus_radii(
            fwhm=fwhm,
            aperture_radius=clearance,
            r_in_fwhm_mult=self.annulus_r_in_fwhm_mult,
            r_in_offset=self.annulus_r_in_offset,
            r_out_fwhm_mult=self.annulus_r_out_fwhm_mult,
            r_out_offset=self.annulus_r_out_offset,
        )

    def __post_init__(self) -> None:
        if self.niters < 1:
            raise ValueError("allstar niters must be >= 1.")
        if self.max_group_size < 1:
            raise ValueError("max_group_size must be >= 1.")
        if self.fitter_maxiters < 1:
            raise ValueError("fitter_maxiters must be >= 1.")
        if not math.isfinite(self.min_fit_snr) or self.min_fit_snr < 0.0:
            raise ValueError("min_fit_snr must be finite and >= 0.")
        if not math.isfinite(self.min_nonconv_snr) or self.min_nonconv_snr < 0.0:
            raise ValueError(
                f"min_nonconv_snr must be finite and >= 0; got {self.min_nonconv_snr}."
            )
        if not math.isfinite(self.max_nonconv_chi) or self.max_nonconv_chi <= 0.0:
            raise ValueError(
                f"max_nonconv_chi must be finite and > 0; got {self.max_nonconv_chi}."
            )
        if self.finder_type not in VALID_FINDERS:
            raise ValueError(
                f"Unsupported finder_type={self.finder_type!r}; choose from {VALID_FINDERS}."
            )
        if not math.isfinite(self.min_separation_fwhm) or self.min_separation_fwhm < 0.0:
            raise ValueError(
                f"min_separation_fwhm must be finite and >= 0; got {self.min_separation_fwhm}."
            )


@dataclass
class ApcorrConfig:
    """Parameters for Task 6 (Curve-of-Growth & Aperture Correction)."""

    enabled: bool = True
    cog_radii_mults: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    ref_radius_mult: float | None = None
    auto_plateau: bool = False
    plateau_tol_mag: float = 0.005
    target: str = "total"
    neighbor_pad_px: float = 2.0
    min_snr: float = 5.0
    sigma_clip: float = 3.0

    def __post_init__(self) -> None:
        if self.target not in VALID_APCORR_TARGETS:
            raise ValueError(
                f"Unsupported apcorr target={self.target!r}; choose from {VALID_APCORR_TARGETS}."
            )
        if not self.cog_radii_mults:
            raise ValueError("cog_radii_mults must be non-empty.")
        if any((not math.isfinite(m)) or m <= 0 for m in self.cog_radii_mults):
            raise ValueError("All cog_radii_mults entries must be finite and positive.")
        if self.ref_radius_mult is not None and (
            not math.isfinite(self.ref_radius_mult) or self.ref_radius_mult <= 0
        ):
            raise ValueError(
                f"ref_radius_mult must be finite and positive; got {self.ref_radius_mult}."
            )
        if not math.isfinite(self.sigma_clip) or self.sigma_clip <= 0:
            raise ValueError(f"sigma_clip must be finite and positive; got {self.sigma_clip}.")
        if not math.isfinite(self.plateau_tol_mag) or self.plateau_tol_mag <= 0:
            raise ValueError(
                f"plateau_tol_mag must be finite and positive; got {self.plateau_tol_mag}."
            )
        if not math.isfinite(self.neighbor_pad_px) or self.neighbor_pad_px < 0:
            raise ValueError(
                f"neighbor_pad_px must be finite and non-negative; got {self.neighbor_pad_px}."
            )
        if not math.isfinite(self.min_snr) or self.min_snr < 0:
            raise ValueError(f"min_snr must be finite and non-negative; got {self.min_snr}.")

    def validate_against_aperture(self, fwhm: float, aperture_radius: float) -> None:
        """Validate that total-mode CoG radii reach at least the configured PHOT aperture."""
        if self.target != "total":
            return
        mult_set = {float(m) for m in self.cog_radii_mults if m > 0}
        if self.ref_radius_mult is not None:
            mult_set.add(float(self.ref_radius_mult))
        radii_mults = sorted(mult_set)
        if not radii_mults:
            raise ValueError("cog_radii_mults must contain at least one positive multiplier.")
        radii_px = [m * float(fwhm) for m in radii_mults]
        if self.ref_radius_mult is not None:
            cand_idx = min(
                range(len(radii_mults)),
                key=lambda i: abs(radii_mults[i] - float(self.ref_radius_mult)),
            )
            if radii_px[cand_idx] < float(aperture_radius) - 1e-6:
                raise ValueError(
                    f"CoG reference radius ({radii_px[cand_idx]:.2f} px) is smaller than PHOT "
                    f"aperture ({aperture_radius:.2f} px); increase --apcorr-ref-mult or "
                    "omit it to use an eligible grid radius."
                )
        elif max(radii_px) < float(aperture_radius) - 1e-6:
            raise ValueError(
                f"Maximum CoG radius ({max(radii_px):.2f} px) is smaller than PHOT "
                f"aperture ({aperture_radius:.2f} px); extend --cog-radii-mults."
            )


_DEFAULT_APCORR_SENTINEL: Any = object()


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all DAOPHOT workflow stages."""

    auto_params: AutoParamsConfig = field(default_factory=AutoParamsConfig)
    find: FindConfig = field(default_factory=FindConfig)
    phot: PhotConfig = field(default_factory=PhotConfig)
    pick: PickConfig = field(default_factory=PickConfig)
    psf: NeuralPSFConfig = field(default_factory=NeuralPSFConfig)
    allstar: AllstarConfig = field(default_factory=AllstarConfig)
    apcorr: ApcorrConfig = field(default_factory=lambda: _DEFAULT_APCORR_SENTINEL)
    stop_after: str = "allstar"
    log_file: str | None = None
    verbose: bool = True

    def __post_init__(self) -> None:
        if self.stop_after not in VALID_STOP_STAGES:
            raise ValueError(
                f"Unsupported stop_after={self.stop_after!r}; choose from {VALID_STOP_STAGES}."
            )
        if self.apcorr is _DEFAULT_APCORR_SENTINEL:
            self.apcorr = ApcorrConfig(enabled=(self.stop_after == "allstar"))
        if self.stop_after in ("find", "pick", "psf") and self.apcorr.enabled:
            raise ValueError(f"apcorr cannot be enabled with stop_after={self.stop_after!r}.")
        if self.stop_after == "phot" and self.apcorr.enabled and self.apcorr.target == "allstar":
            raise ValueError("apcorr target='allstar' cannot be used with stop_after='phot'.")
