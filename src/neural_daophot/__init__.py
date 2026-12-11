"""Automated stellar photometry mirroring IRAF DAOPHOT with a neural-regularized ePSF."""

from __future__ import annotations

from neural_daophot.config import (
    AllstarConfig,
    ApcorrConfig,
    AutoParamsConfig,
    FindConfig,
    NeuralPSFConfig,
    PhotConfig,
    PickConfig,
    PipelineConfig,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AllstarConfig",
    "ApcorrConfig",
    "AutoParamsConfig",
    "FindConfig",
    "NeuralPSFConfig",
    "PhotConfig",
    "PickConfig",
    "PipelineConfig",
]
