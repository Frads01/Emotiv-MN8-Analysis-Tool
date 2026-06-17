"""Processing package for EEG loading, filtering, segmentation, and checks."""

from .data_loader import DataManager
from .mne_processing import MNEProcessing
from .validator import verify_signal_integrity

__all__ = [
    "DataManager",
    "MNEProcessing",
    "verify_signal_integrity",
]
