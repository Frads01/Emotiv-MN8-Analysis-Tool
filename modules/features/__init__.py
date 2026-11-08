"""
modules.features
================
EEG feature extraction from MNE epochs.

It contains three computation classes and the high-level functions that
combine them:

- :class:`Bandpower` - band powers per channel (theta, alpha, betaL, betaH).
- :class:`Indexes` - cognitive indexes derived from the bands (tli, btr, ei, bar).
- :class:`Variations` - change of a metric with respect to the baseline, as a
  percentage, in decibels or in standard deviations.

The functions in ``utils`` are the entry point used by ``MAIN.py``:
``calculate_task_data`` for the whole block, ``calculate_bp_only`` and
``calculate_ratios_and_stats`` for the two separate steps,
``global_winsorize_bands`` to clip extreme values and
``calculate_task_variations_from_baseline`` for the variations.

This file only exposes the public interface of the package. It does not import
libraries on behalf of the submodules: each one declares its own dependencies.
"""

from .bandpowers import Bandpower
from .indexes import Indexes
from .variations import Variations
from .utils import (
    STAT_KEYS,
    calculate_bp_only,
    calculate_ratios_and_stats,
    calculate_task_data,
    calculate_task_variations_from_baseline,
    global_winsorize_bands,
    is_epoch_in_valid_infos,
)

__all__ = [
    "Bandpower",
    "Indexes",
    "Variations",
    "STAT_KEYS",
    "calculate_bp_only",
    "calculate_ratios_and_stats",
    "calculate_task_data",
    "calculate_task_variations_from_baseline",
    "global_winsorize_bands",
    "is_epoch_in_valid_infos",
]
