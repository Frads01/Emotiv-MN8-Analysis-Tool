"""Baseline-relative variations of EEG metrics."""

import numpy as np

from .. import CONSTANTS as cst

class Variations:
    """Calculates variations relative to baseline (ERD/ERS, log dB, or standardized z-score)."""

    @staticmethod
    def calculate_variation(baseline_m, current_value,
                            baseline_s=None,
                            get_std_variation=None,
                            get_log_variation=None):
        """Change of ``current_value`` with respect to the baseline.

        Exactly one of three formulas is used:

        - z-score: ``(current - mean) / std`` if ``get_std_variation``;
        - decibels: ``10 * log10(current / mean)`` if ``get_log_variation``
          (falls back to the plain difference when a value is not positive);
        - otherwise percentage change (ERD/ERS): ``current / mean * 100 - 100``.

        Args:
            baseline_m: baseline mean.
            current_value: value to compare with the baseline.
            baseline_s: baseline standard deviation (z-score only); values
                that are missing or not positive are replaced by ``1e-12``.
            get_std_variation: defaults to ``cst.USE_STD_FOR_VARIATION``.
            get_log_variation: defaults to ``cst.USE_LOG_FOR_VARIATION``.

        Returns:
            float: the variation.

        Raises:
            ValueError: if both log and std variations are requested.
        """
        if get_std_variation is None:
            get_std_variation = cst.USE_STD_FOR_VARIATION
        if get_log_variation is None:
            get_log_variation = cst.USE_LOG_FOR_VARIATION

        if get_log_variation is True and get_std_variation is True:
            raise ValueError("Variation cannot be both log and std")

        safe_s = max(baseline_s, 1e-12) if (baseline_s is not None and np.isfinite(baseline_s) and baseline_s > 0) else 1e-12

        if get_log_variation:
            # Log requires strictly positive values > 0; fall back to linear difference if non-positive
            if current_value > 0 and baseline_m > 0:
                safe_current = max(current_value, 1e-12)
                safe_m = max(baseline_m, 1e-12)
                return float(10 * np.log10(safe_current / safe_m))
            else:
                return float(current_value - baseline_m)

        if get_std_variation:
            return float((current_value - baseline_m) / safe_s)

        if baseline_m != 0:
            return float((current_value / baseline_m) * 100) - 100
        return float(current_value)
