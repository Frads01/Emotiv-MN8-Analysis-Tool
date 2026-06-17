"""Baseline variation utilities."""

import numpy as np

class Variations:
    """Calculate log variations from baseline values."""

    @staticmethod
    def calculate_variation(baseline_m, current_value, baseline_s=None):
        """Return dB variation: 10 * log10(current / baseline)."""
        safe_current = max(current_value, 1e-12)
        safe_m = max(baseline_m, 1e-12)
        return float(10 * np.log10(safe_current / safe_m))
