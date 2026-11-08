import numpy as np

from .. import CONSTANTS as cst

class Variations:
    """Calculates variations relative to baseline (ERD/ERS, log dB, or standardized z-score)."""

    @staticmethod
    def calculate_variation(baseline_m, current_value,
                            baseline_s=None,
                            get_std_variation=None,
                            get_log_variation=None):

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
