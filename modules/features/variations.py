from . import *

class Variations:
    """Calcola variazioni rispetto alla baseline (ERD/ERS)."""

    @staticmethod
    def calculate_variation(baseline_mean, current_value, baseline_std=None,
                            is_std=cst.USE_STD_FOR_VARIATION,
                            is_log=cst.IS_LOG):
        if is_log:
            safe_current = max(current_value, 1e-12)
            safe_baseline = max(baseline_mean, 1e-12)
            return float(10 * np.log10(safe_current / safe_baseline))
        if is_std and baseline_std is not None and baseline_std > 1e-12:
            return float((current_value - baseline_mean) / baseline_std)
        if abs(baseline_mean) < 1e-12:
            return np.nan
        return float(((current_value - baseline_mean) / baseline_mean) * 100)