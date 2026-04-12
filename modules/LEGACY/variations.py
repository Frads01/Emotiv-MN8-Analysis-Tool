from . import *

class Variations:
    """Calcola variazioni rispetto alla baseline (default: ERDS)"""

    @staticmethod
    def calculate_variation(baseline_m, current_value,
                            baseline_s=None,
                            get_std_variation=cst.USE_STD_FOR_VARIATION,
                            get_log_variation=cst.USE_LOG_FOR_VARIATION,
                            is_ratio=False):  # <-- aggiungi flag

        # Log-ratio + normalizzazione per IQR baseline
        safe_current = max(current_value, 1e-12)
        safe_baseline = max(baseline_m, 1e-12)
        log_var = np.log(safe_current / safe_baseline)

        if baseline_s is not None and baseline_s > 1e-9:
            return float(log_var / baseline_s)
        return float(log_var)