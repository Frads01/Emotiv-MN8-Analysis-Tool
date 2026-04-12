from . import *

class Variations:
    """Calcola variazioni rispetto alla baseline (default: ERDS)"""

    @staticmethod
    def calculate_variation(baseline_m, current_value,
                            baseline_s=None,
                            get_std_variation=cst.USE_STD_FOR_VARIATION,
                            get_log_variation=cst.USE_LOG_FOR_VARIATION):  # <-- aggiungi flag

        if get_log_variation is True and get_std_variation is True:
            raise ValueError("Variation cannot be both log and std")

        if get_log_variation:
            # print("Log Variation")
            safe_current = max(current_value, 1e-12)
            safe_baseline = max(baseline_m, 1e-12)
            return float(10 * np.log10(safe_current / safe_baseline))

        if get_std_variation and baseline_s is not None and baseline_s > 1e-12:
            # print("Std Variation")
            return float((current_value - baseline_m) / baseline_s)

        if abs(baseline_m) < 1e-12:
            raise ValueError("Mean/median is zero.")

        # print("% Variation")
        return float(((current_value - baseline_m) / baseline_m) * 100)