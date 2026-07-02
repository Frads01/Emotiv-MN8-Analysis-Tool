from . import *

class Variations:
    """Calcola variazioni rispetto alla baseline (default: ERDS)"""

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

        safe_s = max(baseline_s, 1e-12)
        safe_current = max(current_value, 1e-12)
        safe_m = max(baseline_m, 1e-12)

        # ----------------------------------------

        if get_log_variation:
            # print("Log Variation")
            return float(10 * np.log10(safe_current / safe_m))

        if get_std_variation:
            # print("Std Variation")
            return float((safe_current - safe_m) / safe_s)

        # print("ERDS Variation")
        # return float(((safe_current - safe_m) / safe_m) * 100)

        # print("% Variation (= ERDS Variation?)")
        return float((safe_current / safe_m) * 100) - 100
