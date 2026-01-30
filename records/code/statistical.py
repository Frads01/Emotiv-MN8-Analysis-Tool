import numpy as np
import scipy.stats as stats

class Statistics:
    def __init__(self):
        pass


    def z_score_normalize(self, df, baseline_stats):
        mean = baseline_stats[0]
        variance = baseline_stats[1]
        std_dev = np.sqrt(variance)

        normalized_data = (df - mean) / std_dev

        return normalized_data


    def spearman_corr(self, df, reaction_times):
        stats = stats.spearmanr(df, reaction_times)