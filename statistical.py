import os
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.anova import AnovaRM


class Statistics:
    def __init__(self, alpha=0.05):
        self.alpha = alpha

    def check_normality(self, data):
        stat, p_value = stats.shapiro(data)
        is_normal = p_value > self.alpha
        return stat, p_value, is_normal

    def compare_conditions(self, baseline_data, task_data, is_normal):
        if is_normal:
            stat, p_value = stats.ttest_rel(baseline_data, task_data)
            test_name = "Paired t-test"
        else:
            stat, p_value = stats.wilcoxon(baseline_data, task_data)
            test_name = "Wilcoxon signed-rank test"

        is_significant = p_value < self.alpha
        return test_name, stat, p_value, is_significant

    def compare_multiple_conditions(self, data_list, is_normal, design='intra'):
        """
        Confronta simultaneamente 3 o più gruppi.

        Args:
            data_list: Lista di array NumPy o liste, una per ogni condizione.
            is_normal: Booleano derivante dal test di normalità globale.
            design: 'intra' per campioni indipendenti (epoche intra-soggetto),
                    'inter' per misure ripetute (valori aggregati inter-soggetto).
        """
        if design == 'intra':
            if is_normal:
                stat, p_value = stats.f_oneway(*data_list)
                test_name = "ANOVA One-Way"
            else:
                stat, p_value = stats.kruskal(*data_list)
                test_name = "Kruskal-Wallis"

        elif design == 'inter':
            # Controllo strutturale: le misure ripetute esigono appaiamento esatto
            lengths = [len(d) for d in data_list]
            if len(set(lengths)) > 1:
                raise ValueError(
                    "Design 'inter': tutte le condizioni devono avere lo stesso numero di campioni (soggetti).")

            if is_normal:
                # Trasformazione da formato wide a formato long per AnovaRM
                df_data = []
                for cond_idx, cond_data in enumerate(data_list):
                    for subj_idx, val in enumerate(cond_data):
                        df_data.append({'subject': subj_idx, 'condition': cond_idx, 'value': val})

                df_rm = pd.DataFrame(df_data)

                aovrm = AnovaRM(df_rm, depvar='value', subject='subject', within=['condition'])
                res = aovrm.fit()

                stat = float(res.anova_table['F Value'].iloc[0])
                p_value = float(res.anova_table['Pr > F'].iloc[0])
                test_name = "Repeated Measures ANOVA"
            else:
                stat, p_value = stats.friedmanchisquare(*data_list)
                test_name = "Friedman Test"
        else:
            raise ValueError("Il parametro 'design' deve essere 'intra' o 'inter'.")

        is_significant = p_value < self.alpha
        return test_name, stat, p_value, is_significant

    def calculate_correlation(self, eeg_index_data, behavioral_data, is_normal):
        if is_normal:
            stat, p_value = stats.pearsonr(eeg_index_data, behavioral_data)
            test_name = "Pearson"
        else:
            stat, p_value = stats.spearmanr(eeg_index_data, behavioral_data)
            test_name = "Spearman"

        is_significant = p_value < self.alpha
        return test_name, stat, p_value, is_significant

    def evaluate_protocol_correlations(self, eeg_task_data, rt_data, error_rate_data, is_normal):
        rt_test, rt_stat, rt_p, rt_sig = self.calculate_correlation(eeg_task_data, rt_data, is_normal)

        err_test, err_stat, err_p, err_sig = self.calculate_correlation(eeg_task_data, error_rate_data, is_normal)

        return {
            "reaction_time": {"test": rt_test, "stat": rt_stat, "p_value": rt_p, "significant": rt_sig},
            "error_rate": {"test": err_test, "stat": err_stat, "p_value": err_p, "significant": err_sig}
        }


EXPECTED_FILES = {
    'baseline_open': {'bp': 'baseline_open_bp.csv', 'ratio': 'baseline_open_ratio.csv'},
    'baseline_closed': {'bp': 'baseline_closed_bp.csv', 'ratio': 'baseline_closed_ratio.csv'},
    'stroop': {'bp': 'stroop_bp.csv', 'ratio': 'stroop_ratio.csv'},
    'sart': {'bp': 'sart_bp.csv', 'ratio': 'sart_ratio.csv'},
    'arithmetic': {'bp': 'arithmetic_bp.csv', 'ratio': 'arithmetic_ratio.csv'}
}


def find_files_in_folder():
    root = tk.Tk()
    root.withdraw()
    desktop_path = os.path.join(os.path.expanduser('~'), 'Desktop')

    folder_path = filedialog.askdirectory(
        title="Seleziona la cartella principale del soggetto",
        initialdir=desktop_path
    )

    if not folder_path:
        return None

    # Inizializza la struttura dei risultati copiando le chiavi
    found_paths = {task: {'bp': None, 'ratio': None} for task in EXPECTED_FILES}

    # Ricerca ricorsiva dei file specificati
    for dirpath, _, filenames in os.walk(folder_path):
        for filename in filenames:
            for task, types in EXPECTED_FILES.items():
                for ftype, expected_name in types.items():
                    if filename == expected_name:
                        found_paths[task][ftype] = os.path.join(dirpath, filename)

    return found_paths


if __name__ == "__main__":
    files = find_files_in_folder()
    print(files)

    validator = Statistics(alpha=0.05)

    bp_metrics = [
        'bandpower.T7.theta', 'bandpower.T8.theta',
        'bandpower.T7.alpha', 'bandpower.T8.alpha',
        'bandpower.T7.betaL', 'bandpower.T8.betaL',
        'bandpower.T7.betaH', 'bandpower.T8.betaH'
    ]

    ratio_metrics = [
        'ratios.tli.avg', 'ratios.btr.avg', 'ratios.ei.avg', 'ratios.bar.avg', 'ratios.aa.avg'
    ]

    results = []
    baselines = ['baseline_open', 'baseline_closed']
    tasks = ['stroop', 'sart', 'arithmetic']

    for bl in baselines:
        df_bl_bp = pd.read_csv(files[bl]['bp'])
        df_bl_ratio = pd.read_csv(files[bl]['ratio'])

        for tk in tasks:
            df_tk_bp = pd.read_csv(files[tk]['bp'])
            df_tk_ratio = pd.read_csv(files[tk]['ratio'])

            # Analisi sulle bande di potenza
            for metric in bp_metrics:
                b_data = df_bl_bp[metric].dropna().values
                t_data = df_tk_bp[metric].dropna().values

                min_len = min(len(b_data), len(t_data))
                if min_len < 3:
                    continue

                b_data = b_data[:min_len]
                t_data = t_data[:min_len]

                diff = t_data - b_data
                _, _, is_normal = validator.check_normality(diff)
                test_name, stat, p_val, is_sig = validator.compare_conditions(b_data, t_data, is_normal)

                mean_bl = np.mean(b_data)
                mean_tk = np.mean(t_data)
                trend = "Aumento" if mean_tk > mean_bl else "Diminuzione"

                results.append({
                    'Baseline': bl,
                    'Task': tk,
                    'Type': 'Bandpower',
                    'Metric': metric,
                    'Test': test_name,
                    'p_value': p_val,
                    'Significant': is_sig,
                    'Mean_Baseline': mean_bl,
                    'Mean_Task': mean_tk,
                    'Trend': trend
                })

            # Analisi sui rapporti spettrali
            for metric in ratio_metrics:
                if metric not in df_bl_ratio.columns or metric not in df_tk_ratio.columns:
                    continue

                b_data = df_bl_ratio[metric].dropna().values
                t_data = df_tk_ratio[metric].dropna().values

                min_len = min(len(b_data), len(t_data))
                if min_len < 3:
                    continue

                b_data = b_data[:min_len]
                t_data = t_data[:min_len]

                diff = t_data - b_data
                _, _, is_normal = validator.check_normality(diff)
                test_name, stat, p_val, is_sig = validator.compare_conditions(b_data, t_data, is_normal)

                mean_bl = np.mean(b_data)
                mean_tk = np.mean(t_data)
                trend = "Aumento" if mean_tk > mean_bl else "Diminuzione"

                results.append({
                    'Baseline': bl,
                    'Task': tk,
                    'Type': 'Ratio',
                    'Metric': metric,
                    'Test': test_name,
                    'p_value': p_val,
                    'Significant': is_sig,
                    'Mean_Baseline': mean_bl,
                    'Mean_Task': mean_tk,
                    'Trend': trend
                })

    df_results = pd.DataFrame(results)
    df_results.to_csv('statistical_comparison_results.csv', index=False)

    significant = df_results[df_results['Significant'] == True]
    print(f"Totale confronti eseguiti: {len(df_results)}")
    print(f"Confronti statisticamente significativi (p < 0.05): {len(significant)}")
    print("\nPrime righe dei risultati significativi:")
    print(significant[['Baseline', 'Task', 'Metric', 'p_value', 'Trend']].head(20).to_string())
