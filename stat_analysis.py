import os
import tkinter as tk
from tkinter import filedialog
import warnings

from scipy.stats import pearsonr, spearmanr
from scipy.signal import correlate
from sklearn.metrics import roc_auc_score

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

    def compare_with_emotiv_metric(self, custom_metric, emotiv_metric):
        """
        Confronto tra due vettori continui (Custom vs Emotiv) nel range [0, 1].
        Include l'interpretazione testuale delle correlazioni e del ritardo.
        """
        pearson_corr, p_val_pearson = pearsonr(custom_metric, emotiv_metric)
        spearman_corr, p_val_spearman = spearmanr(custom_metric, emotiv_metric)

        # Calcolo della Cross-Correlazione (CCF) per individuare latenze/ritardi
        custom_norm = custom_metric - np.mean(custom_metric)
        emotiv_norm = emotiv_metric - np.mean(emotiv_metric)
        ccf = correlate(custom_norm, emotiv_norm, mode='full')

        lags = np.arange(-len(custom_metric) + 1, len(custom_metric))
        optimal_lag = lags[np.argmax(ccf)]

        # Funzione interna di utilità per interpretare la correlazione
        def interpret_correlation(val):
            if pd.isna(val): return "N/D"
            if val >= 0.7:
                return "Forte positiva"
            elif val >= 0.3:
                return "Moderata positiva"
            elif val > -0.3:
                return "Debole/Assente"
            elif val > -0.7:
                return "Moderata negativa"
            else:
                return "Forte negativa"

        # Interpretazione del ritardo
        if optimal_lag == 0:
            lag_trend = "Sincronizzato"
        elif optimal_lag < 0:
            lag_trend = f"Anticipa ({abs(optimal_lag)} campioni)"
        else:
            lag_trend = f"Ritarda ({optimal_lag} campioni)"

        return {
            'pearson_r': pearson_corr,
            'Pearson_Trend': interpret_correlation(pearson_corr),
            'spearman_rho': spearman_corr,
            'Spearman_Trend': interpret_correlation(spearman_corr),
            'optimal_lag_samples': optimal_lag,
            'Lag_Trend': lag_trend
        }

    def compare_with_network(self, custom_metric, nn_labels):
        """
        Analisi ROC-AUC in modalità One-vs-Rest tra un vettore continuo [0, 1]
        e i livelli discreti predetti dalla rete neurale. Restituisce l'AUC grezza
        e l'interpretazione del trend.
        """
        classes = np.unique(nn_labels)
        auc_scores = {}

        for c in classes:
            # Binarizzazione per l'approccio One-vs-Rest
            binary_labels = (nn_labels == c).astype(int)

            # Il valore continuo funge da predittore (calcolo dell'AUC grezza)
            auc = roc_auc_score(binary_labels, custom_metric)

            # Interpretazione della direzionalità e della forza
            if auc >= 0.7:
                trend = "Aumenta (Forte)"
            elif auc >= 0.6:
                trend = "Aumenta (Moderato)"
            elif auc <= 0.3:
                trend = "Diminuisce (Forte)"
            elif auc <= 0.4:
                trend = "Diminuisce (Moderato)"
            else:
                trend = "Non discriminante"

            auc_scores[f'Class_{c}_vs_Rest_RawAUC'] = auc
            auc_scores[f'Class_{c}_Trend'] = trend

        return auc_scores


EXPECTED_FILES = {
    'baseline_open': {'bp': 'baseline_open_bp.csv', 'ratio': 'baseline_open_ratio.csv'},
    'baseline_closed': {'bp': 'baseline_closed_bp.csv', 'ratio': 'baseline_closed_ratio.csv'},
    'stroop': {'bp': 'stroop_bp.csv', 'ratio': 'stroop_ratio.csv'},
    'sart': {'bp': 'sart_bp.csv', 'ratio': 'sart_ratio.csv'},
    'arithmetic': {'bp': 'arithmetic_bp.csv', 'ratio': 'arithmetic_ratio.csv'}
    # 'nextmind': {'bp': 'nextmind_bp.csv', 'ratio': 'nextmind_ratio.csv'}
}

METRIC_FILES = {
    'stroop': {
        'cogload': '1_stroop_cognitive_load.csv',
        'stress': '2_stroop_stress.csv',
        'attention': '3_stroop_attention.csv',
    },
    'sart': {
        'cogload': '1_sart_cognitive_load.csv',
        'stress': '2_sart_stress.csv',
        'attention': '3_sart_attention.csv',
    },
    'arithmetic': {
        'cogload': '1_arithmetic_cognitive_load.csv',
        'stress': '2_arithmetic_stress.csv',
        'attention': '3_arithmetic_attention.csv',
    },
    # 'nextmind': {
    #     'cogload': '1_nextmind_cognitive_load.csv',
    #     'stress': '2_nextmind_stress.csv',
    #     'attention': '3_nextmind_attention.csv',
    # }
}


def find_files_in_folder():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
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

    return found_paths, folder_path


def find_metric_files(base_path):
    found_metrics = {task: {'cogload': None, 'stress': None, 'attention': None} for task in METRIC_FILES}
    for dirpath, _, filenames in os.walk(base_path):
        for filename in filenames:
            for task, types in METRIC_FILES.items():
                for ftype, expected_name in types.items():
                    if filename == expected_name:
                        found_metrics[task][ftype] = os.path.join(dirpath, filename)
    return found_metrics


def main_1():
    files, dirpath = find_files_in_folder()
    if not files:
        return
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

        for tk_ in tasks:
            df_tk_bp = pd.read_csv(files[tk_]['bp'])
            df_tk_ratio = pd.read_csv(files[tk_]['ratio'])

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
                    'Task': tk_,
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
                    'Task': tk_,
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
    out_path=os.path.join(dirpath, "ANALYSIS_CORR")
    os.makedirs(out_path, exist_ok=True)
    df_results.to_csv(os.path.join(out_path, "statistical_comparison_results.csv"), index=False)

    significant = df_results[df_results['Significant'] == True]
    print(f"Totale confronti eseguiti: {len(df_results)}")
    print(f"Confronti statisticamente significativi (p < 0.05): {len(significant)}")
    print("\nPrime righe dei risultati significativi:")
    print(significant[['Baseline', 'Task', 'Metric', 'p_value', 'Trend']].head(20).to_string())


def main_2():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    emotiv_path = filedialog.askopenfilename(title="Seleziona il file Emotiv (.pm.bp.csv)")
    if not emotiv_path: return

    sam40_path = filedialog.askopenfilename(title="Seleziona il file Inferenza SAM40 (Stress)")
    if not sam40_path: return

    stew_path = filedialog.askopenfilename(title="Seleziona il file Inferenza STEW (Cognitive Load)")
    if not stew_path: return

    base_dir = os.path.dirname(emotiv_path)

    # Creazione della cartella 'comparison' nella directory del file Emotiv
    comparison_dir = os.path.join(base_dir, 'ANALYSIS_CORR')
    os.makedirs(comparison_dir, exist_ok=True)

    metrics_dict = find_metric_files(base_dir)

    df_emotiv = pd.read_csv(emotiv_path, skiprows=1)
    df_sam40 = pd.read_csv(sam40_path)
    df_stew = pd.read_csv(stew_path)

    validator = Statistics(alpha=0.05)
    results = []

    for task, types in metrics_dict.items():
        for mtype, mpath in types.items():
            if mpath is None:
                continue

            df_metric = pd.read_csv(mpath)
            metric_cols = df_metric.columns[5:]

            for col in metric_cols:
                custom_metric = df_metric[col].dropna().values
                if len(custom_metric) < 2:
                    continue

                if mtype == 'attention':
                    emotiv_ref = df_emotiv['PM.Attention.Scaled'].dropna().values
                    min_len = min(len(custom_metric), len(emotiv_ref))

                    if min_len < 2:
                        continue
                    res = validator.compare_with_emotiv_metric(custom_metric[:min_len], emotiv_ref[:min_len])
                    results.append({
                        'Task': task, 'Metric_Type': mtype, 'Column': col,
                        'Reference': 'Emotiv_PM.Attention.Scaled',
                        'Comparison_Type': 'compare_with_emotiv_metric',
                        **res
                    })

                elif mtype == 'stress':
                    emotiv_ref = df_emotiv['PM.CognitiveStress.Scaled'].dropna().values
                    min_len_emotiv = min(len(custom_metric), len(emotiv_ref))
                    if min_len_emotiv < 2:
                        print(f"[SKIP] {task} / {mtype} / {col}: too few samples "
                              f"(custom={len(custom_metric)}, emotiv={len(emotiv_ref)})")
                        continue
                    res_emotiv = validator.compare_with_emotiv_metric(custom_metric[:min_len_emotiv],
                                                                      emotiv_ref[:min_len_emotiv])
                    results.append({
                        'Task': task, 'Metric_Type': mtype, 'Column': col,
                        'Reference': 'Emotiv_PM.CognitiveStress.Scaled',
                        'Comparison_Type': 'compare_with_emotiv_metric',
                        **res_emotiv
                    })

                    sam40_ref = df_sam40['label'].dropna().values
                    min_len_sam40 = min(len(custom_metric), len(sam40_ref))
                    if min_len_sam40 < 2:
                        pass  # or skip with a flag
                    else:
                        res_sam40 = validator.compare_with_network(custom_metric[:min_len_sam40], sam40_ref[:min_len_sam40])
                        results.append({
                            'Task': task, 'Metric_Type': mtype, 'Column': col,
                            'Reference': 'SAM40_label',
                            'Comparison_Type': 'compare_with_network',
                            **res_sam40
                        })

                elif mtype == 'cogload':
                    stew_ref = df_stew['label'].dropna().values
                    min_len_stew = min(len(custom_metric), len(stew_ref))
                    res_stew = validator.compare_with_network(custom_metric[:min_len_stew], stew_ref[:min_len_stew])
                    results.append({
                        'Task': task, 'Metric_Type': mtype, 'Column': col,
                        'Reference': 'STEW_label',
                        'Comparison_Type': 'compare_with_network',
                        **res_stew
                    })

    # Salvataggio del log completo nella cartella 'comparison'
    complete_log_path = os.path.join(comparison_dir, 'metric_comparison_results.csv')
    df_results = pd.DataFrame(results)
    df_results.to_csv(complete_log_path, index=False)
    print(f"Log salvato: {complete_log_path} ({len(df_results)} righe)")

    # Creazione e salvataggio del log filtrato nella cartella 'comparison'
    mask_specific = (
            ((df_results['Task'] == 'stroop') & (df_results['Metric_Type'] == 'stress')) |
            ((df_results['Task'] == 'sart') & (df_results['Metric_Type'] == 'attention')) |
            ((df_results['Task'] == 'arithmetic') & (df_results['Metric_Type'] == 'cogload'))
    )
    df_specific = df_results[mask_specific]

    specific_log_path = os.path.join(comparison_dir, 'metric_comparison_results_specific.csv')
    df_specific.to_csv(specific_log_path, index=False)
    print(f"Log specifico salvato: {specific_log_path} ({len(df_specific)} righe)")


if __name__ == "__main__":
    print("Seleziona quale operazione eseguire:")
    print("1 - Confronto baseline/task raw")
    print("2 - Confronto file metriche con Emotiv e Inferenza Reti (SAM40/STEW)")

    scelta = input("Scelta (1 o 2): ")
    if scelta == '1':
        main_1()
    elif scelta == '2':
        main_2()
    else:
        print("Scelta non riconosciuta.")