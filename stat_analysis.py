import os
import tkinter as tk
from tkinter import filedialog
import warnings

from scipy.stats import pearsonr, spearmanr
from scipy.signal import correlate
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

import pandas as pd
import CONSTANTS as cst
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


# ---------------------------------------------------------------------------
# CONFIGURAZIONE ANALISI STATISTICA
# ---------------------------------------------------------------------------
# Se True: main_1 lavora sulle variazioni % change (task già centrato su 0)
#          → test one-sample vs 0 (Wilcoxon) o t-test one-sample
# Se False (default): main_1 lavora sui valori raw BP/ratio
#          → test two-sample paired baseline vs task
# I due approcci sono statisticamente equivalenti con Wilcoxon,
# ma lavorare sulle variazioni è più coerente con il resto della pipeline.
STAT_USE_VARIATIONS = False

EXPECTED_FILES = {
    'baseline_open': {'bp': 'baseline_open_bp.csv', 'ratio': 'baseline_open_ratio.csv'},
    'baseline_closed': {'bp': 'baseline_closed_bp.csv', 'ratio': 'baseline_closed_ratio.csv'},
    'stroop': {'bp': 'stroop_bp.csv', 'ratio': 'stroop_ratio.csv'},
    'sart': {'bp': 'sart_bp.csv', 'ratio': 'sart_ratio.csv'},
    'arithmetic': {'bp': 'arithmetic_bp.csv', 'ratio': 'arithmetic_ratio.csv'}
    # 'nextmind': {'bp': 'nextmind_bp.csv', 'ratio': 'nextmind_ratio.csv'}
}

# File variazioni (usati se STAT_USE_VARIATIONS=True)
VARIATION_FILES = {
    'stroop':     {'bp': 'stroop_variations.csv',     'ratio': 'stroop_variations.csv'},
    'sart':       {'bp': 'sart_variations.csv',       'ratio': 'sart_variations.csv'},
    'arithmetic': {'bp': 'arithmetic_variations.csv', 'ratio': 'arithmetic_variations.csv'},
}

# Prefissi colonne nelle variazioni
VAR_BP_PREFIX    = 'bp.'      # es. bp.T7.theta
VAR_RATIO_PREFIX = 'ratio.'   # es. ratio.avg.tli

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


def compute_adaptive_thresholds(results_csv_path: str,
                                alpha: float = 0.05,
                                method: str = 'tukey') -> dict:
    """
    Deriva soglie di discretizzazione adattive al soggetto dai risultati di main_1.

    Le soglie sono calcolate sulla distribuzione empirica del *task* per le sole
    metriche risultate statisticamente significative (p < alpha). Per le metriche
    non significative viene restituito None: il plotter può usare un fallback
    (es. ±0.5 SD baseline) o non mostrare soglie.

    Parametri
    ----------
    results_csv_path : percorso al CSV prodotto da main_1
                       ('statistical_comparison_results.csv')
    alpha            : soglia di significatività (default 0.05)
    method           : strategia di calcolo delle soglie
                       'tukey'    → Q1/Q3 ± 1.5*IQR  (Tukey 1977, boxplot fences)
                       'quartile' → Q1/Q3 senza estensione IQR
                       'sigma'    → mean ± 0.5*std  e  mean ± 1.5*std

    Returns
    -------
    dict con struttura:
        {
          'tli':   {'low': float, 'mid_low': float, 'mid_high': float, 'high': float,
                    'method': str, 'significant': bool, 'task': str, 'direction': str},
          'theta': { ... },
          ...
        }

    Le 4 soglie delimitano 5 zone (very_low | low | neutral | high | very_high)
    coerentemente con i label già definiti in plotter.py.

    Uso tipico
    ----------
        thresholds = compute_adaptive_thresholds('ANALYSIS_CORR/statistical_comparison_results.csv')
        # → passa a plotter come parametro di configurazione per la sessione
    """
    df = pd.read_csv(results_csv_path)

    # Normalizza nomi colonne (rimuove spazi accidentali)
    df.columns = df.columns.str.strip()

    # Controlla che le colonne essenziali esistano
    required = {'Metric', 'p_value', 'Significant', 'Mean_Baseline', 'Mean_Task', 'Trend', 'Task'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV: {missing}")

    thresholds = {}

    # Raggruppa per metrica: se la stessa metrica appare in più task/baseline,
    # usa il confronto con p più basso (test più conservativo superato)
    for metric, grp in df.groupby('Metric'):
        # Prendi la riga con p_value minore tra quelle significative
        sig_rows = grp[grp['p_value'] < alpha]
        if sig_rows.empty:
            # Metrica non significativa in nessun confronto
            thresholds[metric] = {
                'low': None, 'mid_low': None, 'mid_high': None, 'high': None,
                'method': method, 'significant': False,
                'task': None, 'direction': None, 'p_value': float(grp['p_value'].min())
            }
            continue

        best = sig_rows.loc[sig_rows['p_value'].idxmin()]

        mean_task = float(best['Mean_Task'])
        mean_bl   = float(best['Mean_Baseline'])
        direction = str(best['Trend'])   # 'Aumento' | 'Diminuzione'
        task_name = str(best['Task'])
        p_val     = float(best['p_value'])

        # ----------------------------------------------------------------
        # Stima std del task dalla colonna Mean_Task.
        # main_1 non salva std per task → usiamo il gruppo per approssimarla
        # come deviazione dei Mean_Task tra i confronti disponibili, oppure
        # fall-back a |mean_task - mean_bl| come proxy della variabilità.
        # Se hai più righe per la stessa metrica, la std è calcolabile.
        # ----------------------------------------------------------------
        if len(grp) > 1:
            std_task = float(grp['Mean_Task'].std(ddof=1))
        else:
            # Proxy: metà della distanza media task-baseline
            std_task = abs(mean_task - mean_bl) / 2.0
            if std_task < 1e-9:
                std_task = abs(mean_task) * 0.2 if abs(mean_task) > 1e-9 else 1.0

        # ----------------------------------------------------------------
        # Calcolo soglie secondo il metodo scelto
        # ----------------------------------------------------------------
        if method == 'tukey':
            # Ricostruisce Q1/Q3 come mean ± 0.674*std (gaussiana)
            # e applica le fences di Tukey: Q1 - 1.5*IQR, Q3 + 1.5*IQR
            Q1 = mean_task - 0.674 * std_task
            Q3 = mean_task + 0.674 * std_task
            IQR = Q3 - Q1
            t_low  = Q1 - 1.5 * IQR   # very_low / low
            t_mlow = Q1                 # low / neutral
            t_mhigh = Q3               # neutral / high
            t_high  = Q3 + 1.5 * IQR  # high / very_high

        elif method == 'quartile':
            Q1 = mean_task - 0.674 * std_task
            Q3 = mean_task + 0.674 * std_task
            t_low   = mean_task - 1.5 * std_task
            t_mlow  = Q1
            t_mhigh = Q3
            t_high  = mean_task + 1.5 * std_task

        elif method == 'sigma':
            t_low   = mean_task - 1.5 * std_task
            t_mlow  = mean_task - 0.5 * std_task
            t_mhigh = mean_task + 0.5 * std_task
            t_high  = mean_task + 1.5 * std_task

        else:
            raise ValueError(f"Metodo '{method}' non riconosciuto. Usa 'tukey', 'quartile' o 'sigma'.")

        thresholds[metric] = {
            'low':      round(t_low,   4),   # very_low  | low
            'mid_low':  round(t_mlow,  4),   # low       | neutral
            'mid_high': round(t_mhigh, 4),   # neutral   | high
            'high':     round(t_high,  4),   # high      | very_high
            'mean_task': round(mean_task, 4),
            'std_task':  round(std_task,  4),
            'method':    method,
            'significant': True,
            'task':      task_name,
            'direction': direction,
            'p_value':   round(p_val, 6),
        }

    # ----------------------------------------------------------------
    # Normalizza i nomi delle metriche per compatibilità con plotter.py
    # es. 'ratios.tli.avg' → 'tli',  'bandpower.T7.theta' → 'theta_T7'
    # ----------------------------------------------------------------
    normalized = {}
    for raw_key, val in thresholds.items():
        key = raw_key.lower().strip()
        if key.startswith('ratios.') and key.endswith('.avg'):
            short = key.replace('ratios.', '').replace('.avg', '')
        elif key.startswith('bandpower.'):
            parts = key.split('.')   # ['bandpower', 'T7', 'theta']
            short = f"{parts[2]}_{parts[1]}" if len(parts) == 3 else key
        else:
            short = key
        normalized[short] = val

    _print_threshold_summary(normalized)
    return normalized


def _print_threshold_summary(thresholds: dict):
    """Stampa una tabella riassuntiva delle soglie calcolate."""
    print("\n" + "=" * 70)
    print("  ADAPTIVE THRESHOLDS SUMMARY")
    print("=" * 70)
    print(f"  {'Metric':<20} {'Sig':>4}  {'p':>8}  {'Dir':<12}  "
          f"{'low':>8} {'mid_l':>8} {'mid_h':>8} {'high':>8}")
    print("-" * 70)
    for metric, t in sorted(thresholds.items()):
        sig_flag = "✓" if t['significant'] else "–"
        p_str    = f"{t['p_value']:.4f}" if t['p_value'] is not None else "  n/a "
        dir_str  = (t['direction'] or '')[:12]
        if t['significant']:
            print(f"  {metric:<20} {sig_flag:>4}  {p_str:>8}  {dir_str:<12}  "
                  f"{t['low']:>8.3f} {t['mid_low']:>8.3f} "
                  f"{t['mid_high']:>8.3f} {t['high']:>8.3f}")
        else:
            print(f"  {metric:<20} {sig_flag:>4}  {p_str:>8}  {'(not significant)':<40}")
    print("=" * 70 + "\n")


def main_1():
    """
    Analisi statistica baseline vs task.

    STAT_USE_VARIATIONS=False (default):
        Confronto paired baseline vs task su valori raw BP e ratio.
        Test: Shapiro → t-test paired / Wilcoxon signed-rank.

    STAT_USE_VARIATIONS=True:
        Analisi one-sample sulle variazioni % change (già centrate su 0 = baseline).
        Test: Shapiro → t-test one-sample vs 0 / Wilcoxon signed-rank vs 0.
        Più coerente con il resto della pipeline (usa gli stessi file variations/).
    """
    use_variations = STAT_USE_VARIATIONS
    files, dirpath = find_files_in_folder()
    if not files:
        return
    print(f"Modalità: {'variazioni % change' if use_variations else 'raw BP/ratio'}")

    validator = Statistics(alpha=getattr(cst, "STAT_ALPHA", 0.05))

    # Nomi colonne — differiscono tra file raw e file variazioni
    if use_variations:
        bp_metrics = [
            'bp.T7.theta', 'bp.T8.theta',
            'bp.T7.alpha', 'bp.T8.alpha',
            'bp.T7.betaL', 'bp.T8.betaL',
            'bp.T7.betaH', 'bp.T8.betaH',
        ]
        ratio_metrics = [
            'ratio.avg.tli', 'ratio.avg.btr',
            'ratio.avg.ei',  'ratio.avg.bar', 'ratio.avg.aa',
        ]
    else:
        bp_metrics = [
            'bandpower.T7.theta', 'bandpower.T8.theta',
            'bandpower.T7.alpha', 'bandpower.T8.alpha',
            'bandpower.T7.betaL', 'bandpower.T8.betaL',
            'bandpower.T7.betaH', 'bandpower.T8.betaH',
        ]
        ratio_metrics = [
            'ratios.tli.avg', 'ratios.btr.avg',
            'ratios.ei.avg',  'ratios.bar.avg', 'ratios.aa.avg',
        ]

    results = []
    tasks = ['stroop', 'sart', 'arithmetic']

    if use_variations:
        # --- Modalità variazioni: one-sample vs 0 ---
        for tk_ in tasks:
            var_path_bp    = VARIATION_FILES.get(tk_, {}).get('bp')
            var_path_ratio = VARIATION_FILES.get(tk_, {}).get('ratio')

            # Cerca i file nella cartella selezionata
            import glob as _glob
            def _find(folder, fname):
                matches = _glob.glob(os.path.join(folder, '**', fname), recursive=True)
                return matches[0] if matches else None

            bp_file    = _find(dirpath, os.path.basename(var_path_bp))    if var_path_bp    else None
            ratio_file = _find(dirpath, os.path.basename(var_path_ratio)) if var_path_ratio else None

            if not bp_file and not ratio_file:
                print(f"[SKIP] {tk_}: nessun file variazioni trovato")
                continue

            for metric, fpath, dtype in (
                    [(m, bp_file,    'Bandpower') for m in bp_metrics   if bp_file]    +
                    [(m, ratio_file, 'Ratio')     for m in ratio_metrics if ratio_file]
            ):
                df_var = pd.read_csv(fpath)
                if metric not in df_var.columns:
                    continue
                data = df_var[metric].dropna().values
                if len(data) < 3:
                    continue

                _, _, is_normal = validator.check_normality(data)

                if is_normal:
                    from scipy.stats import ttest_1samp
                    stat_val, p_val = ttest_1samp(data, popmean=0)
                    test_name = "One-sample t-test"
                else:
                    from scipy.stats import wilcoxon
                    try:
                        stat_val, p_val = wilcoxon(data)
                    except ValueError:
                        continue
                    test_name = "Wilcoxon signed-rank"

                is_sig  = p_val < validator.alpha
                mean_tk = float(np.mean(data))
                trend   = "Aumento" if mean_tk > 0 else "Diminuzione"

                results.append({
                    'Baseline': 'baseline (via % change)',
                    'Task':     tk_,
                    'Type':     dtype,
                    'Metric':   metric,
                    'Test':     test_name,
                    'p_value':  p_val,
                    'Significant': is_sig,
                    'Mean_Baseline': 0.0,   # per costruzione delle variazioni
                    'Mean_Task':     round(mean_tk, 4),
                    'Trend':    trend,
                })

    else:
        # --- Modalità raw: paired baseline vs task ---
        baselines = ['baseline_open', 'baseline_closed']

        for bl in baselines:
            df_bl_bp    = pd.read_csv(files[bl]['bp'])
            df_bl_ratio = pd.read_csv(files[bl]['ratio'])

            for tk_ in tasks:
                df_tk_bp    = pd.read_csv(files[tk_]['bp'])
                df_tk_ratio = pd.read_csv(files[tk_]['ratio'])

                for metric, df_bl, df_tk, dtype in (
                        [(m, df_bl_bp,    df_tk_bp,    'Bandpower') for m in bp_metrics]    +
                        [(m, df_bl_ratio, df_tk_ratio, 'Ratio')     for m in ratio_metrics]
                ):
                    if metric not in df_bl.columns or metric not in df_tk.columns:
                        continue

                    b_data = df_bl[metric].dropna().values
                    t_data = df_tk[metric].dropna().values
                    min_len = min(len(b_data), len(t_data))
                    if min_len < 3:
                        continue

                    b_data, t_data = b_data[:min_len], t_data[:min_len]
                    diff = t_data - b_data
                    _, _, is_normal = validator.check_normality(diff)
                    test_name, stat_val, p_val, is_sig = validator.compare_conditions(
                        b_data, t_data, is_normal)

                    mean_bl = float(np.mean(b_data))
                    mean_tk = float(np.mean(t_data))
                    trend   = "Aumento" if mean_tk > mean_bl else "Diminuzione"

                    results.append({
                        'Baseline':      bl,
                        'Task':          tk_,
                        'Type':          dtype,
                        'Metric':        metric,
                        'Test':          test_name,
                        'p_value':       p_val,
                        'Significant':   is_sig,
                        'Mean_Baseline': round(mean_bl, 4),
                        'Mean_Task':     round(mean_tk, 4),
                        'Trend':         trend,
                    })

    df_results = pd.DataFrame(results)
    out_path = os.path.join(dirpath, "ANALYSIS_CORR")
    os.makedirs(out_path, exist_ok=True)
    df_results.to_csv(os.path.join(out_path, "statistical_comparison_results.csv"), index=False)

    significant = df_results[df_results['Significant'] == True]
    print(f"Totale confronti eseguiti: {len(df_results)}")
    print(f"Confronti statisticamente significativi (p < 0.05): {len(significant)}")
    print("\nPrime righe dei risultati significativi:")
    print(significant[['Task', 'Metric', 'p_value', 'Trend']].head(20).to_string())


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

    validator = Statistics(alpha=getattr(cst, "STAT_ALPHA", 0.05))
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
                    emotiv_ref = df_emotiv['PM.Attention.Raw'].dropna().values
                    min_len = min(len(custom_metric), len(emotiv_ref))

                    if min_len < 2:
                        continue
                    res = validator.compare_with_emotiv_metric(custom_metric[:min_len], emotiv_ref[:min_len])
                    results.append({
                        'Task': task, 'Metric_Type': mtype, 'Column': col,
                        'Reference': 'Emotiv_PM.Attention.Raw',
                        'Comparison_Type': 'compare_with_emotiv_metric',
                        **res
                    })

                elif mtype == 'stress':
                    emotiv_ref = df_emotiv['PM.CognitiveStress.Raw'].dropna().values
                    min_len_emotiv = min(len(custom_metric), len(emotiv_ref))
                    if min_len_emotiv < 2:
                        print(f"[SKIP] {task} / {mtype} / {col}: too few samples "
                              f"(custom={len(custom_metric)}, emotiv={len(emotiv_ref)})")
                        continue
                    res_emotiv = validator.compare_with_emotiv_metric(custom_metric[:min_len_emotiv],
                                                                      emotiv_ref[:min_len_emotiv])
                    results.append({
                        'Task': task, 'Metric_Type': mtype, 'Column': col,
                        'Reference': 'Emotiv_PM.CognitiveStress.Raw',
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
    print("1 - Confronto baseline/task raw  →  statistical_comparison_results.csv")
    print("2 - Confronto file metriche con Emotiv e Inferenza Reti (SAM40/STEW)")
    print("3 - Calcola soglie adattive da statistical_comparison_results.csv")

    scelta = input("Scelta (1 / 2 / 3): ").strip()

    if scelta == '1':
        main_1()

    elif scelta == '2':
        main_2()

    elif scelta == '3':
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)

        csv_path = filedialog.askopenfilename(
            title="Seleziona statistical_comparison_results.csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not csv_path:
            print("Nessun file selezionato.")
        else:
            print("\nMetodo di calcolo soglie:")
            print("  tukey    → Q1/Q3 ± 1.5*IQR  (Tukey 1977) [default]")
            print("  quartile → Q1/Q3 senza estensione")
            print("  sigma    → mean ± 0.5σ  e  mean ± 1.5σ")
            _default_method = getattr(cst, "ADAPTIVE_THRESHOLD_METHOD", "tukey")
            method = input(f"Metodo [invio = {_default_method}]: ").strip() or _default_method

            thresholds = compute_adaptive_thresholds(csv_path, method=method)

            # Salva come JSON nella stessa cartella del CSV
            import json
            out_path = os.path.join(os.path.dirname(csv_path),
                                    f"adaptive_thresholds_{method}.json")
            with open(out_path, 'w') as f:
                json.dump(thresholds, f, indent=2)
            print(f"Soglie salvate in: {out_path}")

    else:
        print("Scelta non riconosciuta.")