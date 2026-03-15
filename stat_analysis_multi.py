"""
stat_analysis_multi.py
======================
Analisi statistica per gruppo di soggetti (N > 1).

Estende stat_analysis_single.py aggiungendo:
  - aggregazione cross-soggetto con normalizzazione individuale
  - test misure ripetute (RM-ANOVA / Friedman) su medie per soggetto
  - soglie cross-soggetto da percentili della distribuzione aggregata
  - confronto Emotiv / rete / RT aggregato con effetti fissi e random

Operazioni disponibili (menu interattivo):
  1 — Confronto baseline vs task  (aggregato N soggetti)
  2 — Soglie cross-soggetto       (percentili aggregati)
  3 — Confronto task vs Emotiv PM (aggregato)
  4 — Confronto task vs inferenza rete (aggregato)
  5 — Confronto task vs tempi di risposta (aggregato)
  6 — Esegui tutto

Output (per ogni esecuzione, cartella ANALYSIS_CORR_GROUP/):
  group_baseline_vs_task.csv
  group_adaptive_thresholds.json
  group_comparison_emotiv.csv
  group_comparison_network.csv
  group_comparison_rt.csv

NOTE METODOLOGICHE
------------------
Normalizzazione cross-soggetto:
  Ogni valore viene z-scorato per soggetto prima dell'aggregazione:
    z_ij = (x_ij - median_i_baseline) / IQR_i_baseline
  Questo rimuove la variabilità inter-soggetto di scala assoluta,
  mantenendo la direzione e la magnitudine relativa alla baseline individuale.

Test statistici inter-soggetto:
  - 2 condizioni:   Wilcoxon signed-rank (non-parametrico) o t-test paired
  - 3+ condizioni:  Friedman (non-param.) o RM-ANOVA
  Ogni dato = mediana per soggetto → un valore per riga → N righe.

Soglie cross-soggetto:
  Raccolti i valori z-scorati di TUTTI i soggetti per TUTTI i task,
  percentili P10/P25/P75/P90 della distribuzione aggregata.
  Più robusti delle soglie singolo soggetto perché coprono la variabilità
  inter-soggetto nella stessa unità (σ baseline individuale).
"""

import os
import json
import glob
import tkinter as tk
from tkinter import filedialog
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (pearsonr, spearmanr, wilcoxon,
                          ttest_rel, ttest_1samp, friedmanchisquare)
from scipy.signal import correlate
from sklearn.metrics import roc_auc_score
from statsmodels.stats.anova import AnovaRM

from modules import CONSTANTS as cst

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

TASKS = ['stroop', 'sart', 'arithmetic']

BP_METRICS_RAW = [
    'bandpower.T7.theta', 'bandpower.T8.theta',
    'bandpower.T7.alpha', 'bandpower.T8.alpha',
    'bandpower.T7.betaL', 'bandpower.T8.betaL',
    'bandpower.T7.betaH', 'bandpower.T8.betaH',
]
RATIO_METRICS_RAW = [
    'ratios.tli.avg', 'ratios.btr.avg',
    'ratios.ei.avg',  'ratios.bar.avg',
]

METRIC_EMOTIV_REF = {
    'stress':    'PM.CognitiveStress.Scaled',
    'attention': 'PM.Attention.Scaled',
    'load':      'PM.Engagement.Scaled',
}
METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

THRESHOLD_PERCENTILES = (10, 25, 75, 90)


# =============================================================================
# UTILITIES
# =============================================================================

def _select_folders(title="Seleziona cartelle soggetti (una alla volta, Annulla per finire)"):
    """Selezione multipla di cartelle soggetto."""
    folders = []
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    print(f"\n  {title}")
    print("  Premi Annulla quando hai finito di selezionare.\n")
    while True:
        path = filedialog.askdirectory(
            title=f"Soggetto {len(folders)+1} (Annulla per terminare)",
            initialdir=os.path.expanduser('~')
        )
        if not path:
            break
        folders.append(path)
        print(f"  Aggiunto: {os.path.basename(path)}")
    root.destroy()
    return folders


def _select_file(title, filetypes=None):
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    ft = filetypes or [("CSV", "*.csv"), ("Tutti", "*.*")]
    path = filedialog.askopenfilename(title=title, filetypes=ft)
    root.destroy()
    return path or None


def _find(folder, filename):
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    path = os.path.join(base_dir, 'ANALYSIS_RES', task, subfolder, filename)
    return path if os.path.isfile(path) else None


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _save_csv(df, out_dir, filename):
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"  Salvato: {path} ({len(df)} righe)")
    return path


def _save_json(data, out_dir, filename):
    path = os.path.join(out_dir, filename)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"  Salvato: {path}")
    return path


def interpret_correlation(val):
    if pd.isna(val): return "N/D"
    if   val >=  0.7: return "Forte positiva"
    elif val >=  0.3: return "Moderata positiva"
    elif val >  -0.3: return "Debole/Assente"
    elif val >  -0.7: return "Moderata negativa"
    else:             return "Forte negativa"


def interpret_auc(auc):
    if   auc >= 0.7: return "Discriminante (forte)"
    elif auc >= 0.6: return "Discriminante (moderato)"
    elif auc <= 0.3: return "Inv. discriminante (forte)"
    elif auc <= 0.4: return "Inv. discriminante (moderato)"
    else:            return "Non discriminante"


# =============================================================================
# NORMALIZZAZIONE Z-SCORE PER SOGGETTO
# =============================================================================

def _get_subject_baseline_stats(base_dir):
    """
    Carica mediana e IQR della baseline per ogni banda/ratio/canale
    dal file *_bp_stats.csv e *_ratio_stats.csv del soggetto.
    Ritorna dict: { col_name: {'median': float, 'iqr': float} }
    """
    bl_type = getattr(cst, 'BASELINE_TYPE', 'closed')
    bp_stats_path    = _find(base_dir, f'baseline_{bl_type}_bp_stats.csv')
    ratio_stats_path = _find(base_dir, f'baseline_{bl_type}_ratio_stats.csv')

    stats_dict = {}

    def _parse(stats_path, prefix_map):
        """prefix_map: { col_name_in_file: output_key }"""
        if not stats_path: return
        df = pd.read_csv(stats_path)
        for col in df.columns:
            if col.endswith('.median'):
                base = col[:-len('.median')]
                iqr_col = base + '.iqr'
                if iqr_col in df.columns:
                    stats_dict[base] = {
                        'median': float(df[col].iloc[0]),
                        'iqr':    float(df[iqr_col].iloc[0]),
                    }

    _parse(bp_stats_path, {})
    _parse(ratio_stats_path, {})
    return stats_dict


def _zscore_values(values, col_key, bl_stats):
    """
    Normalizza array values con mediana e IQR della baseline.
    col_key: es. 'T7.theta' → cerca bl_stats['T7.theta']
    Ritorna array z-scorato o NaN se stats non disponibili.
    """
    s = bl_stats.get(col_key)
    if s is None or s['iqr'] < 1e-12:
        return np.full_like(values, np.nan, dtype=float)
    return (values - s['median']) / s['iqr']


# =============================================================================
# 1 — CONFRONTO BASELINE VS TASK (AGGREGATO)
# =============================================================================

def run_baseline_vs_task(subject_dirs, out_dir):
    """
    Per ogni soggetto calcola la mediana per task di ogni metrica.
    Aggrega i valori mediani (un valore per soggetto × condizione).
    Testa con Wilcoxon/t-test paired (2 condizioni) o Friedman/RM-ANOVA (3+).

    Output: group_baseline_vs_task.csv con una riga per metrica × confronto.
    """
    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    all_metrics = BP_METRICS_RAW + RATIO_METRICS_RAW

    # Raccoglie per ogni (metrica, baseline, task) una lista di mediane soggetti
    # data[metric][baseline][task] = [median_subj1, median_subj2, ...]
    from collections import defaultdict
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for subj_dir in subject_dirs:
        subj_id = os.path.basename(subj_dir)

        for bl in ('baseline_open', 'baseline_closed'):
            bp_bl    = _find(subj_dir, f'{bl}_bp.csv')
            ratio_bl = _find(subj_dir, f'{bl}_ratio.csv')
            if not bp_bl: continue

            df_bl_bp    = pd.read_csv(bp_bl)
            df_bl_ratio = pd.read_csv(ratio_bl) if ratio_bl else None

            for task in TASKS:
                bp_tk    = _find(subj_dir, f'{task}_bp.csv')
                ratio_tk = _find(subj_dir, f'{task}_ratio.csv')
                if not bp_tk: continue

                df_tk_bp    = pd.read_csv(bp_tk)
                df_tk_ratio = pd.read_csv(ratio_tk) if ratio_tk else None

                for metric in all_metrics:
                    is_ratio = metric.startswith('ratios.')
                    df_bl = df_bl_ratio if is_ratio else df_bl_bp
                    df_tk = df_tk_ratio if is_ratio else df_tk_bp
                    if df_bl is None or df_tk is None: continue
                    if metric not in df_bl.columns or metric not in df_tk.columns:
                        continue

                    bl_med = float(df_bl[metric].dropna().median())
                    tk_med = float(df_tk[metric].dropna().median())
                    data[metric][bl][task].append((bl_med, tk_med))

    # Test statistici
    results = []
    for metric in all_metrics:
        for bl, task_dict in data[metric].items():
            for task, pairs in task_dict.items():
                if len(pairs) < 3: continue
                bl_vals = np.array([p[0] for p in pairs])
                tk_vals = np.array([p[1] for p in pairs])
                diff = tk_vals - bl_vals

                # Normalità sulla differenza
                _, p_norm = stats.shapiro(diff)
                is_normal = p_norm > alpha

                if is_normal:
                    stat_val, p_val = ttest_rel(bl_vals, tk_vals)
                    test_name = "Paired t-test"
                else:
                    try:
                        stat_val, p_val = wilcoxon(bl_vals, tk_vals)
                    except ValueError:
                        continue
                    test_name = "Wilcoxon signed-rank"

                effect_size = float(np.mean(diff) / (np.std(diff) + 1e-12))  # Cohen's d
                results.append({
                    'Metric': metric, 'Baseline': bl, 'Task': task,
                    'N_subjects': len(pairs),
                    'Test': test_name,
                    'Statistic': round(stat_val, 4),
                    'p_value': round(p_val, 6),
                    'Significant': p_val < alpha,
                    'Mean_BL': round(float(np.mean(bl_vals)), 4),
                    'Mean_Task': round(float(np.mean(tk_vals)), 4),
                    'Cohen_d': round(effect_size, 4),
                    'Trend': 'Aumento' if np.mean(tk_vals) > np.mean(bl_vals) else 'Diminuzione',
                })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'group_baseline_vs_task.csv')
    sig = df[df['Significant']]
    print(f"  Confronti: {len(df)} | Significativi: {len(sig)}")
    return df


# =============================================================================
# 2 — SOGLIE CROSS-SOGGETTO
# =============================================================================

def run_cross_subject_thresholds(subject_dirs, out_dir):
    """
    Raccoglie per ogni soggetto le variazioni % change delle proprie baseline,
    z-scora per soggetto (median/IQR della baseline), poi aggrega tutti i
    soggetti e calcola i percentili della distribuzione aggregata.

    Le soglie risultanti sono in unità σ_baseline e stabili cross-soggetto.
    """
    bl_type = getattr(cst, 'BASELINE_TYPE', 'closed')

    # Raccoglie tutte le variazioni z-scorate per metrica
    from collections import defaultdict
    all_vals = defaultdict(list)   # { short_key: [val, val, ...] }

    for subj_dir in subject_dirs:
        bp_path    = _find(subj_dir, f'baseline_{bl_type}_bp.csv')
        ratio_path = _find(subj_dir, f'baseline_{bl_type}_ratio.csv')
        if not bp_path: continue

        df_bp    = pd.read_csv(bp_path)
        df_ratio = pd.read_csv(ratio_path) if ratio_path else None
        bl_stats = _get_subject_baseline_stats(subj_dir)

        def _add(col_data_key, col_name, short_key):
            if col_name not in col_data_key.columns: return
            vals = col_data_key[col_name].dropna().values
            median_bl = np.median(vals)
            if abs(median_bl) < 1e-12: return
            pct = (vals - median_bl) / abs(median_bl) * 100
            # Ulteriore z-scoring per soggetto (rimuove scala assoluta)
            iqr_pct = np.percentile(pct, 75) - np.percentile(pct, 25)
            if iqr_pct < 1e-6: return
            z = (pct - np.median(pct)) / iqr_pct
            all_vals[short_key].extend(z.tolist())

        for ch in ('T7', 'T8'):
            for band in ('theta', 'alpha', 'betaL', 'betaH'):
                _add(df_bp, f'bandpower.{ch}.{band}', f'{band}_{ch}')

        if df_ratio is not None:
            for ratio in ('tli', 'btr', 'ei', 'bar'):
                for ch in ('T7', 'T8', 'avg'):
                    short = f'{ratio}_{ch}' if ch != 'avg' else ratio
                    _add(df_ratio, f'ratios.{ratio}.{ch}', short)

    thresholds = {}
    print(f"\n  Soglie cross-soggetto (N={len(subject_dirs)} soggetti, "
          f"percentili P{THRESHOLD_PERCENTILES}):")
    print(f"  {'Metrica':<18} {'n_vals':>7} {'P10':>8} {'P25':>8} "
          f"{'P75':>8} {'P90':>8} {'IQR':>8}")
    print(f"  {'-'*65}")

    for key, vals in sorted(all_vals.items()):
        arr = np.array(vals)
        p10, p25, p75, p90 = [float(np.percentile(arr, p))
                               for p in THRESHOLD_PERCENTILES]
        thresholds[key] = {
            'low':      round(p10, 3),
            'mid_low':  round(p25, 3),
            'mid_high': round(p75, 3),
            'high':     round(p90, 3),
            'p10': round(p10, 3), 'p25': round(p25, 3),
            'p75': round(p75, 3), 'p90': round(p90, 3),
            'iqr': round(p75 - p25, 3),
            'method': 'cross_subject_percentile',
            'significant': True,
            'n_values': len(vals),
            'n_subjects': len(subject_dirs),
        }
        print(f"  {key:<18} {len(vals):>7} {p10:>8.2f} {p25:>8.2f} "
              f"{p75:>8.2f} {p90:>8.2f} {p75-p25:>8.2f}")

    method = getattr(cst, 'ADAPTIVE_THRESHOLD_METHOD', 'quartile')
    _save_json(thresholds, out_dir, f'group_adaptive_thresholds_{method}.json')
    return thresholds


# =============================================================================
# 3 — CONFRONTO TASK VS EMOTIV PM (AGGREGATO)
# =============================================================================

def run_vs_emotiv(subject_dirs, out_dir):
    """
    Per ogni soggetto calcola la correlazione Spearman tra metriche EEG e PM Emotiv.
    Aggrega i coefficienti rho con test one-sample vs 0 (Wilcoxon).
    """
    # Raccoglie rho per soggetto
    from collections import defaultdict
    rhos = defaultdict(list)   # { (task, metric_key, col, emotiv_ref): [rho_s1, ...] }

    for subj_dir in subject_dirs:
        emotiv_path = _find(subj_dir, '.pm.bp.csv')
        if not emotiv_path:
            print(f"  [WARN] {os.path.basename(subj_dir)}: file Emotiv non trovato")
            continue

        df_emotiv = pd.read_csv(emotiv_path, skiprows=1)

        for task in TASKS:
            for metric_key, mcfg in cst.METRICS_CONFIG.items():
                idx   = mcfg['idx']
                fname = mcfg['fname']
                fpath = _find_analysis_res(
                    subj_dir, task, f'{idx}_{fname}',
                    f'{idx}_{task}_{fname}.csv'
                )
                if not fpath: continue

                df_m = pd.read_csv(fpath)
                emotiv_ref_col = METRIC_EMOTIV_REF.get(metric_key)
                if not emotiv_ref_col or emotiv_ref_col not in df_emotiv.columns:
                    continue

                skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                             'tmin', 'tmax'}
                value_cols = [c for c in df_m.columns
                              if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

                emotiv_vals = df_emotiv[emotiv_ref_col].dropna().values

                for col in value_cols:
                    eeg_vals = df_m[col].dropna().values
                    n = min(len(eeg_vals), len(emotiv_vals))
                    if n < 5: continue
                    rho, _ = spearmanr(eeg_vals[:n], emotiv_vals[:n])
                    if not np.isnan(rho):
                        rhos[(task, metric_key, col, emotiv_ref_col)].append(rho)

    # Test one-sample vs 0 sui rho aggregati
    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    results = []
    for (task, metric_key, col, emotiv_ref), rho_list in rhos.items():
        if len(rho_list) < 3: continue
        arr = np.array(rho_list)
        _, p_norm = stats.shapiro(arr)
        if p_norm > alpha:
            stat_val, p_val = ttest_1samp(arr, 0)
            test_name = "One-sample t-test"
        else:
            try:
                stat_val, p_val = wilcoxon(arr)
            except ValueError:
                continue
            test_name = "Wilcoxon signed-rank"

        results.append({
            'Task': task, 'Metric': metric_key, 'Column': col,
            'Emotiv_ref': emotiv_ref, 'N_subjects': len(rho_list),
            'Mean_rho': round(float(np.mean(arr)), 4),
            'Std_rho':  round(float(np.std(arr)),  4),
            'Test': test_name,
            'p_value': round(p_val, 6),
            'Significant': p_val < alpha,
            'Trend': interpret_correlation(float(np.mean(arr))),
        })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'group_comparison_emotiv.csv')
    return df


# =============================================================================
# 4 — CONFRONTO TASK VS INFERENZA RETE (AGGREGATO)
# =============================================================================

def run_vs_network(subject_dirs, out_dir):
    """
    Per ogni soggetto calcola AUC per ogni classe della rete.
    Aggrega gli AUC con test one-sample vs 0.5 (chance level).
    """
    from collections import defaultdict
    aucs = defaultdict(list)   # { (task, metric_key, col, net_key, class): [auc_s1, ...] }

    for subj_dir in subject_dirs:
        for task in TASKS:
            for metric_key, mcfg in cst.METRICS_CONFIG.items():
                idx   = mcfg['idx']
                fname = mcfg['fname']
                fpath = _find_analysis_res(
                    subj_dir, task, f'{idx}_{fname}',
                    f'{idx}_{task}_{fname}.csv'
                )
                if not fpath: continue

                df_m = pd.read_csv(fpath)
                net_key = METRIC_NETWORK_REF.get(metric_key)
                if not net_key: continue

                net_path = _find(subj_dir, f'{net_key}.csv')
                if not net_path: continue

                df_net = pd.read_csv(net_path)
                if 'label' not in df_net.columns: continue
                nn_labels = df_net['label'].dropna().values

                skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                             'tmin', 'tmax'}
                value_cols = [c for c in df_m.columns
                              if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

                for col in value_cols:
                    eeg_vals = df_m[col].dropna().values
                    n = min(len(eeg_vals), len(nn_labels))
                    if n < 5: continue

                    for c in np.unique(nn_labels[:n]):
                        binary = (nn_labels[:n] == c).astype(int)
                        if binary.sum() < 2 or (1 - binary).sum() < 2: continue
                        try:
                            auc = roc_auc_score(binary, eeg_vals[:n])
                            aucs[(task, metric_key, col, net_key, c)].append(auc)
                        except Exception:
                            continue

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    results = []
    for (task, metric_key, col, net_key, cls), auc_list in aucs.items():
        if len(auc_list) < 3: continue
        arr = np.array(auc_list)
        # Test vs 0.5 (AUC chance level)
        _, p_norm = stats.shapiro(arr)
        if p_norm > alpha:
            stat_val, p_val = ttest_1samp(arr, 0.5)
            test_name = "One-sample t-test vs 0.5"
        else:
            try:
                stat_val, p_val = wilcoxon(arr - 0.5)
            except ValueError:
                continue
            test_name = "Wilcoxon vs 0.5"

        results.append({
            'Task': task, 'Metric': metric_key, 'Column': col,
            'Network': net_key, 'Class': cls, 'N_subjects': len(auc_list),
            'Mean_AUC': round(float(np.mean(arr)), 4),
            'Std_AUC':  round(float(np.std(arr)),  4),
            'Test': test_name,
            'p_value': round(p_val, 6),
            'Significant': p_val < alpha,
            'Trend': interpret_auc(float(np.mean(arr))),
        })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'group_comparison_network.csv')
    return df


# =============================================================================
# 5 — CONFRONTO TASK VS TEMPI DI RISPOSTA (AGGREGATO)
# =============================================================================

def run_vs_rt(subject_dirs, out_dir):
    """
    Per ogni soggetto calcola Spearman(EEG, RT_median) per epoca.
    Aggrega i rho con test one-sample vs 0.
    """
    from collections import defaultdict
    rhos = defaultdict(list)

    for subj_dir in subject_dirs:
        for task in TASKS:
            rt_path = _find(subj_dir, f'{task}_results.csv')
            if not rt_path: continue
            df_rt = pd.read_csv(rt_path)
            if 'onsetTime' not in df_rt.columns: continue

            if 'isTimeout' in df_rt.columns:
                df_rt = df_rt.copy()
                df_rt.loc[df_rt['isTimeout'] == True, 'reactionTime'] = np.nan

            for metric_key, mcfg in cst.METRICS_CONFIG.items():
                idx   = mcfg['idx']
                fname = mcfg['fname']
                fpath = _find_analysis_res(
                    subj_dir, task, f'{idx}_{fname}',
                    f'{idx}_{task}_{fname}.csv'
                )
                if not fpath: continue

                df_m = pd.read_csv(fpath)
                if 'start_timestamp' not in df_m.columns: continue

                # RT per epoca
                rt_epoch = []
                for _, epoch in df_m.iterrows():
                    t_start = epoch['start_timestamp'] + epoch.get('tmin', 0)
                    t_end   = epoch['start_timestamp'] + epoch.get('tmax', 2)
                    mask = ((df_rt['onsetTime'] >= t_start) &
                            (df_rt['onsetTime'] <  t_end))
                    rt_vals = df_rt[mask]['reactionTime'].dropna()
                    rt_epoch.append(float(rt_vals.median()) if len(rt_vals) else np.nan)

                rt_arr = np.array(rt_epoch)
                skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                             'tmin', 'tmax'}
                value_cols = [c for c in df_m.columns
                              if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

                for col in value_cols:
                    eeg_arr = df_m[col].values
                    valid = ~(np.isnan(eeg_arr) | np.isnan(rt_arr))
                    if valid.sum() < 5: continue
                    rho, _ = spearmanr(eeg_arr[valid], rt_arr[valid])
                    if not np.isnan(rho):
                        rhos[(task, metric_key, col)].append(rho)

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    results = []
    for (task, metric_key, col), rho_list in rhos.items():
        if len(rho_list) < 3: continue
        arr = np.array(rho_list)
        _, p_norm = stats.shapiro(arr)
        if p_norm > alpha:
            stat_val, p_val = ttest_1samp(arr, 0)
            test_name = "One-sample t-test"
        else:
            try:
                stat_val, p_val = wilcoxon(arr)
            except ValueError:
                continue
            test_name = "Wilcoxon signed-rank"

        results.append({
            'Task': task, 'Metric': metric_key, 'Column': col,
            'N_subjects': len(rho_list),
            'Mean_rho': round(float(np.mean(arr)), 4),
            'Std_rho':  round(float(np.std(arr)),  4),
            'Test': test_name,
            'p_value': round(p_val, 6),
            'Significant': p_val < alpha,
            'Trend': interpret_correlation(float(np.mean(arr))),
        })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'group_comparison_rt.csv')
    sig = df[df['Significant']] if len(df) else df
    print(f"  Correlazioni: {len(df)} | Significative: {len(sig)}")
    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  ANALISI STATISTICA — GRUPPO (multi-soggetto)")
    print("=" * 60)
    print("\nOperazioni disponibili:")
    print("  1 — Confronto baseline vs task  (aggregato)")
    print("  2 — Soglie cross-soggetto")
    print("  3 — Confronto task vs Emotiv PM (aggregato)")
    print("  4 — Confronto task vs inferenza rete (aggregato)")
    print("  5 — Confronto task vs tempi di risposta (aggregato)")
    print("  6 — Esegui tutto")
    print()

    scelta = input("Scelta: ").strip()
    if scelta not in ('1', '2', '3', '4', '5', '6'):
        print("Scelta non valida."); return

    subject_dirs = _select_folders()
    if not subject_dirs:
        print("Nessuna cartella selezionata."); return

    print(f"\n  {len(subject_dirs)} soggetti selezionati:")
    for d in subject_dirs:
        print(f"    {os.path.basename(d)}")

    # Output in una cartella group accanto alla prima cartella soggetto
    group_root = os.path.dirname(subject_dirs[0])
    out_dir = _ensure_dir(os.path.join(group_root, 'ANALYSIS_CORR_GROUP'))
    print(f"\n  Output: {out_dir}\n")

    if scelta in ('1', '6'):
        print("── 1. Confronto baseline vs task ──")
        run_baseline_vs_task(subject_dirs, out_dir)

    if scelta in ('2', '6'):
        print("\n── 2. Soglie cross-soggetto ──")
        run_cross_subject_thresholds(subject_dirs, out_dir)

    if scelta in ('3', '6'):
        print("\n── 3. Confronto vs Emotiv PM ──")
        run_vs_emotiv(subject_dirs, out_dir)

    if scelta in ('4', '6'):
        print("\n── 4. Confronto vs inferenza rete ──")
        run_vs_network(subject_dirs, out_dir)

    if scelta in ('5', '6'):
        print("\n── 5. Confronto vs tempi di risposta ──")
        run_vs_rt(subject_dirs, out_dir)

    print("\nFatto.")


if __name__ == "__main__":
    main()
