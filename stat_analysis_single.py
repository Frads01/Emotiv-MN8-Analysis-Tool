"""
stat_analysis_single.py
=======================
Analisi statistica per singolo soggetto.

Operazioni disponibili (menu interattivo):
  1 - Confronto baseline vs task  (raw BP/ratio o variazioni % change)
  2 - Soglie da baseline          (percentili delle variazioni % change della baseline)
  3 - Confronto task vs Emotiv PM
  4 - Confronto task vs inferenza rete neurale
  5 - Confronto task vs tempi di risposta
  6 - Esegui tutto (1 → 2 → 3 → 4 → 5)

Output:
  ANALYSIS_CORR/
      statistical_comparison_results.csv   ← (1)
      adaptive_thresholds_quartile.json    ← (2)
      comparison_emotiv.csv                ← (3)
      comparison_network.csv               ← (4)
      comparison_rt.csv                    ← (5)
"""

import os
import json
import glob
import tkinter as tk
from tkinter import filedialog
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr, wilcoxon, ttest_1samp, ttest_rel
from scipy.signal import correlate
from sklearn.metrics import roc_auc_score
from statsmodels.stats.anova import AnovaRM

from modules import CONSTANTS as cst

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

STAT_USE_VARIATIONS = False   # True = variazioni % change, False = raw BP/ratio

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

BP_METRICS_VAR = [
    'bp.T7.theta', 'bp.T8.theta',
    'bp.T7.alpha', 'bp.T8.alpha',
    'bp.T7.betaL', 'bp.T8.betaL',
    'bp.T7.betaH', 'bp.T8.betaH',
]
RATIO_METRICS_VAR = [
    'ratio.avg.tli', 'ratio.avg.btr',
    'ratio.avg.ei',  'ratio.avg.bar',
]

TASKS = ['stroop', 'sart', 'arithmetic']

# Mapping metrica cognitiva → referenza Emotiv PM e rete
METRIC_EMOTIV_REF = {
    'stress':    'PM.CognitiveStress.Scaled',
    'attention': 'PM.Attention.Scaled',
}
METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

# Percentili usati per le soglie dalla baseline
THRESHOLD_PERCENTILES = (10, 25, 75, 90)   # → very_low|low|neutral|high|very_high


# =============================================================================
# UTILITIES
# =============================================================================

def _select_folder(title="Seleziona cartella soggetto"):
    root = tk.Tk(); root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title=title,
                                   initialdir=os.path.expanduser('~'))
    root.destroy()
    return path or None


def _select_file(title, filetypes=None):
    root = tk.Tk(); root.withdraw()
    root.attributes('-topmost', True)
    ft = filetypes or [("CSV", "*.csv"), ("Tutti", "*.*")]
    path = filedialog.askopenfilename(title=title, filetypes=ft)
    root.destroy()
    return path or None


def _find(folder, filename):
    """Ricerca ricorsiva di filename in folder."""
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    """Cerca file in ANALYSIS_RES/<task>/<subfolder>/<filename>."""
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


def check_normality(data, alpha=0.05):
    stat, p = stats.shapiro(data)
    return p > alpha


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
# 1 — CONFRONTO BASELINE VS TASK
# =============================================================================

def run_baseline_vs_task(base_dir, out_dir):
    """
    Confronto statistico baseline vs task.
    STAT_USE_VARIATIONS=False → paired test su raw BP/ratio
    STAT_USE_VARIATIONS=True  → one-sample test vs 0 sulle variazioni % change
    """
    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    results = []

    if STAT_USE_VARIATIONS:
        print("  Modalità: variazioni % change (one-sample vs 0)")
        bp_cols    = BP_METRICS_VAR
        ratio_cols = RATIO_METRICS_VAR

        for task in TASKS:
            bp_path    = _find(base_dir, f'{task}_variations.csv')
            ratio_path = bp_path  # stesso file contiene tutto

            if not bp_path:
                print(f"  [SKIP] {task}: file variazioni non trovato")
                continue

            df_var = pd.read_csv(bp_path)

            for metric, dtype in (
                [(m, 'Bandpower') for m in bp_cols] +
                [(m, 'Ratio')     for m in ratio_cols]
            ):
                if metric not in df_var.columns: continue
                data = df_var[metric].dropna().values
                if len(data) < 3: continue

                is_normal = check_normality(data, alpha)
                if is_normal:
                    stat_val, p_val = ttest_1samp(data, popmean=0)
                    test_name = "One-sample t-test"
                else:
                    try:
                        stat_val, p_val = wilcoxon(data)
                    except ValueError:
                        continue
                    test_name = "Wilcoxon signed-rank"

                mean_tk = float(np.mean(data))
                results.append({
                    'Baseline': 'baseline (% change)',
                    'Task': task, 'Type': dtype, 'Metric': metric,
                    'Test': test_name, 'Statistic': round(stat_val, 4),
                    'p_value': round(p_val, 6),
                    'Significant': p_val < alpha,
                    'Mean_Baseline': 0.0,
                    'Mean_Task': round(mean_tk, 4),
                    'Trend': 'Aumento' if mean_tk > 0 else 'Diminuzione',
                })

    else:
        print("  Modalità: raw BP/ratio (paired test)")
        bp_cols    = BP_METRICS_RAW
        ratio_cols = RATIO_METRICS_RAW

        for bl in ['baseline_open', 'baseline_closed']:
            bp_bl_path    = _find(base_dir, f'{bl}_bp.csv')
            ratio_bl_path = _find(base_dir, f'{bl}_ratio.csv')
            if not bp_bl_path: continue

            df_bl_bp    = pd.read_csv(bp_bl_path)
            df_bl_ratio = pd.read_csv(ratio_bl_path) if ratio_bl_path else None

            for task in TASKS:
                bp_tk_path    = _find(base_dir, f'{task}_bp.csv')
                ratio_tk_path = _find(base_dir, f'{task}_ratio.csv')
                if not bp_tk_path: continue

                df_tk_bp    = pd.read_csv(bp_tk_path)
                df_tk_ratio = pd.read_csv(ratio_tk_path) if ratio_tk_path else None

                pairs = [(m, df_bl_bp, df_tk_bp, 'Bandpower') for m in bp_cols]
                if df_bl_ratio is not None and df_tk_ratio is not None:
                    pairs += [(m, df_bl_ratio, df_tk_ratio, 'Ratio') for m in ratio_cols]

                for metric, df_bl, df_tk, dtype in pairs:
                    if metric not in df_bl.columns or metric not in df_tk.columns:
                        continue
                    b = df_bl[metric].dropna().values
                    t = df_tk[metric].dropna().values
                    n = min(len(b), len(t))
                    if n < 3: continue
                    b, t = b[:n], t[:n]

                    is_normal = check_normality(t - b, alpha)
                    if is_normal:
                        stat_val, p_val = ttest_rel(b, t)
                        test_name = "Paired t-test"
                    else:
                        stat_val, p_val = wilcoxon(b, t)
                        test_name = "Wilcoxon signed-rank"

                    mean_bl = float(np.mean(b))
                    mean_tk = float(np.mean(t))
                    results.append({
                        'Baseline': bl, 'Task': task, 'Type': dtype, 'Metric': metric,
                        'Test': test_name, 'Statistic': round(stat_val, 4),
                        'p_value': round(p_val, 6),
                        'Significant': p_val < alpha,
                        'Mean_Baseline': round(mean_bl, 4),
                        'Mean_Task': round(mean_tk, 4),
                        'Trend': 'Aumento' if mean_tk > mean_bl else 'Diminuzione',
                    })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'statistical_comparison_results.csv')
    sig = df[df['Significant']]
    print(f"  Confronti totali: {len(df)} | Significativi: {len(sig)}")
    return df


# =============================================================================
# 2 — SOGLIE DA BASELINE (percentili delle variazioni % change)
# =============================================================================

def run_baseline_thresholds(base_dir, out_dir):
    """
    Calcola soglie adattive per soggetto dai percentili delle variazioni % change
    della baseline. Mediana baseline come riferimento (= 0), IQR come unità.

    Struttura JSON output (compatibile con _load_adaptive_thresholds in plotter.py):
    {
      "tli": { "low": float, "mid_low": float, "mid_high": float, "high": float,
               "method": "baseline_percentile", "significant": true,
               "p10": float, "p25": float, "p75": float, "p90": float },
      ...
    }
    """
    bl_type = getattr(cst, 'BASELINE_TYPE', 'closed')
    bl_bp_path    = _find(base_dir, f'baseline_{bl_type}_bp.csv')
    bl_ratio_path = _find(base_dir, f'baseline_{bl_type}_ratio.csv')

    if not bl_bp_path:
        print(f"  [ERRORE] File baseline_{bl_type}_bp.csv non trovato")
        return None

    df_bp    = pd.read_csv(bl_bp_path)
    df_ratio = pd.read_csv(bl_ratio_path) if bl_ratio_path else None

    thresholds = {}

    def _compute(col_name, vals, short_key):
        median_bl = np.median(vals)
        if abs(median_bl) < 1e-12:
            print(f"  [SKIP] {col_name}: mediana ~0, impossibile calcolare % change")
            return
        pct = (vals - median_bl) / abs(median_bl) * 100
        p10, p25, p75, p90 = [float(np.percentile(pct, p))
                               for p in THRESHOLD_PERCENTILES]
        thresholds[short_key] = {
            'low':      round(p10, 3),   # very_low | low
            'mid_low':  round(p25, 3),   # low      | neutral
            'mid_high': round(p75, 3),   # neutral  | high
            'high':     round(p90, 3),   # high     | very_high
            'p10': round(p10, 3), 'p25': round(p25, 3),
            'p75': round(p75, 3), 'p90': round(p90, 3),
            'iqr_pct':  round(p75 - p25, 3),
            'method':   'baseline_percentile',
            'significant': True,
            'n_epochs': len(vals),
        }

    # Bande
    for ch in ('T7', 'T8'):
        for band in ('theta', 'alpha', 'betaL', 'betaH'):
            col = f'bandpower.{ch}.{band}'
            if col in df_bp.columns:
                _compute(col, df_bp[col].dropna().values, f'{band}_{ch}')

    # Ratio
    if df_ratio is not None:
        for ratio in ('tli', 'btr', 'ei', 'bar'):
            for ch in ('T7', 'T8', 'avg'):
                col = f'ratios.{ratio}.{ch}'
                if col in df_ratio.columns:
                    _compute(col, df_ratio[col].dropna().values,
                             f'{ratio}_{ch}' if ch != 'avg' else ratio)

    # Stampa riepilogo
    print(f"\n  Soglie calcolate su {len(thresholds)} metriche "
          f"(baseline_{bl_type}, percentili P{THRESHOLD_PERCENTILES}):")
    print(f"  {'Metrica':<18} {'P10':>8} {'P25':>8} {'P75':>8} {'P90':>8} {'IQR%':>8}")
    print(f"  {'-'*58}")
    for k, v in sorted(thresholds.items()):
        print(f"  {k:<18} {v['p10']:>8.1f} {v['p25']:>8.1f} "
              f"{v['p75']:>8.1f} {v['p90']:>8.1f} {v['iqr_pct']:>8.1f}")

    method = getattr(cst, 'ADAPTIVE_THRESHOLD_METHOD', 'quartile')
    fname = f'adaptive_thresholds_{method}.json'
    _save_json(thresholds, out_dir, fname)
    return thresholds


# =============================================================================
# 3 — CONFRONTO TASK VS EMOTIV PM
# =============================================================================

def run_vs_emotiv(base_dir, out_dir, emotiv_path=None):
    """
    Confronto (Pearson, Spearman, cross-correlazione) tra metriche EEG calcolate
    e Performance StdMetrics Emotiv (PM scaled).
    """
    if not emotiv_path:
        emotiv_path = _select_file("Seleziona file Emotiv (.pm.bp.csv)")
    if not emotiv_path: return None

    df_emotiv = pd.read_csv(emotiv_path, skiprows=1)
    print(f"  Emotiv caricato: {os.path.basename(emotiv_path)} "
          f"({len(df_emotiv)} righe)")

    # Timestamp Emotiv in secondi relativi
    if 'Timestamp' in df_emotiv.columns:
        df_emotiv['t_rel'] = df_emotiv['Timestamp'] - df_emotiv['Timestamp'].iloc[0]

    results = []

    for task in TASKS:
        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            idx   = mcfg['idx']
            fname = mcfg['fname']
            fpath = _find_analysis_res(
                base_dir, task,
                f'{idx}_{fname}',
                f'{idx}_{task}_{fname}.csv'
            )
            if not fpath:
                print(f"  [SKIP] {task}/{metric_key}: file non trovato")
                continue

            df_m = pd.read_csv(fpath)
            # Colonne continue da confrontare (robust-scaled, esclude epoch_idx ecc.)
            skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                         'tmin', 'tmax'}
            value_cols = [c for c in df_m.columns
                          if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

            # Emotiv PM reference per questa metrica
            emotiv_ref_col = METRIC_EMOTIV_REF.get(metric_key)
            if not emotiv_ref_col or emotiv_ref_col not in df_emotiv.columns:
                print(f"  [SKIP] {task}/{metric_key}: "
                      f"colonna Emotiv '{emotiv_ref_col}' non trovata")
                continue

            emotiv_vals = df_emotiv[emotiv_ref_col].dropna().values

            for col in value_cols:
                eeg_vals = df_m[col].dropna().values
                n = min(len(eeg_vals), len(emotiv_vals))
                if n < 5: continue

                eeg_s    = eeg_vals[:n]
                emotiv_s = emotiv_vals[:n]

                pearson_r,  p_pears  = pearsonr(eeg_s, emotiv_s)
                spearman_r, p_spear  = spearmanr(eeg_s, emotiv_s)

                # Cross-correlazione per ritardo
                ccf = correlate(eeg_s - eeg_s.mean(),
                                emotiv_s - emotiv_s.mean(), mode='full')
                lags = np.arange(-n + 1, n)
                opt_lag = int(lags[np.argmax(ccf)])

                results.append({
                    'Task': task, 'Metric': metric_key, 'Column': col,
                    'Emotiv_ref': emotiv_ref_col, 'n': n,
                    'pearson_r':  round(pearson_r,  4),
                    'pearson_p':  round(p_pears,    6),
                    'pearson_sig': p_pears < getattr(cst, 'STAT_ALPHA', 0.05),
                    'pearson_trend': interpret_correlation(pearson_r),
                    'spearman_rho': round(spearman_r, 4),
                    'spearman_p':   round(p_spear,    6),
                    'spearman_sig': p_spear < getattr(cst, 'STAT_ALPHA', 0.05),
                    'spearman_trend': interpret_correlation(spearman_r),
                    'optimal_lag': opt_lag,
                    'lag_trend': ('Sincronizzato' if opt_lag == 0
                                  else f'Anticipa ({abs(opt_lag)})' if opt_lag < 0
                                  else f'Ritarda ({opt_lag})'),
                })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'comparison_emotiv.csv')
    return df


# =============================================================================
# 4 — CONFRONTO TASK VS INFERENZA RETE NEURALE
# =============================================================================

def run_vs_network(base_dir, out_dir, network_paths=None):
    """
    Confronto (ROC-AUC One-vs-Rest) tra metriche EEG continue e classi
    predette dalla rete neurale.

    network_paths: dict opzionale {'sam40': path, 'stew': path}
    """
    if network_paths is None:
        network_paths = {}

    # Carica file reti disponibili
    loaded_nets = {}
    for net_key in ('sam40', 'stew'):
        path = network_paths.get(net_key) or _find(base_dir, f'{net_key}.csv')
        if path and os.path.isfile(path):
            df_net = pd.read_csv(path)
            if 'label' in df_net.columns:
                loaded_nets[net_key] = df_net['label'].dropna().values
                print(f"  Rete caricata [{net_key}]: {len(loaded_nets[net_key])} campioni")
            else:
                print(f"  [WARN] {net_key}.csv: colonna 'label' non trovata")
        else:
            print(f"  [WARN] File rete '{net_key}' non trovato")

    if not loaded_nets:
        print("  Nessun file di inferenza trovato — skip confronto rete")
        return None

    results = []

    for task in TASKS:
        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            idx   = mcfg['idx']
            fname = mcfg['fname']
            fpath = _find_analysis_res(
                base_dir, task,
                f'{idx}_{fname}',
                f'{idx}_{task}_{fname}.csv'
            )
            if not fpath: continue

            df_m = pd.read_csv(fpath)
            skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                         'tmin', 'tmax'}
            value_cols = [c for c in df_m.columns
                          if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

            net_key = METRIC_NETWORK_REF.get(metric_key)
            if not net_key or net_key not in loaded_nets: continue

            nn_labels = loaded_nets[net_key]

            for col in value_cols:
                eeg_vals = df_m[col].dropna().values
                n = min(len(eeg_vals), len(nn_labels))
                if n < 5: continue

                eeg_s  = eeg_vals[:n]
                nn_s   = nn_labels[:n]
                classes = np.unique(nn_s)

                for c in classes:
                    binary = (nn_s == c).astype(int)
                    if binary.sum() < 2 or (1 - binary).sum() < 2:
                        continue
                    try:
                        auc = roc_auc_score(binary, eeg_s)
                    except Exception:
                        continue
                    results.append({
                        'Task': task, 'Metric': metric_key, 'Column': col,
                        'Network': net_key, 'Class': c, 'n': n,
                        'AUC': round(auc, 4),
                        'AUC_trend': interpret_auc(auc),
                    })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'comparison_network.csv')
    return df


# =============================================================================
# 5 — CONFRONTO TASK VS TEMPI DI RISPOSTA
# =============================================================================

def run_vs_rt(base_dir, out_dir):
    """
    Correlazione (Spearman) tra metriche EEG per epoca e statistiche
    comportamentali (RT mediano, accuratezza) calcolate nella finestra temporale
    di ciascuna epoca.

    I file *_results.csv contengono: onsetTime, reactionTime, isCorrect, isTimeout.
    Per ogni epoca EEG (tmin/tmax assoluti) vengono estratti i trial che cadono
    in quella finestra e calcolati: RT_median, RT_mean, accuracy, n_trials.
    """
    results = []

    # File comportamentali per task
    rt_files = {}
    for task in TASKS:
        path = _find(base_dir, f'{task}_results.csv')
        if path:
            rt_files[task] = pd.read_csv(path)
            print(f"  RT caricato [{task}]: {len(rt_files[task])} trial")
        else:
            print(f"  [WARN] {task}_results.csv non trovato")

    if not rt_files:
        print("  Nessun file RT trovato — skip confronto RT")
        return None

    for task, df_rt in rt_files.items():
        if 'onsetTime' not in df_rt.columns or 'reactionTime' not in df_rt.columns:
            print(f"  [SKIP] {task}: colonne onsetTime/reactionTime mancanti")
            continue

        # Timeout → RT NaN per non distorcere le medie
        df_rt = df_rt.copy()
        if 'isTimeout' in df_rt.columns:
            df_rt.loc[df_rt['isTimeout'] == True, 'reactionTime'] = np.nan

        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            idx   = mcfg['idx']
            fname = mcfg['fname']
            fpath = _find_analysis_res(
                base_dir, task,
                f'{idx}_{fname}',
                f'{idx}_{task}_{fname}.csv'
            )
            if not fpath: continue

            df_m = pd.read_csv(fpath)
            if 'start_timestamp' not in df_m.columns:
                continue

            # Per ogni epoca EEG estrae i trial nella finestra [tmin_abs, tmax_abs]
            rows_rt = []
            for _, epoch in df_m.iterrows():
                t_start = epoch['start_timestamp'] + epoch.get('tmin', 0)
                t_end   = epoch['start_timestamp'] + epoch.get('tmax', 2)

                mask = (
                    (df_rt['onsetTime'] >= t_start) &
                    (df_rt['onsetTime'] <  t_end)
                )
                trials_in_epoch = df_rt[mask]

                if len(trials_in_epoch) == 0:
                    rows_rt.append({'RT_median': np.nan, 'RT_mean': np.nan,
                                    'accuracy': np.nan, 'n_trials': 0})
                else:
                    rt_vals = trials_in_epoch['reactionTime'].dropna()
                    acc = (trials_in_epoch['isCorrect'].sum() / len(trials_in_epoch)
                           if 'isCorrect' in trials_in_epoch.columns else np.nan)
                    rows_rt.append({
                        'RT_median': float(rt_vals.median()) if len(rt_vals) else np.nan,
                        'RT_mean':   float(rt_vals.mean())   if len(rt_vals) else np.nan,
                        'accuracy':  float(acc),
                        'n_trials':  len(trials_in_epoch),
                    })

            df_rt_epoch = pd.DataFrame(rows_rt)

            # Colonne EEG da confrontare
            skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                         'tmin', 'tmax'}
            value_cols = [c for c in df_m.columns
                          if c not in skip_cols and df_m[c].dtype in (float, 'float64')]

            alpha = getattr(cst, 'STAT_ALPHA', 0.05)

            for eeg_col in value_cols:
                eeg_vals = df_m[eeg_col].values

                for rt_col in ('RT_median', 'RT_mean', 'accuracy'):
                    rt_vals = df_rt_epoch[rt_col].values
                    # Rimuove NaN accoppiati
                    mask_valid = ~(np.isnan(eeg_vals) | np.isnan(rt_vals))
                    if mask_valid.sum() < 5: continue

                    eeg_s = eeg_vals[mask_valid]
                    rt_s  = rt_vals[mask_valid]

                    rho, p_val = spearmanr(eeg_s, rt_s)
                    results.append({
                        'Task': task, 'Metric': metric_key,
                        'EEG_col': eeg_col, 'RT_col': rt_col,
                        'n_epochs': int(mask_valid.sum()),
                        'spearman_rho': round(rho,   4),
                        'spearman_p':   round(p_val, 6),
                        'significant':  p_val < alpha,
                        'trend': interpret_correlation(rho),
                    })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'comparison_rt.csv')
    sig = df[df['significant']] if 'significant' in df.columns else df
    print(f"  Correlazioni totali: {len(df)} | Significative: {len(sig)}")
    return df


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  ANALISI STATISTICA — SINGOLO SOGGETTO")
    print("=" * 60)
    print("\nOperazioni disponibili:")
    print("  1 — Confronto baseline vs task")
    print("  2 — Soglie da baseline (percentili % change)")
    print("  3 — Confronto task vs Emotiv PM")
    print("  4 — Confronto task vs inferenza rete neurale")
    print("  5 — Confronto task vs tempi di risposta")
    print("  6 — Esegui tutto (1 → 2 → 3 → 4 → 5)")
    print()

    scelta = input("Scelta: ").strip()
    if scelta not in ('1', '2', '3', '4', '5', '6'):
        print("Scelta non valida."); return

    base_dir = _select_folder("Seleziona cartella soggetto")
    if not base_dir: return

    out_dir = _ensure_dir(os.path.join(base_dir, 'ANALYSIS_CORR'))
    print(f"\n  Base dir : {base_dir}")
    print(f"  Output   : {out_dir}\n")

    if scelta in ('1', '6'):
        print("── 1. Confronto baseline vs task ──")
        run_baseline_vs_task(base_dir, out_dir)

    if scelta in ('2', '6'):
        print("\n── 2. Soglie da baseline ──")
        run_baseline_thresholds(base_dir, out_dir)

    if scelta in ('3', '6'):
        print("\n── 3. Confronto vs Emotiv PM ──")
        run_vs_emotiv(base_dir, out_dir)

    if scelta in ('4', '6'):
        print("\n── 4. Confronto vs inferenza rete ──")
        run_vs_network(base_dir, out_dir)

    if scelta in ('5', '6'):
        print("\n── 5. Confronto vs tempi di risposta ──")
        run_vs_rt(base_dir, out_dir)

    print("\nFatto.")


if __name__ == "__main__":
    main()
