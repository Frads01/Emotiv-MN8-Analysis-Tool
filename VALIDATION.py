"""
VALIDATION.py
=======================
Analisi statistica per singolo soggetto.

Operazioni disponibili (menu interattivo):
  1 - Confronto baseline vs task
  2 - Confronto task vs Emotiv PM Scaled
  3 - Confronto task vs Emotiv PM Raw (norm 0-1)
  4 - Confronto task vs inferenza rete neurale
  5 - Visualizza curve di confronto
  6 - Plot metriche ratio per task (bar plot aggregato)
  7 - Esegui tutto (1 -> 2 -> 3 -> 4) con FDR locale per sezione

Output:
  VALIDATION/
      statistical_comparison_results.csv   <- (1)
      comparison_emotiv.csv                <- (2)
      comparison_emotiv_raw.csv            <- (3)
      comparison_network.csv               <- (4)
      ratio_metrics_by_task.png            <- (6)

Metodi:
  Baseline vs task        -> Wilcoxon signed-rank one-sample rispetto alla MEDIANA
                             baseline + FDR (effect size r = |Z|/sqrt(N_eff))
                             NOTA: i test sono eseguiti su epoche NON sovrapposte
                             (stride = epoch_sec) per garantire l'indipendenza.
                             Le epoche con overlap sono mantenute solo per la
                             visualizzazione (opzione 5).
  Metrica vs Emotiv       -> Spearman rho [principale, FDR] + Pearson r [descrittivo]
                             + DTW distance [descrittivo: similarita' di forma]
  Metrica vs rete neurale -> Spearman rho [principale, FDR] + MAE + RMSE + Pearson r
                             [descrittivi]

Nota su autocorrelazione da overlap:
  Le epoche hanno overlap del 75% (shift ~0.5s su finestra 2s). L'N nominale
  (~170 per task) e' inflato rispetto all'N effettivo (~42). Per i test
  statistici si usa _filter_independent_epochs() che seleziona epoche con
  stride >= epoch_sec eliminando la dipendenza temporale. Per la visualizzazione
  e lo smoothing si mantiene l'overlap pieno.

Nota su Spearman vs Pearson:
  Le due serie (EEG e Emotiv/rete) hanno origini di scala diverse. Spearman
  misura la concordanza monotonica (si muovono nella stessa direzione?) ed e'
  robusto agli outlier -- e' la metrica corretta per validare che le due curve
  traccino lo stesso stato mentale indipendentemente dalla scala assoluta.
  Pearson e' riportato come metrica descrittiva aggiuntiva.
"""

import sys
import os

# Limit OpenBLAS and OMP thread pools to prevent memory/thread exhaustion errors
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import glob
import re
import argparse
import tkinter as tk
from tkinter import filedialog
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
from fastdtw import fastdtw

from modules.plotter.comparison_plotter import ComparisonPlotter
from modules import CONSTANTS as cst

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

BP_METRICS_RAW = [
    'theta.T7', 'theta.T8',
    'alpha.T7', 'alpha.T8',
    'betaL.T7', 'betaL.T8',
    'betaH.T7', 'betaH.T8',
]
RATIO_METRICS_RAW = [
    'tli.avg', 'ei.avg',  'bar.avg',
]

BP_STATS_MEDIAN_COL = {
    'theta.T7': 'theta.T7.median',
    'theta.T8': 'theta.T8.median',
    'alpha.T7': 'alpha.T7.median',
    'alpha.T8': 'alpha.T8.median',
    'betaL.T7': 'betaL.T7.median',
    'betaL.T8': 'betaL.T8.median',
    'betaH.T7': 'betaH.T7.median',
    'betaH.T8': 'betaH.T8.median',
}

RATIO_STATS_MEDIAN_COL = {
    'tli.avg': 'tli.avg.median',
    'ei.avg':  'ei.avg.median',
    'bar.avg': 'bar.avg.median',
}

TASKS = ['stroop', 'sart', 'arithmetic']

METRIC_EMOTIV_REF = {
    'stress': 'pm.stress',
    'att':    'pm.attention',
}

METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

RATIO_METRIC_CFG = {
    'tli': {'file_glob': '1_*cognitive_load*_norm.csv', 'column': 'ratio.tli.avg', 'label': 'TLI (Cognitive Load)', 'color': '#4C72B0'},
    'ei':  {'file_glob': '2_*attention*_norm.csv',      'column': 'ratio.ei.avg',  'label': 'EI (Attention)',         'color': '#DD8452'},
    'bar': {'file_glob': '3_*stress*_norm.csv',         'column': 'ratio.bar.avg', 'label': 'BAR (Stress)',           'color': '#55A868'},
}

TASK_SHORT_LABELS = {
    'baseline_open':   'BL Open',
    'baseline_closed': 'BL Closed',
    'stroop':          'Stroop',
    'sart':            'SART',
    'arithmetic':      'Arithm',
}

ALL_TASKS_ORDERED = [f'baseline', 'arithmetic', 'sart', 'stroop']


# =============================================================================
# UTILITIES
# =============================================================================

def _select_folder(title="Seleziona cartella soggetto"):
    root = tk.Tk(); root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title=title, initialdir=os.path.join(os.getcwd(), 'RECORDS'))
    root.destroy()
    return path or None


def _get_dynamic_tasks(search_root):
    """
    Rileva le baseline processate nella cartella dei risultati.
    - 0 baseline: lancia ValueError
    - 1 baseline: seleziona quella disponibile
    - 2+ baseline: seleziona in base a cst.BASELINE_TYPE
    Ritorna la lista dei task ordinata per i plot.
    """
    candidate_bls = ['baseline_open', 'baseline_closed', 'baseline']
    found_bls = [bl for bl in candidate_bls if _find(search_root, f'{bl}_bp.csv')]
    num_baselines = len(found_bls)

    if num_baselines == 0:
        raise ValueError("Nessuna baseline trovata nei risultati.")
    elif num_baselines == 1:
        selected_bl = found_bls[0]
    else:
        target = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'closed').lower()}"
        selected_bl = target if target in found_bls else found_bls[0]

    return [selected_bl, 'arithmetic', 'sart', 'stroop']


def _find(folder, filename):
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    if 'RECORDS' in base_dir:
        results_dir = base_dir.replace('RECORDS', 'RESULTS', 1)
        path_res = os.path.join(results_dir, 'ANALYSIS_RES', task, subfolder, filename)
        if os.path.isfile(path_res):
            return path_res
    path = os.path.join(base_dir, 'ANALYSIS_RES', task, subfolder, filename)
    return path if os.path.isfile(path) else None


def _find_metric_norm(base_dir, task, idx, fname):
    return _find_analysis_res(
        base_dir, task,
        f'{idx}_{fname}',
        f'{idx}_{task}_{fname}_norm.csv'
    )


def _normalize_token(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _resolve_results_root_dir(base_dir):
    norm_base = os.path.normpath(base_dir)
    if 'results' in norm_base.lower().split(os.sep):
        return base_dir
    mapped = base_dir.replace('RECORDS', 'RESULTS').replace('records', 'RESULTS').replace('Results', 'RESULTS')
    if not os.path.isdir(mapped):
        os.makedirs(mapped, exist_ok=True)
    return mapped if mapped else base_dir





def _find_inference_csv(base_dir, dataset_key, task):
    results_dir = _resolve_results_root_dir(base_dir)
    inf_dir = os.path.join(results_dir, 'INFERENCE')
    if not os.path.isdir(inf_dir):
        return None
    task_token = _normalize_token(task)
    ds_token   = _normalize_token(dataset_key)
    matches = [
        fp for fp in glob.glob(os.path.join(inf_dir, '*.csv'))
        if ds_token in [t for t in re.split(r'[^a-z0-9]+', os.path.splitext(os.path.basename(fp))[0].lower()) if t]
        and task_token in [t for t in re.split(r'[^a-z0-9]+', os.path.splitext(os.path.basename(fp))[0].lower()) if t]
    ]
    return max(matches, key=os.path.getmtime) if matches else None


def _find_task_norm_files(base_dir, task):
    results_dir = _resolve_results_root_dir(base_dir)
    if not results_dir:
        return []
    pattern = os.path.join(results_dir, 'ANALYSIS_RES', task, '**', '*_norm.csv')
    matches = [p for p in glob.glob(pattern, recursive=True)
               if not p.lower().endswith('_norm_global.csv')]
    if not matches:
        pattern = os.path.join(results_dir, '**', '*_norm.csv')
        matches = [p for p in glob.glob(pattern, recursive=True)
                   if task in os.path.normpath(p).split(os.sep)
                   and not p.lower().endswith('_norm_global.csv')]
    return sorted(matches)


def _collect_task_plot_payloads(base_dir):
    results_session = _resolve_results_root_dir(base_dir)
    inf_dir = os.path.join(results_session, 'INFERENCE') if results_session else None
    task_payloads = []

    try:
        tasks_ordered = _get_dynamic_tasks(results_session) if results_session else ALL_TASKS_ORDERED
    except ValueError:
        tasks_ordered = ALL_TASKS_ORDERED

    for task in tasks_ordered:
        # (mantieni invariato il resto del corpo del ciclo)
        eeg_files = _find_task_norm_files(results_session, task)
        if not eeg_files:
            print(f"  [SKIP] {task}: nessun file _norm trovato")
            continue
        network_paths = {}
        if inf_dir and os.path.isdir(inf_dir):
            task_token = _normalize_token(task)
            for ds in ('sam40', 'stew', 'msd'):
                candidates = [
                    fp for fp in glob.glob(os.path.join(inf_dir, "*.csv"))
                    if ds in os.path.basename(fp).lower() and task_token in os.path.basename(fp).lower()
                ]
                if candidates:
                    network_paths[ds] = max(candidates, key=os.path.getmtime)
        task_payloads.append((task, eeg_files, network_paths or None))

    return results_session, task_payloads


def _metric_value_columns(df_m):
    skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                 'tmin', 'tmax', 'csv_counter', 'csv_timestamp'}
    return [c for c in df_m.columns
            if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c])]


def _resolve_metric_column(df, preferred_col):
    return preferred_col if preferred_col in df.columns else None


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _save_csv(df, out_dir, filename):
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"  Salvato: {path} ({len(df)} righe)")
    return path


def _format_numeric_value(value):
    if pd.isna(value):
        return value
    v = float(value)
    if v != 0.0 and abs(v) < 1e-4:
        return f"{v:.6e}"
    return f"{v:.6f}" if not float(v).is_integer() else f"{v}"


def _format_csv_numeric_columns(df, numeric_cols):
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce').map(_format_numeric_value)
    return out


def interpret_correlation(val):
    if pd.isna(val): return "N/D"
    if   val >=  0.7: return "Forte positiva"
    elif val >=  0.3: return "Moderata positiva"
    elif val >  -0.3: return "Debole/Assente"
    elif val >  -0.7: return "Moderata negativa"
    else:             return "Forte negativa"


# =============================================================================
# FILTRAGGIO EPOCHE INDIPENDENTI
# =============================================================================

def _filter_independent_epochs(df, epoch_sec=None):
    """
    Seleziona epoche non sovrapposte per garantire l'indipendenza statistica.

    Con overlap del 75% (shift=0.5s, finestra=2s), N nominale ~170 ma
    N_eff ~42. Questa funzione restituisce solo le epoche distanziate almeno
    epoch_sec, eliminando la dipendenza seriale prima dei test inferenziali.

    Le epoche con overlap vengono mantenute SOLO per la visualizzazione (opz.5).

    Parametri
    ----------
    df         : DataFrame con colonna timestamp (start_timestamp_rel,
                 start_timestamp o tmin) oppure epoch_idx.
    epoch_sec  : durata di una finestra in secondi (default: cst.EPOCH_SEC).

    Ritorna
    -------
    DataFrame filtrato (reset_index).
    """
    if epoch_sec is None:
        epoch_sec = getattr(cst, 'EPOCH_SEC', 2.0)

    # Prova a usare il timestamp relativo per un filtraggio preciso
    ts_col = next(
        (c for c in ('start_timestamp_rel', 'start_timestamp', 'tmin')
         if c in df.columns),
        None
    )

    if ts_col is not None:
        df_sorted = df.sort_values(ts_col).reset_index(drop=True)
        kept = [0]
        last_ts = float(df_sorted[ts_col].iloc[0])
        for i in range(1, len(df_sorted)):
            ts = float(df_sorted[ts_col].iloc[i])
            if (ts - last_ts) >= epoch_sec:
                kept.append(i)
                last_ts = ts
        return df_sorted.iloc[kept].reset_index(drop=True)

    # Fallback: stride fisso basato su STEP_SEC
    step_sec = getattr(cst, 'STEP_SEC', 0.5)
    stride = max(1, round(epoch_sec / step_sec))
    return df.iloc[::stride].reset_index(drop=True)


# =============================================================================
# 1 -- CONFRONTO BASELINE VS TASK
# =============================================================================

def _find_stats_csv(data_csv_path):
    if not data_csv_path:
        return None
    stem, _ = os.path.splitext(data_csv_path)
    stats_path = f'{stem}_stats.csv'
    return stats_path if os.path.isfile(stats_path) else None


def run_baseline_vs_task(base_dir, out_dir):
    """
    Wilcoxon signed-rank one-sample rispetto alla MEDIANA della baseline.

    Per ogni metrica e ogni task, testa se la distribuzione delle epoche NON
    sovrapposte del task si discosta significativamente dalla mediana della
    baseline (open e closed separatamente).

    NOTA METODOLOGICA
    -----------------
    - Le epoche vengono filtrate con _filter_independent_epochs() prima del
      test per rispettare l'assunzione di indipendenza. L'N_eff riportato e'
      quello reale post-filtraggio (~42 per task di ~85s con epoch=2s).
    - Il test confronta i residui (epoche_task - mediana_baseline) contro 0.
    - Effect size: r = |Z| / sqrt(N_eff), con Z stimato dalla statistica W.
    - FDR Benjamini-Hochberg applicato su tutti i p-value di questa sezione.
    """
    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    epoch_sec = getattr(cst, 'EPOCH_SEC', 2.0)
    results = []
    search_root = _resolve_results_root_dir(base_dir)

    try:
        tasks_ordered = _get_dynamic_tasks(search_root)
        bl = tasks_ordered[0]
    except ValueError as e:
        print(f"  [ERRORE] {e}")
        return pd.DataFrame()

    bp_bl_path = _find(search_root, f'{bl}_bp.csv')
    ratio_bl_path = _find(search_root, f'{bl}_ratio.csv')

    if not bp_bl_path:
        raise FileNotFoundError(f"Mancante: {bl}_bp.csv")
    if not ratio_bl_path:
        raise FileNotFoundError(f"Mancante: {bl}_ratio.csv")

    bp_bl_stats = _find_stats_csv(bp_bl_path)
    ratio_bl_stats = _find_stats_csv(ratio_bl_path)

    if not bp_bl_stats:
        raise FileNotFoundError(f"Mancante stats: {bl}_bp_stats.csv")
    if not ratio_bl_stats:
        raise FileNotFoundError(f"Mancante stats: {bl}_ratio_stats.csv")

    df_bl_bp_stats = pd.read_csv(bp_bl_stats)
    df_bl_ratio_stats = pd.read_csv(ratio_bl_stats)

    for task in TASKS:
        bp_task_path = _find(search_root, f'{task}_bp.csv')
        ratio_task_path = _find(search_root, f'{task}_ratio.csv')
        if not bp_task_path:
            raise FileNotFoundError(f"Mancante: {task}_bp.csv")
        if not ratio_task_path:
            raise FileNotFoundError(f"Mancante: {task}_ratio.csv")

        df_task_bp_full    = pd.read_csv(bp_task_path)
        df_task_ratio_full = pd.read_csv(ratio_task_path)

        # --- Filtraggio per indipendenza statistica (no overlap) ---
        df_task_bp    = _filter_independent_epochs(df_task_bp_full,    epoch_sec)
        df_task_ratio = _filter_independent_epochs(df_task_ratio_full, epoch_sec)

        pairs = (
            [(m, df_task_bp,    'Bandpower', df_bl_bp_stats,    BP_STATS_MEDIAN_COL[m])    for m in BP_METRICS_RAW] +
            [(m, df_task_ratio, 'Ratio',     df_bl_ratio_stats, RATIO_STATS_MEDIAN_COL[m]) for m in RATIO_METRICS_RAW]
        )

        for metric, df_task, dtype, df_stats, stats_median_col in pairs:
            if metric not in df_task.columns:
                continue
            if stats_median_col not in df_stats.columns:
                continue

            t = pd.to_numeric(df_task[metric], errors='coerce').dropna().to_numpy()
            if len(t) < 3:
                continue

            # Usa la MEDIANA della baseline (coerente con Wilcoxon)
            baseline_median = pd.to_numeric(
                df_stats.iloc[0][stats_median_col], errors='coerce'
            )
            if pd.isna(baseline_median):
                continue

            t_finite = t[np.isfinite(t)]
            if len(t_finite) < 3:
                continue

            try:
                diffs = t_finite - float(baseline_median)
                if np.all(diffs == 0):
                    continue
                res_w = wilcoxon(diffs)
                w_stat, p_val = res_w.statistic, res_w.pvalue

                # Effect size r = |Z| / sqrt(N_eff)
                # N_eff e' gia' quello post-filtraggio (epoche indipendenti)
                n_eff = len(t_finite)
                mu_w    = n_eff * (n_eff + 1) / 4
                sigma_w = np.sqrt(n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24)
                z_val   = (w_stat - mu_w) / (sigma_w + 1e-10)
                eff_size = abs(z_val) / np.sqrt(n_eff)
            except Exception:
                continue

            results.append({
                'analysis':         'wilcoxon_baseline_vs_task',
                'Comparison':       f'{bl} vs {task}',
                'Type':             dtype,
                'Metric':           metric,
                'W_stat':           round(float(w_stat), 4),
                'p_value':          p_val,
                'effect_size_r':    round(eff_size, 4),
                'baseline_median':  float(baseline_median),  # FIX: era "baseline_mean"
                'task_mean':        float(np.mean(t_finite)),
                'n_eff':            n_eff,                   # N effettivo post-filtraggio
            })

    df = pd.DataFrame(results)
    if df.empty:
        print("  Nessun risultato Wilcoxon.")
        return df

    _, df['p_fdr'], _, _ = multipletests(df['p_value'], method='fdr_bh')

    sig = df[df['p_fdr'] < alpha]
    print(f"  Confronti totali: {len(df)} | Significativi (p_fdr<{alpha}): {len(sig)}")

    df_export = _format_csv_numeric_columns(
        df, ['W_stat', 'p_value', 'p_fdr', 'effect_size_r', 'baseline_median', 'task_mean']
    )
    _save_csv(df_export, out_dir, 'statistical_comparison_results.csv')
    return df


# =============================================================================
# 2 -- CONFRONTO TASK VS EMOTIV PM SCALED
# =============================================================================

def _compute_emotiv_vs_eeg(df_m, pm_prefix, task, metric_key,
                            allowed_suffixes=None, suffix=""):
    """
    Analisi EEG vs Emotiv su epoche NON sovrapposte.

    Metriche calcolate
    ------------------
    - Spearman rho  [principale, FDR]: concordanza monotonica tra sistemi
                    con scale diverse. Non assume linearita' ne' normalita'.
    - Pearson r     [descrittivo]: covariazione lineare. Sensibile a offset
                    di scala; riportato a titolo informativo.
    - DTW distance  [descrittivo]: distanza di forma su serie z-scored.
                    Non e' un test inferenziale, non entra in FDR.
    """
    results = []

    if allowed_suffixes is None:
        allowed_suffixes = ['raw_norm', 'scaled']

    pm_cols = [f"{pm_prefix}.{s}" for s in allowed_suffixes
               if f"{pm_prefix}.{s}" in df_m.columns]
    if not pm_cols:
        return []

    mcfg = cst.METRICS_CONFIG.get(metric_key, {})
    ratio_name = mcfg.get('ratios', [None])[0]
    if not ratio_name:
        return []

    eeg_col = f"ratio.{ratio_name}.avg"
    if eeg_col not in df_m.columns:
        candidates = [c for c in df_m.columns if c.startswith('ratio.') and c.endswith('.avg')]
        if candidates:
            eeg_col = candidates[0]
        else:
            return []

    # Filtra epoche indipendenti prima dei test
    df_ind = _filter_independent_epochs(df_m)

    for pm_col in pm_cols:
        temp_df = df_ind[[eeg_col, pm_col]].dropna()
        if len(temp_df) < 5:
            continue

        eeg_s    = temp_df[eeg_col].to_numpy()
        emotiv_s = temp_df[pm_col].to_numpy()
        n = len(eeg_s)

        # Spearman (principale)
        try:
            rho, p_spearman = spearmanr(eeg_s, emotiv_s)
        except Exception:
            rho, p_spearman = np.nan, np.nan

        # Pearson (descrittivo)
        try:
            r_pearson, p_pearson = pearsonr(eeg_s, emotiv_s)
        except Exception:
            r_pearson, p_pearson = np.nan, np.nan

        # DTW (descrittivo, su serie z-scored per confronto di forma)
        try:
            eeg_z = (eeg_s - np.mean(eeg_s)) / (np.std(eeg_s) + 1e-8)
            em_z  = (emotiv_s - np.mean(emotiv_s)) / (np.std(emotiv_s) + 1e-8)
            dtw_dist, _ = fastdtw(eeg_z, em_z, dist=lambda a, b: abs(a - b))
            dtw_dist = round(float(dtw_dist), 4)
        except Exception:
            dtw_dist = np.nan

        results.append({
            'analysis':        'vs_emotiv_internal',
            'Task':            task,
            'Metric':          f"{metric_key}{suffix}",
            'Column':          eeg_col,
            'Emotiv_ref':      pm_col,
            'n_samples':       n,
            'spearman_rho':    round(float(rho), 4),
            'spearman_p':      p_spearman,
            'spearman_interp': interpret_correlation(rho),
            'pearson_r':       round(float(r_pearson), 4),
            'pearson_p':       p_pearson,
            'dtw_distance':    dtw_dist,
        })

    return results


def run_vs_emotiv_scaled(base_dir, out_dir, emotiv_path=None):
    """
    Confronto EEG vs PM Emotiv scaled (scaled).
    Spearman e' la metrica principale; FDR applicato sui suoi p-value.
    """
    results = []
    for task in TASKS:
        for metric_key, pm_prefix in METRIC_EMOTIV_REF.items():
            if metric_key not in cst.METRICS_CONFIG:
                continue
            mcfg = cst.METRICS_CONFIG[metric_key]
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            if not fpath:
                continue
            df_m = pd.read_csv(fpath)
            results.extend(_compute_emotiv_vs_eeg(
                df_m, pm_prefix, task, metric_key,
                allowed_suffixes=['scaled']
            ))

    df = pd.DataFrame(results)
    if df.empty:
        print("  [WARN] Nessun dato PM (scaled) trovato.")
        return df

    valid_sp = df['spearman_p'].notna()
    df['p_fdr'] = np.nan
    if valid_sp.sum() > 0:
        _, p_fdr_vals, _, _ = multipletests(df.loc[valid_sp, 'spearman_p'], method='fdr_bh')
        df.loc[valid_sp, 'p_fdr'] = p_fdr_vals

    numeric_cols = ['spearman_rho', 'spearman_p', 'p_fdr', 'pearson_r', 'pearson_p', 'dtw_distance']
    _save_csv(_format_csv_numeric_columns(df, numeric_cols), out_dir, 'comparison_emotiv.csv')

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    sig = df[df['p_fdr'] < alpha]
    print(f"  Totali (Scaled): {len(df)} | Spearman sign. (p_fdr<{alpha}): {len(sig)}")
    return df


# =============================================================================
# 3 -- CONFRONTO TASK VS EMOTIV PM RAW (norm 0-1)
# =============================================================================

def run_vs_emotiv_raw(base_dir, out_dir, emotiv_path=None):
    """
    Confronto EEG vs PM Emotiv raw (colonna pm.scaled, range 0-1 sessione).
    Metodologia identica a run_vs_emotiv_scaled; differisce solo nel riferimento.
    """
    results = []
    for task in TASKS:
        for metric_key, pm_prefix in METRIC_EMOTIV_REF.items():
            if metric_key not in cst.METRICS_CONFIG:
                continue
            mcfg = cst.METRICS_CONFIG[metric_key]
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            if not fpath:
                continue
            df_m = pd.read_csv(fpath)
            results.extend(_compute_emotiv_vs_eeg(
                df_m, pm_prefix, task, metric_key,
                allowed_suffixes=['raw_norm']
            ))

    df = pd.DataFrame(results)
    if df.empty:
        print("  [WARN] Nessun dato PM (scaled) trovato.")
        return df

    valid_sp = df['spearman_p'].notna()
    df['p_fdr'] = np.nan
    if valid_sp.sum() > 0:
        _, p_fdr_vals, _, _ = multipletests(df.loc[valid_sp, 'spearman_p'], method='fdr_bh')
        df.loc[valid_sp, 'p_fdr'] = p_fdr_vals

    numeric_cols = ['spearman_rho', 'spearman_p', 'p_fdr', 'pearson_r', 'pearson_p', 'dtw_distance']
    _save_csv(_format_csv_numeric_columns(df, numeric_cols), out_dir, 'comparison_emotiv_raw.csv')

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    sig = df[df['p_fdr'] < alpha]
    print(f"  Totali (Raw/0-1): {len(df)} | Spearman sign. (p_fdr<{alpha}): {len(sig)}")
    return df


# =============================================================================
# 4 -- CONFRONTO TASK VS INFERENZA RETE NEURALE
# =============================================================================

def run_vs_network(base_dir, out_dir, network_paths=None):
    """
    Spearman rho [principale, FDR] + MAE + RMSE + Pearson r [descrittivi]
    tra metriche EEG e labels predette dalla rete neurale.

    NOTA METODOLOGICA
    -----------------
    - Spearman e' la metrica principale: le labels di rete sono discrete/
      ordinali (0,1,2,3), e la concordanza monotonica e' piu' robusta della
      covariazione lineare di Pearson in questo contesto.
    - MAE e RMSE sono metriche di errore descrittive; non entrano in FDR.
    - Pearson r e' riportato come descrittivo aggiuntivo.
    - FDR Benjamini-Hochberg su tutti i p-value Spearman dell'analisi.
    - Le epoche vengono filtrate con _filter_independent_epochs() prima
      del confronto.
    """
    if network_paths is None:
        network_paths = {}

    results = []

    for task in TASKS:
        loaded_nets = {}
        for net_key in ('sam40', 'stew', 'msd'):
            path = (network_paths.get(net_key) if isinstance(network_paths, dict) else None) \
                   or _find_inference_csv(base_dir, net_key, task)
            if not path or not os.path.isfile(path):
                print(f"  [WARN] {task}: rete '{net_key}' non trovata")
                continue
            df_net = pd.read_csv(path)
            label_col = next((c for c in ('PREDICTION', 'prediction', 'LABEL', 'label')
                              if c in df_net.columns), None)
            if not label_col:
                print(f"  [WARN] {os.path.basename(path)}: colonna label assente")
                continue
            loaded_nets[net_key] = df_net[label_col].dropna().values
            print(f"  Rete [{net_key}/{task}]: {len(loaded_nets[net_key])} campioni")

        if not loaded_nets:
            continue

        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            if not fpath:
                continue
            df_m_full = pd.read_csv(fpath)

            # Filtra epoche indipendenti prima del confronto
            df_m = _filter_independent_epochs(df_m_full)
            value_cols = _metric_value_columns(df_m)

            net_keys = ['sam40', 'msd'] if metric_key == 'stress' else ['stew'] if metric_key == 'load' else []
            for net_key in net_keys:
                if net_key not in loaded_nets:
                    continue
                nn_labels = loaded_nets[net_key]

                for col in value_cols:
                    eeg_vals = df_m[col].dropna().values
                    n = min(len(eeg_vals), len(nn_labels))
                    if n < 5:
                        continue
                    eeg_s = eeg_vals[:n]
                    nn_s  = nn_labels[:n].astype(float)

                    if np.std(eeg_s) < 1e-10:
                        continue

                    mae  = float(np.mean(np.abs(eeg_s - nn_s)))
                    rmse = float(np.sqrt(np.mean((eeg_s - nn_s) ** 2)))

                    # Spearman (principale)
                    try:
                        rho, p_spearman = spearmanr(eeg_s, nn_s)
                    except Exception:
                        rho, p_spearman = np.nan, np.nan

                    # Pearson (descrittivo)
                    try:
                        r, p_r = pearsonr(eeg_s, nn_s) if np.std(nn_s) >= 1e-10 else (np.nan, np.nan)
                    except Exception:
                        r, p_r = np.nan, np.nan

                    results.append({
                        'analysis':        'spearman_mae_rmse_vs_network',
                        'Task':            task,
                        'Metric':          metric_key,
                        'Column':          col,
                        'Network':         net_key,
                        'n_samples':       n,
                        'spearman_rho':    round(float(rho), 4),
                        'spearman_p':      p_spearman,
                        'spearman_interp': interpret_correlation(rho),
                        'mae':             round(mae, 4),
                        'rmse':            round(rmse, 4),
                        'pearson_r':       round(float(r), 4) if not np.isnan(r) else np.nan,
                        'pearson_p':       p_r,
                    })

    df = pd.DataFrame(results)
    if df.empty:
        return df

    valid_sp = df['spearman_p'].notna()
    df['p_fdr'] = np.nan
    if valid_sp.sum() > 0:
        _, p_fdr_vals, _, _ = multipletests(df.loc[valid_sp, 'spearman_p'], method='fdr_bh')
        df.loc[valid_sp, 'p_fdr'] = p_fdr_vals

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    sig = df[df['p_fdr'] < alpha]
    print(f"  Totali (Network): {len(df)} | Spearman sign. (p_fdr<{alpha}): {len(sig)}")

    _save_csv(
        _format_csv_numeric_columns(
            df, ['spearman_rho', 'spearman_p', 'p_fdr', 'mae', 'rmse', 'pearson_r', 'pearson_p']
        ),
        out_dir, 'comparison_network.csv'
    )
    return df


# =============================================================================
# VISUALIZZAZIONE CURVE (opzione 5)
# =============================================================================

def _curve_metric_from_filename(filename):
    fname = os.path.basename(filename).lower()
    if 'load' in fname:   return 'tli'
    if 'stress' in fname: return 'bar'
    if 'attention' in fname: return 'ei'
    return None



import tkinter as tk
from tkinter import ttk

class InteractiveCurveComparisonApp:
    def __init__(self, base_dir, plotter, task_payloads):
        self.base_dir = base_dir
        self.plotter = plotter
        self.task_payloads = task_payloads
        
        order_pref = ['stroop', 'sart', 'arithmetic', 'baseline']
        def _sort_key(t):
            t_low = t.lower()
            for i, p in enumerate(order_pref):
                if p in t_low: return i
            return 999
        self.tasks_ordered = sorted([p[0] for p in task_payloads], key=_sort_key)
        
        self.root = tk.Tk()
        self.root.title("Visualizzazione Curve di Confronto (Interactive)")
        
        try:
            self.root.state('zoomed')
        except tk.TclError:
            self.root.attributes('-zoomed', True)
        self.root.attributes('-topmost', True)
        self.root.attributes('-topmost', False)
        self.root.lift()
        self.root.focus_force()
            
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True)
        
        self.vars_map = {}
        self.canvas_map = {}
        self.fig_map = {}
        self.ax_map = {}
        self.cursors_map = {}
        self.metrics_label_map = {}
        self.trend_vars = {}
        self.show_original_bg_vars = {}
        self.ssa_components_vars = {}
        self.ssa_labels = {}
        self.ssa_sliders = {}
        self.cb_bg_widgets = {}
        self.show_stats_var = tk.BooleanVar(value=False)
        self.show_baseline_var = tk.BooleanVar(value=False)
        self.show_baseline_vars = {}
        
        self._ignore_updates = False
        self._pending_after = {}
        
        self._build_discovery_map()
        
        self.task_tabs = {}
        for task in self.tasks_ordered:
            self._create_task_tab(task)
            
        self._create_settings_tab()
        self._update_notebook_tabs()
        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

    def _build_discovery_map(self):
        self.discovery = {}
        task_map = {task: (eeg_files, network_paths) for task, eeg_files, network_paths in self.task_payloads}
        for task in self.tasks_ordered:
            eeg_files, network_paths = task_map.get(task, ([], None))
            task_info = {'bands': {}, 'ratios': {}, 'pm_fields': {}, 'network': {}}
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                try:
                    df_head = pd.read_csv(fpath, nrows=1)
                    for col in df_head.columns:
                        col_str = str(col).lower()
                        if col_str.startswith('band.'):
                            task_info['bands'][col] = mk
                        elif col_str.startswith('ratio.'):
                            task_info['ratios'][col] = mk
                        elif col_str.startswith('pm.') and col_str.endswith(('.scaled', '.raw_norm')):
                            task_info['pm_fields'][col] = mk
                except Exception: pass
            
            if network_paths:
                if network_paths.get('sam40'): task_info['network']['sam40'] = 'bar'
                if network_paths.get('stew'):  task_info['network']['stew'] = 'tli'
                if network_paths.get('msd'):   task_info['network']['msd'] = 'bar'
            
            self.discovery[task] = task_info

    def _create_task_tab(self, task):
        task_tab = tk.Frame(self.notebook)
        self.notebook.add(task_tab, text=task.upper())
        self.task_tabs[task] = task_tab
        
        pw = ttk.PanedWindow(task_tab, orient='horizontal')
        pw.pack(fill='both', expand=True, padx=5, pady=5)
        
        # --- LEFT PANEL: scrollable wrapper ---
        left_outer = tk.Frame(pw, width=220)   # larghezza minima aumentata
        left_outer.pack_propagate(False)

        left_canvas = tk.Canvas(left_outer, width=210, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_outer, orient='vertical', command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        left_scrollbar.pack(side='right', fill='y')
        left_canvas.pack(side='left', fill='both', expand=True)

        # Frame interno che contiene effettivamente i checkbox
        left_panel = tk.Frame(left_canvas)
        left_canvas_window = left_canvas.create_window((0, 0), window=left_panel, anchor='nw')

        def _on_left_frame_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox('all'))

        def _on_canvas_configure(event):
            left_canvas.itemconfig(left_canvas_window, width=event.width)

        left_panel.bind('<Configure>', _on_left_frame_configure)
        left_canvas.bind('<Configure>', _on_canvas_configure)

        # Scroll con rotella del mouse
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        left_canvas.bind('<MouseWheel>', _on_mousewheel)
        left_panel.bind('<MouseWheel>', _on_mousewheel)

        def _bind_mousewheel_recursive(widget):
            widget.bind('<MouseWheel>', _on_mousewheel)
            for child in widget.winfo_children():
                _bind_mousewheel_recursive(child)

        left_panel.bind('<Map>', lambda e: _bind_mousewheel_recursive(left_panel))
        # ---------------------------------------

        right_panel = tk.Frame(pw)

        pw.add(left_outer, weight=1)   # era: pw.add(left_panel, weight=1)
        pw.add(right_panel, weight=4)
        
        discovery = self.discovery[task]
        
        lf_bands = tk.LabelFrame(left_panel, text="BANDS", padx=5, pady=5)
        lf_bands.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_bands, discovery['bands'], 'band', ['theta', 'alpha', 'betal', 'betah'])
        
        lf_ratios = tk.LabelFrame(left_panel, text="RATIOS", padx=5, pady=5)
        lf_ratios.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_ratios, discovery['ratios'], 'ratio', ['tli', 'bar', 'ei'])
        
        lf_pm = tk.LabelFrame(left_panel, text="EMOTIV PM", padx=5, pady=5)
        lf_pm.pack(fill='x', pady=2)
        for col, mk in sorted(discovery['pm_fields'].items()):
            self._add_checkbox(task, lf_pm, col, col, 'pm_fields', mk, indent=False)
            
        lf_inf = tk.LabelFrame(left_panel, text="INFERENCE", padx=5, pady=5)
        lf_inf.pack(fill='x', pady=2)
        for net_key, mk in sorted(discovery['network'].items()):
            label = f"SAM40 (Stress)" if net_key == 'sam40' else f"MSD (Stress)" if net_key == 'msd' else f"STEW (Load)" if net_key == 'stew' else net_key.upper()
            self._add_checkbox(task, lf_inf, label, net_key, 'network', mk, indent=False)
            
        lf_eq = tk.LabelFrame(left_panel, text="EEG QUALITY", padx=5, pady=5)
        lf_eq.pack(fill='x', pady=2)
        parent_eq_var = self._add_checkbox(task, lf_eq, 'EQ.OVERALL', 'EQ.OVERALL', 'eeg_quality', None, indent=False)
        child_eq_vars = []
        child_eq_frame = tk.Frame(lf_eq)
        child_eq_frame.pack(fill='x', padx=(20, 0))
        for col in ('EQ.T7', 'EQ.T8'):
            short_text = col.split('.')[-1].upper()
            c_var = self._add_checkbox(task, child_eq_frame, short_text, col, 'eeg_quality', None, indent=False, side='left')
            child_eq_vars.append(c_var)
            
        def make_eq_toggle(pv, cvs):
            def _toggle(*args):
                if not pv.get():
                    for cv in cvs: cv.set(False)
            return _toggle
        parent_eq_var.trace_add('write', make_eq_toggle(parent_eq_var, child_eq_vars))
            
        # Control Frame for Trend Method Dropdown
        ctrl_frame = tk.Frame(right_panel)
        ctrl_frame.pack(fill='x', pady=(0, 5))
        
        tk.Label(ctrl_frame, text="Trend Method:", font=("Arial", 10, "bold")).pack(side='left', padx=(5, 5))
        
        trend_methods = ["Originale", "Regressione", "Singular Spectrum Analysis (SSA)"]
        trend_var = tk.StringVar(value="Originale")
        self.trend_vars[task] = trend_var
        
        combo = ttk.Combobox(ctrl_frame, textvariable=trend_var, values=trend_methods, state="readonly", width=35)
        combo.pack(side='left', padx=5)
        combo.bind("<<ComboboxSelected>>", lambda event, t=task: self._on_trend_method_changed(t))

        show_bg_var = tk.BooleanVar(value=False)
        self.show_original_bg_vars[task] = show_bg_var
        cb_bg = tk.Checkbutton(ctrl_frame, text="Mostra originale in background", variable=show_bg_var, font=("Arial", 9),
                               command=lambda t=task: self._on_show_original_bg_changed(t))
        cb_bg.pack(side='left', padx=(15, 5))
        self.cb_bg_widgets[task] = cb_bg

        show_bl_var = tk.BooleanVar(value=True)
        self.show_baseline_vars[task] = show_bl_var
        tk.Checkbutton(ctrl_frame, text="Mostra baseline", variable=show_bl_var, font=("Arial", 9),
                       command=lambda t=task: self._on_show_baseline_changed(t)).pack(side='left', padx=(10, 5))

        # Slider per N_COMPONENTS SSA (nascosto di default)
        ssa_var = tk.IntVar(value=2)
        self.ssa_components_vars[task] = ssa_var
        
        ssa_label = tk.Label(ctrl_frame, text="SSA Components: 2", font=("Arial", 9))
        ssa_slider = tk.Scale(ctrl_frame, from_=1, to=10, resolution=1, orient='horizontal', variable=ssa_var, length=120, showvalue=False, command=lambda val, t=task: self._on_ssa_components_changed(t))
        
        self.ssa_labels[task] = ssa_label
        self.ssa_sliders[task] = ssa_slider
        
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        
        fig = Figure(figsize=(10, 5))
        fig.subplots_adjust(left=0.08, right=0.88, bottom=0.15, top=0.9)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=right_panel)
        toolbar = NavigationToolbar2Tk(canvas, right_panel)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        lbl_frame = tk.Frame(right_panel)
        lbl_frame.pack(fill='x', pady=5)
        lbl_metrics = tk.Text(lbl_frame, font=("Consolas", 9), height=6, wrap="word", bg="#f8f8f8")
        scrollbar = tk.Scrollbar(lbl_frame, command=lbl_metrics.yview)
        lbl_metrics.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        lbl_metrics.pack(side="left", fill="both", expand=True)
        lbl_metrics.insert("1.0", "Seleziona serie per visualizzare le info e calcolare le metriche.\n")
        lbl_metrics.config(state="disabled")
        
        self.fig_map[task] = fig
        self.ax_map[task] = ax
        self.canvas_map[task] = canvas
        self.metrics_label_map[task] = lbl_metrics
        
        self._set_empty_ax(task)

    def _populate_hierarchical(self, task, parent, item_dict, cat_prefix, order_keys):
        groups = {}
        for col, mk in item_dict.items():
            parts = str(col).split('.')
            if len(parts) >= 3:
                name = parts[1].lower()
                ch = parts[2].lower()
                if ch in ('avg', 't7', 't8'):
                    if name not in groups: groups[name] = {}
                    groups[name][ch] = (col, mk)
        
        sorted_names = sorted(groups.keys(), key=lambda x: order_keys.index(x) if x in order_keys else 999)
        
        for name in sorted_names:
            grp = groups[name]
            if 'avg' in grp:
                col, mk = grp['avg']
                parent_var = self._add_checkbox(task, parent, col, col, cat_prefix, mk, indent=False)
                
                child_vars = []
                if 't7' in grp or 't8' in grp:
                    child_frame = tk.Frame(parent)
                    child_frame.pack(fill='x', padx=(20, 0))
                    for ch in ('t7', 't8'):
                        if ch in grp:
                            c_col, c_mk = grp[ch]
                            short_text = c_col.split('.')[-1].upper()
                            c_var = self._add_checkbox(task, child_frame, short_text, c_col, cat_prefix, c_mk, indent=False, side='left')
                            child_vars.append(c_var)
                
                def make_toggle(pv, cvs):
                    def _toggle(*args):
                        if not pv.get():
                            for cv in cvs: cv.set(False)
                    return _toggle
                parent_var.trace_add('write', make_toggle(parent_var, child_vars))

    def _get_task_x_limits(self, task):
        t0, t1 = 0, 100
        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, _ = task_data_info
            if eeg_files:
                try:
                    df = pd.read_csv(eeg_files[0])
                    if 'start_timestamp_rel' in df.columns:
                        mn = df['start_timestamp_rel'].min()
                        mx = df['start_timestamp_rel'].max()
                        if pd.notna(mn) and pd.notna(mx): return mn, mx
                    elif 'start_timestamp' in df.columns:
                        t_min = df['start_timestamp'].min()
                        t_max = df['start_timestamp'].max()
                        if pd.notna(t_min) and pd.notna(t_max): return 0, (t_max - t_min)
                except Exception:
                    pass
        return t0, t1

    def _apply_common_x_skeleton(self, task, ax):
        import matplotlib.ticker as ticker
        import numpy as np
        
        t0, t1 = self._get_task_x_limits(task)
        duration = t1 - t0
        if duration <= 0: duration = 100
        pad = duration * 0.05
        
        ax.set_xlim(t0 - pad, t1 + pad)
        ax.set_xticks(np.linspace(t0, t1, 7))
        
        def _time_formatter(val, pos):
            sign = "-" if val < 0 else ""
            v = abs(val)
            mins = int(v // 60)
            secs = int(v % 60)
            return f"{sign}{mins:02d}:{secs:02d}"
            
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_time_formatter))
        ax.set_xlabel("Time (MM:SS)")
        ax.set_title(f"{task.upper()}")
        ax.grid(True, alpha=0.2, axis='x')

    def _apply_common_y_skeleton(self, ax):
        import numpy as np
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_ylabel("")

    def _set_empty_ax(self, task):
        ax = self.ax_map[task]
        ax.clear()
        for twin in self.fig_map[task].axes:
            if twin is not ax:
                twin.remove()
                
        self._apply_common_x_skeleton(task, ax)
        self._apply_common_y_skeleton(ax)
        
        t0, t1 = self._get_task_x_limits(task)
        mid_x = (t0 + t1) / 2
        ax.text(mid_x, 0.5, "Nessuna curva selezionata", 
                ha='center', va='center', color='gray', fontsize=12, alpha=0.7)

    def _add_checkbox(self, task, parent, text, value_id, category, mk, indent=False, side='top'):
        var = tk.BooleanVar(value=False)
        padx = (20, 0) if indent else (0, 0)
        cb = tk.Checkbutton(parent, text=text, variable=var, anchor='w')
        cb.pack(side=side, fill='x', padx=padx)

        self.vars_map[(task, category, value_id)] = (var, mk)

        def _trace(*args):
            if self._ignore_updates:
                return
            self._ignore_updates = True
            new_val = var.get()

            # Propaga la selezione a tutti gli altri task
            for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                if ot != task and ocat == category and ovid == value_id:
                    ovar.set(new_val)

            # Mutua esclusione globale
            if new_val:
                if category == 'network':
                    for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                        if ocat == category and ovid != value_id:
                            ovar.set(False)
                elif category in ('band', 'ratio', 'pm_fields'):
                    parts = str(value_id).split('.')
                    if len(parts) >= 2:
                        base_name = parts[1]
                        for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                            if ocat == category and ovid != value_id:
                                oparts = str(ovid).split('.')
                                if len(oparts) >= 2 and oparts[1] != base_name:
                                    ovar.set(False)

            self._ignore_updates = False

            for t in self.tasks_ordered:
                self._schedule_update(t)

        var.trace_add('write', _trace)
        return var

    def _schedule_update(self, task):
        if self._ignore_updates:
            return
        if self._pending_after.get(task):
            self.root.after_cancel(self._pending_after[task])
        self._pending_after[task] = self.root.after(200, lambda t=task: self._update_plot(t))

    def _on_trend_method_changed(self, task):
        new_val = self.trend_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_vars:
                self.trend_vars[t].set(new_val)
            if t in self.ssa_sliders and t in self.ssa_labels:
                if new_val == "Singular Spectrum Analysis (SSA)":
                    self.ssa_labels[t].pack(side='left', padx=(10, 0), before=self.cb_bg_widgets[t])
                    self.ssa_sliders[t].pack(side='left', padx=(5, 5), before=self.cb_bg_widgets[t])
                else:
                    self.ssa_labels[t].pack_forget()
                    self.ssa_sliders[t].pack_forget()
        self._schedule_update(task)

    def _on_ssa_components_changed(self, task, val=None):
        if self._ignore_updates:
            return
        new_val = self.ssa_components_vars[task].get()
        self._ignore_updates = True
        for t in self.tasks_ordered:
            if t in self.ssa_components_vars:
                self.ssa_components_vars[t].set(new_val)
            if t in self.ssa_labels:
                self.ssa_labels[t].config(text=f"SSA Components: {new_val}")
        self._ignore_updates = False
        self._schedule_update(task)

    def _on_show_original_bg_changed(self, task):
        new_val = self.show_original_bg_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_original_bg_vars:
                self.show_original_bg_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_show_baseline_changed(self, task):
        new_val = self.show_baseline_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_baseline_vars:
                self.show_baseline_vars[t].set(new_val)
        self._schedule_update(task)

    def _set_metrics_text(self, task, text):
        widget = self.metrics_label_map[task]
        widget.config(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.config(state="disabled")

    def _on_tab_changed(self, event):
        try:
            selected_tab = self.notebook.select()
            if not selected_tab:
                return
            for task, tab_frame in self.task_tabs.items():
                if str(tab_frame) == selected_tab:
                    self._schedule_update(task)
                    break
        except Exception as e:
            print(f"[UI] Errore in _on_tab_changed: {e}")

    def _update_plot(self, task):
        selection = {
            'tli': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'eeg_quality': [],
        }
        
        any_selected = False
        for (t, cat, val_id), (var, mk) in self.vars_map.items():
            if t == task and var.get():
                any_selected = True
                if cat == 'band': selection[mk]['bands'].append(val_id)
                elif cat == 'ratio': selection[mk]['ratios'].append(val_id)
                elif cat == 'pm_fields': selection[mk]['pm_fields'].append(val_id)
                elif cat == 'network': selection[mk]['network'].append(val_id)
                elif cat == 'eeg_quality': selection['eeg_quality'].append(val_id)
        
        ax = self.ax_map[task]
        fig = self.fig_map[task]
        canvas = self.canvas_map[task]
        
        # Rimuove il vecchio cursore se presente per evitare tooltip "nel vuoto"
        if task in self.cursors_map and self.cursors_map[task] is not None:
            try:
                self.cursors_map[task].remove()
            except Exception:
                pass
            self.cursors_map[task] = None
            
        ax.clear()
        for twin in fig.axes:
            if twin is not ax:
                twin.remove()
                
        if not any_selected:
            self._set_empty_ax(task)
            canvas.draw()
            self._set_metrics_text(task, "Seleziona due serie per calcolare le metriche.")
            return

        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, network_paths = task_data_info
            try:
                trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
                show_bg = self.show_original_bg_vars[task].get() if task in self.show_original_bg_vars else False
                ssa_comps = self.ssa_components_vars[task].get() if task in self.ssa_components_vars else 2
                show_bl = self.show_baseline_vars[task].get() if task in self.show_baseline_vars else True
                self.cursors_map[task] = self.plotter.plot_curve_comparison(
                    eeg_norm_global_files=eeg_files,
                    network_path=network_paths,
                    selected_series=selection,
                    embedded_ax=ax,
                    embedded_fig=fig,
                    trend_method=trend_meth,
                    show_original_bg=show_bg,
                    ssa_components=ssa_comps,
                    show_baseline=show_bl
                )
            except Exception as e:
                print(f"[UI] Errore nel plot: {e}")
                
        canvas.draw()
        self._update_metrics(task, selection, task_data_info)

    def _update_metrics(self, task, selection, task_data_info):
        if not task_data_info: return
        _, eeg_files, network_paths = task_data_info
        
        trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
        
        # Calculate t_global_start
        t_global_start = None
        for fpath in eeg_files:
            try:
                df = pd.read_csv(fpath)
                if not df.empty and 'start_timestamp' in df.columns and 'start_timestamp_rel' in df.columns:
                    t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]
                    break
            except Exception:
                pass

        series_data = []
        try:
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                df = pd.read_csv(fpath)
                if df.empty or 'start_timestamp' not in df.columns: continue
                
                sel = selection.get(mk, {})
                for col in sel.get('ratios', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('bands', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('pm_fields', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        is_scaled = col.endswith('.scaled')
                        if not sub_df.empty and trend_meth != "Originale" and not is_scaled:
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"PM {col}", 'data': sub_df})

            # EEG Quality
            selected_eq = selection.get('eeg_quality', [])
            if selected_eq:
                records_dir = self.base_dir
                marker_files = glob.glob(os.path.join(records_dir, '*_intervalMarker.csv'))
                raw_files = [f for f in glob.glob(os.path.join(records_dir, '*.pm.bp.csv')) if not f.endswith('.NOHEAD.csv')]
                
                if not marker_files:
                    marker_files = glob.glob(os.path.join(records_dir, '**', '*_intervalMarker.csv'), recursive=True)
                if not raw_files:
                    raw_files = [f for f in glob.glob(os.path.join(records_dir, '**', '*.pm.bp.csv'), recursive=True) if not f.endswith('.NOHEAD.csv')]
                
                if raw_files and marker_files:
                    df_raw = pd.read_csv(raw_files[0], header=1)
                    df_marker = pd.read_csv(marker_files[0])
                    
                    task_row = None
                    for _, row in df_marker.iterrows():
                        m_type = str(row.get('type', '')).lower().replace('_', '')
                        t_norm = task.lower().replace('_', '')
                        if 'arithmetic' in t_norm: t_norm = 'arithmetic'
                        if 'arithmetic' in m_type: m_type = 'arithmetic'
                        if t_norm in m_type or m_type in t_norm:
                            task_row = row
                            break
                    
                    t_start, t_end = None, None
                    if task_row is not None:
                        t_start = float(task_row['timestamp'])
                        t_end = t_start + float(task_row['duration'])
                    
                    if t_start is not None and t_end is not None:
                        raw_ts = pd.to_numeric(df_raw['Timestamp'], errors='coerce')
                        mask_raw = (raw_ts >= t_start) & (raw_ts <= t_end)
                        df_task_raw = df_raw[mask_raw].copy()
                        
                        if not df_task_raw.empty:
                            for col in selected_eq:
                                if col in df_task_raw.columns:
                                    vals = pd.to_numeric(df_task_raw[col], errors='coerce')
                                    if col == 'EQ.OVERALL':
                                        y_vals = vals / 100.0
                                    elif col in ('EQ.T7', 'EQ.T8'):
                                        y_vals = vals / 4.0
                                    else:
                                        y_vals = vals
                                    
                                    start_rel = df_task_raw['Timestamp'] - t_global_start if t_global_start is not None else None
                                    eq_cols = {
                                        col: y_vals,
                                        'start_timestamp': df_task_raw['Timestamp']
                                    }
                                    if start_rel is not None:
                                        eq_cols['start_timestamp_rel'] = start_rel
                                    eq_df = pd.DataFrame(eq_cols).dropna()
                                    series_data.append({
                                        'name': f"EEG {col}",
                                        'data': eq_df
                                    })
                        
            if network_paths:
                for ds, mk_ref in [('stew', 'tli'), ('sam40', 'bar'), ('msd', 'bar')]:
                    sel = selection.get(mk_ref, {})
                    net_sel = sel.get('network')
                    if net_sel and ds in network_paths:
                        if isinstance(net_sel, list) and ds not in net_sel:
                            continue
                        df_net = pd.read_csv(network_paths[ds])
                        pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            if label_col:
                                df_pairs = df_net[[pred_col, label_col]].dropna().drop_duplicates()
                                df_pairs[pred_col] = pd.to_numeric(df_pairs[pred_col], errors='coerce')
                                df_pairs = df_pairs.dropna(subset=[pred_col]).sort_values(by=pred_col)
                                unique_preds = df_pairs[pred_col].tolist()
                                N = len(unique_preds)
                                levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                            else:
                                unique_preds = sorted(df_net[pred_col].dropna().unique())
                                N = len(unique_preds)
                                levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                            vals = pd.to_numeric(df_net[pred_col], errors='coerce').map(pred_to_y).fillna(0.0)
                            
                            start_rel = df_net['timestamp'] - t_global_start if t_global_start is not None else None
                            net_cols = {
                                'val': vals.values,
                                'start_timestamp': df_net['timestamp'].values
                            }
                            if start_rel is not None:
                                net_cols['start_timestamp_rel'] = start_rel.values
                            series_data.append({'name': f"NN {ds.upper()}", 
                                                'data': pd.DataFrame(net_cols)})
        except Exception as e:
            self._set_metrics_text(task, f"Errore caricamento dati: {e}")
            return

        debug_log = "[DEBUG LOG - Loaded Data Series]\n"
        for s in series_data:
            s_name = s['name']
            s_df = s['data']
            n_epochs = len(s_df)
            debug_log += f"• {s_name}: {n_epochs} epoche/campioni\n"
            if n_epochs > 0:
                first_row = s_df.iloc[0]
                last_row = s_df.iloc[-1]
                
                t_start = first_row.get('start_timestamp')
                t_end = last_row.get('start_timestamp')
                rel_start = first_row.get('start_timestamp_rel')
                rel_end = last_row.get('start_timestamp_rel')
                
                t_start_str = f"{t_start:.3f}" if t_start is not None else "N/D"
                t_end_str = f"{t_end:.3f}" if t_end is not None else "N/D"
                rel_start_str = f"{rel_start:.3f}s" if rel_start is not None else "N/D"
                rel_end_str = f"{rel_end:.3f}s" if rel_end is not None else "N/D"
                
                debug_log += f"  - Inizio: abs={t_start_str}, rel={rel_start_str}\n"
                debug_log += f"  - Fine:   abs={t_end_str}, rel={rel_end_str}\n"
            debug_log += "\n"
            
        if len(series_data) != 2:
            debug_log += f"\n[METRICS COMPARISON]\nSelezionate {len(series_data)} serie. Selezionane esattamente 2 per calcolare le metriche.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        s1, s2 = series_data[0], series_data[1]
        df1, df2 = s1['data'].copy(), s2['data'].copy()
        
        c1 = [c for c in df1.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        c2 = [c for c in df2.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        df1 = df1.rename(columns={c1: 'val1', 'start_timestamp': 'ts'})
        df2 = df2.rename(columns={c2: 'val2', 'start_timestamp': 'ts'})
        
        merged = pd.merge_asof(df1.sort_values('ts'), df2.sort_values('ts'), on='ts', 
                               tolerance=1.0, direction='nearest').dropna()
        
        if len(merged) < 5:
            debug_log += f"\n[METRICS COMPARISON]\nPochi punti in comune (<5) per il calcolo delle metriche.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        if not self.show_stats_var.get():
            debug_log += f"\n[METRICS COMPARISON]\nConfronto: {s1['name']} vs {s2['name']} ({len(merged)} campioni)\n"
            self._set_metrics_text(task, debug_log)
            return
            
        v1, v2 = merged['val1'].values, merged['val2'].values
        
        try:
            spearman_val, _ = spearmanr(v1, v2)
            pearson_val, _  = pearsonr(v1, v2)
            rmse_val = np.sqrt(np.mean((v1 - v2)**2))
            
            z1 = (v1 - np.mean(v1)) / (np.std(v1) + 1e-8)
            z2 = (v2 - np.mean(v2)) / (np.std(v2) + 1e-8)
            dtw_val, _ = fastdtw(z1, z2, dist=lambda a, b: abs(a - b))
            
            res_text = (f"\n[METRICS COMPARISON]\n"
                        f"Confronto: {s1['name']} vs {s2['name']} ({len(merged)} campioni)\n"
                        f"Spearman (Prc): {spearman_val:.4f}  |  Pearson (Ind): {pearson_val:.4f}\n"
                        f"DTW (z-score): {dtw_val:.4f}  |  RMSE: {rmse_val:.4f}")
            debug_log += res_text
            self._set_metrics_text(task, debug_log)
        except Exception as e:
            debug_log += f"\n[METRICS COMPARISON]\nErrore nel calcolo: {e}\n"
            self._set_metrics_text(task, debug_log)

    def _on_show_stats_changed(self):
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _update_notebook_tabs(self):
        visible_tasks = []
        for task in self.tasks_ordered:
            is_bl = 'baseline' in task.lower()
            if not is_bl or self.show_baseline_var.get():
                visible_tasks.append(task)
        
        current_tabs = self.notebook.tabs()
        for tab in current_tabs:
            self.notebook.forget(tab)
            
        for task in visible_tasks:
            self.notebook.add(self.task_tabs[task], text=task.upper())
        self.notebook.add(self.settings_tab, text="SETTINGS")

    def _on_show_baseline_tab_changed(self):
        self._update_notebook_tabs()

    def _create_settings_tab(self):
        self.settings_tab = tk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text="SETTINGS")
        settings_tab = self.settings_tab
        
        # Checkbox per attivare/disattivare visualizzazione statistiche
        stats_frame = tk.LabelFrame(settings_tab, text="Visualizzazione Curve & Metriche", padx=10, pady=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        cb_stats = tk.Checkbutton(stats_frame, text="Mostra statistiche di confronto (Spearman, Pearson, DTW, RMSE)", 
                                  variable=self.show_stats_var, command=self._on_show_stats_changed)
        cb_stats.pack(anchor='w')
        
        cb_baseline = tk.Checkbutton(stats_frame, text="Mostra scheda Baseline", 
                                     variable=self.show_baseline_var, command=self._on_show_baseline_tab_changed)
        cb_baseline.pack(anchor='w')

        # Box per le costanti in evidenza
        highlight_frame = tk.LabelFrame(settings_tab, text="Parametri Chiave in Evidenza", padx=10, pady=10, fg="darkblue", font=("Arial", 10, "bold"))
        highlight_frame.pack(fill='x', padx=10, pady=5)
        
        hl_text = ""
        hl_text += f"NORM_TYPE             : {cst.NORM_TYPE}\n"
        hl_text += f"USE_LOG_FOR_VARIATION : {cst.USE_LOG_FOR_VARIATION}\n"
        
        smooth_info = f"{cst.SMOOTH_TYPE}"
        if cst.SMOOTH_DATA:
            if cst.SMOOTH_TYPE == "filter":
                smooth_info += f" (Enabled, Mode: {cst.FILTER_TYPE}, Window: {cst.FILTER_WINLEN_SEC}s)"
            elif cst.SMOOTH_TYPE == "ssa":
                smooth_info += f" (Enabled, SSA Degree: {cst.SSA_DEGREE})"
            else:
                smooth_info += " (Enabled)"
        else:
            smooth_info += " (Disabled)"
        hl_text += f"SMOOTH_TYPE           : {smooth_info}\n"
        
        hl_text += f"ALPHA_WEIGHTS         : {cst.ALPHA_WEIGHTS}\n"
        
        winsor_info = f"{cst.WINSORIZE}"
        if cst.WINSORIZE:
            winsor_info += f" (Lower Q: {cst.WINSOR_LOWER_Q}, Upper Q: {cst.WINSOR_UPPER_Q})"
            if getattr(cst, "WINSOR_ON_BANDS", True):
                winsor_info += " [ON BANDS]"
            else:
                winsor_info += " [ON VARIATIONS]"
        hl_text += f"WINSORIZE             : {winsor_info}\n"
        hl_text += f"USE_BAND_AVG          : {cst.USE_BAND_AVG}\n"
        hl_text += f"FREQ_RANGE            : {cst.FREQ_RANGE} Hz\n"
        hl_text += f"BANDS                 : {cst.BANDS}\n"
        hl_text += f"EPOCH_SEC / SAMPLES   : {cst.EPOCH_SEC}s / {cst.EPOCH_SAMPLES} samples\n"
        hl_text += f"STEP_SEC / SAMPLES    : {cst.STEP_SEC}s / {cst.STEP_SAMPLES} samples\n"
        hl_text += f"OVERLAP_SEC / SAMPLES : {cst.OVERLAP_SEC}s / {cst.OVERLAP_SAMPLES} samples"
        
        hl_widget = tk.Text(highlight_frame, font=("Consolas", 10, "bold"), bg="#eef2fa", fg="#1a365d", wrap="none", height=12, relief="flat", padx=10, pady=10)
        hl_widget.pack(fill='x')
        hl_widget.insert("1.0", hl_text)
        hl_widget.config(state="disabled")
        
        st_frame = tk.LabelFrame(settings_tab, text="Configurazione Corrente (CONSTANTS.py)", padx=10, pady=10)
        st_frame.pack(fill='both', expand=True, padx=10, pady=5)
 
        groups = {
            "ACQUISITION & CHANNELS": {
                "Sampling Freq": f"{cst.SAMPLING_FREQ_HZ} Hz",
                "Channels":      ", ".join(cst.CHANS_ENUM.keys()),
            },
            "EPOCHING & ARTIFACTS": {
                "Use Emotiv Bands": cst.USE_EMOTIV_BANDS,
                "Epoch Length":     f"{cst.EPOCH_SEC} s",
                "Step Length":      f"{cst.STEP_SEC:.3f} s",
                "Artifact Reject":  f"{cst.REJECT_VOLT_V*1e6:.1f} uV",
                "Interp. Missing":  cst.INTERPOLATE_MISSING_EPOCHS,
            },
            "BASELINE CONFIG": {
                "Type":         cst.BASELINE_TYPE,
                "Start Offset": f"{cst.BASELINE_START_OFFSET} s",
                "End Offset":   f"{cst.BASELINE_END_OFFSET} s",
            },
            "PROCESSING & NORM": {
                "Norm Type":        cst.NORM_TYPE,
                "Include Baseline": cst.INCLUDE_BASELINE,
                "Use Band Avg":     cst.USE_BAND_AVG,
                "Relative Power":   cst.GET_RELATIVE_POWER,
                "Winsorize":        cst.WINSORIZE,
                "Winsor Limits":    f"[{cst.WINSOR_LOWER_Q}, {cst.WINSOR_UPPER_Q}]" if cst.WINSORIZE else "OFF",
                "Winsor On Bands":  getattr(cst, "WINSOR_ON_BANDS", True),
            },
            "SMOOTHING": {
                "Enabled": cst.SMOOTH_DATA,
                "Window":  f"{cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)",
                "Mode":    cst.FILTER_TYPE,
            },
            "FILTERING": {
                "Highpass":    f"{cst.HIGHPASS_FREQ_HZ} Hz",
                "Lowpass":     f"{cst.LOWPASS_FREQ_HZ} Hz",
                "Notch":       f"{cst.NOTCH_FREQ_HZ} Hz",
                "Butter Order": cst.BUTTER_ORDER,
            },
        }

        cst_text = ""
        for gname, gdata in groups.items():
            cst_text += f"[{gname}]\n"
            for k, v in gdata.items():
                cst_text += f"  {k:20} : {v}\n"
            cst_text += "\n"

        # Carica le impostazioni di analisi salvate sul disco per questo soggetto (tramite plotter),
        # altrimenti fa fallback sulle costanti globali correnti.
        loaded_settings = ""
        try:
            loaded_settings = self.plotter.load_analysis_settings()
        except Exception as e:
            print(f"[UI] Errore caricamento settings: {e}")

        display_text = loaded_settings if loaded_settings else cst_text.strip()

        txt_frame  = tk.Frame(st_frame)
        txt_frame.pack(fill='both', expand=True)
        txt_widget = tk.Text(txt_frame, font=("Consolas", 10), bg="#f8f8f8", wrap="none", height=18)
        scrollbar  = tk.Scrollbar(txt_frame, command=txt_widget.yview)
        txt_widget.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        txt_widget.pack(side="left", fill="both", expand=True)
        txt_widget.insert("1.0", display_text)
        txt_widget.config(state="disabled")

def run_plot_curve_comparison(base_dir=None):
    if not base_dir:
        print("\n[1/1] Seleziona cartella sessione (RECORDS/<sessione>)...")
        base_dir = _select_folder("Seleziona cartella sessione (RECORDS/<sessione>)")
    if not base_dir:
        print("Annullato.")
        return

    plotter = ComparisonPlotter(base_dir=base_dir, reset_dir=True)
    results_session, task_payloads = _collect_task_plot_payloads(base_dir)

    if not task_payloads:
        print("[plotter] Nessun task valido trovato per il plot.")
        return

    app = InteractiveCurveComparisonApp(base_dir, plotter, task_payloads)
    app.root.mainloop()

# =============================================================================
def run_plot_ratio_by_task(base_dir, out_dir):
    """
    Bar plot con media ± std delle metriche ratio normalizzate per task.
    Le soglie da thresholds.json sono linee di riferimento normative,
    NON soglie statisticamente testate in questa sezione.
    """
    search_root = _resolve_results_root_dir(base_dir)

    thresholds_path = os.path.join(search_root, 'ANALYSIS_RES', 'thresholds.json')
    global_thresholds = None
    if os.path.isfile(thresholds_path):
        try:
            with open(thresholds_path, 'r', encoding='utf-8') as f:
                global_thresholds = json.load(f)
        except Exception as e:
            print(f"  [WARN] caricamento thresholds.json fallito: {e}")

    try:
        tasks_ordered = _get_dynamic_tasks(search_root)
    except ValueError:
        tasks_ordered = ALL_TASKS_ORDERED

    collected = {mk: {} for mk in RATIO_METRIC_CFG}
    for task in tasks_ordered:
        for mk, cfg in RATIO_METRIC_CFG.items():
            pattern = os.path.join(search_root, 'ANALYSIS_RES', task, '**', cfg['file_glob'])
            matches = [p for p in glob.glob(pattern, recursive=True)
                       if not p.lower().endswith('_norm_global.csv')]
            if not matches:
                pattern2 = os.path.join(search_root, '**', cfg['file_glob'])
                matches = [p for p in glob.glob(pattern2, recursive=True)
                           if task in os.path.normpath(p).split(os.sep)
                           and not p.lower().endswith('_norm_global.csv')]
            if not matches:
                continue
            
            all_vals = []
            for m in matches:
                try:
                    df = pd.read_csv(m)
                    col_name = _resolve_metric_column(df, cfg['column'])
                    if col_name:
                        vals = pd.to_numeric(df[col_name], errors='coerce').dropna().values
                        all_vals.extend(vals)
                except Exception:
                    pass
            
            if all_vals:
                collected[mk][task] = np.array(all_vals)

    if all(not d for d in collected.values()):
        print("  [WARN] Nessun dato ratio trovato.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "Metriche ratio per task  --  distribuzioni aggregate (epoche normalizzate [0-1])",
        fontsize=12, fontweight='bold', y=1.02
    )

    for ax, (mk, cfg) in zip(axes, RATIO_METRIC_CFG.items()):
        task_data = collected[mk]
        present   = [t for t in ALL_TASKS_ORDERED if t in task_data and len(task_data[t]) > 0]
        if not present:
            ax.set_title(cfg['label'])
            ax.text(0.5, 0.5, 'Nessun dato', ha='center', va='center',
                    transform=ax.transAxes, color='gray')
            continue

        positions = np.arange(1, len(present) + 1)
        all_vals  = [task_data[t] for t in present]
        color     = cfg['color']
        means = [np.nanmean(v) for v in all_vals]
        stds  = [np.nanstd(v)  for v in all_vals]

        bars = ax.bar(positions, means, yerr=stds, color=color, alpha=0.7,
                      capsize=5, edgecolor='black', linewidth=0.8, width=0.6)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

        thr_map = None
        if global_thresholds:
            thr_map = global_thresholds.get('ratio', {}).get(mk, {}).get('avg')
        
        if not thr_map:
            # Fallback: calcola le soglie dinamicamente se thresholds.json è assente
            all_vals_for_mk = np.concatenate([v for v in task_data.values() if len(v) > 0])
            if len(all_vals_for_mk) >= 4:
                mode = getattr(cst, "THRESH_MODE", "tertile")
                if mode == "kmeans":
                    try:
                        from sklearn.cluster import KMeans
                        arr = all_vals_for_mk.reshape(-1, 1)
                        km = KMeans(n_clusters=4, random_state=42, n_init=10)
                        km.fit(arr)
                        pts = np.sort(km.cluster_centers_.ravel())
                    except ImportError:
                        pts = np.percentile(all_vals_for_mk, [0, 33.33, 66.66, 100])
                else:
                    pts = np.percentile(all_vals_for_mk, [0, 33.33, 66.66, 100])
                
                thr_map = {"low": pts[0], "normal": pts[1], "moderate": pts[2], "high": pts[3]}

        if thr_map:
            for key, val in thr_map.items():
                if val is not None:
                    ax.axhline(val, color='black', linestyle='--', alpha=0.3, linewidth=0.8)
                    # Aggiunge etichetta testuale (es. "Low", "Normal", ...)
                    ax.text(0.4, val, f"{key.capitalize()}", 
                            color='black', fontsize=7, va='bottom', ha='left', alpha=0.5)

        ax.set_title(cfg['label'], fontsize=11, fontweight='semibold', pad=8)
        ax.set_xticks(positions)
        ax.set_xticklabels([TASK_SHORT_LABELS.get(t, t) for t in present], fontsize=9)
        ax.set_ylabel('Valore normalizzato [0-1]', fontsize=8.5)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0.35, len(present) + 0.65)
        ax.yaxis.grid(True, linestyle=':', linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor='#888', alpha=0.7, label='Media epoche'),
        Line2D([0], [0], color='#888', linewidth=1.5, label='Deviazione Standard (std)'),
        Line2D([0], [0], color='black', linewidth=0.8, linestyle='--', alpha=0.5,
               label='Soglie di riferimento (Low/Normal/Moderate/High)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()

    save_path = os.path.join(out_dir, 'ratio_metrics_by_task.png')
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Salvato: {save_path}")
    if "--non-interactive" not in sys.argv:
        plt.show()
    plt.close(fig)
    return fig


# =============================================================================
# 8 -- PLOT METRICHE BANDPOWER PER TASK (bar plot aggregato)
# =============================================================================

def run_plot_bands_by_task(base_dir, out_dir):
    """
    Bar plot con media ± std delle potenze di banda normalizzate per task.
    Crea 2 righe (canale T7 e T8) x 3 colonne (Metriche: Load, Att, Stress).
    Ogni subplot mostra le bande associate alla metrica per tutti i task.
    """
    search_root = _resolve_results_root_dir(base_dir)

    # Mappatura metrica -> bande (seguendo suggerimenti utente e METRICS_CONFIG)
    BAND_METRIC_MAP = {
        'load':   ['theta', 'alpha'],
        'att':    ['betaL', 'betaH'],
        'stress': ['betaH', 'alpha']
    }
    
    # Colori distintivi per le bande
    BAND_COLORS = {
        'theta': '#4C72B0', # Blu
        'alpha': '#DD8452', # Arancio
        'betaL': '#55A868', # Verde
        'betaH': '#C44E52', # Rosso
    }

    try:
        tasks_ordered = _get_dynamic_tasks(search_root)
    except ValueError:
        tasks_ordered = ALL_TASKS_ORDERED

    collected = {}
    for task in tasks_ordered:
        for m_key, bands in BAND_METRIC_MAP.items():
            mcfg = cst.METRICS_CONFIG.get(m_key)
            if not mcfg: continue
            
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            fpaths = []
            if fpath:
                fpaths.append(fpath)
            else:
                pattern = os.path.join(search_root, 'ANALYSIS_RES', task, '**', f"*{mcfg['fname']}*_norm.csv")
                matches = [p for p in glob.glob(pattern, recursive=True) if not p.lower().endswith('_norm_global.csv')]
                if not matches:
                    pattern2 = os.path.join(search_root, '**', f"*{mcfg['fname']}*_norm.csv")
                    matches = [p for p in glob.glob(pattern2, recursive=True) if task in os.path.normpath(p).split(os.sep) and not p.lower().endswith('_norm_global.csv')]
                fpaths.extend(matches)
            
            if not fpaths: continue
            
            for fp in fpaths:
                try:
                    df = pd.read_csv(fp)
                    if m_key not in collected: collected[m_key] = {}
                    for ch in ['T7', 'T8']:
                        if ch not in collected[m_key]: collected[m_key][ch] = {}
                        for b in bands:
                            if b not in collected[m_key][ch]: collected[m_key][ch][b] = {}
                            col = f'band.{b}.{ch}'
                            if col in df.columns:
                                vals = pd.to_numeric(df[col], errors='coerce').dropna().values
                                if len(vals) > 0:
                                    if task not in collected[m_key][ch][b]:
                                        collected[m_key][ch][b][task] = []
                                    collected[m_key][ch][b][task].extend(vals)
                except Exception:
                    pass

    if not collected:
        print("  [WARN] Nessun dato banda trovato.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharey=True)
    fig.suptitle(
        "Distribuzione bande EEG per metrica e task  --  (epoche normalizzate [0-1])",
        fontsize=14, fontweight='bold', y=1.02
    )

    metrics_order = ['load', 'att', 'stress']
    channels_order = ['T7', 'T8']
    
    for row_idx, ch in enumerate(channels_order):
        for col_idx, m_key in enumerate(metrics_order):
            ax = axes[row_idx, col_idx]
            m_bands = BAND_METRIC_MAP[m_key]
            m_label = cst.METRICS_CONFIG[m_key]['label']
            
            # Identifica quali task hanno dati
            present_tasks = [t for t in ALL_TASKS_ORDERED 
                             if m_key in collected and ch in collected[m_key] 
                             and any(t in collected[m_key][ch][b] for b in m_bands)]
            
            if not present_tasks:
                ax.set_title(f"Canale {ch} - {m_label}")
                ax.text(0.5, 0.5, 'Nessun dato', ha='center', va='center', transform=ax.transAxes, color='gray')
                continue

            x = np.arange(len(present_tasks))
            num_bands = len(m_bands)
            width = 0.8 / num_bands
            
            for i, b in enumerate(m_bands):
                means = [np.nanmean(collected[m_key][ch][b].get(t, [0])) for t in present_tasks]
                stds  = [np.nanstd(collected[m_key][ch][b].get(t, [0]))  for t in present_tasks]
                
                offset = (i - (num_bands - 1) / 2) * width
                ax.bar(x + offset, means, yerr=stds, width=width, label=b.capitalize(),
                       color=BAND_COLORS.get(b, '#888'), alpha=0.7, capsize=3, 
                       edgecolor='black', linewidth=0.8)

            ax.set_title(f"Canale {ch} - {m_label}", fontsize=12, fontweight='semibold')
            ax.set_xticks(x)
            ax.set_xticklabels([TASK_SHORT_LABELS.get(t, t) for t in present_tasks], fontsize=9)
            if col_idx == 0:
                ax.set_ylabel('Valore normalizzato [0-1]', fontsize=10)
            ax.set_ylim(-0.02, 1.1)
            ax.legend(fontsize=8, loc='upper right')
            ax.yaxis.grid(True, linestyle=':', alpha=0.6)
            ax.set_axisbelow(True)

    plt.tight_layout()
    save_path = os.path.join(out_dir, 'band_metrics_by_task.png')
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Salvato: {save_path}")
    if "--non-interactive" not in sys.argv:
        plt.show()
    plt.close(fig)
    return fig


# =============================================================================
# WRAPPER METHODS & GLOBAL STATS
# =============================================================================

def run_band_and_ratio_task_comparison(base_dir, out_dir):
    print("\n--- Esecuzione: Baseline vs Task ---")
    run_baseline_vs_task(base_dir, out_dir)


def run_dataserie_comparison(base_dir, out_dir):
    print("\n--- Esecuzione: Confronto Emotiv (Scaled/Raw) e Reti Neurali ---")
    run_vs_emotiv_scaled(base_dir, out_dir)
    run_vs_emotiv_raw(base_dir, out_dir)
    run_vs_network(base_dir, out_dir)


def run_global_aggregate_stats(base_dir):
    results_root = _resolve_results_root_dir(base_dir)
    if not results_root:
        print("Impossibile risolvere RESULTS.")
        return
    global_out_dir = _ensure_dir(os.path.join(results_root, 'GLOBAL_VALIDATION'))
    print(f"\n=== CALCOLO STATISTICHE AGGREGATE (TUTTE LE SESSIONI) ===")
    print(f"Cartella di output globale: {global_out_dir}")

    print("\n--- Generazione Plot Globali (Band & Ratio) ---")
    run_plot_ratio_by_task(results_root, global_out_dir)
    run_plot_bands_by_task(results_root, global_out_dir)

    print("\n--- Aggregazione Statistiche (CSV) ---")
    csv_types = [
        'statistical_comparison_results.csv',
        'comparison_emotiv.csv',
        'comparison_emotiv_raw.csv',
        'comparison_network.csv'
    ]

    for csv_file in csv_types:
        pattern = os.path.join(results_root, '**', 'VALIDATION', csv_file)
        matches = glob.glob(pattern, recursive=True)
        if not matches:
            continue
        
        all_dfs = []
        for m in matches:
            try:
                df = pd.read_csv(m)
                if not df.empty:
                    all_dfs.append(df)
            except Exception:
                pass
        
        if not all_dfs:
            continue
        
        merged = pd.concat(all_dfs, ignore_index=True)
        
        group_cols = [c for c in merged.columns if merged[c].dtype == object and c not in ['spearman_interp', 'analysis']]
        num_cols = [c for c in merged.columns if c not in group_cols and c not in ['spearman_interp', 'analysis']]
        
        agg_funcs = {}
        for c in num_cols:
            if c.startswith('p_'):
                agg_funcs[c] = lambda x: (x < 0.05).mean() * 100
            elif c in ['n_samples', 'n_eff']:
                agg_funcs[c] = 'sum'
            else:
                agg_funcs[c] = ['mean', 'median']
        
        try:
            grouped = merged.groupby(group_cols).agg(agg_funcs)
            
            new_cols = []
            for c in grouped.columns:
                if isinstance(c, tuple):
                    if c[1] == '<lambda>':
                        new_cols.append(f"{c[0]}_pct_sig_05")
                    elif c[1] == 'sum':
                        new_cols.append(f"{c[0]}_total")
                    else:
                        new_cols.append(f"{c[0]}_{c[1]}")
                else:
                    new_cols.append(c)
            grouped.columns = new_cols
            grouped = grouped.reset_index()
            
            n_subj = merged.groupby(group_cols).size().reset_index(name='N_sessions')
            grouped = pd.merge(grouped, n_subj, on=group_cols)
            
            _save_csv(grouped, global_out_dir, f'global_{csv_file}')
        except Exception as e:
            print(f"  [Errore] aggregazione {csv_file}: {e}")

    print(f"  [OK] Statistiche globali salvate in {global_out_dir}")


def run_batch_desktop_plots():
    import os
    import re
    import matplotlib.pyplot as plt
    from modules import CONSTANTS as cst
    from modules.plotter.comparison_plotter import ComparisonPlotter
    
    records_dir = os.path.join(os.getcwd(), "RECORDS")
    if not os.path.isdir(records_dir):
        print("[VALIDATION] Cartella RECORDS non trovata.")
        return
        
    valid_name = re.compile(r"^Sub\d+")
    records = sorted(
        os.path.join(records_dir, d)
        for d in os.listdir(records_dir)
        if os.path.isdir(os.path.join(records_dir, d)) and valid_name.match(d)
    )
    
    if not records:
        print("[VALIDATION] Nessun soggetto trovato in RECORDS.")
        return
        
    desktop_dir = os.path.join(os.environ['USERPROFILE'], 'Desktop', 'plots')
    os.makedirs(desktop_dir, exist_ok=True)
    print(f"\n[VALIDATION] Avvio generazione batch grafici sul Desktop: {desktop_dir}")
    
    w_alpha_tli = cst.ALPHA_WEIGHTS.get('tli', 1)
    w_alpha_ei = cst.ALPHA_WEIGHTS.get('ei', 1)
    w_alpha_bar = cst.ALPHA_WEIGHTS.get('bar', 1)
    
    # Configure custom selections to pass to the available plot_curve_comparison function
    selections = {
        "comb1_theta_tli_stew": {
            'tli': {'network': True, 'bands': ['band.theta.avg'], 'ratios': ['ratio.tli.avg'], 'pm_fields': []},
            'bar': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
        },
        "comb2_betaL_betaH_beta_stress": {
            'tli': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': False, 'bands': ['band.betaH.avg', 'band.beta.avg'], 'ratios': [], 'pm_fields': ['pm.stress.scaled']},
            'ei': {'network': False, 'bands': ['band.betaL.avg'], 'ratios': [], 'pm_fields': []},
        },
        "comb3_ei_btr_attention": {
            'tli': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': False, 'bands': [], 'ratios': ['ratio.ei.avg', 'ratio.btr.avg'], 'pm_fields': ['pm.attention.scaled']},
        }
    }
    
    plt.style.use('default')
    
    for rec in records:
        subject = os.path.basename(rec)
        m = re.match(r"^(Sub\d+)", subject)
        subj_clean = m.group(1) if m else subject
        print(f"  Generazione per il soggetto: {subject}...")
        
        plotter = ComparisonPlotter(base_dir=rec, reset_dir=False)
        results_session, task_payloads = _collect_task_plot_payloads(rec)
        if not task_payloads:
            continue
            
        for task, eeg_files, network_paths in task_payloads:
            task_dir = os.path.join(desktop_dir, subj_clean, task)
            os.makedirs(task_dir, exist_ok=True)
            
            for comb_name, sel in selections.items():
                if "comb1" in comb_name:
                    alpha_w = w_alpha_tli
                elif "comb3" in comb_name:
                    alpha_w = w_alpha_ei
                else:
                    alpha_w = w_alpha_bar

                fig, ax = plt.subplots(figsize=(10, 5.5))
                
                # Use the available plot_curve_comparison method
                plotter.plot_curve_comparison(
                    eeg_norm_global_files=eeg_files,
                    network_path=network_paths,
                    selected_series=sel,
                    embedded_ax=ax,
                    embedded_fig=fig
                )
                
                # Override title with explanatory details
                ax.set_title(f"Soggetto: {subject} | Task: {task.upper()} | Combinazione: {comb_name.upper()}\nPeso Alpha TLI: {w_alpha_tli} | Peso Alpha EI: {w_alpha_ei}", color='black', pad=12)
                
                # Save fig
                out_name = f"{subject}_{task}_A{alpha_w}_{comb_name}_wTLI_{w_alpha_tli}_wEI_{w_alpha_ei}.png"
                fig.savefig(os.path.join(task_dir, out_name), dpi=150, bbox_inches='tight')
                plt.close(fig)
                
    print("[VALIDATION] Generazione batch completata con successo.\n")



# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analisi statistica singolo soggetto")
    parser.add_argument(
        "--mode", default=None,
        choices=["1","2","3","4","all"],
    )
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--save-plots", action="store_true", help="Salva i grafici di validazione personalizzati sul Desktop ed esce")
    args = parser.parse_args()

    if args.save_plots:
        run_batch_desktop_plots()
        return


    print("=" * 60)
    print("  ANALISI STATISTICA E VALIDAZIONE")
    print("=" * 60)

    mode_alias = {
        "exit": "0"
    }

    while True:
        if not args.non_interactive:
            print("\nOperazioni disponibili:")
            print("  1 -- Analisi ed esplorazione base (Baseline vs Task + Plot Ratio/Bande)")
            print("  2 -- Confronto validazione (Emotiv Scaled/Raw + Reti Neurali)")
            print("  3 -- Visualizza curve di confronto")
            print("  4 -- Calcola statistiche aggregate e plot su TUTTE le sessioni")
            print("  5 -- Salva grafici validazione personalizzati sul Desktop (plots)")
            print("  0 -- Esci\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive: break
            scelta = input("Scegli operazione [default 3]: ").strip().lower() or "3"

        scelta = mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Uscita..."); break

        if scelta not in ('1', '2', '3', '4', '5'):
            print("Scelta non valida."); continue

        if scelta == '5':
            run_batch_desktop_plots()
            if args.non_interactive:
                break
            continue

        # SELEZIONE CARTELLA DOPO LA MODALITA
        base_dir = args.base_dir
        if not base_dir:
            print(f"\n[OPZIONE {scelta}] Seleziona la cartella di una sessione in RECORDS (es. RECORDS/Subject1)...")
            base_dir = _select_folder("Seleziona cartella sessione (RECORDS)")
        
        if not base_dir:
            print("Selezione annullata, ritorno al menu."); continue

        results_root_dir = _resolve_results_root_dir(base_dir)
        if not results_root_dir.endswith("RESULTS"):
            out_dir = _ensure_dir(os.path.join(results_root_dir, 'VALIDATION'))
        print(f"  Analisi sessione : {os.path.basename(base_dir)}")
        print(f"  Cartella RESULTS : {results_root_dir}\n")

        if   scelta == '1': run_band_and_ratio_task_comparison(base_dir, out_dir)
        elif scelta == '2': run_dataserie_comparison(base_dir, out_dir)
        elif scelta == '3':
            if args.non_interactive:
                print("  [SKIP] Opzione 3 non supportata in --non-interactive")
            else:
                run_plot_curve_comparison(base_dir)
        elif scelta == '4':
            run_global_aggregate_stats(base_dir)

        if args.non_interactive:
            break

    print("\nFatto.")


if __name__ == "__main__":
    main()


