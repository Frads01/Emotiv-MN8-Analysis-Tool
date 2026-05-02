"""
stat_analysis_single.py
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
        target = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'open').lower()}"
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


def _swap_root_dir(path, src_root, dst_root):
    if not path:
        return path
    norm_path = os.path.normpath(path)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]
    for i, part in enumerate(parts):
        if part.lower() == src_root.lower():
            parts[i] = dst_root
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
            return f"{drive}{mapped_tail}" if drive else mapped_tail
    return None


def _resolve_results_session_dir(base_dir):
    if 'RESULTS' in os.path.normpath(base_dir).lower().split(os.sep):
        return base_dir
    mapped = _swap_root_dir(base_dir, 'RECORDS', 'RESULTS')
    return mapped if mapped and os.path.isdir(mapped) else base_dir





def _find_inference_csv(base_dir, dataset_key, task):
    results_dir = _resolve_results_session_dir(base_dir)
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
    results_dir = _resolve_results_session_dir(base_dir)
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
    results_session = _resolve_results_session_dir(base_dir)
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
            for ds in ('sam40', 'stew'):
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
    search_root = _resolve_results_session_dir(base_dir)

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
        allowed_suffixes = ['scaled', 'emo_scaled', 'smooth']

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
    Confronto EEG vs PM Emotiv scaled (emo_scaled e smooth).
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
                allowed_suffixes=['emo_scaled', 'smooth']
            ))

    df = pd.DataFrame(results)
    if df.empty:
        print("  [WARN] Nessun dato PM (emo_scaled/smooth) trovato.")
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
        for net_key in ('sam40', 'stew'):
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

            net_key = METRIC_NETWORK_REF.get(metric_key)
            if not net_key or net_key not in loaded_nets:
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


def _build_curve_selection_availability(task_payloads):
    tasks_ordered = [p[0] for p in task_payloads]
    availability = {
        task: {
            'tli': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
        }
        for task in tasks_ordered
    }
    task_map = {task: (eeg_files, network_paths) for task, eeg_files, network_paths in task_payloads}
    for task in tasks_ordered:
        eeg_files, network_paths = task_map.get(task, ([], None))
        for fpath in eeg_files:
            metric_key = _curve_metric_from_filename(fpath)
            if metric_key:
                try:
                    df_head   = pd.read_csv(fpath, nrows=1)
                    ratio_cols = [c for c in df_head.columns if str(c).lower().startswith(f'ratio.{metric_key}.')]
                    band_cols  = [c for c in df_head.columns if str(c).startswith('band.')]
                    pm_prefix  = 'pm.stress.' if metric_key == 'bar' else ('pm.attention.' if metric_key == 'ei' else None)
                    pm_cols    = [c for c in df_head.columns
                                  if pm_prefix and str(c).lower().startswith(pm_prefix)
                                  and str(c).lower().endswith(('.emo_scaled', '.smooth', '.scaled'))]
                    for col in ratio_cols:
                        if col not in availability[task][metric_key]['ratios']:
                            availability[task][metric_key]['ratios'].append(col)
                    for col in band_cols:
                        if col not in availability[task][metric_key]['bands']:
                            availability[task][metric_key]['bands'].append(col)
                    for col in pm_cols:
                        if col not in availability[task][metric_key]['pm_fields']:
                            availability[task][metric_key]['pm_fields'].append(col)
                except Exception:
                    pass
        if network_paths:
            if network_paths.get('stew'):  availability[task]['tli']['network'] = True
            if network_paths.get('sam40'): availability[task]['bar']['network'] = True
    return availability


def _show_curve_selection_ui(task_payloads, on_confirm=None):
    """UI Tkinter per la selezione interattiva delle curve da visualizzare."""
    availability = _build_curve_selection_availability(task_payloads)
    tasks_ordered = [p[0] for p in task_payloads]

    section_specs = [
        ('Load',      'tli', [('tli', 'network', 'Rete STEW (Load/MWL)')]),
        ('Stress',    'bar', [('bar', 'network', 'Rete SAM40 (Stress)')]),
        ('Attention', 'ei',  []),
    ]

    root = tk.Tk()
    root.title("Selezione curve di confronto")
    root.attributes('-topmost', True)
    from tkinter import ttk

    container = tk.Frame(root, padx=10, pady=10)
    container.pack(fill='both', expand=True)
    notebook = ttk.Notebook(container)
    notebook.pack(fill='both', expand=True)

    vars_map = {}
    section_vars_by_task = {}
    _section_guard = {'busy': False}
    _pending_after = {'id': None}

    def _set_var_safely(var_obj, value):
        if bool(var_obj.get()) != bool(value):
            var_obj.set(bool(value))

    def _register_section_var(task_name, section_name, var_obj):
        section_vars_by_task.setdefault(task_name, {}).setdefault(section_name, []).append(var_obj)
        def _on_select(*_):
            if _section_guard['busy']:
                return
            if not bool(var_obj.get()):
                return
            _section_guard['busy'] = True
            try:
                for other_sec, other_vars in section_vars_by_task.get(task_name, {}).items():
                    if other_sec == section_name:
                        continue
                    for other_var in other_vars:
                        _set_var_safely(other_var, False)
            finally:
                _section_guard['busy'] = False
        var_obj.trace_add('write', _on_select)

    def _schedule_refresh(*_):
        if not callable(on_confirm):
            return
        pending_id = _pending_after.get('id')
        if pending_id:
            try: root.after_cancel(pending_id)
            except Exception: pass
        _pending_after['id'] = root.after(150, _emit_selection)

    def _register_refresh_trace(var_obj):
        var_obj.trace_add('write', _schedule_refresh)

    def _clear_all_checks(*_):
        _section_guard['busy'] = True
        try:
            for var_obj in vars_map.values():
                _set_var_safely(var_obj, False)
        finally:
            _section_guard['busy'] = False
        _schedule_refresh()

    notebook.bind('<<NotebookTabChanged>>', _clear_all_checks)

    def _collect_selection():
        selection = {
            task: {
                'tli': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
                'bar': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
                'ei':  {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            }
            for task in tasks_ordered
        }
        for key, var in vars_map.items():
            if not bool(var.get()):
                continue
            if len(key) == 3:
                task, metric_key, source_key = key
                selection[task][metric_key][source_key] = True
            elif len(key) == 4 and key[2] == 'band':
                task, metric_key, _, band_col = key
                selection[task][metric_key]['bands'].append(band_col)
            elif len(key) == 4 and key[2] == 'ratio':
                task, metric_key, _, ratio_col = key
                selection[task][metric_key]['ratios'].append(ratio_col)
            elif len(key) == 4 and key[2] == 'pm':
                task, metric_key, _, pm_col = key
                selection[task][metric_key]['pm_fields'].append(pm_col)
        return selection

    def _has_any_selection(selection):
        return any(
            selection[t][mk][src]
            for t in ALL_TASKS_ORDERED for mk in ('tli', 'bar', 'ei') for src in ('network',)
        ) or any(
            selection[t][mk]['bands'] or selection[t][mk]['ratios'] or selection[t][mk]['pm_fields']
            for t in ALL_TASKS_ORDERED for mk in ('tli', 'bar', 'ei')
        )

    def _emit_selection():
        _pending_after['id'] = None
        selection = _collect_selection()
        if _has_any_selection(selection) and callable(on_confirm):
            on_confirm(selection)

    for task in tasks_ordered:
        task_tab = tk.Frame(notebook)
        notebook.add(task_tab, text=task.upper())
        frame = tk.LabelFrame(task_tab, text=task.upper(), padx=8, pady=8)
        frame.pack(fill='both', expand=True, padx=6, pady=4)
        any_added = False

        for sec_idx, (section_name, eeg_metric_key, option_specs) in enumerate(section_specs):
            frame.grid_columnconfigure(sec_idx, weight=1)
            section_frame = tk.LabelFrame(frame, text=section_name, padx=6, pady=6)
            section_frame.grid(row=0, column=sec_idx, sticky='nsew', padx=4, pady=2)
            section_has_options = False
            section_group_vars = []
            row_idx = 0

            if availability[task][eeg_metric_key]['bands'] or availability[task][eeg_metric_key]['ratios']:
                ratio_cols_all = availability[task][eeg_metric_key]['ratios']
                ratio_prefix = f'ratio.{eeg_metric_key}.'
                ratio_avg = next((c for c in ratio_cols_all if str(c).lower() == f'{ratio_prefix}avg'), None)
                ratio_t7  = next((c for c in ratio_cols_all if str(c).lower() == f'{ratio_prefix}t7'), None)
                ratio_t8  = next((c for c in ratio_cols_all if str(c).lower() == f'{ratio_prefix}t8'), None)

                band_groups = {}
                for band_col in availability[task][eeg_metric_key]['bands']:
                    tok = str(band_col).split('.')
                    if len(tok) != 3: continue
                    _, band_name, band_ch = tok
                    ch_l = band_ch.lower()
                    if ch_l not in ('avg', 't7', 't8'): continue
                    band_groups.setdefault(band_name, {})[ch_l] = band_col

                for band_name in sorted(band_groups.keys()):
                    grp = band_groups[band_name]
                    if 'avg' not in grp: continue
                    parent_var = tk.BooleanVar(value=False)
                    parent_col = grp['avg']
                    tk.Checkbutton(section_frame, text=parent_col, variable=parent_var,
                                   anchor='w').grid(row=row_idx, column=0, sticky='w')
                    vars_map[(task, eeg_metric_key, 'band', parent_col)] = parent_var
                    _register_section_var(task, section_name, parent_var)
                    _register_refresh_trace(parent_var)
                    row_idx += 1; any_added = True; section_has_options = True

                    child_vars = []
                    for ch_key in ('t7', 't8'):
                        if ch_key in grp:
                            var_ch = tk.BooleanVar(value=False)
                            tk.Checkbutton(section_frame, text=grp[ch_key], variable=var_ch,
                                           anchor='w').grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                            vars_map[(task, eeg_metric_key, 'band', grp[ch_key])] = var_ch
                            _register_section_var(task, section_name, var_ch)
                            _register_refresh_trace(var_ch)
                            row_idx += 1; any_added = True; section_has_options = True
                            child_vars.append(var_ch)
                    section_group_vars.append((parent_var, child_vars))

                if ratio_avg:
                    ratio_parent_var = tk.BooleanVar(value=False)
                    tk.Checkbutton(section_frame, text=ratio_avg, variable=ratio_parent_var,
                                   anchor='w').grid(row=row_idx, column=0, sticky='w')
                    vars_map[(task, eeg_metric_key, 'ratio', ratio_avg)] = ratio_parent_var
                    _register_section_var(task, section_name, ratio_parent_var)
                    _register_refresh_trace(ratio_parent_var)
                    row_idx += 1; any_added = True; section_has_options = True

                    ratio_child_vars = []
                    for col_r, col_label in ((ratio_t7, 'ratio'), (ratio_t8, 'ratio')):
                        if col_r:
                            v = tk.BooleanVar(value=False)
                            tk.Checkbutton(section_frame, text=col_r, variable=v,
                                           anchor='w').grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                            vars_map[(task, eeg_metric_key, 'ratio', col_r)] = v
                            _register_section_var(task, section_name, v)
                            _register_refresh_trace(v)
                            row_idx += 1; any_added = True; section_has_options = True
                            ratio_child_vars.append(v)
                    section_group_vars.append((ratio_parent_var, ratio_child_vars))

            for pm_col in sorted(availability[task][eeg_metric_key]['pm_fields']):
                var_pm = tk.BooleanVar(value=False)
                tk.Checkbutton(section_frame, text=pm_col, variable=var_pm,
                               anchor='w').grid(row=row_idx, column=0, sticky='w')
                vars_map[(task, eeg_metric_key, 'pm', pm_col)] = var_pm
                _register_section_var(task, section_name, var_pm)
                _register_refresh_trace(var_pm)
                row_idx += 1; any_added = True; section_has_options = True

            for metric_key, source_key, label in option_specs:
                if not availability[task][metric_key][source_key]:
                    continue
                var = tk.BooleanVar(value=False)
                tk.Checkbutton(section_frame, text=label, variable=var,
                               anchor='w').grid(row=row_idx, column=0, sticky='w')
                vars_map[(task, metric_key, source_key)] = var
                _register_section_var(task, section_name, var)
                _register_refresh_trace(var)
                row_idx += 1; any_added = True; section_has_options = True

            for parent_var, child_vars in section_group_vars:
                def _toggle_children(*_, _pv=parent_var, _cv=child_vars):
                    if not bool(_pv.get()):
                        for cv in _cv:
                            cv.set(False)
                parent_var.trace_add('write', _toggle_children)

            if not section_has_options:
                tk.Label(section_frame, text='Nessuna serie disponibile', fg='gray').grid(
                    row=row_idx, column=0, sticky='w')

        if not any_added:
            tk.Label(frame, text='Nessuna serie disponibile', fg='gray').grid(row=0, column=0, sticky='w')

    # --- Tab SETTINGS ---
    settings_tab = tk.Frame(notebook)
    notebook.add(settings_tab, text="SETTINGS")
    st_frame = tk.LabelFrame(settings_tab, text="Configurazione Corrente (CONSTANTS.py)", padx=10, pady=10)
    st_frame.pack(fill='both', expand=True, padx=10, pady=10)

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
            "Pool Channels":    cst.POOL_CHANNELS_BY_BAND,
            "Use Band Avg":     cst.USE_BAND_AVG,
            "Relative Power":   cst.GET_RELATIVE_POWER,
            "Winsorize":        cst.WINSORIZE,
            "Winsor Limits":    f"[{cst.WINSOR_LOWER_Q}, {cst.WINSOR_UPPER_Q}]" if cst.WINSORIZE else "OFF",
        },
        "SMOOTHING": {
            "Enabled": cst.SMOOTH_DATA,
            "Window":  f"{cst.SMOOTH_WIN_LEN_SECS} s ({cst.SMOOTH_WIN_LEN_EPOCS} epoche)",
            "Mode":    cst.SMOOTH_MODE,
        },
        "FILTERING": {
            "Highpass":    f"{cst.HIGHPASS_FREQ_HZ} Hz",
            "Lowpass":     f"{cst.LOWPASS_FREQ_HZ} Hz",
            "Notch":       f"{cst.NOTCH_FREQ_HZ} Hz",
            "Butter Order": cst.BUTTER_ORDER,
        },
        "STATISTICS": {
            "Alpha (Signif.)": cst.STAT_ALPHA,
        },
    }

    cst_text = ""
    for gname, gdata in groups.items():
        cst_text += f"[{gname}]\n"
        for k, v in gdata.items():
            cst_text += f"  {k:20} : {v}\n"
        cst_text += "\n"

    txt_frame  = tk.Frame(st_frame)
    txt_frame.pack(fill='both', expand=True)
    txt_widget = tk.Text(txt_frame, font=("Consolas", 10), bg="#f8f8f8", wrap="none", height=18)
    scrollbar  = tk.Scrollbar(txt_frame, command=txt_widget.yview)
    txt_widget.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    txt_widget.pack(side="left", fill="both", expand=True)
    txt_widget.insert("1.0", cst_text.strip())
    txt_widget.config(state="disabled")

    # --- Sezione METRICHE DI CONFRONTO ---
    metrics_frame = tk.LabelFrame(container, text="Metriche di Confronto (Curve Selezionate)", padx=10, pady=6)
    metrics_frame.pack(fill='x', side='bottom', pady=(10, 0))
    
    metrics_label = tk.Label(metrics_frame, text="Seleziona esattamente due serie per calcolare le metriche.", 
                             font=("Consolas", 9), justify='left', anchor='w', bg="#f0f0f0", padx=5, pady=5)
    metrics_label.pack(fill='x')

    def _update_metrics_display(*_):
        selection = _collect_selection()
        current_tab_idx = notebook.index("current")
        if current_tab_idx >= len(ALL_TASKS_ORDERED):
            metrics_label.config(text="Seleziona un task per vedere le metriche.")
            return
            
        task = ALL_TASKS_ORDERED[current_tab_idx]
        task_sel = selection[task]
        
        series_data = []
        task_data_info = next((p for p in task_payloads if p[0] == task), None)
        if not task_data_info: return
        
        _, eeg_files, network_paths = task_data_info
        
        try:
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                df = pd.read_csv(fpath)
                if df.empty or 'start_timestamp' not in df.columns: continue
                
                for col in task_sel[mk]['ratios']:
                    if col in df.columns:
                        series_data.append({'name': f"EEG {col}", 'data': df[[col, 'start_timestamp']].dropna()})
                for col in task_sel[mk]['bands']:
                    if col in df.columns:
                        series_data.append({'name': f"EEG {col}", 'data': df[[col, 'start_timestamp']].dropna()})
                for col in task_sel[mk]['pm_fields']:
                    if col in df.columns:
                        series_data.append({'name': f"PM {col}", 'data': df[[col, 'start_timestamp']].dropna()})

            if network_paths:
                for ds, mk_ref in [('stew', 'tli'), ('sam40', 'bar')]:
                    if task_sel[mk_ref]['network'] and ds in network_paths:
                        df_net = pd.read_csv(network_paths[ds])
                        col = next((c for c in ('PREDICTION', 'LABEL') if c in df_net.columns), None)
                        if col and 'timestamp' in df_net.columns:
                            level_order = {'0':0.0, 'relaxed':0.0, 'relax':0.0, '1':0.33, 'normalwl':0.33,
                                           '2':0.66, 'moderatewl':0.66, '3':1.0, 'highwl':1.0, 'stress':1.0}
                            vals = df_net[col].astype(str).str.strip().lower().map(level_order).fillna(0.0)
                            series_data.append({'name': f"NN {ds.upper()}", 
                                                'data': pd.DataFrame({'val': vals.values, 'start_timestamp': df_net['timestamp'].values})})
        except Exception as e:
            metrics_label.config(text=f"Errore caricamento dati: {e}")
            return

        if len(series_data) != 2:
            metrics_label.config(text=f"Selezionate {len(series_data)} serie. Selezionane esattamente 2 per il confronto.")
            return

        s1, s2 = series_data[0], series_data[1]
        df1, df2 = s1['data'].copy(), s2['data'].copy()
        
        c1 = [c for c in df1.columns if c != 'start_timestamp'][0]
        c2 = [c for c in df2.columns if c != 'start_timestamp'][0]
        df1 = df1.rename(columns={c1: 'val1', 'start_timestamp': 'ts'})
        df2 = df2.rename(columns={c2: 'val2', 'start_timestamp': 'ts'})
        
        merged = pd.merge_asof(df1.sort_values('ts'), df2.sort_values('ts'), on='ts', 
                               tolerance=1.0, direction='nearest').dropna()
        
        if len(merged) < 5:
            metrics_label.config(text="Pochi punti in comune (<5) per il calcolo delle metriche.")
            return
            
        v1, v2 = merged['val1'].values, merged['val2'].values
        
        try:
            spearman_val, _ = spearmanr(v1, v2)
            pearson_val, _  = pearsonr(v1, v2)
            rmse_val = np.sqrt(np.mean((v1 - v2)**2))
            euclidean_val = np.linalg.norm(v1 - v2)
            
            z1 = (v1 - np.mean(v1)) / (np.std(v1) + 1e-8)
            z2 = (v2 - np.mean(v2)) / (np.std(v2) + 1e-8)
            dtw_val, _ = fastdtw(z1, z2, dist=lambda a, b: abs(a - b))
            
            res_text = (f"Confronto: {s1['name']} vs {s2['name']} ({len(merged)} campioni)\n"
                        f"Spearman (Prc): {spearman_val:.4f}  |  Pearson (Ind): {pearson_val:.4f}\n"
                        f"DTW (z-score): {dtw_val:.4f}  |  RMSE: {rmse_val:.4f}  |  Euclidea: {euclidean_val:.4f}")
            metrics_label.config(text=res_text)
        except Exception as e:
            metrics_label.config(text=f"Errore nel calcolo: {e}")

    def _emit_selection():
        _pending_after['id'] = None
        selection = _collect_selection()
        _update_metrics_display()
        if _has_any_selection(selection) and callable(on_confirm):
            on_confirm(selection)

    action_frame = tk.Frame(root, padx=10, pady=6)
    action_frame.pack(fill='x')

    def _cancel():
        pending_id = _pending_after.get('id')
        if pending_id:
            try: root.after_cancel(pending_id)
            except Exception: pass
        root.destroy()

    tk.Button(action_frame, text='Chiudi', command=_cancel).pack(side='right', padx=4)
    root.mainloop()
    return None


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

    def _plot_from_selection(selected_by_task):
        selected_payloads = []
        for task, eeg_files, network_paths in task_payloads:
            task_selection = selected_by_task.get(task)
            if not task_selection:
                continue
            has_sel = any(
                task_selection[mk][src]
                for mk in ('tli', 'bar', 'ei') for src in ('network',)
            ) or any(
                task_selection[mk]['bands'] or task_selection[mk]['ratios'] or task_selection[mk]['pm_fields']
                for mk in ('tli', 'bar', 'ei')
            )
            if has_sel:
                selected_payloads.append((task, eeg_files, network_paths, task_selection))

        if not selected_payloads:
            print("[plotter] Nessuna curva selezionata.")
            return

        for idx, (task, eeg_files, network_paths, task_selection) in enumerate(selected_payloads, 1):
            print(f"\n> Finestra {idx}/{len(selected_payloads)}: {task}")
            plotter.plot_curve_comparison(
                eeg_norm_global_files=eeg_files,
                network_path=network_paths,
                selected_series=task_selection,
            )

    _show_curve_selection_ui(task_payloads, on_confirm=_plot_from_selection)


# =============================================================================
# 6 -- PLOT METRICHE RATIO PER TASK (bar plot aggregato)
# =============================================================================

def run_plot_ratio_by_task(base_dir, out_dir):
    """
    Bar plot con media ± std delle metriche ratio normalizzate per task.
    Le soglie da thresholds.json sono linee di riferimento normative,
    NON soglie statisticamente testate in questa sezione.
    """
    search_root = _resolve_results_session_dir(base_dir)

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
    search_root = _resolve_results_session_dir(base_dir)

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
    print("\n--- Esecuzione: Baseline vs Task & Plot Ratio/Bande ---")
    run_baseline_vs_task(base_dir, out_dir)
    run_plot_ratio_by_task(base_dir, out_dir)
    run_plot_bands_by_task(base_dir, out_dir)


def run_dataserie_comparison(base_dir, out_dir):
    print("\n--- Esecuzione: Confronto Emotiv (Scaled/Raw) e Reti Neurali ---")
    run_vs_emotiv_scaled(base_dir, out_dir)
    run_vs_emotiv_raw(base_dir, out_dir)
    run_vs_network(base_dir, out_dir)


def run_global_aggregate_stats(base_dir):
    results_session = _resolve_results_session_dir(base_dir)
    if not results_session:
        print("Impossibile risolvere RESULTS.")
        return
    results_root = os.path.dirname(results_session)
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
    args = parser.parse_args()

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
            print("  0 -- Esci\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive: break
            scelta = input("Scegli operazione: ").strip().lower() or "3"

        scelta = mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Uscita..."); break

        if scelta not in ('1', '2', '3', '4'):
            print("Scelta non valida."); continue

        # SELEZIONE CARTELLA DOPO LA MODALITA
        base_dir = args.base_dir
        if not base_dir:
            print(f"\n[OPZIONE {scelta}] Seleziona la cartella di una sessione in RECORDS (es. RECORDS/Subject1)...")
            base_dir = _select_folder("Seleziona cartella sessione (RECORDS)")
        
        if not base_dir:
            print("Selezione annullata, ritorno al menu."); continue

        results_session_dir = _resolve_results_session_dir(base_dir)
        out_dir = _ensure_dir(os.path.join(results_session_dir, 'VALIDATION'))
        print(f"  Analisi sessione : {os.path.basename(base_dir)}")
        print(f"  Cartella RESULTS : {results_session_dir}\n")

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