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
  6 - Plot metriche ratio per task (violin + boxplot aggregato)
  7 - Esegui tutto (1 -> 2 -> 3 -> 4) con FDR globale

Output:
  VALIDATION/
      statistical_comparison_results.csv   <- (1)
      comparison_emotiv.csv                <- (2)
      comparison_emotiv_raw.csv            <- (3)
      comparison_network.csv               <- (4)
      ratio_metrics_by_task.png            <- (6)
      all_results_fdr_global.csv           <- (7) FDR ricalcolato globalmente

Metodi:
  Baseline vs task        -> t-test one-sample rispetto a media baseline + FDR (Cohen's d)
  Metrica vs Emotiv       -> Spearman rho [principale, FDR] + Pearson r [secondario]
                             + Bland-Altman (bias, LoA 95%) [descrittivo: offset pipeline]
                             + Directional Agreement [descrittivo: covariazione temporale]
                             + Cross-correlazione + lag ottimale [descrittivo: sfasamento]
                             + DTW distance [descrittivo: similarita' di forma]
  Metrica vs rete neurale -> MAE + RMSE + Pearson r + FDR

Nota su Spearman vs Pearson per il confronto EEG-Emotiv:
  Le due serie hanno origini di scala diverse (una e' min-max sulla sessione,
  l'altra e' output di una pipeline blackbox). Pearson misura covariazione
  lineare ed e' sensibile all'offset di scala. Spearman misura solo la
  concordanza monotonica (si muovono nella stessa direzione?) ed e' robusta
  agli outlier EEG -- e' la metrica corretta per validare che le due curve
  traccino lo stesso stato mentale indipendentemente dalla scala assoluta.
"""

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
from scipy.signal import correlate, correlation_lags
from scipy.stats import ttest_1samp, pearsonr, spearmanr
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
    'tli.avg', 'btr.avg',
    'ei.avg',  'bar.avg',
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
    'btr.avg': 'btr.avg.median',
    'ei.avg':  'ei.avg.median',
    'bar.avg': 'bar.avg.median',
}

TASKS = ['stroop', 'sart', 'arithmetic']

METRIC_EMOTIV_REF = {
    'stress': 'PM.CognitiveStress.Scaled',
    'att':    'PM.Attention.Scaled',
}

METRIC_EMOTIV_RAW_REF = {
    'stress': 'PM.CognitiveStress.Raw',
    'att':    'PM.Attention.Raw',
}

METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

# Configurazione metriche ratio per il plot aggregato per task (opzione 6)
RATIO_METRIC_CFG = {
    'tli': {'file_glob': '1_*cognitive_load*_norm.csv', 'column': 'ratio.tli.avg', 'label': 'TLI (Cognitive Load)', 'color': '#4C72B0'},
    'ei':  {'file_glob': '2_*attention*_norm.csv',      'column': 'ratio.ei.avg',  'label': 'EI (Attention)',         'color': '#DD8452'},
    'bar': {'file_glob': '3_*stress*_norm.csv',         'column': 'ratio.bar.avg', 'label': 'BAR (Stress)',           'color': '#55A868'},
}

ALL_TASKS_ORDERED = [f'baseline_{cst.BASELINE_TYPE}', 'arithmetic', 'sart', 'stroop']

# =============================================================================
# UTILITIES
# =============================================================================

def _select_folder(title="Seleziona cartella soggetto"):
    root = tk.Tk(); root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title=title, initialdir=os.path.join(os.getcwd(), 'records'))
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
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    if 'records' in base_dir:
        results_dir = base_dir.replace('records', 'results', 1)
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
    if 'results' in os.path.normpath(base_dir).lower().split(os.sep):
        return base_dir
    mapped = _swap_root_dir(base_dir, 'records', 'results')
    return mapped if mapped and os.path.isdir(mapped) else base_dir


def _resolve_records_session_dir(base_dir):
    if 'records' in os.path.normpath(base_dir).lower().split(os.sep):
        return base_dir
    mapped = _swap_root_dir(base_dir, 'results', 'records')
    return mapped if mapped and os.path.isdir(mapped) else base_dir


def _find_emotiv_pm_file(base_dir):
    records_dir = _resolve_records_session_dir(base_dir)
    candidates = []
    for pattern in ['*.pm.bp.csv', '*.bp.pm.csv']:
        candidates.extend(glob.glob(os.path.join(records_dir, pattern)))
    return max(candidates, key=os.path.getmtime) if candidates else None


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

    for task in ALL_TASKS_ORDERED:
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


def _load_emotiv_dataframe(base_dir, emotiv_path=None):
    if not emotiv_path:
        emotiv_path = _find_emotiv_pm_file(base_dir)
    if not emotiv_path:
        emotiv_path = _select_file("Seleziona file Emotiv (.pm.bp.csv)")
    if not emotiv_path:
        return None, None
    df_emotiv = pd.read_csv(emotiv_path, skiprows=1)
    print(f"  Emotiv caricato: {os.path.basename(emotiv_path)} ({len(df_emotiv)} righe)")
    if 'Timestamp' in df_emotiv.columns:
        df_emotiv['t_rel'] = df_emotiv['Timestamp'] - df_emotiv['Timestamp'].iloc[0]
    return df_emotiv, emotiv_path


def _metric_value_columns(df_m):
    skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                 'tmin', 'tmax', 'csv_counter', 'csv_timestamp'}
    return [c for c in df_m.columns
            if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c])]


def _resolve_metric_column(df, preferred_col):
    return preferred_col if preferred_col in df.columns else None


def _prepare_emotiv_raw_norm_cols(df_emotiv):
    raw_norm_cols = {}
    for metric_key, raw_col in METRIC_EMOTIV_RAW_REF.items():
        if raw_col not in df_emotiv.columns:
            continue
        raw_vals = pd.to_numeric(df_emotiv[raw_col], errors='coerce')
        vmin, vmax = raw_vals.min(skipna=True), raw_vals.max(skipna=True)
        if pd.isna(vmin) or pd.isna(vmax) or abs(float(vmax) - float(vmin)) < 1e-12:
            continue
        norm_col = f'{raw_col}__norm01'
        df_emotiv[norm_col] = (raw_vals - vmin) / (vmax - vmin)
        raw_norm_cols[metric_key] = norm_col
    return raw_norm_cols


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


def interpret_auc(auc):
    if   auc >= 0.7: return "Discriminante (forte)"
    elif auc >= 0.6: return "Discriminante (moderato)"
    elif auc <= 0.3: return "Inv. discriminante (forte)"
    elif auc <= 0.4: return "Inv. discriminante (moderato)"
    else:            return "Non discriminante"


# =============================================================================
# CORE: allineamento temporale EEG <-> Emotiv
# =============================================================================

def _align_eeg_emotiv(df_m, df_emotiv, emotiv_ref_col, task, metric_key):
    """
    Allinea temporalmente le colonne EEG con la colonna Emotiv tramite
    interpolazione lineare sui timestamp Unix. Restituisce coppie
    (eeg_vals, emotiv_vals) per ogni colonna metrica, oppure [] se skip.
    """
    if 'Timestamp' not in df_emotiv.columns:
        print(f"  [SKIP] {task}/{metric_key}: 'Timestamp' Emotiv assente")
        return []
    if 'start_timestamp' not in df_m.columns:
        print(f"  [SKIP] {task}/{metric_key}: 'start_timestamp' assente")
        return []

    t_eeg = pd.to_numeric(df_m['start_timestamp'], errors='coerce').values
    t_eeg_mask = np.isfinite(t_eeg)
    if not t_eeg_mask.any():
        return []

    t0, t1 = np.nanmin(t_eeg[t_eeg_mask]), np.nanmax(t_eeg[t_eeg_mask])

    t_em = pd.to_numeric(df_emotiv['Timestamp'], errors='coerce').values
    v_em = pd.to_numeric(df_emotiv[emotiv_ref_col], errors='coerce').values
    valid_em = np.isfinite(t_em) & np.isfinite(v_em)
    t_em_s, v_em_s = t_em[valid_em], v_em[valid_em]
    order = np.argsort(t_em_s)
    t_em_s, v_em_s = t_em_s[order], v_em_s[order]

    if t_em_s.size < 2:
        return []
    sel = (t_em_s >= t0) & (t_em_s <= t1)
    if not sel.any():
        return []
    t_em_task, v_em_task = t_em_s[sel], v_em_s[sel]

    aligned = []
    for col in _metric_value_columns(df_m):
        eeg_full = pd.to_numeric(df_m[col], errors='coerce').values
        mask = np.isfinite(eeg_full) & t_eeg_mask
        if mask.sum() < 5:
            continue
        t_ok = t_eeg[mask]
        eeg_ok = eeg_full[mask]
        order_eeg = np.argsort(t_ok)
        t_ok, eeg_ok = t_ok[order_eeg], eeg_ok[order_eeg]

        em_interp = np.interp(t_ok, t_em_task, v_em_task, left=np.nan, right=np.nan)
        valid = np.isfinite(em_interp) & np.isfinite(eeg_ok)
        if valid.sum() < 5:
            continue
        aligned.append((col, eeg_ok[valid], em_interp[valid]))

    return aligned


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
    T-test one-sample rispetto alla media baseline.
    Per ogni metrica e ogni task, testa se la distribuzione delle finestre
    del task si discosta significativamente dalla media della baseline
    (open e closed separatamente).
    Effect size: Cohen's d.
    FDR Benjamini-Hochberg applicato su tutti i p-value dell'analisi.
    """
    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    results = []
    search_root = _resolve_results_session_dir(base_dir)

    for bl in ['baseline_open', 'baseline_closed']:
        bp_bl_path    = _find(search_root, f'{bl}_bp.csv')
        ratio_bl_path = _find(search_root, f'{bl}_ratio.csv')
        if not bp_bl_path:
            raise FileNotFoundError(f"Mancante: {bl}_bp.csv")
        if not ratio_bl_path:
            raise FileNotFoundError(f"Mancante: {bl}_ratio.csv")

        bp_bl_stats    = _find_stats_csv(bp_bl_path)
        ratio_bl_stats = _find_stats_csv(ratio_bl_path)
        if not bp_bl_stats:
            raise FileNotFoundError(f"Mancante stats: {bl}_bp_stats.csv")
        if not ratio_bl_stats:
            raise FileNotFoundError(f"Mancante stats: {bl}_ratio_stats.csv")

        df_bl_bp_stats    = pd.read_csv(bp_bl_stats)
        df_bl_ratio_stats = pd.read_csv(ratio_bl_stats)

        for task in TASKS:
            bp_task_path    = _find(search_root, f'{task}_bp.csv')
            ratio_task_path = _find(search_root, f'{task}_ratio.csv')
            if not bp_task_path:
                raise FileNotFoundError(f"Mancante: {task}_bp.csv")
            if not ratio_task_path:
                raise FileNotFoundError(f"Mancante: {task}_ratio.csv")

            df_task_bp    = pd.read_csv(bp_task_path)
            df_task_ratio = pd.read_csv(ratio_task_path)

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

                baseline_mean = pd.to_numeric(df_stats.iloc[0][stats_median_col], errors='coerce')
                if pd.isna(baseline_mean):
                    continue

                t_finite = t[np.isfinite(t)]
                if len(t_finite) < 3:
                    continue

                # T-test one-sample rispetto alla media della baseline
                try:
                    t_stat, p_val = ttest_1samp(t_finite, float(baseline_mean))
                except Exception:
                    continue

                # Cohen's d come effect size
                cohen_d = (np.mean(t_finite) - float(baseline_mean)) / (np.std(t_finite, ddof=1) + 1e-10)

                results.append({
                    'analysis':      'ttest_baseline_vs_task',
                    'Comparison':    f'{bl} vs {task}',
                    'Type':          dtype,
                    'Metric':        metric,
                    't_stat':        round(float(t_stat), 4),
                    'p_value':       p_val,
                    'effect_size_d': round(cohen_d, 4),
                    'baseline_mean': float(baseline_mean),
                    'task_mean':     float(np.mean(t_finite)),
                })

    df = pd.DataFrame(results)
    if df.empty:
        print("  Nessun risultato t-test.")
        return df

    _, df['p_fdr'], _, _ = multipletests(df['p_value'], method='fdr_bh')

    sig = df[df['p_fdr'] < alpha]
    print(f"  Confronti totali: {len(df)} | Significativi (p_fdr<{alpha}): {len(sig)}")

    df_export = _format_csv_numeric_columns(
        df, ['t_stat', 'p_value', 'p_fdr', 'effect_size_d', 'baseline_mean', 'task_mean']
    )
    _save_csv(df_export, out_dir, 'statistical_comparison_results.csv')
    return df


# =============================================================================
# 2 -- CONFRONTO TASK VS EMOTIV PM SCALED
# =============================================================================

def _compute_emotiv_vs_eeg(df_m, df_emotiv, emotiv_ref_col, task, metric_key,
                            suffix="", smooth_window=10):
    """
    Analisi completa EEG vs Emotiv su serie temporali allineate.

    INFERENZIALE (con p-value, usato per FDR):
      - Spearman rho : correlazione monotonica tra ranghi -- non assume linearita'
                       ne' distribuzioni gaussiane, robusta agli outlier EEG.
                       PREFERITA su Pearson perche' le due scale hanno origini diverse.
      - Pearson r    : correlazione lineare, mantenuta per confronto e reporting.

    DESCRITTIVO (no p-value, complementare):
      - Bland-Altman : bias sistematico (EEG - Emotiv) e LoA 95%.
                       Nota: B-A e' formalmente corretto solo se le due misure
                       sono sulla stessa scala; qui va inteso come misura
                       dell'offset strutturale tra le due pipeline, NON come
                       misura di accordo clinico.
      - Dir Agreement: % campioni in cui le derivate hanno lo stesso segno
                       (entrambe salgono o scendono). Misura la covariazione
                       temporale indipendentemente dalla scala.
      - Cross-corr   : correlazione massima e lag ottimale (in campioni).
                       Lag > 0 = EEG anticipa Emotiv; Lag < 0 = Emotiv anticipa.
      - DTW distance : Dynamic Time Warping su segnali z-scored e smoothed.
                       Misura la similarita' della forma ignorando sfasamenti locali.

    Perche' Spearman e non solo Pearson:
      Le due curve hanno scale con origini e range diversi (una e' min-max
      sulla sessione, l'altra e' output di una pipeline blackbox). Pearson
      misura la covariazione LINEARE e risente dell'offset di scala.
      Spearman misura solo se le due serie si muovono nella stessa direzione
      (concordanza monotonica) -- esattamente quello che vuoi validare.
    """
    aligned = _align_eeg_emotiv(df_m, df_emotiv, emotiv_ref_col, task, metric_key)
    results = []

    for col, eeg_s, emotiv_s in aligned:
        n = len(eeg_s)
        if n < 5:
            continue

        # ------------------------------------------------------------------
        # SPEARMAN (principale, per FDR)
        # ------------------------------------------------------------------
        try:
            rho, p_spearman = spearmanr(eeg_s, emotiv_s)
        except Exception:
            rho, p_spearman = np.nan, np.nan

        # ------------------------------------------------------------------
        # PEARSON (secondario, per confronto)
        # ------------------------------------------------------------------
        try:
            r_pearson, p_pearson = pearsonr(eeg_s, emotiv_s)
        except Exception:
            r_pearson, p_pearson = np.nan, np.nan

        # ------------------------------------------------------------------
        # BLAND-ALTMAN (descrittivo -- offset strutturale tra pipeline)
        # ------------------------------------------------------------------
        diff      = eeg_s - emotiv_s
        ba_bias   = float(np.mean(diff))
        loa_std   = float(np.std(diff, ddof=1))
        loa_lower = ba_bias - 1.96 * loa_std
        loa_upper = ba_bias + 1.96 * loa_std

        # ------------------------------------------------------------------
        # DIRECTIONAL AGREEMENT su segnale smoothed z-scored (descrittivo)
        # ------------------------------------------------------------------
        eeg_z = (eeg_s  - np.mean(eeg_s))  / (np.std(eeg_s)  + 1e-8)
        em_z  = (emotiv_s - np.mean(emotiv_s)) / (np.std(emotiv_s) + 1e-8)
        win   = min(smooth_window, max(1, n // 10))
        eeg_sm = pd.Series(eeg_z).rolling(window=win, min_periods=1, center=True).mean().values
        em_sm  = pd.Series(em_z).rolling(window=win,  min_periods=1, center=True).mean().values
        dir_agreement = float(np.mean(np.sign(np.diff(eeg_sm)) == np.sign(np.diff(em_sm))))

        # ------------------------------------------------------------------
        # CROSS-CORRELAZIONE e LAG OTTIMALE (descrittivo)
        # ------------------------------------------------------------------
        lags = correlation_lags(len(eeg_sm), len(em_sm), mode='full')
        cc   = correlate(eeg_sm, em_sm, mode='full') / (n + 1e-8)
        idx_max    = int(np.argmax(np.abs(cc)))
        max_xcorr  = float(cc[idx_max])
        lag_samples = int(lags[idx_max])

        # ------------------------------------------------------------------
        # DTW (descrittivo)
        # ------------------------------------------------------------------
        try:
            dtw_dist, _ = fastdtw(eeg_sm, em_sm, dist=lambda a, b: abs(a - b))
            dtw_dist = round(float(dtw_dist), 4)
        except Exception:
            dtw_dist = np.nan

        results.append({
            'analysis':       'vs_emotiv',
            'Task':           task,
            'Metric':         f"{metric_key}{suffix}",
            'Column':         col,
            'Emotiv_ref':     emotiv_ref_col,
            'n_samples':      n,
            # -- inferenziale (usato per FDR) --
            'spearman_rho':   round(float(rho), 4),
            'spearman_p':     p_spearman,
            'spearman_interp': interpret_correlation(rho),
            'pearson_r':      round(float(r_pearson), 4),
            'pearson_p':      p_pearson,
            'pearson_interp': interpret_correlation(r_pearson),
            # -- Bland-Altman (descrittivo) --
            'ba_bias':        round(ba_bias, 4),
            'ba_loa_lower':   round(loa_lower, 4),
            'ba_loa_upper':   round(loa_upper, 4),
            # -- shape similarity (descrittivo) --
            'dir_agreement':  round(dir_agreement, 4),
            'max_xcorr':      round(max_xcorr, 4),
            'lag_samples':    lag_samples,
            'dtw_distance':   dtw_dist,
        })

    return results


def run_vs_emotiv_scaled(base_dir, out_dir, emotiv_path=None):
    """
    Confronto EEG vs PM.Attention.Scaled / PM.CognitiveStress.Scaled di Emotiv.

    Metriche calcolate per ogni coppia (colonna EEG, colonna Emotiv) allineata:
      - Spearman rho + p  [PRINCIPALE -- FDR applicato qui]
      - Pearson r + p     [secondario, per confronto]
      - Bland-Altman bias + LoA 95%  [descrittivo: offset strutturale]
      - Directional Agreement        [descrittivo: covariazione temporale]
      - Cross-correlazione + lag     [descrittivo: sfasamento temporale]
      - DTW distance                 [descrittivo: similarita' di forma]
    """
    df_emotiv, _ = _load_emotiv_dataframe(base_dir, emotiv_path)
    if df_emotiv is None:
        return None

    results = []
    for task in TASKS:
        for metric_key in METRIC_EMOTIV_REF:
            if metric_key not in cst.METRICS_CONFIG:
                continue
            mcfg = cst.METRICS_CONFIG[metric_key]
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            if not fpath:
                print(f"  [SKIP] {task}/{metric_key}: file _norm non trovato")
                continue
            emotiv_ref_col = METRIC_EMOTIV_REF[metric_key]
            if emotiv_ref_col not in df_emotiv.columns:
                print(f"  [SKIP] {task}/{metric_key}: '{emotiv_ref_col}' non in Emotiv")
                continue
            df_m = pd.read_csv(fpath)
            results.extend(_compute_emotiv_vs_eeg(df_m, df_emotiv, emotiv_ref_col, task, metric_key))

    df = pd.DataFrame(results)
    if df.empty:
        return df

    valid_sp = df['spearman_p'].notna()
    df['p_fdr'] = np.nan
    if valid_sp.sum() > 0:
        _, p_fdr_vals, _, _ = multipletests(df.loc[valid_sp, 'spearman_p'], method='fdr_bh')
        df.loc[valid_sp, 'p_fdr'] = p_fdr_vals

    numeric_cols = ['spearman_rho', 'spearman_p', 'p_fdr',
                    'pearson_r', 'pearson_p',
                    'ba_bias', 'ba_loa_lower', 'ba_loa_upper',
                    'dir_agreement', 'max_xcorr', 'dtw_distance']
    _save_csv(_format_csv_numeric_columns(df, numeric_cols), out_dir, 'comparison_emotiv.csv')

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    sig = df[df['p_fdr'] < alpha]
    print(f"  Totali: {len(df)} | Spearman sign. (p_fdr<{alpha}): {len(sig)}")
    return df


# =============================================================================
# 3 -- CONFRONTO TASK VS EMOTIV PM RAW (norm 0-1)
# =============================================================================

def run_vs_emotiv_raw(base_dir, out_dir, emotiv_path=None):
    """
    Come run_vs_emotiv_scaled ma usa le colonne RAW normalizzate [0,1] min-max.
    Stesse metriche: Spearman (principale, FDR), Pearson, B-A, Dir Agreement,
    Cross-corr, DTW.
    """
    df_emotiv, _ = _load_emotiv_dataframe(base_dir, emotiv_path)
    if df_emotiv is None:
        return None

    raw_norm_cols = _prepare_emotiv_raw_norm_cols(df_emotiv)
    results = []

    for task in TASKS:
        for metric_key in METRIC_EMOTIV_RAW_REF:
            if metric_key not in cst.METRICS_CONFIG:
                continue
            mcfg = cst.METRICS_CONFIG[metric_key]
            fpath = _find_metric_norm(base_dir, task, mcfg['idx'], mcfg['fname'])
            if not fpath:
                print(f"  [SKIP] {task}/{metric_key}: file _norm non trovato")
                continue
            emotiv_ref_col = raw_norm_cols.get(metric_key)
            if not emotiv_ref_col or emotiv_ref_col not in df_emotiv.columns:
                print(f"  [SKIP] {task}/{metric_key}: colonna RAW norm non trovata")
                continue
            df_m = pd.read_csv(fpath)
            results.extend(_compute_emotiv_vs_eeg(df_m, df_emotiv, emotiv_ref_col, task, metric_key))

    df = pd.DataFrame(results)
    if df.empty:
        return df

    valid_sp = df['spearman_p'].notna()
    df['p_fdr'] = np.nan
    if valid_sp.sum() > 0:
        _, p_fdr_vals, _, _ = multipletests(df.loc[valid_sp, 'spearman_p'], method='fdr_bh')
        df.loc[valid_sp, 'p_fdr'] = p_fdr_vals

    numeric_cols = ['spearman_rho', 'spearman_p', 'p_fdr',
                    'pearson_r', 'pearson_p',
                    'ba_bias', 'ba_loa_lower', 'ba_loa_upper',
                    'dir_agreement', 'max_xcorr', 'dtw_distance']
    _save_csv(_format_csv_numeric_columns(df, numeric_cols), out_dir, 'comparison_emotiv_raw.csv')

    alpha = getattr(cst, 'STAT_ALPHA', 0.05)
    sig = df[df['p_fdr'] < alpha]
    print(f"  Totali: {len(df)} | Spearman sign. (p_fdr<{alpha}): {len(sig)}")
    return df


# =============================================================================
# 4 -- CONFRONTO TASK VS INFERENZA RETE NEURALE
# =============================================================================

def run_vs_network(base_dir, out_dir, network_paths=None):
    """
    MAE, RMSE e Pearson r tra metriche EEG e labels predette dalla rete neurale
    (trattate come valori numerici ordinali).
    - MAE: errore assoluto medio, stessa unita' della metrica
    - RMSE: penalizza piu' gli errori grandi rispetto al MAE
    - Pearson r: concordanza lineare tra andamento EEG e predizioni
    FDR applicato su tutti i p-value Pearson dell'analisi.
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
            df_m = pd.read_csv(fpath)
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

                # Salta se una delle due serie e' costante (Pearson indefinita)
                if np.std(eeg_s) < 1e-10 or np.std(nn_s) < 1e-10:
                    continue

                mae  = float(np.mean(np.abs(eeg_s - nn_s)))
                rmse = float(np.sqrt(np.mean((eeg_s - nn_s) ** 2)))

                try:
                    r, p_r = pearsonr(eeg_s, nn_s)
                except Exception:
                    continue

                results.append({
                    'analysis':  'mae_rmse_pearson_vs_network',
                    'Task':      task,
                    'Metric':    metric_key,
                    'Column':    col,
                    'Network':   net_key,
                    'mae':       round(mae, 4),
                    'rmse':      round(rmse, 4),
                    'pearson_r': round(r, 4),
                    'pearson_p': p_r,
                })

    df = pd.DataFrame(results)
    if df.empty:
        return df
    _, df['p_fdr'], _, _ = multipletests(df['pearson_p'], method='fdr_bh')
    _save_csv(
        _format_csv_numeric_columns(df, ['mae', 'rmse', 'pearson_r', 'pearson_p', 'p_fdr']),
        out_dir, 'comparison_network.csv'
    )
    return df


# =============================================================================
# VISUALIZZAZIONE CURVE
# =============================================================================

def _curve_metric_from_filename(filename):
    fname = os.path.basename(filename).lower()
    if 'load' in fname:
        return 'tli'
    if 'stress' in fname:
        return 'bar'
    if 'attention' in fname:
        return 'ei'
    return None


def _build_curve_selection_availability(task_payloads):
    availability = {
        task: {
            'tli': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
        }
        for task in ALL_TASKS_ORDERED
    }

    task_map = {task: (eeg_files, network_paths) for task, eeg_files, network_paths in task_payloads}
    for task in ALL_TASKS_ORDERED:
        eeg_files, network_paths = task_map.get(task, ([], None))

        for fpath in eeg_files:
            metric_key = _curve_metric_from_filename(fpath)
            if metric_key:
                try:
                    df_head = pd.read_csv(fpath, nrows=1)
                    ratio_cols = [
                        c for c in df_head.columns
                        if str(c).lower().startswith(f'ratio.{metric_key}.')
                    ]
                    band_cols = [c for c in df_head.columns if str(c).startswith('band.')]
                    pm_prefix = 'pm.stress.' if metric_key == 'bar' else ('pm.attention.' if metric_key == 'ei' else None)
                    pm_cols = [
                        c for c in df_head.columns
                        if pm_prefix and str(c).lower().startswith(pm_prefix)
                        and str(c).lower().endswith(('.emo_scaled', '.smooth', '.scaled'))
                    ]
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
            if network_paths.get('stew'):
                availability[task]['tli']['network'] = True
            if network_paths.get('sam40'):
                availability[task]['bar']['network'] = True


    return availability


def _show_curve_selection_ui(task_payloads, on_confirm=None):
    availability = _build_curve_selection_availability(task_payloads)

    section_specs = [
        (
            'Load',
            'tli',
            [
                ('tli', 'network', 'Rete STEW (Load/MWL)'),
            ],
        ),
        (
            'Stress',
            'bar',
            [
                ('bar', 'network', 'Rete SAM40 (Stress)'),
            ],
        ),
        (
            'Attention',
            'ei',
            [],
        ),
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
    _debounce_ms = 150
    _pending_after = {'id': None}

    def _set_var_safely(var_obj, value):
        if bool(var_obj.get()) != bool(value):
            var_obj.set(bool(value))

    def _register_section_var(task_name, section_name, var_obj):
        if task_name not in section_vars_by_task:
            section_vars_by_task[task_name] = {}
        if section_name not in section_vars_by_task[task_name]:
            section_vars_by_task[task_name][section_name] = []
        section_vars_by_task[task_name][section_name].append(var_obj)

        def _on_select(*_):
            if _section_guard['busy']:
                return
            if not bool(var_obj.get()):
                return
            _section_guard['busy'] = True
            try:
                for other_section_name, other_vars in section_vars_by_task.get(task_name, {}).items():
                    if other_section_name == section_name:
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
            try:
                root.after_cancel(pending_id)
            except Exception:
                pass
        _pending_after['id'] = root.after(_debounce_ms, _emit_selection)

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
                'ei': {'network': False, 'bands': [], 'ratios': [], 'pm_fields': []},
            }
            for task in ALL_TASKS_ORDERED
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
            selection[task][mk]['network']
            for task in ALL_TASKS_ORDERED
            for mk in ('tli', 'bar', 'ei')
        ) or any(
            len(selection[task][mk]['bands']) > 0
            for task in ALL_TASKS_ORDERED
            for mk in ('tli', 'bar', 'ei')
        ) or any(
            len(selection[task][mk]['ratios']) > 0
            for task in ALL_TASKS_ORDERED
            for mk in ('tli', 'bar', 'ei')
        ) or any(
            len(selection[task][mk]['pm_fields']) > 0
            for task in ALL_TASKS_ORDERED
            for mk in ('tli', 'bar', 'ei')
        )

    def _emit_selection():
        _pending_after['id'] = None
        selection = _collect_selection()
        if not _has_any_selection(selection):
            return
        if callable(on_confirm):
            on_confirm(selection)

    for task in ALL_TASKS_ORDERED:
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
                ratio_t7 = next((c for c in ratio_cols_all if str(c).lower() == f'{ratio_prefix}t7'), None)
                ratio_t8 = next((c for c in ratio_cols_all if str(c).lower() == f'{ratio_prefix}t8'), None)

                band_groups = {}
                for band_col in availability[task][eeg_metric_key]['bands']:
                    tok = str(band_col).split('.')
                    if len(tok) != 3:
                        continue
                    _, band_name, band_ch = tok
                    ch_l = band_ch.lower()
                    if ch_l not in ('avg', 't7', 't8'):
                        continue
                    if band_name not in band_groups:
                        band_groups[band_name] = {}
                    band_groups[band_name][ch_l] = band_col

                for band_name in sorted(band_groups.keys()):
                    grp = band_groups[band_name]
                    if 'avg' not in grp:
                        continue
                    parent_var = tk.BooleanVar(value=False)
                    parent_col = grp['avg']
                    parent_cb = tk.Checkbutton(section_frame, text=parent_col, variable=parent_var, anchor='w', justify='left')
                    parent_cb.grid(row=row_idx, column=0, sticky='w')
                    vars_map[(task, eeg_metric_key, 'band', parent_col)] = parent_var
                    _register_section_var(task, section_name, parent_var)
                    _register_refresh_trace(parent_var)
                    row_idx += 1
                    any_added = True
                    section_has_options = True

                    child_vars = []
                    if 't7' in grp:
                        var_t7 = tk.BooleanVar(value=False)
                        cb_t7 = tk.Checkbutton(section_frame, text=grp['t7'], variable=var_t7, anchor='w', justify='left')
                        cb_t7.grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                        vars_map[(task, eeg_metric_key, 'band', grp['t7'])] = var_t7
                        _register_section_var(task, section_name, var_t7)
                        _register_refresh_trace(var_t7)
                        row_idx += 1
                        any_added = True
                        section_has_options = True
                        child_vars.append(var_t7)
                    if 't8' in grp:
                        var_t8 = tk.BooleanVar(value=False)
                        cb_t8 = tk.Checkbutton(section_frame, text=grp['t8'], variable=var_t8, anchor='w', justify='left')
                        cb_t8.grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                        vars_map[(task, eeg_metric_key, 'band', grp['t8'])] = var_t8
                        _register_section_var(task, section_name, var_t8)
                        _register_refresh_trace(var_t8)
                        row_idx += 1
                        any_added = True
                        section_has_options = True
                        child_vars.append(var_t8)

                    section_group_vars.append((parent_var, child_vars))

                if ratio_avg:
                    ratio_parent_var = tk.BooleanVar(value=False)
                    ratio_parent_cb = tk.Checkbutton(section_frame, text=ratio_avg, variable=ratio_parent_var, anchor='w', justify='left')
                    ratio_parent_cb.grid(row=row_idx, column=0, sticky='w')
                    vars_map[(task, eeg_metric_key, 'ratio', ratio_avg)] = ratio_parent_var
                    _register_section_var(task, section_name, ratio_parent_var)
                    _register_refresh_trace(ratio_parent_var)
                    row_idx += 1
                    any_added = True
                    section_has_options = True

                    ratio_child_vars = []
                    if ratio_t7:
                        ratio_t7_var = tk.BooleanVar(value=False)
                        ratio_t7_cb = tk.Checkbutton(section_frame, text=ratio_t7, variable=ratio_t7_var, anchor='w', justify='left')
                        ratio_t7_cb.grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                        vars_map[(task, eeg_metric_key, 'ratio', ratio_t7)] = ratio_t7_var
                        _register_section_var(task, section_name, ratio_t7_var)
                        _register_refresh_trace(ratio_t7_var)
                        row_idx += 1
                        any_added = True
                        section_has_options = True
                        ratio_child_vars.append(ratio_t7_var)
                    if ratio_t8:
                        ratio_t8_var = tk.BooleanVar(value=False)
                        ratio_t8_cb = tk.Checkbutton(section_frame, text=ratio_t8, variable=ratio_t8_var, anchor='w', justify='left')
                        ratio_t8_cb.grid(row=row_idx, column=0, sticky='w', padx=(18, 0))
                        vars_map[(task, eeg_metric_key, 'ratio', ratio_t8)] = ratio_t8_var
                        _register_section_var(task, section_name, ratio_t8_var)
                        _register_refresh_trace(ratio_t8_var)
                        row_idx += 1
                        any_added = True
                        section_has_options = True
                        ratio_child_vars.append(ratio_t8_var)

                    section_group_vars.append((ratio_parent_var, ratio_child_vars))

            for pm_col in sorted(availability[task][eeg_metric_key]['pm_fields']):
                var_pm = tk.BooleanVar(value=False)
                cb_pm = tk.Checkbutton(section_frame, text=pm_col, variable=var_pm, anchor='w', justify='left')
                cb_pm.grid(row=row_idx, column=0, sticky='w')
                vars_map[(task, eeg_metric_key, 'pm', pm_col)] = var_pm
                _register_section_var(task, section_name, var_pm)
                _register_refresh_trace(var_pm)
                row_idx += 1
                any_added = True
                section_has_options = True

            for metric_key, source_key, label in option_specs:
                if not availability[task][metric_key][source_key]:
                    continue
                var = tk.BooleanVar(value=False)
                cb = tk.Checkbutton(section_frame, text=label, variable=var, anchor='w', justify='left')
                cb.grid(row=row_idx, column=0, sticky='w')
                vars_map[(task, metric_key, source_key)] = var
                _register_section_var(task, section_name, var)
                _register_refresh_trace(var)
                row_idx += 1
                any_added = True
                section_has_options = True

            for parent_var, child_vars in section_group_vars:
                def _toggle_children(*_, _parent_var=parent_var, _child_vars=child_vars):
                    if not bool(_parent_var.get()):
                        for _child_var in _child_vars:
                            _child_var.set(False)
                parent_var.trace_add('write', _toggle_children)

            if not section_has_options:
                tk.Label(section_frame, text='Nessuna serie disponibile', fg='gray').grid(row=row_idx, column=0, sticky='w')
                row_idx += 1

        if not any_added:
            tk.Label(frame, text='Nessuna serie disponibile', fg='gray').grid(row=0, column=0, sticky='w')

    # --- NUOVA SEZIONE SETTINGS ---
    settings_tab = tk.Frame(notebook)
    notebook.add(settings_tab, text="SETTINGS")

    st_frame = tk.LabelFrame(settings_tab, text="Configurazione Corrente (CONSTANTS.py)", padx=10, pady=10)
    st_frame.pack(fill='both', expand=True, padx=10, pady=10)

    # Raggruppamento costanti per tipologia per maggiore chiarezza
    groups = {
        "ACQUISITION & CHANNELS": {
            "Sampling Freq": f"{cst.SAMPLING_FREQ_HZ} Hz",
            "Channels": ", ".join(cst.CHANS_ENUM.keys()),
        },
        "EPOCHING & ARTIFACTS": {
            "Use Emotiv Bands": cst.USE_EMOTIV_BANDS,
            "Epoch Length": f"{cst.EPOCH_SEC} s",
            "Step Length": f"{cst.STEP_SEC:.3f} s",
            "Artifact Reject": f"{cst.REJECT_VOLT_V*1e6:.1f} uV",
            "Interp. Missing": cst.INTERPOLATE_MISSING_EPOCHS,
        },
        "BASELINE CONFIG": {
            "Type": cst.BASELINE_TYPE,
            "Start Offset": f"{cst.BASELINE_START_OFFSET} s",
            "End Offset": f"{cst.BASELINE_END_OFFSET} s",
        },
        "PROCESSING & NORM": {
            "Norm Type": cst.NORM_TYPE,
            "Include Baseline": cst.INCLUDE_BASELINE,
            "Pool Channels": cst.POOL_CHANNELS_BY_BAND,
            "Use Band Avg": cst.USE_BAND_AVG,
            "Relative Power": cst.GET_RELATIVE_POWER,
            "Winsorize": cst.WINSORIZE,
            "Winsor Limits": f"[{cst.WINSOR_LOWER_Q}, {cst.WINSOR_UPPER_Q}]" if cst.WINSORIZE else "OFF",
        },
        "SMOOTHING": {
            "Enabled": cst.SMOOTH_DATA,
            "Window": f"{cst.SMOOTH_WIN_LEN_SECS} s ({cst.SMOOTH_WIN_LEN_EPOCS} epoche)",
            "Mode": cst.SMOOTH_MODE,
        },
        "FILTERING": {
            "Highpass": f"{cst.HIGHPASS_FREQ_HZ} Hz",
            "Lowpass": f"{cst.LOWPASS_FREQ_HZ} Hz",
            "Notch": f"{cst.NOTCH_FREQ_HZ} Hz",
            "Butter Order": cst.BUTTER_ORDER,
        },
        "STATISTICS": {
            "Alpha (Signif.)": cst.STAT_ALPHA,
        }
    }

    cst_text = ""
    for gname, gdata in groups.items():
        cst_text += f"[{gname}]\n"
        for k, v in gdata.items():
            cst_text += f"  {k:20} : {v}\n"
        cst_text += "\n"

    # Widget di testo con scrollbar
    txt_frame = tk.Frame(st_frame)
    txt_frame.pack(fill='both', expand=True)
    
    txt_widget = tk.Text(txt_frame, font=("Consolas", 10), bg="#f8f8f8", wrap="none", height=18)
    scrollbar = tk.Scrollbar(txt_frame, command=txt_widget.yview)
    txt_widget.configure(yscrollcommand=scrollbar.set)
    
    scrollbar.pack(side="right", fill="y")
    txt_widget.pack(side="left", fill="both", expand=True)
    
    txt_widget.insert("1.0", cst_text.strip())
    txt_widget.config(state="disabled") # Non modificabile

    action_frame = tk.Frame(root, padx=10, pady=6)
    action_frame.pack(fill='x')

    def _cancel():
        pending_id = _pending_after.get('id')
        if pending_id:
            try:
                root.after_cancel(pending_id)
            except Exception:
                pass
        root.destroy()

    tk.Button(action_frame, text='Chiudi', command=_cancel).pack(side='right', padx=4)

    root.mainloop()
    return None


def run_plot_curve_comparison():
     print("\n[1/1] Seleziona cartella sessione (records/<sessione>)...")
     session_dir = _select_folder("Seleziona cartella sessione (records/<sessione>)")
     if not session_dir:
         print("Annullato.")
         return

     plotter = ComparisonPlotter(base_dir=session_dir, reset_dir=True)
     results_session, task_payloads = _collect_task_plot_payloads(session_dir)

     if not task_payloads:
         print("[plotter] Nessun task valido trovato per il plot.")
         return

     def _plot_from_selection(selected_by_task):
         selected_payloads = []
         for task, eeg_files, network_paths in task_payloads:
             task_selection = selected_by_task.get(task)
             if not task_selection:
                 continue
             has_task_selection = any(
                 task_selection[mk][src]
                 for mk in ('tli', 'bar', 'ei')
                 for src in ('network',)
             ) or any(
                 len(task_selection[mk]['bands']) > 0
                 for mk in ('tli', 'bar', 'ei')
             ) or any(
                 len(task_selection[mk]['ratios']) > 0
                 for mk in ('tli', 'bar', 'ei')
             ) or any(
                 len(task_selection[mk]['pm_fields']) > 0
                 for mk in ('tli', 'bar', 'ei')
             )
             if has_task_selection:
                 selected_payloads.append((task, eeg_files, network_paths, task_selection))

         if not selected_payloads:
             print("[plotter] Nessuna curva selezionata per i task disponibili.")
             return

         for idx, (task, eeg_files, network_paths, task_selection) in enumerate(selected_payloads, start=1):
             print(f"\n> Finestra {idx}/{len(selected_payloads)}: {task}")
             plotter.plot_curve_comparison(
                 eeg_norm_global_files=eeg_files,
                 network_path=network_paths,
                 selected_series=task_selection,
             )

     _show_curve_selection_ui(task_payloads, on_confirm=_plot_from_selection)


# =============================================================================
# 6 -- PLOT METRICHE RATIO PER TASK (violin + boxplot aggregato)
# =============================================================================

def run_plot_ratio_by_task(base_dir, out_dir):
    """
    Per ogni metrica ratio (TLI, EI, BAR) genera un subplot violin + boxplot
    che confronta la distribuzione delle epoche normalizzate nei vari task.
    Legge i file *_norm.csv dalle sotto-cartelle metriche di ogni task
    (struttura: ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>_norm.csv).

    Output: VALIDATION/ratio_metrics_by_task.png
    """
    search_root = _resolve_results_session_dir(base_dir)
    
    # Caricamento soglie globali
    thresholds_path = os.path.join(search_root, 'ANALYSIS_RES', 'thresholds.json')
    global_thresholds = None
    if os.path.isfile(thresholds_path):
        try:
            with open(thresholds_path, 'r', encoding='utf-8') as f:
                global_thresholds = json.load(f)
        except Exception as e:
            print(f"  [WARN] caricamento thresholds.json fallito: {e}")

    collected = {mk: {} for mk in RATIO_METRIC_CFG}
    for task in ALL_TASKS_ORDERED:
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
            try:
                df = pd.read_csv(matches[0])
                col_name = _resolve_metric_column(df, cfg['column'])
                if not col_name:
                    continue
                vals = pd.to_numeric(df[col_name], errors='coerce').dropna().values
                if len(vals) > 0:
                    collected[mk][task] = vals
            except Exception:
                pass

    if all(not d for d in collected.values()):
        print("  [WARN] Nessun dato ratio trovato.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle("Metriche ratio per task  --  distribuzioni aggregate (epoche normalizzate [0-1])",
                 fontsize=12, fontweight='bold', y=1.02)

    for ax, (mk, cfg) in zip(axes, RATIO_METRIC_CFG.items()):
        task_data = collected[mk]
        present   = [t for t in ALL_TASKS_ORDERED if t in task_data and len(task_data[t]) > 0]
        if not present:
            ax.set_title(cfg['label']); ax.text(0.5, 0.5, 'Nessun dato', ha='center', va='center',
                                                 transform=ax.transAxes, color='gray'); continue

        positions = np.arange(1, len(present) + 1)
        all_vals  = [task_data[t] for t in present]
        color     = cfg['color']

        vp = ax.violinplot(all_vals, positions=positions, showmedians=False, showextrema=False, widths=0.65)
        for body in vp['bodies']:
            body.set_facecolor(color); body.set_alpha(0.35)
            body.set_edgecolor(color); body.set_linewidth(0.8)

        ax.boxplot(all_vals, positions=positions, widths=0.22, notch=True, bootstrap=1000,
                   patch_artist=True,
                   medianprops=dict(color='white', linewidth=2.0),
                   boxprops=dict(facecolor=color, alpha=0.85, linewidth=0.8),
                   whiskerprops=dict(color=color, linewidth=1.0),
                   capprops=dict(color=color, linewidth=1.5),
                   flierprops=dict(marker='o', markersize=3, markerfacecolor=color,
                                   alpha=0.4, markeredgewidth=0))

        # Aggiunta soglie
        if global_thresholds:
            thr_map = global_thresholds.get('ratio', {}).get(mk, {}).get('avg')
            if thr_map:
                l, n, m = thr_map.get('low'), thr_map.get('normal'), thr_map.get('medium')
                if l is not None: ax.axhline(l, color='red', linestyle='--', alpha=0.3, linewidth=0.7)
                if n is not None: ax.axhline(n, color='red', linestyle='--', alpha=0.5, linewidth=0.9)
                if m is not None: ax.axhline(m, color='red', linestyle='--', alpha=0.7, linewidth=1.1)

        ax.set_title(cfg['label'], fontsize=11, fontweight='semibold', pad=8)
        ax.set_xticks(positions)
        ax.set_xticklabels([TASK_SHORT_LABELS.get(t, t) for t in present], fontsize=9)
        ax.set_ylabel('Valore normalizzato [0-1]', fontsize=8.5)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0.35, len(present) + 0.65)
        ax.yaxis.grid(True, linestyle=':', linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor='#888', alpha=0.35, label='Densita (violin KDE)'),
        mpatches.Patch(facecolor='#888', alpha=0.85, label='Box IQR + notch 95% CI'),
        Line2D([0], [0], color='red', linewidth=1, linestyle='--', label='Soglie (Low/Normal/Medium/High)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()

    save_path = os.path.join(out_dir, 'ratio_metrics_by_task.png')
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Salvato: {save_path}")
    plt.show()
    return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analisi statistica singolo soggetto")
    parser.add_argument(
        "--mode",
        default=None,
        choices=["1", "2", "3", "4", "5", "6", "7", "all", "baseline", "emotiv_scaled", "emotiv_raw", "network", "plot", "ratio_plot"],
        help="Modalita automatica (alias: all=7, baseline=1, emotiv_scaled=2, emotiv_raw=3, network=4, plot=5, ratio_plot=6)"
    )
    parser.add_argument("--base-dir", default=None, help="Cartella sessione (tipicamente records/<sessione>)")
    args = parser.parse_args()

    print("=" * 60)
    print("  ANALISI STATISTICA -- SINGOLO SOGGETTO")
    print("=" * 60)
    print("\nOperazioni disponibili:")
    print("  1 -- Confronto baseline vs task")
    print("  2 -- Confronto task vs Emotiv PM Scaled")
    print("  3 -- Confronto task vs Emotiv PM Raw (norm 0-1)")
    print("  4 -- Confronto task vs inferenza rete neurale")
    print("  5 -- Visualizza curve di confronto")
    print("  6 -- Plot metriche ratio per task (violin + boxplot aggregato)")
    print("  7 -- Esegui tutto (1->2->3->4) con FDR globale")
    print()

    mode_alias = {
        "all": "7",
        "baseline": "1",
        "emotiv_scaled": "2",
        "emotiv_raw": "3",
        "network": "4",
        "plot": "5",
        "ratio_plot": "6",
    }
    scelta = args.mode.strip() if args.mode else input("Scelta: ").strip()
    scelta = mode_alias.get(scelta, scelta)
    if scelta not in ('1', '2', '3', '4', '5', '6', '7'):
        print("Scelta non valida."); return

    if scelta == '5':
        run_plot_curve_comparison()
        return

    base_dir = args.base_dir if args.base_dir else _select_folder("Seleziona cartella soggetto")
    if not base_dir:
        return

    results_session_dir = _resolve_results_session_dir(base_dir)
    out_dir = _ensure_dir(os.path.join(results_session_dir, 'VALIDATION'))
    print(f"\n  Base dir : {base_dir}")
    print(f"  Output   : {out_dir}\n")

    if scelta == '1':
        print("-- 1. Confronto baseline vs task --")
        run_baseline_vs_task(base_dir, out_dir)

    elif scelta == '2':
        print("-- 2. Confronto vs Emotiv PM Scaled --")
        run_vs_emotiv_scaled(base_dir, out_dir)

    elif scelta == '3':
        print("-- 3. Confronto vs Emotiv PM Raw --")
        run_vs_emotiv_raw(base_dir, out_dir)

    elif scelta == '4':
        print("-- 4. Confronto vs inferenza rete --")
        run_vs_network(base_dir, out_dir)

    elif scelta == '6':
        print("-- 6. Plot metriche ratio per task --")
        run_plot_ratio_by_task(base_dir, out_dir)

    elif scelta == '7':
        print("-- Esecuzione completa con FDR globale --")
        print("\n[1/4] Baseline vs task")
        df1 = run_baseline_vs_task(base_dir, out_dir)
        print("\n[2/4] vs Emotiv Scaled")
        df2 = run_vs_emotiv_scaled(base_dir, out_dir)
        print("\n[3/4] vs Emotiv Raw")
        df3 = run_vs_emotiv_raw(base_dir, out_dir)
        print("\n[4/4] vs Rete neurale")
        df4 = run_vs_network(base_dir, out_dir)

        # FDR globale: raccogli p-value da tutte le analisi eseguite
        # e ricalcola la correzione su tutto il set insieme.
        p_col_map = {
            'ttest_baseline_vs_task':  'p_value',
            'vs_emotiv':               'spearman_p',   # Spearman e' la metrica principale
            'mae_rmse_pearson_vs_network': 'pearson_p',
        }
        frames = [d for d in (df1, df2, df3, df4) if d is not None and not d.empty]
        if frames:
            df_all = pd.concat(frames, ignore_index=True)
            all_p = [
                row[p_col] if (p_col := p_col_map.get(row.get('analysis', ''))) and p_col in row.index
                else np.nan
                for _, row in df_all.iterrows()
            ]
            all_p        = np.array(all_p, dtype=float)
            valid_mask   = np.isfinite(all_p)
            p_fdr_global = np.full_like(all_p, np.nan)
            if valid_mask.sum() > 0:
                _, p_fdr_global[valid_mask], _, _ = multipletests(all_p[valid_mask], method='fdr_bh')
            df_all['p_fdr_global'] = p_fdr_global
            _save_csv(df_all, out_dir, 'all_results_fdr_global.csv')
            alpha = getattr(cst, 'STAT_ALPHA', 0.05)
            print(f"\n  FDR globale -- test totali: {valid_mask.sum()} | Significativi: {int((p_fdr_global[valid_mask] < alpha).sum())}")

    print("\nFatto.")


if __name__ == "__main__":
    main()