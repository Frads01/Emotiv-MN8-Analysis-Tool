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
  6 - Esegui tutto (1 → 2 → 3 → 4) con FDR globale

Output:
  VALIDATION/
      statistical_comparison_results.csv   ← (1)
      comparison_emotiv.csv                ← (2)
      comparison_emotiv_raw.csv            ← (3)
      comparison_network.csv               ← (4)
      all_results_fdr_global.csv           ← (6) FDR ricalcolato globalmente

Metodi:
  Baseline vs task        → Wilcoxon one-sample rispetto a mediana baseline + FDR
  Metrica vs Emotiv scaled → Spearman + phase-randomization permutation test + FDR
  Metrica vs Emotiv raw   → Spearman + phase-randomization permutation test + FDR
  Metrica vs rete neurale → Kruskal-Wallis + Dunn post-hoc (FDR) + eta²
"""

import os
import json
import glob
import re
import tkinter as tk
from tkinter import filedialog
import warnings

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
from scipy.stats import spearmanr, wilcoxon, kruskal
import scikit_posthocs as sp
from statsmodels.stats.multitest import multipletests
from fastdtw import fastdtw

from modules.plotter.comparison_plotter import ComparisonPlotter
from modules import CONSTANTS as cst

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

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

BP_STATS_MEDIAN_COL = {
    'bandpower.T7.theta': 'T7.theta.median',
    'bandpower.T8.theta': 'T8.theta.median',
    'bandpower.T7.alpha': 'T7.alpha.median',
    'bandpower.T8.alpha': 'T8.alpha.median',
    'bandpower.T7.betaL': 'T7.betaL.median',
    'bandpower.T8.betaL': 'T8.betaL.median',
    'bandpower.T7.betaH': 'T7.betaH.median',
    'bandpower.T8.betaH': 'T8.betaH.median',
}

RATIO_STATS_MEDIAN_COL = {
    'ratios.tli.avg': 'avg.tli.median',
    'ratios.btr.avg': 'avg.btr.median',
    'ratios.ei.avg':  'avg.ei.median',
    'ratios.bar.avg': 'avg.bar.median',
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

THRESHOLD_PERCENTILES = (10, 25, 75, 90)


# =============================================================================
# PHASE RANDOMIZATION TEST — a livello modulo, non dentro il loop
# =============================================================================

def phase_randomization_test(x, y, n_permutations=1000):
    """
    Testa la correlazione di Spearman tra x e y correggendo per
    autocorrelazione tramite phase-randomization (Theiler et al. 1992).
    Permuta le fasi FFT di x preservando l'ampiezza spettrale (e quindi
    l'autocorrelazione), distruggendo solo la relazione temporale con y.

    Returns:
        observed_r (float): Spearman rho osservato
        p_value (float): p-value corretto per autocorrelazione
    """
    observed_r, _ = spearmanr(x, y)
    null_dist = []
    for _ in range(n_permutations):
        fft_x = np.fft.rfft(x)
        phases = np.exp(1j * np.random.uniform(0, 2 * np.pi, len(fft_x)))
        x_perm = np.fft.irfft(np.abs(fft_x) * phases, n=len(x))
        r_perm, _ = spearmanr(x_perm, y)
        null_dist.append(r_perm)
    p_value = np.mean(np.abs(null_dist) >= np.abs(observed_r))
    return observed_r, p_value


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
# CORE: allineamento temporale EEG ↔ Emotiv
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
# 1 — CONFRONTO BASELINE VS TASK
# =============================================================================

def _find_stats_csv(data_csv_path):
    if not data_csv_path:
        return None
    stem, _ = os.path.splitext(data_csv_path)
    stats_path = f'{stem}_stats.csv'
    return stats_path if os.path.isfile(stats_path) else None


def run_baseline_vs_task(base_dir, out_dir):
    """
    Wilcoxon signed-rank one-sample rispetto alla mediana baseline.
    Per ogni metrica e ogni task, testa se la distribuzione delle finestre
    del task si discosta significativamente dalla mediana della baseline
    (open e closed separatamente).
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

                baseline_median = pd.to_numeric(df_stats.iloc[0][stats_median_col], errors='coerce')
                if pd.isna(baseline_median):
                    continue

                d = t - float(baseline_median)
                d = d[np.isfinite(d)]
                if len(d) < 3:
                    continue

                # FIX: gestisce d tutti uguali (d==0) oltre al ValueError generico
                try:
                    stat_val, p_val = wilcoxon(d)
                except ValueError:
                    continue

                # rank-biserial r come effect size
                n = len(d)
                r_rb = 1 - (2 * stat_val) / (n * (n + 1) / 2)

                results.append({
                    'analysis':         'wilcoxon_baseline_vs_task',
                    'Comparison':       f'{bl} vs {task}',
                    'Type':             dtype,
                    'Metric':           metric,
                    'wilcoxon_stat':    stat_val,
                    'p_value':          p_val,
                    'effect_size_r':    round(r_rb, 4),
                    'baseline_median':  float(baseline_median),
                    'task_median':      float(np.median(t)),
                })

    df = pd.DataFrame(results)
    if df.empty:
        print("  Nessun risultato Wilcoxon.")
        return df

    _, df['p_fdr'], _, _ = multipletests(df['p_value'], method='fdr_bh')

    # FIX: summary usa p_fdr, non p_value raw
    sig = df[df['p_fdr'] < alpha]
    print(f"  Confronti totali: {len(df)} | Significativi (p_fdr<{alpha}): {len(sig)}")

    df_export = _format_csv_numeric_columns(
        df, ['wilcoxon_stat', 'p_value', 'p_fdr', 'effect_size_r', 'baseline_median', 'task_median']
    )
    _save_csv(df_export, out_dir, 'statistical_comparison_results.csv')
    return df


# =============================================================================
# 2 — CONFRONTO TASK VS EMOTIV PM SCALED
# =============================================================================

def _compute_emotiv_correlations(df_m, df_emotiv, emotiv_ref_col, task, metric_key, suffix=""):
    """
    Spearman + phase-randomization permutation test (Theiler et al. 1992)
    per correggere il p-value rispetto all'autocorrelazione delle serie EEG.
    """
    aligned = _align_eeg_emotiv(df_m, df_emotiv, emotiv_ref_col, task, metric_key)
    results = []
    for col, eeg_s, emotiv_s in aligned:
        rho, p_perm = phase_randomization_test(eeg_s, emotiv_s, n_permutations=1000)
        results.append({
            'analysis':    'spearman_vs_emotiv',
            'Task':        task,
            'Metric':      f"{metric_key}{suffix}",
            'Column':      col,
            'Emotiv_ref':  emotiv_ref_col,
            'spearman_rho': rho,
            'spearman_p':  p_perm,
        })
    return results


def run_vs_emotiv_scaled(base_dir, out_dir, emotiv_path=None):
    """
    Correlazione Spearman + phase-randomization tra metriche EEG e
    PM.Attention.Scaled / PM.CognitiveStress.Scaled di Emotiv.
    FDR applicato su tutti i p-value dell'analisi.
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
            results.extend(_compute_emotiv_correlations(df_m, df_emotiv, emotiv_ref_col, task, metric_key))

    df = pd.DataFrame(results)
    if df.empty:
        return df
    _, df['p_fdr'], _, _ = multipletests(df['spearman_p'], method='fdr_bh')
    _save_csv(_format_csv_numeric_columns(df, ['spearman_rho', 'spearman_p', 'p_fdr']),
              out_dir, 'comparison_emotiv.csv')
    return df


# =============================================================================
# 3 — CONFRONTO TASK VS EMOTIV PM RAW (norm 0-1)
# =============================================================================

def run_vs_emotiv_raw(base_dir, out_dir, emotiv_path=None):
    """
    Come run_vs_emotiv_scaled ma usa le colonne RAW normalizzate [0,1].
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
            results.extend(_compute_emotiv_correlations(df_m, df_emotiv, emotiv_ref_col, task, metric_key))

    df = pd.DataFrame(results)
    if df.empty:
        return df
    _, df['p_fdr'], _, _ = multipletests(df['spearman_p'], method='fdr_bh')
    _save_csv(_format_csv_numeric_columns(df, ['spearman_rho', 'spearman_p', 'p_fdr']),
              out_dir, 'comparison_emotiv_raw.csv')
    return df


# =============================================================================
# 4 — CONFRONTO TASK VS INFERENZA RETE NEURALE
# =============================================================================

def run_vs_network(base_dir, out_dir, network_paths=None):
    """
    Kruskal-Wallis per testare se la distribuzione delle metriche EEG
    differisce tra i livelli predetti dalla rete neurale (variabile ordinale).
    Post-hoc Dunn con FDR se KW significativo.
    Effect size: eta-squared su ranghi.
    FDR applicato su tutti i p-value Kruskal dell'analisi.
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
            label_col = next((c for c in ('LABEL', 'label', 'PREDICTION', 'prediction')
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
                nn_s  = nn_labels[:n]
                classes = np.unique(nn_s)
                if len(classes) < 2:
                    continue

                groups = [eeg_s[nn_s == c] for c in classes]
                if any(len(g) < 2 for g in groups):
                    continue

                try:
                    h_stat, p_kw = kruskal(*groups)
                except Exception:
                    continue

                k    = len(classes)
                eta2 = (h_stat - k + 1) / (n - k) if n > k else np.nan

                # Dunn post-hoc con FDR (solo se KW significativo a livello nominale)
                dunn_results = {}
                if p_kw < 0.05:
                    df_dunn = pd.DataFrame({'val': eeg_s, 'group': nn_s})
                    dunn_matrix = sp.posthoc_dunn(
                        df_dunn, val_col='val', group_col='group', p_adjust='fdr_bh'
                    )
                    for i, c1 in enumerate(classes):
                        for c2 in classes[i + 1:]:
                            dunn_results[f'p_{c1}_vs_{c2}'] = dunn_matrix.loc[c1, c2]

                results.append({
                    'analysis':  'kruskal_vs_network',
                    'Task':      task,
                    'Metric':    metric_key,
                    'Column':    col,
                    'Network':   net_key,
                    'H_stat':    round(h_stat, 4),
                    'p_kruskal': round(p_kw, 4),
                    'eta2':      round(eta2, 4) if not np.isnan(eta2) else np.nan,
                    **dunn_results
                })

    df = pd.DataFrame(results)
    if df.empty:
        return df
    _, df['p_fdr'], _, _ = multipletests(df['p_kruskal'], method='fdr_bh')
    _save_csv(_format_csv_numeric_columns(df, ['H_stat', 'p_kruskal', 'p_fdr', 'eta2']),
              out_dir, 'comparison_network.csv')
    return df


# =============================================================================
# DESCRITTIVA: similarità curve (non inferenziale)
# =============================================================================

def _compute_emotiv_similarity(df_m, df_emotiv, emotiv_ref_col, task, metric_key,
                                suffix="", smooth_window=10):
    """
    Misure descrittive di similarità tra curve EEG ed Emotiv:
    - Directional Agreement: concordanza del segno delle derivate
    - Cross-correlazione e lag ottimale
    - DTW distance
    Non produce p-value — è complementare all'analisi inferenziale.
    """
    aligned = _align_eeg_emotiv(df_m, df_emotiv, emotiv_ref_col, task, metric_key)
    results = []

    for col, eeg_s, emotiv_s in aligned:
        if len(eeg_s) < smooth_window:
            continue

        eeg_z  = (eeg_s    - np.mean(eeg_s))    / (np.std(eeg_s)    + 1e-8)
        em_z   = (emotiv_s - np.mean(emotiv_s)) / (np.std(emotiv_s) + 1e-8)

        eeg_sm = pd.Series(eeg_z).rolling(window=smooth_window, min_periods=1, center=True).mean().values
        em_sm  = pd.Series(em_z).rolling(window=smooth_window,  min_periods=1, center=True).mean().values

        dir_agreement = float(np.mean(np.sign(np.diff(eeg_sm)) == np.sign(np.diff(em_sm))))

        lags = correlation_lags(len(eeg_sm), len(em_sm), mode='full')
        cc   = correlate(eeg_sm, em_sm, mode='full') / len(eeg_sm)
        idx_max = np.argmax(np.abs(cc))

        distance, _ = fastdtw(eeg_sm, em_sm, dist=lambda a, b: abs(a - b))

        results.append({
            'Task':           task,
            'Metric':         f"{metric_key}{suffix}",
            'Column':         col,
            'Emotiv_ref':     emotiv_ref_col,
            'Dir_Agreement':  round(dir_agreement, 4),
            'Max_CrossCorr':  round(float(cc[idx_max]), 4),
            'Lag_Seconds':    int(lags[idx_max]),
            'DTW_Distance':   round(distance, 4),
            'n_samples':      len(eeg_s),
        })

    return results


# =============================================================================
# VISUALIZZAZIONE CURVE
# =============================================================================

def run_plot_curve_comparison():
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)

    print("\n[1/2] Seleziona la cartella del TASK contenente i file _norm...")
    task_dir = filedialog.askdirectory(title="Seleziona cartella TASK")
    if not task_dir:
        print("Annullato."); root.destroy(); return

    eeg_files = [
        p for p in glob.glob(os.path.join(task_dir, "**", "*_norm.csv"), recursive=True)
        if not p.lower().endswith("_norm_global.csv")
    ]
    if not eeg_files:
        print(f"Nessun file _norm.csv trovato in {task_dir}"); root.destroy(); return
    print(f"Trovati {len(eeg_files)} file EEG.")

    print("\n[2/2] Seleziona il file Emotiv (.pm.bp.csv)...")
    emotiv_path = filedialog.askopenfilename(
        title="Seleziona file Emotiv",
        filetypes=[("CSV Emotiv", "*.pm.bp.csv"), ("All Files", "*.*")]
    )
    if not emotiv_path:
        print("Annullato."); root.destroy(); return
    root.destroy()

    task_token    = _normalize_token(os.path.basename(os.path.normpath(task_dir)))
    session_dir   = os.path.dirname(emotiv_path)
    norm          = os.path.normpath(session_dir)
    drive, tail   = os.path.splitdrive(norm)
    has_root      = tail.startswith(os.sep)
    parts         = [p for p in tail.split(os.sep) if p]
    inf_dir       = None
    for i, part in enumerate(parts):
        if part.lower() == 'records':
            parts[i] = 'results'
            mapped_tail = os.path.join(*parts)
            if has_root:
                mapped_tail = os.sep + mapped_tail
            results_session = f"{drive}{mapped_tail}" if drive else mapped_tail
            candidate = os.path.join(results_session, 'INFERENCE')
            if os.path.isdir(candidate):
                inf_dir = candidate
            break

    network_paths = {}
    if inf_dir:
        for ds in ('sam40', 'stew'):
            candidates = [
                fp for fp in glob.glob(os.path.join(inf_dir, "*.csv"))
                if ds in os.path.basename(fp).lower() and task_token in os.path.basename(fp).lower()
            ]
            if candidates:
                network_paths[ds] = max(candidates, key=os.path.getmtime)

    plotter = ComparisonPlotter(base_dir=session_dir, reset_dir=True)
    plotter.plot_curve_comparison(
        eeg_norm_global_files=eeg_files,
        emotiv_path=emotiv_path,
        network_path=network_paths or None
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  ANALISI STATISTICA — SINGOLO SOGGETTO")
    print("=" * 60)
    print("\nOperazioni disponibili:")
    print("  1 — Confronto baseline vs task")
    print("  2 — Confronto task vs Emotiv PM Scaled")
    print("  3 — Confronto task vs Emotiv PM Raw (norm 0-1)")
    print("  4 — Confronto task vs inferenza rete neurale")
    print("  5 — Visualizza curve di confronto")
    print("  6 — Esegui tutto (1→2→3→4) con FDR globale")
    print()

    scelta = input("Scelta: ").strip()
    if scelta not in ('1', '2', '3', '4', '5', '6'):
        print("Scelta non valida."); return

    if scelta == '5':
        run_plot_curve_comparison()
        return

    base_dir = _select_folder("Seleziona cartella soggetto")
    if not base_dir:
        return

    results_session_dir = _resolve_results_session_dir(base_dir)
    out_dir = _ensure_dir(os.path.join(results_session_dir, 'VALIDATION'))
    print(f"\n  Base dir : {base_dir}")
    print(f"  Output   : {out_dir}\n")

    if scelta == '1':
        print("── 1. Confronto baseline vs task ──")
        run_baseline_vs_task(base_dir, out_dir)

    elif scelta == '2':
        print("── 2. Confronto vs Emotiv PM Scaled ──")
        run_vs_emotiv_scaled(base_dir, out_dir)

    elif scelta == '3':
        print("── 3. Confronto vs Emotiv PM Raw ──")
        run_vs_emotiv_raw(base_dir, out_dir)

    elif scelta == '4':
        print("── 4. Confronto vs inferenza rete ──")
        run_vs_network(base_dir, out_dir)

    elif scelta == '6':
        print("── Esecuzione completa con FDR globale ──")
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
            'wilcoxon_baseline_vs_task': 'p_value',
            'spearman_vs_emotiv':        'spearman_p',
            'kruskal_vs_network':        'p_kruskal',
        }
        frames = [d for d in (df1, df2, df3, df4) if d is not None and not d.empty]
        if frames:
            df_all = pd.concat(frames, ignore_index=True)
            # ogni riga ha la colonna 'analysis' che indica da dove viene
            all_p = []
            for _, row in df_all.iterrows():
                p_col = p_col_map.get(row.get('analysis', ''))
                if p_col and p_col in row.index:
                    all_p.append(row[p_col])
                else:
                    all_p.append(np.nan)

            all_p = np.array(all_p, dtype=float)
            valid_mask = np.isfinite(all_p)
            p_fdr_global = np.full_like(all_p, np.nan)
            if valid_mask.sum() > 0:
                _, p_fdr_global[valid_mask], _, _ = multipletests(
                    all_p[valid_mask], method='fdr_bh'
                )
            df_all['p_fdr_global'] = p_fdr_global
            _save_csv(df_all, out_dir, 'all_results_fdr_global.csv')
            alpha = getattr(cst, 'STAT_ALPHA', 0.05)
            n_sig = int((p_fdr_global[valid_mask] < alpha).sum())
            print(f"\n  FDR globale — test totali: {valid_mask.sum()} | Significativi: {n_sig}")

    print("\nFatto.")


if __name__ == "__main__":
    main()