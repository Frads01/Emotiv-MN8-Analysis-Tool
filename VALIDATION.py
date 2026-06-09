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



# =============================================================================
# COHERENCE EVALUATION (opzione 2)
# =============================================================================
import os
import sys
import pandas as pd
import numpy as np
import glob
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, pointbiserialr, rankdata
import matplotlib.pyplot as plt
import seaborn as sns

# Configurazione percorsi
BASE_DIR = Path(r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
import modules.CONSTANTS as cst
RESULTS_DIR = BASE_DIR / "RESULTS"

# Registrazioni da ignorare (es. ["Sub20__030030_26mag12"])
IGNORE_RECORDINGS = []

CALCULATE_CORRELATIONS = False

# Mapping dei compiti
TASK_MAPPING = {
    'arithmetic': {
        'inf_suffix': 'Arithmetic',
        'c_load_prefix': '1_arithmetic_cognitive_load',
        'att_prefix': '2_arithmetic_attention',
        'str_prefix': '3_arithmetic_stress'
    },
    'sart': {
        'inf_suffix': 'SART',
        'c_load_prefix': '1_sart_cognitive_load',
        'att_prefix': '2_sart_attention',
        'str_prefix': '3_sart_stress'
    },
    'stroop': {
        'inf_suffix': 'Stroop',
        'c_load_prefix': '1_stroop_cognitive_load',
        'att_prefix': '2_stroop_attention',
        'str_prefix': '3_stroop_stress'
    }
}

def align_metrics_with_inference(df_metrics, df_inference):
    """
    Allinea le metriche ad alta risoluzione (1s) con le predizioni del modello.
    """
    if df_metrics.empty or df_inference.empty:
        return pd.DataFrame()
        
    df_inf_sorted = df_inference.sort_values('timestamp_rel')
    
    if 'start' in df_inf_sorted.columns and 'end' in df_inf_sorted.columns:
        durations = df_inf_sorted['end'] - df_inf_sorted['start']
    else:
        durations = 4.0
        
    aligned_preds = []
    for _, row in df_metrics.iterrows():
        t = row['start_timestamp_rel']
        match = df_inf_sorted[(df_inf_sorted['timestamp_rel'] <= t + 0.01) & 
                              (t < df_inf_sorted['timestamp_rel'] + durations - 0.01)]
        
        if not match.empty:
            aligned_preds.append(match.iloc[0]['PREDICTION'])
        else:
            closest_idx = (df_inf_sorted['timestamp_rel'] - t).abs().idxmin()
            aligned_preds.append(df_inf_sorted.loc[closest_idx, 'PREDICTION'])
            
    df_aligned = df_metrics.copy()
    df_aligned['PREDICTION'] = aligned_preds
    return df_aligned
def compute_coherence(df, col1, col2, is_inference=False):
    """
    Calcola Pearson (r, p-value, CI95%), Spearman (rho, p-value, CI95% via bootstrap),
    e metriche di errore/similitudine (MSE, RMSE, MAE, Cross-Correlation, Confronto delle derivate)
    su serie z-scored. Per l'inferenza calcola la correlazione Punto-Biseriale, ROC-AUC, e Cohen's d.
    """
    c1 = pd.to_numeric(df[col1], errors='coerce').to_numpy(dtype=float)
    c2 = pd.to_numeric(df[col2], errors='coerce').to_numpy(dtype=float)
    
    valid = pd.DataFrame({'c1': c1, 'c2': c2}).dropna()
    n = len(valid)
    if n < 5:
        if is_inference:
            return {
                'pb_r': np.nan, 'pb_p': np.nan, 'pb_ic': (np.nan, np.nan),
                'spearman_r': np.nan, 'spearman_p': np.nan, 'spearman_ic': (np.nan, np.nan),
                'auc': np.nan, 'deriv_corr': np.nan, 'cohens_d': np.nan
            }
        else:
            return {
                'pearson_r': np.nan, 'pearson_p': np.nan, 'pearson_ic': (np.nan, np.nan),
                'spearman_r': np.nan, 'spearman_p': np.nan, 'spearman_ic': (np.nan, np.nan),
                'mse': np.nan, 'rmse': np.nan, 'mae': np.nan, 'deriv_corr': np.nan
            }
        
    v1, v2 = valid['c1'].values, valid['c2'].values
    
    # 2. Spearman
    if CALCULATE_CORRELATIONS:
        rho, p_spearman = spearmanr(v1, v2)
        # Spearman CI95% via bootstrap (1000 iterations, rng seed 42)
        rng = np.random.default_rng(42)
        boot_rhos = []
        for _ in range(1000):
            indices = rng.choice(n, size=n, replace=True)
            bv1 = v1[indices]
            bv2 = v2[indices]
            if np.var(bv1) > 0 and np.var(bv2) > 0:
                brho, _ = spearmanr(bv1, bv2)
                boot_rhos.append(brho)
            else:
                boot_rhos.append(np.nan)
        boot_rhos = np.array(boot_rhos)
        boot_rhos_clean = boot_rhos[~np.isnan(boot_rhos)]
        if len(boot_rhos_clean) > 0:
            spearman_ic = (np.percentile(boot_rhos_clean, 2.5), np.percentile(boot_rhos_clean, 97.5))
        else:
            spearman_ic = (np.nan, np.nan)
    else:
        rho, p_spearman = np.nan, np.nan
        spearman_ic = (np.nan, np.nan)
        
    # Confronto delle derivate (correlazione di Pearson delle differenze prime)
    z1 = (v1 - np.mean(v1)) / (np.std(v1) + 1e-8)
    z2 = (v2 - np.mean(v2)) / (np.std(v2) + 1e-8)
    
    d1 = np.diff(z1)
    d2 = np.diff(z2)
    if len(d1) > 1 and np.std(d1) > 0 and np.std(d2) > 0:
        deriv_corr, _ = pearsonr(d1, d2)
    else:
        deriv_corr = np.nan
        
    if is_inference:
        unique_vals = np.unique(v2)
        if len(unique_vals) == 2:
            v2_bin = np.where(v2 == unique_vals[1], 1, 0)
        elif len(unique_vals) == 1:
            v2_bin = np.zeros_like(v2, dtype=int)
        else:
            v2_bin = np.where(v2 >= np.median(v2), 1, 0)
            
        if CALCULATE_CORRELATIONS:
            if len(np.unique(v2_bin)) < 2:
                pb_r, pb_p = np.nan, np.nan
                pb_ic = (np.nan, np.nan)
            else:
                try:
                    pb_r, pb_p = pointbiserialr(v2_bin, v1)
                except Exception:
                    pb_r, pb_p = np.nan, np.nan
                if n > 3 and not np.isnan(pb_r) and abs(pb_r) < 1.0:
                    z = np.arctanh(pb_r)
                    se = 1.0 / np.sqrt(n - 3)
                    lower_z = z - 1.96 * se
                    upper_z = z + 1.96 * se
                    pb_ic = (np.tanh(lower_z), np.tanh(upper_z))
                else:
                    pb_ic = (pb_r, pb_r) if not np.isnan(pb_r) and abs(pb_r) == 1.0 else (np.nan, np.nan)
        else:
            pb_r, pb_p = np.nan, np.nan
            pb_ic = (np.nan, np.nan)
                
        # Calcola ROC-AUC manualmente con ranksum
        pos_samples = v1[v2_bin == 1]
        neg_samples = v1[v2_bin == 0]
        n_pos = len(pos_samples)
        n_neg = len(neg_samples)
        if n_pos > 0 and n_neg > 0:
            combined = np.concatenate([pos_samples, neg_samples])
            ranks = rankdata(combined)
            r_pos = np.sum(ranks[:n_pos])
            u_pos = r_pos - n_pos * (n_pos + 1) / 2.0
            auc = u_pos / (n_pos * n_neg)
        else:
            auc = np.nan
            
        # Cohen's d
        if n_pos > 1 and n_neg > 1:
            mean_pos = np.mean(pos_samples)
            mean_neg = np.mean(neg_samples)
            var_pos = np.var(pos_samples, ddof=1)
            var_neg = np.var(neg_samples, ddof=1)
            s_pooled = np.sqrt(((n_pos - 1) * var_pos + (n_neg - 1) * var_neg) / (n_pos + n_neg - 2))
            if s_pooled > 0:
                cohens_d = (mean_pos - mean_neg) / s_pooled
            else:
                cohens_d = np.nan
        else:
            cohens_d = np.nan
            
        return {
            'pb_r': pb_r, 'pb_p': pb_p, 'pb_ic': pb_ic,
            'spearman_r': rho, 'spearman_p': p_spearman, 'spearman_ic': spearman_ic,
            'auc': auc, 'deriv_corr': deriv_corr, 'cohens_d': cohens_d
        }
    else:
        if CALCULATE_CORRELATIONS:
            # 1. Pearson
            r, p_pearson = pearsonr(v1, v2)
            # Pearson CI95% via Fisher
            if n > 3 and not np.isnan(r) and abs(r) < 1.0:
                z = np.arctanh(r)
                se = 1.0 / np.sqrt(n - 3)
                lower_z = z - 1.96 * se
                upper_z = z + 1.96 * se
                pearson_ic = (np.tanh(lower_z), np.tanh(upper_z))
            else:
                pearson_ic = (r, r) if not np.isnan(r) and abs(r) == 1.0 else (np.nan, np.nan)
        else:
            r, p_pearson = np.nan, np.nan
            pearson_ic = (np.nan, np.nan)
            
        mse = np.mean((v1 - v2) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(v1 - v2))
        
        return {
            'pearson_r': r, 'pearson_p': p_pearson, 'pearson_ic': pearson_ic,
            'spearman_r': rho, 'spearman_p': p_spearman, 'spearman_ic': spearman_ic,
            'mse': mse, 'rmse': rmse, 'mae': mae, 'deriv_corr': deriv_corr
        }


def evaluate_and_print_comparison(df, col_candidates, target_col, target_label, is_inference=False):
    """
    Valuta e stampa il confronto tra candidati e target, decidendo il vincitore
    basato su Pearson, Spearman, MSE, RMSE e MAE. Per l'inferenza usa Point-Biserial, ROC-AUC, e Cohen's d.
    """
    results_pearson = {}
    results_spearman = {}
    results_mse = {}
    results_rmse = {}
    results_mae = {}
    results_pb = {}
    results_auc = {}
    results_d = {}
    sig_info = {}
    
    for label, col in col_candidates:
        if col and col in df.columns:
            res = compute_coherence(df, col, target_col, is_inference=is_inference)
            
            def get_p_flag(p):
                if np.isnan(p): return ""
                if p < 0.001: return "***"
                if p < 0.01: return "**"
                if p < 0.05: return "*"
                return ""
                
            s_r = res['spearman_r']
            s_p = res['spearman_p']
            s_ci = res['spearman_ic']
            s_flag = get_p_flag(s_p)
            sign_s = f"{s_r:+.4f}{s_flag} (p={s_p:.4f})" if not np.isnan(s_r) else "NaN"
            ci_s_str = f"[{s_ci[0]:+.4f}, {s_ci[1]:+.4f}]" if not np.isnan(s_ci[0]) else "NaN"
            
            deriv_corr = res['deriv_corr']
            
            if is_inference:
                pb_r = res['pb_r']
                pb_p = res['pb_p']
                pb_ci = res['pb_ic']
                auc = res['auc']
                cohens_d = res['cohens_d']
                pb_flag = get_p_flag(pb_p)
                sign_pb = f"{pb_r:+.4f}{pb_flag} (p={pb_p:.4f})" if not np.isnan(pb_r) else "NaN"
                ci_pb_str = f"[{pb_ci[0]:+.4f}, {pb_ci[1]:+.4f}]" if not np.isnan(pb_ci[0]) else "NaN"
                
                print(f"      - {label} vs {target_label}")
                if CALCULATE_CORRELATIONS:
                    print(f"        PT-BISERIAL: {sign_pb:<23s}IC95%: {ci_pb_str}")
                    print(f"        SPEARMAN:    {sign_s:<23s}IC95%: {ci_s_str}")
                print(f"        ROC-AUC:     {auc:.4f}")
                print(f"        COHEN'S D:   {cohens_d:+.4f}" if not np.isnan(cohens_d) else "        COHEN'S D:   NaN")
                print(f"        Deriv-Corr:  {deriv_corr:+.4f}")
                
                if CALCULATE_CORRELATIONS:
                    if not np.isnan(pb_r):
                        results_pb[label] = pb_r
                    if not np.isnan(s_r):
                        results_spearman[label] = s_r
                if not np.isnan(auc):
                    results_auc[label] = auc
                if not np.isnan(cohens_d):
                    results_d[label] = cohens_d
                    
                sig_info[label] = {
                    'pb_sig': (pb_p < 0.05) if CALCULATE_CORRELATIONS else False,
                    'spearman_sig': (s_p < 0.05) if CALCULATE_CORRELATIONS else False
                }
            else:
                p_r = res['pearson_r']
                p_p = res['pearson_p']
                p_ci = res['pearson_ic']
                mse = res['mse']
                rmse = res['rmse']
                mae = res['mae']
                p_flag = get_p_flag(p_p)
                sign_p = f"{p_r:+.4f}{p_flag} (p={p_p:.4f})" if not np.isnan(p_r) else "NaN"
                ci_p_str = f"[{p_ci[0]:+.4f}, {p_ci[1]:+.4f}]" if not np.isnan(p_ci[0]) else "NaN"
                
                print(f"      - {label} vs {target_label}")
                if CALCULATE_CORRELATIONS:
                    print(f"        PEARSON:  {sign_p:<24s}IC95%: {ci_p_str}")
                    print(f"        SPEARMAN: {sign_s:<23s}IC95%: {ci_s_str}")
                print(f"        MSE:      {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
                print(f"        Deriv-Corr: {deriv_corr:+.4f}")
                
                if CALCULATE_CORRELATIONS:
                    if not np.isnan(p_r):
                        results_pearson[label] = p_r
                    if not np.isnan(s_r):
                        results_spearman[label] = s_r
                if not np.isnan(mse):
                    results_mse[label] = mse
                if not np.isnan(rmse):
                    results_rmse[label] = rmse
                if not np.isnan(mae):
                    results_mae[label] = mae
                    
                sig_info[label] = {
                    'pearson_sig': (p_p < 0.05) if CALCULATE_CORRELATIONS else False,
                    'spearman_sig': (s_p < 0.05) if CALCULATE_CORRELATIONS else False
                }
                
    if is_inference:
        winner_pb = "Nessuno"
        winner_pb_sig = False
        if CALCULATE_CORRELATIONS and results_pb:
            winner_pb = max(results_pb, key=results_pb.get)
            print(f"      => Vincitore PT-BISERIAL: {winner_pb} (Pt-Biserial: {results_pb[winner_pb]:+.4f})")
            winner_pb_sig = sig_info.get(winner_pb, {}).get('pb_sig', False)
        elif CALCULATE_CORRELATIONS:
            print("      => Vincitore PT-BISERIAL: Nessuno")
            
        winner_spearman = "Nessuno"
        winner_spearman_sig = False
        if CALCULATE_CORRELATIONS and results_spearman:
            winner_spearman = max(results_spearman, key=results_spearman.get)
            print(f"      => Vincitore SPEARMAN: {winner_spearman} (Spearman: {results_spearman[winner_spearman]:+.4f})")
            winner_spearman_sig = sig_info.get(winner_spearman, {}).get('spearman_sig', False)
        elif CALCULATE_CORRELATIONS:
            print("      => Vincitore SPEARMAN: Nessuno")
            
        winner_auc = "Nessuno"
        if results_auc:
            winner_auc = max(results_auc, key=results_auc.get)
            print(f"      => Vincitore ROC-AUC: {winner_auc} (ROC-AUC: {results_auc[winner_auc]:.4f})")
        else:
            print("      => Vincitore ROC-AUC: Nessuno")
            
        winner_d = "Nessuno"
        if results_d:
            winner_d = max(results_d, key=results_d.get)
            print(f"      => Vincitore COHEN'S D: {winner_d} (Cohen's d: {results_d[winner_d]:+.4f})")
        else:
            print("      => Vincitore COHEN'S D: Nessuno")
            
        return (winner_pb, winner_pb_sig), (winner_spearman, winner_spearman_sig), (winner_auc, False), (winner_d, False), ("Nessuno", False)
    else:
        winner_pearson = "Nessuno"
        winner_pearson_sig = False
        if CALCULATE_CORRELATIONS and results_pearson:
            winner_pearson = max(results_pearson, key=results_pearson.get)
            print(f"      => Vincitore PEARSON: {winner_pearson} (Pearson: {results_pearson[winner_pearson]:+.4f})")
            winner_pearson_sig = sig_info.get(winner_pearson, {}).get('pearson_sig', False)
        elif CALCULATE_CORRELATIONS:
            print("      => Vincitore PEARSON: Nessuno")
            
        winner_spearman = "Nessuno"
        winner_spearman_sig = False
        if CALCULATE_CORRELATIONS and results_spearman:
            winner_spearman = max(results_spearman, key=results_spearman.get)
            print(f"      => Vincitore SPEARMAN: {winner_spearman} (Spearman: {results_spearman[winner_spearman]:+.4f})")
            winner_spearman_sig = sig_info.get(winner_spearman, {}).get('spearman_sig', False)
        elif CALCULATE_CORRELATIONS:
            print("      => Vincitore SPEARMAN: Nessuno")
            
        winner_mse = "Nessuno"
        if results_mse:
            winner_mse = min(results_mse, key=results_mse.get)
            print(f"      => Vincitore MSE: {winner_mse} (MSE: {results_mse[winner_mse]:.4f})")
        else:
            print("      => Vincitore MSE: Nessuno")
            
        winner_rmse = "Nessuno"
        if results_rmse:
            winner_rmse = min(results_rmse, key=results_rmse.get)
            print(f"      => Vincitore RMSE: {winner_rmse} (RMSE: {results_rmse[winner_rmse]:.4f})")
        else:
            print("      => Vincitore RMSE: Nessuno")
            
        winner_mae = "Nessuno"
        if results_mae:
            winner_mae = min(results_mae, key=results_mae.get)
            print(f"      => Vincitore MAE: {winner_mae} (MAE: {results_mae[winner_mae]:.4f})")
        else:
            print("      => Vincitore MAE: Nessuno")
            
        return (winner_pearson, winner_pearson_sig), (winner_spearman, winner_spearman_sig), (winner_mse, False), (winner_rmse, False), (winner_mae, False)

class Tee:
    def __init__(self, filename):
        self.file = open(filename, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, message):
        self.file.write(message)
        self.stdout.write(message)

    def flush(self):
        self.file.flush()
        self.stdout.flush()

def run_coherence_evaluation():
    log_dir = RESULTS_DIR / "GLOBAL_VALIDATION"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "coherence_evaluation.log"
    sys.stdout = Tee(log_file)

    print("================================================================================")
    print("      VALUTAZIONE DI COERENZA CON METRICHE DI ERRORE E CORRELAZIONE")
    print("================================================================================")
    
    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return
        
    recordings = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(RESULTS_DIR / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS]
    
    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return
        
    print(f"Trovate {len(recordings)} registrazioni:")
    for r in sorted(recordings):
        print(f" - {r}")
    print("================================================================================\n")
    
    global_results = []
    
    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        print(f"\n>>> REGISTRAZIONE: {rec}")
        print("-" * 80)
        
        analysis_res_dir = rec_path / "ANALYSIS_RES"
        inference_dir = rec_path / "INFERENCE"
        
        if not analysis_res_dir.exists():
            print(f" Cartella ANALYSIS_RES non trovata per {rec}. Salto.")
            continue
            
        available_tasks = [t for t in TASK_MAPPING.keys() if (analysis_res_dir / t).is_dir()]
        
        for task in available_tasks:
            print(f"\n  Task: {task.upper()}")
            print("  " + "~" * 40)
            
            task_info = TASK_MAPPING[task]
            task_path = analysis_res_dir / task
            
            #---------------------------------------------------------------------------
            # 1. ATTENTION EVALUATION
            #---------------------------------------------------------------------------
            print("  [1] Confronto BTR / EI vs pm.attention.scaled:")
            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)
            
            w_att_scaled_pearson = w_att_scaled_spearman = w_att_scaled_mse = w_att_scaled_rmse = w_att_scaled_mae = "Nessuno"
            w_att_scaled_pearson_sig = w_att_scaled_spearman_sig = False
            
            if att_file:
                df_att = pd.read_csv(att_file)
                candidates = [('ratio.btr.avg', 'ratio.btr.avg'), ('ratio.ei.avg', 'ratio.ei.avg')]
                
                # Attention Scaled
                if 'pm.attention.scaled' in df_att.columns:
                    print("    * Confronto con pm.attention.scaled:")
                    (w_att_scaled_pearson, w_att_scaled_pearson_sig), (w_att_scaled_spearman, w_att_scaled_spearman_sig), (w_att_scaled_mse, _), (w_att_scaled_rmse, _), (w_att_scaled_mae, _) = evaluate_and_print_comparison(df_att, candidates, 'pm.attention.scaled', 'Att Scaled')
                else:
                    print("      WARNING: pm.attention.scaled non trovato.")
            else:
                print("      WARNING: File attention non trovato.")
                
            #---------------------------------------------------------------------------
            # 2. COGNITIVE LOAD EVALUATION (TLI, Theta vs STEW Inference)
            #---------------------------------------------------------------------------
            print("\n  [2] Confronto TLI / Theta vs Inferenza STEW (TSception):")
            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)
            stew_inf_file = inference_dir / f"inference_results_stew_TSception_{task_info['inf_suffix']}.csv"
            
            w_cl_pearson = w_cl_spearman = w_cl_mse = w_cl_rmse = w_cl_mae = "Nessuno"
            w_cl_pearson_sig = w_cl_spearman_sig = False
            if cl_file and Path(cl_file).exists() and stew_inf_file.exists():
                df_cl = pd.read_csv(cl_file)
                df_stew = pd.read_csv(stew_inf_file)
                df_aligned_stew = align_metrics_with_inference(df_cl, df_stew)
                
                if not df_aligned_stew.empty and 'PREDICTION' in df_aligned_stew.columns:
                    candidates = [('ratio.tli.avg', 'ratio.tli.avg'), ('band.theta.avg', 'band.theta.avg')]
                    (w_cl_pearson, w_cl_pearson_sig), (w_cl_spearman, w_cl_spearman_sig), (w_cl_mse, _), (w_cl_rmse, _), (w_cl_mae, _) = evaluate_and_print_comparison(df_aligned_stew, candidates, 'PREDICTION', 'STEW Pred', is_inference=True)

                else:
                    print("      WARNING: Dati di allineamento STEW vuoti o senza PREDICTION.")
            else:
                print("      WARNING: File cognitive load o inferenza STEW non trovato.")
                
            #---------------------------------------------------------------------------
            # 3. STRESS EVALUATION
            #---------------------------------------------------------------------------
            print("\n  [3] Confronto BetaH / BetaL / Beta vs pm.stress.scaled e Inferenza MSD:")
            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)
            bp_files = glob.glob(str(task_path / "bp" / "*_bp.csv"))
            bp_file = bp_files[0] if bp_files else None
            msd_inf_file = inference_dir / f"inference_results_msd_TSception_{task_info['inf_suffix']}.csv"
            
            w_str_scaled_pearson = w_str_scaled_spearman = w_str_scaled_mse = w_str_scaled_rmse = w_str_scaled_mae = "Nessuno"
            w_str_scaled_pearson_sig = w_str_scaled_spearman_sig = False
            w_msd_pearson = w_msd_spearman = w_msd_mse = w_msd_rmse = w_msd_mae = "Nessuno"
            w_msd_pearson_sig = w_msd_spearman_sig = False
            
            if str_file and bp_file:
                df_str = pd.read_csv(str_file)
                df_bp = pd.read_csv(bp_file)
                common_cols = [c for c in df_str.columns if c in df_bp.columns]
                df_stress_merged = pd.merge(df_str, df_bp, on=common_cols)
                
                betaH_col = 'band.betaH.avg' if 'band.betaH.avg' in df_stress_merged.columns else ('betaH.avg' if 'betaH.avg' in df_stress_merged.columns else None)
                betaL_col = 'betaL.avg' if 'betaL.avg' in df_stress_merged.columns else ('band.betaL.avg' if 'band.betaL.avg' in df_stress_merged.columns else None)
                beta_col = 'beta.avg' if 'beta.avg' in df_stress_merged.columns else ('band.beta.avg' if 'band.beta.avg' in df_stress_merged.columns else None)
                
                candidates = [('BetaH', betaH_col), ('BetaL', betaL_col), ('Beta', beta_col)]
                candidates = [(label, col) for label, col in candidates if col]
                
                # Stress Scaled
                stress_col = 'pm.stress.scaled'
                if stress_col in df_stress_merged.columns:
                    print("    * Confronto con pm.stress.scaled:")
                    (w_str_scaled_pearson, w_str_scaled_pearson_sig), (w_str_scaled_spearman, w_str_scaled_spearman_sig), (w_str_scaled_mse, _), (w_str_scaled_rmse, _), (w_str_scaled_mae, _) = evaluate_and_print_comparison(df_stress_merged, candidates, stress_col, 'Stress Scaled')
                else:
                    print("      WARNING: pm.stress.scaled non trovato.")
                    
                # MSD Inference
                if msd_inf_file.exists():
                    df_msd = pd.read_csv(msd_inf_file)
                    df_aligned_msd = align_metrics_with_inference(df_stress_merged, df_msd)
                    if not df_aligned_msd.empty and 'PREDICTION' in df_aligned_msd.columns:
                        print("    * Confronto con Inferenza MSD:")
                        (w_msd_pearson, w_msd_pearson_sig), (w_msd_spearman, w_msd_spearman_sig), (w_msd_mse, _), (w_msd_rmse, _), (w_msd_mae, _) = evaluate_and_print_comparison(df_aligned_msd, candidates, 'PREDICTION', 'MSD Pred', is_inference=True)
                    else:
                        print("      WARNING: Dati allineati MSD vuoti.")
                else:
                    print("      WARNING: File msd inference non trovato.")
            else:
                print("      WARNING: File stress o bp non trovato.")
                
            global_results.append({
                'recording': rec,
                'task': task,
                
                'att_scaled_pearson': w_att_scaled_pearson,
                'att_scaled_pearson_sig': w_att_scaled_pearson_sig,
                'att_scaled_spearman': w_att_scaled_spearman,
                'att_scaled_spearman_sig': w_att_scaled_spearman_sig,
                'att_scaled_mse': w_att_scaled_mse,
                'att_scaled_rmse': w_att_scaled_rmse,
                'att_scaled_mae': w_att_scaled_mae,
                
                'cl_pearson': w_cl_pearson,
                'cl_pearson_sig': w_cl_pearson_sig,
                'cl_spearman': w_cl_spearman,
                'cl_spearman_sig': w_cl_spearman_sig,
                'cl_mse': w_cl_mse,
                'cl_rmse': w_cl_rmse,
                'cl_mae': w_cl_mae,
                
                'str_scaled_pearson': w_str_scaled_pearson,
                'str_scaled_pearson_sig': w_str_scaled_pearson_sig,
                'str_scaled_spearman': w_str_scaled_spearman,
                'str_scaled_spearman_sig': w_str_scaled_spearman_sig,
                'str_scaled_mse': w_str_scaled_mse,
                'str_scaled_rmse': w_str_scaled_rmse,
                'str_scaled_mae': w_str_scaled_mae,
                
                'msd_pearson': w_msd_pearson,
                'msd_pearson_sig': w_msd_pearson_sig,
                'msd_spearman': w_msd_spearman,
                'msd_spearman_sig': w_msd_spearman_sig,
                'msd_mse': w_msd_mse,
                'msd_rmse': w_msd_rmse,
                'msd_mae': w_msd_mae,
            })
    print("\n" + "=" * 80)
    print("                  RIASSUNTO GLOBALE DI COERENZA")
    print("=" * 80)
    
    def print_metric_summary(title, prefix):
        is_inf = prefix in ('cl', 'msd')
        pearson_wins_info = {}
        spearman_wins_info = {}
        mse_wins_info = {}
        rmse_wins_info = {}
        mae_wins_info = {}
        
        pearson_sig_count = 0
        pearson_total_wins = 0
        spearman_sig_count = 0
        spearman_total_wins = 0
        mse_total_wins = 0
        rmse_total_wins = 0
        mae_total_wins = 0
        
        for r in global_results:
            w_pearson = r[f"{prefix}_pearson"]
            w_pearson_sig = r[f"{prefix}_pearson_sig"]
            w_spearman = r[f"{prefix}_spearman"]
            w_spearman_sig = r[f"{prefix}_spearman_sig"]
            w_mse = r[f"{prefix}_mse"]
            w_rmse = r[f"{prefix}_rmse"]
            w_mae = r[f"{prefix}_mae"]
            
            info_str = f"{r['recording']} ({r['task'].upper()})"
            
            if w_pearson != 'Nessuno':
                pearson_wins_info.setdefault(w_pearson, []).append(info_str)
                pearson_total_wins += 1
                if w_pearson_sig:
                     pearson_sig_count += 1
                     
            if w_spearman != 'Nessuno':
                spearman_wins_info.setdefault(w_spearman, []).append(info_str)
                spearman_total_wins += 1
                if w_spearman_sig:
                     spearman_sig_count += 1
                     
            if w_mse != 'Nessuno':
                mse_wins_info.setdefault(w_mse, []).append(info_str)
                mse_total_wins += 1

            if w_rmse != 'Nessuno':
                rmse_wins_info.setdefault(w_rmse, []).append(info_str)
                rmse_total_wins += 1

            if not is_inf:
                if w_mae != 'Nessuno':
                    mae_wins_info.setdefault(w_mae, []).append(info_str)
                    mae_total_wins += 1
                
        print(f"\n  {title}:")
        if CALCULATE_CORRELATIONS:
            if is_inf:
                sig_pearson_pct = f"({pearson_sig_count}/{pearson_total_wins} sig. p<0.05)" if pearson_total_wins > 0 else "(0/0 sig. p<0.05)"
                print(f"    * Per PT-BISERIAL {sig_pearson_pct}:")
                if pearson_wins_info:
                    for w, occurrences in pearson_wins_info.items():
                        print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
                else:
                    print("      - Nessun vincitore")
            else:
                sig_pearson_pct = f"({pearson_sig_count}/{pearson_total_wins} sig. p<0.05)" if pearson_total_wins > 0 else "(0/0 sig. p<0.05)"
                print(f"    * Per PEARSON {sig_pearson_pct}:")
                if pearson_wins_info:
                    for w, occurrences in pearson_wins_info.items():
                        print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
                else:
                    print("      - Nessun vincitore")
            
            sig_spearman_pct = f"({spearman_sig_count}/{spearman_total_wins} sig. p<0.05)" if spearman_total_wins > 0 else "(0/0 sig. p<0.05)"
            print(f"    * Per SPEARMAN {sig_spearman_pct}:")
            if spearman_wins_info:
                for w, occurrences in spearman_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")

        if is_inf:
            print("    * Per ROC-AUC:")
            if mse_wins_info:
                for w, occurrences in mse_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")
                
            print("    * Per COHEN'S D:")
            if rmse_wins_info:
                for w, occurrences in rmse_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")
        else:
            print("    * Per MSE:")
            if mse_wins_info:
                for w, occurrences in mse_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")

            print("    * Per RMSE:")
            if rmse_wins_info:
                for w, occurrences in rmse_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")

            print("    * Per MAE:")
            if mae_wins_info:
                for w, occurrences in mae_wins_info.items():
                    print(f"      - {w:15s}: {len(occurrences):2d} volte | Registrazioni: {', '.join(occurrences)}")
            else:
                print("      - Nessun vincitore")

    print_metric_summary("[1] ATTENTION COHERENCE (BTR vs EI con pm.attention.scaled)", 'att_scaled')
    print_metric_summary("[2] COGNITIVE LOAD COHERENCE (TLI vs Theta con Inferenza STEW)", 'cl')
    print_metric_summary("[3] STRESS COHERENCE (BetaH vs BetaL vs Beta con pm.stress.scaled)", 'str_scaled')
    print_metric_summary("[4] STRESS COHERENCE (BetaH vs BetaL vs Beta con Inferenza MSD)", 'msd')
    
    #---------------------------------------------------------------------------
    # RIASSUNTO PER SOGGETTO (MEDIA TRA TUTTI I COMPITI)
    #---------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("             RIASSUNTO PER SOGGETTO (MEDIA TRA TUTTI I COMPITI)")
    print("=" * 80)
    
    rec_groups = {}
    for r in global_results:
        rec = r['recording']
        rec_groups.setdefault(rec, []).append(r)
        
    for rec in sorted(rec_groups.keys()):
        print(f"\n  SOGGETTO: {rec}")
        print("  " + "-" * 40)
        
        results_list = rec_groups[rec]
        n_tasks = len(results_list)
        print(f"    (Media calcolata su {n_tasks} task disponibili)")
        
        def print_subject_consensus(label, prefix):
            is_inf = prefix in ('cl', 'msd')
            pearson_votes = [r[f"{prefix}_pearson"] for r in results_list if r[f"{prefix}_pearson"] != 'Nessuno']
            pearson_sig_votes = [r[f"{prefix}_pearson_sig"] for r in results_list if r[f"{prefix}_pearson"] != 'Nessuno']
            
            spearman_votes = [r[f"{prefix}_spearman"] for r in results_list if r[f"{prefix}_spearman"] != 'Nessuno']
            spearman_sig_votes = [r[f"{prefix}_spearman_sig"] for r in results_list if r[f"{prefix}_spearman"] != 'Nessuno']
            
            mse_votes = [r[f"{prefix}_mse"] for r in results_list if r[f"{prefix}_mse"] != 'Nessuno']
            rmse_votes = [r[f"{prefix}_rmse"] for r in results_list if r[f"{prefix}_rmse"] != 'Nessuno']
            if not is_inf:
                mae_votes = [r[f"{prefix}_mae"] for r in results_list if r[f"{prefix}_mae"] != 'Nessuno']
            
            def get_winner_from_votes(votes, sig_votes=None, sig_label=None):
                if not votes:
                    return "Nessuno"
                counts = {v: votes.count(v) for v in set(votes)}
                max_count = max(counts.values())
                winners = [v for v, count in counts.items() if count == max_count]
                
                sig_str = ""
                if sig_votes is not None and sig_label is not None:
                    sig_count = sum(1 for sig in sig_votes if sig)
                    total_votes = len(votes)
                    sig_str = f" ({sig_count}/{total_votes} {sig_label})"
                
                if len(winners) == 1:
                    return f"{winners[0]} ({max_count}/{n_tasks} task){sig_str}"
                else:
                    return f"Pareggio: {', '.join(winners)} ({max_count}/{n_tasks} task){sig_str}"
            
            print(f"    * {label}:")
            if CALCULATE_CORRELATIONS:
                if is_inf:
                    print(f"      - PT-BISERIAL: {get_winner_from_votes(pearson_votes, pearson_sig_votes, 'sig. p<0.05')}")
                    print(f"      - SPEARMAN:    {get_winner_from_votes(spearman_votes, spearman_sig_votes, 'sig. p<0.05')}")
                else:
                    print(f"      - PEARSON:  {get_winner_from_votes(pearson_votes, pearson_sig_votes, 'sig. p<0.05')}")
                    print(f"      - SPEARMAN: {get_winner_from_votes(spearman_votes, spearman_sig_votes, 'sig. p<0.05')}")
            
            if is_inf:
                print(f"      - ROC-AUC:     {get_winner_from_votes(mse_votes)}")
                print(f"      - COHEN'S D:   {get_winner_from_votes(rmse_votes)}")
            else:
                print(f"      - MSE:      {get_winner_from_votes(mse_votes)}")
                print(f"      - RMSE:     {get_winner_from_votes(rmse_votes)}")
                print(f"      - MAE:      {get_winner_from_votes(mae_votes)}")
            
        print_subject_consensus("Attention (BTR vs EI vs pm.attention.scaled)", 'att_scaled')
        print_subject_consensus("Cognitive Load (TLI vs Theta con Inferenza STEW)", 'cl')
        print_subject_consensus("Stress (BetaH vs BetaL vs Beta con pm.stress.scaled)", 'str_scaled')
        print_subject_consensus("Stress (BetaH vs BetaL vs Beta con Inferenza MSD)", 'msd')
        
    #---------------------------------------------------------------------------
    # CONSENSO GENERALE / GLOBALE (TUTTI I SOGGETTI E COMPITI ACCUMULATI)
    #---------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("      CONSENSO GENERALE / GLOBALE (TUTTI I SOGGETTI E COMPITI ACCUMULATI)")
    print("=" * 80)
    
    n_total_runs = len(global_results)
    print(f"  (Consenso calcolato su un totale di {n_total_runs} combinazioni soggetto-task)")
    
    def print_global_consensus(label, prefix):
        is_inf = prefix in ('cl', 'msd')
        pearson_votes = [r[f"{prefix}_pearson"] for r in global_results if r[f"{prefix}_pearson"] != 'Nessuno']
        pearson_sig_votes = [r[f"{prefix}_pearson_sig"] for r in global_results if r[f"{prefix}_pearson"] != 'Nessuno']
        
        spearman_votes = [r[f"{prefix}_spearman"] for r in global_results if r[f"{prefix}_spearman"] != 'Nessuno']
        spearman_sig_votes = [r[f"{prefix}_spearman_sig"] for r in global_results if r[f"{prefix}_spearman"] != 'Nessuno']
        
        mse_votes = [r[f"{prefix}_mse"] for r in global_results if r[f"{prefix}_mse"] != 'Nessuno']
        rmse_votes = [r[f"{prefix}_rmse"] for r in global_results if r[f"{prefix}_rmse"] != 'Nessuno']
        if not is_inf:
            mae_votes = [r[f"{prefix}_mae"] for r in global_results if r[f"{prefix}_mae"] != 'Nessuno']
        
        def get_winner_from_votes(votes, sig_votes=None, sig_label=None):
            if not votes:
                return "Nessuno"
            counts = {v: votes.count(v) for v in set(votes)}
            max_count = max(counts.values())
            winners = [v for v, count in counts.items() if count == max_count]
            
            sig_str = ""
            if sig_votes is not None and sig_label is not None:
                sig_count = sum(1 for sig in sig_votes if sig)
                total_votes = len(votes)
                sig_str = f" ({sig_count}/{total_votes} {sig_label})"
            
            if len(winners) == 1:
                return f"{winners[0]} ({max_count}/{n_total_runs} combinazioni){sig_str}"
            else:
                return f"Pareggio: {', '.join(winners)} ({max_count}/{n_total_runs} combinazioni){sig_str}"
        
        print(f"\n    * {label}:")
        if CALCULATE_CORRELATIONS:
            if is_inf:
                print(f"      - PT-BISERIAL: {get_winner_from_votes(pearson_votes, pearson_sig_votes, 'sig. p<0.05')}")
                print(f"      - SPEARMAN:    {get_winner_from_votes(spearman_votes, spearman_sig_votes, 'sig. p<0.05')}")
            else:
                print(f"      - PEARSON:  {get_winner_from_votes(pearson_votes, pearson_sig_votes, 'sig. p<0.05')}")
                print(f"      - SPEARMAN: {get_winner_from_votes(spearman_votes, spearman_sig_votes, 'sig. p<0.05')}")
        
        if is_inf:
            print(f"      - ROC-AUC:     {get_winner_from_votes(mse_votes)}")
            print(f"      - COHEN'S D:   {get_winner_from_votes(rmse_votes)}")
        else:
            print(f"      - MSE:      {get_winner_from_votes(mse_votes)}")
            print(f"      - RMSE:     {get_winner_from_votes(rmse_votes)}")
            print(f"      - MAE:      {get_winner_from_votes(mae_votes)}")
        
    print_global_consensus("Attention (BTR vs EI vs pm.attention.scaled)", 'att_scaled')
    print_global_consensus("Cognitive Load (TLI vs Theta con Inferenza STEW)", 'cl')
    print_global_consensus("Stress (BetaH vs BetaL vs Beta con pm.stress.scaled)", 'str_scaled')
    print_global_consensus("Stress (BetaH vs BetaL vs Beta con Inferenza MSD)", 'msd')

    print("\n" + "=" * 80)
    print(" Elaborazione completata.")
    
    sys.stdout.file.close()
    sys.stdout = sys.stdout.stdout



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
        self.trend_pm_vars = {}
        self.prob_class_1_vars = {}
        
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
                        elif col_str.startswith('pm.') and col_str.endswith('.scaled'):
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
        
        trend_methods = ["Originale", "Regressione"]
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

        trend_pm_var = tk.BooleanVar(value=False)
        self.trend_pm_vars[task] = trend_pm_var
        tk.Checkbutton(ctrl_frame, text="Trend per PM", variable=trend_pm_var, font=("Arial", 9),
                       command=lambda t=task: self._on_trend_pm_changed(t)).pack(side='left', padx=(10, 5))

        prob_class_1_var = tk.BooleanVar(value=False)
        self.prob_class_1_vars[task] = prob_class_1_var
        tk.Checkbutton(ctrl_frame, text="Predizioni come PROB_CLASS_1", variable=prob_class_1_var, font=("Arial", 9),
                       command=lambda t=task: self._on_prob_class_1_changed(t)).pack(side='left', padx=(10, 5))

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

    def _on_trend_pm_changed(self, task):
        new_val = self.trend_pm_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_pm_vars:
                self.trend_pm_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_prob_class_1_changed(self, task):
        new_val = self.prob_class_1_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.prob_class_1_vars:
                self.prob_class_1_vars[t].set(new_val)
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
                trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                self.cursors_map[task] = self.plotter.plot_curve_comparison(
                    eeg_norm_global_files=eeg_files,
                    network_path=network_paths,
                    selected_series=selection,
                    embedded_ax=ax,
                    embedded_fig=fig,
                    trend_method=trend_meth,
                    show_original_bg=show_bg,
                    ssa_components=ssa_comps,
                    show_baseline=show_bl,
                    trend_pm=trend_pm_val,
                    prob_class_1=prob_class_1_val
                )
            except Exception as e:
                print(f"[UI] Errore nel plot: {e}")
                
        canvas.draw()
        self._update_metrics(task, selection, task_data_info)

    def _update_metrics(self, task, selection, task_data_info):
        if not task_data_info: return
        _, eeg_files, network_paths = task_data_info
        
        trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
        trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
        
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
                        if not sub_df.empty and trend_meth != "Originale" and (trend_pm_val or not is_scaled):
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
def main():
    parser = argparse.ArgumentParser(description="Analisi statistica singolo soggetto")
    parser.add_argument(
        "--mode", default=None,
        choices=["1","2"],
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
            print("  1 -- Visualizza curve di confronto")
            print("  2 -- Valutazione di coerenza con metriche di errore e correlazione")
            print("  0 -- Esci\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive: break
            scelta = input("Scegli operazione [default 1]: ").strip().lower() or "1"

        scelta = mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Uscita..."); break

        if scelta not in ('1', '2'):
            print("Scelta non valida."); continue

        if scelta == '1':
            base_dir = args.base_dir
            if not base_dir:
                print("\n[OPZIONE 1] Seleziona la cartella di una sessione in RECORDS (es. RECORDS/Subject1)...")
                base_dir = _select_folder("Seleziona cartella sessione (RECORDS)")
            
            if not base_dir:
                print("Selezione annullata, ritorno al menu."); continue

            if args.non_interactive:
                print("  [SKIP] Opzione 1 non supportata in --non-interactive")
            else:
                run_plot_curve_comparison(base_dir)
        elif scelta == '2':
            run_coherence_evaluation()

        if args.non_interactive:
            break

    print("\nFatto.")


if __name__ == "__main__":
    main()
