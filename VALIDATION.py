"""
VALIDATION.py
=======================
Analisi statistica e validazione per singolo soggetto.

Operazioni disponibili (menu interattivo):
  1 -- Visualizza curve di confronto (App interattiva Tkinter per curve EEG, Emotiv PM, predizioni NN e qualità EEG)
  2 -- Valutazione di coerenza per soggetto (score metriche EEG)
  4 -- Aggregazione globale e best-1 finali su tutti i soggetti

Output principali (salvati nella cartella RESULTS/):
  RESULTS/coherence_metric_selection.csv     <- Risultati compatti per soggetto/coppia (opzione 2)
  RESULTS/coherence_evaluation_results.csv   <- Risultati estesi della valutazione di coerenza (opzione 2)
  RESULTS/coherence_global_metric_ranking.csv <- Selezione globale Spearman finale con MAE/RMSE di controllo (opzione 4)
  RESULTS/coherence_global_best_metric_by_target_*.csv <- Best-1 globali per Spearman/RMSE/MAE/combined/RMSE+MAE
  RESULTS/{REC}/coherence_top3_metric_by_subject_target_*.csv <- Top-3 locali per registrazione/target e criterio

Metodi:
  Valutazione di coerenza (opzione 2) -> Calcola Spearman sulle serie originali
                                         e MAE/RMSE sulle differenze prime tra metriche EEG e target PM/TSception.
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
    'baseline':        'BL Closed',
    'baseline_closed': 'BL Closed',
    'stroop':          'Stroop',
    'sart':            'SART',
    'arithmetic':      'Arithm',
    'nextmind_calibration': 'NextMind Cal',
    'vise_challenge':       'Vise',
}

ALL_TASKS_ORDERED = [f'baseline', 'arithmetic', 'sart', 'stroop', 'nextmind_calibration', 'vise_challenge']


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
    - baseline closed: seleziona baseline/baseline_closed
    Ritorna la lista dei task ordinata per i plot.
    """
    candidate_bls = ['baseline', 'baseline_closed']
    found_bls = [bl for bl in candidate_bls if _find(search_root, f'{bl}_bp.csv')]

    if not found_bls:
        raise ValueError("Nessuna baseline trovata nei risultati.")

    selected_bl = found_bls[0]
    return [selected_bl, 'arithmetic', 'sart', 'stroop']


def _find(folder, filename):
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    parent = 'FULL_RECORD'
    full_filename = filename.replace(f"_{task}_", "_full_record_")
    if 'RECORDS' in base_dir:
        results_dir = base_dir.replace('RECORDS', 'RESULTS', 1)
        path_res = os.path.join(results_dir, parent, subfolder, full_filename)
        if os.path.isfile(path_res):
            return path_res
    path = os.path.join(base_dir, parent, subfolder, full_filename)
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
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_dir, parent)
    if not os.path.isdir(inf_dir):
        return None
    ds_token   = _normalize_token(dataset_key)
    matches = [
        fp for glob_file in [glob.glob(os.path.join(inf_dir, '*.csv'))] for fp in glob_file
        if ds_token in [t for t in re.split(r'[^a-z0-9]+', os.path.splitext(os.path.basename(fp))[0].lower()) if t]
    ]
    return max(matches, key=os.path.getmtime) if matches else None


def _find_task_norm_files(base_dir, task):
    results_dir = _resolve_results_root_dir(base_dir)
    if not results_dir:
        return []
    parent = 'FULL_RECORD'
    pattern = os.path.join(results_dir, parent, '**', '*_norm.csv')
    matches = [p for p in glob.glob(pattern, recursive=True)
               if not p.lower().endswith('_norm_global.csv')]
    return sorted(matches)


def _collect_task_plot_payloads(base_dir):
    results_session = _resolve_results_root_dir(base_dir)
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_session, parent) if results_session else None
    task_payloads = []

    tasks_ordered = ALL_TASKS_ORDERED

    for task in tasks_ordered:
        eeg_files = _find_task_norm_files(results_session, task)
        if not eeg_files:
            print(f"  [SKIP] {task}: nessun file _norm trovato")
            continue
        network_paths = {}
        if inf_dir and os.path.isdir(inf_dir):
            for ds in ('sam40', 'stew', 'msd'):
                candidates = [
                    fp for fp in glob.glob(os.path.join(inf_dir, "*.csv"))
                    if ds in os.path.basename(fp).lower()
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

# Configurazione percorsi
BASE_DIR = Path(r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
import modules.CONSTANTS as cst
RESULTS_DIR = BASE_DIR / "RESULTS"

# Registrazioni da ignorare (es. ["Sub20__030030_26mag12"])
IGNORE_RECORDINGS = []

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

def _align_metrics(df_metrics, df_inference):
    if df_metrics.empty or df_inference.empty:
        return pd.DataFrame()
        
    df_inf_sorted = df_inference.sort_values('timestamp_rel')
    
    if 'start' in df_inf_sorted.columns and 'end' in df_inf_sorted.columns:
        durations = df_inf_sorted['end'] - df_inf_sorted['start']
    else:
        durations = 4.0
        
    target_col = 'PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in df_inference.columns else ('PROB_CLASS_1' if 'PROB_CLASS_1' in df_inference.columns else 'PREDICTION')
    
    aligned_values = []
    for _, row in df_metrics.iterrows():
        t = row['start_timestamp_rel']
        match = df_inf_sorted[(df_inf_sorted['timestamp_rel'] <= t + 0.01) & 
                              (t < df_inf_sorted['timestamp_rel'] + durations - 0.01)]
        
        if not match.empty:
            aligned_values.append(match.iloc[0][target_col])
        else:
            closest_idx = (df_inf_sorted['timestamp_rel'] - t).abs().idxmin()
            aligned_values.append(df_inf_sorted.loc[closest_idx, target_col])
            
    df_aligned = df_metrics.copy()
    df_aligned['PREDICTION'] = aligned_values
    df_aligned[target_col] = aligned_values
    return df_aligned

def _clean_numeric_series(x):
    """Converte una serie in array float e rimuove NaN/inf."""
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]


def _clean_numeric_pair(x, y):
    """Allinea due serie mantenendo solo le posizioni valide in entrambe."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _safe_adf(series, alpha=0.05):
    """ADF robusto: ritorna stat, p-value e flag stazionarietà."""
    from statsmodels.tsa.stattools import adfuller

    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan, np.nan, False
    try:
        stat, pvalue, *_ = adfuller(s, autolag="AIC")
        return float(stat), float(pvalue), bool(pvalue < alpha)
    except Exception:
        return np.nan, np.nan, False


def _safe_ljungbox(series, lag=None, alpha=0.05):
    """Ljung-Box robusto su un singolo lag."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan, np.nan, np.nan, False
    if lag is None:
        # Per serie ~300: lag 10 è una diagnostica semplice e leggibile.
        lag = min(10, max(1, len(s) // 5))
    try:
        lb = acorr_ljungbox(s, lags=[lag], return_df=True)
        stat = float(lb.iloc[0]["lb_stat"])
        pvalue = float(lb.iloc[0]["lb_pvalue"])
        return stat, pvalue, lag, bool(pvalue < alpha)
    except Exception:
        return np.nan, np.nan, lag, False


def _lag1_autocorr(series):
    s = _clean_numeric_series(series)
    if len(s) < 3 or np.nanstd(s) == 0:
        return np.nan
    return float(np.corrcoef(s[:-1], s[1:])[0, 1])


def _first_zero_acf_lag(series, max_lag=50):
    """Lag indicativo a cui l'ACF diventa <= 0. Serve solo come diagnostica pratica."""
    from statsmodels.tsa.stattools import acf

    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan
    nlags = min(max_lag, len(s) // 2 - 1)
    if nlags < 1:
        return np.nan
    try:
        vals = acf(s, nlags=nlags, fft=True)
        for k in range(1, len(vals)):
            if vals[k] <= 0:
                return int(k)
        return np.nan
    except Exception:
        return np.nan


def _diagnose_single_series(series, alpha=0.05):
    """Diagnostica usata dall'opzione 3."""
    from scipy.signal import detrend

    s = _clean_numeric_series(series)
    adf_stat_raw, adf_p_raw, stationary_raw = _safe_adf(s, alpha=alpha)
    lb_stat_raw, lb_p_raw, lb_lag, autocorr_raw = _safe_ljungbox(s, alpha=alpha)

    if len(s) >= 20 and np.nanstd(s) > 0:
        s_det = detrend(s, type="linear")
        s_diff = np.diff(s)
    else:
        s_det = s
        s_diff = s

    adf_stat_det, adf_p_det, stationary_det = _safe_adf(s_det, alpha=alpha)
    adf_stat_diff, adf_p_diff, stationary_diff = _safe_adf(s_diff, alpha=alpha)

    if stationary_raw:
        suggested = "raw"
        s_after = s
    elif stationary_det:
        suggested = "linear_detrend"
        s_after = s_det
    else:
        suggested = "first_difference"
        s_after = s_diff

    adf_stat_after, adf_p_after, stationary_after = _safe_adf(s_after, alpha=alpha)
    lb_stat_after, lb_p_after, lb_lag_after, autocorr_after = _safe_ljungbox(s_after, alpha=alpha)

    return {
        "N": len(s),
        "ADF_stat_raw": adf_stat_raw,
        "ADF_pvalue_raw": adf_p_raw,
        "ADF_Stationary_raw": "Yes" if stationary_raw else "No",
        "LjungBox_stat_raw": lb_stat_raw,
        "LjungBox_pvalue_raw": lb_p_raw,
        "LjungBox_lag_raw": lb_lag,
        "Autocorrelation_raw": "Yes" if autocorr_raw else "No",
        "lag1_autocorr_raw": _lag1_autocorr(s),
        "first_zero_acf_lag_raw": _first_zero_acf_lag(s),
        "ADF_pvalue_after_linear_detrend": adf_p_det,
        "ADF_pvalue_after_first_difference": adf_p_diff,
        "Suggested_Transform": suggested,
        "ADF_stat_after_transform": adf_stat_after,
        "ADF_pvalue_after_transform": adf_p_after,
        "ADF_Stationary_after_transform": "Yes" if stationary_after else "No",
        "LjungBox_stat_after_transform": lb_stat_after,
        "LjungBox_pvalue_after_transform": lb_p_after,
        "LjungBox_lag_after_transform": lb_lag_after,
        "Autocorrelation_after_transform": "Yes" if autocorr_after else "No",
        "lag1_autocorr_after_transform": _lag1_autocorr(s_after),
        "first_zero_acf_lag_after_transform": _first_zero_acf_lag(s_after),
    }


def _prepare_stationary_pair(x, y, alpha=0.05):
    """
    Pipeline per l'opzione 2.
    Se entrambe sono stazionarie: usa raw.
    Altrimenti prova detrend lineare su entrambe.
    Se non basta: usa differenze prime su entrambe.
    """
    from scipy.signal import detrend

    x, y = _clean_numeric_pair(x, y)
    if len(x) < 3:
        return x, y, "insufficient_data", {
            "ADF_x_raw": np.nan, "ADF_y_raw": np.nan,
            "ADF_x_after": np.nan, "ADF_y_after": np.nan,
            "stationary_raw_both": False, "stationary_after_both": False,
        }

    _, px_raw, sx_raw = _safe_adf(x, alpha=alpha)
    _, py_raw, sy_raw = _safe_adf(y, alpha=alpha)
    if sx_raw and sy_raw:
        return x, y, "raw", {
            "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
            "ADF_x_after": px_raw, "ADF_y_after": py_raw,
            "stationary_raw_both": True, "stationary_after_both": True,
        }

    x_det = detrend(x, type="linear")
    y_det = detrend(y, type="linear")
    _, px_det, sx_det = _safe_adf(x_det, alpha=alpha)
    _, py_det, sy_det = _safe_adf(y_det, alpha=alpha)
    if sx_det and sy_det:
        return x_det, y_det, "linear_detrend", {
            "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
            "ADF_x_after": px_det, "ADF_y_after": py_det,
            "stationary_raw_both": False, "stationary_after_both": True,
        }

    x_diff = np.diff(x)
    y_diff = np.diff(y)
    _, px_diff, sx_diff = _safe_adf(x_diff, alpha=alpha)
    _, py_diff, sy_diff = _safe_adf(y_diff, alpha=alpha)
    return x_diff, y_diff, "first_difference", {
        "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
        "ADF_x_after": px_diff, "ADF_y_after": py_diff,
        "stationary_raw_both": False, "stationary_after_both": bool(sx_diff and sy_diff),
    }


def _spearman_circular_shift_pvalue(x, y, min_shift=1):
    """P-value empirico Spearman con circular shift della seconda serie."""
    from scipy.stats import spearmanr

    x, y = _clean_numeric_pair(x, y)
    n = len(x)
    if n < 4 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, 0

    rho_obs, _ = spearmanr(x, y)
    if not np.isfinite(rho_obs):
        return rho_obs, np.nan, 0

    shifts = np.arange(min_shift, n - min_shift + 1)
    if len(shifts) == 0:
        return rho_obs, np.nan, 0

    null_rhos = []
    for shift in shifts:
        rho_surr, _ = spearmanr(x, np.roll(y, int(shift)))
        if np.isfinite(rho_surr):
            null_rhos.append(rho_surr)

    null_rhos = np.asarray(null_rhos, dtype=float)
    if len(null_rhos) == 0:
        return rho_obs, np.nan, 0

    # +1 correction: evita p=0 con numero finito di surrogate.
    pvalue = (np.sum(np.abs(null_rhos) >= abs(rho_obs)) + 1) / (len(null_rhos) + 1)
    return float(rho_obs), float(pvalue), int(len(null_rhos))


def _spearman_neff_pvalue(x, y):
    """P-value secondario con N_eff lag-1 sui ranghi."""
    from scipy.stats import spearmanr, rankdata, t

    x, y = _clean_numeric_pair(x, y)
    n = len(x)
    if n < 4 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, np.nan

    rho, _ = spearmanr(x, y)
    if not np.isfinite(rho) or abs(rho) >= 1:
        return rho, np.nan, np.nan

    rx = rankdata(x)
    ry = rankdata(y)
    r1x = _lag1_autocorr(rx)
    r1y = _lag1_autocorr(ry)
    if not np.isfinite(r1x) or not np.isfinite(r1y):
        return rho, np.nan, np.nan

    denom = 1 + r1x * r1y
    if denom <= 0:
        return rho, np.nan, np.nan

    neff = n * (1 - r1x * r1y) / denom
    neff = float(min(n, max(3, neff)))
    t_stat = rho * np.sqrt((neff - 2) / max(1e-12, 1 - rho**2))
    pvalue = 2 * t.sf(abs(t_stat), df=neff - 2)
    return float(rho), float(pvalue), neff


def _zscore_series(x):
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x, dtype=float)
    return (x - mu) / sd


def _minmax01(x):
    x = np.asarray(x, dtype=float)
    mn = np.nanmin(x)
    mx = np.nanmax(x)
    if not np.isfinite(mx - mn) or (mx - mn) == 0:
        return np.zeros_like(x, dtype=float)
    return (x - mn) / (mx - mn)


def _mae_rmse_minmax(x, y):
    """Distanze sui profili normalizzati 0-1. Utili per 'vicinanza' visiva/amplitudine."""
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.nan, np.nan
    xn = _minmax01(x)
    yn = _minmax01(y)
    err = xn - yn
    return float(np.nanmean(np.abs(err))), float(np.sqrt(np.nanmean(err ** 2)))


def _first_difference_pair(x, y):
    """Allinea due serie e ritorna le derivate prime discrete."""
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.diff(x), np.diff(y)


def _dtw_similarity(x, y):
    """
    Similarità di forma basata su DTW.
    Usa z-score per confrontare la forma più che il livello assoluto.
    Ritorna distanza media e similarità in [0, 1]-circa: 1/(1+distanza_media).
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.nan, np.nan
    xz = _zscore_series(x)
    yz = _zscore_series(y)
    try:
        dist, _ = fastdtw(xz, yz, dist=lambda a, b: abs(a - b))
        dist_per_sample = float(dist) / max(1, len(xz))
        sim = 1.0 / (1.0 + dist_per_sample)
        return dist_per_sample, float(sim)
    except Exception:
        return np.nan, np.nan


def _lagged_spearman_summary(x, y, max_lag=5, prefer_positive=True):
    """
    Cerca il lag con associazione monotona più alta entro +/- max_lag finestre.
    Convenzione: lag > 0 significa x[t] confrontato con y[t+lag].
    Se prefer_positive=True privilegia andamento nello stesso verso; altrimenti usa abs(rho).
    """
    from scipy.stats import spearmanr

    x, y = _clean_numeric_pair(x, y)
    n = len(x)
    if n < 6 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, np.nan

    best_lag = 0
    best_rho = np.nan
    best_score = -np.inf

    for lag in range(-int(max_lag), int(max_lag) + 1):
        if lag < 0:
            xs = x[-lag:]
            ys = y[:n + lag]
        elif lag > 0:
            xs = x[:n - lag]
            ys = y[lag:]
        else:
            xs = x
            ys = y

        if len(xs) < 4 or np.nanstd(xs) == 0 or np.nanstd(ys) == 0:
            continue
        rho, _ = spearmanr(xs, ys)
        if not np.isfinite(rho):
            continue
        score = rho if prefer_positive else abs(rho)
        if score > best_score:
            best_score = score
            best_rho = float(rho)
            best_lag = int(lag)

    return float(best_rho), int(best_lag), float(best_score)


def _assign_final_rank(df, group_cols, sort_cols, ascending, output_col):
    """Assegna rank finali stabili dopo sort con tie-break espliciti."""
    if df is None or df.empty:
        return df

    df = df.copy()
    for col in sort_cols:
        if col not in df.columns:
            df[col] = np.nan

    orig_col = f'_orig_order_for_{output_col}'
    df[orig_col] = np.arange(len(df))
    sort_by = list(group_cols) + list(sort_cols)
    sort_ascending = [True] * len(group_cols) + list(ascending)
    df_sorted = df.sort_values(sort_by, ascending=sort_ascending, kind='mergesort')

    if group_cols:
        df_sorted[output_col] = df_sorted.groupby(group_cols).cumcount() + 1
    else:
        df_sorted[output_col] = np.arange(len(df_sorted)) + 1

    rank_map = df_sorted.set_index(orig_col)[output_col]
    df[output_col] = df[orig_col].map(rank_map).astype(int)
    df.drop(columns=[orig_col], inplace=True)
    return df



def _add_ranking_columns(df_res):
    """
    Ranking locale per ogni Subject x Target.

    Criterio finale coerente con l'ultima scelta metodologica:
    - Spearman sulle serie originali è il criterio primario;
    - se le serie originali sono autocorrelate, il p-value raccomandato usa circular shift;
    - MAE/RMSE sulle derivate prime sono riportati solo come controllo secondario.

    La migliore metrica locale è evidenziata con Best_Selected.
    """
    if df_res is None or df_res.empty:
        return df_res

    df = df_res.copy()
    numeric_cols = [
        'Spearman_rho', 'Spearman_pvalue_RECOMMENDED',
        'Spearman_pvalue_circular_shift_RECOMMENDED',
        'Spearman_pvalue_RECOMMENDED_FDR_BH',
        'MAE_first_diff_minmax', 'RMSE_first_diff_minmax'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Per "andamento vicino" nello stesso verso: rho negativa non viene premiata.
    # Se vuoi accettare anche relazioni inverse, sostituisci .clip(lower=0) con .abs().
    if 'Spearman_rho' in df.columns:
        df['Spearman_primary_score'] = df['Spearman_rho'].clip(lower=0)
    else:
        df['Spearman_primary_score'] = np.nan

    group_cols = [c for c in ['Subject', 'pm/tsc'] if c in df.columns]
    if not group_cols:
        group_cols = []

    if group_cols:
        df['Rank_Spearman'] = df.groupby(group_cols)['Spearman_primary_score'].rank(
            ascending=False, method='min', na_option='bottom'
        )
        if 'RMSE_first_diff_minmax' in df.columns:
            df['Rank_RMSE_secondary'] = df.groupby(group_cols)['RMSE_first_diff_minmax'].rank(
                ascending=True, method='min', na_option='bottom'
            )
        if 'MAE_first_diff_minmax' in df.columns:
            df['Rank_MAE_secondary'] = df.groupby(group_cols)['MAE_first_diff_minmax'].rank(
                ascending=True, method='min', na_option='bottom'
            )
    else:
        df['Rank_Spearman'] = df['Spearman_primary_score'].rank(ascending=False, method='min', na_option='bottom')
        if 'RMSE_first_diff_minmax' in df.columns:
            df['Rank_RMSE_secondary'] = df['RMSE_first_diff_minmax'].rank(
                ascending=True, method='min', na_option='bottom'
            )
        if 'MAE_first_diff_minmax' in df.columns:
            df['Rank_MAE_secondary'] = df['MAE_first_diff_minmax'].rank(
                ascending=True, method='min', na_option='bottom'
            )

    required_combined_cols = ['Rank_Spearman', 'Rank_RMSE_secondary', 'Rank_MAE_secondary']
    if all(col in df.columns for col in required_combined_cols):
        df['Rank_Combined_all3_score'] = df[required_combined_cols].mean(axis=1)
    else:
        df['Rank_Combined_all3_score'] = np.nan

    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_Spearman', 'Spearman_primary_score', 'RMSE_first_diff_minmax', 'MAE_first_diff_minmax'],
        [True, False, True, True],
        'Final_Rank_Spearman',
    )
    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_RMSE_secondary', 'RMSE_first_diff_minmax', 'Spearman_primary_score', 'MAE_first_diff_minmax'],
        [True, True, False, True],
        'Final_Rank_RMSE',
    )
    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_MAE_secondary', 'MAE_first_diff_minmax', 'Spearman_primary_score', 'RMSE_first_diff_minmax'],
        [True, True, False, True],
        'Final_Rank_MAE',
    )
    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_Combined_all3_score', 'Rank_Spearman', 'Rank_RMSE_secondary', 'Rank_MAE_secondary'],
        [True, True, True, True],
        'Final_Rank_Combined',
    )

    df['Best_Selected'] = df['Final_Rank_Spearman'] == 1
    df['Best_RMSE_Selected'] = df['Final_Rank_RMSE'] == 1
    df['Best_MAE_Selected'] = df['Final_Rank_MAE'] == 1
    df['Best_Combined_Selected'] = df['Final_Rank_Combined'] == 1

    if 'Spearman_pvalue_RECOMMENDED_FDR_BH' in df.columns:
        df['Spearman_significant_FDR_0_05'] = pd.to_numeric(
            df['Spearman_pvalue_RECOMMENDED_FDR_BH'], errors='coerce'
        ) < 0.05
    elif 'Spearman_pvalue_RECOMMENDED' in df.columns:
        df['Spearman_significant_uncorrected_0_05'] = pd.to_numeric(
            df['Spearman_pvalue_RECOMMENDED'], errors='coerce'
        ) < 0.05

    df['Selection_Method'] = 'spearman_original_primary_first_difference_error_secondary_control'
    return df


def _build_selection_ready_dataframe(df_res):
    """
    CSV compatto per la selezione delle metriche.

    Una riga = Subject x Target x EEG_Metric.
    La selezione locale usa Spearman sulla serie originale come criterio primario.
    MAE/RMSE sulle derivate prime vengono mantenuti solo come controlli secondari.
    """
    if df_res is None or df_res.empty:
        return df_res

    df = df_res.copy()

    rename_map = {
        'band/ratio': 'EEG_Metric',
        'pm/tsc': 'Target',
        'Spearman_pvalue_RECOMMENDED': 'Spearman_p_recommended',
        'Spearman_pvalue_RECOMMENDED_FDR_BH': 'Spearman_p_FDR',
    }
    df = df.rename(columns=rename_map)

    compact_cols = [
        'Subject',
        'Target',
        'EEG_Metric',
        'Best_Selected',
        'Best_RMSE_Selected',
        'Best_MAE_Selected',
        'Best_Combined_Selected',
        'Final_Rank_Spearman',
        'Final_Rank_RMSE',
        'Final_Rank_MAE',
        'Final_Rank_Combined',
        'Rank_Spearman',
        'Rank_Combined_all3_score',
        'Spearman_rho',
        'Spearman_primary_score',
        'Spearman_p_FDR',
        'Spearman_p_recommended',
        'Spearman_pvalue_method',
        'Series_Autocorrelation_x',
        'Series_Autocorrelation_y',
        'MAE_first_diff_minmax',
        'RMSE_first_diff_minmax',
        'Rank_MAE_secondary',
        'Rank_RMSE_secondary',
        'Transform_Method',
        'Spearman_Input',
        'N_used',
        'Selection_Method',
    ]
    compact_cols = [c for c in compact_cols if c in df.columns]
    df = df[compact_cols].copy()

    sort_cols = [c for c in ['Subject', 'Target', 'Final_Rank_Spearman'] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


LOCAL_SELECTION_METHODS = [
    {
        'key': 'spearman',
        'label': 'Spearman_original_series',
        'rank_col': 'Final_Rank_Spearman',
        'best_col': 'Best_Selected',
    },
    {
        'key': 'rmse',
        'label': 'RMSE_first_diff_minmax',
        'rank_col': 'Final_Rank_RMSE',
        'best_col': 'Best_RMSE_Selected',
    },
    {
        'key': 'mae',
        'label': 'MAE_first_diff_minmax',
        'rank_col': 'Final_Rank_MAE',
        'best_col': 'Best_MAE_Selected',
    },
    {
        'key': 'combined',
        'label': 'Combined_Spearman_RMSE_MAE',
        'rank_col': 'Final_Rank_Combined',
        'best_col': 'Best_Combined_Selected',
    },
]


def _save_local_selection_outputs(df_selection, output_dir):
    """Salva best-1 e top-3 locali per tutti i criteri di selezione."""
    if df_selection is None or df_selection.empty:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    top3_all = []
    for method in LOCAL_SELECTION_METHODS:
        rank_col = method['rank_col']
        best_col = method['best_col']
        if rank_col not in df_selection.columns:
            continue

        rank = pd.to_numeric(df_selection[rank_col], errors='coerce')
        if best_col in df_selection.columns:
            best_mask = df_selection[best_col].astype(bool)
        else:
            best_mask = rank == 1

        df_best = df_selection.loc[best_mask].copy()
        df_best['Selection_Criterion'] = method['label']
        df_best['Criterion_Rank'] = pd.to_numeric(df_best[rank_col], errors='coerce')
        best_csv = output_dir / f"coherence_best_metric_by_subject_target_{method['key']}.csv"
        df_best.to_csv(best_csv, index=False)
        saved.append(best_csv)

        df_top3 = df_selection.loc[rank <= 3].copy()
        df_top3['Selection_Criterion'] = method['label']
        df_top3['Criterion_Rank'] = pd.to_numeric(df_top3[rank_col], errors='coerce')
        df_top3 = df_top3.sort_values(['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'])
        top3_csv = output_dir / f"coherence_top3_metric_by_subject_target_{method['key']}.csv"
        df_top3.to_csv(top3_csv, index=False)
        saved.append(top3_csv)
        top3_all.append(df_top3)

    if top3_all:
        all_csv = output_dir / "coherence_top3_metric_by_subject_target_all_methods.csv"
        pd.concat(top3_all, ignore_index=True).to_csv(all_csv, index=False)
        saved.append(all_csv)

    return saved


def _fisher_z_mean(rhos):
    """Media Fisher-z di coefficienti di correlazione; ritorna rho."""
    vals = pd.to_numeric(pd.Series(rhos), errors='coerce').dropna().astype(float)
    if len(vals) == 0:
        return np.nan
    vals = np.clip(vals, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(vals))))


def _combine_pvalues_fisher(pvalues):
    """Combina p-value indipendenti tra soggetti con il metodo di Fisher."""
    from scipy.stats import combine_pvalues

    vals = pd.to_numeric(pd.Series(pvalues), errors='coerce').dropna().astype(float)
    vals = vals[(vals > 0) & (vals <= 1)]
    if len(vals) == 0:
        return np.nan
    try:
        return float(combine_pvalues(vals, method='fisher').pvalue)
    except Exception:
        return np.nan



def _build_global_subject_aggregate_dataframe(df_selection):
    """
    Aggregazione globale su tutti i soggetti.

    Input atteso: una riga per Subject x Target x EEG_Metric.

    Criterio finale:
    1. ogni soggetto contribuisce una sola volta per Target x EEG_Metric;
    2. Spearman sulle serie originali viene aggregato tra soggetti con Fisher-z;
    3. la migliore metrica viene selezionata SOLO tramite Spearman sulle serie originali;
    4. MAE/RMSE sulle derivate prime vengono aggregati e riportati come controlli secondari;
    5. le colonne SUPPORT/AUDIT non vengono esposte nel CSV finale.
    """
    if df_selection is None or df_selection.empty:
        return df_selection

    df = df_selection.copy()
    required = {'Subject', 'Target', 'EEG_Metric', 'Spearman_rho'}
    if not required.issubset(set(df.columns)):
        missing = sorted(required - set(df.columns))
        print(f"[WARNING] Aggregazione globale saltata. Colonne mancanti: {missing}")
        return pd.DataFrame()

    numeric_cols = [
        'Spearman_rho', 'Spearman_primary_score', 'Spearman_p_FDR', 'Spearman_p_recommended',
        'MAE_first_diff_minmax', 'RMSE_first_diff_minmax',
        'Final_Rank_Spearman', 'Rank_Spearman', 'Rank_MAE_secondary', 'Rank_RMSE_secondary'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'Spearman_primary_score' not in df.columns:
        df['Spearman_primary_score'] = df['Spearman_rho'].clip(lower=0)

    if 'Spearman_p_recommended' not in df.columns and 'Spearman_p_circular' in df.columns:
        df['Spearman_p_recommended'] = pd.to_numeric(df['Spearman_p_circular'], errors='coerce')

    if 'Spearman_p_FDR' in df.columns:
        df['Spearman_significant'] = df['Spearman_p_FDR'] < 0.05
    elif 'Spearman_p_recommended' in df.columns:
        df['Spearman_significant'] = df['Spearman_p_recommended'] < 0.05
    else:
        df['Spearman_significant'] = np.nan

    # Collasso prudenziale a livello soggetto. Nel caso FULL_RECORD dovrebbe essere già 1 riga.
    subject_group = ['Subject', 'Target', 'EEG_Metric']
    agg_spec = {
        'Subject_Spearman_rho': ('Spearman_rho', 'median'),
        'Subject_p_recommended': ('Spearman_p_recommended', 'median') if 'Spearman_p_recommended' in df.columns else ('Spearman_rho', lambda x: np.nan),
        'Subject_p_FDR': ('Spearman_p_FDR', 'median') if 'Spearman_p_FDR' in df.columns else ('Spearman_rho', lambda x: np.nan),
        'Subject_Spearman_Significant': ('Spearman_significant', 'max'),
        'Subject_MAE_first_diff_minmax': ('MAE_first_diff_minmax', 'median') if 'MAE_first_diff_minmax' in df.columns else ('Spearman_rho', lambda x: np.nan),
        'Subject_RMSE_first_diff_minmax': ('RMSE_first_diff_minmax', 'median') if 'RMSE_first_diff_minmax' in df.columns else ('Spearman_rho', lambda x: np.nan),
    }

    subj = df.groupby(subject_group, dropna=False).agg(**agg_spec).reset_index()

    rows = []
    for (target, eeg_metric), g in subj.groupby(['Target', 'EEG_Metric'], dropna=False):
        global_rho = _fisher_z_mean(g['Subject_Spearman_rho'])
        row = {
            'Target': target,
            'EEG_Metric': eeg_metric,
            'Global_Spearman_rho_FisherZ': global_rho,
            'Global_Spearman_for_rank': max(global_rho, 0) if np.isfinite(global_rho) else np.nan,
            'Global_MAE_first_diff_minmax': float(pd.to_numeric(g['Subject_MAE_first_diff_minmax'], errors='coerce').mean()),
            'Global_RMSE_first_diff_minmax': float(pd.to_numeric(g['Subject_RMSE_first_diff_minmax'], errors='coerce').mean()),
            'Spearman_Significant_Subject_Rate': float(pd.to_numeric(g['Subject_Spearman_Significant'], errors='coerce').mean()),
            'Global_p_Fisher_combined': _combine_pvalues_fisher(g['Subject_p_recommended']),
        }
        rows.append(row)

    glob = pd.DataFrame(rows)
    if glob.empty:
        return glob

    # FDR globale sui p-value Spearman combinati, separatamente per target.
    glob['Global_Spearman_p_FDR'] = np.nan
    if 'Global_p_Fisher_combined' in glob.columns:
        for target, idx in glob.groupby('Target').groups.items():
            pvals = pd.to_numeric(glob.loc[idx, 'Global_p_Fisher_combined'], errors='coerce')
            mask = np.isfinite(pvals)
            if mask.sum() > 0:
                _, p_adj, _, _ = multipletests(pvals[mask].astype(float), method='fdr_bh')
                glob.loc[pvals[mask].index, 'Global_Spearman_p_FDR'] = p_adj

    # Ranking finali globali.
    glob['Rank_Global_Spearman'] = glob.groupby('Target')['Global_Spearman_for_rank'].rank(
        ascending=False, method='min', na_option='bottom'
    )
    glob['Rank_Global_MAE_secondary'] = glob.groupby('Target')['Global_MAE_first_diff_minmax'].rank(
        ascending=True, method='min', na_option='bottom'
    )
    glob['Rank_Global_RMSE_secondary'] = glob.groupby('Target')['Global_RMSE_first_diff_minmax'].rank(
        ascending=True, method='min', na_option='bottom'
    )
    glob['Rank_Global_Combined_all3_score'] = glob[
        ['Rank_Global_Spearman', 'Rank_Global_RMSE_secondary', 'Rank_Global_MAE_secondary']
    ].mean(axis=1)
    glob['Rank_Global_RMSE_MAE_score'] = glob[
        ['Rank_Global_RMSE_secondary', 'Rank_Global_MAE_secondary']
    ].mean(axis=1)

    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_Spearman', 'Global_Spearman_for_rank', 'Global_Spearman_p_FDR', 'Global_RMSE_first_diff_minmax', 'Global_MAE_first_diff_minmax'],
        [True, False, True, True, True],
        'Final_Global_Rank',
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_RMSE_secondary', 'Global_RMSE_first_diff_minmax', 'Global_Spearman_for_rank', 'Global_MAE_first_diff_minmax'],
        [True, True, False, True],
        'Final_Global_Rank_RMSE',
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_MAE_secondary', 'Global_MAE_first_diff_minmax', 'Global_Spearman_for_rank', 'Global_RMSE_first_diff_minmax'],
        [True, True, False, True],
        'Final_Global_Rank_MAE',
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_Combined_all3_score', 'Rank_Global_Spearman', 'Rank_Global_RMSE_secondary', 'Rank_Global_MAE_secondary'],
        [True, True, True, True],
        'Final_Global_Rank_Combined',
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_RMSE_MAE_score', 'Rank_Global_RMSE_secondary', 'Rank_Global_MAE_secondary', 'Global_Spearman_for_rank'],
        [True, True, True, False],
        'Final_Global_Rank_RMSE_MAE',
    )

    glob['Best_Global_Selected'] = glob['Final_Global_Rank'] == 1
    glob['Best_Global_RMSE_Selected'] = glob['Final_Global_Rank_RMSE'] == 1
    glob['Best_Global_MAE_Selected'] = glob['Final_Global_Rank_MAE'] == 1
    glob['Best_Global_Combined_Selected'] = glob['Final_Global_Rank_Combined'] == 1
    glob['Best_Global_RMSE_MAE_Selected'] = glob['Final_Global_Rank_RMSE_MAE'] == 1

    # CSV user-facing: solo colonne essenziali. MAE/RMSE sono controlli secondari, non criteri di selezione.
    rename_sections = {
        'Best_Global_Selected': 'PRIMARY_Best_Metric_Selected',
        'Best_Global_RMSE_Selected': 'RMSE_Best_Metric_Selected',
        'Best_Global_MAE_Selected': 'MAE_Best_Metric_Selected',
        'Best_Global_Combined_Selected': 'COMBINED_Best_Metric_Selected',
        'Best_Global_RMSE_MAE_Selected': 'RMSE_MAE_Best_Metric_Selected',
        'Final_Global_Rank': 'PRIMARY_Global_Rank',
        'Final_Global_Rank_RMSE': 'RMSE_Global_Rank',
        'Final_Global_Rank_MAE': 'MAE_Global_Rank',
        'Final_Global_Rank_Combined': 'COMBINED_Global_Rank',
        'Final_Global_Rank_RMSE_MAE': 'RMSE_MAE_Global_Rank',
        'Global_Spearman_rho_FisherZ': 'PRIMARY_Global_Spearman_rho_FisherZ',
        'Global_Spearman_p_FDR': 'SECONDARY_Spearman_recommended_p_FDR',
        'Spearman_Significant_Subject_Rate': 'SECONDARY_Spearman_Significant_Subject_Rate',
        'Global_MAE_first_diff_minmax': 'SECONDARY_Global_MAE_first_diff_minmax',
        'Global_RMSE_first_diff_minmax': 'SECONDARY_Global_RMSE_first_diff_minmax',
        'Rank_Global_MAE_secondary': 'SECONDARY_Rank_Global_MAE',
        'Rank_Global_RMSE_secondary': 'SECONDARY_Rank_Global_RMSE',
        'Rank_Global_Combined_all3_score': 'COMBINED_Rank_Global_all3_score',
        'Rank_Global_RMSE_MAE_score': 'RMSE_MAE_Rank_Global_score',
    }
    glob = glob.rename(columns=rename_sections)

    final_cols = [
        'Target', 'EEG_Metric',
        'PRIMARY_Best_Metric_Selected',
        'RMSE_Best_Metric_Selected',
        'MAE_Best_Metric_Selected',
        'COMBINED_Best_Metric_Selected',
        'RMSE_MAE_Best_Metric_Selected',
        'PRIMARY_Global_Rank',
        'RMSE_Global_Rank',
        'MAE_Global_Rank',
        'COMBINED_Global_Rank',
        'RMSE_MAE_Global_Rank',
        'PRIMARY_Global_Spearman_rho_FisherZ',
        'SECONDARY_Spearman_recommended_p_FDR',
        'SECONDARY_Spearman_Significant_Subject_Rate',
        'SECONDARY_Global_MAE_first_diff_minmax',
        'SECONDARY_Global_RMSE_first_diff_minmax',
        'SECONDARY_Rank_Global_MAE',
        'SECONDARY_Rank_Global_RMSE',
        'COMBINED_Rank_Global_all3_score',
        'RMSE_MAE_Rank_Global_score',
    ]
    final_cols = [c for c in final_cols if c in glob.columns]
    glob = glob[final_cols].sort_values(['Target', 'PRIMARY_Global_Rank'])
    return glob

def _merge_norm_dataframes(frames):
    """
    Merge sicuro dei file *_norm.
    Evita il merge su tutte le colonne comuni, che può eliminare righe se due file
    condividono colonne numeriche non identiche. Usa invece chiavi temporali/epoch.
    """
    frames = [df.copy() for df in frames if df is not None and not df.empty]
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]

    key_candidates = [
        ["epoch_idx", "start_timestamp_rel"],
        ["epoch_idx"],
        ["start_timestamp_rel"],
        ["start_timestamp"],
    ]
    keys = None
    for cand in key_candidates:
        if all(all(k in df.columns for k in cand) for df in frames):
            keys = cand
            break

    if keys is None:
        # Fallback: concat per posizione, rimuovendo colonne duplicate.
        out = pd.concat([df.reset_index(drop=True) for df in frames], axis=1)
        return out.loc[:, ~out.columns.duplicated()]

    out = frames[0]
    for i, df in enumerate(frames[1:], start=2):
        # Tieni tutte le colonne nuove + le chiavi; evita duplicati non necessari.
        cols_to_use = keys + [c for c in df.columns if c not in out.columns]
        out = pd.merge(out, df[cols_to_use], on=keys, how="inner", validate="one_to_one")
    return out


def calculate_coherence_metrics(series1, series2, alpha=0.05, max_lag_windows=5):
    """
    Valuta la coerenza tra due serie.

    Il criterio primario usa Spearman sulle serie originali. MAE/RMSE sono invece
    calcolati sulle derivate prime discrete normalizzate 0-1. Se le serie originali
    risultano autocorrelate, il p-value raccomandato di Spearman usa circular shift.
    """
    from scipy.stats import spearmanr

    x_raw, y_raw = _clean_numeric_pair(series1, series2)
    dx, dy = _first_difference_pair(x_raw, y_raw)

    lb_stat_raw_x, lb_p_raw_x, lb_lag_raw_x, autocorr_raw_x = _safe_ljungbox(x_raw, alpha=alpha)
    lb_stat_raw_y, lb_p_raw_y, lb_lag_raw_y, autocorr_raw_y = _safe_ljungbox(y_raw, alpha=alpha)
    lb_stat_x, lb_p_x, lb_lag_x, autocorr_x = _safe_ljungbox(dx, alpha=alpha)
    lb_stat_y, lb_p_y, lb_lag_y, autocorr_y = _safe_ljungbox(dy, alpha=alpha)
    use_circular_shift = bool(autocorr_raw_x or autocorr_raw_y)

    out = {
        "N_used": len(x_raw),
        "N_first_diff_used": len(dx),
        "Transform_Method": "original_spearman_first_difference_errors",
        "Spearman_Input": "original_series",
        "Series_Autocorrelation_x": "Yes" if autocorr_raw_x else "No",
        "Series_Autocorrelation_y": "Yes" if autocorr_raw_y else "No",
        "Series_LjungBox_stat_x": lb_stat_raw_x,
        "Series_LjungBox_pvalue_x": lb_p_raw_x,
        "Series_LjungBox_lag_x": lb_lag_raw_x,
        "Series_LjungBox_stat_y": lb_stat_raw_y,
        "Series_LjungBox_pvalue_y": lb_p_raw_y,
        "Series_LjungBox_lag_y": lb_lag_raw_y,
        "Derivative_Autocorrelation_x": "Yes" if autocorr_x else "No",
        "Derivative_Autocorrelation_y": "Yes" if autocorr_y else "No",
        "Derivative_LjungBox_stat_x": lb_stat_x,
        "Derivative_LjungBox_pvalue_x": lb_p_x,
        "Derivative_LjungBox_lag_x": lb_lag_x,
        "Derivative_LjungBox_stat_y": lb_stat_y,
        "Derivative_LjungBox_pvalue_y": lb_p_y,
        "Derivative_LjungBox_lag_y": lb_lag_y,
        "Derivative_lag1_autocorr_x": _lag1_autocorr(dx),
        "Derivative_lag1_autocorr_y": _lag1_autocorr(dy),
    }

    if len(x_raw) < 4 or np.nanstd(x_raw) == 0 or np.nanstd(y_raw) == 0:
        mae_diff, rmse_diff = _mae_rmse_minmax(dx, dy)
        out.update({
            "Spearman_rho": np.nan,
            "Spearman_pvalue": np.nan,
            "Spearman_pvalue_standard": np.nan,
            "Spearman_pvalue_circular_shift": np.nan,
            "Spearman_pvalue_RECOMMENDED": np.nan,
            "Spearman_pvalue_method": "insufficient_data",
            "Spearman_pvalue_standard_NOT_RECOMMENDED": np.nan,
            "Spearman_pvalue_perm": np.nan,
            "Spearman_pvalue_circular_shift_RECOMMENDED": np.nan,
            "N_circular_shifts": 0,
            "Spearman_pvalue_neff_secondary": np.nan,
            "Effective_N": np.nan,
            "Lagged_Spearman_best_rho": np.nan,
            "Lagged_Spearman_best_lag_windows": np.nan,
            "Lagged_Spearman_best_score": np.nan,
            "DTW_distance_per_sample": np.nan,
            "DTW_similarity": np.nan,
            "MAE_first_diff_minmax": mae_diff,
            "RMSE_first_diff_minmax": rmse_diff,
        })
        return out

    # Spearman a lag 0 sulle serie originali: misura principale di confronto.
    try:
        rho_standard, p_standard = spearmanr(x_raw, y_raw)
    except Exception:
        rho_standard, p_standard = np.nan, np.nan

    rho_shift, p_shift, n_shifts = _spearman_circular_shift_pvalue(x_raw, y_raw)
    _, p_neff, neff = _spearman_neff_pvalue(x_raw, y_raw)
    p_recommended = p_shift if use_circular_shift else p_standard
    p_method = "circular_shift" if use_circular_shift else "standard"

    # Lagged Spearman: utile se PM/rete sono temporalmente leggermente sfasati rispetto a EEG.
    lag_rho, lag_best, lag_score = _lagged_spearman_summary(
        x_raw, y_raw, max_lag=max_lag_windows, prefer_positive=True
    )

    # DTW + distanze su profilo normalizzato delle derivate: controllo secondario di dinamica.
    dtw_dist, dtw_sim = _dtw_similarity(dx, dy)
    mae_diff, rmse_diff = _mae_rmse_minmax(dx, dy)

    # Per compatibilità: Spearman_pvalue e Spearman_pvalue_perm contengono il p-value raccomandato.
    out.update({
        "Spearman_rho": rho_shift if np.isfinite(rho_shift) else rho_standard,
        "Spearman_pvalue": p_recommended,
        "Spearman_pvalue_standard": p_standard,
        "Spearman_pvalue_circular_shift": p_shift,
        "Spearman_pvalue_RECOMMENDED": p_recommended,
        "Spearman_pvalue_method": p_method,
        "Spearman_pvalue_standard_NOT_RECOMMENDED": p_standard if use_circular_shift else np.nan,
        "Spearman_pvalue_perm": p_recommended,
        "Spearman_pvalue_circular_shift_RECOMMENDED": p_recommended,
        "N_circular_shifts": n_shifts,
        "Spearman_pvalue_neff_secondary": p_neff,
        "Effective_N": neff,
        "Lagged_Spearman_best_rho": lag_rho,
        "Lagged_Spearman_best_lag_windows": lag_best,
        "Lagged_Spearman_best_score": lag_score,
        "DTW_distance_per_sample": dtw_dist,
        "DTW_similarity": dtw_sim,
        "MAE_first_diff_minmax": mae_diff,
        "RMSE_first_diff_minmax": rmse_diff,
    })
    return out


def run_coherence_evaluation():
    sys.setrecursionlimit(20000)
    
    print("================================================================================")
    print("      VALUTAZIONE DI COERENZA (SPEARMAN ORIGINALE, MAE/RMSE SU DIFFERENZE)")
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
    
    results = []
    
    def get_col(df, options):
        for opt in options:
            if opt in df.columns:
                return opt
        return None

    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        print(f"\n>>> REGISTRAZIONE: {rec}")
        print("-" * 80)
        
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()
        
        if use_full_record:
            print("  Trovata cartella FULL_RECORD. Esecuzione su registrazione intera.")
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir,
                'inference_dir': full_record_dir / "INFERENCE"
            })]
        else:
            print("  Cartella FULL_RECORD non trovata. Salto: validation usa solo FULL_RECORD.")
            continue
                
        for task, task_info in tasks_to_process:
            print(f"  Elaborazione Task: {task.upper()}...")
            task_path = task_info['analysis_res_dir']
            inference_dir = task_info['inference_dir']
            
            # 1. Cognitive load
            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)
            stew_inf_file = inference_dir / f"inference_results_stew_TSception_{task_info['inf_suffix']}.csv"
            
            # 2. Stress
            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)
            msd_inf_file = inference_dir / f"inference_results_msd_TSception_{task_info['inf_suffix']}.csv"
            
            # 3. Attention
            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

            # Merge all available task _norm files
            df_cl_load = pd.read_csv(cl_file) if (cl_file and os.path.exists(cl_file)) else None
            df_att_load = pd.read_csv(att_file) if (att_file and os.path.exists(att_file)) else None
            df_str_load = pd.read_csv(str_file) if (str_file and os.path.exists(str_file)) else None
            df_norm_merged = _merge_norm_dataframes([df_cl_load, df_att_load, df_str_load])
            
            # --- 1 & 2: Theta/Alpha and Theta vs STEW ---
            if cl_file and stew_inf_file.exists():
                df_cl = pd.read_csv(cl_file)
                df_stew = pd.read_csv(stew_inf_file)
                df_aligned_stew = _align_metrics(df_cl, df_stew)
                
                stew_pred_col = 'PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in df_aligned_stew.columns else ('PROB_CLASS_1' if 'PROB_CLASS_1' in df_aligned_stew.columns else 'PREDICTION' if 'PREDICTION' in df_aligned_stew.columns else None)
                
                if not df_aligned_stew.empty and stew_pred_col:
                    theta_col = get_col(df_aligned_stew, ['band.theta.avg'])
                    tli_col = get_col(df_aligned_stew, ['ratio.tli.avg'])
                    
                    if not tli_col:
                        # Fallback manual calculation
                        alpha_col = get_col(df_aligned_stew, ['band.alpha.avg'])
                        if theta_col and alpha_col:
                            df_aligned_stew['ratio.tli.avg'] = df_aligned_stew[theta_col] / df_aligned_stew[alpha_col]
                            tli_col = 'ratio.tli.avg'
                    
                    stew_pred = df_aligned_stew[stew_pred_col]
                    
                    if tli_col:
                        coh = calculate_coherence_metrics(df_aligned_stew[tli_col], stew_pred)
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': tli_col, 'pm/tsc': 'tsc.stew',
                            **coh
                        })
                    
                    if theta_col:
                        theta_val = df_aligned_stew[theta_col]
                        coh = calculate_coherence_metrics(theta_val, stew_pred)
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': theta_col, 'pm/tsc': 'tsc.stew',
                            **coh
                        })
            
            # --- 3 to 10: Beta/Alpha, Beta_L, Beta_H, Beta (totale) vs MSD / PM.CognitiveStress ---
            if str_file and df_norm_merged is not None:
                df_stress_merged = df_norm_merged
                
                pm_stress_col = get_col(df_stress_merged, ['pm.stress.raw_norm'])
                
                beta_col = get_col(df_stress_merged, ['band.beta.avg'])
                betaL_col = get_col(df_stress_merged, ['band.betaL.avg'])
                betaH_col = get_col(df_stress_merged, ['band.betaH.avg'])
                alpha_col = get_col(df_stress_merged, ['band.alpha.avg'])
                bar_col = get_col(df_stress_merged, ['ratio.bar.avg'])
                
                if not bar_col and beta_col and alpha_col:
                    df_stress_merged['ratio.bar.avg'] = df_stress_merged[beta_col] / df_stress_merged[alpha_col]
                    bar_col = 'ratio.bar.avg'
                
                df_aligned_msd = pd.DataFrame()
                msd_pred_col = None
                if msd_inf_file.exists():
                    df_msd = pd.read_csv(msd_inf_file)
                    df_aligned_msd = _align_metrics(df_stress_merged, df_msd)
                    msd_pred_col = 'PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in df_aligned_msd.columns else ('PROB_CLASS_1' if 'PROB_CLASS_1' in df_aligned_msd.columns else 'PREDICTION' if 'PREDICTION' in df_aligned_msd.columns else None)
                
                if bar_col:
                    if not df_aligned_msd.empty and msd_pred_col:
                        coh = calculate_coherence_metrics(df_aligned_msd[bar_col], df_aligned_msd[msd_pred_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': bar_col, 'pm/tsc': 'tsc.msd',
                            **coh
                        })
                    
                    if pm_stress_col:
                        coh = calculate_coherence_metrics(df_stress_merged[bar_col], df_stress_merged[pm_stress_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': bar_col, 'pm/tsc': pm_stress_col,
                            **coh
                        })
                
                if betaL_col:
                    if not df_aligned_msd.empty and msd_pred_col:
                        coh = calculate_coherence_metrics(df_aligned_msd[betaL_col], df_aligned_msd[msd_pred_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': betaL_col, 'pm/tsc': 'tsc.msd',
                            **coh
                        })
                    
                    if pm_stress_col:
                        coh = calculate_coherence_metrics(df_stress_merged[betaL_col], df_stress_merged[pm_stress_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': betaL_col, 'pm/tsc': pm_stress_col,
                            **coh
                        })
                
                if betaH_col:
                    if not df_aligned_msd.empty and msd_pred_col:
                        coh = calculate_coherence_metrics(df_aligned_msd[betaH_col], df_aligned_msd[msd_pred_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': betaH_col, 'pm/tsc': 'tsc.msd',
                            **coh
                        })
                    
                    if pm_stress_col:
                        coh = calculate_coherence_metrics(df_stress_merged[betaH_col], df_stress_merged[pm_stress_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': betaH_col, 'pm/tsc': pm_stress_col,
                            **coh
                        })
                
                if beta_col:
                    if not df_aligned_msd.empty and msd_pred_col:
                        coh = calculate_coherence_metrics(df_aligned_msd[beta_col], df_aligned_msd[msd_pred_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': beta_col, 'pm/tsc': 'tsc.msd',
                            **coh
                        })
                    
                    if pm_stress_col:
                        coh = calculate_coherence_metrics(df_stress_merged[beta_col], df_stress_merged[pm_stress_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': beta_col, 'pm/tsc': pm_stress_col,
                            **coh
                        })
            
            # --- 11 & 12: Beta/Theta and Beta/(Alpha + Theta) vs PM.Attention ---
            if att_file and df_norm_merged is not None:
                df_att_merged = df_norm_merged
                
                pm_att_col = get_col(df_att_merged, ['pm.attention.raw_norm'])
                
                beta_col = get_col(df_att_merged, ['band.beta.avg'])
                theta_col = get_col(df_att_merged, ['band.theta.avg'])
                alpha_col = get_col(df_att_merged, ['band.alpha.avg'])
                
                ei_col = get_col(df_att_merged, ['ratio.ei.avg'])
                btr_col = get_col(df_att_merged, ['ratio.btr.avg'])
                
                if not btr_col and beta_col and theta_col:
                    df_att_merged['ratio.btr.avg'] = df_att_merged[beta_col] / df_att_merged[theta_col]
                    btr_col = 'ratio.btr.avg'
                
                if not ei_col and beta_col and alpha_col and theta_col:
                    df_att_merged['ratio.ei.avg'] = df_att_merged[beta_col] / (df_att_merged[alpha_col] + df_att_merged[theta_col])
                    ei_col = 'ratio.ei.avg'
                
                if pm_att_col:
                    if btr_col:
                        coh = calculate_coherence_metrics(df_att_merged[btr_col], df_att_merged[pm_att_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': btr_col, 'pm/tsc': pm_att_col,
                            **coh
                        })
                    
                    if ei_col:
                        coh = calculate_coherence_metrics(df_att_merged[ei_col], df_att_merged[pm_att_col])
                        results.append({
                            'Subject': rec, 'Task': task,
                            'band/ratio': ei_col, 'pm/tsc': pm_att_col,
                            **coh
                        })

    if results:
        df_res = pd.DataFrame(results)

        # Correzione per confronti multipli sulla colonna raccomandata.
        p_col = 'Spearman_pvalue_RECOMMENDED'
        df_res['Spearman_pvalue_RECOMMENDED_FDR_BH'] = np.nan
        if p_col in df_res.columns:
            mask = np.isfinite(pd.to_numeric(df_res[p_col], errors='coerce'))
            if mask.sum() > 0:
                _, p_adj, _, _ = multipletests(df_res.loc[mask, p_col].astype(float), method='fdr_bh')
                df_res.loc[mask, 'Spearman_pvalue_RECOMMENDED_FDR_BH'] = p_adj

        # Ranking locale per selezionare la metrica migliore per Subject/Target.
        df_res = _add_ranking_columns(df_res)

        # CSV esteso: utile solo per audit/debug, non per la selezione finale.
        debug_csv = RESULTS_DIR / 'coherence_evaluation_results_debug_full.csv'
        df_res.to_csv(debug_csv, index=False)

        # CSV compatto: questo è il file da usare per selezionare le metriche migliori.
        df_selection = _build_selection_ready_dataframe(df_res)
        output_csv = RESULTS_DIR / 'coherence_metric_selection.csv'
        df_selection.to_csv(output_csv, index=False)

        # CSV per singola registrazione: restano nella cartella RESULTS/{REC}.
        per_recording_csvs = []
        for rec_name, df_rec_res in df_res.groupby('Subject', dropna=False):
            rec_dir = RESULTS_DIR / str(rec_name)
            rec_dir.mkdir(parents=True, exist_ok=True)

            rec_debug_csv = rec_dir / 'coherence_evaluation_results_debug_full.csv'
            df_rec_res.to_csv(rec_debug_csv, index=False)
            per_recording_csvs.append(rec_debug_csv)

            df_rec_selection = df_selection[df_selection['Subject'].astype(str) == str(rec_name)].copy()
            rec_selection_csv = rec_dir / 'coherence_metric_selection.csv'
            df_rec_selection.to_csv(rec_selection_csv, index=False)
            per_recording_csvs.append(rec_selection_csv)

            rec_best_csv = rec_dir / 'coherence_best_metric_by_subject_target.csv'
            if 'Best_Selected' in df_rec_selection.columns:
                df_rec_best = df_rec_selection[df_rec_selection['Best_Selected']].copy()
            else:
                df_rec_best = df_rec_selection.copy()
            df_rec_best.to_csv(rec_best_csv, index=False)
            per_recording_csvs.append(rec_best_csv)

            per_recording_csvs.extend(_save_local_selection_outputs(df_rec_selection, rec_dir))

        print(f"\n[OK] CSV compatto per selezione metriche salvato in: {output_csv}")
        print(f"[OK] CSV esteso di debug/audit salvato in: {debug_csv}")
        if per_recording_csvs:
            print("[OK] CSV per registrazione salvati nelle rispettive cartelle RESULTS/{REC}.")
        print("     Usa coherence_metric_selection.csv come input dell'opzione 4.")
        print("     I CSV best/top-3 locali sono dentro RESULTS/{REC}.")
        print("     Usa i file debug_full solo per controlli metodologici.")
    else:
        print("\n[WARNING] Nessun risultato generato.")


# AGGREGAZIONE GLOBALE DELLE METRICHE (opzione 4)
# =============================================================================
def run_global_metric_ranking():
    """
    Opzione 4.
    Legge l'output compatto dell'opzione 2 e produce una selezione globale basata su Spearman corretto
    per Target x EEG_Metric, aggregando tutti i soggetti con peso uguale.

    Input richiesto:
        RESULTS/coherence_metric_selection.csv

    Output:
        RESULTS/coherence_global_metric_ranking.csv
        RESULTS/coherence_global_best_metric_by_target.csv
    """
    print("================================================================================")
    print("      AGGREGAZIONE GLOBALE METRICHE EEG SU TUTTI I SOGGETTI")
    print("================================================================================")

    input_csv = RESULTS_DIR / 'coherence_metric_selection.csv'
    if not input_csv.exists():
        print(f"[ERRORE] File non trovato: {input_csv}")
        print("        Esegui prima l'opzione 2 per generare coherence_metric_selection.csv.")
        return

    try:
        df_selection = pd.read_csv(input_csv)
    except Exception as e:
        print(f"[ERRORE] Impossibile leggere {input_csv}: {e}")
        return

    if df_selection.empty:
        print(f"[WARNING] Il file {input_csv} è vuoto. Nessuna selezione globale Spearman+MAE/RMSE generata.")
        return

    df_global = _build_global_subject_aggregate_dataframe(df_selection)
    if df_global is None or df_global.empty:
        print("[WARNING] Aggregazione globale non generata. Controlla colonne del CSV compatto.")
        return

    global_csv = RESULTS_DIR / 'coherence_global_metric_ranking.csv'
    df_global.to_csv(global_csv, index=False)

    global_best_csv = RESULTS_DIR / 'coherence_global_best_metric_by_target.csv'
    if 'PRIMARY_Best_Metric_Selected' in df_global.columns:
        df_global_best = df_global[df_global['PRIMARY_Best_Metric_Selected']].copy()
    else:
        df_global_best = df_global.copy()
    df_global_best.to_csv(global_best_csv, index=False)

    extra_global_best_specs = [
        ('RMSE_Best_Metric_Selected', 'coherence_global_best_metric_by_target_rmse.csv'),
        ('MAE_Best_Metric_Selected', 'coherence_global_best_metric_by_target_mae.csv'),
        ('COMBINED_Best_Metric_Selected', 'coherence_global_best_metric_by_target_combined.csv'),
        ('RMSE_MAE_Best_Metric_Selected', 'coherence_global_best_metric_by_target_rmse_mae.csv'),
    ]
    extra_global_best_csvs = []
    for flag_col, filename in extra_global_best_specs:
        if flag_col not in df_global.columns:
            continue
        out_csv = RESULTS_DIR / filename
        df_global[df_global[flag_col]].copy().to_csv(out_csv, index=False)
        extra_global_best_csvs.append(out_csv)

    print(f"\n[OK] Selezione globale Spearman salvata in: {global_csv}")
    print(f"[OK] Migliore metrica globale per target salvata in: {global_best_csv}")
    if extra_global_best_csvs:
        print("[OK] Migliori metriche globali aggiuntive salvate:")
        for path in extra_global_best_csvs:
            print(f"     - {path}")
    print("     Questo è il risultato finale: selezione globale basata su Spearman delle serie originali; MAE/RMSE sono controlli sulle differenze prime.")


# TEST STATISTICI DI STAZIONARIETA' E AUTOCORRELAZIONE (opzione 3)
# =============================================================================
def run_durbin_watson_test():
    """
    Opzione 3 corretta.
    Mantiene ADF e Ljung-Box sul segnale raw, ma aggiunge anche:
    - trasformazione suggerita;
    - ADF dopo detrend/differenze;
    - ADF e Ljung-Box dopo la trasformazione scelta;
    - lag-1 autocorrelation e lag indicativo di memoria temporale.
    """
    print("================================================================================")
    print("      TEST STATISTICI DI STAZIONARIETA' (ADF) E AUTOCORRELAZIONE (LJUNG-BOX)")
    print("================================================================================")

    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return

    recordings = [d for d in os.listdir(RESULTS_DIR)
                  if os.path.isdir(RESULTS_DIR / d)
                  and d.startswith("Sub")
                  and d not in IGNORE_RECORDINGS]

    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return

    results = []

    metric_cols = [
        'ratio.tli.avg', 'band.theta.avg',
        'ratio.bar.avg', 'band.beta.avg', 'band.betaL.avg', 'band.betaH.avg',
        'ratio.ei.avg', 'ratio.btr.avg'
    ]

    def _append_series_diagnostics(subject, task, metric_name, series):
        diag = _diagnose_single_series(series, alpha=0.05)
        results.append({
            'Subject': subject,
            'Task': task,
            'Metric': metric_name,
            **diag,
            # Colonne legacy per compatibilità con i vecchi CSV:
            'ADF_stat': diag['ADF_stat_raw'],
            'ADF_pvalue': diag['ADF_pvalue_raw'],
            'ADF_Stationary': diag['ADF_Stationary_raw'],
            'LjungBox_stat': diag['LjungBox_stat_raw'],
            'LjungBox_pvalue': diag['LjungBox_pvalue_raw'],
            'LjungBox_lag': diag['LjungBox_lag_raw'],
            'Autocorrelation': diag['Autocorrelation_raw'],
        })

    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()

        if use_full_record:
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir,
                'inference_dir': full_record_dir / "INFERENCE"
            })]
        else:
            continue

        for task, task_info in tasks_to_process:
            task_path = task_info['analysis_res_dir']
            inference_dir = task_info['inference_dir']

            stew_inf_file = inference_dir / f"inference_results_stew_TSception_{task_info['inf_suffix']}.csv"
            msd_inf_file = inference_dir / f"inference_results_msd_TSception_{task_info['inf_suffix']}.csv"

            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)

            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)

            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

            df_cl_load = pd.read_csv(cl_file) if (cl_file and os.path.exists(cl_file)) else None
            df_att_load = pd.read_csv(att_file) if (att_file and os.path.exists(att_file)) else None
            df_str_load = pd.read_csv(str_file) if (str_file and os.path.exists(str_file)) else None
            df_norm_merged = _merge_norm_dataframes([df_cl_load, df_att_load, df_str_load])

            if df_norm_merged is not None and not df_norm_merged.empty:
                dynamic_cols = metric_cols + [c for c in df_norm_merged.columns if c.startswith('pm.')]
                dynamic_cols = list(dict.fromkeys(dynamic_cols))

                for col in dynamic_cols:
                    if col in df_norm_merged.columns:
                        series = df_norm_merged[col].dropna().values
                        if len(series) > 5:
                            _append_series_diagnostics(rec, task, col, series)

            # Diagnostica anche sulle inferenze TSception.
            for ds, inf_file in [('stew', stew_inf_file), ('msd', msd_inf_file)]:
                if inf_file and inf_file.exists():
                    try:
                        df_inf = pd.read_csv(inf_file)
                        for col in ('PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED'):
                            if col in df_inf.columns:
                                series = df_inf[col].dropna().values
                                if len(series) > 5:
                                    _append_series_diagnostics(rec, task, f"tsc.{ds}.{col}", series)
                    except Exception as e:
                        print(f"  [WARNING] Errore nel calcolo stazionarietà per {inf_file.name}: {e}")

    if results:
        df_stat = pd.DataFrame(results)
        output_csv = RESULTS_DIR / "stationarity_autocorr_results.csv"
        df_stat.to_csv(output_csv, index=False)
        print(f"\n[OK] Risultati stazionarietà e autocorrelazione salvati in: {output_csv}")
        print("     Guarda Suggested_Transform e ADF_Stationary_after_transform per decidere come trattare ogni serie.")
    else:
        print("\n[WARNING] Nessun risultato generato.")


# GENERAZIONE ACF/PACF (opzione 5)
# =============================================================================
def run_acf_pacf_plots():
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    import matplotlib.pyplot as plt
    
    print("================================================================================")
    print("      GENERAZIONE E SALVATAGGIO DEI GRAFICI ACF/PACF")
    print("================================================================================")
    
    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return
        
    autocor_dir = RESULTS_DIR / "AUTOCOR"
    autocor_dir.mkdir(parents=True, exist_ok=True)
    
    recordings = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(RESULTS_DIR / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS]
    
    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return
        
    metric_cols = [
        'ratio.tli.avg', 'band.theta.avg',
        'ratio.bar.avg', 'band.beta.avg', 'band.betaL.avg', 'band.betaH.avg',
        'ratio.ei.avg', 'ratio.btr.avg'
    ]
    
    saved_count = 0
    
    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()
        
        if use_full_record:
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir
            })]
        else:
            continue
                
        for task, task_info in tasks_to_process:
            task_path = task_info['analysis_res_dir']
            
            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)
            
            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)
            
            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)
            
            df_norm_merged = None
            df_cl_load = pd.read_csv(cl_file) if (cl_file and os.path.exists(cl_file)) else None
            df_att_load = pd.read_csv(att_file) if (att_file and os.path.exists(att_file)) else None
            df_str_load = pd.read_csv(str_file) if (str_file and os.path.exists(str_file)) else None
            
            for df_curr in (df_cl_load, df_att_load, df_str_load):
                if df_curr is not None:
                    if df_norm_merged is None:
                        df_norm_merged = df_curr
                    else:
                        common = [c for c in df_norm_merged.columns if c in df_curr.columns]
                        df_norm_merged = pd.merge(df_norm_merged, df_curr, on=common)
                        
            if df_norm_merged is not None and not df_norm_merged.empty:
                for col in metric_cols:
                    if col in df_norm_merged.columns:
                        series = df_norm_merged[col].dropna().values
                        n_samples = len(series)
                        if n_samples > 5:
                            lags_acf = min(20, n_samples - 2)
                            lags_pacf = min(20, n_samples // 2 - 1)
                            
                            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                            fig.suptitle(f"Autocorrelation Analysis - {rec} | {task.upper()} | {col}", fontsize=12, fontweight='bold')
                            
                            try:
                                plot_acf(series, ax=axes[0], lags=lags_acf, title=f"ACF (lags={lags_acf})")
                                axes[0].grid(True, alpha=0.3)
                            except Exception as e:
                                axes[0].text(0.5, 0.5, f"Errore ACF: {e}", ha='center', va='center', color='red')
                                
                            try:
                                if lags_pacf >= 1:
                                    plot_pacf(series, ax=axes[1], lags=lags_pacf, title=f"PACF (lags={lags_pacf})")
                                else:
                                    axes[1].text(0.5, 0.5, "PACF: campioni insufficienti per il calcolo dei lag", ha='center', va='center')
                                axes[1].grid(True, alpha=0.3)
                            except Exception as e:
                                axes[1].text(0.5, 0.5, f"Errore PACF: {e}", ha='center', va='center', color='red')
                                
                            plt.tight_layout()
                            clean_col = col.replace('.', '_')
                            filename = f"acf_pacf_{rec}_{task}_{clean_col}.png"
                            save_path = autocor_dir / filename
                            plt.savefig(save_path, dpi=150)
                            plt.close(fig)
                            saved_count += 1
                            
    print(f"\n[OK] Generati e salvati {saved_count} grafici ACF/PACF in: {autocor_dir}")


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
                        elif col_str.startswith('pm.') and (col_str.endswith('.scaled') or col_str.endswith('.raw_norm')):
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

    def _filter_by_task_bounds(self, df, time_col, task_bounds):
        if df is None or df.empty or not task_bounds or time_col not in df.columns:
            return df

        ts_abs = pd.to_numeric(df[time_col], errors='coerce')
        if hasattr(self.plotter, '_bounds_mask'):
            mask = self.plotter._bounds_mask(ts_abs, task_bounds)
        else:
            mask = pd.Series(False, index=df.index)
            for start, end in task_bounds:
                mask |= (ts_abs >= start) & (ts_abs <= end)
        return df[mask].copy()

    def _get_task_x_limits(self, task):
        t0, t1 = 0, 100
        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, _ = task_data_info
            if eeg_files:
                try:
                    df = pd.read_csv(eeg_files[0])
                    task_bounds = None
                    if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds'):
                        task_bounds = self.plotter._get_task_marker_bounds(task)
                    df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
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
                    prob_class_1=prob_class_1_val,
                    task_name=task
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
        task_bounds = self.plotter._get_task_marker_bounds(task)
        
        # Calculate t_global_start
        t_global_start = None
        for fpath in eeg_files:
            try:
                df = pd.read_csv(fpath)
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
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
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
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
                    
                    task_bounds = None
                    if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds'):
                        task_bounds = self.plotter._get_task_marker_bounds(task)

                    if task_bounds:
                        df_task_raw = self._filter_by_task_bounds(df_raw, 'Timestamp', task_bounds)
                        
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
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                for ds, mk_ref in [('stew', 'tli'), ('sam40', 'bar'), ('msd', 'bar')]:
                    sel = selection.get(mk_ref, {})
                    net_sel = sel.get('network')
                    if net_sel and ds in network_paths:
                        if isinstance(net_sel, list) and ds not in net_sel:
                            continue
                        df_net = pd.read_csv(network_paths[ds])
                        df_net = self._filter_by_task_bounds(df_net, 'timestamp', task_bounds)
                        target_col_name = 'PROB_CLASS_1_PROCESSED' if (prob_class_1_val and 'PROB_CLASS_1_PROCESSED' in df_net.columns) else ('PROB_CLASS_1' if prob_class_1_val else 'PREDICTION')
                        pred_col = next((c for c in df_net.columns if c.upper() == target_col_name.upper()), None)
                        if not pred_col and prob_class_1_val:
                            pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            use_prob = prob_class_1_val and (pred_col.upper() in ('PROB_CLASS_1_PROCESSED', 'PROB_CLASS_1'))
                            
                            if not use_prob:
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
                            else:
                                vals = pd.to_numeric(df_net[pred_col], errors='coerce').fillna(0.0)
                            
                            if use_prob and trend_meth != "Originale" and ds in ('stew', 'msd'):
                                x_vals = pd.to_numeric(df_net['timestamp']).to_numpy()
                                y_vals = vals.to_numpy()
                                y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                                vals = pd.Series(y_trend)
                            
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
        choices=["1","2","4"],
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
            print("  2 -- Valutazione di coerenza per soggetto")
            print("  3 -- Aggregazione globale e best-1 finali su tutti i soggetti")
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

        if scelta not in ('1', '2', '3'):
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
        elif scelta == '3':
            run_global_metric_ranking()

        if args.non_interactive:
            break

    print("\nFatto.")


if __name__ == "__main__":
    main()
