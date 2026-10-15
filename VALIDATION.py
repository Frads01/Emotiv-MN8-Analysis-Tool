"""
VALIDATION.py
=============
Statistical analysis, EEG signal validation, and cross-modal comparison module
supporting Emotiv Performance Metrics and neural network models (TSception).

Available operations (Interactive menu / CLI):
1 -- Compare curves: Interactive Tkinter UI to inspect and compare EEG metric curves,
     Emotiv PM indices, and TSception predictions (SAM40, STEW, MSD).
2 -- Single-subject evaluation: Computes cosine similarity (EVALUATION_MODE), Spearman rho,
     Euclidean distance, and DTW distance across 19 candidate-target pairs for each subject.
3 -- Global evaluation: Determines closest candidate B* by mean rank, performs Friedman omnibus test,
     and evaluates Wilcoxon signed-rank paired tests with Holm step-down correction.
4 -- Subject report generation: Generates per-subject multi-sheet Excel reports (report.xlsx, report_closest_group.xlsx).
5 -- Combined execution: Runs single-subject evaluation (2) followed by global evaluation (3).

Generated outputs (RESULTS/):
- RESULTS/validation/per_subject.xlsx: Per-subject metrics and initial summary_stats sheet (Option 2).
- RESULTS/validation/global.xlsx: Closest candidates, Wilcoxon tests, Friedman analysis, and legend (Option 3).
- RESULTS/{sub}/report.xlsx: Per-subject task report for closest biomarkers (Option 4).
- RESULTS/{sub}/report_closest_group.xlsx: Per-subject task report for closest group competitors (Option 4).
- RESULTS/global_report.xlsx: Aggregated group-level report across all subjects for closest biomarkers (Option 4).
"""
import argparse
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
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from tkinter import filedialog, ttk
import tkinter as tk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastdtw import fastdtw
from scipy.stats import wilcoxon, binomtest, skew, friedmanchisquare, rankdata, spearmanr, pearsonr
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    multipletests = None

from modules.plotter.comparison_plotter import ComparisonPlotter
from modules import CONSTANTS as cst
from modules.metrics.std_metrics import StdMetrics

# =============================================================================
# CONFIGURATION AND GLOBAL CONSTANTS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
RESULTS_DIR = BASE_DIR / "RESULTS"
VALIDATION_DIR = RESULTS_DIR / "validation"

IGNORE_RECORDINGS = cst.IGNORE_RECORDINGS
BP_METRICS_RAW = cst.BP_METRICS_RAW
RATIO_METRICS_RAW = cst.RATIO_METRICS_RAW
BP_STATS_MEDIAN_COL = cst.BP_STATS_MEDIAN_COL
RATIO_STATS_MEDIAN_COL = cst.RATIO_STATS_MEDIAN_COL
TASKS = getattr(cst, 'VALIDATION_TASKS', ['stroop', 'sart', 'arithmetic'])
METRIC_EMOTIV_REF = cst.METRIC_EMOTIV_REF
METRIC_NETWORK_REF = cst.METRIC_NETWORK_REF
RATIO_METRIC_CFG = cst.RATIO_METRIC_CFG
TASK_SHORT_LABELS = cst.TASK_SHORT_LABELS
ALL_TASKS_ORDERED = cst.ALL_TASKS_ORDERED
TASK_MAPPING = cst.TASK_MAPPING

EVALUATION_MODE = "cosine"

TARGET_CANDIDATES = [
    {
        "target": "tsc.stew",
        "derived": False,
        "candidates": ["band.theta.avg", "ratio.tli.avg"],
    },
    {
        "target": "pm.stress.scaled",
        "derived": False,
        "candidates": ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.bar.avg"],
    },
    {
        "target": "tsc.msd",
        "derived": False,
        "candidates": ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.bar.avg"],
    },
    {
        "target": "stress_combined",
        "derived": True,
        "candidates": ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.bar.avg"],
    },
    {
        "target": "pm.attention.scaled",
        "derived": False,
        "candidates": ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.ei.avg", "ratio.btr.avg"],
    },
]


# =============================================================================
# GENERAL UTILITIES AND FILE MANAGEMENT
# =============================================================================

def _select_folder(title="Seleziona cartella soggetto"):
    """
    Open GUI folder picker dialog and return chosen absolute directory path.
    """
    root = tk.Tk()
    root.withdraw()
    folder = filedialog.askdirectory(title=title)
    root.destroy()
    return folder


def _get_dynamic_tasks(search_root):
    """
    Discover baseline subfolder dynamically alongside standard task sequence.
    """
    found_bls = []
    if os.path.exists(search_root):
        for entry in os.listdir(search_root):
            entry_path = os.path.join(search_root, entry)
            if os.path.isdir(entry_path):
                if entry.startswith('0_') and 'baseline' in entry:
                    found_bls.append(entry)
                elif entry == 'baseline':
                    found_bls.append('baseline')
    if not found_bls:
        return ['baseline', 'arithmetic', 'sart', 'stroop']

    selected_bl = found_bls[0]
    return [selected_bl, 'arithmetic', 'sart', 'stroop']


def _find(folder, filename):
    """
    Recursively find the first occurrence of a file in a directory.
    """
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    """
    Locate analysis result file for full recording or specific task.
    """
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
    """
    Locate normalized *_norm.csv metric file for a task or recording.
    """
    return _find_analysis_res(
        base_dir, task,
        f'{idx}_{fname}',
        f'{idx}_{task}_{fname}_norm.csv'
    )


def _normalize_token(value):
    """
    Normalize string into a lowercase alphanumeric token with underscores.
    """
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _resolve_results_root_dir(base_dir):
    """
    Resolve corresponding RESULTS directory path for a given RECORDS folder.
    """
    norm_base = os.path.normpath(base_dir)
    if 'results' in norm_base.lower().split(os.sep):
        return base_dir
    mapped = base_dir.replace('RECORDS', 'RESULTS').replace('records', 'RESULTS').replace('Results', 'RESULTS')
    if not os.path.isdir(mapped):
        os.makedirs(mapped, exist_ok=True)
    return mapped if mapped else base_dir


def _find_inference_csv(base_dir, dataset_key, task):
    """
    Locate the most recent TSception inference CSV in FULL_RECORD/INFERENCE.
    """
    results_dir = _resolve_results_root_dir(base_dir)
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_dir, parent)
    if not os.path.isdir(inf_dir):
        return None
    ds_token = _normalize_token(dataset_key)
    matches = [
        fp for glob_file in [glob.glob(os.path.join(inf_dir, '*.csv'))] for fp in glob_file
        if ds_token in [t for t in re.split(r'[^a-z0-9]+', os.path.splitext(os.path.basename(fp))[0].lower()) if t]
    ]
    return max(matches, key=os.path.getmtime) if matches else None


def _find_task_norm_files(base_dir, task):
    """
    Return sorted list of *_norm.csv files found within FULL_RECORD.
    """
    results_dir = _resolve_results_root_dir(base_dir)
    if not results_dir:
        return []
    parent = 'FULL_RECORD'
    pattern = os.path.join(results_dir, parent, '**', '*_norm.csv')
    matches = [p for p in glob.glob(pattern, recursive=True)
               if not p.lower().endswith('_norm_global.csv')]
    return sorted(matches)


def _collect_task_plot_payloads(base_dir):
    """
    Collect and prepare plotting data payloads across all ordered tasks.
    """
    results_session = _resolve_results_root_dir(base_dir)
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_session, parent) if results_session else None
    task_payloads = []

    tasks_ordered = ALL_TASKS_ORDERED

    for task in tasks_ordered:
        eeg_files = _find_task_norm_files(results_session, task)
        if not eeg_files:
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

    has_nextmind = any(t == 'nextmind' for t, _, _ in task_payloads)
    if has_nextmind:
        nm_entry = next((item for item in task_payloads if item[0] == 'nextmind'), None)
        if nm_entry:
            marker_files = sorted(Path(base_dir).glob("*_intervalMarker.csv"))
            n_calib = 0
            n_vise = 0
            if marker_files:
                try:
                    df_m = pd.read_csv(marker_files[0])
                    m_types = df_m['type'].dropna().astype(str).str.lower().tolist() if 'type' in df_m.columns else []
                    n_calib = sum(1 for t in m_types if 'calib' in t)
                    n_vise = sum(1 for t in m_types if 'vise' in t)
                except Exception:
                    pass

            if n_calib > 1:
                for i in range(1, n_calib + 1):
                    task_payloads.append((f'nextmind_calibration_{i}', nm_entry[1], nm_entry[2]))
            else:
                task_payloads.append(('nextmind_calibration', nm_entry[1], nm_entry[2]))

            if n_vise > 1:
                for i in range(1, n_vise + 1):
                    task_payloads.append((f'vise_challenge_{i}', nm_entry[1], nm_entry[2]))
            else:
                task_payloads.append(('vise_challenge', nm_entry[1], nm_entry[2]))

    return results_session, task_payloads


def _metric_value_columns(df_m):
    """
    Extract numeric feature column names, excluding timestamps and epoch indices.
    """
    skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                 'tmin', 'tmax', 'csv_counter', 'csv_timestamp'}
    return [c for c in df_m.columns
            if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c])]


def _resolve_metric_column(df, preferred_col):
    """
    Check whether preferred column exists in DataFrame.
    """
    return preferred_col if preferred_col in df.columns else None


def _ensure_dir(path):
    """
    Ensure target directory exists, creating parent directories if needed.
    """
    os.makedirs(path, exist_ok=True)
    return path


def _format_numeric_value(value):
    """
    Format numeric value for CSV export with scientific notation for small floats.
    """
    if pd.isna(value):
        return value
    v = float(value)
    if v != 0.0 and abs(v) < 1e-4:
        return f"{v:.6e}"
    return f"{v:.6f}" if not float(v).is_integer() else f"{v}"


def _format_csv_numeric_columns(df, numeric_cols):
    """
    Format specified numeric columns in DataFrame for export.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce').map(_format_numeric_value)
    return out


def _get_recordings_root():
    """
    Resolve base directory containing subject recordings.
    """
    return RESULTS_DIR


# =============================================================================
# STATISTICAL ALIGNMENT & METRIC COMPUTATION
# =============================================================================

def _align_metrics(df_metrics, df_inference):
    """
    Temporally align neural network inference predictions with EEG metric epochs.
    """
    if df_metrics.empty or df_inference.empty:
        return pd.DataFrame()

    df_inf_sorted = df_inference.sort_values('timestamp_rel')
    durations = (df_inf_sorted['end'] - df_inf_sorted['start']) if ('start' in df_inf_sorted.columns and 'end' in df_inf_sorted.columns) else 4.0
    target_col = 'PROB_CLASS_1' if 'PROB_CLASS_1' in df_inference.columns else ('PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in df_inference.columns else 'PREDICTION')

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


def _merge_norm_dataframes(frames):
    """
    Safely merge multiple *_norm.csv DataFrames on timestamp and epoch index keys.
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
        out = pd.concat([df.reset_index(drop=True) for df in frames], axis=1)
        return out.loc[:, ~out.columns.duplicated()]

    out = frames[0]
    for i, df in enumerate(frames[1:], start=2):
        new_cols = [c for c in df.columns if c not in out.columns or c in keys]
        df_sub = df[new_cols]
        out = pd.merge(out, df_sub, on=keys, how="inner", suffixes=("", f"_{i}"))
    return out


def _clean_numeric_pair(x, y):
    """
    Align two numeric series pairwise, retaining only mutually finite samples.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _zscore(arr):
    """
    Compute sample z-score standardization on 1D numeric array.
    """
    std = np.std(arr, ddof=1)
    if std == 0 or np.isnan(std):
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


def _calc_cosine(x, y):
    """
    Compute signed cosine similarity between two standardized (z-scored) series.
    """
    cx, cy = _clean_numeric_pair(x, y)
    if len(cx) < 3:
        return 0.0
    zx = _zscore(cx)
    zy = _zscore(cy)
    norm_x = np.linalg.norm(zx)
    norm_y = np.linalg.norm(zy)
    if norm_x == 0 or norm_y == 0:
        return 0.0
    return float(np.dot(zx, zy) / (norm_x * norm_y))


def _calc_spearman(x, y):
    """
    Compute Spearman rank correlation coefficient.
    """
    cx, cy = _clean_numeric_pair(x, y)
    if len(cx) < 3:
        return 0.0
    r, _ = spearmanr(cx, cy)
    return float(r) if np.isfinite(r) else 0.0


def _calc_euclidean(x, y):
    """
    Compute standardized RMSE Euclidean distance between two series.
    """
    cx, cy = _clean_numeric_pair(x, y)
    if len(cx) < 3:
        return 0.0
    zx = _zscore(cx)
    zy = _zscore(cy)
    return float(np.linalg.norm(zx - zy) / np.sqrt(len(zx)))


def _calc_dtw(x, y):
    """
    Compute normalized Dynamic Time Warping distance between two standardized series.
    """
    cx, cy = _clean_numeric_pair(x, y)
    if len(cx) < 3:
        return 0.0
    zx = _zscore(cx)
    zy = _zscore(cy)
    try:
        dist, _ = fastdtw(zx, zy, dist=lambda a, b: abs(a - b))
        return float(dist / len(zx))
    except Exception:
        return float(np.linalg.norm(zx - zy) / np.sqrt(len(zx)))


def _find_column(df, name):
    """
    Case-insensitive search for a column name in a DataFrame.
    """
    if df is None:
        return None
    for c in df.columns:
        if c.strip().lower() == name.strip().lower():
            return c
    return None


def _rank_biserial(d):
    """
    Compute rank-biserial correlation effect size for paired Wilcoxon differences.
    """
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return 0.0
    abs_d = np.abs(nonzero)
    ranks = rankdata(abs_d, method='average')
    w_plus = np.sum(ranks[nonzero > 0])
    w_minus = np.sum(ranks[nonzero < 0])
    total = w_plus + w_minus
    return float((w_plus - w_minus) / total) if total > 0 else 0.0


def _adjust_holm(p_raws):
    """
    Adjust p-values using Holm step-down procedure.
    """
    if len(p_raws) <= 1:
        return [float(p) for p in p_raws]
    if multipletests is not None:
        try:
            _, p_adj, _, _ = multipletests(p_raws, method='holm')
            return [float(p) for p in p_adj]
        except Exception:
            pass
    m = len(p_raws)
    indexed = sorted(enumerate(p_raws), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        val = p * (m - rank_idx)
        running_max = max(running_max, val)
        adj[orig_idx] = min(1.0, running_max)
    return adj


def _build_subject_legend_dataframe():
    """
    Generate explanation table for per_subject.xlsx legend sheet.
    """
    data = [
        {"sezione": "summary_stats", "voce": "coppie metriche", "come leggerla": "Per ciascuna metrica (cosine, spearman, euclidean, dtw): media inter-soggetto, std campionaria, rank delle medie (1 = media migliore) e media dei rank intra-soggetto."},
        {"sezione": "per soggetto", "voce": "coppie [METRIC, rank_METRIC]", "come leggerla": "Per ogni soggetto, ogni metrica e affiancata dal relativo rango intra-target (1 = migliore per il soggetto). La prima metrica e cosine (criterio di validazione)."},
        {"sezione": "generale", "voce": "linee verticali", "come leggerla": "Ogni gruppo di metriche e separato visivamente da una linea verticale piu spessa."},
        {"sezione": "generale", "voce": "cautela", "come leggerla": "L'analisi esplorativa serve a identificare la coerenza delle dinamiche temporali tra biomarcatori e costrutti target."},
    ]
    return pd.DataFrame(data)


def _build_global_legend_dataframe():
    """
    Generate explanation table for global.xlsx legend sheet.
    """
    data = [
        {"foglio": "closest", "voce": "b_star_rank", "come leggerla": "Candidato piu vicino al riferimento per minor global_mean_rank (rango medio intra-soggetto). A parita, massima media continua."},
        {"foglio": "closest", "voce": "b_star_mean", "come leggerla": "Candidato con la media continua piu alta calcolata sull'intera popolazione (senza considerare i piazzamenti individuali)."},
        {"foglio": "closest", "voce": "rank_vs_mean_diverge", "come leggerla": "True se il vincitore per rango (b_star_rank) differisce dal vincitore per media continua (b_star_mean), segnalando possibili outlier."},
        {"foglio": "closest", "voce": "delta_mean_vs_second", "come leggerla": "Distacco empirico della media di b_star_rank rispetto al secondo classificato."},
        {"foglio": "closest", "voce": "n_b_star_better_vs_second", "come leggerla": "Numero di soggetti su n in cui b_star_rank supera individualmente il secondo classificato."},
        {"foglio": "wilcoxon", "voce": "median_d", "come leggerla": "Mediana delle differenze appaiate d_i = score(b_star_rank)_i - score(competitor)_i. Valori positivi indicano vantaggio di b_star_rank."},
        {"foglio": "wilcoxon", "voce": "p_raw vs p_holm", "come leggerla": "P-value esatto bilaterale del test di Wilcoxon a ranghi con segno (grezzo e corretto con procedura step-down di Holm intra-target)."},
        {"foglio": "wilcoxon", "voce": "final_status", "come leggerla": "'closest group' se p_holm >= 0.05 (distacco non statisticamente significativo); 'farther' se p_holm < 0.05 e median_d > 0."},
        {"foglio": "wilcoxon", "voce": "g1 / p_sign", "come leggerla": "Controlli diagnostici a destra: asimmetria di Fisher g1 e test dei segni binomiale esatto a due code (robusto contro violazioni di simmetria)."},
        {"foglio": "wilcoxon", "voce": "sub-table riepilogo", "come leggerla": "Tabella di sintesi sotto la principale: riporta p_holm_vs_second, n_in_closest_group e b_star_status ('clear winner' o 'closest group')."},
        {"foglio": "friedman", "voce": "q / df / p_friedman", "come leggerla": "Test omnibus di Friedman sui ranghi intra-soggetto. Valuta se esiste una differenza globale tra tutti i candidati del target."},
        {"foglio": "friedman", "voce": "kendall_w", "come leggerla": "Coefficiente di concordanza di Kendall (da 0 a 1) che misura l'accordo tra i soggetti nell'ordinamento dei candidati."},
    ]
    return pd.DataFrame(data)


# =============================================================================
# SINGLE-SUBJECT EVALUATION (OPTION 2)
# =============================================================================

def run_subject_evaluation():
    """
    Execute single-subject statistical evaluation and generate per_subject.xlsx.
    """
    results_root = _get_recordings_root()
    if not results_root.exists():
        print(f"Errore: Cartella RESULTS non trovata in {results_root}")
        return

    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS
    ])

    if not recordings:
        print("Nessuna registrazione valida trovata in RESULTS.")
        return

    print("================================================================================")
    print("      VALUTAZIONE PER SOGGETTO (COSINE, SPEARMAN, EUCLIDEAN, DTW)")
    print("================================================================================")
    print(f"Trovate {len(recordings)} registrazioni:")
    for r in recordings:
        print(f" - {r}")
    print("--------------------------------------------------------------------------------\n")

    eval_raw = str(EVALUATION_MODE).strip().lower()
    if 'spear' in eval_raw:
        eval_canonical = 'spearman_rho'
    elif 'euc' in eval_raw:
        eval_canonical = 'euclidean_distance'
    elif 'dtw' in eval_raw:
        eval_canonical = 'dtw_distance'
    else:
        eval_canonical = 'cosine'

    all_metrics = ['cosine', 'spearman_rho', 'euclidean_distance', 'dtw_distance']
    metrics_ordered = [eval_canonical] + [m for m in all_metrics if m != eval_canonical]

    subject_tables = {}
    subject_raw_rows = []

    for rec in recordings:
        rec_path = results_root / rec
        full_record_dir = rec_path / "FULL_RECORD"
        if not full_record_dir.is_dir():
            print(f"  [SKIP] {rec}: cartella FULL_RECORD non trovata.")
            continue

        subj_id = rec.split('_')[0].lower()
        inf_dir = full_record_dir / "INFERENCE"

        cl_files = glob.glob(str(full_record_dir / "1_cognitive_load" / f"*{subj_id}*.csv"))
        cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)

        att_files = glob.glob(str(full_record_dir / "2_attention" / f"*{subj_id}*.csv"))
        att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

        str_files = glob.glob(str(full_record_dir / "3_stress" / f"*{subj_id}*.csv"))
        str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)

        stew_files = glob.glob(str(inf_dir / f"*stew*{subj_id}*.csv")) if inf_dir.is_dir() else []
        stew_file = stew_files[0] if stew_files else None

        msd_files = glob.glob(str(inf_dir / f"*msd*{subj_id}*.csv")) if inf_dir.is_dir() else []
        msd_file = msd_files[0] if msd_files else None

        if not (cl_file and att_file and str_file and stew_file and msd_file):
            print(f"  [SKIP] {rec}: file necessari mancanti.")
            continue

        df_cl = pd.read_csv(cl_file)
        df_att = pd.read_csv(att_file)
        df_str = pd.read_csv(str_file)
        df_merged = _merge_norm_dataframes([df_cl, df_att, df_str])

        df_stew = pd.read_csv(stew_file)
        df_aligned_stew = _align_metrics(df_cl, df_stew)
        stew_pred = df_aligned_stew['PROB_CLASS_1']

        df_msd = pd.read_csv(msd_file)
        df_aligned_msd = _align_metrics(df_merged, df_msd)
        msd_pred = df_aligned_msd['PROB_CLASS_1']

        pm_stress_col = _find_column(df_merged, 'pm.stress.scaled')
        pm_att_col = _find_column(df_merged, 'pm.attention.scaled')

        pm_stress_series = df_merged[pm_stress_col] if pm_stress_col else pd.Series(dtype=float)
        pm_att_series = df_merged[pm_att_col] if pm_att_col else pd.Series(dtype=float)

        # 1. tsc.stew
        cands_stew = ["band.theta.avg", "ratio.tli.avg"]
        rows_stew = []
        for cand in cands_stew:
            col = _find_column(df_aligned_stew, cand)
            cseries = df_aligned_stew[col] if col else pd.Series(dtype=float)
            rows_stew.append({
                "target": "tsc.stew", "candidate": cand,
                "cosine": _calc_cosine(cseries, stew_pred),
                "spearman_rho": _calc_spearman(cseries, stew_pred),
                "euclidean_distance": _calc_euclidean(cseries, stew_pred),
                "dtw_distance": _calc_dtw(cseries, stew_pred),
            })

        # 2. pm.stress.scaled
        cands_stress = ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.bar.avg"]
        rows_pm_str = []
        for cand in cands_stress:
            col = _find_column(df_merged, cand)
            cseries = df_merged[col] if col else pd.Series(dtype=float)
            rows_pm_str.append({
                "target": "pm.stress.scaled", "candidate": cand,
                "cosine": _calc_cosine(cseries, pm_stress_series),
                "spearman_rho": _calc_spearman(cseries, pm_stress_series),
                "euclidean_distance": _calc_euclidean(cseries, pm_stress_series),
                "dtw_distance": _calc_dtw(cseries, pm_stress_series),
            })

        # 3. tsc.msd
        rows_msd = []
        for cand in cands_stress:
            col = _find_column(df_aligned_msd, cand)
            cseries = df_aligned_msd[col] if col else pd.Series(dtype=float)
            rows_msd.append({
                "target": "tsc.msd", "candidate": cand,
                "cosine": _calc_cosine(cseries, msd_pred),
                "spearman_rho": _calc_spearman(cseries, msd_pred),
                "euclidean_distance": _calc_euclidean(cseries, msd_pred),
                "dtw_distance": _calc_dtw(cseries, msd_pred),
            })

        # 4. stress_combined (derived target)
        rows_comb = []
        for i, cand in enumerate(cands_stress):
            rows_comb.append({
                "target": "stress_combined", "candidate": cand,
                "cosine": (rows_pm_str[i]["cosine"] + rows_msd[i]["cosine"]) / 2.0,
                "spearman_rho": (rows_pm_str[i]["spearman_rho"] + rows_msd[i]["spearman_rho"]) / 2.0,
                "euclidean_distance": (rows_pm_str[i]["euclidean_distance"] + rows_msd[i]["euclidean_distance"]) / 2.0,
                "dtw_distance": (rows_pm_str[i]["dtw_distance"] + rows_msd[i]["dtw_distance"]) / 2.0,
            })

        # 5. pm.attention.scaled
        cands_att = ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.ei.avg", "ratio.btr.avg"]
        rows_att = []
        for cand in cands_att:
            col = _find_column(df_merged, cand)
            cseries = df_merged[col] if col else pd.Series(dtype=float)
            rows_att.append({
                "target": "pm.attention.scaled", "candidate": cand,
                "cosine": _calc_cosine(cseries, pm_att_series),
                "spearman_rho": _calc_spearman(cseries, pm_att_series),
                "euclidean_distance": _calc_euclidean(cseries, pm_att_series),
                "dtw_distance": _calc_dtw(cseries, pm_att_series),
            })

        all_target_groups = [rows_stew, rows_pm_str, rows_msd, rows_comb, rows_att]
        sub_rows = []
        for grp in all_target_groups:
            cosines = [r["cosine"] for r in grp]
            spearmans = [r["spearman_rho"] for r in grp]
            euclideans = [r["euclidean_distance"] for r in grp]
            dtws = [r["dtw_distance"] for r in grp]

            r_cos = rankdata(-np.array(cosines), method='average')
            r_spear = rankdata(-np.array(spearmans), method='average')
            r_euc = rankdata(np.array(euclideans), method='average')
            r_dtw = rankdata(np.array(dtws), method='average')

            for i, r in enumerate(grp):
                r["rank_cosine"] = float(r_cos[i])
                r["rank_spearman_rho"] = float(r_spear[i])
                r["rank_euclidean_distance"] = float(r_euc[i])
                r["rank_dtw_distance"] = float(r_dtw[i])
                sub_rows.append(r)
                subject_raw_rows.append({"subject": subj_id, **r})

        ordered_subj_cols = ["target", "candidate"]
        for m in metrics_ordered:
            ordered_subj_cols.extend([m, f"rank_{m}"])
        subject_tables[subj_id] = pd.DataFrame(sub_rows)[ordered_subj_cols]
        print(f"  Elaborato soggetto: {subj_id} (19 coppie)")

    if not subject_tables:
        print("[WARNING] Nessun dato elaborato per i soggetti.")
        return

    # Build summary_stats across subjects
    df_all_subs = pd.DataFrame(subject_raw_rows)
    summary_rows = []

    for tg in TARGET_CANDIDATES:
        t_name = tg["target"]
        cands = tg["candidates"]

        t_stats = {}
        for c in cands:
            sub_m = df_all_subs[(df_all_subs["target"] == t_name) & (df_all_subs["candidate"] == c)]
            t_stats[c] = {
                "mean_cosine": float(sub_m["cosine"].mean()),
                "std_cosine": float(sub_m["cosine"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_cosine": float(sub_m["rank_cosine"].mean()),

                "mean_spearman_rho": float(sub_m["spearman_rho"].mean()),
                "std_spearman_rho": float(sub_m["spearman_rho"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_spearman_rho": float(sub_m["rank_spearman_rho"].mean()),

                "mean_euclidean_distance": float(sub_m["euclidean_distance"].mean()),
                "std_euclidean_distance": float(sub_m["euclidean_distance"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_euclidean_distance": float(sub_m["rank_euclidean_distance"].mean()),

                "mean_dtw_distance": float(sub_m["dtw_distance"].mean()),
                "std_dtw_distance": float(sub_m["dtw_distance"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_dtw_distance": float(sub_m["rank_dtw_distance"].mean()),
            }

        r_mean_cos = rankdata(-np.array([t_stats[c]["mean_cosine"] for c in cands]), method='average')
        r_mean_spear = rankdata(-np.array([t_stats[c]["mean_spearman_rho"] for c in cands]), method='average')
        r_mean_euc = rankdata(np.array([t_stats[c]["mean_euclidean_distance"] for c in cands]), method='average')
        r_mean_dtw = rankdata(np.array([t_stats[c]["mean_dtw_distance"] for c in cands]), method='average')

        ranks_map = {
            "cosine": r_mean_cos,
            "spearman_rho": r_mean_spear,
            "euclidean_distance": r_mean_euc,
            "dtw_distance": r_mean_dtw,
        }

        for idx, c in enumerate(cands):
            s = t_stats[c]
            row_dict = {
                "target": t_name,
                "candidate": c,
            }
            for m in metrics_ordered:
                row_dict[f"mean_{m}"] = s[f"mean_{m}"]
                row_dict[f"std_{m}"] = s[f"std_{m}"]
                row_dict[f"rank_{m}"] = float(ranks_map[m][idx])
                row_dict[f"mean_rank_{m}"] = s[f"mean_rank_{m}"]
            summary_rows.append(row_dict)

    ordered_summary_cols = ["target", "candidate"]
    for m in metrics_ordered:
        ordered_summary_cols.extend([f"mean_{m}", f"std_{m}", f"rank_{m}", f"mean_rank_{m}"])

    df_summary = pd.DataFrame(summary_rows)[ordered_summary_cols]
    df_legend = _build_subject_legend_dataframe()

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    out_xlsx = VALIDATION_DIR / "per_subject.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="summary_stats", index=False)
        for subj_id in sorted(subject_tables.keys()):
            subject_tables[subj_id].to_excel(writer, sheet_name=subj_id[:31], index=False)
        df_legend.to_excel(writer, sheet_name="legend", index=False)

    # Styling in openpyxl: highlight evaluation metric columns and thicker group separator borders
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Border, Side
        wb = openpyxl.load_workbook(out_xlsx)
        fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        font = Font(bold=True)
        sep_side = Side(style="medium")

        # summary_stats: highlight evaluation metric (col 3..6) and separators after candidate (col 2), metric 1 (col 6), metric 2 (col 10), metric 3 (col 14)
        if "summary_stats" in wb.sheetnames:
            ws_sum = wb["summary_stats"]
            for col_idx in [3, 4, 5, 6]:
                ws_sum.cell(row=1, column=col_idx).fill = fill
                ws_sum.cell(row=1, column=col_idx).font = font
            for col_idx in [2, 6, 10, 14]:
                for r in range(1, ws_sum.max_row + 1):
                    c = ws_sum.cell(row=r, column=col_idx)
                    cur = c.border
                    c.border = Border(
                        left=cur.left if cur else Side(),
                        right=sep_side,
                        top=cur.top if cur else Side(),
                        bottom=cur.bottom if cur else Side(),
                    )

        # subject sheets: highlight evaluation metric (col 3, 4) and separators after candidate (col 2), and each metric pair (col 4, 6, 8)
        for sheet_name in wb.sheetnames:
            if sheet_name in ("summary_stats", "legend"):
                continue
            ws = wb[sheet_name]
            for col_idx in [3, 4]:
                ws.cell(row=1, column=col_idx).fill = fill
                ws.cell(row=1, column=col_idx).font = font
            for col_idx in [2, 4, 6, 8]:
                for r in range(1, ws.max_row + 1):
                    c = ws.cell(row=r, column=col_idx)
                    cur = c.border
                    c.border = Border(
                        left=cur.left if cur else Side(),
                        right=sep_side,
                        top=cur.top if cur else Side(),
                        bottom=cur.bottom if cur else Side(),
                    )
        wb.save(out_xlsx)
    except Exception as exc:
        print(f"[WARNING] Errore styling openpyxl in per_subject.xlsx: {exc}")

    print(f"\n[OK] File generato con successo: {out_xlsx}")


# =============================================================================
# GLOBAL EVALUATION (OPTION 3)
# =============================================================================

def run_global_evaluation():
    """
    Execute global group-level statistical evaluation and generate global.xlsx.
    """
    per_subj_xlsx = VALIDATION_DIR / "per_subject.xlsx"
    if not per_subj_xlsx.is_file():
        print(f"[INFO] {per_subj_xlsx} non trovato. Avvio calcolo per soggetto...")
        run_subject_evaluation()

    if not per_subj_xlsx.is_file():
        print(f"[ERRORE] Impossibile trovare o generare {per_subj_xlsx}.")
        return

    print("================================================================================")
    print("      VALUTAZIONE GLOBALE (CLOSEST B*, WILCOXON + HOLM, FRIEDMAN)")
    print("================================================================================")

    xls = pd.ExcelFile(per_subj_xlsx)
    subject_sheets = [s for s in xls.sheet_names if s not in ("summary_stats", "legend")]
    n_subjects = len(subject_sheets)

    all_data = []
    for s in subject_sheets:
        df_s = pd.read_excel(xls, sheet_name=s)
        df_s["subject"] = s
        all_data.append(df_s)

    df_all = pd.concat(all_data, ignore_index=True)

    closest_rows = []
    wilcoxon_rows = []
    friedman_rows = []
    closest_summary_rows = []

    eval_m = str(EVALUATION_MODE).strip().lower()
    mean_metric_col = f"mean_{eval_m}"
    delta_metric_col = "delta_mean_vs_second"

    for tg_info in TARGET_CANDIDATES:
        target_name = tg_info["target"]
        candidates = tg_info["candidates"]
        is_derived = tg_info["derived"]
        k = len(candidates)

        df_target = df_all[df_all["target"] == target_name]

        # Aggregate descriptives per candidate
        cand_stats = []
        for cand in candidates:
            sub_c = df_target[df_target["candidate"] == cand]
            cos_vals = sub_c["cosine"].to_numpy(dtype=float)
            rank_vals = sub_c["rank_cosine"].to_numpy(dtype=float)

            cand_stats.append({
                "candidate": cand,
                "mean_cosine": float(np.mean(cos_vals)),
                "median_cosine": float(np.median(cos_vals)),
                "global_mean_rank": float(np.mean(rank_vals)),
                "cos_array": cos_vals,
                "rank_array": rank_vals,
            })

        # B* = lowest global_mean_rank; tie-breaker: highest mean_cosine
        sorted_cands = sorted(cand_stats, key=lambda x: (x["global_mean_rank"], -x["mean_cosine"]))
        b_star = sorted_cands[0]
        second = sorted_cands[1] if len(sorted_cands) > 1 else sorted_cands[0]

        best_by_mean_cosine = max(cand_stats, key=lambda x: x["mean_cosine"])["candidate"]
        rank_vs_mean_diverge = bool(b_star["candidate"] != best_by_mean_cosine)

        # Friedman test on intra-subject ranks
        rank_matrix = [c["rank_array"] for c in cand_stats]
        try:
            stat_f, p_f = friedmanchisquare(*rank_matrix)
            q_stat = float(stat_f)
            p_friedman = float(p_f)
        except Exception:
            q_stat = 0.0
            p_friedman = 1.0

        df_f = k - 1
        denom_w = n_subjects * (k - 1)
        kendall_w = float(q_stat / denom_w) if denom_w > 0 else 0.0

        for c in cand_stats:
            friedman_rows.append({
                "target": target_name,
                "candidate": c["candidate"],
                "global_mean_rank": c["global_mean_rank"],
                "is_b_star_rank": bool(c["candidate"] == b_star["candidate"]),
                "q": q_stat,
                "df": df_f,
                "p_friedman": p_friedman,
                "kendall_w": kendall_w,
            })

        # Wilcoxon tests: B* vs competitors
        competitors = [c for c in cand_stats if c["candidate"] != b_star["candidate"]]
        target_wilcoxon_records = []
        p_raw_list = []

        for comp in competitors:
            d = b_star["cos_array"] - comp["cos_array"]
            n_nonzero = int(np.sum(d != 0))
            n_zeri = int(np.sum(d == 0))
            n_better = int(np.sum(d > 0))
            med_d = float(np.median(d)) if len(d) > 0 else 0.0
            g1 = float(skew(d)) if len(d) > 2 else 0.0

            if n_nonzero > 0:
                p_sign = float(binomtest(n_better, n_nonzero, 0.5, alternative='two-sided').pvalue)
            else:
                p_sign = 1.0

            r_rb = _rank_biserial(d)

            if n_nonzero == 0:
                w_stat = 0.0
                p_raw = 1.0
            else:
                try:
                    res_w = wilcoxon(d, zero_method="wilcox", method="exact", alternative="two-sided")
                    w_stat = float(res_w.statistic)
                    p_raw = float(res_w.pvalue)
                except Exception:
                    try:
                        res_w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                        w_stat = float(res_w.statistic)
                        p_raw = float(res_w.pvalue)
                    except Exception:
                        w_stat = 0.0
                        p_raw = 1.0

            p_raw_list.append(p_raw)
            target_wilcoxon_records.append({
                "target": target_name,
                "b_star": b_star["candidate"],
                "competitor": comp["candidate"],
                "n": n_subjects,
                "mean_b_star": b_star["mean_cosine"],
                "mean_competitor": comp["mean_cosine"],
                "median_d": med_d,
                "n_b_star_better": n_better,
                "n_zeri": n_zeri,
                "w": w_stat,
                "p_raw": p_raw,
                "rank_biserial_r": r_rb,
                "g1": g1,
                "p_sign": p_sign,
            })

        # Holm adjustment
        p_holm_list = _adjust_holm(p_raw_list)

        n_closest_competitors = 0
        p_holm_vs_second = 1.0

        for idx, rec in enumerate(target_wilcoxon_records):
            p_h = p_holm_list[idx]
            rec["p_holm"] = p_h

            if rec["competitor"] == second["candidate"]:
                p_holm_vs_second = p_h

            if p_h >= 0.05:
                rec["final_status"] = "closest group"
                n_closest_competitors += 1
            else:
                if rec["median_d"] > 0:
                    rec["final_status"] = "farther"
                else:
                    rec["final_status"] = "farther (median_d <= 0 anomaly)"

            # Order: target, b_star, competitor, n, mean_b_star, mean_competitor | median_d, n_b_star_better, n_zeri, w, p_raw, p_holm, final_status, <> | g1, p_sign
            wilcoxon_rows.append({
                "target": rec["target"],
                "b_star": rec["b_star"],
                "competitor": rec["competitor"],
                "n": rec["n"],
                "mean_b_star": rec["mean_b_star"],
                "mean_competitor": rec["mean_competitor"],
                "median_d": rec["median_d"],
                "n_b_star_better": rec["n_b_star_better"],
                "n_zeri": rec["n_zeri"],
                "w": rec["w"],
                "p_raw": rec["p_raw"],
                "p_holm": rec["p_holm"],
                "final_status": rec["final_status"],
                "": "",  # empty column <>
                "g1": rec["g1"],
                "p_sign": rec["p_sign"],
            })

        n_in_closest_group = 1 + n_closest_competitors
        b_star_status = "clear winner" if n_closest_competitors == 0 else "closest group"

        d_second = b_star["cos_array"] - second["cos_array"]
        n_better_vs_second = int(np.sum(d_second > 0))
        delta_vs_second = b_star["mean_cosine"] - second["mean_cosine"]

        closest_rows.append({
            "target": target_name,
            "b_star_rank": b_star["candidate"],
            mean_metric_col: b_star["mean_cosine"],
            "global_mean_rank": b_star["global_mean_rank"],
            "b_star_mean": best_by_mean_cosine,
            "rank_vs_mean_diverge": rank_vs_mean_diverge,
            "second": second["candidate"],
            delta_metric_col: delta_vs_second,
            "n_b_star_better_vs_second": n_better_vs_second,
        })

        closest_summary_rows.append({
            "target": target_name,
            "b_star_rank": b_star["candidate"],
            "second": second["candidate"],
            "p_holm_vs_second": p_holm_vs_second,
            "n_in_closest_group": n_in_closest_group,
            "b_star_status": b_star_status,
        })

    df_closest = pd.DataFrame(closest_rows)
    df_wilcoxon = pd.DataFrame(wilcoxon_rows)
    df_friedman = pd.DataFrame(friedman_rows)
    df_legend = _build_global_legend_dataframe()

    out_xlsx = VALIDATION_DIR / "global.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_closest.to_excel(writer, sheet_name="closest", index=False)
        df_wilcoxon.to_excel(writer, sheet_name="wilcoxon", index=False)
        df_friedman.to_excel(writer, sheet_name="friedman", index=False)
        df_legend.to_excel(writer, sheet_name="legend", index=False)

    # Styling in openpyxl: vertical separator borders in sheet closest and wilcoxon
    try:
        import openpyxl
        from openpyxl.styles import Border, Side, Font, PatternFill
        wb = openpyxl.load_workbook(out_xlsx)
        sep_side = Side(style="medium")

        # 1. Closest sheet: separator after rank_vs_mean_diverge (col 6)
        if "closest" in wb.sheetnames:
            ws_cl = wb["closest"]
            for r in range(1, ws_cl.max_row + 1):
                cell = ws_cl.cell(row=r, column=6)
                cur = cell.border
                cell.border = Border(
                    left=cur.left if cur else Side(),
                    right=sep_side,
                    top=cur.top if cur else Side(),
                    bottom=cur.bottom if cur else Side(),
                )

        # 2. Wilcoxon sheet: vertical borders on main table + sub-table below
        if "wilcoxon" in wb.sheetnames:
            ws_w = wb["wilcoxon"]
            main_rows_count = len(wilcoxon_rows) + 1  # 1 header + data rows

            # Border at left of median_d (col 6 right border) and border after empty column <> (col 14 right border)
            for r in range(1, main_rows_count + 1):
                # col 6 (mean_competitor)
                c6 = ws_w.cell(row=r, column=6)
                cur6 = c6.border
                c6.border = Border(
                    left=cur6.left if cur6 else Side(),
                    right=sep_side,
                    top=cur6.top if cur6 else Side(),
                    bottom=cur6.bottom if cur6 else Side(),
                )
                # col 14 (empty column <>)
                c14 = ws_w.cell(row=r, column=14)
                cur14 = c14.border
                c14.border = Border(
                    left=cur14.left if cur14 else Side(),
                    right=sep_side,
                    top=cur14.top if cur14 else Side(),
                    bottom=cur14.bottom if cur14 else Side(),
                )

            # Sub-table under main table, separated by 1 blank row
            start_row = main_rows_count + 2
            sub_headers = ["target", "b_star_rank", "second", "p_holm_vs_second", "n_in_closest_group", "b_star_status"]
            hdr_font = Font(bold=True)
            hdr_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")

            for c_idx, h in enumerate(sub_headers, start=1):
                cell = ws_w.cell(row=start_row, column=c_idx, value=h)
                cell.font = hdr_font
                cell.fill = hdr_fill

            for r_offset, r_data in enumerate(closest_summary_rows, start=1):
                for c_idx, h in enumerate(sub_headers, start=1):
                    ws_w.cell(row=start_row + r_offset, column=c_idx, value=r_data[h])

        wb.save(out_xlsx)
    except Exception as exc:
        print(f"[WARNING] Errore styling openpyxl in global.xlsx: {exc}")

    print(f"\n[OK] Valutazione globale completata e salvata in: {out_xlsx}")


# CURVE VISUALIZATION (OPTION 1)
# =============================================================================

def _curve_metric_from_filename(filename):
    """
    Map metric file name substring to corresponding canonical biomarker token.
    """
    fname = os.path.basename(filename).lower()
    if 'load' in fname:   return 'tli'
    if 'stress' in fname: return 'bar'
    if 'attention' in fname: return 'ei'
    return None



import tkinter as tk
from tkinter import ttk

class InteractiveCurveComparisonApp:
    """
    Interactive Tkinter application for multi-modal EEG, Emotiv, and TSception curve inspection.
    """
    def __init__(self, base_dir, plotter, task_payloads):
        self.base_dir = base_dir
        self.plotter = plotter
        self.task_payloads = task_payloads
        
        order_pref = ['stroop', 'sart', 'arithmetic', 'baseline', 'nextmind', 'nextmind_calibration', 'vise_challenge']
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
        self.split_nextmind_var = tk.BooleanVar(value=not getattr(cst, 'PLOT_NEXTMIND_AS_SINGLE_PLOT', True))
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

        # Inner frame containing checkboxes
        left_panel = tk.Frame(left_canvas)
        left_canvas_window = left_canvas.create_window((0, 0), window=left_panel, anchor='nw')

        def _on_left_frame_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox('all'))

        def _on_canvas_configure(event):
            left_canvas.itemconfig(left_canvas_window, width=event.width)

        left_panel.bind('<Configure>', _on_left_frame_configure)
        left_canvas.bind('<Configure>', _on_canvas_configure)

        # Mouse wheel scrolling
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
            short_text = col.split('.')[-1]
            c_var = self._add_checkbox(task, child_eq_frame, short_text, col, 'eeg_quality', None, indent=False, side='left')
            child_eq_vars.append(c_var)
            
        def make_eq_toggle(pv, cvs):
            def _toggle(*args):
                if not pv.get():
                    for cv in cvs: cv.set(False)
            return _toggle
        parent_eq_var.trace_add('write', make_eq_toggle(parent_eq_var, child_eq_vars))
            
        # Control frame for trend method dropdown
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

        if 'nextmind' in task.lower() or 'vise' in task.lower() or 'calib' in task.lower():
            tk.Checkbutton(ctrl_frame, text="Separa Calibrazione / Vise", variable=self.split_nextmind_var, font=("Arial", 9),
                           command=self._on_split_nextmind_changed).pack(side='left', padx=(10, 5))

        # SSA N_COMPONENTS slider (hidden by default)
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
                if name not in groups: groups[name] = {}
                groups[name][ch] = (col, mk)
            elif len(parts) == 2:
                name = parts[1].lower()
                if name not in groups: groups[name] = {}
                groups[name]['avg'] = (col, mk)
        
        sorted_names = sorted(groups.keys(), key=lambda x: order_keys.index(x) if x in order_keys else 999)
        
        for name in sorted_names:
            grp = groups[name]
            if 'avg' in grp:
                col, mk = grp['avg']
                parent_var = self._add_checkbox(task, parent, col, col, cat_prefix, mk, indent=False)
                
                other_channels = [ch for ch in sorted(grp.keys()) if ch != 'avg']
                child_vars = []
                if other_channels:
                    child_frame = tk.Frame(parent)
                    child_frame.pack(fill='x', padx=(20, 0))
                    for ch in other_channels:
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
            else:
                for ch in sorted(grp.keys()):
                    c_col, c_mk = grp[ch]
                    self._add_checkbox(task, parent, c_col, c_col, cat_prefix, c_mk, indent=False)

    def _filter_by_task_bounds(self, df, time_col, task_bounds):
        if df is None or df.empty or not task_bounds or time_col not in df.columns:
            return df

        ts_abs = pd.to_numeric(df[time_col], errors='coerce')
        if hasattr(self.plotter, '_bounds_mask'):
            mask = self.plotter._bounds_mask(ts_abs, task_bounds)
        else:
            bounds = task_bounds or []
            if bounds:
                t_start = min(s for s, _ in bounds)
                t_end = max(e for _, e in bounds)
                mask = (ts_abs >= t_start) & (ts_abs <= t_end)
            else:
                mask = pd.Series(True, index=df.index)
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
        ax.xaxis.set_major_locator(ticker.LinearLocator(numticks=5))
        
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

            # Propagate selection to all other tasks
            for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                if ot != task and ocat == category and ovid == value_id:
                    ovar.set(new_val)

            # Global mutual exclusion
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
        
        # Remove stale cursor to avoid detached hover tooltips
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
                raw_file = self.plotter._find_raw_eeg_file(records_dir) if hasattr(self, 'plotter') and hasattr(self.plotter, '_find_raw_eeg_file') else None
                if raw_file:
                    df_raw = self.plotter._load_raw_eeg_df(raw_file) if hasattr(self, 'plotter') and hasattr(self.plotter, '_load_raw_eeg_df') else None
                    if df_raw is not None and not df_raw.empty and 'Timestamp' in df_raw.columns:
                        task_bounds = self.plotter._get_task_marker_bounds(task) if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds') else None
                        if task_bounds:
                            df_task_raw = self._filter_by_task_bounds(df_raw, 'Timestamp', task_bounds)
                        else:
                            df_task_raw = df_raw

                        if not df_task_raw.empty:
                            for col in selected_eq:
                                matched_col = next((c for c in df_task_raw.columns if c.lower() == col.lower()), None)
                                if matched_col:
                                    vals = pd.to_numeric(df_task_raw[matched_col], errors='coerce')
                                    if col.upper() == 'EQ.OVERALL':
                                        y_vals = vals / 100.0
                                    else:
                                        y_vals = np.where(vals > 4.0, vals / 100.0, vals / 4.0)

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
                        target_col_name = 'PROB_CLASS_1' if (prob_class_1_val and 'PROB_CLASS_1' in df_net.columns) else ('PROB_CLASS_1_PROCESSED' if (prob_class_1_val and 'PROB_CLASS_1_PROCESSED' in df_net.columns) else 'PREDICTION')
                        pred_col = next((c for c in df_net.columns if c.upper() == target_col_name.upper()), None)
                        if not pred_col and prob_class_1_val:
                            pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            use_prob = prob_class_1_val and (pred_col.upper() in ('PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED'))
                            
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
        split_nm = self.split_nextmind_var.get()
        visible_tasks = []
        for task in self.tasks_ordered:
            t_low = task.lower()
            is_bl = 'baseline' in t_low
            if is_bl and not self.show_baseline_var.get():
                continue
            
            is_nm_unified = (t_low == 'nextmind')
            is_nm_split = ('calibration' in t_low or 'calibrazione' in t_low or 'vise' in t_low)
            
            if is_nm_unified and split_nm:
                continue
            if is_nm_split and not split_nm:
                continue
                
            visible_tasks.append(task)
        
        current_tabs = self.notebook.tabs()
        for tab in current_tabs:
            self.notebook.forget(tab)
            
        for task in visible_tasks:
            display_title = task.upper()
            m_tr = re.search(r"_(\d+)$", task)
            trial_suffix = f" {m_tr.group(1)}" if m_tr else ""
            if 'calibration' in task.lower():
                display_title = f"CALIBRAZIONE{trial_suffix}"
            elif 'vise' in task.lower():
                display_title = f"VISE CHALLENGE{trial_suffix}"
            self.notebook.add(self.task_tabs[task], text=display_title)
        self.notebook.add(self.settings_tab, text="SETTINGS")

    def _on_show_baseline_tab_changed(self):
        self._update_notebook_tabs()

    def _on_split_nextmind_changed(self):
        self._update_notebook_tabs()
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _create_settings_tab(self):
        self.settings_tab = tk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text="SETTINGS")
        settings_tab = self.settings_tab
        
        # Statistics display toggle checkbox
        stats_frame = tk.LabelFrame(settings_tab, text="Visualizzazione Curve & Metriche", padx=10, pady=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        cb_stats = tk.Checkbutton(stats_frame, text="Mostra statistiche di confronto (Spearman, Pearson, DTW, RMSE)", 
                                  variable=self.show_stats_var, command=self._on_show_stats_changed)
        cb_stats.pack(anchor='w')
        
        cb_baseline = tk.Checkbutton(stats_frame, text="Mostra scheda Baseline", 
                                     variable=self.show_baseline_var, command=self._on_show_baseline_tab_changed)
        cb_baseline.pack(anchor='w')

        cb_split_nm = tk.Checkbutton(stats_frame, text="Separa NextMind per singolo task (Calibrazione / Vise Challenge)",
                                     variable=self.split_nextmind_var, command=self._on_split_nextmind_changed)
        cb_split_nm.pack(anchor='w')

        # Summary constants highlight box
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

        # Load persisted analysis settings from disk, falling back to current global constants.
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
    """
    Launch interactive curve comparison UI for a selected session.
    """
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
# EEG REPORT GENERATION PER SUBJECT (OPTION 4)
# =============================================================================

def _find_subject_records_dir(rec, results_root):
    """
    Locate corresponding RECORDS directory for a subject recording folder.
    """
    candidate = results_root.parent / "RECORDS" / rec
    if candidate.is_dir():
        return candidate
    candidate = BASE_DIR / "RECORDS" / rec
    if candidate.is_dir():
        return candidate
    return None


def _parse_delimited_blocks(csv_path):
    """
    Parse CSV files where distinct runs/sessions are delimited by lines starting with '========'.
    """
    if not csv_path or not Path(csv_path).is_file():
        return []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    if not lines:
        return []
    header = lines[0].strip()
    blocks = []
    current_lines = []
    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith("========"):
            if current_lines:
                blocks.append(current_lines)
                current_lines = []
        elif stripped:
            current_lines.append(stripped)
    if current_lines:
        blocks.append(current_lines)

    import io
    dfs = []
    for blk in blocks:
        csv_data = header + "\n" + "\n".join(blk)
        dfs.append(pd.read_csv(io.StringIO(csv_data)))
    return dfs


def _load_task_eeg(task_dir):
    """
    Load non-normative EEG feature series across cognitive load, attention, and stress subfolders.
    """
    if not task_dir or not task_dir.is_dir():
        return pd.DataFrame()
    dfs = []
    for sub in ["1_cognitive_load", "2_attention", "3_stress"]:
        sub_dir = task_dir / sub
        if not sub_dir.is_dir():
            continue
        csvs = [f for f in sub_dir.glob("*.csv") if not f.stem.endswith("_norm") and "stats" not in f.stem]
        if csvs:
            df = pd.read_csv(csvs[0])
            keep_cols = ["epoch_idx", "start_timestamp"] + [c for c in df.columns if c.endswith(".avg") or c.endswith("avg")]
            keep_cols = [c for c in keep_cols if c in df.columns]
            dfs.append(df[keep_cols])
    if not dfs:
        return pd.DataFrame()
    res = dfs[0]
    for d in dfs[1:]:
        on_cols = [c for c in ["epoch_idx", "start_timestamp"] if c in res.columns and c in d.columns]
        overlap_cols = [c for c in d.columns if c in res.columns and c not in on_cols]
        d_clean = d.drop(columns=overlap_cols)
        res = pd.merge(res, d_clean, on=on_cols, how="outer")
    return res.sort_values("start_timestamp")


def _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start=None, t_end=None):
    """
    Compute mean, sample standard deviation, and epoch count for requested biomarkers within an optional time window.
    """
    rows = []
    if df_eeg.empty or (t_start is not None and t_end is not None and (pd.isna(t_start) or pd.isna(t_end))):
        for bm in selected_biomarkers:
            rows.append({"Metric": bm, "Mean": np.nan, "Std": np.nan, "N": 0})
        return pd.DataFrame(rows)

    df_sub = df_eeg
    if t_start is not None and t_end is not None:
        mask = (df_eeg["start_timestamp"] >= t_start) & (df_eeg["start_timestamp"] <= t_end)
        if mask.sum() > 0:
            df_sub = df_eeg[mask]
        else:
            mid = (t_start + t_end) / 2.0
            idx = (df_eeg["start_timestamp"] - mid).abs().idxmin()
            df_sub = df_eeg.loc[[idx]]

    col_map = {c.lower(): c for c in df_sub.columns}
    for bm in selected_biomarkers:
        col = col_map.get(bm.lower())
        if col is not None:
            vals = pd.to_numeric(df_sub[col], errors="coerce").dropna()
            mean_val = float(vals.mean()) if not vals.empty else np.nan
            std_val = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
            n_val = int(len(vals))
        else:
            mean_val = np.nan
            std_val = np.nan
            n_val = 0
        rows.append({"Metric": bm, "Mean": mean_val, "Std": std_val, "N": n_val})
    return pd.DataFrame(rows)


def _parse_vise_action_triggers(onset_time, raw_json, error_count):
    """
    Parse selectionTriggers JSON for a single Vise Challenge action.
    Returns:
        corr_cnt (int): number of correct triggers
        wrong_cnt (int): number of wrong triggers
        m (float): mean of intervals between correct triggers
        s (float): std of intervals between correct triggers
        n (int): number of intervals
        discrete_intervals (list): list of tuples ('interval_01', d0), ('interval_12', d1), ...
    """
    err = int(error_count) if pd.notna(error_count) else 0
    if not raw_json or not isinstance(raw_json, str) or str(raw_json).strip() in ("", "nan"):
        return 0, err, np.nan, np.nan, 0, []
    try:
        data = json.loads(raw_json)
        if not data:
            return 0, err, np.nan, np.nan, 0, []

        correct_ts = [float(item["timestampUnix"]) for item in data if item.get("isCorrect") is True and "timestampUnix" in item]
        wrong_cnt = sum(1 for item in data if item.get("isCorrect") is False)
        if wrong_cnt == 0 and err > 0:
            wrong_cnt = err
        corr_cnt = len(correct_ts)

        deltas = []
        discrete_intervals = []
        if correct_ts:
            d0 = float(correct_ts[0] - onset_time)
            deltas.append(d0)
            discrete_intervals.append(("interval_01", d0))
            for i in range(1, len(correct_ts)):
                d = float(correct_ts[i] - correct_ts[i - 1])
                deltas.append(d)
                discrete_intervals.append((f"interval_{i}{i+1}", d))

        if deltas:
            m = float(np.mean(deltas))
            s = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
            n = len(deltas)
        else:
            m, s, n = np.nan, np.nan, 0

        return corr_cnt, wrong_cnt, m, s, n, discrete_intervals
    except Exception:
        return 0, err, np.nan, np.nan, 0, []


def _calc_pooled_stats(subj_stats_list):
    """
    Compute pooled mean and standard deviation across subjects using Method 2 (Law of Total Variance).
    subj_stats_list: list of tuples: (mean_i, std_i, n_i)
    """
    valid = []
    for item in subj_stats_list:
        if len(item) == 2:
            m, s = item[0], item[1]
            n = 1
        else:
            m, s, n = item[0], item[1], item[2]
        if pd.notna(m):
            valid.append({
                "m": float(m),
                "s": float(s) if pd.notna(s) else np.nan,
                "n": int(n) if (pd.notna(n) and int(n) > 0) else 1
            })

    if not valid:
        return np.nan, np.nan

    N = len(valid)
    if N == 1:
        return valid[0]["m"], valid[0]["s"]

    # Check if this metric is a pure scalar count without within-subject std (s is NaN for all)
    all_s_nan = all(np.isnan(v["s"]) for v in valid)
    if all_s_nan:
        vals = [v["m"] for v in valid]
        mean_macro = float(np.mean(vals))
        std_sample = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        return mean_macro, std_sample

    total_n = sum(v["n"] for v in valid)
    if total_n == 0:
        return np.nan, np.nan

    # 1. Grand Mean (weighted by n_i)
    grand_mean = sum(v["n"] * v["m"] for v in valid) / total_n

    # 2. Within-subject variance
    sum_df_within = sum(v["n"] - 1 for v in valid if not np.isnan(v["s"]))
    if sum_df_within > 0:
        ss_within = sum((v["n"] - 1) * (v["s"] ** 2) for v in valid if not np.isnan(v["s"]))
        var_within = ss_within / sum_df_within
    else:
        var_within = 0.0

    # 3. Between-subject variance
    var_between = sum(v["n"] * ((v["m"] - grand_mean) ** 2) for v in valid) / total_n

    var_total = var_within + var_between
    pooled_std = float(np.sqrt(var_total))
    return float(grand_mean), pooled_std


def _append_table_to_sheet(ws, start_row, df_data, title=None):
    """
    Append formatted 3-column table (Metric | Mean | Std) to an openpyxl worksheet, returning next starting row.
    Column D stores N (hidden from view).
    """
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    row = start_row
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_title = Font(name="Calibri", size=11, bold=True, color="1F497D")
    font_regular = Font(name="Calibri", size=11)
    fill_header = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    border_thin = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    if title:
        ws.cell(row=row, column=1, value=title).font = font_title
        row += 1

    headers = ["Metric", "Mean", "Std"]
    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=row, column=col_idx, value=h)
        cell.font = font_bold
        cell.fill = fill_header
        cell.alignment = Alignment(horizontal="center" if col_idx > 1 else "left")
        cell.border = border_thin

    # Hidden column 4 header
    c_n = ws.cell(row=row, column=4, value="N")
    c_n.font = font_bold

    row += 1

    if df_data is not None and not df_data.empty:
        for _, r in df_data.iterrows():
            metric_name = str(r["Metric"])
            c1 = ws.cell(row=row, column=1, value=metric_name)
            c1.font = font_regular
            c1.border = border_thin

            m_val = r["Mean"]
            c2 = ws.cell(row=row, column=2)
            c2.font = font_regular
            c2.border = border_thin
            c2.alignment = Alignment(horizontal="right")
            if pd.isna(m_val):
                c2.value = "N/A"
            elif isinstance(m_val, (int, np.integer)) or (isinstance(m_val, float) and m_val.is_integer() and (metric_name.endswith("_count") or metric_name.endswith("_sum"))):
                c2.value = int(m_val)
                c2.number_format = "0"
            else:
                c2.value = float(m_val)
                c2.number_format = "0.0000"

            s_val = r["Std"]
            c3 = ws.cell(row=row, column=3)
            c3.font = font_regular
            c3.border = border_thin
            c3.alignment = Alignment(horizontal="right")
            if pd.isna(s_val):
                c3.value = "N/A"
            else:
                c3.value = float(s_val)
                c3.number_format = "0.0000"

            n_val = r.get("N", np.nan)
            c4 = ws.cell(row=row, column=4)
            if pd.notna(n_val):
                c4.value = int(n_val)

            row += 1

    ws.column_dimensions["D"].hidden = True
    return row


def _autofit_columns(ws):
    """
    Adjust worksheet column dimensions according to maximum text length.
    """
    from openpyxl.utils import get_column_letter
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        if col_letter == "D":
            continue
        max_len = 0
        for cell in col:
            val_str = str(cell.value or "")
            if len(val_str) > max_len:
                max_len = len(val_str)
        ws.column_dimensions[col_letter].width = max(max_len + 3, 16)


def _build_subject_workbook(rec, rec_results_dir, rec_records_dir, selected_biomarkers):
    """
    Build multi-sheet openpyxl Workbook containing task-level summaries, calibration and assembly metrics.
    """
    import openpyxl

    wb = openpyxl.Workbook()
    default_sheet = wb.active
    wb.remove(default_sheet)

    ar_dir = rec_results_dir / "TASK_RECORD" / "ANALYSIS_RES"
    if not ar_dir.is_dir():
        return None

    df_im = pd.DataFrame()
    if rec_records_dir:
        im_files = list(rec_records_dir.glob("*_intervalMarker.csv"))
        if im_files:
            try:
                df_im = pd.read_csv(im_files[0])
            except Exception:
                pass

    all_task_dirs = [d for d in ar_dir.iterdir() if d.is_dir()]

    # 1. Baseline (Valori assoluti)
    bl_dir = next((d for d in all_task_dirs if "baseline" in d.name.lower()), None)
    if bl_dir:
        df_eeg = _load_task_eeg(bl_dir)
        t_start, t_end = None, None
        if not df_im.empty and "type" in df_im.columns:
            m = df_im[df_im["type"].astype(str).str.lower().str.contains("baseline")]
            if not m.empty:
                t_start = float(m.iloc[0]["timestamp"])
                t_end = t_start + float(m.iloc[0]["duration"])
        df_summary = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start, t_end)
        ws = wb.create_sheet(title="baseline")
        _append_table_to_sheet(ws, 1, df_summary)
        _autofit_columns(ws)

    # 2. Standard cognitive tasks: sart, stroop, arithmetic
    for task_name in ["sart", "stroop", "arithmetic"]:
        t_dir = next((d for d in all_task_dirs if task_name in d.name.lower()), None)
        if not t_dir:
            continue
        df_eeg = _load_task_eeg(t_dir)
        t_start, t_end = None, None
        if not df_im.empty and "type" in df_im.columns:
            m = df_im[df_im["type"].astype(str).str.lower().str.contains(task_name)]
            if not m.empty:
                t_start = float(m.iloc[0]["timestamp"])
                t_end = t_start + float(m.iloc[0]["duration"])
        df_summary = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start, t_end)

        rt_mean, rt_std, rt_n = np.nan, np.nan, 0
        corr_cnt, err_cnt, to_cnt = 0, 0, 0
        if rec_records_dir:
            behav_file = rec_records_dir / f"{task_name}_results.csv"
            if behav_file.is_file():
                try:
                    df_b = pd.read_csv(behav_file)
                    valid_resp = df_b[df_b["isTimeout"].astype(str).str.lower() == "false"] if "isTimeout" in df_b.columns else df_b
                    rts = pd.to_numeric(valid_resp["reactionTime"], errors="coerce").dropna()
                    rt_mean = float(rts.mean()) if not rts.empty else np.nan
                    rt_std = float(rts.std(ddof=1)) if len(rts) > 1 else (0.0 if len(rts) == 1 else np.nan)
                    rt_n = len(rts)

                    corr_cnt = int((df_b["isCorrect"].astype(str).str.lower() == "true").sum()) if "isCorrect" in df_b.columns else 0
                    to_cnt = int((df_b["isTimeout"].astype(str).str.lower() == "true").sum()) if "isTimeout" in df_b.columns else 0
                    err_cnt = int(((df_b["isCorrect"].astype(str).str.lower() == "false") & (df_b["isTimeout"].astype(str).str.lower() == "false")).sum()) if ("isCorrect" in df_b.columns and "isTimeout" in df_b.columns) else 0
                except Exception:
                    pass

        extra_rows = pd.DataFrame([
            {"Metric": "reactionTime", "Mean": rt_mean, "Std": rt_std, "N": rt_n},
            {"Metric": "correct_responses_count", "Mean": corr_cnt, "Std": np.nan, "N": 1},
            {"Metric": "error_responses_count", "Mean": err_cnt, "Std": np.nan, "N": 1},
            {"Metric": "timeout_responses_count", "Mean": to_cnt, "Std": np.nan, "N": 1},
        ])
        df_task = pd.concat([df_summary, extra_rows], ignore_index=True)
        ws = wb.create_sheet(title=task_name)
        _append_table_to_sheet(ws, 1, df_task)
        _autofit_columns(ws)

    # 3. Nextmind Calibration
    cal_file = rec_records_dir / "nextmind_calibration_results.csv" if rec_records_dir else None
    if cal_file and cal_file.is_file():
        cal_blocks = _parse_delimited_blocks(cal_file)
        im_cal = df_im[df_im["type"] == "NextmindCalibration"] if not df_im.empty and "type" in df_im.columns else pd.DataFrame()

        for b_idx, df_blk in enumerate(cal_blocks, 1):
            sheet_title = f"calibration_{b_idx}"
            task_dir = next((d for d in all_task_dirs if "calibration" in d.name.lower() and d.name.endswith(f"_{b_idx}")), None)
            if not task_dir:
                task_dir = next((d for d in all_task_dirs if "calibration" in d.name.lower()), None)
            df_eeg = _load_task_eeg(task_dir)

            if not im_cal.empty and (b_idx - 1) < len(im_cal):
                row_im = im_cal.iloc[b_idx - 1]
                t_glob_start = float(row_im["timestamp"])
                t_glob_end = t_glob_start + float(row_im["duration"])
            else:
                t_glob_start = float(df_blk["effectiveOnsetTime"].min()) if "effectiveOnsetTime" in df_blk.columns else None
                t_glob_end = float(df_blk["responseTime"].max()) if "responseTime" in df_blk.columns else None

            df_summary_glob = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_glob_start, t_glob_end)

            triggered_mask = (df_blk["maxConfidence"] >= 0.999) if "maxConfidence" in df_blk.columns else pd.Series(False, index=df_blk.index)
            if triggered_mask.any() and "effectiveOnsetTime" in df_blk.columns and "maxConfidenceTime" in df_blk.columns:
                diffs = (df_blk.loc[triggered_mask, "effectiveOnsetTime"] - df_blk.loc[triggered_mask, "maxConfidenceTime"]).abs()
                diff_mean = float(diffs.mean()) if not diffs.empty else np.nan
                diff_std = float(diffs.std(ddof=1)) if len(diffs) > 1 else (0.0 if len(diffs) == 1 else np.nan)
                diff_n = len(diffs)
            else:
                diff_mean, diff_std, diff_n = np.nan, np.nan, 0

            triggered_count = int(triggered_mask.sum())

            extra_rows = pd.DataFrame([
                {"Metric": "diff_onset_maxconf_sec", "Mean": diff_mean, "Std": diff_std, "N": diff_n},
                {"Metric": "maxConfidence_success_count", "Mean": triggered_count, "Std": np.nan, "N": 1},
            ])
            df_cal = pd.concat([df_summary_glob, extra_rows], ignore_index=True)

            ws = wb.create_sheet(title=sheet_title)
            _append_table_to_sheet(ws, 1, df_cal)
            _autofit_columns(ws)

    # 4. Nextmind Vise Challenge
    vise_file = rec_records_dir / "nextmind_results.csv" if rec_records_dir else None
    if vise_file and vise_file.is_file():
        vise_blocks = _parse_delimited_blocks(vise_file)
        im_vise = df_im[df_im["type"] == "ViseChallenge"] if not df_im.empty and "type" in df_im.columns else pd.DataFrame()

        for b_idx, df_blk in enumerate(vise_blocks, 1):
            sheet_title = f"visechallenge_{b_idx}"
            task_dir = next((d for d in all_task_dirs if "vise" in d.name.lower() and d.name.endswith(f"_{b_idx}")), None)
            if not task_dir:
                task_dir = next((d for d in all_task_dirs if "vise" in d.name.lower()), None)
            df_eeg = _load_task_eeg(task_dir)

            if not im_vise.empty and (b_idx - 1) < len(im_vise):
                row_im = im_vise.iloc[b_idx - 1]
                t_glob_start = float(row_im["timestamp"])
                t_glob_end = t_glob_start + float(row_im["duration"])
            else:
                t_glob_start = float(df_blk["onsetTime"].min()) if "onsetTime" in df_blk.columns else None
                t_glob_end = float(df_blk["responseTime"].max()) if "responseTime" in df_blk.columns else None

            df_summary_glob = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_glob_start, t_glob_end)

            actions_info = []
            all_condition_deltas = []
            for a_idx, action_row in df_blk.iterrows():
                if pd.isna(action_row.get("action")):
                    continue
                onset = float(action_row["onsetTime"]) if "onsetTime" in action_row and not pd.isna(action_row["onsetTime"]) else np.nan
                resp = float(action_row["responseTime"]) if "responseTime" in action_row and not pd.isna(action_row["responseTime"]) else np.nan
                act_name = str(action_row.get("action", f"Action {a_idx}"))
                rt_val = float(action_row["reactionTime"]) if "reactionTime" in action_row and not pd.isna(action_row["reactionTime"]) else np.nan
                err_val = action_row.get("errorCount", 0)

                corr_cnt, wrong_cnt, trig_m, trig_s, trig_n, discrete_intervals = _parse_vise_action_triggers(
                    onset, action_row.get("selectionTriggers"), err_val
                )
                df_action_eeg = _calc_biomarkers_summary(df_eeg, selected_biomarkers, onset, resp)

                for item in discrete_intervals:
                    all_condition_deltas.append(item[1])

                actions_info.append({
                    "action_name": act_name,
                    "df_eeg": df_action_eeg,
                    "rt": rt_val,
                    "corr_cnt": corr_cnt,
                    "wrong_cnt": wrong_cnt,
                    "trig_m": trig_m,
                    "trig_s": trig_s,
                    "trig_n": trig_n,
                    "discrete_intervals": discrete_intervals,
                })

            rts = [a["rt"] for a in actions_info if pd.notna(a["rt"])]
            rt_mean = float(np.mean(rts)) if rts else np.nan
            rt_std = float(np.std(rts, ddof=1)) if len(rts) > 1 else (0.0 if len(rts) == 1 else np.nan)
            rt_n = len(rts)

            corr_counts = [a["corr_cnt"] for a in actions_info]
            total_corr = sum(corr_counts)
            corr_mean = float(np.mean(corr_counts)) if corr_counts else np.nan
            corr_std = float(np.std(corr_counts, ddof=1)) if len(corr_counts) > 1 else (0.0 if len(corr_counts) == 1 else np.nan)

            wrong_counts = [a["wrong_cnt"] for a in actions_info]
            total_wrong = sum(wrong_counts)
            wrong_mean = float(np.mean(wrong_counts)) if wrong_counts else np.nan
            wrong_std = float(np.std(wrong_counts, ddof=1)) if len(wrong_counts) > 1 else (0.0 if len(wrong_counts) == 1 else np.nan)

            if all_condition_deltas:
                cond_trig_m = float(np.mean(all_condition_deltas))
                cond_trig_s = float(np.std(all_condition_deltas, ddof=1)) if len(all_condition_deltas) > 1 else 0.0
                cond_trig_n = len(all_condition_deltas)
            else:
                cond_trig_m, cond_trig_s, cond_trig_n = np.nan, np.nan, 0

            extra_cond_rows = pd.DataFrame([
                {"Metric": "correct_selections_sum", "Mean": total_corr, "Std": np.nan, "N": 1},
                {"Metric": "correct_selections_per_action", "Mean": corr_mean, "Std": corr_std, "N": len(corr_counts)},
                {"Metric": "wrong_selections_sum", "Mean": total_wrong, "Std": np.nan, "N": 1},
                {"Metric": "wrong_selections_per_action", "Mean": wrong_mean, "Std": wrong_std, "N": len(wrong_counts)},
                {"Metric": "action_duration", "Mean": rt_mean, "Std": rt_std, "N": rt_n},
                {"Metric": "correct_selection_interval", "Mean": cond_trig_m, "Std": cond_trig_s, "N": cond_trig_n},
            ])
            df_cond_glob = pd.concat([df_summary_glob, extra_cond_rows], ignore_index=True)

            ws = wb.create_sheet(title=sheet_title)
            curr_row = 1
            curr_row = _append_table_to_sheet(ws, curr_row, df_cond_glob, title="Global")
            curr_row += 2  # 2 empty rows between Global and Action tables

            for act in actions_info:
                act_rows = [
                    {"Metric": "correct_selections_sum", "Mean": act["corr_cnt"], "Std": np.nan, "N": 1},
                    {"Metric": "wrong_selections_sum", "Mean": act["wrong_cnt"], "Std": np.nan, "N": 1},
                    {"Metric": "correct_selection_interval", "Mean": act["trig_m"], "Std": act["trig_s"], "N": act["trig_n"]},
                ]
                for lbl, val in act["discrete_intervals"]:
                    act_rows.append({"Metric": lbl, "Mean": val, "Std": np.nan, "N": 1})

                df_act_full = pd.concat([act["df_eeg"], pd.DataFrame(act_rows)], ignore_index=True)
                curr_row = _append_table_to_sheet(ws, curr_row, df_act_full, title=f"Action: {act['action_name']}")
                curr_row += 1  # 1 empty row between Action tables

            _autofit_columns(ws)

    return wb


def build_global_report(results_root, out_file):
    """
    Generate aggregated group-level Excel report across all subjects (RESULTS/global_report.xlsx)
    using Method 2 (Pooled Variance: Within + Between) for continuous metrics and sample stats for counts.
    Single 'calibration' sheet aggregates only the last calibration session per subject.
    """
    import openpyxl

    recordings = sorted([
        d for d in results_root.iterdir()
        if d.is_dir() and d.name.startswith("Sub") and d.name not in IGNORE_RECORDINGS
    ])

    parsed_subjects = []
    for subj_dir in recordings:
        rep_path = subj_dir / "report.xlsx"
        if not rep_path.is_file():
            continue
        wb = openpyxl.load_workbook(rep_path, data_only=True)
        subj_data = {"subj_id": subj_dir.name, "sheets": {}}
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            if sname in ["baseline", "sart", "stroop", "arithmetic"]:
                table_rows = []
                for r in rows:
                    if not r[0] or str(r[0]).strip() in ["Metric", "N"]:
                        continue
                    mkey = str(r[0]).strip()
                    mval = pd.to_numeric(r[1], errors="coerce") if len(r) > 1 and r[1] is not None else np.nan
                    sval = pd.to_numeric(r[2], errors="coerce") if len(r) > 2 and r[2] is not None else np.nan
                    nval = pd.to_numeric(r[3], errors="coerce") if len(r) > 3 and r[3] is not None else 1
                    table_rows.append({
                        "Metric": mkey,
                        "Mean": float(mval) if pd.notna(mval) else np.nan,
                        "Std": float(sval) if pd.notna(sval) else np.nan,
                        "N": int(nval) if pd.notna(nval) else 1,
                    })
                subj_data["sheets"][sname] = {"table": table_rows}

            elif sname.startswith("calibration_"):
                table_rows = []
                for r in rows:
                    if not r[0] or str(r[0]).strip() in ["Metric", "N", "Global"]:
                        continue
                    mkey = str(r[0]).strip()
                    mval = pd.to_numeric(r[1], errors="coerce") if len(r) > 1 and r[1] is not None else np.nan
                    sval = pd.to_numeric(r[2], errors="coerce") if len(r) > 2 and r[2] is not None else np.nan
                    nval = pd.to_numeric(r[3], errors="coerce") if len(r) > 3 and r[3] is not None else 1
                    table_rows.append({
                        "Metric": mkey,
                        "Mean": float(mval) if pd.notna(mval) else np.nan,
                        "Std": float(sval) if pd.notna(sval) else np.nan,
                        "N": int(nval) if pd.notna(nval) else 1,
                    })
                subj_data["sheets"][sname] = {"table": table_rows}

            elif sname.startswith("visechallenge_"):
                global_table = []
                actions = {}
                current_action = None
                action_rows = []
                in_global = False

                for r in rows:
                    if not r[0]:
                        if current_action:
                            actions[current_action] = action_rows
                            current_action = None
                            action_rows = []
                        continue
                    k = str(r[0]).strip()
                    if k == "Global":
                        in_global = True
                        continue
                    if k in ["Metric", "N"]:
                        continue

                    mval = pd.to_numeric(r[1], errors="coerce") if len(r) > 1 and r[1] is not None else np.nan
                    sval = pd.to_numeric(r[2], errors="coerce") if len(r) > 2 and r[2] is not None else np.nan
                    nval = pd.to_numeric(r[3], errors="coerce") if len(r) > 3 and r[3] is not None else 1
                    entry = {
                        "Metric": k,
                        "Mean": float(mval) if pd.notna(mval) else np.nan,
                        "Std": float(sval) if pd.notna(sval) else np.nan,
                        "N": int(nval) if pd.notna(nval) else 1,
                    }

                    if in_global:
                        if str(r[0]).startswith("Action:"):
                            in_global = False
                            current_action = str(r[0]).replace("Action:", "").strip()
                        else:
                            global_table.append(entry)
                    elif str(r[0]).startswith("Action:"):
                        if current_action:
                            actions[current_action] = action_rows
                            action_rows = []
                        current_action = str(r[0]).replace("Action:", "").strip()
                    elif current_action:
                        action_rows.append(entry)

                if current_action:
                    actions[current_action] = action_rows
                subj_data["sheets"][sname] = {"global_table": global_table, "actions": actions}

        parsed_subjects.append(subj_data)

    if not parsed_subjects:
        print("[WARNING] Nessun report.xlsx trovato per generare global_report.xlsx.")
        return

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)

    # 1. Baseline
    has_baseline = any("baseline" in sd["sheets"] for sd in parsed_subjects)
    if has_baseline:
        ws = wb_out.create_sheet(title="baseline")
        metrics_order = []
        for sd in parsed_subjects:
            if "baseline" in sd["sheets"]:
                for row_dict in sd["sheets"]["baseline"]["table"]:
                    m = row_dict["Metric"]
                    if m not in metrics_order:
                        metrics_order.append(m)

        rows_agg = []
        for m in metrics_order:
            sub_stats = []
            for sd in parsed_subjects:
                if "baseline" in sd["sheets"]:
                    match = next((x for x in sd["sheets"]["baseline"]["table"] if x["Metric"] == m), None)
                    if match:
                        sub_stats.append((match["Mean"], match["Std"], match["N"]))
            m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
            rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})

        _append_table_to_sheet(ws, 1, pd.DataFrame(rows_agg))
        _autofit_columns(ws)

    # 2. Cognitive Tasks: sart, stroop, arithmetic
    for task_name in ["sart", "stroop", "arithmetic"]:
        has_task = any(task_name in sd["sheets"] for sd in parsed_subjects)
        if not has_task:
            continue
        ws = wb_out.create_sheet(title=task_name)
        metrics_order = []
        for sd in parsed_subjects:
            if task_name in sd["sheets"]:
                for row_dict in sd["sheets"][task_name]["table"]:
                    m = row_dict["Metric"]
                    if m not in metrics_order:
                        metrics_order.append(m)

        rows_agg = []
        for m in metrics_order:
            sub_stats = []
            for sd in parsed_subjects:
                if task_name in sd["sheets"]:
                    match = next((x for x in sd["sheets"][task_name]["table"] if x["Metric"] == m), None)
                    if match:
                        sub_stats.append((match["Mean"], match["Std"], match["N"]))
            m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
            rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})

        _append_table_to_sheet(ws, 1, pd.DataFrame(rows_agg))
        _autofit_columns(ws)

    # 3. Calibration (Single sheet 'calibration' aggregating ONLY the last calibration per subject)
    cal_data_by_sub = {}
    for sd in parsed_subjects:
        cal_sheets = [s for s in sd["sheets"].keys() if s.startswith("calibration_")]
        if cal_sheets:
            def _cal_idx(s):
                m = re.match(r"^calibration_(\d+)$", s)
                return int(m.group(1)) if m else 1
            last_cal_sheet = max(cal_sheets, key=_cal_idx)
            cal_data_by_sub[sd["subj_id"]] = sd["sheets"][last_cal_sheet]["table"]

    if cal_data_by_sub:
        ws = wb_out.create_sheet(title="calibration")
        metrics_order = []
        for tbl in cal_data_by_sub.values():
            for row_dict in tbl:
                m = row_dict["Metric"]
                if m not in metrics_order:
                    metrics_order.append(m)

        rows_agg = []
        for m in metrics_order:
            sub_stats = []
            for tbl in cal_data_by_sub.values():
                match = next((x for x in tbl if x["Metric"] == m), None)
                if match:
                    sub_stats.append((match["Mean"], match["Std"], match["N"]))
            m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
            rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})

        _append_table_to_sheet(ws, 1, pd.DataFrame(rows_agg))
        _autofit_columns(ws)

    # 4. ViseChallenge conditions
    all_vise_conditions = []
    for sd in parsed_subjects:
        for s in sd["sheets"].keys():
            if s.startswith("visechallenge_") and s not in all_vise_conditions:
                all_vise_conditions.append(s)

    def _vise_sort_key(s):
        m = re.match(r"^visechallenge_(\d+)$", s)
        return int(m.group(1)) if m else 1

    for cond_sheet in sorted(all_vise_conditions, key=_vise_sort_key):
        ws = wb_out.create_sheet(title=cond_sheet)

        # Global Condition Table
        metrics_order_glob = []
        for sd in parsed_subjects:
            if cond_sheet in sd["sheets"]:
                for row_dict in sd["sheets"][cond_sheet]["global_table"]:
                    m = row_dict["Metric"]
                    if m not in metrics_order_glob:
                        metrics_order_glob.append(m)

        rows_agg_glob = []
        for m in metrics_order_glob:
            sub_stats = []
            for sd in parsed_subjects:
                if cond_sheet in sd["sheets"]:
                    match = next((x for x in sd["sheets"][cond_sheet]["global_table"] if x["Metric"] == m), None)
                    if match:
                        sub_stats.append((match["Mean"], match["Std"], match["N"]))
            m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
            rows_agg_glob.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})

        curr_row = 1
        curr_row = _append_table_to_sheet(ws, curr_row, pd.DataFrame(rows_agg_glob), title="Global")
        curr_row += 2  # 2 empty rows between Global and Action tables

        # Action Tables
        actions_order = []
        for sd in parsed_subjects:
            if cond_sheet in sd["sheets"]:
                for aname in sd["sheets"][cond_sheet]["actions"].keys():
                    if aname not in actions_order:
                        actions_order.append(aname)

        for aname in actions_order:
            metrics_order_act = []
            for sd in parsed_subjects:
                if cond_sheet in sd["sheets"] and aname in sd["sheets"][cond_sheet]["actions"]:
                    for row_dict in sd["sheets"][cond_sheet]["actions"][aname]:
                        m = row_dict["Metric"]
                        if m not in metrics_order_act:
                            metrics_order_act.append(m)

            rows_agg_act = []
            for m in metrics_order_act:
                sub_stats = []
                for sd in parsed_subjects:
                    if cond_sheet in sd["sheets"] and aname in sd["sheets"][cond_sheet]["actions"]:
                        match = next((x for x in sd["sheets"][cond_sheet]["actions"][aname] if x["Metric"] == m), None)
                        if match:
                            sub_stats.append((match["Mean"], match["Std"], match["N"]))
                m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
                rows_agg_act.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})

            curr_row = _append_table_to_sheet(ws, curr_row, pd.DataFrame(rows_agg_act), title=f"Action: {aname}")
            curr_row += 1  # 1 empty row between Action tables

        _autofit_columns(ws)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb_out.save(out_file)
    print(f"\n[OK] Report globale aggregato salvato in: {out_file} (fogli: {wb_out.sheetnames})")


def run_variation_evaluation():
    """
    Generate per-subject multi-sheet Excel reports (report.xlsx and report_closest_group.xlsx)
    and aggregated group-level report (global_report.xlsx) aligned with CL (tsc.stew),
    CS (stress_combined), and AT (pm.attention.scaled).
    """
    print("================================================================================")
    print("      GENERAZIONE REPORT PER SOGGETTO E GLOBALE (EXCEL)")
    print("================================================================================")

    results_root = _get_recordings_root()
    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS
    ])

    if not recordings:
        print("[WARNING] Nessun soggetto valido trovato.")
        return

    global_file = VALIDATION_DIR / "global.xlsx"
    if not global_file.is_file():
        print(f"[INFO] {global_file} non trovato. Esecuzione calcolo globale...")
        run_global_evaluation()

    if not global_file.is_file():
        print(f"[ERROR] Impossibile trovare o generare {global_file}.")
        return

    try:
        df_closest = pd.read_excel(global_file, sheet_name="closest")
        df_wilcoxon = pd.read_excel(global_file, sheet_name="wilcoxon")

        cl_row = df_closest[df_closest["target"] == "tsc.stew"]
        cs_row = df_closest[df_closest["target"] == "stress_combined"]
        at_row = df_closest[df_closest["target"] == "pm.attention.scaled"]

        b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
        cl_b_star = str(cl_row[b_col].iloc[0]).strip() if not cl_row.empty else "ratio.tli.avg"
        cs_b_star = str(cs_row[b_col].iloc[0]).strip() if not cs_row.empty else "band.beta.avg"
        at_b_star = str(at_row[b_col].iloc[0]).strip() if not at_row.empty else "ratio.btr.avg"

        closest_biomarkers = list(dict.fromkeys([cl_b_star, cs_b_star, at_b_star]))

        target_filter = ["tsc.stew", "stress_combined", "pm.attention.scaled"]
        closest_group_biomarkers = list(dict.fromkeys(
            df_wilcoxon[
                (df_wilcoxon["target"].isin(target_filter)) &
                (df_wilcoxon["final_status"].isin(["closest group", "gruppo dei più vicini"]))
            ]["competitor"].astype(str).str.strip().tolist()
        ))

        print(f"[INFO] Biomarcatori vincenti (closest / B*): CL={cl_b_star}, CS={cs_b_star}, AT={at_b_star} -> {closest_biomarkers}")
        print(f"[INFO] Biomarcatori gruppo dei più vicini: {closest_group_biomarkers}")
    except Exception as exc:
        print(f"[ERROR] Errore lettura metriche da global.xlsx: {exc}")
        return

    for subj in recordings:
        rec_res_dir = results_root / subj
        rec_rec_dir = _find_subject_records_dir(subj, results_root)
        print(f"\n[INFO] Elaborazione soggetto: {subj}")

        # 1. Report vincenti B* (report.xlsx)
        wb_closest = _build_subject_workbook(subj, rec_res_dir, rec_rec_dir, closest_biomarkers)
        if wb_closest is not None:
            out_file = rec_res_dir / "report.xlsx"
            wb_closest.save(out_file)
            print(f"  -> Salvato report closest: {out_file} (fogli: {wb_closest.sheetnames})")

        # 2. Report competitori gruppo dei piu vicini (report_closest_group.xlsx)
        wb_group = _build_subject_workbook(subj, rec_res_dir, rec_rec_dir, closest_group_biomarkers)
        if wb_group is not None:
            out_file_group = rec_res_dir / "report_closest_group.xlsx"
            wb_group.save(out_file_group)
            print(f"  -> Salvato report gruppo vicini: {out_file_group} (fogli: {wb_group.sheetnames})")

    # 3. Report aggregato globale (global_report.xlsx) per i soli closest
    global_report_file = results_root / "global_report.xlsx"
    build_global_report(results_root, global_report_file)

    print("\n[OK] Generazione report completata per tutti i soggetti e per il gruppo.")



# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

def main():
    """
    Main CLI and interactive entrypoint for statistical validation and curve inspection.
    """
    parser = argparse.ArgumentParser(description="Analisi statistica validazione e curve eeg")
    parser.add_argument(
        "--mode", default=None,
        choices=["1", "2", "3", "4", "5"],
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
            print("  2 -- Valutazione per soggetto")
            print("  3 -- Valutazione globale")
            print("  4 -- Riepilogo variazioni/andamento")
            print(" ---")
            print("  5 -- Esegui valutazione per soggetto e globale (2+3)")
            print(" ---")
            print("  0 -- Esci\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive:
                break
            scelta = input("Scegli operazione [default 1]: ").strip().lower() or "1"

        scelta = mode_alias.get(scelta,指示=scelta) if "指示" in dir() else mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Uscita...")
            break

        if scelta not in ('1', '2', '3', '4', '5'):
            print("Scelta non valida.")
            continue

        if scelta == '1':
            base_dir = args.base_dir
            if not base_dir:
                print("\n[OPZIONE 1] Seleziona la cartella di una sessione in RECORDS (es. RECORDS/Subject1)...")
                base_dir = _select_folder("Seleziona cartella sessione (RECORDS)")

            if not base_dir:
                print("Selezione annullata, ritorno al menu.")
                continue

            if args.non_interactive:
                print("  [SKIP] Opzione 1 non supportata in --non-interactive")
            else:
                run_plot_curve_comparison(base_dir)
        elif scelta == '2':
            run_subject_evaluation()
        elif scelta == '3':
            run_global_evaluation()
        elif scelta == '4':
            run_variation_evaluation()
        elif scelta == '5':
            run_subject_evaluation()
            run_global_evaluation()

        if args.non_interactive:
            break

    print("\nFatto.")


if __name__ == "__main__":
    main()
