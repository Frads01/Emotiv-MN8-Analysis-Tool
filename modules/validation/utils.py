"""
utils.py
========
Shared utility functions, mathematical routines, path resolvers, and global constants
for the statistical validation pipeline.
"""

import os
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from fastdtw import fastdtw
import tkinter as tk
from tkinter import filedialog

from .. import CONSTANTS as cst
from ..logging_utils import warning
# The two Excel formatting functions live in xlsx_style.py, without the leading
# underscore. They keep their old names here because validation/__init__.py
# re-exports them and other modules import them from here.
from . import xlsx_style

_autofit_columns = xlsx_style.autofit_columns
_autofit_forms_sheet = xlsx_style.autofit_forms_sheet

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "RESULTS"
VALIDATION_DIR = RESULTS_DIR / "validation"

# Constants from modules.CONSTANTS
IGNORE_RECORDINGS = getattr(cst, 'IGNORE_RECORDINGS', set())


def variations_file(subject_dir):
    """The variation workbook of a subject: ``RESULTS/<subject>/variations_<n>.xlsx``.

    ``n`` is the number of the subject folder (``Sub146__...`` -> ``variations_146.xlsx``).
    """
    subject_dir = Path(subject_dir)
    m = re.match(r"(?i)Sub(\d+)", subject_dir.name)
    return subject_dir / (f"variations_{m.group(1)}.xlsx" if m else "variations.xlsx")


def is_ignored_recording(name):
    """True if a recording folder belongs to a subject of ``IGNORE_RECORDINGS``.

    The folders are named ``<subject>__<time>_<date>`` (e.g.
    ``Sub149__052236_26nov09``); the list may hold the subject code
    (``Sub149``) or the full folder name.
    """
    name = Path(str(name)).name
    return name in IGNORE_RECORDINGS or name.split("_")[0] in IGNORE_RECORDINGS


BP_METRICS_RAW = getattr(cst, 'BP_METRICS_RAW', [])
RATIO_METRICS_RAW = getattr(cst, 'RATIO_METRICS_RAW', [])
BP_STATS_MEDIAN_COL = getattr(cst, 'BP_STATS_MEDIAN_COL', {})
RATIO_STATS_MEDIAN_COL = getattr(cst, 'RATIO_STATS_MEDIAN_COL', {})
TASKS = getattr(cst, 'VALIDATION_TASKS', ['stroop', 'sart', 'arithmetic'])
METRIC_EMOTIV_REF = getattr(cst, 'METRIC_EMOTIV_REF', {})
METRIC_NETWORK_REF = getattr(cst, 'METRIC_NETWORK_REF', {})
RATIO_METRIC_CFG = getattr(cst, 'RATIO_METRIC_CFG', {})
TASK_SHORT_LABELS = getattr(cst, 'TASK_SHORT_LABELS', {})
ALL_TASKS_ORDERED = getattr(cst, 'ALL_TASKS_ORDERED', ['baseline', 'sart', 'stroop', 'arithmetic'])
TASK_MAPPING = getattr(cst, 'TASK_MAPPING', {})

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


def _select_folder(title="Select subject folder", initialdir=None):
    """
    Open GUI folder picker dialog and return chosen absolute directory path.
    Brings dialog to foreground and ensures parent handle is maintained.
    """
    try:
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes('-topmost', 1)
        root.update()
        if not initialdir:
            for cand in [os.path.join(os.getcwd(), 'RESULTS'), os.path.join(os.getcwd(), 'RECORDS'), os.getcwd()]:
                if os.path.isdir(cand):
                    initialdir = cand
                    break
        folder = filedialog.askdirectory(parent=root, title=title, initialdir=initialdir)
        root.destroy()
        return os.path.abspath(folder) if folder else ""
    except Exception as e:
        warning(f"Error opening folder dialog: {e}")
        return ""


def _get_recordings_root():
    """
    Resolve base directory containing subject recordings.
    """
    return RESULTS_DIR


def _find(folder, filename):
    """
    Recursively find the first occurrence of a file in a directory.
    """
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_subject_records_dir(rec, results_root):
    """
    Locate corresponding RECORDS directory for a subject recording folder.
    """
    results_root = Path(results_root)
    candidate = results_root.parent / "RECORDS" / rec
    if candidate.is_dir():
        return candidate
    m = re.search(r"Sub(\d+)", rec, re.IGNORECASE)
    if m:
        num = m.group(1)
        rec_dir = results_root.parent / "RECORDS"
        if rec_dir.is_dir():
            for d in os.listdir(rec_dir):
                if re.search(rf"^Sub{num}(__|$)", d, re.IGNORECASE) and (rec_dir / d).is_dir():
                    return rec_dir / d
    return None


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
    if os.path.isfile(path):
        return path

    results_dir = base_dir.replace('RECORDS', 'RESULTS', 1) if 'RECORDS' in base_dir else base_dir
    for p in sorted(glob.glob(os.path.join(results_dir, "FULL_RECORD_*", subfolder, full_filename))):
        if os.path.isfile(p):
            return p
    for p in sorted(glob.glob(os.path.join(base_dir, "FULL_RECORD_*", subfolder, full_filename))):
        if os.path.isfile(p):
            return p
    return None


def _normalize_token(value):
    """
    Normalize string into a lowercase alphanumeric token with underscores.
    """
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _format_numeric_value(value):
    """
    Format numeric value for CSV export with scientific notation for small floats.
    """
    if pd.isna(value):
        return value
    v = float(value)
    if v != 0.0 and abs(v) < 1e-3:
        return f"{v:.3e}"
    return f"{v:.3f}" if not float(v).is_integer() else f"{v}"


def _resolve_results_root_dir(base_dir):
    """
    Resolve corresponding RESULTS directory path for a given RECORDS or RESULTS folder.
    Handles secondary split recording folders (e.g. Sub124 -> Sub123).
    """
    if not base_dir:
        return base_dir
    norm_base = os.path.abspath(base_dir)

    from modules.processing.data_loader import DataManager
    primary_rec = None
    try:
        _, meta = DataManager.get_subject_recording_folders(norm_base)
        primary_rec = meta.get('primary_rec')
    except Exception as e:
        warning(f"could not resolve the RESULTS folder of the subject: {e}")

    results_parent = os.path.join(os.getcwd(), 'RESULTS')
    if os.path.isdir(results_parent) and primary_rec:
        for entry in os.listdir(results_parent):
            if re.search(rf"^Sub{primary_rec}(__|$)", entry, re.IGNORECASE):
                cand = os.path.join(results_parent, entry)
                if os.path.isdir(cand):
                    if os.path.isdir(os.path.join(cand, 'FULL_RECORD')) or not os.path.isdir(os.path.join(norm_base, 'FULL_RECORD')):
                        return cand

    drive, tail = os.path.splitdrive(norm_base)
    parts = [p for p in tail.split(os.sep) if p]
    low_parts = [p.lower() for p in parts]
    if 'results' in low_parts:
        r_idx = low_parts.index('results')
        if r_idx + 1 < len(parts):
            sub_tail = os.path.join(*parts[:r_idx + 2])
            res_path = os.path.join(drive + os.sep, sub_tail) if drive else os.path.abspath(sub_tail)
            return res_path
        return norm_base

    if os.path.isdir(results_parent) and primary_rec:
        for entry in os.listdir(results_parent):
            if re.search(rf"^Sub{primary_rec}(__|$)", entry, re.IGNORECASE) and os.path.isdir(os.path.join(results_parent, entry)):
                return os.path.join(results_parent, entry)

    mapped = norm_base.replace('RECORDS', 'RESULTS').replace('records', 'RESULTS').replace('Results', 'RESULTS')
    return mapped if os.path.isdir(mapped) else norm_base


def _align_metrics(df_metrics, df_inference):
    """
    Temporally align neural network inference predictions with EEG metric epochs.
    """
    if df_metrics.empty or df_inference.empty:
        return pd.DataFrame()

    df_inf_sorted = df_inference.sort_values('timestamp_rel')
    durations = (df_inf_sorted['end'] - df_inf_sorted['start']) if ('start' in df_inf_sorted.columns and 'end' in df_inf_sorted.columns) else 4.0
    target_col = 'PROB_CLASS_1' if 'PROB_CLASS_1' in df_inference.columns else 'PREDICTION'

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
    if x.size == 0 or y.size == 0 or x.shape != y.shape:
        return np.array([], dtype=float), np.array([], dtype=float)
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
    except Exception as e:
        # Return NaN rather than another distance: a value from a different
        # measure would end up silently in the DTW column. NaN propagates to
        # the means and stays recognizable.
        warning(f"DTW computation failed: the dtw_distance column will be "
                f"NaN for this pair of series: {e}")
        return float("nan")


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

