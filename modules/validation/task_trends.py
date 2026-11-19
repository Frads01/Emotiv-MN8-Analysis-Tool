"""
modules.validation.task_trends
==============================
Time course of the biomarkers INSIDE a task: does the value rise, fall, stay
flat, or bend, from the start to the end of the task?

The summary workbooks report the mean level of a biomarker over a task, which
says nothing about its direction. This module adds the direction. It uses the
same classifier as the single-subject plots (``modules.plotter.trend``) on the
same data as the levels of ``variations_<n>.xlsx``: the files of the
``1_cognitive_load``, ``2_attention`` and ``3_stress`` folders of the task,
read by ``variation_evaluation._load_task_eeg``. So the class written in the
workbooks is the one drawn in those plots, and levels and trends come from the
same values.

The class of one subject is a DESCRIPTION of that subject: it depends only on
the windows of that subject. The workbook is ``trends.xlsx``
(``trends_summary``).
"""

import re

import pandas as pd

from ..logging_utils import warning

__all__ = ["TREND_CODES", "TREND_NAMES", "cohort_trends", "holm_adjust", "session_key",
           "session_label", "session_order", "subject_session_trends", "trend_cells"]

#: Trend codes of ``classify_trend``, in the order used by the tables.
TREND_CODES = ("up", "down", "flat", "peak", "valley")

#: Trend code -> text written in the workbooks.
TREND_NAMES = {
    "up": "↗ rising",
    "down": "↘ falling",
    "flat": "→ flat",
    "peak": "∩ rises then falls",
    "valley": "∪ falls then rises",
}

_COGNITIVE_TASKS = (("stroop", "Stroop"), ("sart", "SART"), ("arithmetic", "Arithmetic"))


def session_key(folder_name):
    """Session of an ``ANALYSIS_RES`` task folder, or None for the baseline.

    ``1_stroop`` -> ``stroop``; ``3_nextmind_calibration_2`` ->
    ``calibration_2``; ``4_nextmind_vise_1`` -> ``visechallenge_1``. A
    calibration or Vise folder without a trailing number is session 1. The
    keys of the NextMind sessions are the sheet names of ``variations_<n>.xlsx``.
    """
    low = str(folder_name).lower()
    for code, _ in _COGNITIVE_TASKS:
        if code in low:
            return code
    match = re.search(r"_(\d+)$", low)
    idx = int(match.group(1)) if match else 1
    if "calibration" in low:
        return f"calibration_{idx}"
    if "vise" in low:
        return f"visechallenge_{idx}"
    return None


def session_label(key):
    """Display name of a session key: ``Stroop``, ``Calibration 2``, ``Vise Task 1``."""
    for code, label in _COGNITIVE_TASKS:
        if key == code:
            return label
    name, _, idx = str(key).rpartition("_")
    return f"{'Calibration' if name == 'calibration' else 'Vise Task'} {idx}"


def session_order(key):
    """Sort key: the cognitive tests first, then the calibrations, then the Vise sessions."""
    codes = [code for code, _ in _COGNITIVE_TASKS]
    if key in codes:
        return 0, codes.index(key)
    name, _, idx = key.rpartition("_")
    return (1 if name == "calibration" else 2), int(idx)


def subject_session_trends(results_dir, biomarkers):
    """Trend of each biomarker in every task of one subject.

    Args:
        results_dir: the subject folder in ``RESULTS``.
        biomarkers: the biomarker columns to classify (e.g. the three winners).

    Returns:
        list[dict]: one entry per session, in protocol order,
        with ``session`` (key), ``label`` and ``trends`` (``{biomarker:
        classify_trend result or None}``; None when the task has too few
        windows or the column is missing). Empty if the subject has no
        ``ANALYSIS_RES`` folder.
    """
    # Imported here: modules.plotter builds Tk widgets at import time, and
    # variation_evaluation imports this module.
    from modules.plotter.trend import classify_trend
    from .variation_evaluation import _load_task_eeg

    ar_dir = results_dir / "TASK_RECORD" / "ANALYSIS_RES"
    if not ar_dir.is_dir():
        return []
    sessions = {}
    for task_dir in sorted(d for d in ar_dir.iterdir() if d.is_dir()):
        key = session_key(task_dir.name)
        if key is None or key in sessions:
            continue
        trends = {bm: None for bm in biomarkers}
        try:
            df = _load_task_eeg(task_dir)
        except Exception as e:
            warning(f"could not read the biomarker files of {task_dir.name}: {e}")
            df = pd.DataFrame()
        if not df.empty:
            columns = {c.lower(): c for c in df.columns}
            for bm in biomarkers:
                col = columns.get(str(bm).lower())
                if col is not None:
                    trends[bm] = classify_trend(pd.to_numeric(df[col], errors="coerce").to_numpy())
        sessions[key] = trends
    return [{"session": key, "label": session_label(key), "trends": sessions[key]}
            for key in sorted(sessions, key=session_order)]


def cohort_trends(results_root, recordings, biomarkers):
    """:func:`subject_session_trends` of every subject: ``{recording: [entry, ...]}``."""
    return {rec: subject_session_trends(results_root / rec, biomarkers) for rec in recordings}


def holm_adjust(p_values):
    """Holm step-down correction of a list of p-values (same order as the input).

    With m tests the smallest p is multiplied by m, the second smallest by
    m - 1, and so on; a corrected p is never smaller than the one before it
    and never above 1.
    """
    adjusted = [1.0] * len(p_values)
    running = 0.0
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    for rank, idx in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def trend_cells(result):
    """The cells of a trend: class, change from start to end, p-value.

    Returns:
        tuple: ``(text, change, p)``; ``("n/a", None, None)`` without a result.
    """
    if result is None:
        return "n/a", None, None
    return TREND_NAMES[result["code"]], float(result["delta"]), float(result["p"])
