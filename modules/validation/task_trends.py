"""
modules.validation.task_trends
==============================
Time course of the biomarkers INSIDE a task: does the value rise, fall, stay
flat, or bend, from the start to the end of the task?

The summary workbooks report the mean level of a biomarker over a task, which
says nothing about its direction. This module adds the direction. It uses the
same classifier as the single-subject plots (``modules.plotter.trend``) on the
same data (the ``*_variations.csv`` of the task folder), so the class written
in the workbooks is the one drawn in those plots.

Every session gives one test per biomarker, so a cohort gives hundreds of
tests and some of them pass the threshold by chance. The workbooks therefore
report each trend twice: as classified, and after the Holm correction (see
:func:`cohort_session_trends`).
"""

import re

import pandas as pd

from ..logging_utils import warning

__all__ = ["TREND_CODES", "TREND_NAMES", "cohort_session_trends", "holm_adjust",
           "session_key", "session_label", "session_order", "subject_session_trends",
           "trend_cells"]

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
    keys of the NextMind sessions are the sheet names of ``variations.xlsx``.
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
        list[dict]: one entry per session, in protocol order, with ``session``
        (key), ``label`` and ``trends`` (``{biomarker: classify_trend result
        or None}``; None when the task has too few windows or the column is
        missing). Empty if the subject has no ``ANALYSIS_RES`` folder.
    """
    # Imported here: modules.plotter builds Tk widgets at import time
    from modules.plotter.trend import classify_trend

    ar_dir = results_dir / "TASK_RECORD" / "ANALYSIS_RES"
    if not ar_dir.is_dir():
        return []
    sessions = {}
    for task_dir in sorted(d for d in ar_dir.iterdir() if d.is_dir()):
        key = session_key(task_dir.name)
        if key is None or key in sessions:
            continue
        trends = {bm: None for bm in biomarkers}
        csvs = sorted((task_dir / "variations").glob("*_variations.csv"))
        if csvs:
            try:
                df = pd.read_csv(csvs[0])
            except Exception as e:
                warning(f"could not read the variations CSV {csvs[0].name}: {e}")
                df = pd.DataFrame()
            columns = {c.lower(): c for c in df.columns}
            for bm in biomarkers:
                col = columns.get(str(bm).lower())
                if col is not None:
                    trends[bm] = classify_trend(pd.to_numeric(df[col], errors="coerce").to_numpy())
        sessions[key] = trends
    return [{"session": key, "label": session_label(key), "trends": sessions[key]}
            for key in sorted(sessions, key=session_order)]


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


def cohort_session_trends(results_root, recordings, biomarkers):
    """Trends of every subject, with the Holm correction for multiple tests.

    A family of tests is one task and one biomarker over all the subjects
    (e.g. the cognitive load in the Stroop of the 20 subjects: 20 tests). The
    p-values of a family are corrected together. After the correction a trend
    keeps its class only if its corrected p is still below the threshold of
    the classifier; otherwise it becomes ``flat``.

    Args:
        results_root: the ``RESULTS`` folder.
        recordings: the subject folder names to read.
        biomarkers: the biomarker columns to classify.

    Returns:
        dict: ``{recording: [entry, ...]}``, the entries of
        :func:`subject_session_trends` with ``holm`` added:
        ``{biomarker: (corrected p, class after the correction) or None}``.
    """
    from modules.plotter.trend import TREND_ALPHA

    cohort = {rec: subject_session_trends(results_root / rec, biomarkers) for rec in recordings}
    families = {}  # (session, biomarker) -> [(entry, classify_trend result)]
    for entries in cohort.values():
        for entry in entries:
            entry["holm"] = {bm: None for bm in biomarkers}
            for bm, res in entry["trends"].items():
                if res is not None:
                    families.setdefault((entry["session"], bm), []).append((entry, res))
    for (_, bm), members in families.items():
        corrected = holm_adjust([float(res["p"]) for _, res in members])
        for (entry, res), p_holm in zip(members, corrected):
            code = res["code"] if p_holm < TREND_ALPHA else "flat"
            entry["holm"][bm] = (p_holm, code)
    return cohort


def trend_cells(result, holm=None):
    """The cells of a trend: class, change from start to end, p-value, and the
    corrected p-value with the class after the Holm correction.

    Returns:
        tuple: ``(text, change, p, p_holm, text_after_holm)``;
        ``("n/a", None, None, None, "n/a")`` without a result.
    """
    if result is None:
        return "n/a", None, None, None, "n/a"
    p_holm, code_holm = holm if holm is not None else (None, None)
    return (TREND_NAMES[result["code"]], float(result["delta"]), float(result["p"]),
            p_holm, TREND_NAMES[code_holm] if code_holm else "n/a")
