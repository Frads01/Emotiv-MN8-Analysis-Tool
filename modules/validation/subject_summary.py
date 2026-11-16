"""
subject_summary.py
==================
Subject summary workbook (Option 9): every subject-level figure of the
experiment in one Excel file, ``RESULTS/subject_summary.xlsx``. One row is one
subject, or one session of a subject. The group means are in
``variation_summary.xlsx`` (Option 5).

Sheets, in the order of the protocol:

- ``cognitive_tests``     one row per subject: SART, Stroop and Arithmetic.
- ``calibration``         one row per subject and calibration session.
- ``calibration_mean``    one row per subject: mean over its calibrations.
- ``visechallenge``       one row per subject and Vise Challenge session.
- ``visechallenge_mean``  one row per subject: mean over the Vise sessions.
- ``trends``              one row per subject and task: does each biomarker
  rise or fall during the task.
- ``sus``                 System Usability Scale: the ten answers and the score.
- ``readme``              the last sheet: which sheet answers which question,
  and what every column and calculation means.

The workbook holds values only: no statistical test is computed here.

In every sheet a black medium line separates the groups of columns (one test
from the next, the performance from the biomarkers) and, where a subject has
more than one row, one subject from the next.

The figures come from the per-subject ``variations.xlsx`` (Option 5), the
calibration CSVs and interval markers in ``RECORDS``, the window series in
``ANALYSIS_RES`` (trends) and the SUS answers in ``RECORDS/forms``.

Also exposes build_cohort_dataframe(), the cohort-level metric table consumed
by the single-subject summary (Option 10).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .utils import RESULTS_DIR, _get_recordings_root, _find_subject_records_dir
from .variation_evaluation import _parse_delimited_blocks, run_variation_evaluation
from .sound_background import SOUND_LABELS, subject_session_sounds
from .task_trends import cohort_session_trends, trend_cells
from .questionnaire_summary import sus_rating
from .xlsx_style import (
    GROUP_SIDE,
    apply_border,
    autofit_columns,
    variation_definition,
    write_readme_sheet,
)
from modules.processing.data_loader import DataManager
from ..logging_utils import info, warning

OUTPUT_FILENAME = "subject_summary.xlsx"

DEFAULT_BIOMARKERS = ("ratio.tli.avg", "band.betah.avg", "ratio.ei.avg")

#: The three standard cognitive tests: code used in the column names and label.
_STANDARD_TASKS = (("sart", "SART"), ("stroop", "Stroop"),
                   ("arithmetic", "Arithmetic"))

#: A calibration trial counts as a success from this ``maxConfidence`` up.
_CONFIDENCE_SUCCESS = 0.999

_FONT_BOLD = Font(name="Calibri", size=11, bold=True)
_FONT_NOTE = Font(name="Calibri", size=11, italic=True, color="595959")
_FILL_HEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_FILL_SUMMARY = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")

#: Header colours of the column groups. One per cognitive test; in the NextMind
#: sheets one for the performance columns and one for the three biomarkers.
_FILL_SART = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
_FILL_STROOP = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
_FILL_ARITHMETIC = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
_FILL_PERFORMANCE = _FILL_SART
_FILL_BIOMARKERS = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
_TASK_FILLS = {"sart": _FILL_SART, "stroop": _FILL_STROOP, "arithmetic": _FILL_ARITHMETIC}

_FILL_POSITIVE = _FILL_STROOP

_NUMBER_FORMATS = {"int": "0", "f2": "0.00", "f3": "0.000", "f4": "0.0000"}


# =============================================================================
# READING THE PER-SUBJECT DATA
# =============================================================================

def _num(value):
    """A cell as float, or NaN when it is empty or not a number (``"N/A"``)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out


def _mean(values):
    """Mean of the non-null values, or NaN when there are none."""
    vals = [v for v in values if pd.notna(v)]
    return float(np.mean(vals)) if vals else np.nan


def _session_index(sheet_name):
    """The trailing number of ``calibration_<n>`` / ``visechallenge_<n>``."""
    try:
        return int(str(sheet_name).rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def _read_blocks(xls, sheet_name):
    """The tables of a ``variations.xlsx`` sheet.

    A sheet holds one or more tables; each starts with a ``Metric | Mean |
    Std | N`` header, optionally preceded by a title row (``Task: SART``,
    ``Global``, ``Action: Assemble Left``).

    Returns:
        list[tuple[str, dict]]: ``(title, {metric_lowercase: (mean, std, n)})``
        in sheet order. The title is ``""`` for untitled tables.
    """
    df = pd.read_excel(xls, sheet_name=sheet_name, header=None)
    blocks, pending_title, current = [], "", None
    for row in df.itertuples(index=False):
        cells = list(row) + [None] * 4
        name = str(cells[0]).strip() if pd.notna(cells[0]) else ""
        if not name:
            continue
        if name.lower() == "metric":
            current = {}
            blocks.append((pending_title, current))
            pending_title = ""
        elif all(pd.isna(c) for c in cells[1:4]):
            pending_title = name
            current = None
        elif current is not None:
            current[name.lower()] = (_num(cells[1]), _num(cells[2]), _num(cells[3]))
    return blocks


def _block_value(block, metric, field=0):
    """Mean (``field=0``), std (1) or N (2) of a metric in a block, or NaN."""
    return block.get(str(metric).lower(), (np.nan, np.nan, np.nan))[field]


def _biomarker_values(block, biomarkers):
    """The CL, CS and AT variations of a block."""
    return {code: _block_value(block, bm)
            for code, bm in zip(("cl", "cs", "at"), biomarkers)}


def _resolve_winning_biomarkers(results_root):
    """The three winning biomarkers read from the ``closest`` sheet of global.xlsx.

    If the file is missing, or cannot be read, the three defaults are kept. A
    missing row leaves the corresponding default in its place.
    """
    global_file = results_root / "validation" / "global.xlsx"
    cl_bm, cs_bm, at_bm = DEFAULT_BIOMARKERS
    if not global_file.is_file():
        return cl_bm, cs_bm, at_bm
    try:
        df_closest = pd.read_excel(global_file, sheet_name="closest")
        b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
        cl_row = df_closest[df_closest["target"] == "tsc.stew"]
        cs_row = df_closest[df_closest["target"] == "stress_combined"]
        at_row = df_closest[df_closest["target"] == "pm.attention.scaled"]
        if not cl_row.empty:
            cl_bm = str(cl_row[b_col].iloc[0]).strip()
        if not cs_row.empty:
            cs_bm = str(cs_row[b_col].iloc[0]).strip()
        if not at_row.empty:
            at_bm = str(at_row[b_col].iloc[0]).strip()
    except Exception as e:
        warning(f"Could not read global.xlsx: {e}")
    return cl_bm, cs_bm, at_bm


def _read_cognitive_tests(xls, biomarkers):
    """Behavioural and cognitive figures of SART, Stroop and Arithmetic."""
    empty = {"rt": np.nan, "rt_std": np.nan, "correct": np.nan, "err": np.nan,
             "timeout": np.nan, "accuracy": np.nan,
             "cl": np.nan, "cs": np.nan, "at": np.nan}
    tests = {code: dict(empty) for code, _ in _STANDARD_TASKS}
    if "cognitive_task" not in xls.sheet_names:
        return tests

    for title, block in _read_blocks(xls, "cognitive_task"):
        low = title.lower()
        code = next((c for c in ("sart", "stroop") if c in low),
                    "arithmetic" if "arith" in low else None)
        if code is None:
            continue
        correct = _block_value(block, "correct_responses")
        err = _block_value(block, "error_responses")
        timeout = _block_value(block, "timeout_responses")
        total = np.nansum([correct, err, timeout])
        tests[code] = {
            "rt": _block_value(block, "reactionTime"),
            "rt_std": _block_value(block, "reactionTime", 1),
            "correct": correct,
            "err": err,
            "timeout": timeout,
            "accuracy": 100.0 * correct / total if pd.notna(correct) and total > 0 else np.nan,
            **_biomarker_values(block, biomarkers),
        }
    return tests


def _read_calibration_csv_blocks(folders):
    """The calibration blocks of the subject's recording folders, in order.

    Same collection as ``variation_evaluation._build_subject_workbook``, so the
    n-th block is the ``calibration_<n>`` sheet.
    """
    blocks = []
    for fld in folders:
        cal_csv = Path(fld) / "nextmind_calibration_results.csv"
        if cal_csv.is_file():
            try:
                blocks.extend(_parse_delimited_blocks(cal_csv))
            except Exception as e:
                warning(f"could not read the calibration blocks of {Path(fld).name}: {e}")
    return blocks


def _read_calibrations(xls, biomarkers, csv_blocks, sounds):
    """One dict per ``calibration_<n>`` sheet, in session order.

    The number of trials and the mean ``maxConfidence`` are only in the raw
    CSV, so they stay NaN when the matching block is missing.
    """
    sessions = []
    for sheet in sorted((s for s in xls.sheet_names if s.startswith("calibration_")),
                        key=_session_index):
        blocks = _read_blocks(xls, sheet)
        if not blocks:
            continue
        block = blocks[0][1]
        idx = _session_index(sheet)
        succ = _block_value(block, "maxConfidence_success_count")
        trials, mean_conf = np.nan, np.nan
        if 0 < idx <= len(csv_blocks) and "maxConfidence" in csv_blocks[idx - 1].columns:
            conf = pd.to_numeric(csv_blocks[idx - 1]["maxConfidence"], errors="coerce")
            trials = float(conf.notna().sum())
            mean_conf = float(conf.mean())
            if pd.isna(succ):
                succ = float((conf >= _CONFIDENCE_SUCCESS).sum())
        sessions.append({
            "session": sheet,
            "sound": SOUND_LABELS.get(sounds.get(sheet)),
            "trials": trials,
            "succ": succ,
            "succ_rate": 100.0 * succ / trials if pd.notna(succ) and trials > 0 else np.nan,
            "mean_conf": mean_conf,
            "onset_diff": _block_value(block, "diff_onset_maxconf_sec"),
            **_biomarker_values(block, biomarkers),
        })
    return sessions


def _read_vise_sessions(xls, biomarkers, sounds):
    """One dict per ``visechallenge_<n>`` sheet, in session order.

    The task duration is the mean action duration times the number of actions
    of the session, i.e. the time spent in the assembly actions.
    """
    sessions = []
    for sheet in sorted((s for s in xls.sheet_names if s.startswith("visechallenge_")),
                        key=_session_index):
        block = next((b for title, b in _read_blocks(xls, sheet)
                      if title.lower() == "global"), None)
        if block is None:
            continue
        action_dur = _block_value(block, "action_duration")
        n_actions = _block_value(block, "action_duration", 2)
        sessions.append({
            "session": sheet,
            "sound": SOUND_LABELS.get(sounds.get(sheet)),
            "task_duration": action_dur * n_actions,
            "action_duration": action_dur,
            "n_actions": n_actions,
            "correct": _block_value(block, "correct_selections"),
            "wrong": _block_value(block, "wrong_selections"),
            "sel_interval": _block_value(block, "correct_selection_interval"),
            **_biomarker_values(block, biomarkers),
        })
    return sessions


def _collect_subjects(results_root, verbose=True):
    """Read every subject of ``RESULTS`` that has a ``variations.xlsx``.

    Returns:
        tuple[list[dict], tuple[str, str, str]]: one record per subject
        (``subject``, ``rec``, ``all_recs``, ``tests``, ``calibrations``,
        ``vise``) and the three biomarkers (CL, CS, AT).
    """
    recordings = sorted(
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub")
    )
    if not recordings:
        warning("No valid subject recordings found in RESULTS.")
        return [], DEFAULT_BIOMARKERS

    missing = [r for r in recordings if not (results_root / r / "variations.xlsx").is_file()]
    if missing:
        info(f"variations.xlsx missing for {len(missing)} subject(s). Generating variations...")
        try:
            run_variation_evaluation()
        except Exception as e:
            warning(f"Could not run variation evaluation: {e}")

    biomarkers = _resolve_winning_biomarkers(results_root)
    if verbose:
        info(f"Analyzed biomarkers: Cognitive Load = {biomarkers[0]}, "
             f"Cognitive Stress = {biomarkers[1]}, Attention = {biomarkers[2]}")

    subjects = []
    for rec in recordings:
        var_xlsx = results_root / rec / "variations.xlsx"
        if not var_xlsx.is_file():
            continue

        # Split sessions (RECORDS/notes.csv) are merged as in the rest of the pipeline
        records_dir = _find_subject_records_dir(rec, results_root)
        folders, meta = DataManager.get_subject_recording_folders(
            records_dir or (results_root / rec))
        sounds = subject_session_sounds(records_dir)

        with pd.ExcelFile(var_xlsx) as xls:
            subjects.append({
                "subject": rec.split("__")[0],
                "rec": rec,
                "all_recs": meta.get("all_recs", [rec]),
                "tests": _read_cognitive_tests(xls, biomarkers),
                "calibrations": _read_calibrations(
                    xls, biomarkers, _read_calibration_csv_blocks(folders), sounds),
                "vise": _read_vise_sessions(xls, biomarkers, sounds),
            })

    if not subjects:
        warning("No subjects could be processed.")
    return subjects, biomarkers


# =============================================================================
# COHORT TABLE (shared with Option 10)
# =============================================================================

def _cohort_row(subj):
    """The subject's row of the cohort table."""
    vise, cals, tests = subj["vise"], subj["calibrations"], subj["tests"]
    last_cal = cals[-1] if cals else {}
    all_recs = subj["all_recs"]
    is_split = len(all_recs) > 1
    wrong = [v["wrong"] for v in vise if pd.notna(v["wrong"])]

    row = {
        "subject": subj["rec"],
        "display": subj["rec"] + (f" [part {'+'.join(all_recs)}]" if is_split else ""),
        "is_split": is_split,
        "all_recs": all_recs,
        "mean_task_duration": _mean(v["task_duration"] for v in vise),
        "mean_action_duration": _mean(v["action_duration"] for v in vise),
        "total_errors": float(np.sum(wrong)) if wrong else np.nan,
        "mean_errors": _mean(wrong),
        "last_cal_name": last_cal.get("session"),
        "last_cal_succ": last_cal.get("succ", np.nan),
        "last_cal_mean_conf": last_cal.get("mean_conf", np.nan),
    }
    for code in ("cl", "cs", "at"):
        row[f"vise_{code}"] = _mean(v[code] for v in vise)
    # Overall: every task except the baseline counts once
    for code in ("cl", "cs", "at"):
        row[f"overall_{code}"] = _mean(
            [t[code] for t in tests.values()]
            + [c[code] for c in cals]
            + [v[code] for v in vise])
    for task, _ in _STANDARD_TASKS:
        for field in ("rt", "err", "cl", "cs", "at"):
            row[f"{task}_{field}"] = tests[task][field]
    return row


def build_cohort_dataframe(results_root=None, records_root=None, verbose=True):
    """
    Build the cohort-level table of per-subject experimental metrics (assembly duration
    and errors, calibration performance, cognitive variations, standard cognitive tests).

    Used by the single-subject summary (Option 10) to place a subject in the cohort.

    Returns:
        tuple[pd.DataFrame | None, tuple[str, str, str]]: (cohort table, (cl_bm, cs_bm, at_bm))
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)

    subjects, biomarkers = _collect_subjects(results_root, verbose=verbose)
    if not subjects:
        return None, biomarkers
    return pd.DataFrame([_cohort_row(s) for s in subjects]), biomarkers


# =============================================================================
# WORKBOOK HELPERS
# =============================================================================

def _cell_value(value, kind):
    """A value ready for openpyxl: None for missing, int for counts."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if kind == "int":
        return int(round(float(value)))
    return value


def _write_table(ws, columns, rows, summary_groups=None, start_row=1, label_col=0,
                 col_groups=None, row_block_key=None):
    """Write a table with a styled header, one row per record and summary rows.

    Args:
        ws: the openpyxl worksheet.
        columns: list of ``(header, key, kind)``; ``kind`` is ``"text"``,
            ``"int"``, ``"f2"``, ``"f3"`` or ``"f4"``.
        rows: list of dicts, one per record.
        summary_groups: list of ``(label, rows_subset)``. For each group five
            rows are added after the data (Mean, Std, Min, Max, N) over the
            numeric columns. ``None`` means one group with all the rows;
            an empty list means no summary.
        start_row: the row of the header.
        label_col: index of the column that hosts the summary labels.
        col_groups: list of ``(first column, fill)``, columns 1-based. Each
            entry opens a group of columns that runs up to the next entry: a
            black medium line is drawn on its left from the header to the
            last summary row, and its header cells take ``fill`` (``None``
            keeps the default one).
        row_block_key: key of the records; a black medium line is drawn above
            the first row of every run of records that share its value (e.g.
            ``"subject"`` separates the sessions of two subjects).

    Returns:
        int: the first free row after the table.
    """
    for c_idx, (header, _, _) in enumerate(columns, 1):
        cell = ws.cell(row=start_row, column=c_idx, value=header)
        cell.font = _FONT_BOLD
        cell.fill = _FILL_HEADER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    r_idx = start_row
    for record in rows:
        r_idx += 1
        for c_idx, (_, key, kind) in enumerate(columns, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=_cell_value(record.get(key), kind))
            if kind in _NUMBER_FORMATS:
                cell.number_format = _NUMBER_FORMATS[kind]
    if rows:
        ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(columns))}{r_idx}"

    if summary_groups is None:
        summary_groups = [("", rows)]
    stats = (
        ("Mean", lambda s: s.mean(), None),
        ("Std", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan, None),
        ("Min", lambda s: s.min(), None),
        ("Max", lambda s: s.max(), None),
        ("N", lambda s: float(len(s)), "0"),
    )
    for label, subset in summary_groups:
        if not subset:
            continue
        r_idx += 1  # empty row before each summary group
        for stat_name, func, forced_format in stats:
            r_idx += 1
            text = f"{stat_name} - {label}" if label else stat_name
            ws.cell(row=r_idx, column=label_col + 1, value=text)
            for c_idx, (_, key, kind) in enumerate(columns, 1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.font = _FONT_BOLD
                cell.fill = _FILL_SUMMARY
                if kind == "text":
                    continue
                series = pd.to_numeric(pd.Series([rec.get(key) for rec in subset]),
                                       errors="coerce").dropna()
                value = func(series) if not series.empty else np.nan
                if stat_name == "N":
                    value = float(len(series))
                cell.value = None if pd.isna(value) else float(value)
                cell.number_format = forced_format or (
                    "0.00" if kind == "int" and stat_name in ("Mean", "Std")
                    else _NUMBER_FORMATS[kind])

    # Lines between the groups of columns and between the blocks of rows
    starts = sorted(col_groups or [], key=lambda g: g[0])
    for i, (first_col, fill) in enumerate(starts):
        last_col = starts[i + 1][0] - 1 if i + 1 < len(starts) else len(columns)
        if fill is not None:
            for c_idx in range(first_col, last_col + 1):
                ws.cell(row=start_row, column=c_idx).fill = fill
        for row in range(start_row, r_idx + 1):
            apply_border(ws.cell(row=row, column=first_col), left=GROUP_SIDE)
    if row_block_key:
        previous = None
        for offset, record in enumerate(rows, 1):
            value = record.get(row_block_key)
            if offset > 1 and value != previous:
                for c_idx in range(1, len(columns) + 1):
                    apply_border(ws.cell(row=start_row + offset, column=c_idx), top=GROUP_SIDE)
            previous = value
    return r_idx + 1


def _finish_sheet(ws, freeze="B2"):
    """Freeze the header and the subject column, and fit the column widths."""
    ws.freeze_panes = freeze
    autofit_columns(ws, min_width=12)


def _biomarker_columns(biomarkers, prefix="", key_prefix=""):
    """The three ``CL / CS / AT`` column definitions."""
    return [
        (f"{prefix}{name} Δ% ({bm})", f"{key_prefix}{code}", "f2")
        for name, code, bm in zip(("CL", "CS", "AT"), ("cl", "cs", "at"), biomarkers)
    ]


# =============================================================================
# SHEETS
# =============================================================================

def _sheet_cognitive_tests(wb, subjects, biomarkers):
    """``cognitive_tests``: one row per subject, one group of columns per test."""
    ws = wb.create_sheet("cognitive_tests")
    columns = [("Subject", "subject", "text")]
    col_groups = []
    for code, label in _STANDARD_TASKS:
        col_groups.append((len(columns) + 1, _TASK_FILLS.get(code)))
        columns += [
            (f"{label} RT mean (s)", f"{code}_rt", "f2"),
            (f"{label} RT std (s)", f"{code}_rt_std", "f2"),
            (f"{label} correct", f"{code}_correct", "int"),
            (f"{label} errors", f"{code}_err", "int"),
            (f"{label} timeouts", f"{code}_timeout", "int"),
            (f"{label} accuracy (%)", f"{code}_accuracy", "f2"),
        ] + _biomarker_columns(biomarkers, prefix=f"{label} ", key_prefix=f"{code}_")

    rows = []
    for subj in subjects:
        row = {"subject": subj["subject"]}
        for code, _ in _STANDARD_TASKS:
            row.update({f"{code}_{k}": v for k, v in subj["tests"][code].items()})
        rows.append(row)
    _write_table(ws, columns, rows, col_groups=col_groups)
    _finish_sheet(ws)
    return rows


_CALIBRATION_COLUMNS = [
    ("Subject", "subject", "text"),
    ("Session", "session", "text"),
    ("Sound", "sound", "text"),
    ("Trials", "trials", "int"),
    (f"Successes (maxConfidence >= {_CONFIDENCE_SUCCESS})", "succ", "int"),
    ("Success rate (%)", "succ_rate", "f2"),
    ("Mean maxConfidence", "mean_conf", "f4"),
    ("Onset to maxConfidence (s)", "onset_diff", "f2"),
]


#: Calibration figures averaged over the sessions of a subject.
_CALIBRATION_MEAN_KEYS = ("trials", "succ", "succ_rate", "mean_conf", "onset_diff",
                          "cl", "cs", "at")


def _calibration_mean_row(subject, sessions):
    """Mean of the calibration figures over the sessions of one subject.

    Every session weighs the same, whatever its number of trials. The sessions
    without a successful trial have no onset-to-maxConfidence time and are
    skipped for that column only.
    """
    row = {
        "subject": subject,
        "n_sessions": len(sessions),
        "succ_total": float(np.nansum([s["succ"] for s in sessions])),
    }
    row.update({key: _mean(s[key] for s in sessions) for key in _CALIBRATION_MEAN_KEYS})
    return row


def _sheet_calibration(wb, subjects, biomarkers):
    """``calibration`` (every session) and ``calibration_mean`` (one row per subject).

    Returns:
        list[dict]: the rows of ``calibration_mean``, one per subject.
    """
    bm_columns = _biomarker_columns(biomarkers)
    columns = _CALIBRATION_COLUMNS + bm_columns
    # Subject, Session, Sound | performance | biomarkers
    col_groups = [(4, _FILL_PERFORMANCE), (len(_CALIBRATION_COLUMNS) + 1, _FILL_BIOMARKERS)]
    all_rows, mean_rows = [], []
    for subj in subjects:
        sessions = [{"subject": subj["subject"], **c} for c in subj["calibrations"]]
        all_rows += sessions
        if sessions:
            mean_rows.append(_calibration_mean_row(subj["subject"], sessions))

    ws = wb.create_sheet("calibration")
    _write_table(ws, columns, all_rows, col_groups=col_groups, row_block_key="subject")
    _finish_sheet(ws, freeze="C2")

    # Mean per subject. The counts keep the decimals of the mean.
    ws = wb.create_sheet("calibration_mean")
    mean_columns = [
        ("Subject", "subject", "text"),
        ("Sessions", "n_sessions", "int"),
        ("Trials per session", "trials", "f2"),
        (f"Successes per session (maxConfidence >= {_CONFIDENCE_SUCCESS})", "succ", "f2"),
        ("Successes (total)", "succ_total", "int"),
        ("Success rate (%)", "succ_rate", "f2"),
        ("Mean maxConfidence", "mean_conf", "f4"),
        ("Onset to maxConfidence (s)", "onset_diff", "f2"),
    ]
    _write_table(ws, mean_columns + bm_columns, mean_rows,
                 col_groups=[(3, _FILL_PERFORMANCE), (len(mean_columns) + 1, _FILL_BIOMARKERS)])
    _finish_sheet(ws)
    return mean_rows


_VISE_METRIC_COLUMNS = [
    ("Task duration (s)", "task_duration", "f2"),
    ("Action duration (s)", "action_duration", "f2"),
    ("Correct selections", "correct", "int"),
    ("Wrong selections", "wrong", "int"),
    ("Correct selection interval (s)", "sel_interval", "f2"),
]
_VISE_KEYS = [key for _, key, _ in _VISE_METRIC_COLUMNS] + ["cl", "cs", "at"]


def _vise_mean_row(subject, sessions):
    """Mean of the Vise metrics over a group of sessions of one subject."""
    row = {
        "subject": subject,
        "n_sessions": len(sessions),
        "sessions": ", ".join(s["session"] for s in sessions),
        "wrong_total": float(np.nansum([s["wrong"] for s in sessions])),
    }
    row.update({key: _mean(s[key] for s in sessions) for key in _VISE_KEYS})
    return row


def _sheet_vise(wb, subjects, biomarkers):
    """The two Vise Challenge sheets: per session and per subject.

    Returns:
        list[dict]: the rows of ``visechallenge_mean``, one per subject.
    """
    bm_columns = _biomarker_columns(biomarkers)

    # Per session
    ws = wb.create_sheet("visechallenge")
    columns = ([("Subject", "subject", "text"), ("Session", "session", "text"),
                ("Sound", "sound", "text"), ("Actions", "n_actions", "int")]
               + _VISE_METRIC_COLUMNS + bm_columns)
    # Subject, Session, Sound | performance | biomarkers
    _write_table(ws, columns,
                 [{"subject": s["subject"], **v} for s in subjects for v in s["vise"]],
                 col_groups=[(4, _FILL_PERFORMANCE), (len(columns) - 2, _FILL_BIOMARKERS)],
                 row_block_key="subject")
    _finish_sheet(ws, freeze="C2")

    # Mean per subject. The float columns of the counts keep the decimals of the mean.
    mean_metric_columns = [(h, k, "f2") for h, k, _ in _VISE_METRIC_COLUMNS]
    mean_metric_columns.insert(4, ("Wrong selections (total)", "wrong_total", "int"))
    ws = wb.create_sheet("visechallenge_mean")
    columns = ([("Subject", "subject", "text"), ("Sessions", "n_sessions", "int")]
               + mean_metric_columns + bm_columns)
    mean_rows = [_vise_mean_row(s["subject"], s["vise"]) for s in subjects if s["vise"]]
    _write_table(ws, columns, mean_rows,
                 col_groups=[(3, _FILL_PERFORMANCE), (len(columns) - 2, _FILL_BIOMARKERS)])
    _finish_sheet(ws)
    return mean_rows


def _sheet_trends(wb, subjects, biomarkers, results_root):
    """``trends``: direction of CL, CS and AT inside every task of every subject.

    One row per subject and task (cognitive tests, calibrations, Vise
    sessions). For each biomarker: the class of its time course, the fitted
    change from the start to the end of the task and the p-value of the term
    that decides the class (see ``modules.plotter.trend``); then the same
    p-value corrected for multiple tests with Holm and the class that is left
    after the correction (see ``task_trends.cohort_session_trends``).
    """
    ws = wb.create_sheet("trends")
    columns = [("Subject", "subject", "text"), ("Task", "task", "text")]
    col_groups = []
    fills = (_FILL_SART, _FILL_BIOMARKERS, _FILL_STROOP)
    for (name, code, bm), fill in zip(zip(("CL", "CS", "AT"), ("cl", "cs", "at"), biomarkers), fills):
        col_groups.append((len(columns) + 1, fill))
        columns += [
            (f"{name} trend ({bm})", f"{code}_trend", "text"),
            (f"{name} change start → end", f"{code}_change", "f2"),
            (f"{name} p", f"{code}_p", "f3"),
            (f"{name} p Holm", f"{code}_p_holm", "f3"),
            (f"{name} trend after Holm", f"{code}_trend_holm", "text"),
        ]
    cohort = cohort_session_trends(results_root, [s["rec"] for s in subjects], biomarkers)
    rows = []
    for subj in subjects:
        for entry in cohort[subj["rec"]]:
            row = {"subject": subj["subject"], "task": entry["label"]}
            for code, bm in zip(("cl", "cs", "at"), biomarkers):
                text, change, p, p_holm, text_holm = trend_cells(
                    entry["trends"].get(bm), entry["holm"].get(bm))
                row.update({f"{code}_trend": text, f"{code}_change": change, f"{code}_p": p,
                            f"{code}_p_holm": p_holm, f"{code}_trend_holm": text_holm})
            rows.append(row)
    _write_table(ws, columns, rows, summary_groups=[], col_groups=col_groups,
                 row_block_key="subject")
    if not rows:
        ws.cell(row=2, column=1,
                value="No ANALYSIS_RES window series found for the subjects.").font = _FONT_NOTE
    _finish_sheet(ws, freeze="C2")


def _load_sus(records_root):
    """SUS answers and scores of every subject, from the raw questionnaire CSV.

    The file is ``RECORDS/forms/*SUS*.csv``: one row per subject, the ten
    answers (1-5) after the timestamp and the ``ID Tester`` column. The score
    uses the same formula as the questionnaire summary (Option 7).

    Returns:
        tuple[list[dict], list[str]]: one dict per subject (``subject``,
        ``q1`` ... ``q10``, ``positive``, ``negative``, ``sus``, ``rating``,
        ``z``) and the ten item texts. Two empty lists if the file is missing
        or has no valid row.
    """
    forms_dir = Path(records_root) / "forms"
    candidates = sorted(forms_dir.glob("*SUS*.csv")) if forms_dir.is_dir() else []
    if not candidates:
        warning(f"SUS answers not found in {forms_dir}.")
        return [], []
    try:
        df = pd.read_csv(candidates[0])
    except Exception as e:
        warning(f"Could not read {candidates[0].name}: {e}")
        return [], []
    item_cols = [c for c in df.columns if c not in ("Informazioni cronologiche", "ID Tester")]
    if len(item_cols) != 10 or "ID Tester" not in df.columns:
        warning(f"{candidates[0].name}: expected 'ID Tester' and 10 items, found {len(item_cols)}.")
        return [], []

    rows = []
    for _, r in df.iterrows():
        answers = pd.to_numeric(r[item_cols], errors="coerce")
        sid = str(r["ID Tester"]).strip()
        if answers.isna().any() or not sid.replace(".", "", 1).isdigit():
            warning(f"{candidates[0].name}: row of subject '{sid}' skipped (missing or invalid answers).")
            continue
        answers = answers.astype(int).tolist()
        positive = sum(a - 1 for a in answers[0::2])
        negative = sum(5 - a for a in answers[1::2])
        score = 2.5 * (positive + negative)
        rows.append({
            "subject": f"Sub{int(float(sid))}",
            **{f"q{i}": a for i, a in enumerate(answers, 1)},
            "positive": positive, "negative": negative,
            "sus": score, "rating": sus_rating(score),
        })
    rows.sort(key=lambda row: row["subject"])
    scores = pd.Series([row["sus"] for row in rows], dtype=float)
    mean, std = scores.mean(), scores.std(ddof=1)
    for row, score in zip(rows, scores):
        row["z"] = (score - mean) / std if std and pd.notna(std) else np.nan
    return rows, [str(c).strip() for c in item_cols]


def _sheet_sus(wb, sus_rows, sus_items):
    """``sus``: one row per subject with the ten answers, the scores and the z-score.

    The rows under the table give the mean answer to every item. The texts of
    the items are listed below: the odd ones are positive statements (5 is the
    best answer), the even ones negative (1 is the best answer).
    """
    ws = wb.create_sheet("sus")
    columns = ([("Subject", "subject", "text")]
               + [(f"Q{i}", f"q{i}", "int") for i in range(1, 11)]
               + [("Positive score (odd items)", "positive", "int"),
                  ("Negative score (even items)", "negative", "int"),
                  ("SUS score (0-100)", "sus", "f2"),
                  ("Rating", "rating", "text"),
                  ("Z-score", "z", "f2")])
    if not sus_rows:
        _write_table(ws, columns, [], summary_groups=[])
        ws.cell(row=2, column=1,
                value="SUS answers not available (RECORDS/forms/*SUS*.csv).").font = _FONT_NOTE
        _finish_sheet(ws)
        return
    # Subject | the ten answers | the scores
    row = _write_table(ws, columns, sus_rows, col_groups=[(2, None), (12, _FILL_PERFORMANCE)])
    for i in range(1, 11):  # green = positive statement, orange = negative statement
        ws.cell(row=1, column=1 + i).fill = _FILL_POSITIVE if i % 2 else _FILL_BIOMARKERS
    _finish_sheet(ws)

    row += 1
    ws.cell(row=row, column=1,
            value="Items (answers from 1 = strongly disagree to 5 = strongly agree)").font = _FONT_BOLD
    for i, text in enumerate(sus_items, 1):
        row += 1
        ws.cell(row=row, column=1, value=f"Q{i}")
        kind = "positive statement: 5 is the best answer" if i % 2 else \
            "negative statement: 1 is the best answer"
        ws.cell(row=row, column=2, value=f"{text}  [{kind}]")


def _readme_sections(sheet_names, biomarkers):
    """Text of the ``readme`` sheet of ``subject_summary.xlsx``.

    Args:
        sheet_names: the sheets written in the workbook; only these are described.
        biomarkers: the three biomarkers (CL, CS, AT).

    Returns:
        list: ``(heading, [(item, explanation), ...])`` for ``write_readme_sheet``.
    """
    cl_bm, cs_bm, at_bm = biomarkers
    start = [
        ("What this file is",
         "The values of every single SUBJECT: one row is one subject, or one session "
         "of a subject. The means of the whole group are in variation_summary.xlsx."),
        ("Cognitive tests (Stroop, SART, Arithmetic)", "Sheet 'cognitive_tests'."),
        ("NextMind calibration",
         "'calibration': every calibration session. 'calibration_mean': one row per "
         "subject, the mean of its calibrations."),
        ("NextMind assembly (Vise Challenge)",
         "'visechallenge': every assembly session. 'visechallenge_mean': one row per "
         "subject, the mean of its sessions."),
        ("Does a biomarker rise or fall DURING a task?", "Sheet 'trends'."),
        ("Usability questionnaire", "Sheet 'sus': the ten answers and the score."),
        ("Statistical tests", "None in this file: it holds the values only."),
    ]
    general = [
        ("CL, CS, AT",
         f"The three EEG biomarkers chosen by the validation: CL = cognitive load "
         f"({cl_bm}), CS = cognitive stress ({cs_bm}), AT = attention ({at_bm})."),
        ("Δ%", variation_definition()),
        ("Rows under each table",
         "Mean, Std (sample standard deviation), Min, Max and N over the rows of the "
         "table. N is the number of rows that have a value in that column."),
        ("Lines and colours",
         "A black vertical line separates two groups of columns: one cognitive test "
         "from the next, or the performance columns (blue header) from the biomarkers "
         "(orange header). A black horizontal line separates one subject from the "
         "next where a subject has more than one row."),
        ("Empty cell", "The value does not exist for that subject (task not done or not recorded)."),
    ]
    sheets = {
        "cognitive_tests":
            "One row per subject, one group of columns per test. RT mean / RT std: "
            "reaction time in seconds over the answered trials of the subject "
            "(timeouts excluded). correct / errors / timeouts: number of trials. "
            "accuracy (%) = correct / (correct + errors + timeouts) * 100.",
        "calibration":
            "One row per calibration session. Trials: trials of the session. "
            f"Successes: trials whose maxConfidence reaches {_CONFIDENCE_SUCCESS}. "
            "Success rate (%) = successes / trials * 100. Mean maxConfidence: mean, "
            "over all the trials, of the highest confidence reached in each trial. "
            "Onset to maxConfidence (s): seconds from the start of a trial to its "
            "highest confidence, mean over the successful trials only (empty when no "
            "trial succeeds). Sound: background sound read from the interval markers.",
        "calibration_mean":
            "The same figures averaged over all the calibration sessions of the "
            "subject. Every session weighs the same. Sessions: how many calibrations "
            "the subject did. Successes (total): sum over the sessions.",
        "visechallenge":
            "One row per assembly session. Task duration (s) = action duration * "
            "number of actions: the time spent inside the assembly actions, pauses "
            "between actions excluded. Action duration (s): mean seconds per action. "
            "Correct / Wrong selections: selections in the session. Correct selection "
            "interval (s): mean seconds between two correct selections in a row.",
        "visechallenge_mean":
            "Mean of the assembly sessions of each subject. Wrong selections (total): "
            "sum over the sessions.",
        "trends":
            "One row per subject and task. For each biomarker the windows of the task "
            "are split into 10 consecutive blocks; the median of each block is fitted "
            "with a line and with a parabola. Trend: rising / falling when the slope "
            "of the line is significant (p < 0.05) and the change is at least 5 "
            "points; rises then falls / falls then rises when the bend of the "
            "parabola is significant and its turning point is inside the task; flat "
            "otherwise; n/a with too few windows. Change start -> end: fitted value "
            "at the end of the task minus fitted value at the start, in Δ% points. "
            "p: p-value of the term that decides the class, NOT corrected. p Holm: "
            "the same p-value corrected for multiple tests with the Holm method; the "
            "tests corrected together are those of one task and one biomarker over "
            "all the subjects (e.g. CL in the Stroop: one test per subject). Trend "
            "after Holm: the same class if p Holm is still below 0.05, otherwise "
            "flat. Read 'trend' as what each subject shows, 'trend after Holm' as "
            "what holds once the number of tests is taken into account. A short task (a "
            "calibration lasts about 70 s) has little data: 'flat' there means 'no "
            "trend could be shown', not 'no trend'. Δ% in the other sheets is the "
            "mean level over the task; this sheet is its direction.",
        "sus":
            "System Usability Scale, from the raw answers in RECORDS/forms. Q1 ... "
            "Q10: the answer to each item, from 1 (strongly disagree) to 5 (strongly "
            "agree); the texts are under the table. Odd items (green) are positive "
            "statements, even items (orange) negative ones. Positive score: sum of "
            "(answer - 1) over the odd items. Negative score: sum of (5 - answer) "
            "over the even items. SUS score = (positive + negative) * 2.5, from 0 to "
            "100. Z-score = (SUS of the subject - group mean) / group standard "
            "deviation. The 'Mean' row under the table is the mean answer per item.",
    }
    return [
        ("Start here: which sheet answers which question", start),
        ("How the numbers are computed", general),
        ("Sheets", [(name, text) for name, text in sheets.items() if name in sheet_names]),
    ]


# =============================================================================
# ENTRYPOINT (OPTION 9)
# =============================================================================

def run_subject_summary(results_root=None, records_root=None):
    """
    Main entrypoint for Option 9: write the subject summary workbook
    ``RESULTS/subject_summary.xlsx`` (see the module docstring for its sheets).

    Args:
        results_root: the ``RESULTS`` folder; defaults to the project one.
        records_root: the ``RECORDS`` folder, read for the SUS answers;
            defaults to the one next to ``results_root``.

    Returns:
        Path | None: the workbook path, or None if no subject could be read.
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)
    records_root = Path(records_root) if records_root else results_root.parent / "RECORDS"

    print("\n" + "=" * 70)
    print("  SUBJECT SUMMARY (Option 9)")
    print("=" * 70)
    print(f"Reading subjects from: {results_root}")

    subjects, biomarkers = _collect_subjects(results_root, verbose=True)
    if not subjects:
        return None

    wb = Workbook()
    wb.remove(wb.active)

    _sheet_cognitive_tests(wb, subjects, biomarkers)
    _sheet_calibration(wb, subjects, biomarkers)
    _sheet_vise(wb, subjects, biomarkers)
    _sheet_trends(wb, subjects, biomarkers, results_root)

    sus_rows, sus_items = _load_sus(records_root)
    _sheet_sus(wb, sus_rows, sus_items)
    write_readme_sheet(wb, f"{Path(OUTPUT_FILENAME).name}: how to read this file",
                       _readme_sections(wb.sheetnames, biomarkers))

    out_file = results_root / OUTPUT_FILENAME
    try:
        wb.save(out_file)
    except PermissionError:
        warning(f"Could not write {out_file}: close the file in Excel and run the option again.")
        return None

    print(f"Subjects: {len(subjects)} | calibrations: "
          f"{sum(len(s['calibrations']) for s in subjects)} | Vise sessions: "
          f"{sum(len(s['vise']) for s in subjects)}")
    print(f"\n[OK] Workbook saved to: {out_file}")
    return out_file


if __name__ == "__main__":
    run_subject_summary()
