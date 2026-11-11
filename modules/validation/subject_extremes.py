"""
subject_extremes.py
===================
Cohort summary workbook (Option 9): every subject-level figure of the
experiment in one Excel file, ``RESULTS/subject_extremes_summary.xlsx``.

Sheets:

- ``cognitive_tests``     one row per subject: SART, Stroop and Arithmetic.
- ``calibration``         one row per subject and calibration session.
- ``last_calibration``    one row per subject: the last calibration only.
- ``visechallenge``       one row per subject and Vise Challenge session.
- ``visechallenge_mean``  one row per subject: mean over the Vise sessions.
- ``visechallenge_sound`` one row per subject and background sound (the
  ``marker_value`` of ``*_intervalMarker.csv``, when different from 0).
- ``correlations``        Spearman correlations between the subject metrics.
- ``sus``                 System Usability Scale scores.
- ``extremes``            minimum, maximum and outlier subjects per metric.

The figures come from the per-subject ``variations.xlsx`` (Option 2), the
calibration CSVs and interval markers in ``RECORDS`` and
``RESULTS/forms/forms_summary.xlsx`` (Option 7).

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
from .xlsx_style import autofit_columns
from modules.processing.data_loader import DataManager
from ..logging_utils import info, warning

OUTPUT_FILENAME = "subject_extremes_summary.xlsx"

DEFAULT_BIOMARKERS = ("ratio.tli.avg", "band.betah.avg", "ratio.ei.avg")

#: The three standard cognitive tests: code used in the column names and label.
_STANDARD_TASKS = (("sart", "SART"), ("stroop", "Stroop"),
                   ("arithmetic", "Arithmetic"))

#: A calibration trial counts as a success from this ``maxConfidence`` up.
_CONFIDENCE_SUCCESS = 0.999

#: |z| from which a subject is listed as an outlier in the ``extremes`` sheet.
_OUTLIER_Z = 2.0

#: Significance threshold used to highlight and list the correlations.
_ALPHA = 0.05

_FONT_BOLD = Font(name="Calibri", size=11, bold=True)
_FONT_NOTE = Font(name="Calibri", size=11, italic=True, color="595959")
_FILL_HEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_FILL_SUMMARY = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
_FILL_SIGNIFICANT = PatternFill(start_color="FFE699", end_color="FFE699", fill_type="solid")

_NUMBER_FORMATS = {"int": "0", "f2": "0.00", "f4": "0.0000"}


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


def _write_table(ws, columns, rows, summary_groups=None, start_row=1, label_col=0):
    """Write a table with a styled header, one row per record and summary rows.

    Args:
        ws: the openpyxl worksheet.
        columns: list of ``(header, key, kind)``; ``kind`` is ``"text"``,
            ``"int"``, ``"f2"`` or ``"f4"``.
        rows: list of dicts, one per record.
        summary_groups: list of ``(label, rows_subset)``. For each group five
            rows are added after the data (Mean, Std, Min, Max, N) over the
            numeric columns. ``None`` means one group with all the rows;
            an empty list means no summary.
        start_row: the row of the header.
        label_col: index of the column that hosts the summary labels.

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
    for code, label in _STANDARD_TASKS:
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
    _write_table(ws, columns, rows)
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


def _sheet_calibration(wb, subjects, biomarkers):
    """``calibration`` (every session) and ``last_calibration`` (the last one)."""
    columns = _CALIBRATION_COLUMNS + _biomarker_columns(biomarkers)
    all_rows, last_rows = [], []
    for subj in subjects:
        sessions = [{"subject": subj["subject"], **c} for c in subj["calibrations"]]
        all_rows += sessions
        if sessions:
            last_rows.append(sessions[-1])

    ws = wb.create_sheet("calibration")
    _write_table(ws, columns, all_rows)
    _finish_sheet(ws, freeze="C2")

    ws = wb.create_sheet("last_calibration")
    _write_table(ws, columns, last_rows)
    _finish_sheet(ws, freeze="C2")
    return last_rows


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
    """The three Vise Challenge sheets: per session, per subject and per sound."""
    bm_columns = _biomarker_columns(biomarkers)

    # Per session
    ws = wb.create_sheet("visechallenge")
    columns = ([("Subject", "subject", "text"), ("Session", "session", "text"),
                ("Sound", "sound", "text"), ("Actions", "n_actions", "int")]
               + _VISE_METRIC_COLUMNS + bm_columns)
    _write_table(ws, columns,
                 [{"subject": s["subject"], **v} for s in subjects for v in s["vise"]])
    _finish_sheet(ws, freeze="C2")

    # Mean per subject. The float columns of the counts keep the decimals of the mean.
    mean_metric_columns = [(h, k, "f2") for h, k, _ in _VISE_METRIC_COLUMNS]
    mean_metric_columns.insert(4, ("Wrong selections (total)", "wrong_total", "int"))
    ws = wb.create_sheet("visechallenge_mean")
    columns = ([("Subject", "subject", "text"), ("Sessions", "n_sessions", "int")]
               + mean_metric_columns + bm_columns)
    mean_rows = [_vise_mean_row(s["subject"], s["vise"]) for s in subjects if s["vise"]]
    _write_table(ws, columns, mean_rows)
    _finish_sheet(ws)

    # Mean per subject and sound; sessions with an undefined sound (0) are left out
    ws = wb.create_sheet("visechallenge_sound")
    columns = ([("Subject", "subject", "text"), ("Sound", "sound", "text"),
                ("Sessions", "n_sessions", "int"), ("Session names", "sessions", "text")]
               + mean_metric_columns + bm_columns)
    sound_rows = []
    for subj in subjects:
        for label in SOUND_LABELS.values():
            sessions = [v for v in subj["vise"] if v["sound"] == label]
            if sessions:
                sound_rows.append({**_vise_mean_row(subj["subject"], sessions), "sound": label})
    if sound_rows:
        groups = [(label, [r for r in sound_rows if r["sound"] == label])
                  for label in SOUND_LABELS.values()]
        _write_table(ws, columns, sound_rows, summary_groups=groups)
    else:
        _write_table(ws, columns, [], summary_groups=[])
        ws.cell(row=2, column=1,
                value="No background sound defined in the interval markers "
                      "(marker_value is 0 everywhere).").font = _FONT_NOTE
    _finish_sheet(ws, freeze="C2")
    return mean_rows


def _load_sus(results_root):
    """The ``sus`` sheet of ``forms/forms_summary.xlsx`` as a list of dicts.

    The questionnaire summary (Option 7) is run when the file is missing.
    Returns an empty list if the scores are still not available.
    """
    forms_file = results_root / "forms" / "forms_summary.xlsx"
    if not forms_file.is_file():
        info("forms_summary.xlsx missing. Running the questionnaire summary...")
        try:
            from .questionnaire_summary import run_questionnaire_summary
            run_questionnaire_summary(results_root=results_root)
        except Exception as e:
            warning(f"Could not run the questionnaire summary: {e}")
    if not forms_file.is_file():
        return []
    try:
        df = pd.read_excel(forms_file, sheet_name="sus", dtype={"Subject": str})
    except Exception as e:
        warning(f"Could not read the SUS sheet of {forms_file.name}: {e}")
        return []

    rows = []
    for _, r in df.iterrows():
        sid = str(r.get("Subject", "")).strip()
        if not sid or not sid.replace(".", "", 1).isdigit():
            continue  # the "Overall" row
        rows.append({
            "subject": f"Sub{int(float(sid))}",
            "positive": r.get("Positive Score (odd items)"),
            "negative": r.get("Negative Score (even items)"),
            "sus": r.get("SUS Score"),
            "rating": r.get("Rating"),
        })
    scores = pd.to_numeric(pd.Series([r["sus"] for r in rows]), errors="coerce")
    mean, std = scores.mean(), scores.std(ddof=1)
    for row, score in zip(rows, scores):
        row["z"] = (score - mean) / std if pd.notna(score) and std and pd.notna(std) else np.nan
    return rows


def _sheet_sus(wb, sus_rows):
    """``sus``: one row per subject with the SUS score and its z-score."""
    ws = wb.create_sheet("sus")
    columns = [
        ("Subject", "subject", "text"),
        ("Positive score (odd items)", "positive", "int"),
        ("Negative score (even items)", "negative", "int"),
        ("SUS score (0-100)", "sus", "f2"),
        ("Rating", "rating", "text"),
        ("Z-score", "z", "f2"),
    ]
    if sus_rows:
        _write_table(ws, columns, sus_rows)
    else:
        _write_table(ws, columns, [], summary_groups=[])
        ws.cell(row=2, column=1,
                value="SUS scores not available (RESULTS/forms/forms_summary.xlsx).").font = _FONT_NOTE
    _finish_sheet(ws)


def _build_metric_table(subjects, test_rows, last_cal_rows, vise_mean_rows, sus_rows,
                        biomarkers):
    """The subject-level metrics used by ``correlations`` and ``extremes``.

    Returns:
        tuple[pd.DataFrame, list[tuple[str, str, str]]]: the table indexed by
        subject, and the ``(group, label, kind)`` of each of its columns.
    """
    index = [s["subject"] for s in subjects]
    data, meta = {}, []

    def add(group, label, kind, source_rows, key):
        by_subject = {r["subject"]: r.get(key) for r in source_rows}
        data[label] = [_num(by_subject.get(s)) for s in index]
        meta.append((group, label, kind))

    names = dict(zip(("cl", "cs", "at"), ("CL", "CS", "AT")))
    for code, task in _STANDARD_TASKS:
        add("Cognitive tests", f"{task} RT (s)", "f2", test_rows, f"{code}_rt")
        add("Cognitive tests", f"{task} errors", "int", test_rows, f"{code}_err")
        for bm_code, bm_name in names.items():
            add("Cognitive tests", f"{task} {bm_name} Δ%", "f2", test_rows, f"{code}_{bm_code}")

    add("Last calibration", "Calibration successes", "int", last_cal_rows, "succ")
    add("Last calibration", "Calibration mean maxConfidence", "f4", last_cal_rows, "mean_conf")
    add("Last calibration", "Calibration onset to maxConfidence (s)", "f2", last_cal_rows, "onset_diff")
    for bm_code, bm_name in names.items():
        add("Last calibration", f"Calibration {bm_name} Δ%", "f2", last_cal_rows, bm_code)

    add("Vise Challenge (mean)", "Vise task duration (s)", "f2", vise_mean_rows, "task_duration")
    # The correct selection interval is left out: with a fixed number of
    # selections it is the task duration divided by a constant.
    add("Vise Challenge (mean)", "Vise wrong selections (total)", "int", vise_mean_rows, "wrong_total")
    for bm_code, bm_name in names.items():
        add("Vise Challenge (mean)", f"Vise {bm_name} Δ%", "f2", vise_mean_rows, bm_code)

    add("Questionnaires", "SUS score", "f2", sus_rows, "sus")
    return pd.DataFrame(data, index=index), meta


def _spearman_matrices(df):
    """Pairwise-complete Spearman rho, p-value and N between the columns."""
    from scipy.stats import spearmanr

    cols = list(df.columns)
    rho = pd.DataFrame(np.nan, index=cols, columns=cols)
    pval = pd.DataFrame(np.nan, index=cols, columns=cols)
    n_obs = pd.DataFrame(0, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i:]:
            pair = df[[a, b]].dropna() if a != b else df[[a]].dropna()
            n = len(pair)
            n_obs.loc[a, b] = n_obs.loc[b, a] = n
            if a == b:
                rho.loc[a, a] = 1.0 if n else np.nan
                continue
            # rho is undefined with fewer than 4 points or a constant column
            if n < 4 or pair[a].nunique() < 2 or pair[b].nunique() < 2:
                continue
            res = spearmanr(pair[a], pair[b])
            rho.loc[a, b] = rho.loc[b, a] = float(res[0])
            pval.loc[a, b] = pval.loc[b, a] = float(res[1])
    return rho, pval, n_obs


def _write_matrix(ws, start_row, title, matrix, number_format, highlight=None):
    """Write a square matrix with its row and column labels; returns the next free row."""
    ws.cell(row=start_row, column=1, value=title).font = _FONT_BOLD
    header_row = start_row + 1
    for c_idx, col in enumerate(matrix.columns, 2):
        cell = ws.cell(row=header_row, column=c_idx, value=col)
        cell.font = _FONT_BOLD
        cell.fill = _FILL_HEADER
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True, text_rotation=90)
    for r_off, name in enumerate(matrix.index, 1):
        label = ws.cell(row=header_row + r_off, column=1, value=name)
        label.font = _FONT_BOLD
        label.fill = _FILL_HEADER
        for c_idx, col in enumerate(matrix.columns, 2):
            value = matrix.loc[name, col]
            cell = ws.cell(row=header_row + r_off, column=c_idx,
                           value=None if pd.isna(value) else float(value))
            cell.number_format = number_format
            if highlight is not None and name != col and bool(highlight.loc[name, col]):
                cell.fill = _FILL_SIGNIFICANT
                cell.font = _FONT_BOLD
    return header_row + len(matrix.index) + 2


def _sheet_correlations(wb, df_metrics):
    """``correlations``: Spearman matrices and the list of the significant pairs."""
    ws = wb.create_sheet("correlations")
    rho, pval, n_obs = _spearman_matrices(df_metrics)
    significant = pval < _ALPHA

    ws.cell(row=1, column=1,
            value=f"Spearman rank correlation between subject-level metrics "
                  f"(N up to {len(df_metrics)} subjects, pairwise complete). "
                  f"Highlighted: p < {_ALPHA}, NOT corrected for multiple "
                  f"comparisons ({len(rho) * (len(rho) - 1) // 2} pairs).").font = _FONT_NOTE
    row = _write_matrix(ws, 3, "Spearman rho", rho, "0.00", highlight=significant)
    row = _write_matrix(ws, row, "p-value (uncorrected)", pval, "0.000", highlight=significant)
    row = _write_matrix(ws, row, "N (subjects with both metrics)", n_obs, "0")

    pairs = []
    cols = list(rho.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if pd.notna(pval.loc[a, b]) and pval.loc[a, b] < _ALPHA:
                pairs.append({"a": a, "b": b, "rho": rho.loc[a, b],
                              "p": pval.loc[a, b], "n": n_obs.loc[a, b]})
    pairs.sort(key=lambda p: -abs(p["rho"]))

    ws.cell(row=row, column=1,
            value=f"Pairs with p < {_ALPHA} (uncorrected), by |rho|").font = _FONT_BOLD
    headers = ["Metric A", "Metric B", "rho", "p-value", "N"]
    for c_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=row + 1, column=c_idx, value=header)
        cell.font = _FONT_BOLD
        cell.fill = _FILL_HEADER
    for r_off, pair in enumerate(pairs, 2):
        ws.cell(row=row + r_off, column=1, value=pair["a"])
        ws.cell(row=row + r_off, column=2, value=pair["b"])
        ws.cell(row=row + r_off, column=3, value=float(pair["rho"])).number_format = "0.00"
        ws.cell(row=row + r_off, column=4, value=float(pair["p"])).number_format = "0.000"
        ws.cell(row=row + r_off, column=5, value=int(pair["n"]))

    ws.freeze_panes = "B5"
    ws.row_dimensions[4].height = 190
    ws.column_dimensions["A"].width = 40
    for c_idx in range(2, len(cols) + 2):
        ws.column_dimensions[get_column_letter(c_idx)].width = 9
    ws.column_dimensions["B"].width = max(ws.column_dimensions["B"].width, 9)
    return len(pairs)


def _sheet_extremes(wb, df_metrics, meta):
    """``extremes``: who holds the minimum and maximum of each metric, and the outliers."""
    ws = wb.create_sheet("extremes")
    columns = [
        ("Group", "group", "text"), ("Metric", "metric", "text"), ("N", "n", "int"),
        ("Mean", "mean", "f2"), ("Std", "std", "f2"),
        ("Min", "min", "f2"), ("Min subject(s)", "min_subjects", "text"),
        ("Max", "max", "f2"), ("Max subject(s)", "max_subjects", "text"),
        (f"Outliers (|z| >= {_OUTLIER_Z:g})", "outliers", "text"),
    ]
    rows = []
    for group, label, kind in meta:
        series = df_metrics[label].dropna()
        if series.empty:
            rows.append({"group": group, "metric": label, "n": 0})
            continue
        mean = float(series.mean())
        std = float(series.std(ddof=1)) if len(series) > 1 else np.nan
        outliers = []
        if pd.notna(std) and std > 0:
            z = (series - mean) / std
            flagged = z[z.abs() >= _OUTLIER_Z]
            outliers = [f"{subj} (z={val:+.2f})"
                        for subj, val in flagged.sort_values(key=abs, ascending=False).items()]
        rows.append({
            "group": group, "metric": label, "n": len(series),
            "mean": mean, "std": std,
            "min": float(series.min()),
            "min_subjects": ", ".join(series[series == series.min()].index),
            "max": float(series.max()),
            "max_subjects": ", ".join(series[series == series.max()].index),
            "outliers": ", ".join(outliers),
            "kind": kind,
        })
    _write_table(ws, columns, rows, summary_groups=[])
    # Min and Max keep the precision of their metric (e.g. 4 decimals for maxConfidence)
    for r_idx, record in enumerate(rows, 2):
        if record.get("kind") in ("int", "f4"):
            for c_idx in (6, 8):
                ws.cell(row=r_idx, column=c_idx).number_format = _NUMBER_FORMATS[record["kind"]]
            if record["kind"] == "f4":
                for c_idx in (4, 5):
                    ws.cell(row=r_idx, column=c_idx).number_format = "0.0000"
    _finish_sheet(ws, freeze="C2")


# =============================================================================
# ENTRYPOINT (OPTION 9)
# =============================================================================

def run_subject_extremes_summary(results_root=None, records_root=None):
    """
    Main entrypoint for Option 9: write the cohort summary workbook
    ``RESULTS/subject_extremes_summary.xlsx`` (cognitive tests, calibrations,
    Vise Challenge sessions, correlations, SUS and extreme subjects).

    Returns:
        Path | None: the workbook path, or None if no subject could be read.
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)

    print("\n" + "=" * 70)
    print("  COHORT SUMMARY AND EXTREME SUBJECTS (Option 9)")
    print("=" * 70)
    print(f"Reading subjects from: {results_root}")

    subjects, biomarkers = _collect_subjects(results_root, verbose=True)
    if not subjects:
        return None

    wb = Workbook()
    wb.remove(wb.active)

    test_rows = _sheet_cognitive_tests(wb, subjects, biomarkers)
    last_cal_rows = _sheet_calibration(wb, subjects, biomarkers)
    vise_mean_rows = _sheet_vise(wb, subjects, biomarkers)

    sus_rows = _load_sus(results_root)
    df_metrics, meta = _build_metric_table(
        subjects, test_rows, last_cal_rows, vise_mean_rows, sus_rows, biomarkers)
    n_pairs = _sheet_correlations(wb, df_metrics)
    _sheet_sus(wb, sus_rows)
    _sheet_extremes(wb, df_metrics, meta)

    out_file = results_root / OUTPUT_FILENAME
    try:
        wb.save(out_file)
    except PermissionError:
        warning(f"Could not write {out_file}: close the file in Excel and run the option again.")
        return None

    print(f"Subjects: {len(subjects)} | calibrations: "
          f"{sum(len(s['calibrations']) for s in subjects)} | Vise sessions: "
          f"{sum(len(s['vise']) for s in subjects)} | correlations with p < {_ALPHA}: {n_pairs}")
    print(f"\n[OK] Workbook saved to: {out_file}")
    return out_file


if __name__ == "__main__":
    run_subject_extremes_summary()
