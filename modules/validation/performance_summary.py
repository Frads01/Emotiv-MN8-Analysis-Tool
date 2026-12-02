"""
performance_summary.py
======================
Performance of every subject in one Excel file, ``RESULTS/performances.xlsx``:
response times, errors and the other results of the tasks, read from the raw
CSVs in ``RECORDS``. No EEG value is used.

Sheets:

- ``subj_cognitive_tests``   one row per subject: SART, Stroop and Arithmetic.
- ``subj_calibration_mean``  one row per subject: mean over its calibrations.
- ``subj_visechallenge``     one row per subject and Vise Challenge session.

Every sheet ends with Mean, Std, Min, Max and N over the rows above.

Also exposes the readers of the raw NextMind CSVs (``_parse_delimited_blocks``
and ``_parse_vise_action_triggers``), shared with the rest of the package.
"""

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from modules.processing.data_loader import DataManager
from .utils import RESULTS_DIR, _find_subject_records_dir
from .xlsx_style import GROUP_SIDE, apply_border, autofit_columns
from ..logging_utils import warning

OUTPUT_FILENAME = "performances.xlsx"

#: The three cognitive tests: code (file name ``<code>_results.csv``) and label.
COGNITIVE_TESTS = (("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic"))

#: A calibration trial counts as a success from this ``maxConfidence`` up.
CONFIDENCE_SUCCESS = 0.999

_FONT_BOLD = Font(name="Calibri", size=11, bold=True)
_FILL_HEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_FILL_SUMMARY = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
_FILL_SART = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
_FILL_STROOP = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
_FILL_ARITHMETIC = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
_TEST_FILLS = {"sart": _FILL_SART, "stroop": _FILL_STROOP, "arithmetic": _FILL_ARITHMETIC}

_NUMBER_FORMATS = {"int": "0", "f2": "0.00", "f4": "0.0000"}


# =============================================================================
# READING THE RAW CSVs
# =============================================================================

def _parse_delimited_blocks(csv_path):
    """The sessions of a CSV whose sessions are separated by ``========`` lines.

    Returns:
        list[pd.DataFrame]: one table per session, in file order, all with the
        header of the first line. Empty if the file is missing or empty.
    """
    if not csv_path or not Path(csv_path).is_file():
        return []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    if not lines:
        return []

    header = lines[0].strip()
    blocks, current = [], []
    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith("========"):
            if current:
                blocks.append(current)
                current = []
        elif stripped:
            current.append(stripped)
    if current:
        blocks.append(current)

    return [pd.read_csv(io.StringIO(header + "\n" + "\n".join(block))) for block in blocks]


def _parse_vise_action_triggers(onset_time, raw_json, error_count):
    """The selections of one Vise Challenge action, from its ``selectionTriggers`` JSON.

    Returns:
        tuple: ``corr_cnt`` (correct selections), ``wrong_cnt`` (wrong
        selections; ``error_count`` when the JSON has none), mean, std and
        number of the intervals between correct selections (the first one from
        the onset of the action), and the single intervals as
        ``[("interval_01", d0), ("interval_12", d1), ...]``.
    """
    err = int(error_count) if pd.notna(error_count) else 0
    if not raw_json or not isinstance(raw_json, str) or str(raw_json).strip() in ("", "nan"):
        return 0, err, np.nan, np.nan, 0, []
    try:
        data = json.loads(raw_json)
        if not data:
            return 0, err, np.nan, np.nan, 0, []

        correct_ts = [float(item["timestampUnix"]) for item in data
                      if item.get("isCorrect") is True and "timestampUnix" in item]
        wrong_cnt = sum(1 for item in data if item.get("isCorrect") is False)
        if wrong_cnt == 0 and err > 0:
            wrong_cnt = err

        intervals = []
        if correct_ts:
            intervals.append(("interval_01", float(correct_ts[0] - onset_time)))
            for i in range(1, len(correct_ts)):
                intervals.append((f"interval_{i}{i + 1}", float(correct_ts[i] - correct_ts[i - 1])))

        deltas = [d for _, d in intervals]
        if not deltas:
            return len(correct_ts), wrong_cnt, np.nan, np.nan, 0, intervals
        std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
        return len(correct_ts), wrong_cnt, float(np.mean(deltas)), std, len(deltas), intervals
    except Exception as e:
        warning(f"unparsable selectionTriggers: the action is counted "
                f"with zero correct selections and no intervals: {e}")
        return 0, err, np.nan, np.nan, 0, []


# =============================================================================
# PERFORMANCE OF ONE SUBJECT
# =============================================================================

def _mean(values):
    """Mean of the non-null values, or NaN when there are none."""
    vals = [v for v in values if pd.notna(v)]
    return float(np.mean(vals)) if vals else np.nan


def _std(values):
    """Sample standard deviation of the non-null values: 0 for one value, NaN for none."""
    vals = [v for v in values if pd.notna(v)]
    if len(vals) > 1:
        return float(np.std(vals, ddof=1))
    return 0.0 if vals else np.nan


def _is_true(column):
    """``column == true`` for a column of ``True`` / ``False`` written as text."""
    return column.astype(str).str.lower() == "true"


def _is_false(column):
    """``column == false`` for a column of ``True`` / ``False`` written as text."""
    return column.astype(str).str.lower() == "false"


def cognitive_test_performance(folders, test):
    """Response times and answers of one cognitive test.

    The CSV is ``<test>_results.csv`` of the last recording folder that has
    one. The response time counts the answered trials only (timeouts
    excluded); an error is a wrong answer, a timeout a trial without answer.

    Returns:
        dict: ``rt``, ``rt_std`` (s), ``correct``, ``err``, ``timeout`` and
        ``accuracy`` (% of correct answers over all the trials); NaN when the
        CSV is missing.
    """
    out = {"rt": np.nan, "rt_std": np.nan, "correct": np.nan, "err": np.nan,
           "timeout": np.nan, "accuracy": np.nan}
    for folder in reversed(folders):
        csv_file = Path(folder) / f"{test}_results.csv"
        if not csv_file.is_file():
            continue
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            warning(f"could not read {csv_file.name} of {Path(folder).name}: {e}")
            continue

        has_correct, has_timeout = "isCorrect" in df.columns, "isTimeout" in df.columns
        answered = df[_is_false(df["isTimeout"])] if has_timeout else df
        rts = pd.to_numeric(answered["reactionTime"], errors="coerce").dropna()

        correct = int(_is_true(df["isCorrect"]).sum()) if has_correct else 0
        timeout = int(_is_true(df["isTimeout"]).sum()) if has_timeout else 0
        err = (int((_is_false(df["isCorrect"]) & _is_false(df["isTimeout"])).sum())
               if has_correct and has_timeout else 0)
        total = correct + err + timeout

        out.update({
            "rt": float(rts.mean()) if not rts.empty else np.nan,
            "rt_std": _std(rts.tolist()),
            "correct": correct,
            "err": err,
            "timeout": timeout,
            "accuracy": 100.0 * correct / total if total > 0 else np.nan,
        })
        break
    return out


def calibration_performance(folders):
    """One dict per NextMind calibration session, in order.

    The sessions are the blocks of ``nextmind_calibration_results.csv`` of
    every recording folder of the subject.

    Returns:
        list[dict]: ``trials``, ``succ`` (trials with ``maxConfidence`` >=
        :data:`CONFIDENCE_SUCCESS`), ``succ_rate`` (%), ``mean_conf`` and
        ``onset_diff`` (mean seconds from the onset of a successful trial to
        its maximum confidence; NaN without successes).
    """
    sessions = []
    for folder in folders:
        csv_file = Path(folder) / "nextmind_calibration_results.csv"
        try:
            blocks = _parse_delimited_blocks(csv_file)
        except Exception as e:
            warning(f"could not read the calibration of {Path(folder).name}: {e}")
            continue

        for block in blocks:
            if "maxConfidence" in block.columns:
                conf = pd.to_numeric(block["maxConfidence"], errors="coerce")
            else:
                conf = pd.Series(np.nan, index=block.index)
            success = conf >= CONFIDENCE_SUCCESS
            trials = int(conf.notna().sum())
            succ = int(success.sum())

            onset_diff = np.nan
            if success.any() and {"effectiveOnsetTime", "maxConfidenceTime"} <= set(block.columns):
                diffs = (block.loc[success, "effectiveOnsetTime"]
                         - block.loc[success, "maxConfidenceTime"]).abs()
                onset_diff = float(diffs.mean())

            sessions.append({
                "trials": trials,
                "succ": succ,
                "succ_rate": 100.0 * succ / trials if trials > 0 else np.nan,
                "mean_conf": float(conf.mean()),
                "onset_diff": onset_diff,
            })
    return sessions


def _is_aborted(csv_file):
    """True if the Vise Challenge CSV marks the session as aborted."""
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        warning(f"could not read the Vise Challenge CSV: {e}")
        return False
    return ("completionStatus" in df.columns
            and df["completionStatus"].astype(str).str.lower().str.contains("abort").any())


def vise_performance(folders):
    """One dict per Vise Challenge session, in order.

    The sessions are the blocks of ``nextmind_results.csv`` of every recording
    folder of the subject (aborted sessions left out); one row of a block is
    one action of the assembly.

    Returns:
        list[dict]: ``session`` (``visechallenge_<n>``), ``n_actions``,
        ``action_duration`` (mean seconds of an action), ``task_duration``
        (time spent in the actions: mean duration times the number of
        actions), ``correct`` and ``wrong`` (selections in the session) and
        ``sel_interval`` (mean seconds between two correct selections).
    """
    blocks = []
    for folder in folders:
        csv_file = Path(folder) / "nextmind_results.csv"
        if csv_file.is_file() and not _is_aborted(csv_file):
            blocks.extend(_parse_delimited_blocks(csv_file))

    sessions = []
    for idx, block in enumerate(blocks, 1):
        durations, intervals = [], []
        correct = wrong = 0
        for _, action in block.iterrows():
            if pd.isna(action.get("action")):
                continue
            onset = pd.to_numeric(action.get("onsetTime"), errors="coerce")
            duration = pd.to_numeric(action.get("reactionTime"), errors="coerce")
            corr_cnt, wrong_cnt, _, _, _, action_intervals = _parse_vise_action_triggers(
                float(onset) if pd.notna(onset) else np.nan,
                action.get("selectionTriggers"),
                action.get("errorCount", 0),
            )
            if pd.notna(duration):
                durations.append(float(duration))
            intervals += [d for _, d in action_intervals]
            correct += corr_cnt
            wrong += wrong_cnt

        action_duration = _mean(durations)
        sessions.append({
            "session": f"visechallenge_{idx}",
            "n_actions": len(durations),
            "action_duration": action_duration,
            "task_duration": action_duration * len(durations) if durations else np.nan,
            "correct": correct,
            "wrong": wrong,
            "sel_interval": float(np.mean(intervals)) if intervals else np.nan,
        })
    return sessions


def collect_performance(results_dir=None):
    """Performance of every subject that has a folder in ``RESULTS``.

    Split sessions (``RECORDS/notes.csv``) are merged as in the rest of the
    pipeline.

    Returns:
        list[dict]: one record per subject: ``subject``, ``tests`` (one dict
        per cognitive test), ``calibrations`` and ``vise`` (one dict per
        session).
    """
    results_dir = Path(results_dir or RESULTS_DIR)
    recordings = sorted(d for d in os.listdir(results_dir)
                        if d.startswith("Sub") and (results_dir / d).is_dir())

    subjects = []
    for rec in recordings:
        records_dir = _find_subject_records_dir(rec, results_dir)
        if records_dir is None:
            warning(f"{rec}: no folder in RECORDS, skipped.")
            continue
        folders, _ = DataManager.get_subject_recording_folders(
            str(records_dir), records_dir=str(records_dir.parent))
        subjects.append({
            "subject": rec.split("__")[0],
            "tests": {code: cognitive_test_performance(folders, code) for code, _ in COGNITIVE_TESTS},
            "calibrations": calibration_performance(folders),
            "vise": vise_performance(folders),
        })
    return subjects


# =============================================================================
# WORKBOOK
# =============================================================================

def _cell_value(value, kind):
    """A value ready for openpyxl: None when missing, int for the counts."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return int(round(float(value))) if kind == "int" else value


def _write_table(ws, columns, rows, col_groups=(), row_block_key=None):
    """Write a table: header, one row per record, then Mean, Std, Min, Max and N.

    Args:
        ws: the worksheet.
        columns: ``(header, key, kind)``; ``kind`` is ``"text"``, ``"int"``,
            ``"f2"`` or ``"f4"``.
        rows: one dict per record.
        col_groups: ``(first column, fill)``, columns 1-based: each one opens a
            group of columns, with a black line on its left and its header
            cells painted with ``fill``.
        row_block_key: a black line is drawn above the first row of every run
            of records that share this key (e.g. the sessions of a subject).
    """
    for c, (header, _, _) in enumerate(columns, 1):
        cell = ws.cell(row=1, column=c, value=header)
        cell.font, cell.fill = _FONT_BOLD, _FILL_HEADER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r, record in enumerate(rows, 2):
        for c, (_, key, kind) in enumerate(columns, 1):
            cell = ws.cell(row=r, column=c, value=_cell_value(record.get(key), kind))
            if kind in _NUMBER_FORMATS:
                cell.number_format = _NUMBER_FORMATS[kind]
    last_row = len(rows) + 1
    if rows:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{last_row}"

    # Summary rows, after an empty row
    stats = (
        ("Mean", lambda s: s.mean()),
        ("Std", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan),
        ("Min", lambda s: s.min()),
        ("Max", lambda s: s.max()),
        ("N", lambda s: float(len(s))),
    )
    row = last_row + 1
    for name, func in stats:
        row += 1
        ws.cell(row=row, column=1, value=name)
        for c, (_, key, kind) in enumerate(columns, 1):
            cell = ws.cell(row=row, column=c)
            cell.font, cell.fill = _FONT_BOLD, _FILL_SUMMARY
            if kind == "text":
                continue
            series = pd.to_numeric(pd.Series([rec.get(key) for rec in rows]), errors="coerce").dropna()
            value = func(series) if not series.empty else np.nan
            cell.value = None if pd.isna(value) else float(value)
            if name == "N":
                cell.number_format = "0"
            elif kind == "int" and name in ("Mean", "Std"):
                cell.number_format = "0.00"
            else:
                cell.number_format = _NUMBER_FORMATS[kind]

    # Lines between the groups of columns and between the blocks of rows
    starts = sorted(col_groups, key=lambda g: g[0])
    for i, (first_col, fill) in enumerate(starts):
        last_col = starts[i + 1][0] - 1 if i + 1 < len(starts) else len(columns)
        for c in range(first_col, last_col + 1):
            ws.cell(row=1, column=c).fill = fill
        for r in range(1, row + 1):
            apply_border(ws.cell(row=r, column=first_col), left=GROUP_SIDE)
    if row_block_key:
        for r in range(1, len(rows)):
            if rows[r].get(row_block_key) != rows[r - 1].get(row_block_key):
                for c in range(1, len(columns) + 1):
                    apply_border(ws.cell(row=r + 2, column=c), top=GROUP_SIDE)

    ws.freeze_panes = "B2"
    autofit_columns(ws, min_width=12)


def _sheet_cognitive_tests(wb, subjects):
    """``subj_cognitive_tests``: one row per subject, one group of columns per test."""
    columns = [("Subject", "subject", "text")]
    col_groups = []
    for code, label in COGNITIVE_TESTS:
        col_groups.append((len(columns) + 1, _TEST_FILLS[code]))
        columns += [
            (f"{label} RT mean (s)", f"{code}_rt", "f2"),
            (f"{label} RT std (s)", f"{code}_rt_std", "f2"),
            (f"{label} correct", f"{code}_correct", "int"),
            (f"{label} errors", f"{code}_err", "int"),
            (f"{label} timeouts", f"{code}_timeout", "int"),
            (f"{label} accuracy (%)", f"{code}_accuracy", "f2"),
        ]

    rows = []
    for subj in subjects:
        row = {"subject": subj["subject"]}
        for code, _ in COGNITIVE_TESTS:
            row.update({f"{code}_{key}": value for key, value in subj["tests"][code].items()})
        rows.append(row)
    _write_table(wb.create_sheet("subj_cognitive_tests"), columns, rows, col_groups)


def _sheet_calibration_mean(wb, subjects):
    """``subj_calibration_mean``: one row per subject, mean over its calibrations.

    Every session weighs the same, whatever its number of trials; a session
    without successes has no onset-to-maxConfidence time and is skipped for
    that column only.
    """
    columns = [
        ("Subject", "subject", "text"),
        ("Sessions", "n_sessions", "int"),
        ("Trials per session", "trials", "f2"),
        (f"Successes per session (maxConfidence >= {CONFIDENCE_SUCCESS})", "succ", "f2"),
        ("Successes (total)", "succ_total", "int"),
        ("Success rate (%)", "succ_rate", "f2"),
        ("Mean maxConfidence", "mean_conf", "f4"),
        ("Onset to maxConfidence (s)", "onset_diff", "f2"),
    ]
    rows = []
    for subj in subjects:
        sessions = subj["calibrations"]
        if not sessions:
            continue
        row = {"subject": subj["subject"], "n_sessions": len(sessions),
               "succ_total": float(np.nansum([s["succ"] for s in sessions]))}
        for key in ("trials", "succ", "succ_rate", "mean_conf", "onset_diff"):
            row[key] = _mean(s[key] for s in sessions)
        rows.append(row)
    _write_table(wb.create_sheet("subj_calibration_mean"), columns, rows, [(3, _FILL_SART)])


def _sheet_visechallenge(wb, subjects):
    """``subj_visechallenge``: one row per subject and Vise Challenge session."""
    columns = [
        ("Subject", "subject", "text"),
        ("Session", "session", "text"),
        ("Actions", "n_actions", "int"),
        ("Task duration (s)", "task_duration", "f2"),
        ("Action duration (s)", "action_duration", "f2"),
        ("Correct selections", "correct", "int"),
        ("Wrong selections", "wrong", "int"),
        ("Correct selection interval (s)", "sel_interval", "f2"),
    ]
    rows = [{"subject": subj["subject"], **session}
            for subj in subjects for session in subj["vise"]]
    _write_table(wb.create_sheet("subj_visechallenge"), columns, rows, [(3, _FILL_SART)],
                 row_block_key="subject")


def run_performance_summary(results_dir=None):
    """Write ``RESULTS/performances.xlsx``.

    Returns:
        Path | None: the file written, or None when no subject was found.
    """
    results_dir = Path(results_dir or RESULTS_DIR)

    print("\n" + "=" * 60)
    print("  PERFORMANCE DATA")
    print("=" * 60)
    print(f"Reading subjects from: {results_dir} (raw data in {results_dir.parent / 'RECORDS'})")

    subjects = collect_performance(results_dir)
    if not subjects:
        warning("No subject found.")
        return None

    wb = Workbook()
    wb.remove(wb.active)
    _sheet_cognitive_tests(wb, subjects)
    _sheet_calibration_mean(wb, subjects)
    _sheet_visechallenge(wb, subjects)

    out_file = results_dir / OUTPUT_FILENAME
    wb.save(out_file)
    print(f"Performance of {len(subjects)} subjects saved: {out_file}")
    return out_file
