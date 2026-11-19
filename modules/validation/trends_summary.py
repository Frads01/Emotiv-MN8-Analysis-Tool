"""
trends_summary.py
=================
Trends workbook (Option 12, also written by Option 5): ``RESULTS/trends.xlsx``.
How the three winning biomarkers (CL, CS, AT) change DURING each task and FROM
the calibration TO the assembly.

Sheets:

- ``subject_task_trends``   one row per subject and task (cognitive tests,
  calibrations, Vise sessions): does each biomarker rise, fall, stay flat or
  bend DURING the task (``task_trends``). A description of the subject.
- ``subject_cognitive_trends`` one row per subject and cognitive test
  (Stroop, SART, Arithmetic): the level of each biomarker in the test and
  what it does DURING the test. A description of the subject.
- ``group_cognitive_trends`` one row per cognitive test and biomarker: how
  many subjects show each trend, then the test over the subjects of the
  changes from the start to the end of the test (two-sided Wilcoxon
  signed-rank test against 0, Holm over the three biomarkers of the test).
- ``subject_calib_to_vise`` one row per subject and biomarker: the mean Δ% of
  every calibration, of all the calibrations together, of Vise Task 1 and of
  Vise Task 2, and how much the level changes from the calibration to the
  Vise sessions. A description of the subject.
- ``group_calib_to_vise``   one row per comparison and biomarker: the test
  over the subjects of the changes of the previous sheet (two-sided Wilcoxon
  signed-rank test against 0, Holm correction over the three biomarkers of
  the same comparison).
- ``subject_vise_actions``  one row per subject, Vise session and biomarker:
  the level of each of the four actions, in order (Explode, Left, Center,
  Right): how the assembly goes action by action. A description.

The mean Δ% of a session is the one of ``variations_<n>.xlsx`` (read as in
``subject_summary``); the mean of the calibrations gives every calibration the
same weight, as the ``calibration_mean`` sheet of ``subject_summary.xlsx``.
The subjects of IGNORE_RECORDINGS are left out of the NextMind group test
only; the cognitive tests keep every subject.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

from .. import CONSTANTS as cst
from ..logging_utils import warning
from .subject_summary import (
    _FILL_BIOMARKERS,
    _FILL_SART,
    _FILL_STROOP,
    _FONT_NOTE,
    _block_value,
    _collect_subjects,
    _finish_sheet,
    _mean,
    _read_blocks,
    _write_table,
)
from .task_trends import cohort_trends, holm_adjust, trend_cells
from .utils import RESULTS_DIR, _get_recordings_root, is_ignored_recording, variations_file

OUTPUT_FILENAME = "trends.xlsx"

#: Fewest subjects for the group test. With 5 subjects the two-sided Wilcoxon
#: p-value cannot go below 0.0625 (all 5 changes on the same side), so a
#: smaller group could never pass 0.05.
MIN_WILCOXON_SUBJECTS = 6

#: Significance level of the group test, after the Holm correction.
GROUP_ALPHA = 0.05

_CODES = (("CL", "cl"), ("CS", "cs"), ("AT", "at"))

#: The cognitive tests: session key of ``task_trends`` and label.
_COGNITIVE = (("stroop", "Stroop"), ("sart", "SART"), ("arithmetic", "Arithmetic"))

#: Comparisons of the calibration-to-Vise sheets: (key, label, from, to).
#: ``from`` is ``cal1`` (first calibration) or ``cal_mean`` (mean of all the
#: calibrations of the subject); ``to`` is ``vise1`` or ``vise2``.
COMPARISONS = (
    ("cal1_vise1", "Calibration 1 → Vise Task 1", "cal1", "vise1"),
    ("calmean_vise1", "Calibrations mean → Vise Task 1", "cal_mean", "vise1"),
    ("cal1_vise2", "Calibration 1 → Vise Task 2", "cal1", "vise2"),
    ("calmean_vise2", "Calibrations mean → Vise Task 2", "cal_mean", "vise2"),
)


#: The four actions of an assembly, in order, with their short names.
_ACTIONS = (("Explode Vise", "Explode"), ("Assemble Left", "Left"),
            ("Assemble Center", "Center"), ("Assemble Right", "Right"))

def subject_action_levels(results_root, subj, biomarkers):
    """Mean Δ% of each action of each Vise session of one subject.

    Read from the ``Action: ...`` tables of the subject's ``variations_<n>.xlsx``.
    There an action keeps only the EEG windows that lie entirely inside it;
    one shorter than a window (Explode Vise) keeps the window that starts at
    its onset (see ``variation_evaluation._calc_biomarkers_summary``).

    Returns:
        dict: ``{"visechallenge_<n>": {"n_explode": windows of Explode,
        code: {action: level}}}``; empty without ``variations_<n>.xlsx``.
    """
    path = variations_file(Path(results_root) / subj["rec"])
    out = {}
    if not path.is_file():
        return out
    with pd.ExcelFile(path) as xls:
        for sheet in sorted(s for s in xls.sheet_names if s.startswith("visechallenge_")):
            blocks = {title.replace("Action:", "").strip(): block
                      for title, block in _read_blocks(xls, sheet) if title.startswith("Action:")}
            entry = {"n_explode": _block_value(blocks.get("Explode Vise", {}), biomarkers[0], 2)}
            for (_, code), bm in zip(_CODES, biomarkers):
                entry[code] = {a: (_block_value(blocks[a], bm) if a in blocks else np.nan)
                               for a, _ in _ACTIONS}
            out[sheet] = entry
    return out


def _sheet_subject_actions(wb, subjects, biomarkers, levels):
    """``subject_vise_actions``: level of every action of the assembly, in order."""
    ws = wb.create_sheet("subject_vise_actions")
    notes = [
        "How does each biomarker go through the assembly, action by action? One row per subject, Vise session and biomarker, with the level of the four actions in order: a description, not a test.",
        "Level: mean Δ% of the EEG windows (4 s) that lie entirely inside the action, as in the 'Action:' tables of variations_<n>.xlsx. Between two actions there is a fixed pause (3.6 s after Explode, 2.2 s after Left and Center): it is left out.",
        "Explode Vise lasts about 3.4 s, less than one window: it keeps the window that starts at its onset (mostly Explode, then the pause, never Left). 'Explode windows' says how many windows it has: with 1, its level is one window only.",
        "The trend of the whole assembly, cut into 10 equal pieces of time instead of the four actions, is in the sheet 'subject_task_trends' (rows 'Vise Task 1' and 'Vise Task 2').",
    ]
    start = len(notes) + 2
    columns = [("Subject", "subject", "text"), ("Vise Task", "vise", "text"),
               ("Biomarker", "biomarker", "text"), ("Explode windows", "n_explode", "int")]
    first_level = len(columns) + 1
    columns += [(f"{short} (Δ%)", f"lvl_{short}", "f2") for _, short in _ACTIONS]
    rows = []
    for subj in subjects:
        for sheet, entry in levels.get(subj["rec"], {}).items():
            for (name, code), bm in zip(_CODES, biomarkers):
                lv = entry[code]
                row = {"subject": subj["subject"], "vise": f"Vise Task {sheet.rsplit('_', 1)[1]}",
                       "biomarker": f"{name} ({bm})", "n_explode": entry["n_explode"]}
                row.update({f"lvl_{short}": lv[a] for a, short in _ACTIONS})
                rows.append(row)
    _write_table(ws, columns, rows, summary_groups=[], start_row=start,
                 col_groups=[(first_level, _FILL_BIOMARKERS)], row_block_key="subject")
    _finish_sheet(ws, freeze=f"D{start + 1}")
    _write_notes(ws, notes)


def _write_notes(ws, lines):
    """Explanation lines above a table, one per row, after the columns are fitted."""
    for r_idx, text in enumerate(lines, 1):
        ws.cell(row=r_idx, column=1, value=text).font = _FONT_NOTE


def _wilcoxon_holm(groups):
    """Two-sided Wilcoxon signed-rank test of each list of values against 0, Holm over the lists.

    Args:
        groups: one list of values per biomarker (changes, one per subject).

    Returns:
        list[tuple]: ``(p, p Holm)`` per list; ``(None, None)`` for a list
        with fewer than ``MIN_WILCOXON_SUBJECTS`` values or all of them 0.
    """
    from scipy.stats import wilcoxon

    p_values = []
    for values in groups:
        values = np.asarray(values, dtype=float)
        p_values.append(float(wilcoxon(values).pvalue)
                        if len(values) >= MIN_WILCOXON_SUBJECTS and np.any(values != 0) else None)
    tested = [i for i, p in enumerate(p_values) if p is not None]
    holm = dict(zip(tested, holm_adjust([p_values[i] for i in tested])))
    return [(p, holm.get(i)) for i, p in enumerate(p_values)]


def _group_result(p_holm, median, n, higher, lower):
    """Text of the group result: direction when p Holm < GROUP_ALPHA (sign of the median)."""
    if p_holm is None:
        return (f"not tested (fewer than {MIN_WILCOXON_SUBJECTS} subjects)"
                if n < MIN_WILCOXON_SUBJECTS else "not tested")
    if p_holm < GROUP_ALPHA and median:
        return higher if median > 0 else lower
    return "no change shown"


def _sheet_task_trends(wb, subjects, biomarkers, cohort):
    """``subject_task_trends``: class of CL, CS and AT inside every task of every subject.

    For each biomarker: the class of its time course, the fitted change from
    the start to the end of the task and the p-value of the term that decides
    the class (see ``modules.plotter.trend``). Every value of a row comes from
    the windows of that subject only.
    """
    ws = wb.create_sheet("subject_task_trends")
    notes = [
        "Does the biomarker rise or fall DURING the task? Each row uses only the data of that subject: it describes the subject, it is not a test.",
        "How: the task is cut into 10 pieces of equal length; each piece gives its median; a line and a parabola are fitted through the 10 numbers.",
        "Trend: rising / falling = the line changes by at least 5 points with p < 0.05; ∩ / ∪ = the parabola bends with p < 0.05 and its top (or bottom) is inside the task; flat = none of these; n/a = fewer than 30 windows.",
        "Change start → end: fitted value at the end minus at the start, in Δ% points (negative = falls). p: the p-value that decides the trend; the windows overlap, so it comes out smaller than it should: do not read it as evidence.",
    ]
    start = len(notes) + 2
    columns = [("Subject", "subject", "text"), ("Task", "task", "text")]
    col_groups = []
    for (name, code), bm, fill in zip(_CODES, biomarkers, (_FILL_SART, _FILL_BIOMARKERS, _FILL_STROOP)):
        col_groups.append((len(columns) + 1, fill))
        columns += [
            (f"{name} trend ({bm})", f"{code}_trend", "text"),
            (f"{name} change start → end", f"{code}_change", "f2"),
            (f"{name} p", f"{code}_p", "f3"),
        ]
    rows = []
    for subj in subjects:
        for entry in cohort[subj["rec"]]:
            row = {"subject": subj["subject"], "task": entry["label"]}
            for (_, code), bm in zip(_CODES, biomarkers):
                text, change, p = trend_cells(entry["trends"].get(bm))
                row.update({f"{code}_trend": text, f"{code}_change": change, f"{code}_p": p})
            rows.append(row)
    _write_table(ws, columns, rows, summary_groups=[], start_row=start,
                 col_groups=col_groups, row_block_key="subject")
    _finish_sheet(ws, freeze=f"C{start + 1}")
    _write_notes(ws, notes)


def _cognitive_entries(subj, cohort):
    """``{test code: trends of task_trends}`` of the cognitive tests of one subject."""
    return {e["session"]: e["trends"] for e in cohort[subj["rec"]]
            if e["session"] in dict(_COGNITIVE)}


def _sheet_subject_cognitive(wb, subjects, biomarkers, cohort):
    """``subject_cognitive_trends``: level and trend of CL, CS and AT in each cognitive test."""
    ws = wb.create_sheet("subject_cognitive_trends")
    notes = [
        "What happens to the biomarkers WHILE the subject does a cognitive test? One row per subject and test: a description of the subject, not a test.",
        "Level: mean Δ% of the whole test (% above or below rest), as in variations_<n>.xlsx. Trend, change start → end and p: as in the sheet 'subject_task_trends' (10 pieces, line and parabola).",
        "The p-value of one subject comes out smaller than it should (the windows overlap): do not read it as evidence. The test over all the subjects is in the sheet 'group_cognitive_trends'.",
    ]
    start = len(notes) + 2
    columns = [("Subject", "subject", "text"), ("Test", "test", "text")]
    col_groups = []
    for (name, code), bm, fill in zip(_CODES, biomarkers, (_FILL_SART, _FILL_BIOMARKERS, _FILL_STROOP)):
        col_groups.append((len(columns) + 1, fill))
        columns += [
            (f"{name} level Δ% ({bm})", f"{code}_level", "f2"),
            (f"{name} trend", f"{code}_trend", "text"),
            (f"{name} change start → end", f"{code}_change", "f2"),
            (f"{name} p", f"{code}_p", "f3"),
        ]
    rows = []
    for subj in subjects:
        entries = _cognitive_entries(subj, cohort)
        for test, label in _COGNITIVE:
            row = {"subject": subj["subject"], "test": label}
            for (_, code), bm in zip(_CODES, biomarkers):
                text, change, p = trend_cells((entries.get(test) or {}).get(bm))
                row.update({f"{code}_level": subj["tests"].get(test, {}).get(code),
                            f"{code}_trend": text, f"{code}_change": change, f"{code}_p": p})
            rows.append(row)
    _write_table(ws, columns, rows, summary_groups=[], start_row=start,
                 col_groups=col_groups, row_block_key="subject")
    _finish_sheet(ws, freeze=f"C{start + 1}")
    _write_notes(ws, notes)


def group_cognitive_tests(subjects, biomarkers, cohort):
    """Group rows of the cognitive tests: trend counts and Wilcoxon test of the changes.

    Every subject is kept. For each test and biomarker: the subjects with a
    trend (``n/a`` left out), how many show each class, the median level, the
    median change from the start to the end of the test, and the two-sided
    Wilcoxon signed-rank test of the changes against 0; Holm over the three
    biomarkers of the same test.

    Returns:
        list[dict]: one row per test and biomarker.
    """
    from .task_trends import TREND_CODES

    rows = []
    for test, label in _COGNITIVE:
        block = []
        for (name, code), bm in zip(_CODES, biomarkers):
            results, levels = [], []
            for subj in subjects:
                res = (_cognitive_entries(subj, cohort).get(test) or {}).get(bm)
                if res is not None:
                    results.append(res)
                level = subj["tests"].get(test, {}).get(code)
                if level is not None and np.isfinite(level):
                    levels.append(level)
            changes = [round(float(r["delta"]), 8) for r in results]
            row = {"test": label, "biomarker": f"{name} ({bm})", "n": len(results),
                   "median_level": float(np.median(levels)) if levels else None,
                   "median_change": float(np.median(changes)) if changes else None,
                   "falls": sum(1 for c in changes if c < 0),
                   "rises": sum(1 for c in changes if c > 0),
                   "changes": changes}
            row.update({f"n_{c}": sum(1 for r in results if r["code"] == c) for c in TREND_CODES})
            block.append(row)
        for row, (p, p_holm) in zip(block, _wilcoxon_holm([r["changes"] for r in block])):
            row["p"], row["p_holm"] = p, p_holm
            row["result"] = _group_result(p_holm, row["median_change"], row["n"],
                                          "↗ the group rises during the test",
                                          "↘ the group falls during the test")
        rows += block
    return rows


def _sheet_group_cognitive(wb, subjects, biomarkers, cohort):
    """``group_cognitive_trends``: trends of the cognitive tests over all the subjects."""
    from .task_trends import TREND_CODES, TREND_NAMES

    ws = wb.create_sheet("group_cognitive_trends")
    notes = [
        "Does the biomarker rise or fall DURING the cognitive test in the GROUP? Every subject is kept.",
        "Left: how many subjects show each trend (each subject alone, a description). Right: each subject gives one number, its change start → end (sheet 'subject_cognitive_trends').",
        "Wilcoxon p: two-sided Wilcoxon signed-rank test of the changes against 0 (do the subjects tend to change in the same direction?). p Holm: the three p-values of a test (CL, CS, AT) corrected together.",
        "Result: rises / falls when p Holm < 0.05 (direction = sign of the median change), otherwise no change shown. Median level: median over the subjects of the mean Δ% of the test.",
    ]
    start = len(notes) + 2
    columns = [("Test", "test", "text"), ("Biomarker", "biomarker", "text"),
               ("N subjects", "n", "int"), ("Median level (Δ%)", "median_level", "f2")]
    first_counts = len(columns) + 1
    columns += [(TREND_NAMES[c], f"n_{c}", "int") for c in TREND_CODES]
    first_test = len(columns) + 1
    columns += [("Median change start → end", "median_change", "f2"),
                ("Falls in (subjects)", "falls", "int"), ("Rises in (subjects)", "rises", "int"),
                ("Wilcoxon p", "p", "f4"), ("p Holm (3 biomarkers)", "p_holm", "f4"),
                ("Group result", "result", "text")]
    _write_table(ws, columns, group_cognitive_tests(subjects, biomarkers, cohort),
                 summary_groups=[], start_row=start,
                 col_groups=[(4, _FILL_BIOMARKERS), (first_counts, _FILL_STROOP),
                             (first_test, _FILL_SART)],
                 row_block_key="test")
    _finish_sheet(ws, freeze=f"C{start + 1}")
    _write_notes(ws, notes)


def subject_levels(subj, code):
    """Mean Δ% of one biomarker in the NextMind sessions of one subject.

    Returns:
        dict: ``cals`` (one value per calibration, in order), ``n_cals``,
        ``cal1``, ``cal_mean`` (every calibration weighs the same), ``vise1``,
        ``vise2`` (NaN when the session is missing) and one entry per key of
        :data:`COMPARISONS`: the level of ``to`` minus the level of ``from``.
    """
    cals = [s[code] for s in subj["calibrations"]]
    vise = {s["session"]: s[code] for s in subj["vise"]}
    out = {
        "cals": cals,
        "n_cals": len(cals),
        "cal1": cals[0] if cals else np.nan,
        "cal_mean": _mean(cals),
        "vise1": vise.get("visechallenge_1", np.nan),
        "vise2": vise.get("visechallenge_2", np.nan),
    }
    for key, _, before, after in COMPARISONS:
        out[key] = out[after] - out[before]  # NaN if one of the two is missing
    return out


def _sheet_subject_levels(wb, subjects, biomarkers):
    """``subject_calib_to_vise``: level of each NextMind session and change from calibration to Vise."""
    ws = wb.create_sheet("subject_calib_to_vise")
    notes = [
        "How high is each biomarker in each NextMind session, and how much does it change from the calibration to the assembly? One row per subject and biomarker: a description, not a test.",
        "Level: mean Δ% of the whole session (% above or below rest), as in variations_<n>.xlsx. Calibrations mean: mean of the calibrations of the subject, each one weighs the same.",
        "Change: level of the Vise session minus level of the calibration, in Δ% points (positive = higher in the assembly). The test over all the subjects is in the sheet 'group_calib_to_vise'.",
    ]
    start = len(notes) + 2
    max_cals = max((len(s["calibrations"]) for s in subjects), default=0)
    columns = [("Subject", "subject", "text"), ("Biomarker", "biomarker", "text"),
               ("N calibrations", "n_cals", "int")]
    columns += [(f"Calibration {i}", f"cal_{i}", "f2") for i in range(1, max_cals + 1)]
    columns += [("Calibrations mean", "cal_mean", "f2"), ("Vise Task 1", "vise1", "f2"),
                ("Vise Task 2", "vise2", "f2")]
    first_change = len(columns) + 1
    columns += [(label, key, "f2") for key, label, _, _ in COMPARISONS]
    rows = []
    for subj in subjects:
        for (name, code), bm in zip(_CODES, biomarkers):
            lv = subject_levels(subj, code)
            row = {"subject": subj["subject"], "biomarker": f"{name} ({bm})", **lv}
            row.update({f"cal_{i}": v for i, v in enumerate(lv["cals"], 1)})
            rows.append(row)
    _write_table(ws, columns, rows, summary_groups=[], start_row=start,
                 col_groups=[(4, _FILL_BIOMARKERS), (first_change, _FILL_SART)],
                 row_block_key="subject")
    _finish_sheet(ws, freeze=f"C{start + 1}")
    _write_notes(ws, notes)


def group_tests(subjects, biomarkers):
    """Group test of every comparison of :data:`COMPARISONS` and every biomarker.

    The subjects of IGNORE_RECORDINGS are left out. For each comparison and
    biomarker: one change per subject (the subjects that have both sessions),
    two-sided Wilcoxon signed-rank test against 0 with at least
    ``MIN_WILCOXON_SUBJECTS`` subjects, Holm correction over the three
    biomarkers of the same comparison.

    Returns:
        list[dict]: one row per comparison and biomarker.
    """
    kept = [s for s in subjects if not is_ignored_recording(s["rec"])]
    rows = []
    for key, label, before, after in COMPARISONS:
        block = []
        for (name, code), bm in zip(_CODES, biomarkers):
            levels = [subject_levels(s, code) for s in kept]
            pairs = [(lv[before], lv[after]) for lv in levels
                     if np.isfinite(lv[before]) and np.isfinite(lv[after])]
            # Rounded: the levels have two decimals, so two changes of the same size
            # must count as a tie in the Wilcoxon ranks, not differ by 1e-15
            changes = np.round(np.array([b - a for a, b in pairs], dtype=float), 8)
            block.append({
                "comparison": label,
                "biomarker": f"{name} ({bm})",
                "n": len(changes),
                "median_before": float(np.median([a for a, _ in pairs])) if pairs else None,
                "median_after": float(np.median([b for _, b in pairs])) if pairs else None,
                "mean_change": float(np.mean(changes)) if len(changes) else None,
                "median_change": float(np.median(changes)) if len(changes) else None,
                "higher": int(np.sum(changes > 0)),
                "lower": int(np.sum(changes < 0)),
                "changes": changes,
            })
        target = label.split("→")[1].strip()
        for r, (p, p_holm) in zip(block, _wilcoxon_holm([r["changes"] for r in block])):
            r["p"], r["p_holm"] = p, p_holm
            result = _group_result(p_holm, r["median_change"], r["n"],
                                   f"↗ higher in {target}", f"↘ lower in {target}")
            r["result"] = "no difference shown" if result == "no change shown" else result
        rows += block
    return rows


def _sheet_group(wb, subjects, biomarkers):
    """``group_calib_to_vise``: test over the subjects of the changes from calibration to Vise."""
    ws = wb.create_sheet("group_calib_to_vise")
    ignored = ", ".join(getattr(cst, "IGNORE_RECORDINGS", []) or []) or "none"
    notes = [
        "Does the level of the biomarker change from the calibration to the assembly in the GROUP? Each subject gives one number: its change (sheet 'subject_calib_to_vise').",
        "Wilcoxon p: two-sided Wilcoxon signed-rank test of the changes against 0 (do the subjects tend to change in the same direction?). It needs at least 6 subjects: with 5 the p-value cannot go below 0.0625.",
        "p Holm: the three p-values of a comparison (CL, CS, AT) corrected together. Result: higher / lower when p Holm < 0.05 (direction = sign of the median change), otherwise no difference shown.",
        f"Subjects left out (IGNORE_RECORDINGS in modules/CONSTANTS.py): {ignored}. Median before / after: median level of the calibration / of the Vise session over the same subjects.",
    ]
    start = len(notes) + 2
    columns = [
        ("Comparison", "comparison", "text"), ("Biomarker", "biomarker", "text"),
        ("N subjects", "n", "int"),
        ("Median level before (Δ%)", "median_before", "f2"),
        ("Median level after (Δ%)", "median_after", "f2"),
        ("Mean change", "mean_change", "f2"), ("Median change", "median_change", "f2"),
        ("Higher in (subjects)", "higher", "int"), ("Lower in (subjects)", "lower", "int"),
        ("Wilcoxon p", "p", "f4"), ("p Holm (3 biomarkers)", "p_holm", "f4"),
        ("Group result", "result", "text"),
    ]
    _write_table(ws, columns, group_tests(subjects, biomarkers), summary_groups=[],
                 start_row=start, col_groups=[(4, _FILL_BIOMARKERS), (6, _FILL_SART)],
                 row_block_key="comparison")
    _finish_sheet(ws, freeze=f"C{start + 1}")
    _write_notes(ws, notes)


def run_trends_summary(results_root=None):
    """
    Main entrypoint for Option 12: write ``RESULTS/trends.xlsx`` (see the
    module docstring for its sheets).

    Args:
        results_root: the ``RESULTS`` folder; defaults to the project one.

    Returns:
        Path | None: the workbook path, or None if no subject could be read.
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)

    print("\n" + "=" * 70)
    print("  TRENDS WORKBOOK (Option 12)")
    print("=" * 70)

    subjects, biomarkers = _collect_subjects(results_root, verbose=True)
    if not subjects:
        return None

    wb = Workbook()
    wb.remove(wb.active)
    cohort = cohort_trends(results_root, [s["rec"] for s in subjects], biomarkers)
    _sheet_task_trends(wb, subjects, biomarkers, cohort)
    _sheet_subject_cognitive(wb, subjects, biomarkers, cohort)
    _sheet_group_cognitive(wb, subjects, biomarkers, cohort)
    _sheet_subject_levels(wb, subjects, biomarkers)
    _sheet_group(wb, subjects, biomarkers)
    levels = {s["rec"]: subject_action_levels(results_root, s, biomarkers) for s in subjects}
    _sheet_subject_actions(wb, subjects, biomarkers, levels)

    out_file = results_root / OUTPUT_FILENAME
    try:
        wb.save(out_file)
    except PermissionError:
        warning(f"Could not write {out_file}: close the file in Excel and run the option again.")
        return None
    print(f"\n[OK] Workbook saved to: {out_file}")
    return out_file


if __name__ == "__main__":
    run_trends_summary()
