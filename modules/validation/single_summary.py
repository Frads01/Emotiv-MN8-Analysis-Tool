"""
single_summary.py
=================
Single-subject summary bundle (Option 10).

Collects, for one subject, everything the validation pipeline otherwise produces at
group level, and writes it to RESULTS/SINGLE_SUMMARY/{SubXXX}:

    SINGLE_SUMMARY/SubXXX/
        single_summary.xlsx      multi-sheet workbook (info, metrics, metrics_vs_group,
                                 variation tables, forms, nextmind_settings,
                                 cohort_position, legend)
        plots/                   per-subject summary plots as vector PDFs
        extremes_position.txt    where the subject sits in the cohort, per metric family

Data is read back from the artefacts the global options already generate
(validation/global.xlsx, validation/per_subject.xlsx, the subject's variations.xlsx,
variation_summary.xlsx, forms/forms_summary.xlsx), regenerating any that are missing.
That keeps the single-subject figures numerically identical to the group reports.
Winning biomarkers (B*), Wilcoxon and Friedman are cohort-level by definition and are
always taken from validation/global.xlsx.
"""

import os
import re
from copy import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from .utils import (
    BASE_DIR,
    RESULTS_DIR,
    VALIDATION_DIR,
    EVALUATION_MODE,
    _get_recordings_root,
    _find_subject_records_dir,
)
from .subject_evaluation import run_subject_evaluation
from .global_evaluation import run_global_evaluation
from .variation_evaluation import _build_subject_workbook, build_global_report
from .questionnaire_summary import run_questionnaire_summary
from .nextmind_settings import parse_nextmind_settings
from .subject_summary import build_cohort_dataframe, DEFAULT_BIOMARKERS
from ..logging_utils import debug, error, info, warning

SINGLE_SUMMARY_DIRNAME = "SINGLE_SUMMARY"

# Cohort metrics ranked in cohort_position / extremes_position.txt.
# (column, label, unit, value_format, high_is_extreme)
COHORT_METRICS = [
    ("mean_task_duration", "Assembly task completion time", "s", ".2f", True),
    ("mean_action_duration", "Single assembly action duration", "s", ".2f", True),
    ("total_errors", "Assembly errors (total)", "err", ".0f", True),
    ("mean_errors", "Assembly errors per task", "err", ".2f", True),
    ("last_cal_succ", "maxConfidence successes (last calibration)", "trials", ".0f", False),
    ("last_cal_mean_conf", "Mean maxConfidence (last calibration)", "", ".4f", False),
    ("vise_cl", "Cognitive Load - assembly (Vise)", "%", "+.2f", True),
    ("vise_cs", "Cognitive Stress - assembly (Vise)", "%", "+.2f", True),
    ("vise_at", "Attention - assembly (Vise)", "%", "+.2f", True),
    ("overall_cl", "Cognitive Load - overall", "%", "+.2f", True),
    ("overall_cs", "Cognitive Stress - overall", "%", "+.2f", True),
    ("overall_at", "Attention - overall", "%", "+.2f", True),
    ("sart_rt", "SART - reaction time", "s", ".2f", True),
    ("sart_err", "SART - errors", "err", ".0f", True),
    ("sart_cl", "SART - Cognitive Load", "%", "+.2f", True),
    ("sart_cs", "SART - Cognitive Stress", "%", "+.2f", True),
    ("sart_at", "SART - Attention", "%", "+.2f", True),
    ("stroop_rt", "Stroop - reaction time", "s", ".2f", True),
    ("stroop_err", "Stroop - errors", "err", ".0f", True),
    ("stroop_cl", "Stroop - Cognitive Load", "%", "+.2f", True),
    ("stroop_cs", "Stroop - Cognitive Stress", "%", "+.2f", True),
    ("stroop_at", "Stroop - Attention", "%", "+.2f", True),
    ("arithmetic_rt", "Arithmetic - reaction time", "s", ".2f", True),
    ("arithmetic_err", "Arithmetic - errors", "err", ".0f", True),
    ("arithmetic_cl", "Arithmetic - Cognitive Load", "%", "+.2f", True),
    ("arithmetic_cs", "Arithmetic - Cognitive Stress", "%", "+.2f", True),
    ("arithmetic_at", "Arithmetic - Attention", "%", "+.2f", True),
]

# Sections of extremes_position.txt, mirroring the 7 families of Option 9.
EXTREMES_SECTIONS = [
    ("1. TEMPO MEDIO DI COMPLETAMENTO TASK DI ASSEMBLAGGIO",
     ["mean_task_duration", "mean_action_duration"]),
    ("2. ERRORI COMMESSI DURANTE I TASK DI ASSEMBLAGGIO",
     ["total_errors", "mean_errors"]),
    ("3. MAXCONFIDENCE RAGGIUNTA NELL'ULTIMA CALIBRAZIONE",
     ["last_cal_succ", "last_cal_mean_conf"]),
    ("4. VARIAZIONI COGNITIVE MEDIE (ASSEMBLAGGIO E COMPLESSIVE)",
     ["vise_cl", "vise_cs", "vise_at", "overall_cl", "overall_cs", "overall_at"]),
    ("5. TEST COGNITIVI STANDARD: TEMPI DI RISPOSTA",
     ["sart_rt", "stroop_rt", "arithmetic_rt"]),
    ("6. TEST COGNITIVI STANDARD: ERRORI COMMESSI",
     ["sart_err", "stroop_err", "arithmetic_err"]),
    ("7. TEST COGNITIVI STANDARD: VALORI COGNITIVI MEDI",
     ["sart_cl", "sart_cs", "sart_at",
      "stroop_cl", "stroop_cs", "stroop_at",
      "arithmetic_cl", "arithmetic_cs", "arithmetic_at"]),
]

_FONT_TITLE = Font(name="Calibri", size=11, bold=True, color="1F497D")
_FONT_BOLD = Font(name="Calibri", size=11, bold=True)
_FONT_REG = Font(name="Calibri", size=11)
_FILL_HEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_FILL_SUBJECT = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
_SIDE_LIGHT = Side(style="thin", color="D9D9D9")
_BORDER_CELL = Border(left=_SIDE_LIGHT, right=_SIDE_LIGHT, top=_SIDE_LIGHT, bottom=_SIDE_LIGHT)


# =============================================================================
# SUBJECT RESOLUTION
# =============================================================================

def list_available_subjects(results_root=None):
    """
    List subject recording folders available under RESULTS.

    Returns:
        list[tuple[str, str]]: (short id e.g. 'Sub146', folder name e.g. 'Sub146__112124_26nov02')
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        return []
    out = []
    for d in sorted(os.listdir(results_root)):
        if not d.startswith("Sub"):
            continue
        if not (results_root / d).is_dir():
            continue
        out.append((d.split("__")[0].split("_")[0], d))
    return out


def resolve_subject(token, results_root=None):
    """
    Resolve a user-supplied subject token to a RESULTS recording folder name.
    Accepts 'Sub146', 'sub146', '146', the full folder name, or an absolute path.
    Falls back to the notes.csv split-session mapping (e.g. 124 -> Sub123).
    """
    results_root = Path(results_root or _get_recordings_root())
    entries = [folder for _, folder in list_available_subjects(results_root)]
    if not entries or token is None:
        return None

    tok = str(token).strip().strip('"').strip("'")
    if not tok:
        return None

    if tok in entries:
        return tok

    base = os.path.basename(os.path.normpath(tok))
    if base in entries:
        return base

    for d in entries:
        if d.lower() == tok.lower() or d.lower() == base.lower():
            return d

    m = re.search(r"(\d+)", base)
    if m:
        num = m.group(1)
        for d in entries:
            if re.match(rf"^Sub{num}(__|$)", d, re.IGNORECASE):
                return d
        # Split session: the recording number may map onto a different primary subject
        try:
            from modules.processing.data_loader import DataManager
            notes = DataManager.parse_notes()
            rec_info = notes.get("rec_map", {}).get(str(num))
            if rec_info:
                primary = str(rec_info.get("primary_rec", "")).strip()
                if primary:
                    for d in entries:
                        if re.match(rf"^Sub{primary}(__|$)", d, re.IGNORECASE):
                            return d
        except Exception as e:
            warning(f"could not read RECORDS/notes.csv to resolve the subject: {e}")

    return None


def _subject_sheet_id(rec):
    """
    Sheet key used for this subject inside validation/per_subject.xlsx (e.g. 'sub146').
    """
    return rec.split("_")[0].lower()


def _subject_number(rec):
    """
    Numeric subject id as a string (e.g. '146'), or None.
    """
    m = re.search(r"Sub(\d+)", rec, re.IGNORECASE)
    return m.group(1) if m else None


# =============================================================================
# SOURCE FILES
# =============================================================================

def _read_winning_biomarkers(global_file):
    """
    Read the winning biomarkers B* (CL, CS, AT) from validation/global.xlsx.
    """
    cl_bm, cs_bm, at_bm = DEFAULT_BIOMARKERS
    if not Path(global_file).is_file():
        return cl_bm, cs_bm, at_bm
    try:
        df_closest = pd.read_excel(global_file, sheet_name="closest")
        b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
        for target, slot in (("tsc.stew", "cl"), ("stress_combined", "cs"), ("pm.attention.scaled", "at")):
            row = df_closest[df_closest["target"] == target]
            if row.empty:
                continue
            val = str(row[b_col].iloc[0]).strip()
            if slot == "cl":
                cl_bm = val
            elif slot == "cs":
                cs_bm = val
            else:
                at_bm = val
    except Exception as exc:
        print(f"  [WARNING] Could not read winning biomarkers from {global_file}: {exc}")
    return cl_bm, cs_bm, at_bm


def _ensure_sources(results_root, rec, records_root=None, regenerate_missing=True):
    """
    Make sure every global artefact this summary reads from exists, regenerating
    the missing ones. Returns a dict of resolved paths (values may not exist if a
    regeneration step failed or was disabled).
    """
    results_root = Path(results_root)
    paths = {
        "global": VALIDATION_DIR / "global.xlsx",
        "per_subject": VALIDATION_DIR / "per_subject.xlsx",
        "variations": results_root / rec / "variations.xlsx",
        "variation_summary": results_root / "variation_summary.xlsx",
        "forms_summary": RESULTS_DIR / "forms" / "forms_summary.xlsx",
        "nextmind": results_root / "nextmind_settings.xlsx",
    }

    if not regenerate_missing:
        return paths

    # 1. Global evaluation (B*, Wilcoxon, Friedman) -- needed by almost everything below
    if not paths["global"].is_file():
        info(f"{paths['global'].name} not found. Running global evaluation (option 3)...")
        try:
            run_global_evaluation()
        except Exception as exc:
            print(f"  [WARNING] Global evaluation failed: {exc}")

    # 2. Per-subject metric tables
    if not paths["per_subject"].is_file():
        info(f"{paths['per_subject'].name} not found. Running per-subject evaluation (option 2)...")
        try:
            run_subject_evaluation()
        except Exception as exc:
            print(f"  [WARNING] Per-subject evaluation failed: {exc}")

    # 3. This subject's variation workbook (built on its own, not for the whole cohort)
    if not paths["variations"].is_file():
        info(f"{rec}/variations.xlsx not found. Building it for this subject...")
        try:
            cl_bm, cs_bm, at_bm = _read_winning_biomarkers(paths["global"])
            biomarkers = list(dict.fromkeys([cl_bm, cs_bm, at_bm]))
            rec_records_dir = _find_subject_records_dir(rec, results_root)
            wb_subj = _build_subject_workbook(rec, results_root / rec, rec_records_dir, biomarkers)
            if wb_subj is not None:
                wb_subj.save(paths["variations"])
                print(f"  -> Saved {paths['variations']}")
            else:
                print("  [WARNING] Subject workbook could not be built (missing TASK_RECORD/ANALYSIS_RES).")
        except Exception as exc:
            print(f"  [WARNING] Could not build subject variations workbook: {exc}")

    # 4. Group variation summary (needed for the cohort-deviation plot)
    if not paths["variation_summary"].is_file():
        info(f"{paths['variation_summary'].name} not found. Building group variation report (option 5)...")
        try:
            build_global_report(results_root, paths["variation_summary"])
        except Exception as exc:
            print(f"  [WARNING] Group variation report failed: {exc}")

    # 5. Questionnaires
    if not paths["forms_summary"].is_file():
        info(f"{paths['forms_summary'].name} not found. Running questionnaire summary (option 7)...")
        try:
            run_questionnaire_summary(records_root=records_root, results_root=results_root)
        except Exception as exc:
            print(f"  [WARNING] Questionnaire summary failed: {exc}")

    return paths


# =============================================================================
# SHEET HELPERS
# =============================================================================

def _write_section(ws, start_row, title, headers, rows, highlight_cols=None, note=None):
    """
    Write a titled table to a worksheet in the house style and return the next free row.

    Args:
        headers: list of column captions (None/empty to skip the header row).
        rows: list of row sequences; values are written as-is (floats rounded to 2 decimals).
        highlight_cols: 1-based column indexes whose header is highlighted (the subject's own data).
    """
    highlight_cols = set(highlight_cols or [])
    row = start_row

    if title:
        c = ws.cell(row=row, column=1, value=title)
        c.font = _FONT_TITLE
        row += 1

    if headers:
        for col_idx, h in enumerate(headers, 1):
            c = ws.cell(row=row, column=col_idx, value=h)
            c.font = _FONT_BOLD
            c.fill = _FILL_SUBJECT if col_idx in highlight_cols else _FILL_HEADER
            c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left", vertical="center")
            c.border = _BORDER_CELL
        row += 1

    for r_vals in rows:
        for col_idx, val in enumerate(r_vals, 1):
            c = ws.cell(row=row, column=col_idx)
            c.font = _FONT_REG
            c.border = _BORDER_CELL
            if val is None or (isinstance(val, float) and pd.isna(val)):
                c.value = "N/A"
                c.alignment = Alignment(horizontal="right")
            elif isinstance(val, (bool, np.bool_)):
                c.value = "yes" if val else "no"
                c.alignment = Alignment(horizontal="center")
            elif isinstance(val, (int, np.integer)):
                c.value = int(val)
                c.number_format = "0"
                c.alignment = Alignment(horizontal="right")
            elif isinstance(val, (float, np.floating)):
                c.value = round(float(val), 2)
                c.number_format = "0.00"
                c.alignment = Alignment(horizontal="right")
            else:
                c.value = str(val)
                c.alignment = Alignment(horizontal="left" if col_idx == 1 else "right")
        row += 1

    if note:
        c = ws.cell(row=row, column=1, value=note)
        c.font = Font(name="Calibri", size=10, italic=True, color="808080")
        row += 1

    return row + 1


def _autofit(ws, min_width=16, padding=3, skip_letters=()):
    """
    Adjust column widths to the longest rendered value in each column.
    """
    from openpyxl.utils import get_column_letter
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        if letter in skip_letters:
            continue
        max_len = 0
        for cell in col:
            val = cell.value
            if val is None:
                continue
            val_str = f"{val:.2f}" if isinstance(val, float) else str(val)
            for line in val_str.split("\n"):
                max_len = max(max_len, len(line))
        ws.column_dimensions[letter].width = max(max_len + padding, min_width)


def _copy_sheet(src_ws, dst_ws):
    """
    Copy values, styles, merged ranges and column widths from one worksheet to another
    (across workbooks), so the subject's variation tables keep their original look.
    """
    for row in src_ws.iter_rows():
        for cell in row:
            new_cell = dst_ws.cell(row=cell.row, column=cell.column, value=cell.value)
            if cell.has_style:
                new_cell.font = copy(cell.font)
                new_cell.fill = copy(cell.fill)
                new_cell.border = copy(cell.border)
                new_cell.alignment = copy(cell.alignment)
                new_cell.number_format = cell.number_format
    for rng in src_ws.merged_cells.ranges:
        dst_ws.merge_cells(str(rng))
    for letter, dim in src_ws.column_dimensions.items():
        if dim.width:
            dst_ws.column_dimensions[letter].width = dim.width
        dst_ws.column_dimensions[letter].hidden = dim.hidden


def _rank_in_cohort(values, value, high_is_first=True):
    """
    Rank a value inside a cohort of values (1 = most extreme in the chosen direction).

    Returns:
        tuple[int | None, int, float | None]: (rank, n valid, percentile 0-100)
    """
    vals = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    n = int(vals.size)
    if n == 0 or pd.isna(value):
        return None, n, None
    v = float(value)
    if high_is_first:
        rank = int(np.sum(vals > v)) + 1
        pct = float(np.sum(vals <= v)) / n * 100.0
    else:
        rank = int(np.sum(vals < v)) + 1
        pct = float(np.sum(vals >= v)) / n * 100.0
    return rank, n, pct


def _fmt_value(value, unit="", fmt=".2f"):
    """
    Format a metric value with its unit, as used in the text report.
    """
    if value is None or pd.isna(value):
        return "N/D"
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        debug(f"non-numeric value, written as text: {value!r} ({e})")
        return str(value)
    if fmt == ".0f":
        out = f"{int(round(v))}"
    else:
        out = f"{v:{fmt}}"
    if unit:
        out += unit if unit == "%" else f" {unit}"
    return out


# =============================================================================
# SHEET BUILDERS
# =============================================================================

def _build_info_sheet(wb, rec, subj_num, paths, biomarkers, cohort_n, rec_records_dir):
    """
    Build the 'info' sheet: identity, winning biomarkers and provenance of every figure.
    """
    ws = wb.create_sheet("info")
    cl_bm, cs_bm, at_bm = biomarkers
    row = 1

    rows = [
        ("Subject", rec.split("__")[0]),
        ("Recording folder", rec),
        ("Subject number", subj_num or "N/A"),
        ("RECORDS folder", str(rec_records_dir) if rec_records_dir else "N/A"),
        ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("Cohort size", cohort_n),
        ("Primary metric (EVALUATION_MODE)", str(EVALUATION_MODE)),
    ]
    row = _write_section(ws, row, "SUBJECT", ["Field", "Value"], rows)

    rows = [
        ("Cognitive Load (CL)", cl_bm),
        ("Cognitive Stress (CS)", cs_bm),
        ("Attention (AT)", at_bm),
    ]
    row = _write_section(
        ws, row, "WINNING BIOMARKERS (B*)", ["Dimension", "Biomarker"], rows,
        note="Cohort-level by definition: taken from validation/global.xlsx (sheet 'closest').",
    )

    rows = []
    for key, label in [
        ("global", "Winning biomarkers, Wilcoxon, Friedman"),
        ("per_subject", "Per-subject metrics and group statistics"),
        ("variations", "Subject variation tables"),
        ("variation_summary", "Group variation means (cohort deviation plot)"),
        ("forms_summary", "Questionnaires"),
        ("nextmind", "NextMind settings"),
    ]:
        p = paths.get(key)
        exists = p is not None and Path(p).is_file()
        if exists:
            status = "found"
        elif key == "nextmind":
            # Option 8 was never run: the settings are parsed straight from RECORDS instead
            status = "parsed from RECORDS"
        else:
            status = "missing"
        rows.append((label, str(p) if p else "N/A", status))
    row = _write_section(ws, row, "SOURCE FILES", ["Content", "Path", "Status"], rows)

    _autofit(ws, min_width=18)
    return ws


def _build_metrics_sheets(wb, paths, rec):
    """
    Copy the subject's metric table(s) out of validation/per_subject.xlsx and add a
    comparison against the cohort statistics from its 'summary_stats' sheet.
    """
    per_subject = paths.get("per_subject")
    if not per_subject or not Path(per_subject).is_file():
        print("  [WARNING] per_subject.xlsx unavailable: 'metrics' sheets skipped.")
        return

    subj_key = _subject_sheet_id(rec)
    try:
        all_sheets = pd.read_excel(per_subject, sheet_name=None)
    except Exception as exc:
        print(f"  [WARNING] Could not read {per_subject}: {exc}")
        return

    subj_sheets = {
        name: df for name, df in all_sheets.items()
        if name.lower() == subj_key or name.lower().startswith(f"{subj_key}_part")
    }
    if not subj_sheets:
        print(f"  [WARNING] No sheet '{subj_key}' in per_subject.xlsx: run option 2 to refresh it.")
        return

    df_main = subj_sheets[subj_key] if subj_key in subj_sheets else subj_sheets[sorted(subj_sheets)[0]]

    # --- metrics sheet (subject's own table, plus any split-session parts)
    ws = wb.create_sheet("metrics")
    row = 1
    for name in sorted(subj_sheets.keys()):
        df = subj_sheets[name]
        title = "SUBJECT METRICS" if name.lower() == subj_key else f"SUBJECT METRICS - {name}"
        rows = [tuple(r) for r in df.itertuples(index=False, name=None)]
        row = _write_section(ws, row, title, list(df.columns), rows)
    _autofit(ws, min_width=14)

    # --- metrics_vs_group sheet
    df_summary = all_sheets.get("summary_stats")
    if df_summary is None or df_summary.empty:
        return

    metrics = [c for c in df_main.columns if f"rank_{c}" in df_main.columns]
    if not metrics:
        return

    ws2 = wb.create_sheet("metrics_vs_group")
    headers = ["target", "candidate"]
    for m in metrics:
        headers.extend([
            f"subject_{m}", f"group_mean_{m}", f"group_std_{m}",
            f"delta_{m}", f"z_{m}", f"subject_rank_{m}", f"group_rank_{m}",
        ])

    out_rows = []
    for _, s_row in df_main.iterrows():
        t, c = s_row["target"], s_row["candidate"]
        g = df_summary[(df_summary["target"] == t) & (df_summary["candidate"] == c)]
        vals = [t, c]
        for m in metrics:
            s_val = pd.to_numeric(s_row.get(m), errors="coerce")
            s_rank = pd.to_numeric(s_row.get(f"rank_{m}"), errors="coerce")
            if g.empty:
                vals.extend([s_val, None, None, None, None, s_rank, None])
                continue
            g_mean = pd.to_numeric(g[f"mean_{m}"].iloc[0], errors="coerce") if f"mean_{m}" in g.columns else np.nan
            g_std = pd.to_numeric(g[f"std_{m}"].iloc[0], errors="coerce") if f"std_{m}" in g.columns else np.nan
            g_rank = pd.to_numeric(g[f"rank_{m}"].iloc[0], errors="coerce") if f"rank_{m}" in g.columns else np.nan
            delta = s_val - g_mean if pd.notna(s_val) and pd.notna(g_mean) else np.nan
            z = delta / g_std if pd.notna(delta) and pd.notna(g_std) and float(g_std) != 0.0 else np.nan
            vals.extend([s_val, g_mean, g_std, delta, z, s_rank, g_rank])
        out_rows.append(vals)

    _write_section(
        ws2, 1, "SUBJECT VS COHORT (per target / candidate pair)", headers, out_rows,
        note="delta = subject - group mean; z = delta / group std. Ranks: 1 = best within the target group.",
    )
    _autofit(ws2, min_width=14)


def _build_variation_sheets(wb, paths):
    """
    Copy the subject's variation tables (baseline, cognitive_task, calibration_N,
    visechallenge_N) verbatim from its variations.xlsx.
    """
    var_file = paths.get("variations")
    if not var_file or not Path(var_file).is_file():
        print("  [WARNING] Subject variations.xlsx unavailable: variation sheets skipped.")
        return []
    try:
        src_wb = openpyxl.load_workbook(var_file)
    except Exception as exc:
        print(f"  [WARNING] Could not read {var_file}: {exc}")
        return []

    copied = []
    for name in src_wb.sheetnames:
        dst = wb.create_sheet(name[:31])
        _copy_sheet(src_wb[name], dst)
        copied.append(name)
    src_wb.close()
    return copied


def _build_forms_sheet(wb, paths, subj_num, records_root=None):
    """
    Build the 'forms' sheet: this subject's demographics, NASA-TLX, SUS and GEQ answers,
    each next to the cohort reference values.
    """
    if not subj_num:
        return
    forms_file = paths.get("forms_summary")
    ws = wb.create_sheet("forms")
    row = 1
    wrote_any = False

    # --- 1. Demographics: raw answers from the source questionnaire
    records_root = Path(records_root or (BASE_DIR / "RECORDS"))
    forms_dir = records_root / "forms"
    if not forms_dir.is_dir():
        forms_dir = Path(os.getcwd()) / "RECORDS" / "forms"
    demo_csv = next((p for p in sorted(forms_dir.glob("*.csv")) if "demographic" in p.name.lower()), None)
    if demo_csv is not None:
        try:
            df_demo = pd.read_csv(demo_csv)
            id_col = next((c for c in df_demo.columns if "id tester" in c.strip().lower()), None)
            if id_col:
                mine = df_demo[df_demo[id_col].astype(str).str.strip() == str(subj_num)]
                if not mine.empty:
                    r = mine.iloc[0]
                    q_cols = [c for c in df_demo.columns
                              if c != id_col and "informazioni cronologiche" not in c.strip().lower()]
                    rows = []
                    for c in q_cols:
                        question = " ".join(str(c).split())
                        answer = r[c]
                        group_ref = ""
                        series = pd.to_numeric(df_demo[c], errors="coerce")
                        if series.notna().sum() == len(df_demo) and len(df_demo) > 1:
                            group_ref = f"mean {series.mean():.2f} +/- {series.std(ddof=1):.2f}"
                        else:
                            counts = df_demo[c].astype(str).str.strip().value_counts()
                            same = int(counts.get(str(answer).strip(), 0))
                            group_ref = f"{same}/{len(df_demo)} gave the same answer"
                        rows.append((question, answer, group_ref))
                    row = _write_section(ws, row, "DEMOGRAPHICS", ["Question", "Subject answer", "Cohort reference"],
                                         rows, highlight_cols=[2])
                    wrote_any = True
                else:
                    print(f"  [WARNING] No demographics row for ID Tester {subj_num}.")
        except Exception as exc:
            print(f"  [WARNING] Could not read demographics questionnaire: {exc}")

    if not forms_file or not Path(forms_file).is_file():
        if not wrote_any:
            wb.remove(ws)
            return
        _autofit(ws, min_width=16)
        return

    try:
        fwb = openpyxl.load_workbook(forms_file, data_only=True)
    except Exception as exc:
        print(f"  [WARNING] Could not read {forms_file}: {exc}")
        if not wrote_any:
            wb.remove(ws)
        return

    # --- 2. NASA-TLX: subject block vs group block
    if "nasatlx" in fwb.sheetnames:
        try:
            grid = [list(r) for r in fwb["nasatlx"].iter_rows(values_only=True)]
            group_ratings, group_weights = {}, {}
            for r in grid[1:]:
                key = str(r[0]).strip() if r and r[0] is not None else ""
                if key.startswith("Subject:") or key == "":
                    break
                if key.startswith("Overall"):
                    continue
                group_ratings[key] = r[1]
                group_weights[key] = r[3] if len(r) > 3 else None
            group_overall = next((r[1] for r in grid if str(r[0]).strip() == "Overall Mean"), None)
            group_overall_std = next((r[1] for r in grid if str(r[0]).strip() == "Overall Std"), None)

            start = next((i for i, r in enumerate(grid)
                          if r and str(r[0]).strip().lower() == f"subject: {subj_num}"), None)
            if start is not None:
                rows = []
                subj_overall = None
                for r in grid[start + 1:]:
                    key = str(r[0]).strip() if r and r[0] is not None else ""
                    if key == "" or key.startswith("Subject:"):
                        break
                    if key == "Subscale":
                        continue
                    if key.startswith("Overall"):
                        subj_overall = r[1]
                        continue
                    rows.append((key, r[1], group_ratings.get(key), r[3] if len(r) > 3 else None,
                                 group_weights.get(key)))
                rows.append(("Overall weighted score", subj_overall, group_overall, None, None))
                row = _write_section(
                    ws, row, "NASA-TLX",
                    ["Subscale", "Subject rating", "Cohort mean rating", "Subject weight", "Cohort weight"],
                    rows, highlight_cols=[2, 4],
                    note=f"Cohort overall weighted score: {group_overall} +/- {group_overall_std}.",
                )
                wrote_any = True
            else:
                print(f"  [WARNING] No NASA-TLX block for subject {subj_num}.")
        except Exception as exc:
            print(f"  [WARNING] Could not parse NASA-TLX sheet: {exc}")

    # --- 3 & 4. SUS and GEQ: one row per subject, compared against column statistics
    for sheet_name, title in (("sus", "SUS"), ("geq", "GEQ")):
        if sheet_name not in fwb.sheetnames:
            continue
        try:
            grid = [list(r) for r in fwb[sheet_name].iter_rows(values_only=True)]
            if not grid:
                continue
            headers = [str(h).strip() if h is not None else "" for h in grid[0]]
            df = pd.DataFrame(grid[1:], columns=headers)
            subj_col = headers[0]
            mine = df[df[subj_col].astype(str).str.strip() == str(subj_num)]
            if mine.empty:
                print(f"  [WARNING] No {title} row for subject {subj_num}.")
                continue
            r = mine.iloc[0]
            rows = []
            for c in headers[1:]:
                series = pd.to_numeric(df[c], errors="coerce")
                if series.notna().any():
                    rows.append((c, pd.to_numeric(r[c], errors="coerce"),
                                 float(series.mean()),
                                 float(series.std(ddof=1)) if series.notna().sum() > 1 else None))
                else:
                    rows.append((c, r[c], None, None))
            row = _write_section(ws, row, title,
                                 ["Item", "Subject", "Cohort mean", "Cohort std"],
                                 rows, highlight_cols=[2])
            wrote_any = True
        except Exception as exc:
            print(f"  [WARNING] Could not parse {title} sheet: {exc}")

    fwb.close()
    if not wrote_any:
        wb.remove(ws)
        return
    _autofit(ws, min_width=16)


def _build_nextmind_sheet(wb, paths, rec, records_root=None):
    """
    Build the 'nextmind_settings' sheet with this subject's NextMind parameters and,
    for each parameter, how common that value is across the cohort.
    """
    subj_label = f"Sub{_subject_number(rec)}" if _subject_number(rec) else rec.split("__")[0]
    df_subjects = pd.DataFrame()

    nm_file = paths.get("nextmind")
    if nm_file and Path(nm_file).is_file():
        try:
            df_subjects = pd.read_excel(nm_file, sheet_name=0)
        except Exception as exc:
            print(f"  [WARNING] Could not read {nm_file}: {exc}")

    if df_subjects.empty or "Subject" not in df_subjects.columns:
        records_root = Path(records_root or (BASE_DIR / "RECORDS"))
        if not records_root.is_dir():
            records_root = Path(os.getcwd()) / "RECORDS"
        try:
            df_subjects, _ = parse_nextmind_settings(records_root)
        except Exception as exc:
            print(f"  [WARNING] Could not parse NextMind settings: {exc}")
            return

    if df_subjects.empty or "Subject" not in df_subjects.columns:
        return

    mine = df_subjects[df_subjects["Subject"].astype(str).str.strip().str.lower() == subj_label.lower()]
    if mine.empty:
        print(f"  [WARNING] No NextMind settings for {subj_label}.")
        return

    ws = wb.create_sheet("nextmind_settings")
    row = 1
    param_cols = [c for c in df_subjects.columns if c not in ("Subject", "Session", "trialIndex")]
    n_total = len(df_subjects)

    for _, r in mine.iterrows():
        rows = []
        for c in param_cols:
            val = r[c]
            same = int((df_subjects[c].astype(str).str.strip() == str(val).strip()).sum())
            pct = (same / n_total * 100.0) if n_total else 0.0
            rows.append((c, val, f"{same}/{n_total} ({pct:.1f}%)"))
        title = f"NEXTMIND SETTINGS - {r.get('Session', 'session')}"
        row = _write_section(ws, row, title, ["Parameter", "Subject value", "Cohort sharing this value"],
                             rows, highlight_cols=[2])

    _autofit(ws, min_width=18)


def _build_cohort_position_sheet(wb, df_cohort, rec):
    """
    Build the 'cohort_position' sheet: the subject's value, cohort statistics, rank and
    percentile for every metric of the extreme/outlier analysis.
    """
    if df_cohort is None or df_cohort.empty:
        return None

    mine = df_cohort[df_cohort["subject"] == rec]
    if mine.empty:
        print(f"  [WARNING] {rec} is not in the cohort table: 'cohort_position' skipped.")
        return None
    srow = mine.iloc[0]

    ws = wb.create_sheet("cohort_position")
    rows = []
    for col, label, unit, _fmt, high_first in COHORT_METRICS:
        if col not in df_cohort.columns:
            continue
        series = pd.to_numeric(df_cohort[col], errors="coerce")
        value = pd.to_numeric(pd.Series([srow.get(col)]), errors="coerce").iloc[0]
        rank, n, pct = _rank_in_cohort(series.tolist(), value, high_is_first=high_first)
        std = float(series.std(ddof=1)) if series.notna().sum() > 1 else np.nan
        mean = float(series.mean()) if series.notna().any() else np.nan
        z = (float(value) - mean) / std if pd.notna(value) and pd.notna(mean) and pd.notna(std) and std != 0 else np.nan
        rows.append((
            label,
            unit or "-",
            value,
            mean,
            std,
            float(series.min()) if series.notna().any() else None,
            float(series.max()) if series.notna().any() else None,
            f"{rank}/{n}" if rank else "N/A",
            pct,
            z,
            "highest" if high_first else "lowest",
        ))

    _write_section(
        ws, 1, f"POSITION OF {rec.split('__')[0]} IN THE COHORT",
        ["Metric", "Unit", "Subject", "Cohort mean", "Cohort std", "Cohort min", "Cohort max",
         "Rank", "Percentile", "Z-score", "Rank 1 means"],
        rows, highlight_cols=[3],
        note="Rank 1 is the most extreme subject in the direction given by the last column. "
             "Percentile is the share of the cohort the subject is at or beyond in that direction.",
    )
    _autofit(ws, min_width=14)
    return ws


def _build_legend_sheet(wb, biomarkers):
    """
    Build the 'legend' sheet explaining how to read every sheet of the workbook.
    """
    cl_bm, cs_bm, at_bm = biomarkers
    ws = wb.create_sheet("legend")
    rows = [
        ("info", "Subject identity, winning biomarkers B* and the source file each figure comes from."),
        ("metrics", "This subject's table from validation/per_subject.xlsx: for every target/candidate pair, "
                    "cosine, Spearman rho, Euclidean distance and DTW distance, each with its intra-target rank "
                    "(1 = best for this subject). Split sessions add one table per part."),
        ("metrics_vs_group", "The same pairs set against the cohort statistics of per_subject.xlsx "
                             "(summary_stats): delta from the group mean and z-score."),
        ("baseline", "Absolute biomarker values measured during the baseline block."),
        ("cognitive_task", "Per-task variation tables (SART, Stroop, Arithmetic) with cognitive and "
                           "behavioural metrics."),
        ("calibration_N", "One table per NextMind calibration session."),
        ("visechallenge_N", "One table per assembly session: global block followed by one block per action."),
        ("forms", "This subject's questionnaire answers (demographics, NASA-TLX, SUS, GEQ) next to the "
                  "cohort reference values."),
        ("nextmind_settings", "The NextMind parameters used for this subject and how common each value is."),
        ("cohort_position", "Rank, percentile and z-score of the subject for every metric of the "
                            "extreme/outlier analysis (option 9)."),
        ("plots/", "Per-subject summary plots as vector PDFs, including the deviation from the cohort mean."),
        ("extremes_position.txt", "Narrative version of cohort_position, following the sections of option 9."),
        ("B* (CL)", cl_bm),
        ("B* (CS)", cs_bm),
        ("B* (AT)", at_bm),
        ("caution", "Exploratory analysis: these figures describe one subject and are not inferential on "
                    "their own. Wilcoxon, Holm and Friedman results remain cohort-level, in "
                    "validation/global.xlsx."),
    ]
    _write_section(ws, 1, "HOW TO READ THIS WORKBOOK", ["Sheet / item", "Meaning"], rows)
    ws.column_dimensions["B"].width = 110
    for r in range(1, ws.max_row + 1):
        ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 24
    return ws


# =============================================================================
# TEXT REPORT
# =============================================================================

def _build_extremes_position_report(df_cohort, rec, biomarkers, results_root):
    """
    Build the text report describing where the subject sits in the cohort, following the
    same seven metric families as the extreme/outlier report of option 9.
    """
    cl_bm, cs_bm, at_bm = biomarkers
    mine = df_cohort[df_cohort["subject"] == rec]
    srow = mine.iloc[0]
    display = str(srow.get("display", rec))

    lines = []
    lines.append("=" * 80)
    lines.append("        POSIZIONE DEL SOGGETTO NELLA COORTE - ANALISI SPERIMENTALE")
    lines.append("=" * 80)
    lines.append(f"Soggetto         : {display}")
    lines.append(f"Data generazione : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Cartella dati    : {Path(results_root).resolve()}")
    lines.append(f"Soggetti coorte  : {len(df_cohort)}")
    lines.append(f"Biomarcatori     : Carico Cognitivo (CL) = {cl_bm}")
    lines.append(f"                   Stress Cognitivo (CS) = {cs_bm}")
    lines.append(f"                   Attenzione       (AT) = {at_bm}")
    if bool(srow.get("is_split", False)):
        lines.append(f"Sessione split   : include rec {'; '.join(srow.get('all_recs', []))}")
    lines.append("-" * 80)
    lines.append("Rank 1 = soggetto piu' estremo nella direzione indicata fra parentesi.")
    lines.append("")

    meta = {col: (label, unit, fmt, high) for col, label, unit, fmt, high in COHORT_METRICS}

    for title, cols in EXTREMES_SECTIONS:
        lines.append(title)
        lines.append("-" * 80)
        for col in cols:
            if col not in meta or col not in df_cohort.columns:
                continue
            label, unit, fmt, high_first = meta[col]
            series = pd.to_numeric(df_cohort[col], errors="coerce")
            value = pd.to_numeric(pd.Series([srow.get(col)]), errors="coerce").iloc[0]
            rank, n, pct = _rank_in_cohort(series.tolist(), value, high_is_first=high_first)
            direction = "max" if high_first else "min"

            lines.append(f"   * {label}")
            lines.append(f"     - Valore soggetto : {_fmt_value(value, unit, fmt)}")
            if series.notna().any():
                mean_fmt = ".2f" if fmt == ".0f" else fmt
                lines.append(
                    f"     - Coorte          : media {_fmt_value(series.mean(), unit, mean_fmt)}"
                    f" | min {_fmt_value(series.min(), unit, fmt)}"
                    f" | max {_fmt_value(series.max(), unit, fmt)}"
                )
            if rank:
                pos = f"{rank}/{n}"
                extreme_note = "  <-- SOGGETTO ELETTO" if rank == 1 else ""
                lines.append(f"     - Posizione       : {pos} ({direction}) | percentile {pct:.1f}%{extreme_note}")
            else:
                lines.append("     - Posizione       : N/D (metrica non disponibile per questo soggetto)")

            valid = df_cohort.dropna(subset=[col])
            if not valid.empty:
                target_val = valid[col].max() if high_first else valid[col].min()
                names = valid[valid[col] == target_val]["display"].astype(str).tolist()
                holders = ", ".join(names[:4])
                if len(names) > 4:
                    holders += f" (+{len(names) - 4} altri a pari merito)"
                lines.append(f"     - Estremo coorte  : {holders} -> {_fmt_value(target_val, unit, fmt)}")
            lines.append("")
        lines.append("")

    lines.append("=" * 80)
    lines.append("SINTESI: metriche in cui il soggetto e' il piu' estremo della coorte")
    lines.append("=" * 80)
    firsts = []
    for col, label, unit, fmt, high_first in COHORT_METRICS:
        if col not in df_cohort.columns:
            continue
        series = pd.to_numeric(df_cohort[col], errors="coerce")
        value = pd.to_numeric(pd.Series([srow.get(col)]), errors="coerce").iloc[0]
        rank, _, _ = _rank_in_cohort(series.tolist(), value, high_is_first=high_first)
        if rank == 1:
            firsts.append(f"   - {label}: {_fmt_value(value, unit, fmt)} ({'max' if high_first else 'min'} di coorte)")
    if firsts:
        lines.extend(firsts)
    else:
        lines.append("   - Nessuna: il soggetto non e' estremo su nessuna delle metriche analizzate.")
    lines.append("=" * 80)

    return "\n".join(lines)


# =============================================================================
# ENTRYPOINT (OPTION 10)
# =============================================================================

def run_single_subject_summary(subject=None, results_root=None, records_root=None,
                               regenerate_missing=True, export_plots=True):
    """
    Collect every statistic, table and plot available for one subject and save the
    bundle to RESULTS/SINGLE_SUMMARY/{SubXXX}.

    Args:
        subject: subject token ('Sub146', '146', the full folder name, or a path).
        results_root: RESULTS directory (defaults to the pipeline's own).
        records_root: RECORDS directory (defaults to BASE_DIR/RECORDS).
        regenerate_missing: regenerate any missing global artefact before reading it.
        export_plots: also export the per-subject plot PDFs.

    Returns:
        Path | None: the output directory, or None if nothing could be produced.
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        error(f"RESULTS directory not found at {results_root}")
        return None

    rec = resolve_subject(subject, results_root)
    if not rec:
        error(f"Subject '{subject}' not found in {results_root}.")
        available = ", ".join(s for s, _ in list_available_subjects(results_root))
        if available:
            print(f"        Available subjects: {available}")
        return None

    subj_short = rec.split("__")[0]
    subj_num = _subject_number(rec)
    records_root = Path(records_root or (BASE_DIR / "RECORDS"))
    if not records_root.is_dir():
        records_root = Path(os.getcwd()) / "RECORDS"
    rec_records_dir = _find_subject_records_dir(rec, results_root)

    print("=" * 80)
    print(f"      SINGLE SUBJECT SUMMARY - {rec}")
    print("=" * 80)

    out_dir = results_root / SINGLE_SUMMARY_DIRNAME / subj_short
    out_dir.mkdir(parents=True, exist_ok=True)
    info(f"Output directory: {out_dir}")

    # 1. Make sure every source artefact exists
    paths = _ensure_sources(results_root, rec, records_root=records_root,
                            regenerate_missing=regenerate_missing)
    biomarkers = _read_winning_biomarkers(paths["global"])
    info(f"Winning biomarkers: CL={biomarkers[0]}, CS={biomarkers[1]}, AT={biomarkers[2]}")

    # 2. Cohort table, shared with the extreme/outlier analysis
    info("Building cohort reference table...")
    df_cohort, cohort_bms = build_cohort_dataframe(results_root, records_root, verbose=False)
    if df_cohort is not None and not df_cohort.empty:
        biomarkers = cohort_bms
    cohort_n = int(len(df_cohort)) if df_cohort is not None else 0

    # 3. Workbook
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    _build_info_sheet(wb, rec, subj_num, paths, biomarkers, cohort_n, rec_records_dir)
    _build_metrics_sheets(wb, paths, rec)
    copied = _build_variation_sheets(wb, paths)
    if copied:
        info(f"Copied variation sheets: {', '.join(copied)}")
    _build_forms_sheet(wb, paths, subj_num, records_root=records_root)
    _build_nextmind_sheet(wb, paths, rec, records_root=records_root)
    _build_cohort_position_sheet(wb, df_cohort, rec)
    _build_legend_sheet(wb, biomarkers)

    out_xlsx = out_dir / "single_summary.xlsx"
    wb.save(out_xlsx)
    print(f"[OK] Saved workbook: {out_xlsx} (sheets: {wb.sheetnames})")

    # 4. Text report on the subject's position in the cohort
    if df_cohort is not None and not df_cohort.empty and (df_cohort["subject"] == rec).any():
        report = _build_extremes_position_report(df_cohort, rec, biomarkers, results_root)
        out_txt = out_dir / "extremes_position.txt"
        out_txt.write_text(report, encoding="utf-8")
        print(f"[OK] Saved report: {out_txt}")
    else:
        warning("Cohort table unavailable: extremes_position.txt skipped.")

    # 5. Per-subject plots
    if export_plots:
        try:
            from modules.plotter.summary_plotter import export_subject_variation_plots
            export_subject_variation_plots(
                results_root / rec,
                out_dir / "plots",
                records_base=rec_records_dir,
            )
        except Exception as exc:
            warning(f"Could not export per-subject plots: {exc}")

    print(f"\n[OK] Single subject summary completed for {rec} -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    import sys
    run_single_subject_summary(sys.argv[1] if len(sys.argv) > 1 else None)
