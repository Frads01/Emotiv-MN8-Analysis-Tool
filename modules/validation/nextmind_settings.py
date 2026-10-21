"""
nextmind_settings.py
====================
NextMind device and challenge settings summarizer (Option 8).
Parses nextmind_settings.csv from each subject in RECORDS/, groups settings per subject
(collapsing identical session settings into a single entry), computes frequency distributions
across parameters, and exports the summary to RESULTS/nextmind_settings.csv and
RESULTS/variation_summary.xlsx (worksheet 'nextmind_settings').
"""

import os
import re
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from .utils import BASE_DIR, RESULTS_DIR, _autofit_forms_sheet


def parse_nextmind_settings(records_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parses nextmind_settings.csv for all subjects in records_dir.
    Collapses identical settings between sessions within a subject into a single row.
    Computes value frequency distributions for each parameter.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (df_subjects, df_frequencies)
    """
    records_dir = Path(records_dir)
    subject_entries = []

    for sub_dir in sorted(os.listdir(records_dir)):
        sub_path = records_dir / sub_dir
        if not sub_path.is_dir():
            continue
        settings_file = sub_path / "nextmind_settings.csv"
        if not settings_file.is_file():
            continue

        with open(settings_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if not lines:
            continue

        header = [h.strip() for h in lines[0].split(",")]

        # Split blocks separated by lines starting with '=' (e.g. '========')
        raw_blocks = []
        current_block = []
        for line in lines[1:]:
            if line.startswith("="):
                if current_block:
                    raw_blocks.append(current_block)
                    current_block = []
            else:
                current_block.append(line)
        if current_block:
            raw_blocks.append(current_block)

        sub_match = re.search(r"Sub\d+", sub_dir)
        sub_label = sub_match.group(0) if sub_match else sub_dir

        parsed_rows = []
        for blk_idx, blk in enumerate(raw_blocks):
            for row_str in blk:
                vals = [v.strip() for v in row_str.split(",")]
                row_dict = dict(zip(header, vals))
                parsed_rows.append((f"ViseChallenge_{blk_idx + 1}", row_dict))

        if not parsed_rows:
            continue

        setting_keys = [k for k in header if k != "trialIndex"]
        are_equal = True
        if len(parsed_rows) > 1:
            first_settings = [parsed_rows[0][1].get(k) for k in setting_keys]
            for _, r in parsed_rows[1:]:
                if [r.get(k) for k in setting_keys] != first_settings:
                    are_equal = False
                    break

        if are_equal and len(parsed_rows) > 1:
            entry = {"Subject": sub_label, "Session": "ViseChallenge_1 & 2", **parsed_rows[0][1]}
            subject_entries.append(entry)
        elif len(parsed_rows) == 1:
            entry = {"Subject": sub_label, "Session": parsed_rows[0][0], **parsed_rows[0][1]}
            subject_entries.append(entry)
        else:
            for sess_name, r in parsed_rows:
                entry = {"Subject": sub_label, "Session": sess_name, **r}
                subject_entries.append(entry)

    df_subjects = pd.DataFrame(subject_entries)

    # Compute frequencies
    freq_entries = []
    if not df_subjects.empty:
        param_cols = [c for c in df_subjects.columns if c not in ("Subject", "Session", "trialIndex")]
        n_total = len(df_subjects)
        for col in param_cols:
            vc = df_subjects[col].value_counts()
            for val, count in vc.items():
                pct = (count / n_total) * 100.0
                freq_entries.append({
                    "Parameter": col,
                    "Value": val,
                    "Count": int(count),
                    "Percentage (%)": round(pct, 1),
                    "N Total": n_total,
                })

    df_frequencies = pd.DataFrame(freq_entries)
    return df_subjects, df_frequencies


def save_nextmind_settings_csv(out_csv_path: Path, df_subjects: pd.DataFrame, df_frequencies: pd.DataFrame):
    """
    Saves the NextMind settings summary and frequency distributions to a single structured CSV.
    """
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv_path, "w", encoding="utf-8", newline="") as f:
        f.write("# NEXTMIND SUBJECT SETTINGS\n")
        df_subjects.to_csv(f, index=False)
        f.write("\n# NEXTMIND PARAMETER FREQUENCIES\n")
        df_frequencies.to_csv(f, index=False)
    print(f"  [CSV] Saved NextMind settings to: {out_csv_path}")


def save_nextmind_settings_to_excel(
    excel_path: Path,
    df_subjects: pd.DataFrame,
    df_frequencies: pd.DataFrame,
    sheet_name: str = "nextmind_settings"
):
    """
    Appends or creates a formatted worksheet 'nextmind_settings' in the specified Excel workbook.
    """
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    if excel_path.is_file():
        wb = openpyxl.load_workbook(excel_path)
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
    else:
        wb = openpyxl.Workbook()
        if "Sheet" in wb.sheetnames:
            del wb["Sheet"]

    ws = wb.create_sheet(title=sheet_name)

    # Styles
    font_title = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
    font_hdr = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_body = Font(name="Calibri", size=10)
    font_bold = Font(name="Calibri", size=10, bold=True)
    fill_navy = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    fill_dark_blue = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")
    fill_zebra = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
    border_thin = Border(
        left=Side(style="thin", color="D3D3D3"),
        right=Side(style="thin", color="D3D3D3"),
        top=Side(style="thin", color="D3D3D3"),
        bottom=Side(style="thin", color="D3D3D3")
    )
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")

    curr_row = 1

    # Section 1: Subject Settings Table
    ws.cell(row=curr_row, column=1, value="NEXTMIND SUBJECT SETTINGS").font = font_title
    ws.cell(row=curr_row, column=1).fill = fill_navy
    ws.merge_cells(start_row=curr_row, start_column=1, end_row=curr_row, end_column=len(df_subjects.columns))
    curr_row += 1

    # Headers Table 1
    for col_idx, col_name in enumerate(df_subjects.columns, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=col_name)
        c.font = font_hdr
        c.fill = fill_dark_blue
        c.alignment = align_center
        c.border = border_thin
    curr_row += 1

    # Data Table 1
    for r_idx, row in df_subjects.iterrows():
        fill_row = fill_zebra if r_idx % 2 == 1 else None
        for col_idx, col_name in enumerate(df_subjects.columns, 1):
            val = row[col_name]
            c = ws.cell(row=curr_row, column=col_idx, value=val)
            c.font = font_body
            if fill_row:
                c.fill = fill_row
            c.border = border_thin
            c.alignment = align_center if col_name not in ("Subject", "feedback") else align_left
        curr_row += 1

    curr_row += 2  # Spacer

    # Section 2: Frequency Distribution Table
    ws.cell(row=curr_row, column=1, value="PARAMETER FREQUENCY DISTRIBUTION").font = font_title
    ws.cell(row=curr_row, column=1).fill = fill_navy
    ws.merge_cells(start_row=curr_row, start_column=1, end_row=curr_row, end_column=len(df_frequencies.columns))
    curr_row += 1

    # Headers Table 2
    for col_idx, col_name in enumerate(df_frequencies.columns, 1):
        c = ws.cell(row=curr_row, column=col_idx, value=col_name)
        c.font = font_hdr
        c.fill = fill_dark_blue
        c.alignment = align_center
        c.border = border_thin
    curr_row += 1

    # Data Table 2
    for r_idx, row in df_frequencies.iterrows():
        fill_row = fill_zebra if r_idx % 2 == 1 else None
        for col_idx, col_name in enumerate(df_frequencies.columns, 1):
            val = row[col_name]
            c = ws.cell(row=curr_row, column=col_idx, value=val)
            c.font = font_body
            if fill_row:
                c.fill = fill_row
            c.border = border_thin
            if col_name in ("Count", "Percentage (%)", "N Total"):
                c.alignment = align_right
            else:
                c.alignment = align_left
        curr_row += 1

    _autofit_forms_sheet(ws)
    wb.save(excel_path)
    print(f"  [Excel] Saved worksheet '{sheet_name}' in: {excel_path}")


def run_nextmind_settings_summary(records_dir: Path = None, results_dir: Path = None):
    """
    Main runner for Option 8: NextMind settings extraction, frequency aggregation,
    and export to RESULTS/nextmind_settings.csv and RESULTS/variation_summary.xlsx.
    """
    records_dir = Path(records_dir or (BASE_DIR / "RECORDS"))
    results_dir = Path(results_dir or RESULTS_DIR)

    print("\n" + "=" * 60)
    print("  NEXTMIND SETTINGS SUMMARY (Option 8)")
    print("=" * 60)
    print(f"Reading subjects from: {records_dir}")

    df_subjects, df_frequencies = parse_nextmind_settings(records_dir)

    if df_subjects.empty:
        print("[WARNING] No NextMind settings found in subject directories.")
        return

    print(f"Successfully processed {len(df_subjects)} subject setting records.")

    # 1. Save RESULTS/nextmind_settings.csv
    out_csv = results_dir / "nextmind_settings.csv"
    save_nextmind_settings_csv(out_csv, df_subjects, df_frequencies)

    # 2. Save/Update worksheet in RESULTS/variation_summary.xlsx if present
    var_summary_xlsx = results_dir / "variation_summary.xlsx"
    if var_summary_xlsx.is_file():
        save_nextmind_settings_to_excel(var_summary_xlsx, df_subjects, df_frequencies, sheet_name="nextmind_settings")

    # 3. Save standalone RESULTS/nextmind_settings.xlsx
    standalone_xlsx = results_dir / "nextmind_settings.xlsx"
    save_nextmind_settings_to_excel(standalone_xlsx, df_subjects, df_frequencies, sheet_name="nextmind_settings")

    # Display clean table in terminal
    print("\n--- PARAMETER FREQUENCY SUMMARY ---")
    current_param = None
    for _, row in df_frequencies.iterrows():
        p = row["Parameter"]
        if p != current_param:
            print(f"\n[{p}] (N = {row['N Total']})")
            current_param = p
        print(f"  {row['Value']}: {row['Count']} ({row['Percentage (%)']}%)")

    print(f"\n[OK] NextMind settings summary completed.")


if __name__ == "__main__":
    run_nextmind_settings_summary()
