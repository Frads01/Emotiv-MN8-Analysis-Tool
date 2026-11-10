"""
variation_evaluation.py
========================
Summary of changes and trend evaluation across tasks, calibration, and assembly
conditions (Option 5). Generates per-subject variations.xlsx and aggregated
group-level variation_summary.xlsx.
"""

import os
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from .utils import (
    BASE_DIR,
    VALIDATION_DIR,
    IGNORE_RECORDINGS,
    TASK_SHORT_LABELS,
    _get_recordings_root,
)
from .global_evaluation import run_global_evaluation
from .sound_background import SOUND_KEYS, SOUND_LABELS, subject_session_sounds
from ..logging_utils import error, info, warning
# This module skips column D and uses a minimum width of 16: both are
# parameters of the shared function.
from .xlsx_style import autofit_columns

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
    Load the non-normalized EEG feature series across cognitive load, attention, and stress subfolders.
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
    except Exception as e:
        warning(f"unparsable selectionTriggers: the action is counted "
                f"with zero correct selections and no intervals: {e}")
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


def _append_table_to_sheet(ws, start_row, df_data, title=None, sep_before_metric=None):
    """
    Append formatted 3-column table (Metric | Mean | Std) to an openpyxl worksheet, returning next starting row.
    Column D stores N (hidden from view). Applies 2 decimal places to numeric values and draws
    a horizontal separator before sep_before_metric if specified.
    """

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
    sep_side = Side(style="thin", color="000000")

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
        prev_row = None
        for _, r in df_data.iterrows():
            metric_name = str(r["Metric"])

            is_sep_row = False
            if sep_before_metric and prev_row is not None:
                matches_sep = (metric_name == sep_before_metric) if isinstance(sep_before_metric, str) else (metric_name in sep_before_metric)
                if matches_sep:
                    is_sep_row = True
                    for col_idx in [1, 2, 3]:
                        c_prev = ws.cell(row=prev_row, column=col_idx)
                        cur_b = c_prev.border
                        c_prev.border = Border(
                            left=cur_b.left if cur_b else Side(style="thin", color="D9D9D9"),
                            right=cur_b.right if cur_b else Side(style="thin", color="D9D9D9"),
                            top=cur_b.top if cur_b else Side(style="thin", color="D9D9D9"),
                            bottom=sep_side,
                        )

            cell_top = sep_side if is_sep_row else Side(style="thin", color="D9D9D9")
            border_current = Border(
                left=Side(style="thin", color="D9D9D9"),
                right=Side(style="thin", color="D9D9D9"),
                top=cell_top,
                bottom=Side(style="thin", color="D9D9D9"),
            )

            c1 = ws.cell(row=row, column=1, value=metric_name)
            c1.font = font_regular
            c1.border = border_current

            m_val = r["Mean"]
            c2 = ws.cell(row=row, column=2)
            c2.font = font_regular
            c2.border = border_current
            c2.alignment = Alignment(horizontal="right")
            if pd.isna(m_val) or (isinstance(m_val, str) and str(m_val).strip() == "N/A"):
                c2.value = "N/A"
            elif isinstance(m_val, (int, np.integer)):
                c2.value = int(m_val)
                c2.number_format = "0"
            elif isinstance(m_val, float) and m_val.is_integer() and (metric_name.endswith("_count") or metric_name.endswith("_sum") or metric_name.endswith("_responses") or metric_name.endswith("_selections")):
                c2.value = int(m_val)
                c2.number_format = "0"
            else:
                c2.value = round(float(m_val), 2)
                c2.number_format = "0.00"

            s_val = r["Std"]
            c3 = ws.cell(row=row, column=3)
            c3.font = font_regular
            c3.border = border_current
            c3.alignment = Alignment(horizontal="right")
            if pd.isna(s_val) or (isinstance(s_val, str) and str(s_val).strip() == "N/A"):
                c3.value = "N/A"
            else:
                c3.value = round(float(s_val), 2)
                c3.number_format = "0.00"

            n_val = r.get("N", np.nan)
            c4 = ws.cell(row=row, column=4)
            if pd.notna(n_val):
                c4.value = int(n_val)

            prev_row = row
            row += 1

    ws.column_dimensions["D"].hidden = True
    return row


def _build_subject_workbook(rec, rec_results_dir, rec_records_dir, selected_biomarkers):
    """
    Build multi-sheet openpyxl Workbook containing task-level summaries, calibration and assembly metrics.
    """

    wb = openpyxl.Workbook()
    default_sheet = wb.active
    wb.remove(default_sheet)

    ar_dir = rec_results_dir / "TASK_RECORD" / "ANALYSIS_RES"
    if not ar_dir.is_dir():
        return None

    df_im = pd.DataFrame()
    folders = []
    if rec_records_dir:
        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(rec_records_dir)
        im_dfs = []
        for fld in folders:
            im_files = list(Path(fld).glob("*_intervalMarker.csv"))
            if im_files:
                try:
                    im_dfs.append(pd.read_csv(im_files[0]))
                except Exception as e:
                    warning(f"could not read the intermediate metrics CSV: {e}")
        if im_dfs:
            df_im = pd.concat(im_dfs, ignore_index=True)

    all_task_dirs = [d for d in ar_dir.iterdir() if d.is_dir()]

    # 1. Baseline (absolute values)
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
        autofit_columns(ws, min_width=16, skip={"D"})

    # 2. Standard cognitive tasks: sart, stroop, arithmetic (in a single sheet 'cognitive_task')
    ws_cog = wb.create_sheet(title="cognitive_task")
    curr_row_cog = 1
    for task_name in ["sart", "stroop", "arithmetic"]:
        t_dir = next((d for d in all_task_dirs if task_name in d.name.lower()), None)
        if not t_dir:
            continue
        df_eeg = _load_task_eeg(t_dir)
        t_start, t_end = None, None
        if not df_im.empty and "type" in df_im.columns:
            m = df_im[
                (df_im["type"].astype(str).str.lower().str.contains(task_name)) &
                (pd.to_numeric(df_im["duration"], errors="coerce") > 0)
            ]
            if not m.empty:
                t_start = float(m.iloc[-1]["timestamp"])
                t_end = t_start + float(m.iloc[-1]["duration"])
        df_summary = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start, t_end)

        rt_mean, rt_std, rt_n = np.nan, np.nan, 0
        corr_cnt, err_cnt, to_cnt = 0, 0, 0
        if folders:
            for fld in reversed(folders):
                behav_file = Path(fld) / f"{task_name}_results.csv"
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
                        break
                    except Exception as e:
                        warning(f"could not read the behavioral CSV: {e}")

        extra_rows = pd.DataFrame([
            {"Metric": "reactionTime", "Mean": rt_mean, "Std": rt_std, "N": rt_n},
            {"Metric": "correct_responses", "Mean": corr_cnt, "Std": np.nan, "N": 1},
            {"Metric": "error_responses", "Mean": err_cnt, "Std": np.nan, "N": 1},
            {"Metric": "timeout_responses", "Mean": to_cnt, "Std": np.nan, "N": 1},
        ])
        df_task = pd.concat([df_summary, extra_rows], ignore_index=True)
        task_label = "Arithmetic" if task_name.lower() == "arithmetic" else TASK_SHORT_LABELS.get(task_name, task_name.title())
        curr_row_cog = _append_table_to_sheet(
            ws_cog, curr_row_cog, df_task,
            title=f"Task: {task_label}",
            sep_before_metric="reactionTime"
        )
        curr_row_cog += 1  # 1 empty row between task tables

    autofit_columns(ws_cog)

    # 3. Nextmind Calibration
    cal_blocks = []
    if folders:
        for fld in folders:
            cal_file = Path(fld) / "nextmind_calibration_results.csv"
            if cal_file.is_file():
                cal_blocks.extend(_parse_delimited_blocks(cal_file))

    if cal_blocks:
        im_cal = df_im[
            (df_im["type"] == "NextmindCalibration") &
            (pd.to_numeric(df_im["duration"], errors="coerce") > 0)
        ] if not df_im.empty and "type" in df_im.columns else pd.DataFrame()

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
            _append_table_to_sheet(ws, 1, df_cal, sep_before_metric="diff_onset_maxconf_sec")
            autofit_columns(ws, min_width=16, skip={"D"})

    # 4. Nextmind Vise Challenge
    vise_blocks = []
    if folders:
        for fld in folders:
            vise_file = Path(fld) / "nextmind_results.csv"
            if vise_file.is_file():
                try:
                    df_v = pd.read_csv(vise_file)
                    if "completionStatus" in df_v.columns:
                        if df_v["completionStatus"].astype(str).str.lower().str.contains("abort").any():
                            continue
                except Exception as e:
                    warning(f"could not read the Vise Challenge CSV: {e}")
                vise_blocks.extend(_parse_delimited_blocks(vise_file))

    if vise_blocks:
        im_vise = df_im[
            (df_im["type"] == "ViseChallenge") &
            (pd.to_numeric(df_im["duration"], errors="coerce") > 0)
        ] if not df_im.empty and "type" in df_im.columns else pd.DataFrame()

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
                {"Metric": "correct_selections", "Mean": total_corr, "Std": np.nan, "N": 1},
                {"Metric": "correct_selections_per_action", "Mean": corr_mean, "Std": corr_std, "N": len(corr_counts)},
                {"Metric": "wrong_selections", "Mean": total_wrong, "Std": np.nan, "N": 1},
                {"Metric": "wrong_selections_per_action", "Mean": wrong_mean, "Std": wrong_std, "N": len(wrong_counts)},
                {"Metric": "action_duration", "Mean": rt_mean, "Std": rt_std, "N": rt_n},
                {"Metric": "correct_selection_interval", "Mean": cond_trig_m, "Std": cond_trig_s, "N": cond_trig_n},
            ])
            df_cond_glob = pd.concat([df_summary_glob, extra_cond_rows], ignore_index=True)

            ws = wb.create_sheet(title=sheet_title)
            curr_row = 1
            curr_row = _append_table_to_sheet(
                ws, curr_row, df_cond_glob,
                title="Global",
                sep_before_metric=["correct_selections", "action_duration"]
            )
            curr_row += 2  # 2 empty rows between Global and Action tables

            for act in actions_info:
                act_rows = [
                    {"Metric": "correct_selections", "Mean": act["corr_cnt"], "Std": np.nan, "N": 1},
                    {"Metric": "wrong_selections", "Mean": act["wrong_cnt"], "Std": np.nan, "N": 1},
                    {"Metric": "correct_selection_interval", "Mean": act["trig_m"], "Std": act["trig_s"], "N": act["trig_n"]},
                ]
                for lbl, val in act["discrete_intervals"]:
                    act_rows.append({"Metric": lbl, "Mean": val, "Std": np.nan, "N": 1})

                df_act_full = pd.concat([act["df_eeg"], pd.DataFrame(act_rows)], ignore_index=True)
                curr_row = _append_table_to_sheet(
                    ws, curr_row, df_act_full,
                    title=f"Action: {act['action_name']}",
                    sep_before_metric=["correct_selections", "correct_selection_interval"]
                )
                curr_row += 1  # 1 empty row between Action tables

            autofit_columns(ws, min_width=16, skip={"D"})

    return wb


def _sheet_idx(sheet_name):
    """Sort key: the trailing number of a ``calibration_<n>`` / ``visechallenge_<n>`` sheet."""
    m = re.search(r"_(\d+)$", sheet_name)
    return int(m.group(1)) if m else 1


def _pool_tables(tables):
    """Pool several Metric/Mean/Std/N tables (one per session) into one DataFrame.

    Metrics keep their first-seen order; every metric is pooled with
    :func:`_calc_pooled_stats` over the tables that contain it.
    """
    tables = list(tables)
    metrics_order = []
    for tbl in tables:
        for row_dict in tbl:
            if row_dict["Metric"] not in metrics_order:
                metrics_order.append(row_dict["Metric"])

    rows_agg = []
    for m in metrics_order:
        sub_stats = []
        for tbl in tables:
            match = next((x for x in tbl if x["Metric"] == m), None)
            if match:
                sub_stats.append((match["Mean"], match["Std"], match["N"]))
        m_pooled, s_pooled = _calc_pooled_stats(sub_stats)
        rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled})
    return pd.DataFrame(rows_agg)


def _write_vise_sheet(ws, entries, start_row=1):
    """Write the pooled Global and per-action tables of a set of Vise sessions.

    Args:
        ws: the destination worksheet.
        entries: parsed ``visechallenge_<n>`` sheets, each a dict with
            ``global_table`` and ``actions``.
        start_row: first row to write on.
    """
    curr_row = _append_table_to_sheet(
        ws, start_row, _pool_tables(e["global_table"] for e in entries),
        title="Global",
        sep_before_metric=["correct_selections", "action_duration"]
    )
    curr_row += 2  # 2 empty rows between Global and Action tables

    actions_order = []
    for e in entries:
        for aname in e["actions"].keys():
            if aname not in actions_order:
                actions_order.append(aname)

    for aname in actions_order:
        curr_row = _append_table_to_sheet(
            ws, curr_row, _pool_tables(e["actions"][aname] for e in entries if aname in e["actions"]),
            title=f"Action: {aname}",
            sep_before_metric=["correct_selections", "correct_selection_interval"]
        )
        curr_row += 1  # 1 empty row between Action tables

    autofit_columns(ws, min_width=16, skip={"D"})


def _drift_biomarkers(results_root):
    """The CL, CS and AT winning biomarkers (``validation/global.xlsx``), with defaults."""
    global_file = results_root / "validation" / "global.xlsx"
    cl_bm, cs_bm, at_bm = "ratio.tli.avg", "band.betah.avg", "ratio.ei.avg"
    if global_file.is_file():
        try:
            df_closest = pd.read_excel(global_file, sheet_name="closest")
            b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
            cl_row = df_closest[df_closest["target"] == "tsc.stew"]
            cs_row = df_closest[df_closest["target"] == "stress_combined"]
            at_row = df_closest[df_closest["target"] == "pm.attention.scaled"]
            if not cl_row.empty: cl_bm = str(cl_row[b_col].iloc[0]).strip()
            if not cs_row.empty: cs_bm = str(cs_row[b_col].iloc[0]).strip()
            if not at_row.empty: at_bm = str(at_row[b_col].iloc[0]).strip()
        except Exception as e:
            warning(f"could not read the 'closest' sheet of the global report: {e}")
    return [cl_bm, cs_bm, at_bm]


def _collect_folder_drift(t_folder, target_bms, store, label):
    """Append the (initial, final) means of each biomarker of one task folder to ``store``.

    Initial and final are the first and last 15% of the epochs of the
    ``variations/*_variations.csv`` file of the folder.
    """
    if not t_folder or not t_folder.is_dir():
        return
    f_vars = list((t_folder / "variations").glob("*_variations.csv"))
    if not f_vars:
        return
    try:
        df_v = pd.read_csv(f_vars[0])
        n_epochs = len(df_v)
        if n_epochs < 2:
            return
        k = max(1, int(round(n_epochs * 0.15)))
        for bm in target_bms:
            col = next((c for c in df_v.columns if c.lower() == bm.lower()), None)
            if not col:
                continue
            v_init = pd.to_numeric(df_v[col].iloc[:k], errors="coerce").dropna().to_numpy()
            v_final = pd.to_numeric(df_v[col].iloc[-k:], errors="coerce").dropna().to_numpy()
            if len(v_init) and len(v_final):
                store[bm].append((float(np.mean(v_init)), float(np.mean(v_final))))
    except Exception as e:
        warning(f"Could not process drift for {label}: {e}")


def _drift_table(store, target_bms):
    """Mean/std of final - initial for each biomarker, plus the initial and final means."""
    task_rows = []
    for bm in target_bms:
        pairs = store[bm]
        if pairs:
            d_list = [f - i for i, f in pairs]
            m_delta = float(np.mean(d_list))
            s_delta = float(np.std(d_list, ddof=1)) if len(d_list) > 1 else 0.0
            m_init = float(np.mean([i for i, _ in pairs]))
            m_final = float(np.mean([f for _, f in pairs]))
            n_val = len(d_list)
        else:
            m_delta, s_delta, m_init, m_final, n_val = np.nan, np.nan, np.nan, np.nan, 0
        task_rows.append({
            "Metric": bm,
            "Mean": m_delta,
            "Std": s_delta,
            "N": n_val,
            "Mean_Initial": m_init,
            "Mean_Final": m_final,
        })
    return pd.DataFrame(task_rows)


def _build_sound_sheets(wb_out, parsed_subjects, results_root, target_bms):
    """Add the comparison of calibrations and Vise sessions by background sound.

    The category of every session comes from ``subj_data["sounds"]`` (read
    from the ``marker_value`` column of the RECORDS interval markers).
    Unlike the ``calibration`` sheet, which keeps only the last calibration of
    each subject, here every session with a defined category counts as one
    entry of its category. Nothing is written if no category is defined.

    Sheets: ``sound_sessions`` (which session has which sound),
    ``sound_calibration``, ``sound_vise_<none|ambient|office>`` and
    ``sound_initial_vs_final``.
    """
    groups = {code: {"calibration": [], "visechallenge": []} for code in SOUND_LABELS}
    for sd in parsed_subjects:
        for sess_key, code in sorted(sd.get("sounds", {}).items()):
            if sess_key not in sd["sheets"]:
                continue
            task = "calibration" if sess_key.startswith("calibration_") else "visechallenge"
            groups[code][task].append((sd, sess_key))

    if not any(g["calibration"] or g["visechallenge"] for g in groups.values()):
        info("No background sound defined in the interval markers: sound comparison skipped.")
        return

    # Which session has which sound, for traceability
    ws_map = wb_out.create_sheet(title="sound_sessions")
    ws_map.append(["Subject", "Session", "Sound code", "Sound"])
    for c in ws_map[1]:
        c.font = Font(name="Calibri", size=11, bold=True)
    for code in SOUND_LABELS:
        for task in ("calibration", "visechallenge"):
            for sd, sess_key in groups[code][task]:
                ws_map.append([sd["subj_id"], sess_key, code, SOUND_LABELS[code]])
    autofit_columns(ws_map)

    # Calibration: one pooled table per category
    ws_cal = wb_out.create_sheet(title="sound_calibration")
    curr_row = 1
    for code, label in SOUND_LABELS.items():
        sessions = groups[code]["calibration"]
        if not sessions:
            continue
        curr_row = _append_table_to_sheet(
            ws_cal, curr_row, _pool_tables(sd["sheets"][s]["table"] for sd, s in sessions),
            title=f"Task: Calibration - {label} (sessions: {len(sessions)})",
            sep_before_metric="diff_onset_maxconf_sec"
        )
        curr_row += 1
    autofit_columns(ws_cal, min_width=16, skip={"D"})

    # Vise Challenge: one sheet per category, same layout as visechallenge_<n>
    for code, label in SOUND_LABELS.items():
        sessions = groups[code]["visechallenge"]
        if not sessions:
            continue
        ws = wb_out.create_sheet(title=f"sound_vise_{SOUND_KEYS[code]}")
        ws.cell(row=1, column=1, value=f"Vise Task - {label} (sessions: {len(sessions)})").font = \
            Font(name="Calibri", size=12, bold=True, color="1F497D")
        _write_vise_sheet(ws, [sd["sheets"][s] for sd, s in sessions], start_row=3)

    # Initial vs final drift by category
    ws_drift = wb_out.create_sheet(title="sound_initial_vs_final")
    curr_row = 1
    for task, task_title, pattern in (
        ("calibration", "Calibration", "*calibration_{n}"),
        ("visechallenge", "Vise Task", "*vise_{n}"),
    ):
        for code, label in SOUND_LABELS.items():
            sessions = groups[code][task]
            if not sessions:
                continue
            store = {b: [] for b in target_bms}
            for sd, sess_key in sessions:
                an_res = results_root / sd["subj_id"] / "TASK_RECORD" / "ANALYSIS_RES"
                found = sorted(an_res.glob(pattern.format(n=_sheet_idx(sess_key)))) if an_res.is_dir() else []
                _collect_folder_drift(found[0] if found else None, target_bms, store,
                                      f"{sd['subj_id']} ({sess_key})")
            curr_row = _append_table_to_sheet(
                ws_drift, curr_row, _drift_table(store, target_bms),
                title=f"Task: {task_title} - {label} (sessions: {len(sessions)})"
            )
            curr_row += 1
    autofit_columns(ws_drift)


def build_global_report(results_root, out_file):
    """
    Generate aggregated group-level Excel report across all subjects (RESULTS/variation_summary.xlsx)
    using Method 2 (Pooled Variance: Within + Between) for continuous metrics and sample stats for counts.
    Single 'calibration' sheet aggregates only the last calibration session per subject.
    """

    recordings = sorted([
        d for d in results_root.iterdir()
        if d.is_dir() and d.name.startswith("Sub") and d.name not in IGNORE_RECORDINGS
    ])

    parsed_subjects = []
    for subj_dir in recordings:
        rep_path = subj_dir / "variations.xlsx"
        if not rep_path.is_file():
            rep_path = subj_dir / "variation_summary.xlsx"
        if not rep_path.is_file():
            rep_path = subj_dir / "report.xlsx"
        if not rep_path.is_file():
            continue
        wb = openpyxl.load_workbook(rep_path, data_only=True)
        subj_data = {
            "subj_id": subj_dir.name,
            "sheets": {},
            # Background sound of each calibration_<n> / visechallenge_<n>, read
            # from RECORDS so the per-subject workbooks need no regeneration.
            "sounds": subject_session_sounds(_find_subject_records_dir(subj_dir.name, results_root)),
        }
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            if sname == "baseline":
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
                subj_data["sheets"]["baseline"] = {"table": table_rows}

            elif sname == "cognitive_task":
                current_task = None
                task_rows = []
                for r in rows:
                    if not r[0]:
                        if current_task and task_rows:
                            subj_data["sheets"].setdefault(current_task, {})["table"] = task_rows
                            task_rows = []
                        continue
                    k = str(r[0]).strip()
                    if k in ["correct_selections_sum", "wrong_selections_sum"]:
                        k = k.replace("_sum", "")
                    if k.startswith("Task:"):
                        if current_task and task_rows:
                            subj_data["sheets"].setdefault(current_task, {})["table"] = task_rows
                            task_rows = []
                        raw_task = k.replace("Task:", "").strip().lower()
                        if "sart" in raw_task:
                            current_task = "sart"
                        elif "stroop" in raw_task:
                            current_task = "stroop"
                        elif "arith" in raw_task:
                            current_task = "arithmetic"
                        else:
                            current_task = raw_task
                        continue
                    if k in ["Metric", "N"]:
                        continue

                    clean_k = k
                    if clean_k in ["correct_responses_count", "error_responses_count", "timeout_responses_count"]:
                        clean_k = clean_k.replace("_count", "")

                    mval = pd.to_numeric(r[1], errors="coerce") if len(r) > 1 and r[1] is not None else np.nan
                    sval = pd.to_numeric(r[2], errors="coerce") if len(r) > 2 and r[2] is not None else np.nan
                    nval = pd.to_numeric(r[3], errors="coerce") if len(r) > 3 and r[3] is not None else 1
                    task_rows.append({
                        "Metric": clean_k,
                        "Mean": float(mval) if pd.notna(mval) else np.nan,
                        "Std": float(sval) if pd.notna(sval) else np.nan,
                        "N": int(nval) if pd.notna(nval) else 1,
                    })
                if current_task and task_rows:
                    subj_data["sheets"].setdefault(current_task, {})["table"] = task_rows

            elif sname in ["sart", "stroop", "arithmetic"]:
                table_rows = []
                for r in rows:
                    if not r[0] or str(r[0]).strip() in ["Metric", "N"]:
                        continue
                    mkey = str(r[0]).strip()
                    if mkey in ["correct_responses_count", "error_responses_count", "timeout_responses_count"]:
                        mkey = mkey.replace("_count", "")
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
                    if k in ["correct_selections_sum", "wrong_selections_sum"]:
                        k = k.replace("_sum", "")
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
        warning("No variations.xlsx or variation_summary.xlsx found to generate group variation summary.")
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
        autofit_columns(ws, min_width=16, skip={"D"})

    # 2. Cognitive Tasks: sart, stroop, arithmetic (in a single sheet 'cognitive_task')
    ws_cog = wb_out.create_sheet(title="cognitive_task")
    curr_row_cog = 1
    for task_name in ["sart", "stroop", "arithmetic"]:
        has_task = any(task_name in sd["sheets"] for sd in parsed_subjects)
        if not has_task:
            continue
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

        task_title = "Arithmetic" if task_name.lower() == "arithmetic" else TASK_SHORT_LABELS.get(task_name, task_name.title())
        curr_row_cog = _append_table_to_sheet(
            ws_cog, curr_row_cog, pd.DataFrame(rows_agg),
            title=f"Task: {task_title}",
            sep_before_metric="reactionTime"
        )
        curr_row_cog += 1

    autofit_columns(ws_cog)

    # 3. Calibration (Single sheet 'calibration' aggregating ONLY the last calibration per subject)
    cal_data_by_sub = {}
    for sd in parsed_subjects:
        cal_sheets = [s for s in sd["sheets"].keys() if s.startswith("calibration_")]
        if cal_sheets:
            last_cal_sheet = max(cal_sheets, key=_sheet_idx)
            cal_data_by_sub[sd["subj_id"]] = sd["sheets"][last_cal_sheet]["table"]

    if cal_data_by_sub:
        ws = wb_out.create_sheet(title="calibration")
        _append_table_to_sheet(ws, 1, _pool_tables(cal_data_by_sub.values()), sep_before_metric="diff_onset_maxconf_sec")
        autofit_columns(ws, min_width=16, skip={"D"})

    # 4. ViseChallenge conditions
    all_vise_conditions = []
    for sd in parsed_subjects:
        for s in sd["sheets"].keys():
            if s.startswith("visechallenge_") and s not in all_vise_conditions:
                all_vise_conditions.append(s)

    for cond_sheet in sorted(all_vise_conditions, key=_sheet_idx):
        ws = wb_out.create_sheet(title=cond_sheet)
        _write_vise_sheet(ws, [sd["sheets"][cond_sheet] for sd in parsed_subjects if cond_sheet in sd["sheets"]])

    # 5. Initial vs Final Drift (First 15% vs Last 15%)
    # Computed on already calculated variations for last calibration and vise challenges
    target_bms = _drift_biomarkers(results_root)
    target_tasks = [
        ("calibration", "Task: NextMind Calibration (Last)"),
        ("visechallenge_1", "Task: Vise Task 1"),
        ("visechallenge_2", "Task: Vise Task 2"),
    ]

    drift_records = {t[0]: {b: [] for b in target_bms} for t in target_tasks}

    for subj_dir in recordings:
        an_res = subj_dir / "TASK_RECORD" / "ANALYSIS_RES"
        if not an_res.is_dir():
            continue
        cals = sorted(list(an_res.glob("*calibration*")))
        v1 = list(an_res.glob("*vise_1"))
        v2 = list(an_res.glob("*vise_2"))
        subj_task_dirs = {
            "calibration": cals[-1] if cals else None,
            "visechallenge_1": v1[0] if v1 else None,
            "visechallenge_2": v2[0] if v2 else None,
        }
        for t_k, t_folder in subj_task_dirs.items():
            _collect_folder_drift(t_folder, target_bms, drift_records[t_k], f"{subj_dir.name} ({t_k})")

    ws_drift = wb_out.create_sheet(title="initial_vs_final")
    curr_row_drift = 1

    for t_k, t_title in target_tasks:
        curr_row_drift = _append_table_to_sheet(
            ws_drift, curr_row_drift, _drift_table(drift_records[t_k], target_bms),
            title=t_title
        )
        curr_row_drift += 1

    autofit_columns(ws_drift)

    # 6. Comparison by background sound (only if some session has a category)
    _build_sound_sheets(wb_out, parsed_subjects, results_root, target_bms)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb_out.save(out_file)
    print(f"\n[OK] Aggregated global report saved to: {out_file} (sheets: {wb_out.sheetnames})")


def run_variation_evaluation():
    """
    Generate per-subject multi-sheet Excel reports (RESULTS/<sub>/variations.xlsx)
    and the aggregated group-level report (RESULTS/variation_summary.xlsx) aligned with CL (tsc.stew),
    CS (stress_combined), and AT (pm.attention.scaled).
    """
    print("================================================================================")
    print("      SUBJECT AND GLOBAL REPORT GENERATION (EXCEL)")
    print("================================================================================")

    results_root = _get_recordings_root()
    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS
    ])

    if not recordings:
        warning("No valid subject recordings found.")
        return

    global_file = VALIDATION_DIR / "global.xlsx"
    if not global_file.is_file():
        info(f"{global_file} not found. Running global evaluation...")
        run_global_evaluation()

    if not global_file.is_file():
        error(f"Unable to find or generate {global_file}.")
        return

    try:
        df_closest = pd.read_excel(global_file, sheet_name="closest")
        df_wilcoxon = pd.read_excel(global_file, sheet_name="wilcoxon")

        cl_row = df_closest[df_closest["target"] == "tsc.stew"]
        cs_row = df_closest[df_closest["target"] == "stress_combined"]
        at_row = df_closest[df_closest["target"] == "pm.attention.scaled"]

        b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
        cl_b_star = str(cl_row[b_col].iloc[0]).strip() if not cl_row.empty else "ratio.tli.avg"
        cs_b_star = str(cs_row[b_col].iloc[0]).strip() if not cs_row.empty else "band.betah.avg"
        at_b_star = str(at_row[b_col].iloc[0]).strip() if not at_row.empty else "ratio.ei.avg"

        closest_biomarkers = list(dict.fromkeys([cl_b_star, cs_b_star, at_b_star]))

        target_filter = ["tsc.stew", "stress_combined", "pm.attention.scaled"]
        closest_group_biomarkers = list(dict.fromkeys(
            df_wilcoxon[
                (df_wilcoxon["target"].isin(target_filter)) &
                (df_wilcoxon["final_status"].isin(["closest group", "gruppo dei più vicini"]))
            ]["competitor"].astype(str).str.strip().tolist()
        ))

        info(f"Winning biomarkers (closest / B*): CL={cl_b_star}, CS={cs_b_star}, AT={at_b_star} -> {closest_biomarkers}")
        info(f"Closest group competitor biomarkers: {closest_group_biomarkers}")
    except Exception as exc:
        error(f"Error reading metrics from global.xlsx: {exc}")
        return

    for subj in recordings:
        rec_res_dir = results_root / subj
        rec_rec_dir = _find_subject_records_dir(subj, results_root)
        print(f"\n[INFO] Processing subject: {subj}")

        # 1. Subject variation summary report (variations.xlsx)
        wb_closest = _build_subject_workbook(subj, rec_res_dir, rec_rec_dir, closest_biomarkers)
        if wb_closest is not None:
            out_file = rec_res_dir / "variations.xlsx"
            wb_closest.save(out_file)
            print(f"  -> Saved subject variations report: {out_file} (sheets: {wb_closest.sheetnames})")

    # 2. Aggregated global variation summary report (variation_summary.xlsx)
    global_report_file = results_root / "variation_summary.xlsx"
    build_global_report(results_root, global_report_file)

    print("\n[OK] Report generation completed for all subjects and group.")

