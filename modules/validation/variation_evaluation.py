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
    is_ignored_recording,
    TASK_SHORT_LABELS,
    _get_recordings_root,
)
from .global_evaluation import run_global_evaluation
from .sound_background import SOUND_KEYS, SOUND_LABELS, subject_session_sounds
from ..logging_utils import error, info, warning
# This module skips column D and uses a minimum width of 16: both are
# parameters of the shared function.
from .xlsx_style import (
    GROUP_SIDE,
    autofit_columns,
    paint_title_band,
    variation_definition,
    write_readme_sheet,
)
from .. import CONSTANTS as cst

#: Workbook with the comparison by background sound, next to the group summary.
SOUND_SUMMARY_FILENAME = "variation_summary_sound.xlsx"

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


#: Distribution columns written after Mean | Std | N (N hidden) in every table.
STAT_COLS = ("Median", "IQR", "Min", "Max")


def _dist_stats(values):
    """Median, interquartile range, min and max of ``values`` (NaN ignored; all NaN if none)."""
    arr = np.asarray(list(values) if values is not None else [], dtype=float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return {c: np.nan for c in STAT_COLS}
    q1, q3 = np.percentile(arr, [25, 75])
    return {"Median": float(np.median(arr)), "IQR": float(q3 - q1), "Min": float(arr.min()), "Max": float(arr.max())}


def _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start=None, t_end=None, whole_windows=False,
                             samples_out=None):
    """
    Compute mean, sample standard deviation, and epoch count for requested biomarkers within an optional time window.

    By default a window belongs to the interval when it STARTS inside it. With
    ``whole_windows`` (the actions of the Vise Challenge) only the windows that
    lie entirely inside the interval are kept: a window lasts ``EPOCH_SEC``
    (4 s), so one that starts near the end of an action would carry the pause
    after it (2.2-3.6 s between two actions) and the start of the next action.
    An action shorter than one window (Explode Vise lasts about 3.4 s) keeps
    the window that starts at its onset: mostly the action, then the pause,
    never the next action.

    With ``samples_out`` (a dict), the window values of every biomarker are
    also stored there (``{biomarker: array}``, empty when there are none):
    the box plots show their distribution.
    """
    rows = []
    if df_eeg.empty or (t_start is not None and t_end is not None and (pd.isna(t_start) or pd.isna(t_end))):
        for bm in selected_biomarkers:
            rows.append({"Metric": bm, "Mean": np.nan, "Std": np.nan, "N": 0})
            if samples_out is not None:
                samples_out[bm] = np.array([])
        return pd.DataFrame(rows)

    df_sub = df_eeg
    if t_start is not None and t_end is not None and whole_windows:
        win = float(getattr(cst, "EPOCH_SEC", 4.0))
        starts = df_eeg["start_timestamp"]
        mask = (starts >= t_start) & (starts + win <= t_end + 1e-6)
        if not mask.any():
            # Shorter than one window: the first window that starts at or after the onset
            mask = (starts >= t_start) & (starts <= t_end)
            if mask.any():
                mask = starts == starts[mask].min()
        if mask.sum() > 0:
            df_sub = df_eeg[mask]
        else:
            mid = (t_start + t_end) / 2.0
            idx = (df_eeg["start_timestamp"] - mid).abs().idxmin()
            df_sub = df_eeg.loc[[idx]]
    elif t_start is not None and t_end is not None:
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
            vals = pd.Series(dtype=float)
            mean_val = np.nan
            std_val = np.nan
            n_val = 0
        if samples_out is not None:
            samples_out[bm] = vals.to_numpy(dtype=float)
        rows.append({"Metric": bm, "Mean": mean_val, "Std": std_val, "N": n_val, **_dist_stats(vals)})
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
    Append formatted table (Metric | Mean | Std, N hidden in D, then Median | IQR | Min | Max)
    to an openpyxl worksheet, returning next starting row. Applies 2 decimal places to numeric
    values and draws a horizontal separator before sep_before_metric if specified. A column
    missing from ``df_data`` (or a NaN value) is written as N/A.
    """
    stat_first = 5  # column E: Median, then IQR, Min, Max
    visible_cols = [1, 2, 3] + list(range(stat_first, stat_first + len(STAT_COLS)))

    row = start_row
    font_bold = Font(name="Calibri", size=11, bold=True)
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
        # Dark band over the three visible columns: where the table of a task
        # or of an action starts
        ws.cell(row=row, column=1, value=title)
        paint_title_band(ws, row, 1, visible_cols[-1])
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
    for k, h in enumerate(STAT_COLS):
        cell = ws.cell(row=row, column=stat_first + k, value=h)
        cell.font = font_bold
        cell.fill = fill_header
        cell.alignment = Alignment(horizontal="center")
        cell.border = border_thin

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
                    for col_idx in visible_cols:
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

            for k, col_name in enumerate(STAT_COLS):
                val = pd.to_numeric(r.get(col_name, np.nan), errors="coerce")
                cell = ws.cell(row=row, column=stat_first + k)
                cell.font = font_regular
                cell.border = border_current
                cell.alignment = Alignment(horizontal="right")
                if pd.isna(val):
                    cell.value = "N/A"
                else:
                    cell.value = round(float(val), 2)
                    cell.number_format = "0.00"

            prev_row = row
            row += 1

    ws.column_dimensions["D"].hidden = True
    return row


def _build_subject_workbook(rec, rec_results_dir, rec_records_dir, selected_biomarkers, samples=None):
    """
    Build multi-sheet openpyxl Workbook containing task-level summaries, calibration and assembly metrics.

    With ``samples`` (a dict), the values every Mean of the workbook is
    computed from are also stored there, keyed like the sheets (see
    ``collect_subject_samples``).
    """
    def _store(key):
        """The dict of the samples of a session (a throwaway one without ``samples``)."""
        return samples.setdefault(key, {}) if samples is not None else {}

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
        task_samples = _store(task_name)
        df_summary = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_start, t_end,
                                              samples_out=task_samples.setdefault("bio", {}))

        rt_mean, rt_std, rt_n = np.nan, np.nan, 0
        rts = pd.Series(dtype=float)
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

        task_samples.update({"rt": rts.to_numpy(dtype=float), "corr": corr_cnt, "err": err_cnt,
                             "timeout": to_cnt})
        extra_rows = pd.DataFrame([
            {"Metric": "reactionTime", "Mean": rt_mean, "Std": rt_std, "N": rt_n, **_dist_stats(rts)},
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

            cal_samples = _store(sheet_title)
            df_summary_glob = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_glob_start, t_glob_end,
                                                       samples_out=cal_samples.setdefault("bio", {}))

            triggered_mask = (df_blk["maxConfidence"] >= 0.999) if "maxConfidence" in df_blk.columns else pd.Series(False, index=df_blk.index)
            if triggered_mask.any() and "effectiveOnsetTime" in df_blk.columns and "maxConfidenceTime" in df_blk.columns:
                diffs = (df_blk.loc[triggered_mask, "effectiveOnsetTime"] - df_blk.loc[triggered_mask, "maxConfidenceTime"]).abs()
                diff_mean = float(diffs.mean()) if not diffs.empty else np.nan
                diff_std = float(diffs.std(ddof=1)) if len(diffs) > 1 else (0.0 if len(diffs) == 1 else np.nan)
                diff_n = len(diffs)
            else:
                diffs = pd.Series(dtype=float)
                diff_mean, diff_std, diff_n = np.nan, np.nan, 0

            triggered_count = int(triggered_mask.sum())
            cal_samples.update({"time": diffs.to_numpy(dtype=float), "succ": triggered_count})

            extra_rows = pd.DataFrame([
                {"Metric": "diff_onset_maxconf_sec", "Mean": diff_mean, "Std": diff_std, "N": diff_n,
                 **_dist_stats(diffs)},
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

            vise_samples = _store(sheet_title)
            df_summary_glob = _calc_biomarkers_summary(df_eeg, selected_biomarkers, t_glob_start, t_glob_end,
                                                       samples_out=vise_samples.setdefault("bio", {}))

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
                action_bio = {}
                df_action_eeg = _calc_biomarkers_summary(df_eeg, selected_biomarkers, onset, resp,
                                                         whole_windows=True, samples_out=action_bio)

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
                    "bio": action_bio,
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

            vise_samples.update({
                "dur": np.array(rts, dtype=float),
                "int": np.array(all_condition_deltas, dtype=float),
                "corr": total_corr,
                "wrong": total_wrong,
                "actions": {a["action_name"]: {
                    "bio": a["bio"],
                    "int": np.array([d for _, d in a["discrete_intervals"]], dtype=float),
                    "corr": a["corr_cnt"],
                    "wrong": a["wrong_cnt"],
                } for a in actions_info},
            })

            extra_cond_rows = pd.DataFrame([
                {"Metric": "correct_selections", "Mean": total_corr, "Std": np.nan, "N": 1},
                {"Metric": "correct_selections_per_action", "Mean": corr_mean, "Std": corr_std, "N": len(corr_counts),
                 **_dist_stats(corr_counts)},
                {"Metric": "wrong_selections", "Mean": total_wrong, "Std": np.nan, "N": 1},
                {"Metric": "wrong_selections_per_action", "Mean": wrong_mean, "Std": wrong_std, "N": len(wrong_counts),
                 **_dist_stats(wrong_counts)},
                {"Metric": "action_duration", "Mean": rt_mean, "Std": rt_std, "N": rt_n, **_dist_stats(rts)},
                {"Metric": "correct_selection_interval", "Mean": cond_trig_m, "Std": cond_trig_s, "N": cond_trig_n,
                 **_dist_stats(all_condition_deltas)},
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
                    {"Metric": "correct_selection_interval", "Mean": act["trig_m"], "Std": act["trig_s"], "N": act["trig_n"],
                     **_dist_stats(d for _, d in act["discrete_intervals"])},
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


def collect_subject_samples(rec_results_dir, rec_records_dir, selected_biomarkers):
    """The values behind every Mean of the subject's ``variations.xlsx``.

    Same windows and trials as ``_build_subject_workbook`` (it is the same
    code, run without saving the workbook), for the box plots of one subject.

    Returns:
        dict: keyed like the sheets. ``sart`` / ``stroop`` / ``arithmetic``:
        ``bio`` (``{biomarker: window values}``), ``rt`` (reaction time of
        every answer) and the ``corr`` / ``err`` / ``timeout`` counts.
        ``calibration_<n>``: ``bio``, ``time`` (onset to max confidence of
        every successful trial) and the ``succ`` count. ``visechallenge_<n>``:
        ``bio``, ``dur`` (every action), ``int`` (every interval between
        correct selections), the ``corr`` / ``wrong`` totals and ``actions``
        (``{action: {"bio", "int", "corr", "wrong"}}``). Empty if the subject
        has no analysis folder.
    """
    rec_results_dir = Path(rec_results_dir)
    samples = {}
    _build_subject_workbook(rec_results_dir.name, rec_results_dir, rec_records_dir,
                            selected_biomarkers, samples=samples)
    return samples


def _sheet_idx(sheet_name):
    """Sort key: the trailing number of a ``calibration_<n>`` / ``visechallenge_<n>`` sheet."""
    m = re.search(r"_(\d+)$", sheet_name)
    return int(m.group(1)) if m else 1


def _pool_tables(tables):
    """Pool several Metric/Mean/Std/N tables (one per session) into one DataFrame.

    Metrics keep their first-seen order; every metric is pooled with
    :func:`_calc_pooled_stats` over the tables that contain it. Median, IQR,
    Min and Max describe the session medians (one per table), the values of
    the group box plots.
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
        # N: sessions that have a value for the metric
        n_sessions = sum(1 for mean, _, _ in sub_stats if pd.notna(mean))
        medians = [x.get("Median", np.nan) for tbl in tables for x in tbl if x["Metric"] == m]
        rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled, "N": n_sessions, **_dist_stats(medians)})
    return pd.DataFrame(rows_agg)


def _group_header(label, sessions):
    """Header of a column group: ``label (sessions: n, subjects: k)``.

    ``sessions`` holds ``(subject_data, sheet_name)`` pairs.
    """
    n_subj = len({sd["subj_id"] for sd, _ in sessions})
    return f"{label} (sessions: {len(sessions)}, subjects: {n_subj})"


#: Columns of each group of the calibration, Vise and sound sheets.
WIDE_COLS = ("Mean", "Std", "N") + STAT_COLS


def _append_wide_table(ws, start_row, groups, title=None, sep_before_metric=None, sub_cols=WIDE_COLS):
    """Write tables side by side: one ``sub_cols`` column group (default ``WIDE_COLS``) per table.

    Layout: optional ``title`` row, a header row (``Metric`` and the group
    labels, each merged over its three columns), a sub-header row
    (``Mean``, ``Std``, ``N``) and one row per metric (union of the tables,
    first-seen order). A group whose table is None or lacks a metric gets
    ``N/A`` and N = 0.

    The groups are told apart by a black medium line on the left of each one
    and on the right of the last one, from the header down to the last
    metric. The title is a dark band as wide as the table.

    Args:
        ws: the destination worksheet.
        start_row: first row to write on.
        groups: ``(label, DataFrame | None)`` pairs; the DataFrames have the
            ``Metric``, ``Mean``, ``Std`` and ``N`` columns of ``_pool_tables``.
        title: section title (``Global``, ``Action: ...``) or None.
        sep_before_metric: metric name(s) above which a black line is drawn.
        sub_cols: the columns of each group, read from the DataFrames. ``N`` is
            written as an integer (0 when missing), ``p`` with three decimals,
            the others with two.

    Returns:
        int: the first row after the table.
    """
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_regular = Font(name="Calibri", size=11)
    fill_header = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    grey = Side(style="thin", color="D9D9D9")
    black = Side(style="thin", color="000000")
    seps = {sep_before_metric} if isinstance(sep_before_metric, str) else set(sep_before_metric or [])
    width = len(sub_cols)
    n_cols = 1 + width * len(groups)

    def _sides(col):
        """Left and right side of a cell: a medium line opens each group and closes the table."""
        left = GROUP_SIDE if col > 1 and (col - 2) % width == 0 else grey
        right = GROUP_SIDE if col == n_cols and col > 1 else grey
        return left, right

    row = start_row
    if title:
        ws.cell(row=row, column=1, value=title)
        paint_title_band(ws, row, 1, n_cols)
        row += 1

    # Header rows
    for col in range(1, n_cols + 1):
        left, right = _sides(col)
        for r in (row, row + 1):
            cell = ws.cell(row=r, column=col)
            cell.font = font_bold
            cell.fill = fill_header
            cell.border = Border(left=left, right=right, top=grey, bottom=grey)
            cell.alignment = Alignment(horizontal="center" if col > 1 else "left", vertical="center")
    ws.cell(row=row, column=1, value="Metric")
    for g_idx, (label, _) in enumerate(groups):
        c0 = 2 + width * g_idx
        label_cell = ws.cell(row=row, column=c0, value=label)
        # A merged range takes its outline from its first cell: the label of
        # the last group must carry the closing line too.
        if c0 + width - 1 == n_cols:
            label_cell.border = Border(left=GROUP_SIDE, right=GROUP_SIDE, top=grey, bottom=grey)
        ws.merge_cells(start_row=row, start_column=c0, end_row=row, end_column=c0 + width - 1)
        for k, h in enumerate(sub_cols):
            ws.cell(row=row + 1, column=c0 + k, value=h)
    row += 2

    metrics = []
    lookup = []
    for _, df in groups:
        rows = {} if df is None or df.empty else {str(r["Metric"]): r for _, r in df.iterrows()}
        lookup.append(rows)
        for m in rows:
            if m not in metrics:
                metrics.append(m)

    count_suffixes = ("_count", "_sum", "_responses", "_selections")
    for i, metric in enumerate(metrics):
        top = black if (metric in seps and i > 0) else grey
        c = ws.cell(row=row, column=1, value=metric)
        c.font, c.border = font_regular, Border(left=grey, right=grey, top=top, bottom=grey)
        for g_idx, rows in enumerate(lookup):
            c0 = 2 + width * g_idx
            r = rows.get(metric)
            for k, col_name in enumerate(sub_cols):
                val = r.get(col_name, np.nan) if r is not None else np.nan
                cell = ws.cell(row=row, column=c0 + k)
                left, right = _sides(c0 + k)
                cell.font = font_regular
                cell.border = Border(left=left, right=right, top=top, bottom=grey)
                cell.alignment = Alignment(horizontal="right")
                if col_name == "N":
                    cell.value = int(val) if pd.notna(val) else 0
                elif pd.isna(val):
                    cell.value = "N/A"
                elif col_name == "p":
                    cell.value, cell.number_format = round(float(val), 3), "0.000"
                elif col_name == "Mean" and float(val).is_integer() and metric.endswith(count_suffixes):
                    cell.value, cell.number_format = int(val), "0"
                else:
                    cell.value, cell.number_format = round(float(val), 2), "0.00"
        row += 1
    return row


def _wide_vise_sheet(ws, groups):
    """Vise Challenge sessions side by side: a ``Global`` section and one per action.

    Args:
        ws: the destination worksheet.
        groups: ``(label, entries)`` pairs, ``entries`` the parsed
            ``visechallenge_<n>`` sheets (``global_table`` and ``actions``).
    """
    curr_row = _append_wide_table(
        ws, 1, [(label, _pool_tables(e["global_table"] for e in entries) if entries else None)
                for label, entries in groups],
        title="Global", sep_before_metric=["correct_selections", "action_duration"],
    )
    curr_row += 2

    actions_order = []
    for _, entries in groups:
        for e in entries:
            for aname in e["actions"]:
                if aname not in actions_order:
                    actions_order.append(aname)
    for aname in actions_order:
        tables = []
        for label, entries in groups:
            with_action = [e["actions"][aname] for e in entries if aname in e["actions"]]
            tables.append((label, _pool_tables(with_action) if with_action else None))
        curr_row = _append_wide_table(
            ws, curr_row, tables, title=f"Action: {aname}",
            sep_before_metric=["correct_selections", "correct_selection_interval"],
        )
        curr_row += 1
    _fit_wide_columns(ws, [label for label, _ in groups])


def _fit_wide_columns(ws, labels, width=len(WIDE_COLS)):
    """Column widths of a side-by-side sheet.

    Column A fits the metric names; the ``width`` columns of a group share
    the width of its merged label, with room for a two-decimal value.
    """
    from openpyxl.utils import get_column_letter
    names = [str(c.value) for c in ws["A"] if c.value is not None]
    ws.column_dimensions["A"].width = max([len(n) for n in names] + [14]) + 3
    for g_idx, label in enumerate(labels):
        col_w = max(10, -(-len(label) // width) + 2)
        for k in range(width):
            ws.column_dimensions[get_column_letter(2 + width * g_idx + k)].width = col_w


def _session_means(sheet):
    """``{metric: session mean}`` of a parsed calibration / Vise sheet (Vise: the Global table)."""
    table = sheet.get("table", sheet.get("global_table", []))
    return {r["Metric"]: r["Mean"] for r in table if pd.notna(r["Mean"])}


def transition_changes(parsed_subjects):
    """Change of every metric between consecutive NextMind sessions, per subject.

    The pairs are those of ``_build_transitions_sheet``; the change is the
    next session mean minus the previous one, for every metric both sessions
    have.

    Returns:
        dict: ``{transition label: {metric: [change of every subject]}}``.
    """
    changes = {}  # label -> {metric: [change per subject]}
    for sd in parsed_subjects:
        cals = sorted((k for k in sd["sheets"] if k.startswith("calibration_")), key=_sheet_idx)
        vises = sorted((k for k in sd["sheets"] if k.startswith("visechallenge_")), key=_sheet_idx)
        pairs = [(f"Calibration {_sheet_idx(a)} → Calibration {_sheet_idx(b)}", a, b)
                 for a, b in zip(cals, cals[1:])]
        if cals and vises:
            pairs.append((f"Last calibration → Vise Task {_sheet_idx(vises[0])}", cals[-1], vises[0]))
        pairs += [(f"Vise Task {_sheet_idx(a)} → Vise Task {_sheet_idx(b)}", a, b)
                  for a, b in zip(vises, vises[1:])]
        for label, prev, nxt in pairs:
            m_prev, m_next = _session_means(sd["sheets"][prev]), _session_means(sd["sheets"][nxt])
            store = changes.setdefault(label, {})
            for metric, v_prev in m_prev.items():
                if metric in m_next:
                    store.setdefault(metric, []).append(float(m_next[metric]) - float(v_prev))

    return changes


def _build_transitions_sheet(wb_out, parsed_subjects):
    """Change of every metric from one NextMind session to the next one.

    The sessions of a subject run in this order (checked on the interval
    markers of every recording): ``calibration_1`` ... ``calibration_n``,
    ``visechallenge_1``, ``visechallenge_2``. The transitions are
    ``Calibration i -> Calibration i+1``, ``Last calibration -> Vise Task 1``
    (whatever the number of calibrations) and ``Vise Task i -> Vise Task i+1``.

    For each subject and transition the change is the next session mean minus
    the previous session mean, for every metric the two sessions share (the
    biomarkers always; the calibration or Vise metrics only between sessions
    of the same task). Columns per transition: mean and sample std of the
    changes over the subjects, N subjects, and the p-value of the two-sided
    Wilcoxon signed-rank test of the changes against 0 (N/A below 2 subjects;
    not corrected for multiple comparisons).

    The sheet holds three tables, one under the other, each with the metrics
    its sessions really share: ``Calibration → Calibration`` (biomarkers and
    calibration metrics), ``Last calibration → Vise Task`` (biomarkers only)
    and ``Vise Task → Vise Task`` (biomarkers and Vise metrics). A metric whose
    change is 0 for every subject of a table (``correct_selections``: the task
    ends only when every selection is done) is left out of it.

    Sheet: ``nextmind_transitions``.
    """
    from scipy.stats import wilcoxon

    changes = transition_changes(parsed_subjects)
    if not changes:
        return

    def _rank(label):
        """Calibration -> calibration first, then last calibration -> Vise, then Vise -> Vise."""
        kind = 0 if label.startswith("Calibration") else 1 if label.startswith("Last") else 2
        return kind, [int(x) for x in re.findall(r"\d+", label)]

    section_titles = ("Calibration → Calibration", "Last calibration → Vise Task",
                      "Vise Task → Vise Task")
    sections = {}  # title -> [(group label, DataFrame)]
    for label in sorted(changes, key=_rank):
        section = sections.setdefault(section_titles[_rank(label)[0]], [])
        # Constant by design: no subject changes in any transition of the table
        constant = {
            metric for metric in changes[label]
            if all(not np.any(np.asarray(changes[other].get(metric, [0.0]), dtype=float) != 0)
                   for other in changes if _rank(other)[0] == _rank(label)[0])
        }
        rows = []
        n_subj = 0
        for metric, deltas in changes[label].items():
            if metric in constant:
                continue
            d = np.asarray(deltas, dtype=float)
            p = np.nan
            if len(d) >= 2 and np.any(d != 0):
                try:
                    p = float(wilcoxon(d).pvalue)
                except ValueError as e:
                    warning(f"Wilcoxon not computable for {metric} ({label}): {e}")
            rows.append({
                "Metric": metric,
                "Mean": float(np.mean(d)),
                "Std": float(np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                "N": len(d),
                "p": p,
            })
            n_subj = max(n_subj, len(d))
        section.append((f"{label} (subjects: {n_subj})", pd.DataFrame(rows)))

    ws = wb_out.create_sheet(title="nextmind_transitions")
    sub_cols = ("Mean", "Std", "N", "p")
    row = 1
    for title in section_titles:
        if title not in sections:
            continue
        row = _append_wide_table(
            ws, row, sections[title], title=title,
            sep_before_metric=["diff_onset_maxconf_sec", "wrong_selections"],
            sub_cols=sub_cols) + 1
    # Width of the n-th group of columns: its longest label among the tables
    n_groups = max(len(groups) for groups in sections.values())
    labels = [max((groups[i][0] for groups in sections.values() if i < len(groups)), key=len)
              for i in range(n_groups)]
    _fit_wide_columns(ws, labels, width=len(sub_cols))


def _build_sound_workbook(parsed_subjects, out_file):
    """Write the comparison of calibrations and Vise sessions by background sound.

    It is a workbook of its own (``variation_summary_sound.xlsx``): the sound
    is a side question, and its tables repeat the layout of ``calibration``
    and ``visechallenge`` with other column groups.

    The category of every session comes from ``subj_data["sounds"]`` (read
    from the ``marker_value`` column of the RECORDS interval markers).
    As in the ``calibration`` sheet, every session counts as one entry, here
    of its sound category; the subjects of IGNORE_RECORDINGS are left out.
    Nothing is written if no category is defined.

    Sheets: ``calibration_sound`` and ``vise_sound`` (one Mean | Std | N
    column group per sound, side by side, the header with the number of
    sessions and subjects), then ``readme``.

    Returns:
        Path | None: the workbook, or None when no sound is defined.
    """
    groups = {code: {"calibration": [], "visechallenge": []} for code in SOUND_LABELS}
    for sd in parsed_subjects:
        if sd.get("ignored"):  # IGNORE_RECORDINGS subjects stay out of the sound comparison
            continue
        for sess_key, code in sorted(sd.get("sounds", {}).items()):
            if sess_key not in sd["sheets"]:
                continue
            task = "calibration" if sess_key.startswith("calibration_") else "visechallenge"
            groups[code][task].append((sd, sess_key))

    if not any(g["calibration"] or g["visechallenge"] for g in groups.values()):
        info("No background sound defined in the interval markers: sound comparison skipped.")
        return None

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # Calibration: one column group per sound
    ws_cal = wb.create_sheet(title="calibration_sound")
    cal_groups = []
    for code, label in SOUND_LABELS.items():
        sessions = groups[code]["calibration"]
        table = _pool_tables(sd["sheets"][s]["table"] for sd, s in sessions) if sessions else None
        cal_groups.append((_group_header(label, sessions), table))
    _append_wide_table(ws_cal, 1, cal_groups, sep_before_metric="diff_onset_maxconf_sec")
    _fit_wide_columns(ws_cal, [label for label, _ in cal_groups])

    # Vise Challenge: same, with the Global and per-action sections
    _wide_vise_sheet(wb.create_sheet(title="vise_sound"), [
        (_group_header(label, groups[code]["visechallenge"]),
         [sd["sheets"][s] for sd, s in groups[code]["visechallenge"]])
        for code, label in SOUND_LABELS.items()
    ])

    ignored = ", ".join(getattr(cst, "IGNORE_RECORDINGS", []) or []) or "none"
    write_readme_sheet(wb, f"{SOUND_SUMMARY_FILENAME}: how to read this file", [
        ("General", [
            ("What this file is",
             "The calibrations and the assembly sessions of the whole group, split by the "
             "background sound that was playing: no sound, ambient music, office noise. "
             "The same tables without the split are in variation_summary.xlsx, whose "
             "'readme' sheet explains every metric, Mean, Std and N."),
            ("Where the sound comes from",
             "The 'marker_value' column of the interval markers in RECORDS (1 = no sound, "
             "2 = ambient, 3 = office), set with RECORDS/set_sound_background.py. A session "
             "without a sound code is left out."),
            ("Subjects left out",
             f"The subjects of IGNORE_RECORDINGS (now: {ignored}) are not in this file."),
            ("Sound and session order",
             "In this protocol the sound follows the order of the sessions (ambient in the "
             "first assembly, office in the second). A difference between two sounds is "
             "also a difference between the first and the second attempt: the two effects "
             "cannot be told apart."),
        ]),
        ("Sheets", [
            ("calibration_sound",
             "The rows of 'calibration', one group of columns per sound."),
            ("vise_sound",
             "The tables of 'visechallenge' ('Global', then one per action), one group of "
             "columns per sound."),
        ]),
    ])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_file)
    return out_file


def _summary_readme_sections(sheet_names):
    """Text of the ``readme`` sheet of ``variation_summary.xlsx``.

    Args:
        sheet_names: the sheets written in the workbook; only these are
            described.

    Returns:
        list: ``(heading, [(item, explanation), ...])`` for
        :func:`write_readme_sheet`.
    """
    ignored = ", ".join(getattr(cst, "IGNORE_RECORDINGS", []) or []) or "none"
    start = [
        ("What this file is",
         "The summary of the whole GROUP. No single subject appears here: every "
         "number puts together the variations.xlsx files of the subjects. The "
         "values of each subject are in subject_summary.xlsx."),
        ("Cognitive tests (Stroop, SART, Arithmetic)", "Sheet 'cognitive_task': one table per test."),
        ("NextMind calibration", "Sheet 'calibration': all the calibrations, then the 1st, the 2nd ..."),
        ("NextMind assembly (Vise Challenge)",
         "Sheet 'visechallenge': the 'Global' table is the whole session; the tables "
         "below it are the four actions of the assembly."),
        ("Does a value change from one session to the next?", "Sheet 'nextmind_transitions'."),
        ("Does a value rise or fall DURING a task?", "Not here: see trends.xlsx."),
        ("Background sound", "A file of its own: variation_summary_sound.xlsx."),
    ]
    general = [
        ("First three rows of every table",
         "The three EEG biomarkers chosen by the validation (validation/global.xlsx, "
         "sheet 'closest'). With the default choice: ratio.tli.avg = cognitive load "
         "(CL), band.betah.avg = cognitive stress (CS), ratio.ei.avg = attention (AT)."),
        ("Value of a biomarker", variation_definition()),
        ("Mean (biomarkers and times)",
         "Mean over all the EEG windows (or all the trials) of all the sessions of "
         "the group. A session with more windows weighs more."),
        ("Std (biomarkers and times)",
         "Pooled standard deviation: how much the single windows are spread around "
         "the group mean. It adds two parts, the spread inside each session and the "
         "spread between the sessions (law of total variance). It is NOT the "
         "standard deviation of the subject means, so it is much larger than that."),
        ("Mean and Std (counts)",
         "For the metrics that are one number per session (responses, selections, "
         "successes, interval_01 ...): plain mean and sample standard deviation "
         "over the sessions."),
        ("Median, IQR, Min, Max",
         "The distribution of the session medians in the column: every session gives "
         "one value, the median of its EEG windows (or of its trials) in the subject's "
         "variations.xlsx; Median is their median, IQR the third minus the first "
         "quartile, Min and Max the lowest and highest. These are the values the "
         "group box plots are drawn from (where the box plots leave out the "
         "IGNORE_RECORDINGS subjects, the columns that keep them can differ a little). "
         "N/A for the metrics that are one number per session (counts)."),
        ("N",
         "In 'calibration' and 'visechallenge': the number of SESSIONS that have a "
         "value for that metric. It is not a number of EEG windows. In "
         "'nextmind_transitions' it is the number of subjects. Empty in "
         "'cognitive_task'."),
        ("Group label",
         "'Vise Task 1 (sessions: 18, subjects: 18)' means: 18 sessions, done by 18 "
         "different subjects, are pooled in the three columns below."),
        ("Subjects left out of some groups",
         f"The subjects of IGNORE_RECORDINGS (now: {ignored}) are left out of the "
         f"single-session groups ('Calibration <n>', 'Vise Task <n>'). They count in "
         f"'cognitive_task', 'CalibrationMean', 'ViseChallengeMean' and "
         f"'nextmind_transitions'. So "
         f"'ViseChallengeMean' is not the average of 'Vise Task 1' and 'Vise Task 2': "
         f"it holds more sessions."),
        ("Lines and bands",
         "A dark band opens the table of a task, of an action or of a kind of "
         "transition. A black vertical line separates two groups of columns. A thin "
         "black horizontal line separates the biomarkers from the behavioural rows."),
        ("N/A", "The value cannot be computed: no session has that metric."),
    ]
    sheets = {
        "cognitive_task":
            "One table per test (SART, Stroop, Arithmetic). reactionTime: seconds, "
            "answered trials only (timeouts excluded). correct_responses, "
            "error_responses (a wrong answer was given), timeout_responses (no answer "
            "in time): number of trials per subject.",
        "calibration":
            "NextMind calibration. 'CalibrationMean' pools every calibration session "
            "of every subject; 'Calibration <n>' only the n-th session of the "
            "subjects that have one. diff_onset_maxconf_sec: seconds from the start "
            "of a trial to the moment its highest confidence is reached, successful "
            "trials only. maxConfidence_success_count: successful trials of the "
            "session (maxConfidence >= 0.999), out of the trials of the session.",
        "visechallenge":
            "NextMind assembly (Vise Challenge). 'ViseChallengeMean' pools every "
            "session; 'Vise Task <n>' only the n-th. The 'Global' table is the whole "
            "session, then one table per action. correct_selections / "
            "wrong_selections: selections in the session. ..._per_action: the same, "
            "per action. action_duration: seconds from the start to the end of an "
            "action. correct_selection_interval: seconds between two correct "
            "selections in a row (the first one from the start of the action). "
            "interval_01, interval_12 ...: the single intervals, start -> 1st "
            "selection, 1st -> 2nd, and so on.",
        "nextmind_transitions":
            "How each metric changes from one NextMind session to the next. For each "
            "subject: mean of the next session minus mean of the previous one. Mean "
            "and Std: over the subjects (sample standard deviation). N: subjects that "
            "have both sessions. p: two-sided Wilcoxon signed-rank test of the "
            "changes against 0, NOT corrected for multiple comparisons; N/A with "
            "fewer than 2 subjects. Three tables: calibration -> calibration, last "
            "calibration -> first Vise, Vise -> Vise; each has only the metrics its "
            "sessions share. A metric that never changes is left out.",
    }
    return [
        ("Start here: which sheet answers which question", start),
        ("How the numbers are computed", general),
        ("Sheets", [(name, text) for name, text in sheets.items() if name in sheet_names]),
    ]


def _row_median(r):
    """Median column (E) of a table row of a subject workbook, NaN if missing."""
    val = pd.to_numeric(r[4], errors="coerce") if len(r) > 4 and r[4] is not None else np.nan
    return float(val) if pd.notna(val) else np.nan


def parse_subject_reports(results_root, recordings=None, apply_ignore=True):
    """Read the ``variations.xlsx`` of every subject, as ``build_global_report`` does.

    Args:
        results_root: the ``RESULTS`` folder.
        recordings: subject folders; default every ``Sub*`` folder of ``results_root``.
        apply_ignore: mark the IGNORE_RECORDINGS subjects as ``ignored``.

    Returns:
        list[dict]: one dict per subject with a workbook: ``subj_id``,
        ``ignored``, ``sounds`` (``{session sheet: sound code}``) and
        ``sheets``. ``sheets`` maps ``sart`` / ``stroop`` / ``arithmetic`` /
        ``baseline`` / ``calibration_<n>`` to ``{"table": rows}`` and
        ``visechallenge_<n>`` to ``{"global_table": rows, "actions": {action:
        rows}}``, every row a ``{"Metric", "Mean", "Std", "N", "Median"}`` dict.
    """
    results_root = Path(results_root)
    if recordings is None:
        recordings = sorted([
            d for d in results_root.iterdir()
            if d.is_dir() and d.name.startswith("Sub")
        ])
    recordings = [Path(d) for d in recordings]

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
            # IGNORE_RECORDINGS subjects stay out of the per-session groups only
            "ignored": apply_ignore and is_ignored_recording(subj_dir.name),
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
                        "Median": _row_median(r),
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
                        "Median": _row_median(r),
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
                        "Median": _row_median(r),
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
                        "Median": _row_median(r),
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
                        "Median": _row_median(r),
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

    return parsed_subjects


def build_global_report(results_root, out_file, recordings=None, apply_ignore=True, with_sound=True):
    """
    Generate aggregated group-level Excel report across all subjects (RESULTS/variation_summary.xlsx)
    using Method 2 (Pooled Variance: Within + Between) for continuous metrics and sample stats for counts.

    Sheets, in order:

    - 'cognitive_task': one table per cognitive test.
    - 'calibration' and 'visechallenge': tables side by side, one Mean | Std |
      N column group each ('CalibrationMean' / 'ViseChallengeMean' with all
      the sessions, then the n-th session).
    - 'nextmind_transitions': change between consecutive NextMind sessions
      (see ``_build_transitions_sheet``).
    - 'readme', the last sheet: which sheet answers which question, and how
      every number is computed (see ``_summary_readme_sections``).

    The comparison by background sound goes to a second workbook next to this
    one, ``variation_summary_sound.xlsx`` (see ``_build_sound_workbook``).

    The subjects of IGNORE_RECORDINGS are left out of the per-session groups
    ('Calibration <n>', 'Vise Task <n>') and of the sound workbook; they do
    count in the cognitive tasks,
    'CalibrationMean', 'ViseChallengeMean' and the transitions.

    Args:
        results_root: the ``RESULTS`` folder.
        out_file: the workbook to write.
        recordings: subject folders to put together; default every ``Sub*``
            folder of ``results_root``. The single-subject plots (Option 10)
            pass one folder, so the "group" is that subject alone.
        apply_ignore: leave the IGNORE_RECORDINGS subjects out of the
            per-session groups, as described above. False for one subject.
        with_sound: also write the background-sound workbook.
    """

    parsed_subjects = parse_subject_reports(results_root, recordings, apply_ignore)

    if not parsed_subjects:
        warning("No variations.xlsx or variation_summary.xlsx found to generate group variation summary.")
        return

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)

    # 1. Baseline: not written. Its values are close to 0 by construction (the
    # variations are measured against the baseline itself) and carry no
    # information at group level. It stays in the per-subject variations.xlsx.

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
            medians = [x.get("Median", np.nan) for sd in parsed_subjects if task_name in sd["sheets"]
                       for x in sd["sheets"][task_name]["table"] if x["Metric"] == m]
            rows_agg.append({"Metric": m, "Mean": m_pooled, "Std": s_pooled, **_dist_stats(medians)})

        task_title = "Arithmetic" if task_name.lower() == "arithmetic" else TASK_SHORT_LABELS.get(task_name, task_name.title())
        curr_row_cog = _append_table_to_sheet(
            ws_cog, curr_row_cog, pd.DataFrame(rows_agg),
            title=f"Task: {task_title}",
            sep_before_metric="reactionTime"
        )
        curr_row_cog += 1

    autofit_columns(ws_cog)

    # 3. Calibration: one sheet, column groups side by side: every calibration
    # session of every subject pooled (one entry per session), then the n-th
    # session of the subjects that have one (IGNORE_RECORDINGS subjects excluded).
    cal_sessions = [
        (sd, s)
        for sd in parsed_subjects
        for s in sorted((k for k in sd["sheets"] if k.startswith("calibration_")), key=_sheet_idx)
    ]
    if cal_sessions:
        cal_groups = [(_group_header("CalibrationMean", cal_sessions),
                       _pool_tables(sd["sheets"][s]["table"] for sd, s in cal_sessions))]
        for cal_sheet in sorted({s for _, s in cal_sessions}, key=_sheet_idx):
            sessions = [(sd, s) for sd, s in cal_sessions if s == cal_sheet and not sd["ignored"]]
            cal_groups.append((_group_header(f"Calibration {_sheet_idx(cal_sheet)}", sessions),
                               _pool_tables(sd["sheets"][s]["table"] for sd, s in sessions)))
        ws = wb_out.create_sheet(title="calibration")
        _append_wide_table(ws, 1, cal_groups, sep_before_metric="diff_onset_maxconf_sec")
        _fit_wide_columns(ws, [label for label, _ in cal_groups])

    # 4. Vise Challenge: one sheet, every Vise session of every subject pooled
    # ("ViseChallengeMean"), then one column group per condition (visechallenge_<n>,
    # IGNORE_RECORDINGS subjects excluded)
    vise_sessions = [
        (sd, s)
        for sd in parsed_subjects
        for s in sorted((k for k in sd["sheets"] if k.startswith("visechallenge_")), key=_sheet_idx)
    ]
    if vise_sessions:
        vise_groups = [(_group_header("ViseChallengeMean", vise_sessions),
                        [sd["sheets"][s] for sd, s in vise_sessions])]
        for cond_sheet in sorted({s for _, s in vise_sessions}, key=_sheet_idx):
            sessions = [(sd, s) for sd, s in vise_sessions if s == cond_sheet and not sd["ignored"]]
            vise_groups.append((_group_header(f"Vise Task {_sheet_idx(cond_sheet)}", sessions),
                                [sd["sheets"][s] for sd, s in sessions]))
        _wide_vise_sheet(wb_out.create_sheet(title="visechallenge"), vise_groups)

    # 5. Change between consecutive NextMind sessions (calibration_1 -> ... -> visechallenge_2)
    _build_transitions_sheet(wb_out, parsed_subjects)

    # 6. Explanatory sheet, last in the workbook
    write_readme_sheet(
        wb_out, "variation_summary.xlsx: how to read this file",
        _summary_readme_sections(wb_out.sheetnames))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb_out.save(out_file)
    print(f"\n[OK] Aggregated global report saved to: {out_file} (sheets: {wb_out.sheetnames})")

    # 8. Comparison by background sound, in a workbook of its own (only if
    # some session has a category)
    sound_file = (_build_sound_workbook(parsed_subjects, out_file.with_name(SOUND_SUMMARY_FILENAME))
                  if with_sound else None)
    if sound_file is not None:
        print(f"[OK] Background sound comparison saved to: {sound_file}")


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
        if os.path.isdir(results_root / d) and d.startswith("Sub")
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

