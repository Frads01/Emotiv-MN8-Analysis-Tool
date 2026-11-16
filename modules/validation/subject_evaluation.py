"""
subject_evaluation.py
=====================
Single-subject statistical evaluation and consistency calculation across biomarker
candidates and targets (Option 2). Generates RESULTS/validation/per_subject.xlsx.
"""

import os
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import openpyxl
from openpyxl.styles import PatternFill, Font, Side

from .utils import (
    VALIDATION_DIR,
    EVALUATION_MODE,
    TARGET_CANDIDATES,
    _get_recordings_root,
    _find_column,
    _merge_norm_dataframes,
    _calc_cosine,
    _calc_spearman,
    _calc_euclidean,
    _calc_dtw,
    _autofit_columns,
)
from ..logging_utils import error, warning
from .xlsx_style import apply_border

def _build_subject_legend_dataframe():
    """
    Generate explanation table for per_subject.xlsx legend sheet.
    """
    data = [
        {"section": "summary_stats", "item": "metric pairs", "how to read": "For each metric (cosine, spearman, euclidean, dtw): inter-subject mean, sample std, rank of means (1 = best mean), and mean of intra-subject ranks."},
        {"section": "per subject", "item": "pairs [METRIC, rank_METRIC]", "how to read": "For each subject, each metric is accompanied by its intra-target rank (1 = best for the subject). Primary metric is cosine (validation criterion)."},
        {"section": "general", "item": "vertical lines", "how to read": "Each metric group is visually separated by a thicker vertical border."},
        {"section": "general", "item": "caution", "how to read": "Exploratory analysis aimed at identifying temporal coherence between biomarkers and target constructs."},
    ]
    return pd.DataFrame(data)



# =============================================================================
# SINGLE-SUBJECT EVALUATION (OPTION 2)
# =============================================================================

def _evaluate_single_full_record_dir(full_record_dir: Path, subj_id: str):
    """Evaluate the agreement between EEG metrics and targets for one FULL_RECORD folder.

    Merges the cognitive load, attention and stress files (normalized if
    available) with the variations, then compares every candidate EEG
    metric with its targets (Emotiv PM and TSception predictions).

    Returns:
        The evaluation rows of the subject, or None if a metric file is missing.
    """
    cl_files = glob.glob(str(full_record_dir / "1_cognitive_load" / f"*{subj_id}*.csv"))
    cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)

    att_files = glob.glob(str(full_record_dir / "2_attention" / f"*{subj_id}*.csv"))
    att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

    str_files = glob.glob(str(full_record_dir / "3_stress" / f"*{subj_id}*.csv"))
    str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)

    if not (cl_file and att_file and str_file):
        return None

    df_cl = pd.read_csv(cl_file)
    df_att = pd.read_csv(att_file)
    df_str = pd.read_csv(str_file)
    frames_to_merge = [df_cl, df_att, df_str]

    var_files = glob.glob(str(full_record_dir / "variations" / f"*{subj_id}*.csv"))
    if not var_files:
        var_files = glob.glob(str(full_record_dir / "variations" / "*variations*.csv"))
    var_file = next((f for f in var_files if "stats" not in Path(f).name.lower()), None)
    if var_file:
        frames_to_merge.append(pd.read_csv(var_file))

    df_merged = _merge_norm_dataframes(frames_to_merge)

    stew_col = _find_column(df_cl, 'tsc.stew.scaled')
    if not stew_col:
        raise ValueError(f"Column 'tsc.stew.scaled' not found in _evaluate_single_full_record_dir ({cl_file}).")

    msd_col = _find_column(df_merged, 'tsc.msd.scaled')
    if not msd_col:
        raise ValueError(f"Column 'tsc.msd.scaled' not found in _evaluate_single_full_record_dir ({str_file}).")

    pm_stress_col = _find_column(df_merged, 'pm.stress.scaled')
    if not pm_stress_col:
        raise ValueError(f"Column 'pm.stress.scaled' not found in _evaluate_single_full_record_dir ({str_file}).")

    pm_att_col = _find_column(df_merged, 'pm.attention.scaled')
    if not pm_att_col:
        raise ValueError(f"Column 'pm.attention.scaled' not found in _evaluate_single_full_record_dir ({att_file}).")

    stew_pred = pd.to_numeric(df_cl[stew_col], errors='coerce')
    msd_pred = pd.to_numeric(df_merged[msd_col], errors='coerce')
    df_aligned_stew = df_cl
    df_aligned_msd = df_merged

    pm_stress_series = df_merged[pm_stress_col]
    pm_att_series = df_merged[pm_att_col]

    # 1. tsc.stew
    cands_stew = ["band.theta.avg", "ratio.tli.avg"]
    rows_stew = []
    for cand in cands_stew:
        col = _find_column(df_aligned_stew, cand)
        cseries = df_aligned_stew[col] if col else pd.Series(np.nan, index=df_aligned_stew.index)
        rows_stew.append({
            "target": "tsc.stew", "candidate": cand,
            "cosine": _calc_cosine(cseries, stew_pred),
            "spearman_rho": _calc_spearman(cseries, stew_pred),
            "euclidean_distance": _calc_euclidean(cseries, stew_pred),
            "dtw_distance": _calc_dtw(cseries, stew_pred),
        })

    # 2. pm.stress.scaled
    cands_stress = ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.bar.avg"]
    rows_pm_str = []
    for cand in cands_stress:
        col = _find_column(df_merged, cand)
        cseries = df_merged[col] if col else pd.Series(np.nan, index=df_merged.index)
        rows_pm_str.append({
            "target": "pm.stress.scaled", "candidate": cand,
            "cosine": _calc_cosine(cseries, pm_stress_series),
            "spearman_rho": _calc_spearman(cseries, pm_stress_series),
            "euclidean_distance": _calc_euclidean(cseries, pm_stress_series),
            "dtw_distance": _calc_dtw(cseries, pm_stress_series),
        })

    # 3. tsc.msd
    rows_msd = []
    for cand in cands_stress:
        col = _find_column(df_aligned_msd, cand)
        cseries = df_aligned_msd[col] if col else pd.Series(np.nan, index=df_aligned_msd.index)
        rows_msd.append({
            "target": "tsc.msd", "candidate": cand,
            "cosine": _calc_cosine(cseries, msd_pred),
            "spearman_rho": _calc_spearman(cseries, msd_pred),
            "euclidean_distance": _calc_euclidean(cseries, msd_pred),
            "dtw_distance": _calc_dtw(cseries, msd_pred),
        })

    # 4. stress_combined (derived target)
    rows_comb = []
    for i, cand in enumerate(cands_stress):
        rows_comb.append({
            "target": "stress_combined", "candidate": cand,
            "cosine": (rows_pm_str[i]["cosine"] + rows_msd[i]["cosine"]) / 2.0,
            "spearman_rho": (rows_pm_str[i]["spearman_rho"] + rows_msd[i]["spearman_rho"]) / 2.0,
            "euclidean_distance": (rows_pm_str[i]["euclidean_distance"] + rows_msd[i]["euclidean_distance"]) / 2.0,
            "dtw_distance": (rows_pm_str[i]["dtw_distance"] + rows_msd[i]["dtw_distance"]) / 2.0,
        })

    # 5. pm.attention.scaled
    cands_att = ["band.beta.avg", "band.betah.avg", "band.betal.avg", "ratio.ei.avg", "ratio.btr.avg"]
    rows_att = []
    for cand in cands_att:
        col = _find_column(df_merged, cand)
        cseries = df_merged[col] if col else pd.Series(np.nan, index=df_merged.index)
        rows_att.append({
            "target": "pm.attention.scaled", "candidate": cand,
            "cosine": _calc_cosine(cseries, pm_att_series),
            "spearman_rho": _calc_spearman(cseries, pm_att_series),
            "euclidean_distance": _calc_euclidean(cseries, pm_att_series),
            "dtw_distance": _calc_dtw(cseries, pm_att_series),
        })

    all_target_groups = [rows_stew, rows_pm_str, rows_msd, rows_comb, rows_att]
    sub_rows = []
    for grp in all_target_groups:
        cosines = [r["cosine"] for r in grp]
        spearmans = [r["spearman_rho"] for r in grp]
        euclideans = [r["euclidean_distance"] for r in grp]
        dtws = [r["dtw_distance"] for r in grp]

        r_cos = rankdata(-np.array(cosines), method='average')
        r_spear = rankdata(-np.array(spearmans), method='average')
        r_euc = rankdata(np.array(euclideans), method='average')
        r_dtw = rankdata(np.array(dtws), method='average')

        for i, r in enumerate(grp):
            r["rank_cosine"] = float(r_cos[i])
            r["rank_spearman_rho"] = float(r_spear[i])
            r["rank_euclidean_distance"] = float(r_euc[i])
            r["rank_dtw_distance"] = float(r_dtw[i])
            sub_rows.append(r)

    return sub_rows


def run_subject_evaluation():
    """
    Execute single-subject statistical evaluation and generate per_subject.xlsx.
    """
    results_root = _get_recordings_root()
    if not results_root.exists():
        error(f"RESULTS directory not found at {results_root}")
        return

    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub")
    ])

    if not recordings:
        warning("No valid subject recordings found in RESULTS.")
        return

    print("================================================================================")
    print("      PER-SUBJECT EVALUATION (COSINE, SPEARMAN, EUCLIDEAN, DTW)")
    print("================================================================================")
    print(f"Found {len(recordings)} subject recordings:")
    for r in recordings:
        print(f" - {r}")
    print("--------------------------------------------------------------------------------\n")

    eval_raw = str(EVALUATION_MODE).strip().lower()
    if 'spear' in eval_raw:
        eval_canonical = 'spearman_rho'
    elif 'euc' in eval_raw:
        eval_canonical = 'euclidean_distance'
    elif 'dtw' in eval_raw:
        eval_canonical = 'dtw_distance'
    else:
        eval_canonical = 'cosine'

    all_metrics = ['cosine', 'spearman_rho', 'euclidean_distance', 'dtw_distance']
    metrics_ordered = [eval_canonical] + [m for m in all_metrics if m != eval_canonical]

    subject_tables = {}
    subject_raw_rows = []

    for rec in recordings:
        rec_path = results_root / rec
        numbered_parts = sorted([
            d for d in os.listdir(rec_path)
            if os.path.isdir(rec_path / d) and re.match(r"^FULL_RECORD_\d+$", d)
        ], key=lambda x: int(re.search(r"\d+", x).group(0)))
        part_dirs = []
        if numbered_parts:
            for p in numbered_parts:
                idx = re.search(r"\d+", p).group(0)
                part_dirs.append((f"part{idx}", rec_path / p, f"{rec.split('_')[0].lower()}_part{idx}"))
        elif (rec_path / "FULL_RECORD").is_dir():
            part_dirs.append(("single", rec_path / "FULL_RECORD", rec.split('_')[0].lower()))

        if not part_dirs:
            print(f"  [SKIP] {rec}: FULL_RECORD directory not found.")
            continue

        subj_id = rec.split('_')[0].lower()
        part_results = []
        ordered_subj_cols = ["target", "candidate"]
        for m in metrics_ordered:
            ordered_subj_cols.extend([m, f"rank_{m}"])

        for part_label, p_dir, part_sheet_name in part_dirs:
            p_rows = _evaluate_single_full_record_dir(p_dir, subj_id)
            if p_rows is None:
                print(f"  [SKIP] {rec} ({part_label}): missing required files.")
                continue
            part_results.append((part_label, p_rows, part_sheet_name))

            if len(part_dirs) > 1:
                subject_tables[part_sheet_name] = pd.DataFrame(p_rows)[ordered_subj_cols]
                print(f"  Processed part: {part_sheet_name} (19 pairs)")

        if not part_results:
            continue

        if len(part_results) == 1 and part_dirs[0][0] == "single":
            p_rows = part_results[0][1]
            subject_tables[subj_id] = pd.DataFrame(p_rows)[ordered_subj_cols]
            for r in p_rows:
                subject_raw_rows.append({"subject": subj_id, **r})
            print(f"  Processed subject: {subj_id} (19 pairs)")
        else:
            first_rows = part_results[0][1]
            consolidated_rows = []
            for i in range(len(first_rows)):
                t = first_rows[i]["target"]
                c = first_rows[i]["candidate"]
                mean_cos = np.mean([pr[1][i]["cosine"] for pr in part_results])
                mean_spear = np.mean([pr[1][i]["spearman_rho"] for pr in part_results])
                mean_euc = np.mean([pr[1][i]["euclidean_distance"] for pr in part_results])
                mean_dtw = np.mean([pr[1][i]["dtw_distance"] for pr in part_results])

                consolidated_rows.append({
                    "target": t,
                    "candidate": c,
                    "cosine": float(mean_cos),
                    "spearman_rho": float(mean_spear),
                    "euclidean_distance": float(mean_euc),
                    "dtw_distance": float(mean_dtw),
                })

            final_cons_rows = []
            for tg in TARGET_CANDIDATES:
                t_name = tg["target"]
                grp = [r for r in consolidated_rows if r["target"] == t_name]
                cosines = [r["cosine"] for r in grp]
                spearmans = [r["spearman_rho"] for r in grp]
                euclideans = [r["euclidean_distance"] for r in grp]
                dtws = [r["dtw_distance"] for r in grp]

                r_cos = rankdata(-np.array(cosines), method='average')
                r_spear = rankdata(-np.array(spearmans), method='average')
                r_euc = rankdata(np.array(euclideans), method='average')
                r_dtw = rankdata(np.array(dtws), method='average')

                for j, r in enumerate(grp):
                    r["rank_cosine"] = float(r_cos[j])
                    r["rank_spearman_rho"] = float(r_spear[j])
                    r["rank_euclidean_distance"] = float(r_euc[j])
                    r["rank_dtw_distance"] = float(r_dtw[j])
                    final_cons_rows.append(r)
                    subject_raw_rows.append({"subject": subj_id, **r})

            subject_tables[subj_id] = pd.DataFrame(final_cons_rows)[ordered_subj_cols]
            print(f"  Processed consolidated subject: {subj_id} (mean of {len(part_results)} parts, 19 pairs)")

    if not subject_tables:
        warning("No data processed for subjects.")
        return

    # Build summary_stats across subjects
    df_all_subs = pd.DataFrame(subject_raw_rows)
    summary_rows = []

    for tg in TARGET_CANDIDATES:
        t_name = tg["target"]
        cands = tg["candidates"]

        t_stats = {}
        for c in cands:
            sub_m = df_all_subs[(df_all_subs["target"] == t_name) & (df_all_subs["candidate"] == c)]
            t_stats[c] = {
                "mean_cosine": float(sub_m["cosine"].mean()),
                "std_cosine": float(sub_m["cosine"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_cosine": float(sub_m["rank_cosine"].mean()),

                "mean_spearman_rho": float(sub_m["spearman_rho"].mean()),
                "std_spearman_rho": float(sub_m["spearman_rho"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_spearman_rho": float(sub_m["rank_spearman_rho"].mean()),

                "mean_euclidean_distance": float(sub_m["euclidean_distance"].mean()),
                "std_euclidean_distance": float(sub_m["euclidean_distance"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_euclidean_distance": float(sub_m["rank_euclidean_distance"].mean()),

                "mean_dtw_distance": float(sub_m["dtw_distance"].mean()),
                "std_dtw_distance": float(sub_m["dtw_distance"].std(ddof=1)) if len(sub_m) > 1 else 0.0,
                "mean_rank_dtw_distance": float(sub_m["rank_dtw_distance"].mean()),
            }

        r_mean_cos = rankdata(-np.array([t_stats[c]["mean_cosine"] for c in cands]), method='average')
        r_mean_spear = rankdata(-np.array([t_stats[c]["mean_spearman_rho"] for c in cands]), method='average')
        r_mean_euc = rankdata(np.array([t_stats[c]["mean_euclidean_distance"] for c in cands]), method='average')
        r_mean_dtw = rankdata(np.array([t_stats[c]["mean_dtw_distance"] for c in cands]), method='average')

        ranks_map = {
            "cosine": r_mean_cos,
            "spearman_rho": r_mean_spear,
            "euclidean_distance": r_mean_euc,
            "dtw_distance": r_mean_dtw,
        }

        target_summary_rows = []
        for idx, c in enumerate(cands):
            s = t_stats[c]
            row_dict = {
                "target": t_name,
                "candidate": c,
            }
            for m in metrics_ordered:
                row_dict[f"mean_{m}"] = round(s[f"mean_{m}"], 2)
                row_dict[f"std_{m}"] = round(s[f"std_{m}"], 2)
                row_dict[f"rank_{m}"] = round(float(ranks_map[m][idx]), 2)
                row_dict[f"mean_rank_{m}"] = round(s[f"mean_rank_{m}"], 2)
            target_summary_rows.append(row_dict)

        # Sort candidate rows within this target group by rank_{EVALUATION_MODE} ascending
        target_summary_rows.sort(key=lambda r: (r[f"rank_{eval_canonical}"], r[f"mean_rank_{eval_canonical}"]))
        summary_rows.extend(target_summary_rows)

    ordered_summary_cols = ["target", "candidate"]
    for m in metrics_ordered:
        ordered_summary_cols.extend([f"mean_{m}", f"std_{m}", f"rank_{m}", f"mean_rank_{m}"])

    df_summary = pd.DataFrame(summary_rows)[ordered_summary_cols]
    df_legend = _build_subject_legend_dataframe()

    # Sort each subject table rows by rank_{EVALUATION_MODE} ascending per target group
    sorted_subject_tables = {}
    for subj_id, s_df in subject_tables.items():
        sorted_dfs = []
        for tg in TARGET_CANDIDATES:
            t_name = tg["target"]
            t_df = s_df[s_df["target"] == t_name].copy()
            if not t_df.empty:
                t_df = t_df.sort_values(by=[f"rank_{eval_canonical}"])
                sorted_dfs.append(t_df)
        if sorted_dfs:
            sorted_subject_tables[subj_id] = pd.concat(sorted_dfs, ignore_index=True)
        else:
            sorted_subject_tables[subj_id] = s_df
    subject_tables = sorted_subject_tables

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    out_xlsx = VALIDATION_DIR / "per_subject.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="summary_stats", index=False)
        for subj_id in sorted(subject_tables.keys()):
            subject_tables[subj_id].to_excel(writer, sheet_name=subj_id[:31], index=False)
        df_legend.to_excel(writer, sheet_name="legend", index=False)

    # Styling in openpyxl: 2-decimal formatting, uniform borders, target separators, and autofit
    try:
        from openpyxl.styles import Alignment
        wb = openpyxl.load_workbook(out_xlsx)
        fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        font = Font(bold=True)
        sep_side = Side(style="thin", color="000000")

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            if sheet_name == "legend":
                for col_idx in range(1, ws.max_column + 1):
                    apply_border(ws.cell(row=1, column=col_idx), bottom=sep_side)
                _autofit_columns(ws, min_width=14, padding=3)
                continue

            # 1. Format cells to 2 decimals and align
            for r in range(1, ws.max_row + 1):
                for c in range(1, ws.max_column + 1):
                    cell = ws.cell(row=r, column=c)
                    val = cell.value
                    if r == 1:
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                    else:
                        if isinstance(val, float):
                            cell.value = round(val, 2)
                            cell.number_format = "0.00"
                            cell.alignment = Alignment(horizontal="right", vertical="center")
                        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                            cell.number_format = "0"
                            cell.alignment = Alignment(horizontal="right", vertical="center")
                        else:
                            cell.alignment = Alignment(horizontal="left", vertical="center")

            # 2. Header row bottom border
            for col_idx in range(1, ws.max_column + 1):
                apply_border(ws.cell(row=1, column=col_idx), bottom=sep_side)

            # 3. Horizontal separators between target groups and table bottom
            for r in range(2, ws.max_row + 1):
                cur_target = ws.cell(row=r, column=1).value
                next_target = ws.cell(row=r + 1, column=1).value if r < ws.max_row else None
                if cur_target != next_target:
                    for col_idx in range(1, ws.max_column + 1):
                        apply_border(ws.cell(row=r, column=col_idx), bottom=sep_side)

            # 4. Vertical separator borders and header highlights
            if sheet_name == "summary_stats":
                for col_idx in [3, 4, 5, 6]:
                    ws.cell(row=1, column=col_idx).fill = fill
                    ws.cell(row=1, column=col_idx).font = font
                for col_idx in [2, 6, 10, 14, 18]:
                    for r in range(1, ws.max_row + 1):
                        apply_border(ws.cell(row=r, column=col_idx), right=sep_side)
            else:
                for col_idx in [3, 4]:
                    ws.cell(row=1, column=col_idx).fill = fill
                    ws.cell(row=1, column=col_idx).font = font
                for col_idx in [2, 4, 6, 8, 10]:
                    for r in range(1, ws.max_row + 1):
                        apply_border(ws.cell(row=r, column=col_idx), right=sep_side)

            # 5. Autofit columns
            _autofit_columns(ws, min_width=14, padding=3)

        wb.save(out_xlsx)
    except Exception as exc:
        warning(f"openpyxl styling error in per_subject.xlsx: {exc}")

    print(f"\n[OK] File successfully generated: {out_xlsx}")


# =============================================================================
# GLOBAL EVALUATION (OPTION 3)
# =============================================================================

