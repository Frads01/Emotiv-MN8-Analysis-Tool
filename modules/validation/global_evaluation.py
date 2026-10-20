"""
global_evaluation.py
====================
Global group-level statistical evaluation, B* closest biomarker ranking,
Friedman omnibus tests, and Wilcoxon signed-rank paired tests with Holm correction
(Option 3). Generates RESULTS/validation/global.xlsx.
"""

import os
import sys
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, skew, friedmanchisquare, rankdata
import openpyxl
from openpyxl.styles import Border, Side, Font, PatternFill

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    multipletests = None

from .utils import (
    BASE_DIR, RESULTS_DIR, VALIDATION_DIR, TARGET_CANDIDATES, EVALUATION_MODE,
    _find_column, _autofit_columns
)
from .subject_evaluation import run_subject_evaluation


def _rank_biserial(d):
    """
    Compute rank-biserial correlation effect size for paired Wilcoxon differences.
    """
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return 0.0
    abs_d = np.abs(nonzero)
    ranks = rankdata(abs_d, method='average')
    w_plus = np.sum(ranks[nonzero > 0])
    w_minus = np.sum(ranks[nonzero < 0])
    total = w_plus + w_minus
    return float((w_plus - w_minus) / total) if total > 0 else 0.0


def _adjust_holm(p_raws):
    """
    Adjust p-values using Holm step-down procedure.
    """
    if len(p_raws) <= 1:
        return [float(p) for p in p_raws]
    if multipletests is not None:
        try:
            _, p_adj, _, _ = multipletests(p_raws, method='holm')
            return [float(p) for p in p_adj]
        except Exception:
            pass
    m = len(p_raws)
    indexed = sorted(enumerate(p_raws), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        val = p * (m - rank_idx)
        running_max = max(running_max, val)
        adj[orig_idx] = min(1.0, running_max)
    return adj


def _build_global_legend_dataframe():
    """
    Generate explanation table for global.xlsx legend sheet.
    """
    data = [
        {"sheet": "closest", "item": "b_star_rank", "how to read": "Candidate closest to reference by lowest global_mean_rank (intra-subject mean rank). Ties broken by maximum continuous mean."},
        {"sheet": "closest", "item": "b_star_mean", "how to read": "Candidate with the highest continuous mean across the whole cohort (ignoring individual placings)."},
        {"sheet": "closest", "item": "rank_vs_mean_diverge", "how to read": "True if rank winner (b_star_rank) differs from continuous mean winner (b_star_mean), indicating potential outlier leverage."},
        {"sheet": "closest", "item": "delta_mean_vs_second", "how to read": "Empirical gap of b_star_rank mean relative to the second-place candidate."},
        {"sheet": "closest", "item": "n_b_star_better_vs_second", "how to read": "Number of subjects out of N where b_star_rank individually outperforms the runner-up."},
        {"sheet": "wilcoxon", "item": "median_d", "how to read": "Median of paired differences d_i = score(b_star_rank)_i - score(competitor)_i. Positive values indicate an advantage for b_star_rank."},
        {"sheet": "wilcoxon", "item": "p_raw vs p_holm", "how to read": "Exact two-sided p-value of Wilcoxon signed-rank test (raw and corrected via Holm step-down procedure intra-target)."},
        {"sheet": "wilcoxon", "item": "final_status", "how to read": "'closest group' if p_holm >= 0.05 (difference not statistically significant); 'farther' if p_holm < 0.05 and median_d > 0."},
        {"sheet": "wilcoxon", "item": "g1 / p_sign", "how to read": "Right-side diagnostic checks: Fisher skewness g1 and exact two-sided binomial sign test (robust against symmetry violations)."},
        {"sheet": "wilcoxon", "item": "summary sub-table", "how to read": "Synthesis table below main block: reports p_holm_vs_second, n_in_closest_group, and b_star_status ('clear winner' or 'closest group')."},
        {"sheet": "friedman", "item": "q / df / p_friedman", "how to read": "Omnibus Friedman test on intra-subject ranks. Tests for any overall differences across target candidates."},
        {"sheet": "friedman", "item": "kendall_w", "how to read": "Kendall's concordance coefficient (0 to 1) measuring agreement across subjects on candidate rankings."},
    ]
    return pd.DataFrame(data)


def run_global_evaluation():
    """
    Execute global group-level statistical evaluation and generate global.xlsx.
    """
    per_subj_xlsx = VALIDATION_DIR / "per_subject.xlsx"
    if not per_subj_xlsx.is_file():
        print(f"[INFO] {per_subj_xlsx} not found. Running per-subject evaluation...")
        run_subject_evaluation()

    if not per_subj_xlsx.is_file():
        print(f"[ERROR] Unable to find or generate {per_subj_xlsx}.")
        return

    print("================================================================================")
    print("      GLOBAL EVALUATION (CLOSEST B*, WILCOXON + HOLM, FRIEDMAN)")
    print("================================================================================")

    xls = pd.ExcelFile(per_subj_xlsx)
    subject_sheets = [s for s in xls.sheet_names if s not in ("summary_stats", "legend")]
    n_subjects = len(subject_sheets)

    all_data = []
    for s in subject_sheets:
        df_s = pd.read_excel(xls, sheet_name=s)
        df_s["subject"] = s
        all_data.append(df_s)

    df_all = pd.concat(all_data, ignore_index=True)

    closest_rows = []
    wilcoxon_rows = []
    friedman_rows = []
    closest_summary_rows = []

    eval_m = str(EVALUATION_MODE).strip().lower()
    mean_metric_col = f"mean_{eval_m}"
    delta_metric_col = "delta_mean_vs_second"

    for tg_info in TARGET_CANDIDATES:
        target_name = tg_info["target"]
        candidates = tg_info["candidates"]
        is_derived = tg_info["derived"]
        k = len(candidates)

        df_target = df_all[df_all["target"] == target_name]

        # Aggregate descriptives per candidate
        cand_stats = []
        for cand in candidates:
            sub_c = df_target[df_target["candidate"] == cand]
            cos_vals = sub_c["cosine"].to_numpy(dtype=float)
            rank_vals = sub_c["rank_cosine"].to_numpy(dtype=float)

            cand_stats.append({
                "candidate": cand,
                "mean_cosine": float(np.mean(cos_vals)),
                "median_cosine": float(np.median(cos_vals)),
                "global_mean_rank": float(np.mean(rank_vals)),
                "cos_array": cos_vals,
                "rank_array": rank_vals,
            })

        # B* = lowest global_mean_rank; tie-breaker: highest mean_cosine
        sorted_cands = sorted(cand_stats, key=lambda x: (x["global_mean_rank"], -x["mean_cosine"]))
        b_star = sorted_cands[0]
        second = sorted_cands[1] if len(sorted_cands) > 1 else sorted_cands[0]

        best_by_mean_cosine = max(cand_stats, key=lambda x: x["mean_cosine"])["candidate"]
        rank_vs_mean_diverge = bool(b_star["candidate"] != best_by_mean_cosine)

        # Friedman test on intra-subject ranks
        rank_matrix = [c["rank_array"] for c in cand_stats]
        try:
            stat_f, p_f = friedmanchisquare(*rank_matrix)
            q_stat = float(stat_f)
            p_friedman = float(p_f)
        except Exception:
            q_stat = 0.0
            p_friedman = 1.0

        df_f = k - 1
        denom_w = n_subjects * (k - 1)
        kendall_w = float(q_stat / denom_w) if denom_w > 0 else 0.0

        for c in cand_stats:
            friedman_rows.append({
                "target": target_name,
                "candidate": c["candidate"],
                "global_mean_rank": c["global_mean_rank"],
                "is_b_star_rank": bool(c["candidate"] == b_star["candidate"]),
                "q": q_stat,
                "df": df_f,
                "p_friedman": p_friedman,
                "kendall_w": kendall_w,
            })

        # Wilcoxon tests: B* vs competitors
        competitors = [c for c in cand_stats if c["candidate"] != b_star["candidate"]]
        target_wilcoxon_records = []
        p_raw_list = []

        for comp in competitors:
            d = b_star["cos_array"] - comp["cos_array"]
            n_nonzero = int(np.sum(d != 0))
            n_zeri = int(np.sum(d == 0))
            n_better = int(np.sum(d > 0))
            med_d = float(np.median(d)) if len(d) > 0 else 0.0
            g1 = float(skew(d)) if len(d) > 2 else 0.0

            if n_nonzero > 0:
                p_sign = float(binomtest(n_better, n_nonzero, 0.5, alternative='two-sided').pvalue)
            else:
                p_sign = 1.0

            r_rb = _rank_biserial(d)

            if n_nonzero == 0:
                w_stat = 0.0
                p_raw = 1.0
            else:
                try:
                    res_w = wilcoxon(d, zero_method="wilcox", method="exact", alternative="two-sided")
                    w_stat = float(res_w.statistic)
                    p_raw = float(res_w.pvalue)
                except Exception:
                    try:
                        res_w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                        w_stat = float(res_w.statistic)
                        p_raw = float(res_w.pvalue)
                    except Exception:
                        w_stat = 0.0
                        p_raw = 1.0

            p_raw_list.append(p_raw)
            target_wilcoxon_records.append({
                "target": target_name,
                "b_star": b_star["candidate"],
                "competitor": comp["candidate"],
                "n": n_subjects,
                "mean_b_star": b_star["mean_cosine"],
                "mean_competitor": comp["mean_cosine"],
                "median_d": med_d,
                "n_b_star_better": n_better,
                "n_zeri": n_zeri,
                "w": w_stat,
                "p_raw": p_raw,
                "rank_biserial_r": r_rb,
                "g1": g1,
                "p_sign": p_sign,
            })

        # Holm adjustment
        p_holm_list = _adjust_holm(p_raw_list)

        n_closest_competitors = 0
        p_holm_vs_second = 1.0

        for idx, rec in enumerate(target_wilcoxon_records):
            p_h = p_holm_list[idx]
            rec["p_holm"] = p_h

            if rec["competitor"] == second["candidate"]:
                p_holm_vs_second = p_h

            if p_h >= 0.05:
                rec["final_status"] = "closest group"
                n_closest_competitors += 1
            else:
                if rec["median_d"] > 0:
                    rec["final_status"] = "farther"
                else:
                    rec["final_status"] = "farther (median_d <= 0 anomaly)"

            # Order: target, b_star, competitor, n, mean_b_star, mean_competitor | median_d, n_b_star_better, n_zeri, w, p_raw, p_holm, final_status, <> | g1, p_sign
            wilcoxon_rows.append({
                "target": rec["target"],
                "b_star": rec["b_star"],
                "competitor": rec["competitor"],
                "n": rec["n"],
                "mean_b_star": rec["mean_b_star"],
                "mean_competitor": rec["mean_competitor"],
                "median_d": rec["median_d"],
                "n_b_star_better": rec["n_b_star_better"],
                "n_zeri": rec["n_zeri"],
                "w": rec["w"],
                "p_raw": rec["p_raw"],
                "p_holm": rec["p_holm"],
                "final_status": rec["final_status"],
                "": "",  # empty column <>
                "g1": rec["g1"],
                "p_sign": rec["p_sign"],
            })

        n_in_closest_group = 1 + n_closest_competitors
        b_star_status = "clear winner" if n_closest_competitors == 0 else "closest group"

        d_second = b_star["cos_array"] - second["cos_array"]
        n_better_vs_second = int(np.sum(d_second > 0))
        delta_vs_second = b_star["mean_cosine"] - second["mean_cosine"]

        closest_rows.append({
            "target": target_name,
            "b_star_rank": b_star["candidate"],
            mean_metric_col: b_star["mean_cosine"],
            "global_mean_rank": b_star["global_mean_rank"],
            "b_star_mean": best_by_mean_cosine,
            "rank_vs_mean_diverge": rank_vs_mean_diverge,
            "second": second["candidate"],
            delta_metric_col: delta_vs_second,
            "n_b_star_better_vs_second": n_better_vs_second,
        })

        closest_summary_rows.append({
            "target": target_name,
            "b_star_rank": b_star["candidate"],
            "second": second["candidate"],
            "p_holm_vs_second": p_holm_vs_second,
            "n_in_closest_group": n_in_closest_group,
            "b_star_status": b_star_status,
        })

    df_closest = pd.DataFrame(closest_rows)
    df_wilcoxon = pd.DataFrame(wilcoxon_rows)
    df_friedman = pd.DataFrame(friedman_rows)
    df_legend = _build_global_legend_dataframe()

    out_xlsx = VALIDATION_DIR / "global.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_closest.to_excel(writer, sheet_name="closest", index=False)
        df_wilcoxon.to_excel(writer, sheet_name="wilcoxon", index=False)
        df_friedman.to_excel(writer, sheet_name="friedman", index=False)
        df_legend.to_excel(writer, sheet_name="legend", index=False)

    # Styling in openpyxl: vertical separator borders in sheet closest and wilcoxon
    try:
        import openpyxl
        from openpyxl.styles import Border, Side, Font, PatternFill
        wb = openpyxl.load_workbook(out_xlsx)
        sep_side = Side(style="medium")

        # 1. Closest sheet: separator after rank_vs_mean_diverge (col 6)
        if "closest" in wb.sheetnames:
            ws_cl = wb["closest"]
            for r in range(1, ws_cl.max_row + 1):
                cell = ws_cl.cell(row=r, column=6)
                cur = cell.border
                cell.border = Border(
                    left=cur.left if cur else Side(),
                    right=sep_side,
                    top=cur.top if cur else Side(),
                    bottom=cur.bottom if cur else Side(),
                )

        # 2. Wilcoxon sheet: vertical borders on main table + sub-table below
        if "wilcoxon" in wb.sheetnames:
            ws_w = wb["wilcoxon"]
            main_rows_count = len(wilcoxon_rows) + 1  # 1 header + data rows

            # Border at left of median_d (col 6 right border) and border after empty column <> (col 14 right border)
            for r in range(1, main_rows_count + 1):
                # col 6 (mean_competitor)
                c6 = ws_w.cell(row=r, column=6)
                cur6 = c6.border
                c6.border = Border(
                    left=cur6.left if cur6 else Side(),
                    right=sep_side,
                    top=cur6.top if cur6 else Side(),
                    bottom=cur6.bottom if cur6 else Side(),
                )
                # col 14 (empty column <>)
                c14 = ws_w.cell(row=r, column=14)
                cur14 = c14.border
                c14.border = Border(
                    left=cur14.left if cur14 else Side(),
                    right=sep_side,
                    top=cur14.top if cur14 else Side(),
                    bottom=cur14.bottom if cur14 else Side(),
                )

            # Sub-table under main table, separated by 1 blank row
            start_row = main_rows_count + 2
            sub_headers = ["target", "b_star_rank", "second", "p_holm_vs_second", "n_in_closest_group", "b_star_status"]
            hdr_font = Font(bold=True)
            hdr_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")

            for c_idx, h in enumerate(sub_headers, start=1):
                cell = ws_w.cell(row=start_row, column=c_idx, value=h)
                cell.font = hdr_font
                cell.fill = hdr_fill

            for r_offset, r_data in enumerate(closest_summary_rows, start=1):
                for c_idx, h in enumerate(sub_headers, start=1):
                    ws_w.cell(row=start_row + r_offset, column=c_idx, value=r_data[h])

        wb.save(out_xlsx)
    except Exception as exc:
        print(f"[WARNING] openpyxl styling error in global.xlsx: {exc}")

    print(f"\n[OK] Global evaluation completed and saved to: {out_xlsx}")


