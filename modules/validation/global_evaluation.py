"""
global_evaluation.py
====================
Global group-level statistical evaluation, B* closest biomarker ranking,
Friedman omnibus tests, and Wilcoxon signed-rank paired tests with Holm correction
(Option 3). Generates RESULTS/validation/global.xlsx.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest, skew, friedmanchisquare, rankdata
import openpyxl
from openpyxl.styles import Side, Font, PatternFill

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    multipletests = None

from .utils import VALIDATION_DIR, TARGET_CANDIDATES, EVALUATION_MODE, _autofit_columns
from .subject_evaluation import run_subject_evaluation
from ..logging_utils import debug, error, info, warning
from .xlsx_style import apply_border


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


def _nd_if_missing(value, digits=2):
    """Round the value, or return ``"N/D"`` (not available) if it is missing.

    A test that was not run must not appear in the sheet as a number:
    ``p = 1`` reads as "no significant difference", while in truth the test
    was not computed. With ``"N/D"`` the difference is visible.
    """
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "N/D"
        return round(float(value), digits)
    except (TypeError, ValueError):
        return "N/D"


def _adjust_holm(p_raws):
    """
    Adjust p-values using Holm step-down procedure.
    """
    # Tests that were not run arrive here as NaN. They are left out of the
    # correction, otherwise they would distort the number of comparisons, and
    # they stay NaN.
    valid_idx = [i for i, p in enumerate(p_raws) if p is not None and not np.isnan(p)]
    if len(valid_idx) != len(p_raws):
        adjusted_valid = _adjust_holm([p_raws[i] for i in valid_idx])
        out = [float("nan")] * len(p_raws)
        for pos, orig_idx in enumerate(valid_idx):
            out[orig_idx] = adjusted_valid[pos]
        return out
    if len(p_raws) <= 1:
        return [float(p) for p in p_raws]
    if multipletests is not None:
        try:
            _, p_adj, _, _ = multipletests(p_raws, method='holm')
            return [float(p) for p in p_adj]
        except Exception as e:
            warning(f"Holm correction of the p-values failed, using the raw p-values: {e}")
    m = len(p_raws)
    indexed = sorted(enumerate(p_raws), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        val = p * (m - rank_idx)
        running_max = max(running_max, val)
        adj[orig_idx] = min(1.0, running_max)
    return adj


def _build_global_legend_dataframe(tests=True):
    """
    Generate explanation table for global.xlsx legend sheet.

    Without ``tests`` only the rows of the ``closest`` sheet are kept.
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
    if not tests:
        data = [row for row in data if row["sheet"] == "closest"]
    return pd.DataFrame(data)


def run_global_evaluation(tests=None):
    """
    Execute global group-level statistical evaluation and generate global.xlsx.

    Args:
        tests: run the Friedman test and the Wilcoxon + Holm post-hoc tests and
            write their sheets. Default: on, off in the release
            (``modules.release.RELEASE``), where global.xlsx holds only the
            ``closest`` sheet (B* by mean rank) and the legend.
    """
    if tests is None:
        from modules.release import RELEASE
        tests = not RELEASE
    per_subj_xlsx = VALIDATION_DIR / "per_subject.xlsx"
    if not per_subj_xlsx.is_file():
        info(f"{per_subj_xlsx} not found. Running per-subject evaluation...")
        run_subject_evaluation()

    if not per_subj_xlsx.is_file():
        error(f"Unable to find or generate {per_subj_xlsx}.")
        return

    print("================================================================================")
    print("      GLOBAL EVALUATION (CLOSEST B*, WILCOXON + HOLM, FRIEDMAN)" if tests
          else "      GLOBAL EVALUATION (CLOSEST B* BY MEAN RANK)")
    print("================================================================================")

    xls = pd.ExcelFile(per_subj_xlsx)
    df_summary = pd.read_excel(xls, sheet_name="summary_stats")
    subject_sheets = [s for s in xls.sheet_names if s not in ('summary_stats', 'legend') and '_part' not in s]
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
        k = len(candidates)

        df_target_sum = df_summary[df_summary["target"] == target_name]
        df_target_all = df_all[df_all["target"] == target_name]

        # Aggregate descriptives directly sourced from summary_stats in per_subject.xlsx
        cand_stats = []
        for cand in candidates:
            sum_match = df_target_sum[df_target_sum["candidate"] == cand]
            if sum_match.empty:
                continue
            sum_row = sum_match.iloc[0]

            m_val = float(sum_row[f"mean_{eval_m}"])
            g_rank_val = float(sum_row[f"mean_rank_{eval_m}"])
            r_val = float(sum_row[f"rank_{eval_m}"])

            sub_c = df_target_all[df_target_all["candidate"] == cand].sort_values("subject")
            cos_vals = sub_c["cosine"].to_numpy(dtype=float)
            rank_vals = sub_c["rank_cosine"].to_numpy(dtype=float)

            cand_stats.append({
                "candidate": cand,
                "mean_cosine": m_val,
                "global_mean_rank": g_rank_val,
                "rank_metric": r_val,
                "cos_array": cos_vals,
                "rank_array": rank_vals,
            })

        # B* = lowest global_mean_rank; tie-breaker: highest mean_cosine
        sorted_cands = sorted(cand_stats, key=lambda x: (x["global_mean_rank"], -x["mean_cosine"]))
        b_star = sorted_cands[0]
        second = sorted_cands[1] if len(sorted_cands) > 1 else sorted_cands[0]

        best_by_mean_cosine = max(cand_stats, key=lambda x: x["mean_cosine"])["candidate"]
        rank_vs_mean_diverge = bool(b_star["candidate"] != best_by_mean_cosine)

        # Friedman test on intra-subject ranks (not run without tests)
        rank_matrix = [c["rank_array"] for c in cand_stats]
        q_stat = p_friedman = float("nan")
        if tests:
            try:
                stat_f, p_f = friedmanchisquare(*rank_matrix)
                q_stat = float(stat_f)
                p_friedman = float(p_f)
            except Exception as e:
                warning(f"Friedman test failed: the sheet will show N/D instead "
                        f"of Q, p and Kendall's W: {e}")

        df_f = k - 1
        denom_w = n_subjects * (k - 1)
        kendall_w = float(q_stat / denom_w) if denom_w > 0 else 0.0

        for c in cand_stats:
            friedman_rows.append({
                "target": target_name,
                "candidate": c["candidate"],
                "global_mean_rank": round(c["global_mean_rank"], 2),
                "is_b_star_rank": bool(c["candidate"] == b_star["candidate"]),
                "q": _nd_if_missing(q_stat),
                "df": int(df_f),
                "p_friedman": _nd_if_missing(p_friedman),
                "kendall_w": _nd_if_missing(kendall_w),
            })

        # Wilcoxon tests: B* vs competitors (none without tests)
        competitors = [c for c in cand_stats if c["candidate"] != b_star["candidate"]] if tests else []
        target_wilcoxon_records = []
        p_raw_list = []

        for comp in competitors:
            d = b_star["cos_array"] - comp["cos_array"]
            n_nonzero = int(np.sum(d != 0))
            n_zeros = int(np.sum(d == 0))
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
                except Exception as e_exact:
                    debug(f"exact Wilcoxon not applicable, falling back "
                          f"to the normal approximation: {e_exact}")
                    try:
                        res_w = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                        w_stat = float(res_w.statistic)
                        p_raw = float(res_w.pvalue)
                    except Exception as e:
                        warning(f"Wilcoxon test failed: the sheet will show N/D instead "
                                f"of W, raw p and Holm p: {e}")
                        w_stat = float("nan")
                        p_raw = float("nan")

            p_raw_list.append(p_raw)
            target_wilcoxon_records.append({
                "target": target_name,
                "b_star": b_star["candidate"],
                "competitor": comp["candidate"],
                "n": int(n_subjects),
                "mean_b_star": round(b_star["mean_cosine"], 2),
                "mean_competitor": round(comp["mean_cosine"], 2),
                "median_d": round(med_d, 2),
                "n_b_star_better": int(n_better),
                "n_zeri": int(n_zeros),
                "w": _nd_if_missing(w_stat),
                "p_raw": _nd_if_missing(p_raw),
                "rank_biserial_r": round(r_rb, 2),
                "g1": round(g1, 2),
                "p_sign": round(p_sign, 2),
            })

        # Holm adjustment
        p_holm_list = _adjust_holm(p_raw_list)

        n_closest_competitors = 0
        p_holm_vs_second = 1.0

        for idx, rec in enumerate(target_wilcoxon_records):
            p_h = p_holm_list[idx]
            rec["p_holm"] = _nd_if_missing(p_h)

            if np.isnan(p_h):
                # Without p it cannot be said whether the competitor is close
                # or far: writing it would make up an outcome.
                rec["final_status"] = "test non eseguito"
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
                    "": "",
                    "g1": rec["g1"],
                    "p_sign": rec["p_sign"],
                })
                continue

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
            mean_metric_col: round(b_star["mean_cosine"], 2),
            "global_mean_rank": round(b_star["global_mean_rank"], 2),
            "b_star_mean": best_by_mean_cosine,
            "rank_vs_mean_diverge": rank_vs_mean_diverge,
            "second": second["candidate"],
            delta_metric_col: round(delta_vs_second, 2),
            "n_b_star_better_vs_second": int(n_better_vs_second),
        })

        closest_summary_rows.append({
            "target": target_name,
            "b_star_rank": b_star["candidate"],
            "second": second["candidate"],
            "p_holm_vs_second": round(p_holm_vs_second, 2),
            "n_in_closest_group": int(n_in_closest_group),
            "b_star_status": b_star_status,
        })

    df_closest = pd.DataFrame(closest_rows)
    df_wilcoxon = pd.DataFrame(wilcoxon_rows)
    df_friedman = pd.DataFrame(friedman_rows)
    df_legend = _build_global_legend_dataframe(tests)

    out_xlsx = VALIDATION_DIR / "global.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_closest.to_excel(writer, sheet_name="closest", index=False)
        if tests:
            df_wilcoxon.to_excel(writer, sheet_name="wilcoxon", index=False)
            df_friedman.to_excel(writer, sheet_name="friedman", index=False)
        df_legend.to_excel(writer, sheet_name="legend", index=False)

    # Styling in openpyxl: 2 decimals, uniform thin black borders, target separators, and autofit
    try:
        from openpyxl.styles import Alignment
        wb = openpyxl.load_workbook(out_xlsx)
        sep_side = Side(style="thin", color="000000")

        # 1. Sheet closest
        if "closest" in wb.sheetnames:
            ws_cl = wb["closest"]
            for r in range(1, ws_cl.max_row + 1):
                for c in range(1, ws_cl.max_column + 1):
                    cell = ws_cl.cell(row=r, column=c)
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
                        elif isinstance(val, bool):
                            cell.alignment = Alignment(horizontal="center", vertical="center")
                        else:
                            cell.alignment = Alignment(horizontal="left", vertical="center")

            for col_idx in range(1, ws_cl.max_column + 1):
                apply_border(ws_cl.cell(row=1, column=col_idx), bottom=sep_side)
                apply_border(ws_cl.cell(row=ws_cl.max_row, column=col_idx), bottom=sep_side)
            for r in range(1, ws_cl.max_row + 1):
                apply_border(ws_cl.cell(row=r, column=6), right=sep_side)
            _autofit_columns(ws_cl, min_width=14, padding=3)

        # 2. Sheet wilcoxon
        if "wilcoxon" in wb.sheetnames:
            ws_w = wb["wilcoxon"]
            main_rows_count = len(wilcoxon_rows) + 1  # 1 header + data rows

            for r in range(1, main_rows_count + 1):
                for c in range(1, ws_w.max_column + 1):
                    cell = ws_w.cell(row=r, column=c)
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

            for col_idx in range(1, ws_w.max_column + 1):
                apply_border(ws_w.cell(row=1, column=col_idx), bottom=sep_side)

            # Target group horizontal separators
            for r in range(2, main_rows_count + 1):
                cur_target = ws_w.cell(row=r, column=1).value
                next_target = ws_w.cell(row=r + 1, column=1).value if r < main_rows_count else None
                if cur_target != next_target:
                    for col_idx in range(1, ws_w.max_column + 1):
                        apply_border(ws_w.cell(row=r, column=col_idx), bottom=sep_side)

            for r in range(1, main_rows_count + 1):
                apply_border(ws_w.cell(row=r, column=6), right=sep_side)
                apply_border(ws_w.cell(row=r, column=14), right=sep_side)

            # Sub-table under main table
            start_row = main_rows_count + 2
            sub_headers = ["target", "b_star_rank", "second", "p_holm_vs_second", "n_in_closest_group", "b_star_status"]
            hdr_font = Font(bold=True)
            hdr_fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")

            for c_idx, h in enumerate(sub_headers, start=1):
                cell = ws_w.cell(row=start_row, column=c_idx, value=h)
                cell.font = hdr_font
                cell.fill = hdr_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
                apply_border(cell, bottom=sep_side)

            for r_offset, r_data in enumerate(closest_summary_rows, start=1):
                sub_r = start_row + r_offset
                for c_idx, h in enumerate(sub_headers, start=1):
                    val = r_data[h]
                    cell = ws_w.cell(row=sub_r, column=c_idx, value=val)
                    if isinstance(val, float):
                        cell.value = round(val, 2)
                        cell.number_format = "0.00"
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                    elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                        cell.number_format = "0"
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                    else:
                        cell.alignment = Alignment(horizontal="left", vertical="center")
                if r_offset == len(closest_summary_rows):
                    for c_idx in range(1, len(sub_headers) + 1):
                        apply_border(ws_w.cell(row=sub_r, column=c_idx), bottom=sep_side)

            _autofit_columns(ws_w, min_width=14, padding=3)

        # 3. Sheet friedman
        if "friedman" in wb.sheetnames:
            ws_f = wb["friedman"]
            for r in range(1, ws_f.max_row + 1):
                for c in range(1, ws_f.max_column + 1):
                    cell = ws_f.cell(row=r, column=c)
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
                        elif isinstance(val, bool):
                            cell.alignment = Alignment(horizontal="center", vertical="center")
                        else:
                            cell.alignment = Alignment(horizontal="left", vertical="center")

            for col_idx in range(1, ws_f.max_column + 1):
                apply_border(ws_f.cell(row=1, column=col_idx), bottom=sep_side)

            for r in range(2, ws_f.max_row + 1):
                cur_target = ws_f.cell(row=r, column=1).value
                next_target = ws_f.cell(row=r + 1, column=1).value if r < ws_f.max_row else None
                if cur_target != next_target:
                    for col_idx in range(1, ws_f.max_column + 1):
                        apply_border(ws_f.cell(row=r, column=col_idx), bottom=sep_side)

            for r in range(1, ws_f.max_row + 1):
                apply_border(ws_f.cell(row=r, column=4), right=sep_side)

            _autofit_columns(ws_f, min_width=14, padding=3)

        # 4. Sheet legend
        if "legend" in wb.sheetnames:
            ws_leg = wb["legend"]
            for col_idx in range(1, ws_leg.max_column + 1):
                apply_border(ws_leg.cell(row=1, column=col_idx), bottom=sep_side)
            _autofit_columns(ws_leg, min_width=14, padding=3)

        wb.save(out_xlsx)
    except Exception as exc:
        warning(f"openpyxl styling error in global.xlsx: {exc}")

    print(f"\n[OK] Global evaluation completed and saved to: {out_xlsx}")


