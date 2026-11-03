"""
subject_extremes.py
===================
Summary analyzer to identify outlier and extreme subjects across key experimental metrics (Option 9):
- Highest average assembly task completion time (ViseChallenge).
- Highest number of error selections committed during assembly tasks.
- Lowest number of maxConfidence successes reached during the last recorded calibration.
- Highest average variations for winning biomarkers of Cognitive Load, Stress, and Attention.
- Standard cognitive tasks (Stroop, SART, Arithmetic) response times (min and max).
- Standard cognitive tasks (Stroop, SART, Arithmetic) errors committed (min and max).
- Standard cognitive tasks (Stroop, SART, Arithmetic) mean cognitive variations (min and max).

Exports results to RESULTS/subject_extremes_summary.txt.

Also exposes build_cohort_dataframe(), the reusable cohort-level metric table
consumed by the single-subject summary (Option 10).
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from .utils import (
    BASE_DIR, RESULTS_DIR, _get_recordings_root, _find_subject_records_dir
)
from .variation_evaluation import _parse_delimited_blocks, run_variation_evaluation
from modules.processing.data_loader import DataManager


def _format_extreme_subjects(df, col, ascending=True, unit="", fmt=".2f"):
    """
    Format string with subject(s) holding the min or max value for a given column.
    Handles ties by listing all matching subjects.
    """
    valid = df.dropna(subset=[col])
    if valid.empty:
        return "N/D"
    val = valid[col].min() if ascending else valid[col].max()
    matches = valid[valid[col] == val]
    names = ", ".join(matches["display"].tolist())
    if fmt == "d":
        val_str = f"{int(val)}"
    elif fmt.startswith("+"):
        val_str = f"{val:{fmt}}"
    else:
        val_str = f"{val:{fmt}}"
    if unit:
        val_str += f"{unit}" if unit == "%" else f" {unit}"
    return f"{names} -> {val_str}"


def _format_summary_item(df, col, ascending=True, unit="", fmt=".2f"):
    """
    Format a concise string for the summary section: 'Name(s) (val unit)'
    Handles ties by listing all matching subjects.
    """
    valid = df.dropna(subset=[col])
    if valid.empty:
        return "N/D"
    val = valid[col].min() if ascending else valid[col].max()
    matches = valid[valid[col] == val]
    names = ", ".join(matches["display"].tolist())
    if fmt == "d":
        val_str = f"{int(val)}"
    elif fmt.startswith("+"):
        val_str = f"{val:{fmt}}"
    else:
        val_str = f"{val:{fmt}}"
    if unit:
        val_str += f"{unit}" if unit == "%" else f" {unit}"
    return f"{names} ({val_str})"


def _parse_cognitive_tasks(xls, cl_bm, cs_bm, at_bm):
    """
    Extract reactionTime, error_responses, and mean cognitive variations
    for standard cognitive tasks (sart, stroop, arithmetic).
    """
    res = {
        t: {"rt": np.nan, "err": np.nan, "cl": np.nan, "cs": np.nan, "at": np.nan}
        for t in ["sart", "stroop", "arithmetic"]
    }

    # 1. Primary: parse 'cognitive_task' sheet with delimited task blocks
    if "cognitive_task" in xls.sheet_names:
        df_cog = pd.read_excel(xls, sheet_name="cognitive_task", header=None)
        cur_task = None
        for _, row in df_cog.iterrows():
            val0 = str(row[0]).strip() if pd.notna(row[0]) else ""
            if val0.lower().startswith("task:"):
                t_raw = val0.split(":", 1)[1].strip().lower()
                if "sart" in t_raw:
                    cur_task = "sart"
                elif "stroop" in t_raw:
                    cur_task = "stroop"
                elif "arith" in t_raw:
                    cur_task = "arithmetic"
                else:
                    cur_task = None
            elif cur_task and val0 and val0.lower() not in ("metric", "nan"):
                v_key = val0.lower()
                val1 = row[1] if len(row) > 1 and pd.notna(row[1]) else np.nan
                try:
                    v_num = float(val1)
                except (ValueError, TypeError):
                    v_num = np.nan

                if v_key == "reactiontime":
                    res[cur_task]["rt"] = v_num
                elif v_key == "error_responses":
                    res[cur_task]["err"] = int(v_num) if pd.notna(v_num) else np.nan
                elif v_key == cl_bm.lower():
                    res[cur_task]["cl"] = v_num
                elif v_key == cs_bm.lower():
                    res[cur_task]["cs"] = v_num
                elif v_key == at_bm.lower():
                    res[cur_task]["at"] = v_num

    # 2. Fallback: check individual sheets if any metrics remain unpopulated
    for t in ["sart", "stroop", "arithmetic"]:
        matched_sheets = [s for s in xls.sheet_names if s.lower() == t or s.lower().startswith(f"{t}_")]
        if matched_sheets and any(np.isnan(res[t][k]) for k in res[t]):
            df_sh = pd.read_excel(xls, sheet_name=matched_sheets[0])
            m_col = df_sh.columns[0]
            val_col = df_sh.columns[1]
            for _, row in df_sh.iterrows():
                k = str(row[m_col]).strip().lower()
                val1 = row[val_col] if pd.notna(row[val_col]) else np.nan
                try:
                    v_num = float(val1)
                except (ValueError, TypeError):
                    v_num = np.nan
                if k == "reactiontime" and np.isnan(res[t]["rt"]):
                    res[t]["rt"] = v_num
                elif k == "error_responses" and np.isnan(res[t]["err"]):
                    res[t]["err"] = int(v_num) if pd.notna(v_num) else np.nan
                elif k == cl_bm.lower() and np.isnan(res[t]["cl"]):
                    res[t]["cl"] = v_num
                elif k == cs_bm.lower() and np.isnan(res[t]["cs"]):
                    res[t]["cs"] = v_num
                elif k == at_bm.lower() and np.isnan(res[t]["at"]):
                    res[t]["at"] = v_num

    return res


DEFAULT_BIOMARKERS = ("ratio.tli.avg", "band.betah.avg", "ratio.ei.avg")


def build_cohort_dataframe(results_root=None, records_root=None, verbose=True):
    """
    Build the cohort-level table of per-subject experimental metrics (assembly duration
    and errors, calibration performance, cognitive variations, standard cognitive tests).

    Shared by the extreme/outlier report (Option 9) and the single-subject summary
    (Option 10), so that both read exactly the same numbers.

    Returns:
        tuple[pd.DataFrame | None, tuple[str, str, str]]: (cohort table, (cl_bm, cs_bm, at_bm))
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)

    if verbose:
        print("\n" + "=" * 70)
        print("  SUMMARY OF EXTREME AND OUTLIER SUBJECTS (Option 9)")
        print("=" * 70)
        print(f"Reading subjects from: {results_root}")

    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub")
    ])

    if not recordings:
        print("[WARNING] No valid subject recordings found in RESULTS.")
        return None, DEFAULT_BIOMARKERS

    # Check if variations.xlsx is present for recordings; if missing, generate it
    missing_vars = [r for r in recordings if not (results_root / r / "variations.xlsx").is_file()]
    if missing_vars:
        print(f"[INFO] variations.xlsx missing for {len(missing_vars)} subject(s). Generating variations...")
        try:
            run_variation_evaluation()
        except Exception as e:
            print(f"[WARNING] Could not run variation evaluation: {e}")

    # Determine winning biomarkers from global.xlsx (closest sheet)
    global_file = results_root / "validation" / "global.xlsx"
    cl_bm, cs_bm, at_bm = DEFAULT_BIOMARKERS
    if global_file.is_file():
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
            print(f"[WARNING] Could not read global.xlsx: {e}")

    if verbose:
        print(f"[INFO] Analyzed biomarkers: Cognitive Load = {cl_bm}, Cognitive Stress = {cs_bm}, Attention = {at_bm}")

    subjects_data = []

    for rec in recordings:
        rec_res_dir = results_root / rec
        var_xlsx = rec_res_dir / "variations.xlsx"
        if not var_xlsx.is_file():
            continue

        xls = pd.ExcelFile(var_xlsx)

        # Resolve associated recording folders via DataManager (notes.csv mapping for split sessions)
        rec_records_dir = _find_subject_records_dir(rec, results_root)
        folders, meta = DataManager.get_subject_recording_folders(rec_records_dir or rec_res_dir)
        all_recs = meta.get("all_recs", [rec])
        is_split = len(all_recs) > 1
        split_tag = f" [part {'+'.join(all_recs)}]" if is_split else ""
        display_name = f"{rec}{split_tag}"

        # 1 & 2: Assembly duration and errors
        vise_sheets = sorted([s for s in xls.sheet_names if s.startswith("visechallenge_")])
        task_durs = []
        action_durs = []
        task_errs = []
        vise_details = []

        vise_cl = []
        vise_cs = []
        vise_at = []

        for vs in vise_sheets:
            df_v = pd.read_excel(xls, sheet_name=vs)
            m_col = df_v.columns[0]
            val_col = df_v.columns[1]

            w_r = df_v[df_v[m_col].astype(str).str.strip().str.lower() == "wrong_selections"]
            e_val = int(float(w_r.iloc[0][val_col])) if (not w_r.empty and pd.notna(w_r.iloc[0][val_col])) else 0
            task_errs.append(e_val)

            d_r = df_v[df_v[m_col].astype(str).str.strip().str.lower() == "action_duration"]
            if not d_r.empty and pd.notna(d_r.iloc[0][val_col]):
                act_d = float(d_r.iloc[0][val_col])
                action_durs.append(act_d)
                tot_d = act_d * 4.0
                task_durs.append(tot_d)
            else:
                act_d, tot_d = np.nan, np.nan

            cl_r = df_v[df_v[m_col].astype(str).str.strip().str.lower() == cl_bm.lower()]
            cs_r = df_v[df_v[m_col].astype(str).str.strip().str.lower() == cs_bm.lower()]
            at_r = df_v[df_v[m_col].astype(str).str.strip().str.lower() == at_bm.lower()]

            v_cl_val = float(cl_r.iloc[0][val_col]) if (not cl_r.empty and pd.notna(cl_r.iloc[0][val_col])) else np.nan
            v_cs_val = float(cs_r.iloc[0][val_col]) if (not cs_r.empty and pd.notna(cs_r.iloc[0][val_col])) else np.nan
            v_at_val = float(at_r.iloc[0][val_col]) if (not at_r.empty and pd.notna(at_r.iloc[0][val_col])) else np.nan

            if pd.notna(v_cl_val):
                vise_cl.append(v_cl_val)
            if pd.notna(v_cs_val):
                vise_cs.append(v_cs_val)
            if pd.notna(v_at_val):
                vise_at.append(v_at_val)

            vise_details.append({
                "sheet": vs,
                "task_duration": tot_d,
                "action_duration": act_d,
                "errors": e_val,
                "cl": v_cl_val,
                "cs": v_cs_val,
                "at": v_at_val,
            })

        mean_task_duration = float(np.mean(task_durs)) if task_durs else np.nan
        mean_action_duration = float(np.mean(action_durs)) if action_durs else np.nan
        total_errors = sum(task_errs) if task_errs else 0
        mean_errors = float(np.mean(task_errs)) if task_errs else 0.0

        # Overall cognitive variations (across all tasks except baseline)
        all_cl, all_cs, all_at = [], [], []
        for s in xls.sheet_names:
            if s == "baseline":
                continue
            df_s = pd.read_excel(xls, sheet_name=s)
            m_col = df_s.columns[0]
            val_col = df_s.columns[1]

            if s == "cognitive_task":
                for _, row in df_s.iterrows():
                    k = str(row[m_col]).strip().lower()
                    if k == cl_bm.lower() and pd.notna(row[val_col]):
                        all_cl.append(float(row[val_col]))
                    elif k == cs_bm.lower() and pd.notna(row[val_col]):
                        all_cs.append(float(row[val_col]))
                    elif k == at_bm.lower() and pd.notna(row[val_col]):
                        all_at.append(float(row[val_col]))
            elif s.startswith("calibration_"):
                cl_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == cl_bm.lower()]
                cs_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == cs_bm.lower()]
                at_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == at_bm.lower()]
                if not cl_r.empty and pd.notna(cl_r.iloc[0][val_col]):
                    all_cl.append(float(cl_r.iloc[0][val_col]))
                if not cs_r.empty and pd.notna(cs_r.iloc[0][val_col]):
                    all_cs.append(float(cs_r.iloc[0][val_col]))
                if not at_r.empty and pd.notna(at_r.iloc[0][val_col]):
                    all_at.append(float(at_r.iloc[0][val_col]))
            elif s.startswith("visechallenge_"):
                # Global metrics (first row matching biomarker)
                cl_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == cl_bm.lower()]
                cs_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == cs_bm.lower()]
                at_r = df_s[df_s[m_col].astype(str).str.strip().str.lower() == at_bm.lower()]
                if not cl_r.empty and pd.notna(cl_r.iloc[0][val_col]):
                    all_cl.append(float(cl_r.iloc[0][val_col]))
                if not cs_r.empty and pd.notna(cs_r.iloc[0][val_col]):
                    all_cs.append(float(cs_r.iloc[0][val_col]))
                if not at_r.empty and pd.notna(at_r.iloc[0][val_col]):
                    all_at.append(float(at_r.iloc[0][val_col]))

        # 3. Last calibration maxConfidence across all associated recording folders
        all_cal_blocks = []
        for fld in folders:
            cal_csv = Path(fld) / "nextmind_calibration_results.csv"
            if cal_csv.is_file():
                try:
                    blks = _parse_delimited_blocks(cal_csv)
                    for b in blks:
                        if "maxConfidence" in b.columns:
                            all_cal_blocks.append((Path(fld).name, b))
                except Exception:
                    pass

        cal_sheets = sorted([s for s in xls.sheet_names if s.startswith("calibration_")])
        last_cal_name = f"calibration_{len(all_cal_blocks)}" if all_cal_blocks else (cal_sheets[-1] if cal_sheets else None)
        last_cal_succ = np.nan
        last_cal_mean_conf = np.nan

        if all_cal_blocks:
            last_fld, last_blk = all_cal_blocks[-1]
            c_vals = pd.to_numeric(last_blk["maxConfidence"], errors="coerce")
            last_cal_mean_conf = float(c_vals.mean())
            last_cal_succ = int((c_vals >= 0.999).sum())
        elif last_cal_name and last_cal_name in xls.sheet_names:
            df_c = pd.read_excel(xls, sheet_name=last_cal_name)
            succ_r = df_c[df_c.iloc[:, 0].astype(str).str.strip().str.lower() == "maxconfidence_success_count"]
            if not succ_r.empty and pd.notna(succ_r.iloc[0, 1]):
                last_cal_succ = int(float(succ_r.iloc[0, 1]))

        mean_v_cl = float(np.mean(vise_cl)) if vise_cl else np.nan
        mean_v_cs = float(np.mean(vise_cs)) if vise_cs else np.nan
        mean_v_at = float(np.mean(vise_at)) if vise_at else np.nan

        mean_o_cl = float(np.mean(all_cl)) if all_cl else np.nan
        mean_o_cs = float(np.mean(all_cs)) if all_cs else np.nan
        mean_o_at = float(np.mean(all_at)) if all_at else np.nan

        # Standard cognitive tasks metrics (SART, Stroop, Arithmetic)
        cog_metrics = _parse_cognitive_tasks(xls, cl_bm, cs_bm, at_bm)

        subjects_data.append({
            "subject": rec,
            "display": display_name,
            "is_split": is_split,
            "all_recs": all_recs,
            "mean_task_duration": mean_task_duration,
            "mean_action_duration": mean_action_duration,
            "total_errors": total_errors,
            "mean_errors": mean_errors,
            "vise_details": vise_details,
            "last_cal_name": last_cal_name,
            "last_cal_succ": last_cal_succ,
            "last_cal_mean_conf": last_cal_mean_conf,
            "vise_cl": mean_v_cl,
            "vise_cs": mean_v_cs,
            "vise_at": mean_v_at,
            "overall_cl": mean_o_cl,
            "overall_cs": mean_o_cs,
            "overall_at": mean_o_at,
            "sart_rt": cog_metrics["sart"]["rt"],
            "sart_err": cog_metrics["sart"]["err"],
            "sart_cl": cog_metrics["sart"]["cl"],
            "sart_cs": cog_metrics["sart"]["cs"],
            "sart_at": cog_metrics["sart"]["at"],
            "stroop_rt": cog_metrics["stroop"]["rt"],
            "stroop_err": cog_metrics["stroop"]["err"],
            "stroop_cl": cog_metrics["stroop"]["cl"],
            "stroop_cs": cog_metrics["stroop"]["cs"],
            "stroop_at": cog_metrics["stroop"]["at"],
            "arithmetic_rt": cog_metrics["arithmetic"]["rt"],
            "arithmetic_err": cog_metrics["arithmetic"]["err"],
            "arithmetic_cl": cog_metrics["arithmetic"]["cl"],
            "arithmetic_cs": cog_metrics["arithmetic"]["cs"],
            "arithmetic_at": cog_metrics["arithmetic"]["at"],
        })

    if not subjects_data:
        print("[WARNING] No subjects could be processed.")
        return None, (cl_bm, cs_bm, at_bm)

    return pd.DataFrame(subjects_data), (cl_bm, cs_bm, at_bm)


def run_subject_extremes_summary(results_root=None, records_root=None):
    """
    Main entrypoint for Option 9: identify outlier subjects across task duration,
    assembly errors, calibration performance, cognitive variations, and standard
    cognitive tests (Stroop, SART, Arithmetic: RT, errors, and cognitive variations).
    Saves a formatted report to RESULTS/subject_extremes_summary.txt.
    """
    results_root = Path(results_root or _get_recordings_root())
    if not results_root.is_dir():
        results_root = Path(RESULTS_DIR)

    df_cohort, (cl_bm, cs_bm, at_bm) = build_cohort_dataframe(results_root, records_root, verbose=True)
    if df_cohort is None or df_cohort.empty:
        return

    # =========================================================================
    # BUILD REPORT STRING
    # =========================================================================
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    lines.append("=" * 80)
    lines.append("        REPORT SOGGETTI ESTREMI / OUTLIER - ANALISI SPERIMENTALE")
    lines.append("=" * 80)
    lines.append(f"Data generazione : {now_str}")
    lines.append(f"Cartella dati    : {results_root.resolve()}")
    lines.append(f"Soggetti validi  : {len(df_cohort)}")
    lines.append(f"Biomarcatori     : Carico Cognitivo (CL) = {cl_bm}")
    lines.append(f"                   Stress Cognitivo (CS) = {cs_bm}")
    lines.append(f"                   Attenzione       (AT) = {at_bm}")
    if df_cohort["is_split"].any():
        split_desc = ", ".join([f"{r['subject']} (include rec {'; '.join(r['all_recs'])})" for _, r in df_cohort[df_cohort["is_split"]].iterrows()])
        lines.append(f"Sessioni split   : {split_desc}")
    lines.append("-" * 80)
    lines.append("")

    # -------------------------------------------------------------------------
    # 1. TEMPO MEDIO DI COMPLETAMENTO TASK DI ASSEMBLAGGIO PIÙ ALTO
    # -------------------------------------------------------------------------
    lines.append("1. TEMPO MEDIO DI COMPLETAMENTO TASK DI ASSEMBLAGGIO PIÙ ALTO")
    lines.append("   (Vise Challenge - assemblaggio del morsetto)")
    lines.append("-" * 80)

    df_valid_time = df_cohort.dropna(subset=["mean_task_duration"]).sort_values(
        by="mean_task_duration", ascending=False
    )

    if not df_valid_time.empty:
        top_time_val = df_valid_time["mean_task_duration"].max()
        top_time_subs = df_valid_time[df_valid_time["mean_task_duration"] == top_time_val]

        for _, r in top_time_subs.iterrows():
            lines.append(f"   * SOGGETTO ELETTO : {r['display']}")
            lines.append(f"     - Tempo medio totale per task : {r['mean_task_duration']:.2f} s")
            lines.append(f"     - Durata media singola azione : {r['mean_action_duration']:.2f} s")
            if r["vise_details"]:
                d_str = ", ".join([f"{vd['sheet']}: {vd['task_duration']:.2f}s" for vd in r["vise_details"] if pd.notna(vd['task_duration'])])
                lines.append(f"     - Dettaglio sessioni          : {d_str}")
            lines.append("")

        lines.append("   Classifica decrescente (Tempo di completamento task):")
        lines.append(f"   {'Pos':<4} {'Soggetto':<40} {'Tempo Task (s)':<16} {'Durata Azione (s)':<18}")
        lines.append("   " + "-" * 78)
        for rank, (_, r) in enumerate(df_valid_time.iterrows(), start=1):
            lines.append(f"   {rank:<4} {r['display']:<40} {r['mean_task_duration']:<16.2f} {r['mean_action_duration']:<18.2f}")
    else:
        lines.append("   [Dati non disponibili per questa metrica]")
    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 2. MAGGIOR NUMERO DI ERRORI COMMESSI DURANTE TASK DI ASSEMBLAGGIO
    # -------------------------------------------------------------------------
    lines.append("2. MAGGIOR NUMERO DI ERRORI COMMESSI DURANTE TASK DI ASSEMBLAGGIO")
    lines.append("   (Somma degli errori 'wrong_selections' nei Vise Challenge)")
    lines.append("-" * 80)

    df_err_sorted = df_cohort.sort_values(by=["total_errors", "mean_errors"], ascending=False)
    max_err_val = df_cohort["total_errors"].max()
    top_err_subs = df_cohort[df_cohort["total_errors"] == max_err_val]

    if max_err_val > 0:
        lines.append(f"   * SOGGETTI A PARITÀ DI MASSIMO ({max_err_val} errore/i totali):")
        for _, r in top_err_subs.iterrows():
            d_err = ", ".join([f"{vd['sheet']}: {vd['errors']}" for vd in r["vise_details"]])
            lines.append(f"     - {r['display']:<38} (Media: {r['mean_errors']:.2f} err/task, Dettaglio: {d_err})")
    else:
        lines.append("   * Nessun soggetto ha commesso errori durante i task di assemblaggio (tutti 0).")

    lines.append("")
    lines.append("   Classifica decrescente (Errori commessi):")
    lines.append(f"   {'Pos':<4} {'Soggetto':<40} {'Errori Totali':<16} {'Errori / Task':<16}")
    lines.append("   " + "-" * 76)
    for rank, (_, r) in enumerate(df_err_sorted.iterrows(), start=1):
        lines.append(f"   {rank:<4} {r['display']:<40} {r['total_errors']:<16} {r['mean_errors']:<16.2f}")
    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 3. NUMERO PIÙ BASSO DI MAXCONFIDENCE RAGGIUNTA DURANTE L'ULTIMA CALIBRAZIONE
    # -------------------------------------------------------------------------
    lines.append("3. NUMERO PIÙ BASSO DI MAXCONFIDENCE RAGGIUNTA DURANTE L'ULTIMA CALIBRAZIONE")
    lines.append("   (Conteggio di trial a target 'maxConfidence >= 0.999' nell'ultima sessione)")
    lines.append("-" * 80)

    df_valid_cal = df_cohort.dropna(subset=["last_cal_succ"]).sort_values(
        by=["last_cal_succ", "last_cal_mean_conf"], ascending=[True, True]
    )

    if not df_valid_cal.empty:
        min_succ_val = df_valid_cal["last_cal_succ"].min()
        min_succ_subs = df_valid_cal[df_valid_cal["last_cal_succ"] == min_succ_val]

        for _, r in min_succ_subs.iterrows():
            conf_str = f"{r['last_cal_mean_conf']:.4f}" if pd.notna(r['last_cal_mean_conf']) else "N/D"
            lines.append(f"   * SOGGETTO ELETTO : {r['display']}")
            lines.append(f"     - Ultima calibrazione          : {r['last_cal_name']}")
            lines.append(f"     - Successi maxConfidence (>=0.999): {int(r['last_cal_succ'])} su 12 trial")
            lines.append(f"     - Confidenza media raggiunta   : {conf_str}")
            lines.append("")

        lines.append("   Classifica crescente (Minor numero di successi / Confidenza):")
        lines.append(f"   {'Pos':<4} {'Soggetto':<40} {'Ultima Calib':<16} {'Successi (<=12)':<18} {'Conf. Media':<14}")
        lines.append("   " + "-" * 88)
        for rank, (_, r) in enumerate(df_valid_cal.iterrows(), start=1):
            conf_str = f"{r['last_cal_mean_conf']:.4f}" if pd.notna(r['last_cal_mean_conf']) else "N/D"
            lines.append(f"   {rank:<4} {r['display']:<40} {str(r['last_cal_name']):<16} {int(r['last_cal_succ']):<18} {conf_str:<14}")
    else:
        lines.append("   [Dati non disponibili per questa metrica]")
    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 4. VARIAZIONI MEDIE DI CARICO COGNITIVO, STRESS E ATTENZIONE PIÙ ALTE
    # -------------------------------------------------------------------------
    lines.append("4. VARIAZIONI MEDIE DI CARICO COGNITIVO, STRESS E ATTENZIONE PIÙ ALTE")
    lines.append("   (Valori percentuali medi rispetto alla baseline)")
    lines.append("-" * 80)

    # 4.A Vise Challenge (Assemblaggio)
    lines.append("   A) TASK DI ASSEMBLAGGIO (Vise Challenge):")

    df_v_cl = df_cohort.dropna(subset=["vise_cl"]).sort_values(by="vise_cl", ascending=False)
    df_v_cs = df_cohort.dropna(subset=["vise_cs"]).sort_values(by="vise_cs", ascending=False)
    df_v_at = df_cohort.dropna(subset=["vise_at"]).sort_values(by="vise_at", ascending=False)

    top_v_cl = df_v_cl.iloc[0] if not df_v_cl.empty else None
    top_v_cs = df_v_cs.iloc[0] if not df_v_cs.empty else None
    top_v_at = df_v_at.iloc[0] if not df_v_at.empty else None

    if top_v_cl is not None:
        lines.append(f"      - Carico Cognitivo (CL - {cl_bm}) più alto : {top_v_cl['display']} -> {top_v_cl['vise_cl']:+.2f}%")
    if top_v_cs is not None:
        lines.append(f"      - Stress Cognitivo (CS - {cs_bm}) più alto : {top_v_cs['display']} -> {top_v_cs['vise_cs']:+.2f}%")
    if top_v_at is not None:
        lines.append(f"      - Attenzione       (AT - {at_bm}) più alta : {top_v_at['display']} -> {top_v_at['vise_at']:+.2f}%")

    lines.append("")
    lines.append("      Tabella comparativa Vise Challenge (% rispetto a baseline):")
    lines.append(f"      {'Soggetto':<40} {'CL (Δ%)':<14} {'CS (Δ%)':<14} {'AT (Δ%)':<14}")
    lines.append("      " + "-" * 78)
    for _, r in df_cohort.iterrows():
        s_cl = f"{r['vise_cl']:+.2f}%" if pd.notna(r['vise_cl']) else "N/D"
        s_cs = f"{r['vise_cs']:+.2f}%" if pd.notna(r['vise_cs']) else "N/D"
        s_at = f"{r['vise_at']:+.2f}%" if pd.notna(r['vise_at']) else "N/D"
        lines.append(f"      {r['display']:<40} {s_cl:<14} {s_cs:<14} {s_at:<14}")

    lines.append("")

    # 4.B Overall (Tutti i task)
    lines.append("   B) OVERALL (Media complessiva su tutti i task sperimentali):")

    df_o_cl = df_cohort.dropna(subset=["overall_cl"]).sort_values(by="overall_cl", ascending=False)
    df_o_cs = df_cohort.dropna(subset=["overall_cs"]).sort_values(by="overall_cs", ascending=False)
    df_o_at = df_cohort.dropna(subset=["overall_at"]).sort_values(by="overall_at", ascending=False)

    top_o_cl = df_o_cl.iloc[0] if not df_o_cl.empty else None
    top_o_cs = df_o_cs.iloc[0] if not df_o_cs.empty else None
    top_o_at = df_o_at.iloc[0] if not df_o_at.empty else None

    if top_o_cl is not None:
        lines.append(f"      - Carico Cognitivo (CL - {cl_bm}) più alto : {top_o_cl['display']} -> {top_o_cl['overall_cl']:+.2f}%")
    if top_o_cs is not None:
        lines.append(f"      - Stress Cognitivo (CS - {cs_bm}) più alto : {top_o_cs['display']} -> {top_o_cs['overall_cs']:+.2f}%")
    if top_o_at is not None:
        lines.append(f"      - Attenzione       (AT - {at_bm}) più alta : {top_o_at['display']} -> {top_o_at['overall_at']:+.2f}%")

    lines.append("")
    lines.append("      Tabella comparativa Overall (% rispetto a baseline):")
    lines.append(f"      {'Soggetto':<40} {'CL (Δ%)':<14} {'CS (Δ%)':<14} {'AT (Δ%)':<14}")
    lines.append("      " + "-" * 78)
    for _, r in df_cohort.iterrows():
        s_cl = f"{r['overall_cl']:+.2f}%" if pd.notna(r['overall_cl']) else "N/D"
        s_cs = f"{r['overall_cs']:+.2f}%" if pd.notna(r['overall_cs']) else "N/D"
        s_at = f"{r['overall_at']:+.2f}%" if pd.notna(r['overall_at']) else "N/D"
        lines.append(f"      {r['display']:<40} {s_cl:<14} {s_cs:<14} {s_at:<14}")

    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 5. TEST COGNITIVI STANDARD: TEMPI DI RISPOSTA (MINIMO E MASSIMO)
    # -------------------------------------------------------------------------
    lines.append("5. TEST COGNITIVI STANDARD: TEMPI DI RISPOSTA (MINIMO E MASSIMO)")
    lines.append("   (Tempi medi di reazione in secondi per SART, Stroop, Arithmetic)")
    lines.append("-" * 80)
    for task_code, task_title in [("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic")]:
        c_rt = f"{task_code}_rt"
        min_str = _format_extreme_subjects(df_cohort, c_rt, ascending=True, unit="s", fmt=".2f")
        max_str = _format_extreme_subjects(df_cohort, c_rt, ascending=False, unit="s", fmt=".2f")
        lines.append(f"   * {task_title:<10} - Minimo : {min_str}")
        lines.append(f"     {' ' * 10} - Massimo: {max_str}")
    lines.append("")
    lines.append("   Tabella comparativa Tempi di Risposta (s):")
    lines.append(f"   {'Soggetto':<40} {'SART (s)':<14} {'Stroop (s)':<14} {'Arithmetic (s)':<16}")
    lines.append("   " + "-" * 84)
    for _, r in df_cohort.iterrows():
        s_sart = f"{r['sart_rt']:.2f}" if pd.notna(r['sart_rt']) else "N/D"
        s_strp = f"{r['stroop_rt']:.2f}" if pd.notna(r['stroop_rt']) else "N/D"
        s_arith = f"{r['arithmetic_rt']:.2f}" if pd.notna(r['arithmetic_rt']) else "N/D"
        lines.append(f"   {r['display']:<40} {s_sart:<14} {s_strp:<14} {s_arith:<16}")
    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 6. TEST COGNITIVI STANDARD: ERRORI COMMESSI (MINIMO E MASSIMO)
    # -------------------------------------------------------------------------
    lines.append("6. TEST COGNITIVI STANDARD: ERRORI COMMESSI (MINIMO E MASSIMO)")
    lines.append("   (Numero totale di risposte errate in SART, Stroop, Arithmetic)")
    lines.append("-" * 80)
    for task_code, task_title in [("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic")]:
        c_err = f"{task_code}_err"
        min_str = _format_extreme_subjects(df_cohort, c_err, ascending=True, unit="err", fmt="d")
        max_str = _format_extreme_subjects(df_cohort, c_err, ascending=False, unit="err", fmt="d")
        lines.append(f"   * {task_title:<10} - Minimo : {min_str}")
        lines.append(f"     {' ' * 10} - Massimo: {max_str}")
    lines.append("")
    lines.append("   Tabella comparativa Errori commessi:")
    lines.append(f"   {'Soggetto':<40} {'SART':<14} {'Stroop':<14} {'Arithmetic':<16}")
    lines.append("   " + "-" * 84)
    for _, r in df_cohort.iterrows():
        s_sart = f"{int(r['sart_err'])}" if pd.notna(r['sart_err']) else "N/D"
        s_strp = f"{int(r['stroop_err'])}" if pd.notna(r['stroop_err']) else "N/D"
        s_arith = f"{int(r['arithmetic_err'])}" if pd.notna(r['arithmetic_err']) else "N/D"
        lines.append(f"   {r['display']:<40} {s_sart:<14} {s_strp:<14} {s_arith:<16}")
    lines.append("")
    lines.append("")

    # -------------------------------------------------------------------------
    # 7. TEST COGNITIVI STANDARD: VALORI COGNITIVI MEDI (MINIMO E MASSIMO)
    # -------------------------------------------------------------------------
    lines.append("7. TEST COGNITIVI STANDARD: VALORI COGNITIVI MEDI (MINIMO E MASSIMO)")
    lines.append("   (Variazioni percentuali medie rispetto alla baseline per CL, CS, AT)")
    lines.append("-" * 80)

    # 7.A Carico Cognitivo
    lines.append(f"   A) CARICO COGNITIVO (CL - {cl_bm}):")
    for task_code, task_title in [("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic")]:
        c_cl = f"{task_code}_cl"
        min_str = _format_extreme_subjects(df_cohort, c_cl, ascending=True, unit="%", fmt="+.2f")
        max_str = _format_extreme_subjects(df_cohort, c_cl, ascending=False, unit="%", fmt="+.2f")
        lines.append(f"      * {task_title:<10} - Minimo : {min_str}")
        lines.append(f"        {' ' * 10} - Massimo: {max_str}")
    lines.append("")
    lines.append("      Tabella comparativa Carico Cognitivo (CL Δ%):")
    lines.append(f"      {'Soggetto':<40} {'SART (Δ%)':<14} {'Stroop (Δ%)':<14} {'Arithmetic (Δ%)':<16}")
    lines.append("      " + "-" * 84)
    for _, r in df_cohort.iterrows():
        s_sart = f"{r['sart_cl']:+.2f}%" if pd.notna(r['sart_cl']) else "N/D"
        s_strp = f"{r['stroop_cl']:+.2f}%" if pd.notna(r['stroop_cl']) else "N/D"
        s_arith = f"{r['arithmetic_cl']:+.2f}%" if pd.notna(r['arithmetic_cl']) else "N/D"
        lines.append(f"      {r['display']:<40} {s_sart:<14} {s_strp:<14} {s_arith:<16}")
    lines.append("")

    # 7.B Stress Cognitivo
    lines.append(f"   B) STRESS COGNITIVO (CS - {cs_bm}):")
    for task_code, task_title in [("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic")]:
        c_cs = f"{task_code}_cs"
        min_str = _format_extreme_subjects(df_cohort, c_cs, ascending=True, unit="%", fmt="+.2f")
        max_str = _format_extreme_subjects(df_cohort, c_cs, ascending=False, unit="%", fmt="+.2f")
        lines.append(f"      * {task_title:<10} - Minimo : {min_str}")
        lines.append(f"        {' ' * 10} - Massimo: {max_str}")
    lines.append("")
    lines.append("      Tabella comparativa Stress Cognitivo (CS Δ%):")
    lines.append(f"      {'Soggetto':<40} {'SART (Δ%)':<14} {'Stroop (Δ%)':<14} {'Arithmetic (Δ%)':<16}")
    lines.append("      " + "-" * 84)
    for _, r in df_cohort.iterrows():
        s_sart = f"{r['sart_cs']:+.2f}%" if pd.notna(r['sart_cs']) else "N/D"
        s_strp = f"{r['stroop_cs']:+.2f}%" if pd.notna(r['stroop_cs']) else "N/D"
        s_arith = f"{r['arithmetic_cs']:+.2f}%" if pd.notna(r['arithmetic_cs']) else "N/D"
        lines.append(f"      {r['display']:<40} {s_sart:<14} {s_strp:<14} {s_arith:<16}")
    lines.append("")

    # 7.C Attenzione
    lines.append(f"   C) ATTENZIONE (AT - {at_bm}):")
    for task_code, task_title in [("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic")]:
        c_at = f"{task_code}_at"
        min_str = _format_extreme_subjects(df_cohort, c_at, ascending=True, unit="%", fmt="+.2f")
        max_str = _format_extreme_subjects(df_cohort, c_at, ascending=False, unit="%", fmt="+.2f")
        lines.append(f"      * {task_title:<10} - Minimo : {min_str}")
        lines.append(f"        {' ' * 10} - Massimo: {max_str}")
    lines.append("")
    lines.append("      Tabella comparativa Attenzione (AT Δ%):")
    lines.append(f"      {'Soggetto':<40} {'SART (Δ%)':<14} {'Stroop (Δ%)':<14} {'Arithmetic (Δ%)':<16}")
    lines.append("      " + "-" * 84)
    for _, r in df_cohort.iterrows():
        s_sart = f"{r['sart_at']:+.2f}%" if pd.notna(r['sart_at']) else "N/D"
        s_strp = f"{r['stroop_at']:+.2f}%" if pd.notna(r['stroop_at']) else "N/D"
        s_arith = f"{r['arithmetic_at']:+.2f}%" if pd.notna(r['arithmetic_at']) else "N/D"
        lines.append(f"      {r['display']:<40} {s_sart:<14} {s_strp:<14} {s_arith:<16}")
    lines.append("")
    lines.append("")

    lines.append("=" * 80)
    lines.append("                       QUADRO DI SINTESI DEI SOGGETTI OUTLIER")
    lines.append("=" * 80)
    s_top_time = ", ".join(top_time_subs['display'].tolist()) if not top_time_subs.empty else "N/D"
    t_val_str = f"{top_time_val:.2f} s" if not df_valid_time.empty else "N/D"
    lines.append(f"1. Tempo medio completamento assemblaggio più alto : {s_top_time} ({t_val_str})")

    if max_err_val > 0:
        tied_names = ", ".join(top_err_subs["display"].tolist())
        lines.append(f"2. Maggior numero di errori in assemblaggio        : {tied_names} ({max_err_val} err)")
    else:
        lines.append("2. Maggior numero di errori in assemblaggio        : Nessun errore registrato (0)")

    s_min_succ = ", ".join(min_succ_subs['display'].tolist()) if not min_succ_subs.empty else "N/D"
    s_succ_str = f"{int(min_succ_val)}/12 successi (conf. {min_succ_subs.iloc[0]['last_cal_mean_conf']:.4f})" if not df_valid_cal.empty else "N/D"
    lines.append(f"3. Minor confidenza / successi in calibrazione    : {s_min_succ} ({s_succ_str})")

    v_cl_str = f"{top_v_cl['display']} ({top_v_cl['vise_cl']:+.2f}%)" if top_v_cl is not None else "N/D"
    v_cs_str = f"{top_v_cs['display']} ({top_v_cs['vise_cs']:+.2f}%)" if top_v_cs is not None else "N/D"
    v_at_str = f"{top_v_at['display']} ({top_v_at['vise_at']:+.2f}%)" if top_v_at is not None else "N/D"
    lines.append("4. Picchi cognitivi in assemblaggio (Vise)")
    lines.append(f"   - Carico Cognitivo (CL) più alto                : {v_cl_str}")
    lines.append(f"   - Stress Cognitivo (CS) più alto                : {v_cs_str}")
    lines.append(f"   - Attenzione       (AT) più alta                : {v_at_str}")

    # 5. Tempi di risposta test cognitivi
    lines.append("5. Test cognitivi standard: Tempi di risposta")
    lines.append(f"   - SART        : Min = {_format_summary_item(df_cohort, 'sart_rt', True, 's', '.2f')} | Max = {_format_summary_item(df_cohort, 'sart_rt', False, 's', '.2f')}")
    lines.append(f"   - Stroop      : Min = {_format_summary_item(df_cohort, 'stroop_rt', True, 's', '.2f')} | Max = {_format_summary_item(df_cohort, 'stroop_rt', False, 's', '.2f')}")
    lines.append(f"   - Arithmetic  : Min = {_format_summary_item(df_cohort, 'arithmetic_rt', True, 's', '.2f')} | Max = {_format_summary_item(df_cohort, 'arithmetic_rt', False, 's', '.2f')}")

    # 6. Errori commessi test cognitivi
    lines.append("6. Test cognitivi standard: Errori commessi")
    lines.append(f"   - SART        : Min = {_format_summary_item(df_cohort, 'sart_err', True, 'err', 'd')} | Max = {_format_summary_item(df_cohort, 'sart_err', False, 'err', 'd')}")
    lines.append(f"   - Stroop      : Min = {_format_summary_item(df_cohort, 'stroop_err', True, 'err', 'd')} | Max = {_format_summary_item(df_cohort, 'stroop_err', False, 'err', 'd')}")
    lines.append(f"   - Arithmetic  : Min = {_format_summary_item(df_cohort, 'arithmetic_err', True, 'err', 'd')} | Max = {_format_summary_item(df_cohort, 'arithmetic_err', False, 'err', 'd')}")

    # 7. Valori cognitivi medi test cognitivi
    lines.append("7. Test cognitivi standard: Valori cognitivi medi")
    lines.append("   - Carico Cognitivo (CL)")
    lines.append(f"     * SART      : Min = {_format_summary_item(df_cohort, 'sart_cl', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'sart_cl', False, '%', '+.2f')}")
    lines.append(f"     * Stroop    : Min = {_format_summary_item(df_cohort, 'stroop_cl', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'stroop_cl', False, '%', '+.2f')}")
    lines.append(f"     * Arithmetic: Min = {_format_summary_item(df_cohort, 'arithmetic_cl', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'arithmetic_cl', False, '%', '+.2f')}")
    lines.append("   - Stress Cognitivo (CS)")
    lines.append(f"     * SART      : Min = {_format_summary_item(df_cohort, 'sart_cs', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'sart_cs', False, '%', '+.2f')}")
    lines.append(f"     * Stroop    : Min = {_format_summary_item(df_cohort, 'stroop_cs', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'stroop_cs', False, '%', '+.2f')}")
    lines.append(f"     * Arithmetic: Min = {_format_summary_item(df_cohort, 'arithmetic_cs', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'arithmetic_cs', False, '%', '+.2f')}")
    lines.append("   - Attenzione (AT)")
    lines.append(f"     * SART      : Min = {_format_summary_item(df_cohort, 'sart_at', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'sart_at', False, '%', '+.2f')}")
    lines.append(f"     * Stroop    : Min = {_format_summary_item(df_cohort, 'stroop_at', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'stroop_at', False, '%', '+.2f')}")
    lines.append(f"     * Arithmetic: Min = {_format_summary_item(df_cohort, 'arithmetic_at', True, '%', '+.2f')} | Max = {_format_summary_item(df_cohort, 'arithmetic_at', False, '%', '+.2f')}")
    lines.append("=" * 80)

    report_text = "\n".join(lines)

    # Save to RESULTS/subject_extremes_summary.txt
    out_txt_file = results_root / "subject_extremes_summary.txt"
    out_txt_file.write_text(report_text, encoding="utf-8")
    print(f"\n[OK] Report saved successfully to: {out_txt_file}")

    # Also print directly to terminal
    print("\n" + report_text + "\n")


if __name__ == "__main__":
    run_subject_extremes_summary()
