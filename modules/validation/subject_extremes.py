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
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from .utils import RESULTS_DIR, _get_recordings_root, _find_subject_records_dir
from .variation_evaluation import _parse_delimited_blocks, run_variation_evaluation
from modules.processing.data_loader import DataManager
from ..logging_utils import debug, info, warning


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
                except (ValueError, TypeError) as e:
                    debug(f"valore non numerico per {v_key}, letto come NaN: {val1!r} ({e})")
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
                except (ValueError, TypeError) as e:
                    debug(f"valore non numerico per {k}, letto come NaN: {val1!r} ({e})")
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


def _metric_value(df, metric_name):
    """Il valore di una metrica in un foglio di ``variations.xlsx``, o NaN.

    Ogni foglio ha il nome della metrica nella prima colonna e il valore nella
    seconda. Il confronto ignora spazi e maiuscole. Lo stesso schema era
    riscritto a mano una dozzina di volte dentro ``build_cohort_dataframe``.
    """
    m_col, val_col = df.columns[0], df.columns[1]
    rows = df[df[m_col].astype(str).str.strip().str.lower() == str(metric_name).lower()]
    if rows.empty or pd.isna(rows.iloc[0][val_col]):
        return np.nan
    return float(rows.iloc[0][val_col])


def _metric_int(df, metric_name, default=0):
    """Come :func:`_metric_value` ma per un conteggio, con un valore di ripiego."""
    value = _metric_value(df, metric_name)
    return default if pd.isna(value) else int(value)


def _resolve_winning_biomarkers(results_root):
    """I tre biomarcatori vincenti letti dal foglio ``closest`` di global.xlsx.

    Se il file manca, o la lettura non riesce, restano i tre di default. Una
    riga assente lascia al suo posto il default corrispondente.
    """
    global_file = results_root / "validation" / "global.xlsx"
    cl_bm, cs_bm, at_bm = DEFAULT_BIOMARKERS
    if not global_file.is_file():
        return cl_bm, cs_bm, at_bm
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
        warning(f"Could not read global.xlsx: {e}")
    return cl_bm, cs_bm, at_bm


def _vise_sheet_metrics(xls, cl_bm, cs_bm, at_bm):
    """Durate, errori e variazioni cognitive dei fogli ``visechallenge_*``.

    La durata totale di un task vale quattro volte la durata di una singola
    azione, perche` l'assemblaggio del morsetto si compone di quattro azioni.

    Returns:
        dict: le medie di durata ed errori, il dettaglio per foglio e le tre
        liste di variazioni cognitive dei soli task di assemblaggio.
    """
    vise_sheets = sorted([s for s in xls.sheet_names if s.startswith("visechallenge_")])
    task_durs, action_durs, task_errs, vise_details = [], [], [], []
    vise_cl, vise_cs, vise_at = [], [], []

    for vs in vise_sheets:
        df_v = pd.read_excel(xls, sheet_name=vs)

        e_val = _metric_int(df_v, "wrong_selections")
        task_errs.append(e_val)

        act_d = _metric_value(df_v, "action_duration")
        if pd.notna(act_d):
            action_durs.append(act_d)
            tot_d = act_d * 4.0
            task_durs.append(tot_d)
        else:
            act_d, tot_d = np.nan, np.nan

        v_cl_val = _metric_value(df_v, cl_bm)
        v_cs_val = _metric_value(df_v, cs_bm)
        v_at_val = _metric_value(df_v, at_bm)

        for value, bucket in ((v_cl_val, vise_cl), (v_cs_val, vise_cs),
                                (v_at_val, vise_at)):
            if pd.notna(value):
                bucket.append(value)

        vise_details.append({
            "sheet": vs,
            "task_duration": tot_d,
            "action_duration": act_d,
            "errors": e_val,
            "cl": v_cl_val,
            "cs": v_cs_val,
            "at": v_at_val,
        })

    return {
        "mean_task_duration": float(np.mean(task_durs)) if task_durs else np.nan,
        "mean_action_duration": float(np.mean(action_durs)) if action_durs else np.nan,
        "total_errors": sum(task_errs) if task_errs else 0,
        "mean_errors": float(np.mean(task_errs)) if task_errs else 0.0,
        "vise_details": vise_details,
        "vise_cl": float(np.mean(vise_cl)) if vise_cl else np.nan,
        "vise_cs": float(np.mean(vise_cs)) if vise_cs else np.nan,
        "vise_at": float(np.mean(vise_at)) if vise_at else np.nan,
    }


def _overall_cognitive_variations(xls, cl_bm, cs_bm, at_bm):
    """Le variazioni cognitive medie su tutti i task, baseline esclusa.

    Il foglio ``cognitive_task`` contiene piu` righe per lo stesso biomarcatore
    (una per test), quindi vanno raccolte tutte; i fogli di calibrazione e di
    assemblaggio ne hanno una sola, quindi si prende la prima.

    Returns:
        tuple: le tre medie, nell'ordine CL, CS, AT.
    """
    all_cl, all_cs, all_at = [], [], []
    for s in xls.sheet_names:
        if s == "baseline":
            continue
        df_s = pd.read_excel(xls, sheet_name=s)

        if s == "cognitive_task":
            m_col, val_col = df_s.columns[0], df_s.columns[1]
            for _, row in df_s.iterrows():
                k = str(row[m_col]).strip().lower()
                if k == cl_bm.lower() and pd.notna(row[val_col]):
                    all_cl.append(float(row[val_col]))
                elif k == cs_bm.lower() and pd.notna(row[val_col]):
                    all_cs.append(float(row[val_col]))
                elif k == at_bm.lower() and pd.notna(row[val_col]):
                    all_at.append(float(row[val_col]))
        elif s.startswith("calibration_") or s.startswith("visechallenge_"):
            for metric, bucket in ((cl_bm, all_cl), (cs_bm, all_cs),
                                     (at_bm, all_at)):
                value = _metric_value(df_s, metric)
                if pd.notna(value):
                    bucket.append(value)

    return (float(np.mean(all_cl)) if all_cl else np.nan,
            float(np.mean(all_cs)) if all_cs else np.nan,
            float(np.mean(all_at)) if all_at else np.nan)


def _last_calibration_stats(xls, folders):
    """Nome, successi e confidenza media dell'ultima calibrazione del soggetto.

    I blocchi vengono presi dai CSV di calibrazione di tutte le cartelle di
    registrazione associate, cosi` le sessioni divise contano come una. Se non
    c'e` nessun CSV si ripiega sul foglio di calibrazione piu` recente dentro
    ``variations.xlsx``, dal quale si ricava il solo conteggio dei successi.
    """
    all_cal_blocks = []
    for fld in folders:
        cal_csv = Path(fld) / "nextmind_calibration_results.csv"
        if cal_csv.is_file():
            try:
                blks = _parse_delimited_blocks(cal_csv)
                for b in blks:
                    if "maxConfidence" in b.columns:
                        all_cal_blocks.append((Path(fld).name, b))
            except Exception as e:
                warning(f"lettura dei blocchi di calibrazione non riuscita: {e}")

    cal_sheets = sorted([s for s in xls.sheet_names if s.startswith("calibration_")])
    last_cal_name = (f"calibration_{len(all_cal_blocks)}" if all_cal_blocks
                     else (cal_sheets[-1] if cal_sheets else None))
    last_cal_succ = np.nan
    last_cal_mean_conf = np.nan

    if all_cal_blocks:
        _, last_blk = all_cal_blocks[-1]
        c_vals = pd.to_numeric(last_blk["maxConfidence"], errors="coerce")
        last_cal_mean_conf = float(c_vals.mean())
        last_cal_succ = int((c_vals >= 0.999).sum())
    elif last_cal_name and last_cal_name in xls.sheet_names:
        df_c = pd.read_excel(xls, sheet_name=last_cal_name)
        succ_r = df_c[df_c.iloc[:, 0].astype(str).str.strip().str.lower() == "maxconfidence_success_count"]
        if not succ_r.empty and pd.notna(succ_r.iloc[0, 1]):
            last_cal_succ = int(float(succ_r.iloc[0, 1]))

    return last_cal_name, last_cal_succ, last_cal_mean_conf


def _flatten_cognitive_metrics(cog_metrics):
    """Appiattisce le metriche dei test in colonne ``<task>_<metrica>``."""
    flat = {}
    for task_code, _ in _STANDARD_TASKS:
        for field in ("rt", "err", "cl", "cs", "at"):
            flat[f"{task_code}_{field}"] = cog_metrics[task_code][field]
    return flat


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
        warning("No valid subject recordings found in RESULTS.")
        return None, DEFAULT_BIOMARKERS

    # Check if variations.xlsx is present for recordings; if missing, generate it
    missing_vars = [r for r in recordings if not (results_root / r / "variations.xlsx").is_file()]
    if missing_vars:
        info(f"variations.xlsx missing for {len(missing_vars)} subject(s). Generating variations...")
        try:
            run_variation_evaluation()
        except Exception as e:
            warning(f"Could not run variation evaluation: {e}")

    # Determine winning biomarkers from global.xlsx (closest sheet)
    cl_bm, cs_bm, at_bm = _resolve_winning_biomarkers(results_root)

    if verbose:
        info(f"Analyzed biomarkers: Cognitive Load = {cl_bm}, Cognitive Stress = {cs_bm}, Attention = {at_bm}")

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
        vise = _vise_sheet_metrics(xls, cl_bm, cs_bm, at_bm)

        # Overall cognitive variations (across all tasks except baseline)
        mean_o_cl, mean_o_cs, mean_o_at = _overall_cognitive_variations(
            xls, cl_bm, cs_bm, at_bm)

        # 3. Last calibration maxConfidence across all associated recording folders
        last_cal_name, last_cal_succ, last_cal_mean_conf = \
            _last_calibration_stats(xls, folders)

        # Standard cognitive tasks metrics (SART, Stroop, Arithmetic)
        cog_metrics = _parse_cognitive_tasks(xls, cl_bm, cs_bm, at_bm)

        # L'ordine delle chiavi decide l'ordine delle colonne del DataFrame:
        # va tenuto quello originale.
        row = {
            "subject": rec,
            "display": display_name,
            "is_split": is_split,
            "all_recs": all_recs,
            "mean_task_duration": vise["mean_task_duration"],
            "mean_action_duration": vise["mean_action_duration"],
            "total_errors": vise["total_errors"],
            "mean_errors": vise["mean_errors"],
            "vise_details": vise["vise_details"],
            "last_cal_name": last_cal_name,
            "last_cal_succ": last_cal_succ,
            "last_cal_mean_conf": last_cal_mean_conf,
            "vise_cl": vise["vise_cl"],
            "vise_cs": vise["vise_cs"],
            "vise_at": vise["vise_at"],
            "overall_cl": mean_o_cl,
            "overall_cs": mean_o_cs,
            "overall_at": mean_o_at,
        }
        row.update(_flatten_cognitive_metrics(cog_metrics))
        subjects_data.append(row)

    if not subjects_data:
        warning("No subjects could be processed.")
        return None, (cl_bm, cs_bm, at_bm)

    return pd.DataFrame(subjects_data), (cl_bm, cs_bm, at_bm)



#: Formattatori di cella usati dalle tabelle comparative.
#: Ricevono un valore non nullo e restituiscono la stringa da stampare.
_PERCENT = lambda v: f"{v:+.2f}%"   # noqa: E731
_SECONDS = lambda v: f"{v:.2f}"         # noqa: E731
_INTEGER = lambda v: f"{int(v)}"         # noqa: E731


def _append_comparison_table(lines, df_cohort, title, columns,
                             row_width, indent="   "):
    """Aggiunge al report una tabella con una riga per soggetto.

    Lo schema era ripetuto sette volte quasi identico dentro
    ``run_subject_extremes_summary``: titolo, riga di intestazione con la
    colonna del soggetto larga 40, riga di trattini, e una riga per soggetto
    con i valori formattati oppure ``N/D`` se mancanti.

    Args:
        lines: la lista di righe del report, modificata sul posto.
        df_cohort: il DataFrame della coorte. Serve la colonna ``display`` con
            il nome del soggetto, piu` le colonne indicate in ``columns``.
        title: la riga di titolo, senza rientro.
        columns: lista di quadruple ``(intestazione, nome_colonna, larghezza,
            render)``. ``render`` e` una funzione che riceve il valore e
            restituisce la stringa; viene chiamata solo sui valori non nulli.
        row_width: quanti trattini mettere nella riga separatrice. Non viene
            calcolato dalle larghezze perche` nel report originale i valori
            erano scelti a mano e diversi da tabella a tabella.
        indent: gli spazi davanti a ogni riga, tre o sei.
    """
    lines.append(f"{indent}{title}")
    headers = " ".join(f"{h:<{w}}" for h, _, w, _ in columns)
    lines.append(f"{indent}{'Soggetto':<40} {headers}")
    lines.append(indent + "-" * row_width)
    for _, r in df_cohort.iterrows():
        cells = " ".join(
            f"{(render(r[col]) if pd.notna(r[col]) else 'N/D'):<{w}}"
            for _, col, w, render in columns)
        lines.append(f"{indent}{r['display']:<40} {cells}")

#: I tre test cognitivi standard: il codice usato nei nomi di colonna e il
#: nome con cui compaiono nel report.
_STANDARD_TASKS = (("sart", "SART"), ("stroop", "Stroop"),
                   ("arithmetic", "Arithmetic"))


def _append_min_max_per_task(lines, df_cohort, suffix, unit, fmt, indent="   "):
    """Per ognuno dei tre test standard scrive il soggetto minimo e il massimo.

    Lo stesso ciclo serviva cinque sezioni del report: tempi di risposta,
    errori e le tre variazioni cognitive.

    Args:
        lines: la lista di righe del report, modificata sul posto.
        df_cohort: la tabella di coorte.
        suffix: il suffisso del nome di colonna, per esempio ``"rt"`` per
            ``sart_rt``, ``stroop_rt`` e ``arithmetic_rt``.
        unit: l'unita` da scrivere accanto al valore.
        fmt: il formato del numero.
        indent: tre spazi nelle sezioni 5 e 6, sei nelle sottosezioni di 7.
    """
    for task_code, task_title in _STANDARD_TASKS:
        col = f"{task_code}_{suffix}"
        min_str = _format_extreme_subjects(df_cohort, col, ascending=True, unit=unit, fmt=fmt)
        max_str = _format_extreme_subjects(df_cohort, col, ascending=False, unit=unit, fmt=fmt)
        lines.append(f"{indent}* {task_title:<10} - Minimo : {min_str}")
        lines.append(f"{indent}  {' ' * 10} - Massimo: {max_str}")


def _append_report_header(lines, df_cohort, results_root, cl_bm, cs_bm, at_bm):
    """L'intestazione del report: data, cartella, soggetti e biomarcatori."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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


def _section_task_duration(lines, df_cohort):
    """Sezione 1: chi ha impiegato piu` tempo a completare l'assemblaggio.

    Returns:
        dict: ``subjects`` coi nomi dei soggetti eletti e ``value`` col tempo,
        oppure entrambi vuoti se la metrica non e` disponibile. Serve al quadro
        di sintesi in fondo al report.
    """
    lines.append("1. TEMPO MEDIO DI COMPLETAMENTO TASK DI ASSEMBLAGGIO PIÙ ALTO")
    lines.append("   (Vise Challenge - assemblaggio del morsetto)")
    lines.append("-" * 80)

    df_valid_time = df_cohort.dropna(subset=["mean_task_duration"]).sort_values(
        by="mean_task_duration", ascending=False
    )

    elected = {"subjects": None, "value": None}
    if not df_valid_time.empty:
        top_time_val = df_valid_time["mean_task_duration"].max()
        top_time_subs = df_valid_time[df_valid_time["mean_task_duration"] == top_time_val]
        elected = {"subjects": top_time_subs["display"].tolist(),
                  "value": top_time_val}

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
    return elected


def _section_assembly_errors(lines, df_cohort):
    """Sezione 2: chi ha commesso piu` errori durante l'assemblaggio.

    Returns:
        dict: ``subjects`` e ``max`` per il quadro di sintesi.
    """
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
    return {"subjects": top_err_subs["display"].tolist(), "max": max_err_val}


def _section_calibration(lines, df_cohort):
    """Sezione 3: chi ha raggiunto la confidenza massima meno volte.

    Returns:
        dict: ``subjects``, ``min_succ`` e ``conf`` per il quadro di sintesi.
    """
    lines.append("3. NUMERO PIÙ BASSO DI MAXCONFIDENCE RAGGIUNTA DURANTE L'ULTIMA CALIBRAZIONE")
    lines.append("   (Conteggio di trial a target 'maxConfidence >= 0.999' nell'ultima sessione)")
    lines.append("-" * 80)

    df_valid_cal = df_cohort.dropna(subset=["last_cal_succ"]).sort_values(
        by=["last_cal_succ", "last_cal_mean_conf"], ascending=[True, True]
    )

    elected = {"subjects": None, "min_succ": None, "conf": None}
    if not df_valid_cal.empty:
        min_succ_val = df_valid_cal["last_cal_succ"].min()
        min_succ_subs = df_valid_cal[df_valid_cal["last_cal_succ"] == min_succ_val]
        elected = {"subjects": min_succ_subs["display"].tolist(),
                  "min_succ": min_succ_val,
                  "conf": min_succ_subs.iloc[0]["last_cal_mean_conf"]}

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
    return elected


def _top_by(df_cohort, column):
    """Il soggetto col valore piu` alto in una colonna, o None se e` tutta vuota."""
    sorted_rows = df_cohort.dropna(subset=[column]).sort_values(by=column, ascending=False)
    return sorted_rows.iloc[0] if not sorted_rows.empty else None


def _append_cognitive_peaks(lines, df_cohort, prefix, cl_bm, cs_bm, at_bm):
    """Le tre righe col soggetto di picco per CL, CS e AT.

    ``prefix`` e` ``"vise"`` per il solo assemblaggio o ``"overall"`` per la
    media su tutti i task. Restituisce le tre righe della tabella di coorte
    corrispondenti, che servono al quadro di sintesi.
    """
    top = {code: _top_by(df_cohort, f"{prefix}_{code}")
           for code in ("cl", "cs", "at")}
    descriptions = (
        ("cl", f"Carico Cognitivo (CL - {cl_bm}) più alto "),
        ("cs", f"Stress Cognitivo (CS - {cs_bm}) più alto "),
        ("at", f"Attenzione       (AT - {at_bm}) più alta "),
    )
    for code, text in descriptions:
        row = top[code]
        if row is not None:
            lines.append(f"      - {text}: {row['display']} -> {row[f'{prefix}_{code}']:+.2f}%")
    return top


def _section_cognitive_variations(lines, df_cohort, cl_bm, cs_bm, at_bm):
    """Sezione 4: le variazioni cognitive medie piu` alte.

    Returns:
        dict: le tre righe di picco dell'assemblaggio, per il quadro di sintesi.
    """
    lines.append("4. VARIAZIONI MEDIE DI CARICO COGNITIVO, STRESS E ATTENZIONE PIÙ ALTE")
    lines.append("   (Valori percentuali medi rispetto alla baseline)")
    lines.append("-" * 80)

    # 4.A Vise Challenge (Assemblaggio)
    lines.append("   A) TASK DI ASSEMBLAGGIO (Vise Challenge):")
    vise_peaks = _append_cognitive_peaks(lines, df_cohort, "vise", cl_bm, cs_bm, at_bm)

    lines.append("")
    _append_comparison_table(
        lines, df_cohort, "Tabella comparativa Vise Challenge (% rispetto a baseline):",
        [("CL (Δ%)", "vise_cl", 14, _PERCENT),
         ("CS (Δ%)", "vise_cs", 14, _PERCENT),
         ("AT (Δ%)", "vise_at", 14, _PERCENT)], 78, indent="      ")

    lines.append("")

    # 4.B Overall (Tutti i task)
    lines.append("   B) OVERALL (Media complessiva su tutti i task sperimentali):")
    _append_cognitive_peaks(lines, df_cohort, "overall", cl_bm, cs_bm, at_bm)

    lines.append("")
    _append_comparison_table(
        lines, df_cohort, "Tabella comparativa Overall (% rispetto a baseline):",
        [("CL (Δ%)", "overall_cl", 14, _PERCENT),
         ("CS (Δ%)", "overall_cs", 14, _PERCENT),
         ("AT (Δ%)", "overall_at", 14, _PERCENT)], 78, indent="      ")

    lines.append("")
    lines.append("")
    return vise_peaks


def _section_standard_tests(lines, df_cohort, cl_bm, cs_bm, at_bm):
    """Sezioni 5, 6 e 7: tempi di risposta, errori e variazioni dei tre test."""
    lines.append("5. TEST COGNITIVI STANDARD: TEMPI DI RISPOSTA (MINIMO E MASSIMO)")
    lines.append("   (Tempi medi di reazione in secondi per SART, Stroop, Arithmetic)")
    lines.append("-" * 80)
    _append_min_max_per_task(lines, df_cohort, "rt", "s", ".2f")
    lines.append("")
    _append_comparison_table(
        lines, df_cohort, "Tabella comparativa Tempi di Risposta (s):",
        [("SART (s)", "sart_rt", 14, _SECONDS),
         ("Stroop (s)", "stroop_rt", 14, _SECONDS),
         ("Arithmetic (s)", "arithmetic_rt", 16, _SECONDS)], 84)
    lines.append("")
    lines.append("")

    lines.append("6. TEST COGNITIVI STANDARD: ERRORI COMMESSI (MINIMO E MASSIMO)")
    lines.append("   (Numero totale di risposte errate in SART, Stroop, Arithmetic)")
    lines.append("-" * 80)
    _append_min_max_per_task(lines, df_cohort, "err", "err", "d")
    lines.append("")
    _append_comparison_table(
        lines, df_cohort, "Tabella comparativa Errori commessi:",
        [("SART", "sart_err", 14, _INTEGER),
         ("Stroop", "stroop_err", 14, _INTEGER),
         ("Arithmetic", "arithmetic_err", 16, _INTEGER)], 84)
    lines.append("")
    lines.append("")

    lines.append("7. TEST COGNITIVI STANDARD: VALORI COGNITIVI MEDI (MINIMO E MASSIMO)")
    lines.append("   (Variazioni percentuali medie rispetto alla baseline per CL, CS, AT)")
    lines.append("-" * 80)

    subsections = (
        ("A", f"CARICO COGNITIVO (CL - {cl_bm})", "cl",
         "Tabella comparativa Carico Cognitivo (CL Δ%)"),
        ("B", f"STRESS COGNITIVO (CS - {cs_bm})", "cs",
         "Tabella comparativa Stress Cognitivo (CS Δ%)"),
        ("C", f"ATTENZIONE (AT - {at_bm})", "at",
         "Tabella comparativa Attenzione (AT Δ%)"),
    )
    for letter, heading, suffix, table_title in subsections:
        lines.append(f"   {letter}) {heading}:")
        _append_min_max_per_task(lines, df_cohort, suffix, "%", "+.2f",
                                 indent="      ")
        lines.append("")
        _append_comparison_table(
            lines, df_cohort, f"{table_title}:",
            [("SART (Δ%)", f"sart_{suffix}", 14, _PERCENT),
             ("Stroop (Δ%)", f"stroop_{suffix}", 14, _PERCENT),
             ("Arithmetic (Δ%)", f"arithmetic_{suffix}", 16, _PERCENT)], 84,
            indent="      ")
        lines.append("")
    lines.append("")


def _section_outlier_overview(lines, df_cohort, durations, errors, calibration,
                              vise_peaks):
    """Il quadro di sintesi finale, che ripete in breve i soggetti eletti."""
    lines.append("=" * 80)
    lines.append("                       QUADRO DI SINTESI DEI SOGGETTI OUTLIER")
    lines.append("=" * 80)
    s_top_time = ", ".join(durations["subjects"]) if durations["subjects"] else "N/D"
    t_val_str = f"{durations['value']:.2f} s" if durations["value"] is not None else "N/D"
    lines.append(f"1. Tempo medio completamento assemblaggio più alto : {s_top_time} ({t_val_str})")

    if errors["max"] > 0:
        tied_names = ", ".join(errors["subjects"])
        lines.append(f"2. Maggior numero di errori in assemblaggio        : {tied_names} ({errors['max']} err)")
    else:
        lines.append("2. Maggior numero di errori in assemblaggio        : Nessun errore registrato (0)")

    s_min_succ = ", ".join(calibration["subjects"]) if calibration["subjects"] else "N/D"
    s_succ_str = (f"{int(calibration['min_succ'])}/12 successi (conf. {calibration['conf']:.4f})"
                  if calibration["subjects"] else "N/D")
    lines.append(f"3. Minor confidenza / successi in calibrazione    : {s_min_succ} ({s_succ_str})")

    def _peak(code):
        row = vise_peaks[code]
        return (f"{row['display']} ({row[f'vise_{code}']:+.2f}%)"
                if row is not None else "N/D")

    lines.append("4. Picchi cognitivi in assemblaggio (Vise)")
    lines.append(f"   - Carico Cognitivo (CL) più alto                : {_peak('cl')}")
    lines.append(f"   - Stress Cognitivo (CS) più alto                : {_peak('cs')}")
    lines.append(f"   - Attenzione       (AT) più alta                : {_peak('at')}")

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

    lines = []
    _append_report_header(lines, df_cohort, results_root, cl_bm, cs_bm, at_bm)
    durations = _section_task_duration(lines, df_cohort)
    errors = _section_assembly_errors(lines, df_cohort)
    calibration = _section_calibration(lines, df_cohort)
    vise_peaks = _section_cognitive_variations(lines, df_cohort, cl_bm, cs_bm, at_bm)
    _section_standard_tests(lines, df_cohort, cl_bm, cs_bm, at_bm)
    _section_outlier_overview(lines, df_cohort, durations, errors, calibration,
                              vise_peaks)

    report_text = "\n".join(lines)

    # Save to RESULTS/subject_extremes_summary.txt
    out_txt_file = results_root / "subject_extremes_summary.txt"
    out_txt_file.write_text(report_text, encoding="utf-8")
    print(f"\n[OK] Report saved successfully to: {out_txt_file}")

    # Also print directly to terminal
    print("\n" + report_text + "\n")


if __name__ == "__main__":
    run_subject_extremes_summary()
