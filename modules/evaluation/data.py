"""
modules.evaluation.data
=======================
Reading of the data used by ``EVALUATION.py``.

Everything comes from files the pipeline already writes, so the numbers match
the other reports:

- ``RESULTS/subject_extremes_summary.xlsx`` (VALIDATION option 9, regenerated
  when missing): cognitive tests, calibration and Vise sessions, SUS;
- ``RECORDS/forms/``: SUS item answers and demographics;
- ``RECORDS/<rec>/nextmind_calibration_results.csv`` and
  ``nextmind_settings.csv``: calibration trials and NextMind settings, with the
  split sessions merged through ``DataManager.get_subject_recording_folders``;
- ``RESULTS/<rec>/TASK_RECORD/ANALYSIS_RES/*/variations/*_variations.csv``:
  epoch-level baseline variations of the winning biomarkers.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import info, warning
from ..processing.data_loader import DataManager
from ..validation.subject_extremes import (
    OUTPUT_FILENAME as COHORT_FILENAME,
    _read_calibration_csv_blocks,
    _resolve_winning_biomarkers,
    run_subject_extremes_summary,
)
from ..validation.utils import _find_subject_records_dir
from ..validation.variation_evaluation import _parse_delimited_blocks
from .stats import itr_bits_per_min, sus_scores, trend_stats, wolpaw_bits

__all__ = ["load_cohort", "load_calibration_trials", "load_eeg_task_stats", "METRIC_CODES"]

METRIC_CODES = ("CL", "CS", "AT")
COGNITIVE_TESTS = ("SART", "Stroop", "Arithmetic")

#: Task folders of ANALYSIS_RES used for the EEG trends (key -> label).
EEG_TASKS = {"stroop": "Stroop", "sart": "SART", "arithmetic": "Arithmetic",
             "first_cal": "First calibration", "last_cal": "Last calibration",
             "vise_1": "Vise 1", "vise_2": "Vise 2"}


def _subjects_rows(df):
    return df[df["Subject"].astype(str).str.startswith("Sub")].reset_index(drop=True)


def _col(df, prefix):
    """The first column whose name starts with ``prefix``."""
    for c in df.columns:
        if str(c).startswith(prefix):
            return c
    raise KeyError(f"no column starting with {prefix!r}")


def _subject_records_folders(rec, results_root):
    """Ordered RECORDS folders of a RESULTS recording (split sessions merged)."""
    records_dir = _find_subject_records_dir(rec, results_root)
    if records_dir is None:
        return []
    folders, _meta = DataManager.get_subject_recording_folders(str(records_dir), str(records_dir.parent))
    return [Path(f) for f in folders]


def _results_recordings(results_root):
    return {d.name.split("__")[0]: d.name for d in sorted(Path(results_root).iterdir())
            if d.is_dir() and d.name.startswith("Sub") and (d / "TASK_RECORD").is_dir()}


def _forms_file(records_root, pattern):
    hits = sorted((Path(records_root) / "forms").glob(pattern))
    return hits[0] if hits else None


def _read_sus_items(records_root):
    f = _forms_file(records_root, "System Usability*.csv")
    if f is None:
        warning("SUS form not found in RECORDS/forms: sub-scales skipped.")
        return pd.DataFrame()
    raw = pd.read_csv(f)
    raw.index = "Sub" + raw["ID Tester"].astype(str).str.strip()
    items = {}
    for c in raw.columns:
        m = re.match(r"^\s*(\d+)\.", str(c))
        if m:
            items[int(m.group(1))] = pd.to_numeric(raw[c], errors="coerce")
    return pd.DataFrame(items, index=raw.index)


def _read_demographics(records_root):
    f = _forms_file(records_root, "*Demographic*.csv")
    if f is None:
        warning("Demographics form not found in RECORDS/forms: skipped.")
        return pd.DataFrame()
    raw = pd.read_csv(f)
    raw.index = "Sub" + raw["ID Tester"].astype(str).str.strip()

    def yes(prefix):
        return (raw[_col(raw, prefix)].astype(str).str.strip() == "Yes").astype(float)

    freq = {"Never": 0, "Rarely": 1, "Occasionally": 2, "Often": 3, "Always": 4}
    return pd.DataFrame({
        "Age": pd.to_numeric(raw["Age"], errors="coerce"),
        "Knows BCI": yes("Do you know"),
        "Used BCI": yes("Have you ever used"),
        "Visual defect": yes("Do you have any visual"),
        "In-ear headphones use (0-4)": raw[_col(raw, "How often")].map(freq),
    }, index=raw.index)


def _read_settings(folders):
    for fld in folders:
        blocks = _parse_delimited_blocks(fld / "nextmind_settings.csv")
        if blocks and not blocks[0].empty:
            return blocks[0].iloc[0]
    return None


def load_calibration_trials(results_root, records_root, subjects, success_threshold=0.999):
    """Trial-level NextMind calibration results of every subject.

    Returns:
        DataFrame: one row per trial, with ``Subject``, ``calibration`` (1..n)
        and ``success`` added.
    """
    recs = _results_recordings(results_root)
    frames = []
    for s in subjects:
        if s not in recs:
            continue
        folders = _subject_records_folders(recs[s], Path(results_root))
        for n, block in enumerate(_read_calibration_csv_blocks(folders), 1):
            b = block.copy()
            b["Subject"], b["calibration"] = s, n
            frames.append(b)
    if not frames:
        return pd.DataFrame()
    tr = pd.concat(frames, ignore_index=True)
    for c in ("trialIndex", "maxConfidence", "onsetTime"):
        tr[c] = pd.to_numeric(tr[c], errors="coerce")
    tr["success"] = tr["maxConfidence"] >= success_threshold
    return tr


def load_cohort(results_root, records_root, cfg):
    """The subject-level table of every variable used by the evaluation.

    Args:
        results_root: the ``RESULTS`` folder.
        records_root: the ``RECORDS`` folder.
        cfg: the :class:`~modules.evaluation.analyses.EvaluationConfig`.

    Returns:
        tuple[DataFrame, DataFrame, DataFrame, tuple]: subject table (index =
        ``SubXXX``), Vise sessions, calibration trials, (CL, CS, AT) biomarkers.
    """
    results_root, records_root = Path(results_root), Path(records_root)
    cohort_file = results_root / COHORT_FILENAME
    if not cohort_file.is_file():
        info(f"{COHORT_FILENAME} missing: running the cohort summary (VALIDATION option 9)...")
        run_subject_extremes_summary(results_root=results_root, records_root=records_root)
    if not cohort_file.is_file():
        raise FileNotFoundError(cohort_file)

    with pd.ExcelFile(cohort_file) as xls:
        vise = _subjects_rows(pd.read_excel(xls, "visechallenge"))
        cal = _subjects_rows(pd.read_excel(xls, "calibration"))
        last = _subjects_rows(pd.read_excel(xls, "last_calibration")).set_index("Subject")
        cog = _subjects_rows(pd.read_excel(xls, "cognitive_tests")).set_index("Subject")
        sus = _subjects_rows(pd.read_excel(xls, "sus")).set_index("Subject")

    subjects = [s for s in sus.index if s in set(vise["Subject"])]
    if cfg.subjects:
        subjects = [s for s in subjects if s in cfg.subjects]
    df = pd.DataFrame(index=pd.Index(subjects, name="Subject"))

    # --- Vise Challenge: first session or mean of the sessions -------------
    vise_cols = {"Vise duration (s)": "Task duration (s)", "Vise wrong selections": "Wrong selections",
                 "Vise CL Δ%": "CL Δ%", "Vise CS Δ%": "CS Δ%", "Vise AT Δ%": "AT Δ%"}
    vnum = vise.copy()
    vnum["n"] = vnum["Session"].str.extract(r"(\d+)$").astype(float)
    if cfg.vise == "first":
        sel = vnum[vnum["n"] == 1].set_index("Subject")
    else:
        sel = vnum.groupby("Subject").mean(numeric_only=True)
    for out, src in vise_cols.items():
        df[out] = pd.to_numeric(sel[_col(sel, src)], errors="coerce")
    df["Vise sound"] = vnum[vnum["n"] == 1].set_index("Subject")["Sound"] if cfg.vise == "first" else "mixed"
    df["Vise correct selections"] = pd.to_numeric(sel[_col(sel, "Correct selections")], errors="coerce")

    # --- calibrations -------------------------------------------------------
    succ_col, trials_col = _col(cal, "Successes"), _col(cal, "Trials")
    g = cal.groupby("Subject")
    df["Calibrations"] = g.size()
    df["Calibration success, all trials (%)"] = g[succ_col].sum() / g[trials_col].sum() * 100
    df["Calibration failed trials"] = g[trials_col].sum() - g[succ_col].sum()
    first_cal = cal[cal["Session"].str.endswith("_1")].set_index("Subject")
    df["First calibration success (%)"] = first_cal[_col(first_cal, "Success rate")]
    df["Last calibration success (%)"] = last[_col(last, "Success rate")]
    df["Last calibration mean maxConfidence"] = last[_col(last, "Mean maxConfidence")]
    df["Last calibration onset→maxConf (s)"] = last[_col(last, "Onset to maxConfidence")]
    for m in METRIC_CODES:
        df[f"Last calibration {m} Δ%"] = last[_col(last, f"{m} Δ%")]

    # --- cognitive tests ----------------------------------------------------
    for t in COGNITIVE_TESTS:
        df[f"{t} RT (s)"] = cog[_col(cog, f"{t} RT mean")]
        df[f"{t} errors"] = cog[_col(cog, f"{t} errors")]
        for m in METRIC_CODES:
            df[f"{t} {m} Δ%"] = cog[_col(cog, f"{t} {m} Δ%")]

    # --- ITR ----------------------------------------------------------------
    df["Vise ITR (bit/min)"] = [
        itr_bits_per_min(c, w, d, cfg.vise_targets)
        for c, w, d in zip(df["Vise correct selections"], df["Vise wrong selections"], df["Vise duration (s)"])]
    trials = load_calibration_trials(results_root, records_root, subjects, cfg.success_threshold)
    if not trials.empty:
        last_n = trials.groupby("Subject")["calibration"].transform("max")
        lt = trials[trials["calibration"] == last_n]
        trial_s = lt.groupby("Subject")["onsetTime"].apply(lambda v: np.diff(np.sort(v.to_numpy())).mean())
        df["Last calibration ITR (bit/min)"] = [
            wolpaw_bits(p / 100, cfg.calibration_targets) * 60 / trial_s.get(s, np.nan)
            for s, p in zip(df.index, df["Last calibration success (%)"])]

    # --- SUS ----------------------------------------------------------------
    df["SUS"] = pd.to_numeric(sus[_col(sus, "SUS score")], errors="coerce")
    items = _read_sus_items(records_root)
    if not items.empty:
        sub = sus_scores(items).reindex(df.index)
        bad = (sub["SUS"] - df["SUS"]).abs() > 1e-6
        if bad.any():
            warning(f"SUS recomputed from the items differs for {list(df.index[bad])}")
        df["SUS usable"], df["SUS learnable"] = sub["SUS usable"], sub["SUS learnable"]
        for k in range(1, 11):
            df[f"SUS item {k}"] = items[k].reindex(df.index)

    # --- demographics and NextMind settings ---------------------------------
    demo = _read_demographics(records_root)
    for c in demo.columns:
        df[c] = demo[c].reindex(df.index)
    recs = _results_recordings(results_root)
    for s in df.index:
        st = _read_settings(_subject_records_folders(recs[s], results_root)) if s in recs else None
        if st is None:
            continue
        df.loc[s, "Setting feedback"] = st.get("feedback")
        df.loc[s, "Setting scale level"] = pd.to_numeric(st.get("scaleLevel"), errors="coerce")
        df.loc[s, "Setting distance level"] = pd.to_numeric(st.get("distanceLevel"), errors="coerce")

    biomarkers = _resolve_winning_biomarkers(results_root)
    return df, vise, trials, biomarkers


def _task_folders(rec_dir):
    base = Path(rec_dir) / "TASK_RECORD" / "ANALYSIS_RES"
    dirs = {re.sub(r"^\d+_", "", p.name): p for p in base.iterdir() if p.is_dir()} if base.is_dir() else {}
    out = {k: dirs[k] for k in ("stroop", "sart", "arithmetic") if k in dirs}
    cals = sorted((k for k in dirs if k.startswith("nextmind_calibration")),
                  key=lambda k: int(re.search(r"(\d+)$", k).group(1)) if re.search(r"(\d+)$", k) else 1)
    if cals:
        out["first_cal"], out["last_cal"] = dirs[cals[0]], dirs[cals[-1]]
    for n in (1, 2):
        if f"nextmind_vise_{n}" in dirs:
            out[f"vise_{n}"] = dirs[f"nextmind_vise_{n}"]
    return out


def load_eeg_task_stats(results_root, subjects, biomarkers, n_bins=10, min_window_s=3.9):
    """Level, variability and trend of CL/CS/AT inside every task.

    Uses the epoch-level baseline variations (Δ%) over the whole interval of
    the task marker, keeping only full-length epochs. The means can therefore
    differ by 1-2 points from the cohort summary, which crops each task to its
    effective interval.

    Returns:
        tuple[DataFrame, dict]: one row per subject, task and metric; the
        binned curves keyed by (subject, task, metric).
    """
    recs = _results_recordings(results_root)
    rows, curves = [], {}
    for s in subjects:
        if s not in recs:
            continue
        for task, folder in _task_folders(Path(results_root) / recs[s]).items():
            files = sorted((folder / "variations").glob("*_variations.csv"))
            if not files:
                continue
            d = pd.read_csv(files[0])
            d = d[(d["tmax"] - d["tmin"]) >= min_window_s]
            lower = {c.lower(): c for c in d.columns}
            for code, bm in zip(METRIC_CODES, biomarkers):
                col = lower.get(bm.lower())
                if col is None:
                    continue
                st, curve = trend_stats(d["tmin"] / 60.0, d[col], n_bins)
                if not st:
                    continue
                curves[(s, task, code)] = curve
                rows.append({"Subject": s, "task": EEG_TASKS[task], "metric": code, **st})
    return pd.DataFrame(rows), curves
