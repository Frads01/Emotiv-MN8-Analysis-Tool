"""
Independent check of the two summary workbooks against the raw recordings.

It answers one question: do the numbers in ``RESULTS/subject_summary.xlsx``
and ``RESULTS/variation_summary.xlsx`` really come from the files the
experiment produced? Every value below is recomputed straight from the CSV
files in ``RECORDS/``, with the plain definitions and WITHOUT importing
anything from ``modules/``, then compared with the workbook cell.

Checks, in this order:

1. ``calibration`` sheet  <- ``RECORDS/<rec>/nextmind_calibration_results.csv``
   (blocks separated by ``========``): trials, successes
   (``maxConfidence >= 0.999``), mean ``maxConfidence``, seconds from onset to
   max confidence over the successful trials.
2. ``visechallenge`` sheet <- ``RECORDS/<rec>/nextmind_results.csv``: task
   duration (sum of ``reactionTime`` of the actions), correct and wrong
   selections (``isCorrect`` in ``selectionTriggers``). Files with an aborted
   action are skipped, as in the pipeline.
3. ``cognitive_tests`` sheet <- ``RECORDS/<rec>/<test>_results.csv``: correct,
   errors, timeouts, mean reaction time of the answered trials.
4. ``sus`` sheet <- ``RECORDS/forms/*SUS*.csv``: the ten answers and the score.
5. CL / CS / AT of every session <- the subject's ``variations.xlsx``: the
   value in the summary is the one written by the pipeline for that subject.
6. ``variation_summary.xlsx`` <- ``subject_summary.xlsx`` and the subjects'
   ``variations.xlsx``: the group means are the means of the subject values.

What it does NOT check: the EEG pipeline itself (from the raw EEG to the
windows in ``ANALYSIS_RES`` and to ``variations.xlsx``). Check 5 only proves
that the summary copies those values without changing them.

Split recordings are merged following ``RECORDS/notes.csv``.

Usage (from the project root, after options 5 and 9 of VALIDATION.py):
    python tools/verify_summary.py
    python tools/verify_summary.py --subject Sub149     # print that subject's values side by side

Exit code 1 if a value differs by more than its tolerance.
"""

import argparse
import ast
import glob
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "RECORDS"
RESULTS = ROOT / "RESULTS"
SUBJECTS = RESULTS / "subject_summary.xlsx"
GROUP = RESULTS / "variation_summary.xlsx"

SUCCESS = 0.999
TESTS = {"SART": "sart", "Stroop": "stroop", "Arithmetic": "arithmetic"}


# =============================================================================
# RAW FILES
# =============================================================================

def subject_folders():
    """``{SubXXX: [folder, ...]}`` from RECORDS/notes.csv (split recordings merged)."""
    out = {}
    notes = REC / "notes.csv"
    if notes.is_file():
        for _, r in pd.read_csv(notes).iterrows():
            dirs = [glob.glob(str(REC / f"Sub{i}__*")) for i in re.findall(r"\d+", str(r.get("REC", "")))]
            dirs = [d[0] for d in dirs if d]
            if dirs:
                out[f"Sub{r['SUBJECT']}"] = dirs
    return out


def folders_of(subject, mapping):
    """Recording folders of a subject; its own folder if notes.csv does not list it."""
    return mapping.get(subject) or glob.glob(str(REC / f"{subject}__*"))[:1]


def blocks(path):
    """The ``========``-separated blocks of a CSV, each as a DataFrame."""
    try:
        lines = Path(path).read_text(encoding="utf-8").strip().splitlines()
    except FileNotFoundError:
        return []
    out, cur = [], []
    for ln in lines[1:]:
        if ln.startswith("===="):
            out.append(cur)
            cur = []
        elif ln.strip():
            cur.append(ln)
    out.append(cur)
    return [pd.read_csv(io.StringIO("\n".join([lines[0]] + b))) for b in out if b]


def raw_calibrations(folders):
    """One dict per calibration block, in order."""
    out = []
    for f in folders:
        for b in blocks(Path(f) / "nextmind_calibration_results.csv"):
            conf = pd.to_numeric(b["maxConfidence"], errors="coerce")
            ok = conf >= SUCCESS
            onset = (b.loc[ok, "effectiveOnsetTime"] - b.loc[ok, "maxConfidenceTime"]).abs()
            out.append({"Trials": int(conf.notna().sum()), "Successes": int(ok.sum()),
                        "Mean maxConfidence": float(conf.mean()),
                        "Onset to maxConfidence (s)": float(onset.mean()) if len(onset) else np.nan})
    return out


def raw_vise(folders):
    """One dict per completed Vise block, in order (files with an aborted action skipped)."""
    out = []
    for f in folders:
        path = Path(f) / "nextmind_results.csv"
        if not path.is_file():
            continue
        if pd.read_csv(path)["completionStatus"].astype(str).str.lower().str.contains("abort").any():
            continue
        for b in blocks(path):
            b = b[b["action"].notna()]
            correct = wrong = 0
            for raw, err in zip(b["selectionTriggers"], b["errorCount"]):
                trig = json.loads(raw) if isinstance(raw, str) and raw.strip() else []
                correct += sum(1 for t in trig if t.get("isCorrect") is True)
                w = sum(1 for t in trig if t.get("isCorrect") is False)
                wrong += w if w or pd.isna(err) else int(err)
            out.append({"Task duration (s)": float(b["reactionTime"].sum()),
                        "Correct selections": correct, "Wrong selections": wrong})
    return out


def raw_test(folders, code):
    """Counts and mean reaction time of a cognitive test (last folder that has it)."""
    for f in reversed(folders):
        path = Path(f) / f"{code}_results.csv"
        if path.is_file():
            df = pd.read_csv(path)
            timeout = df["isTimeout"].astype(str).str.lower() == "true"
            correct = df["isCorrect"].astype(str).str.lower() == "true"
            return {"correct": int(correct.sum()), "errors": int((~correct & ~timeout).sum()),
                    "timeouts": int(timeout.sum()),
                    "RT mean (s)": float(pd.to_numeric(df.loc[~timeout, "reactionTime"], errors="coerce").mean())}
    return None


def raw_sus():
    """``{SubXXX: (answers, score)}`` from the SUS form."""
    files = sorted((REC / "forms").glob("*SUS*.csv"))
    if not files:
        return {}
    df = pd.read_csv(files[0])
    items = [c for c in df.columns if c not in ("Informazioni cronologiche", "ID Tester")]
    out = {}
    for _, r in df.iterrows():
        a = [int(r[c]) for c in items]
        score = 2.5 * (sum(x - 1 for x in a[0::2]) + sum(5 - x for x in a[1::2]))
        out[f"Sub{int(float(r['ID Tester']))}"] = (a, score)
    return out


def variations_blocks(subject, sheet):
    """``[(title, {metric: (mean, n)})]`` of a sheet of the subject's variations.xlsx."""
    hits = glob.glob(str(RESULTS / f"{subject}__*" / "variations.xlsx"))
    if not hits:
        return []
    try:
        df = pd.read_excel(hits[0], sheet_name=sheet, header=None)
    except ValueError:
        return []
    out, title, cur = [], "", None
    for row in df.itertuples(index=False):
        cells = list(row) + [None] * 4
        name = str(cells[0]).strip() if pd.notna(cells[0]) else ""
        if not name:
            continue
        if name == "Metric":
            cur = {}
            out.append((title, cur))
            title = ""
        elif all(pd.isna(c) for c in cells[1:4]):
            title, cur = name, None
        elif cur is not None:
            cur[name.lower()] = (pd.to_numeric(cells[1], errors="coerce"),
                                 pd.to_numeric(cells[3], errors="coerce"))
    return out


# =============================================================================
# WORKBOOKS
# =============================================================================

def sheet_rows(sheet):
    """The subject rows of a ``subject_summary.xlsx`` sheet (summary rows dropped)."""
    df = pd.read_excel(SUBJECTS, sheet_name=sheet)
    return df[df["Subject"].astype(str).str.match(r"^Sub\d+$")].reset_index(drop=True)


def group_block(sheet, group_prefix, title=None):
    """``{metric: mean}`` of one column group of a variation_summary.xlsx table."""
    col0 = sheet[0].astype(str)
    start = 0 if title is None else col0[col0 == title].index[0] + 1
    while col0[start] != "Metric":
        start += 1
    label_row = sheet.iloc[start]
    col = next((j for j, v in enumerate(label_row) if str(v).startswith(group_prefix)), None)
    if col is None:  # single table: Metric | Mean | Std
        col, first = 1, start + 1
    else:
        first = start + 2
    out = {}
    for i in range(first, len(sheet)):
        name = sheet.iloc[i, 0]
        if pd.isna(name):
            break
        out[str(name).lower()] = pd.to_numeric(sheet.iloc[i, col], errors="coerce")
    return out


def ignored_subjects():
    """``IGNORE_RECORDINGS`` read from modules/CONSTANTS.py without importing it."""
    text = (ROOT / "modules" / "CONSTANTS.py").read_text(encoding="utf-8")
    m = re.search(r"^IGNORE_RECORDINGS\s*=\s*(\[.*?\])", text, flags=re.M | re.S)
    return {str(x).split("_")[0] for x in ast.literal_eval(m.group(1))} if m else set()


# =============================================================================
# COMPARISON
# =============================================================================

def _fmt(value):
    """A value as text: four decimals for floats, 'empty' for a missing one."""
    if pd.isna(value):
        return "empty"
    return f"{float(value):.4f}".rstrip("0").rstrip(".") if isinstance(value, (float, np.floating)) else str(value)


class Report:
    """Collects the comparisons and prints one line per check."""

    def __init__(self, show=None):
        self.failed = False
        self.show = show

    def check(self, name, pairs, tol):
        """``pairs``: list of ``(where, workbook value, recomputed value)``."""
        bad, shown, worst = [], [], 0.0
        for where, wb_val, raw_val in pairs:
            both_missing = pd.isna(wb_val) and pd.isna(raw_val)
            diff = 0.0 if both_missing else abs(float(wb_val) - float(raw_val)) \
                if pd.notna(wb_val) and pd.notna(raw_val) else np.inf
            worst = max(worst, diff)
            if diff > tol:
                bad.append(f"{where}: workbook {wb_val} vs recomputed {raw_val}")
            if self.show and where.startswith(self.show):
                shown.append(f"      {where:34s} workbook = {_fmt(wb_val):>10}   recomputed = {_fmt(raw_val):>10}")
        status = "OK" if not bad else f"DIFFERENT ({len(bad)})"
        print(f"  {name:58s} {len(pairs):4d} values, max difference {worst:.4f}   {status}")
        for line in shown + bad[:10]:
            print(line if line.startswith("      ") else f"      {line}")
        self.failed |= bool(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subject", help="print the values of this subject (e.g. Sub149) side by side")
    args = ap.parse_args()
    for f in (SUBJECTS, GROUP):
        if not f.is_file():
            sys.exit(f"{f} not found: run options 5 and 9 of VALIDATION.py first.")
    rep = Report(show=args.subject)
    mapping = subject_folders()

    print(f"1-4. {SUBJECTS.name}  <-  raw CSV files in RECORDS/")
    cal = sheet_rows("calibration")
    succ_col = next(c for c in cal.columns if c.startswith("Successes"))
    for col, tol in (("Trials", 0), ("Successes", 0), ("Mean maxConfidence", 1e-4),
                     ("Onset to maxConfidence (s)", 0.006)):
        pairs = []
        for subj, rows in cal.groupby("Subject", sort=False):
            raw = raw_calibrations(folders_of(subj, mapping))
            for i, (_, r) in enumerate(rows.iterrows()):
                value = raw[i][col] if i < len(raw) else np.nan
                pairs.append((f"{subj} {r['Session']}", r[succ_col if col == "Successes" else col], value))
        rep.check(f"calibration / {col}", pairs, tol)

    vise = sheet_rows("visechallenge")
    for col, tol in (("Task duration (s)", 0.03), ("Correct selections", 0), ("Wrong selections", 0)):
        pairs = []
        for subj, rows in vise.groupby("Subject", sort=False):
            raw = raw_vise(folders_of(subj, mapping))
            for i, (_, r) in enumerate(rows.iterrows()):
                pairs.append((f"{subj} {r['Session']}", r[col], raw[i][col] if i < len(raw) else np.nan))
        rep.check(f"visechallenge / {col}", pairs, tol)

    cog = sheet_rows("cognitive_tests")
    for label, code in TESTS.items():
        for col, tol in (("correct", 0), ("errors", 0), ("timeouts", 0), ("RT mean (s)", 0.006)):
            pairs = []
            for _, r in cog.iterrows():
                raw = raw_test(folders_of(r["Subject"], mapping), code)
                if raw is None and pd.isna(r[f"{label} {col}"]):
                    continue
                pairs.append((f"{r['Subject']} {label}", r[f"{label} {col}"],
                              raw[col] if raw else np.nan))
            rep.check(f"cognitive_tests / {label} {col}", pairs, tol)

    sus, raw = sheet_rows("sus"), raw_sus()
    score_col = next(c for c in sus.columns if c.startswith("SUS score"))
    rep.check("sus / score", [(r["Subject"], r[score_col], raw.get(r["Subject"], (None, np.nan))[1])
                              for _, r in sus.iterrows()], 0)
    rep.check("sus / the ten answers",
              [(f"{r['Subject']} Q{i}", r[f"Q{i}"], raw[r["Subject"]][0][i - 1] if r["Subject"] in raw else np.nan)
               for _, r in sus.iterrows() for i in range(1, 11)], 0)

    print(f"\n5. {SUBJECTS.name}  <-  RESULTS/<subject>/variations.xlsx (CL / CS / AT)")
    for sheet, frame in (("calibration", cal), ("visechallenge", vise)):
        bm_cols = [c for c in frame.columns if "Δ%" in c]
        pairs = []
        for _, r in frame.iterrows():
            tables = variations_blocks(r["Subject"], r["Session"])
            table = next((t for title, t in tables if title in ("", "Global")), {})
            for c in bm_cols:
                bm = re.search(r"\((.+)\)", c).group(1).lower()
                pairs.append((f"{r['Subject']} {r['Session']} {c[:2]}", r[c], table.get(bm, (np.nan,))[0]))
        rep.check(f"{sheet} / biomarkers", pairs, 0.006)
    pairs = []
    for _, r in cog.iterrows():
        tables = dict(variations_blocks(r["Subject"], "cognitive_task"))
        for label in TESTS:
            table = next((t for title, t in tables.items() if label.lower() in title.lower()), {})
            for c in [c for c in cog.columns if c.startswith(label) and "Δ%" in c]:
                bm = re.search(r"\((.+)\)", c).group(1).lower()
                if pd.isna(r[c]) and not table:
                    continue
                pairs.append((f"{r['Subject']} {label} {c.split()[1]}", r[c], table.get(bm, (np.nan,))[0]))
    rep.check("cognitive_tests / biomarkers", pairs, 0.006)

    print(f"\n6. {GROUP.name}  <-  subject values")
    skip = ignored_subjects()
    gx = pd.ExcelFile(GROUP)
    g_cal, g_vise, g_cog = (pd.read_excel(gx, n, header=None) for n in ("calibration", "visechallenge", "cognitive_task"))
    pairs = [("CalibrationMean successes", group_block(g_cal, "CalibrationMean")["maxconfidence_success_count"],
              cal[succ_col].mean())]
    for n in sorted(cal["Session"].unique()):
        rows = cal[(cal["Session"] == n) & ~cal["Subject"].isin(skip)]
        if len(rows):
            pairs.append((f"Calibration {n.split('_')[1]} successes",
                          group_block(g_cal, f"Calibration {n.split('_')[1]}")["maxconfidence_success_count"],
                          rows[succ_col].mean()))
    pairs.append(("ViseChallengeMean wrong selections",
                  group_block(g_vise, "ViseChallengeMean", "Global")["wrong_selections"],
                  vise["Wrong selections"].mean()))
    for n in sorted(vise["Session"].unique()):
        rows = vise[(vise["Session"] == n) & ~vise["Subject"].isin(skip)]
        if len(rows):
            pairs.append((f"Vise Task {n.split('_')[1]} wrong selections",
                          group_block(g_vise, f"Vise Task {n.split('_')[1]}", "Global")["wrong_selections"],
                          rows["Wrong selections"].mean()))
    for label in TESTS:
        pairs.append((f"{label} errors", group_block(g_cog, "Mean", f"Task: {label}")["error_responses"],
                      cog[f"{label} errors"].mean()))
    rep.check("group counts = mean of the subject values", pairs, 0.006)

    # Biomarkers: mean over all the windows = sum(N * mean) / sum(N) of the subject tables
    pairs = []
    for label, sheet_names, block, g_sheet, g_group, g_title in (
            ("CalibrationMean", "calibration_", "", g_cal, "CalibrationMean", None),
            ("ViseChallengeMean", "visechallenge_", "Global", g_vise, "ViseChallengeMean", "Global")):
        tot, weight = {}, {}
        for subj_dir in sorted(glob.glob(str(RESULTS / "Sub*__*"))):
            f = Path(subj_dir) / "variations.xlsx"
            if not f.is_file():
                continue
            subj = Path(subj_dir).name.split("__")[0]
            for sheet in [s for s in pd.ExcelFile(f).sheet_names if s.startswith(sheet_names)]:
                table = next((t for title, t in variations_blocks(subj, sheet) if title == block), {})
                for metric, (mean, n) in table.items():
                    if metric.endswith("avg") and pd.notna(mean) and pd.notna(n):
                        tot[metric] = tot.get(metric, 0.0) + mean * n
                        weight[metric] = weight.get(metric, 0.0) + n
        target = group_block(g_sheet, g_group, g_title)
        pairs += [(f"{label} {m}", target.get(m, np.nan), tot[m] / weight[m]) for m in tot]
    rep.check("group biomarkers = window-weighted mean of the subjects", pairs, 0.006)

    print("\nRESULT:", "all the values match" if not rep.failed else "MISMATCHES FOUND")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
