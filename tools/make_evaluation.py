"""
Build ``tools/evaluation.xlsx`` from the files the pipeline has already written.

Nothing is recomputed from the EEG: every value is read from

- ``RESULTS/subject_summary.xlsx``   (one row per subject or session),
- ``RESULTS/variation_summary.xlsx`` (group means of the assembly actions),
- ``RESULTS/trends.xlsx``            (sheet ``subject_task_trends``: the trend of
  every subject and task; the group counts are made here from it),
- ``RESULTS/<subject>/variations.xlsx`` (the four actions of the assembly).

Computed here, because no file holds them:

- the ITR (Wolpaw formula) of the assembly, for each of the three Assemble
  actions and for the three together, from the correct and wrong selections and
  the duration of the actions read in the ``variations.xlsx`` of the subjects.
  ``Explode Vise`` has one tag only (no choice), so it is left out. The number
  of tags to choose from (N) is the setting ``neuroTagQtyLevel`` of the subject,
  read from ``RECORDS/<recording>/nextmind_settings.csv``: how many of the 4
  tags of an Assemble action are on screen at the same time (4 = all of them,
  selectable until the end of the action; 1 = one at a time, so no choice);
- the trials that were not activated (trials minus activated trials);
- the medians of the group (one value per subject).

The workbook has three data sheets and a ``readme``:

1. ``test_cognitivi``    Stroop, SART and Arithmetic: the whole group.
2. ``nextmind``          calibration and assembly: the whole group.
3. ``casi_particolari``  average, best and worst subject, subjects with SUS <= 60.

The text that explains it is ``tools/evaluation.docx`` (written by hand, not
by this script).

Usage, from the project root, after options 5 and 9 of VALIDATION.py:
    python tools/make_evaluation.py
"""

import glob
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "RESULTS"
RECORDS = ROOT / "RECORDS"
SUBJECTS_FILE = RESULTS / "subject_summary.xlsx"
GROUP_FILE = RESULTS / "variation_summary.xlsx"
TRENDS_FILE = RESULTS / "trends.xlsx"
OUTPUT = Path(__file__).resolve().parent / "evaluation.xlsx"


#: Subjects with a SUS score at or below this value are profiled as cases.
SUS_LOW = 60.0

TESTS = ("Stroop", "SART", "Arithmetic")
BIOMARKERS = (("CL", "Carico cognitivo (CL)"), ("CS", "Stress cognitivo (CS)"),
              ("AT", "Attenzione (AT)"))
TREND_IT = {"↗ rising": "↗ cresce", "↘ falling": "↘ cala", "→ flat": "→ fermo",
            "∩ rises then falls": "∩ sale poi scende", "∪ falls then rises": "∪ scende poi sale",
            "n/a": "n/d"}
TREND_ORDER = ("↗ rising", "↘ falling", "→ flat", "∩ rises then falls", "∪ falls then rises")
ACTIONS = ("Explode Vise", "Assemble Left", "Assemble Center", "Assemble Right")
#: Actions that enter the ITR: Explode Vise has a single tag, so no choice.
ITR_ACTIONS = ACTIONS[1:]
#: Columns of nextmind_settings.csv and the header they get in the workbook.
SETTINGS = (("shape", "Forma dei tag (shape)"), ("feedback", "Feedback visivo (feedback)"),
            ("scaleLevel", "Dimensione dei tag: livello (scaleLevel)"),
            ("scaleMultiplier", "Dimensione dei tag: moltiplicatore (scaleMultiplier)"),
            ("confidence", "Confidenza (confidence)"),
            ("distanceLevel", "Distanza dei tag dal centro: livello (distanceLevel)"),
            ("distanceMultiplier", "Distanza dei tag dal centro: moltiplicatore (distanceMultiplier)"),
            ("neuroTagQtyLevel", "Tag visibili insieme per ogni Assemble (neuroTagQtyLevel)"))


# =============================================================================
# READING THE PRODUCED FILES
# =============================================================================

def read_sheet(name):
    """A sheet of subject_summary.xlsx: the subject rows and the summary rows under them.

    Returns:
        tuple[DataFrame, DataFrame]: the rows of the subjects, and the rows
        ``Mean``, ``Std``, ``Min``, ``Max``, ``N`` indexed by their label.
    """
    df = pd.read_excel(SUBJECTS_FILE, sheet_name=name)
    first = df["Subject"].astype(str)
    rows = df[first.str.match(r"^Sub\d+$")].reset_index(drop=True)
    stats = df[first.isin(["Mean", "Std", "Min", "Max", "N"])].set_index("Subject")
    return rows, stats


def read_trends():
    """Sheet ``subject_task_trends`` of trends.xlsx: one row per subject and task.

    The sheet opens with a few lines of notes; the table starts at the row
    whose first cell is ``Subject``.
    """
    raw = pd.read_excel(TRENDS_FILE, sheet_name="subject_task_trends", header=None)
    head = raw.index[raw[0] == "Subject"][0]
    df = raw.iloc[head + 1:].copy()
    df.columns = [str(c) for c in raw.iloc[head]]
    return df[df["Subject"].astype(str).str.match(r"^Sub\d+$")].reset_index(drop=True)


def col(df, start):
    """Name of the first column that starts with ``start``."""
    return next(c for c in df.columns if str(c).startswith(start))


def summary(frame, stats, column):
    """``(N, mean, median, min, max)`` of a column.

    N, mean, min and max are read from the summary rows of the sheet; the
    median (not in the sheet) is the median of the subject rows.
    """
    return (int(stats.loc["N", column]), float(stats.loc["Mean", column]),
            float(pd.to_numeric(frame[column], errors="coerce").median()),
            float(stats.loc["Min", column]), float(stats.loc["Max", column]))


def describe(values):
    """``(N, mean, median, min, max)`` of values computed here (ITR, trials not activated)."""
    v = [float(x) for x in values if x is not None and not pd.isna(x)]
    if not v:
        return 0, None, None, None, None
    return len(v), sum(v) / len(v), float(np.median(v)), min(v), max(v)



def holders(rows, column, value):
    """Subjects whose value in ``column`` equals ``value`` (ties included)."""
    return ", ".join(rows.loc[(rows[column] - value).abs() < 1e-9, "Subject"])


def _task_rank(task):
    """Protocol order of a task name: the cognitive tests, the calibrations, the Vise sessions."""
    task = str(task)
    if task in TESTS:
        return 0, TESTS.index(task)
    return (1 if task.startswith("Calibration") else 2), int(task.rsplit(" ", 1)[1])


def group_trend_counts(trends):
    """How many subjects have each trend class, per task and biomarker.

    Counted on the ``subject_task_trends`` sheet of trends.xlsx. As in the
    group tables of the pipeline, the subjects of IGNORE_RECORDINGS are left
    out of the calibration and Vise tasks; a subject without a class (``n/a``)
    is not counted.

    Returns:
        dict: ``{(task, biomarker code): {"n": subjects, "raw": [5 counts],
        "median": median change}}``, tasks in protocol order (``Stroop``,
        ``Calibration 1``, ``Vise Task 2`` ...).
    """
    ignored = set(ignored_recordings())
    out = {}
    for task in sorted(dict.fromkeys(trends["Task"]), key=_task_rank):
        sub = trends[trends["Task"] == task]
        if str(task).startswith(("Calibration", "Vise Task")):
            sub = sub[~sub["Subject"].isin(ignored)]
        if sub.empty:  # e.g. a 4th calibration done only by a left-out subject
            continue
        for code, _ in BIOMARKERS:
            classes = sub[col(sub, f"{code} trend (")]
            classes = classes[classes.isin(TREND_ORDER)]
            change = pd.to_numeric(sub.loc[classes.index, f"{code} change start → end"], errors="coerce")
            out[(task, code)] = {"n": len(classes), "raw": [int((classes == t).sum()) for t in TREND_ORDER],
                                 "median": round(float(change.median()), 2) if len(classes) else None}
    return out


_BIOMARKER_NAMES = {}


def action_tables(subject, session):
    """The action tables of a Vise session of a subject, from its variations.xlsx.

    Returns:
        dict: ``{action: {metric: mean}}``.
    """
    hits = glob.glob(str(RESULTS / f"{subject}__*" / "variations.xlsx"))
    if not hits:
        return {}
    df = pd.read_excel(hits[0], sheet_name=session, header=None)
    out, title, cur = {}, "", None
    for row in df.itertuples(index=False):
        cells = list(row) + [None] * 4
        name = str(cells[0]).strip() if pd.notna(cells[0]) else ""
        if not name:
            continue
        if name == "Metric":
            cur = out.setdefault(title, {})
        elif all(pd.isna(c) for c in cells[1:4]):
            title, cur = name.replace("Action:", "").strip(), None
        elif cur is not None:
            cur[name.lower()] = pd.to_numeric(cells[1], errors="coerce")
    return out


def group_action_tables():
    """Group mean of each action, from the ``visechallenge`` sheet of variation_summary.xlsx
    (column group ``ViseChallengeMean``: every session of every subject).
    """
    df = pd.read_excel(GROUP_FILE, sheet_name="visechallenge", header=None)
    out, title, cur = {}, "", None
    for row in df.itertuples(index=False):
        name = str(row[0]).strip() if pd.notna(row[0]) else ""
        if not name:
            continue
        if name == "Metric":
            cur = out.setdefault(title, {})
        elif pd.isna(row[1]):
            title, cur = name.replace("Action:", "").strip(), None
        elif cur is not None:
            cur[name.lower()] = pd.to_numeric(row[1], errors="coerce")
    return out


def record_folders(subject):
    """Folders of RECORDS that belong to a subject (split recordings follow RECORDS/notes.csv)."""
    folders = []
    notes = RECORDS / "notes.csv"
    if notes.is_file():
        for _, r in pd.read_csv(notes).iterrows():
            if f"Sub{r['SUBJECT']}" == subject:
                ids = re.findall(r"\d+", str(r.get("REC", "")))
                folders = [g[0] for g in (glob.glob(str(RECORDS / f"Sub{i}__*")) for i in ids) if g]
    return folders or glob.glob(str(RECORDS / f"{subject}__*"))[:1]


def nextmind_settings(subject):
    """Settings the subject chose for the assembly, from RECORDS/<recording>/nextmind_settings.csv.

    The file has one line per assembly session. Identical lines are returned once.

    Returns:
        list[dict]: the distinct settings of the subject (normally one).
    """
    out = []
    for folder in record_folders(subject):
        f = Path(folder) / "nextmind_settings.csv"
        if not f.is_file():
            continue
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        header = [h.strip() for h in lines[0].split(",")]
        for ln in lines[1:]:
            if ln.startswith("="):
                continue
            row = dict(zip(header, [v.strip() for v in ln.split(",")]))
            row.pop("trialIndex", None)
            if row not in out:
                out.append(row)
    return out


# =============================================================================
# ITR
# =============================================================================

def wolpaw_itr(correct, wrong, seconds, choices):
    """Information transfer rate in bit per minute (Wolpaw et al.).

    Bits per selection = log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1)), with
    P = correct / (correct + wrong) and N = ``choices``; it is 0 when P is at
    or below chance (1/N). ITR = bits per selection * selections / minutes.
    """
    total = correct + wrong
    if not total or not seconds or pd.isna(seconds) or seconds <= 0:
        return None
    p = correct / total
    if p >= 1:
        bits = math.log2(choices)
    elif p <= 1.0 / choices:
        bits = 0.0
    else:
        bits = math.log2(choices) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (choices - 1))
    return bits * total / (seconds / 60.0)


# =============================================================================
# WRITING
# =============================================================================

_BAND_FILL = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
_BAND_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_HEAD_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_GROUP_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
_BOLD = Font(name="Calibri", size=11, bold=True)
_NOTE = Font(name="Calibri", size=11, italic=True, color="595959")
_THIN = Side(style="thin", color="BFBFBF")
_MEDIUM = Side(style="medium", color="000000")


class Sheet:
    """Tables one under the other: a dark band with the title, one line that
    says what the table shows, the header, the rows."""

    def __init__(self, wb, name):
        self.ws = wb.create_sheet(name)
        self.row = 1
        self.widths = {}

    def table(self, title, note, headers, rows, block_col=None, group_starts=()):
        """Write one table.

        Args:
            title: text of the dark band.
            note: one line, what the table shows.
            headers: the column names.
            rows: lists of cell values; a row whose first cell starts with
                ``Media del gruppo`` or ``Mediana del gruppo`` is shaded.
            block_col: index of the column whose change of value starts a new
                block of rows (a black line is drawn above it).
            group_starts: indexes of the columns that open a group of columns
                (a black line is drawn on their left).
        """
        ws, n = self.ws, len(headers)
        ws.cell(row=self.row, column=1, value=title)
        for c in range(1, n + 1):
            ws.cell(row=self.row, column=c).fill = _BAND_FILL
            ws.cell(row=self.row, column=c).font = _BAND_FONT
        self.row += 1
        ws.cell(row=self.row, column=1, value=note).font = _NOTE
        self.row += 1
        for c, h in enumerate(headers, 1):
            cell = ws.cell(row=self.row, column=c, value=h)
            cell.font, cell.fill = _BOLD, _HEAD_FILL
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(left=_MEDIUM if c - 1 in group_starts else _THIN, right=_THIN,
                                 top=_THIN, bottom=_THIN)
            self.widths[c] = max(self.widths.get(c, 0), min(len(str(h)), 28))
        previous = None
        for values in rows:
            self.row += 1
            new_block = block_col is not None and previous is not None and values[block_col] != previous
            shaded = str(values[0]).startswith(("Media del gruppo", "Mediana del gruppo"))
            for c, v in enumerate(values, 1):
                if isinstance(v, float) and (pd.isna(v) or v is None):
                    v = None
                cell = ws.cell(row=self.row, column=c, value=v)
                if isinstance(v, float):
                    cell.number_format = "0.00"
                if shaded:
                    cell.fill, cell.font = _GROUP_FILL, _BOLD
                cell.border = Border(left=_MEDIUM if c - 1 in group_starts else _THIN, right=_THIN,
                                     top=_MEDIUM if new_block else _THIN, bottom=_THIN)
                if isinstance(v, str):
                    self.widths[c] = max(self.widths.get(c, 0), min(len(v), 60))
            if block_col is not None:
                previous = values[block_col]
        self.row += 3

    def finish(self):
        for c, w in self.widths.items():
            self.ws.column_dimensions[self.ws.cell(row=1, column=c).column_letter].width = max(w + 3, 12)


def write_readme(wb, sections):
    """Last sheet: what every sheet, table and column means."""
    ws = wb.create_sheet("readme")
    ws.cell(row=1, column=1, value="evaluation.xlsx: come si legge").font = Font(
        name="Calibri", size=14, bold=True, color="1F497D")
    row = 3
    for heading, items in sections:
        ws.cell(row=row, column=1, value=heading)
        for c in (1, 2):
            ws.cell(row=row, column=c).fill = _BAND_FILL
            ws.cell(row=row, column=c).font = _BAND_FONT
        row += 1
        for item, text in items:
            a = ws.cell(row=row, column=1, value=item)
            a.font, a.alignment = _BOLD, Alignment(vertical="top", wrap_text=True)
            b = ws.cell(row=row, column=2, value=text)
            b.alignment = Alignment(vertical="top", wrap_text=True)
            ws.row_dimensions[row].height = 15 * max(-(-len(text) // 115), -(-len(item) // 34), 1) + 3
            row += 1
        row += 1
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 125
    ws.sheet_view.showGridLines = False


# =============================================================================
# THE THREE SHEETS
# =============================================================================

def trend_rows(counts, tasks, labels):
    """Rows of a trend table: task, biomarker, subjects, 5 counts, median change."""
    rows = []
    for task, label in zip(tasks, labels):
        for code, name in BIOMARKERS:
            c = counts.get((task, code))
            if c:
                rows.append([label, name, c["n"], *c["raw"], c["median"]])
    return rows


def trend_headers(unit):
    """Headers of a trend table after the first two columns; ``unit`` is ``Soggetti`` or ``Sessioni``."""
    return ([unit] + [TREND_IT[t] for t in TREND_ORDER]
            + ["Variazione mediana inizio → fine"])


def sheet_cognitive(wb, cog, cog_stats, trends, counts):
    sh = Sheet(wb, "test_cognitivi")
    rows = []
    for test in TESTS:
        for code, name in BIOMARKERS:
            rows.append([test, name, *summary(cog, cog_stats, col(cog, f"{test} {code} "))])
    sh.table("1.1 Livello dei biomarcatori",
             "Quanto il biomarcatore sta sopra (+) o sotto (-) il riposo durante il test, in %. Media, mediana, minimo e massimo fra i soggetti.",
             ["Test", "Biomarcatore", "Soggetti", "Media (Δ%)", "Mediana (Δ%)", "Minimo (Δ%)", "Massimo (Δ%)"], rows, block_col=0)

    sh.table("1.2 Andamento dei biomarcatori durante il test",
             "Quanti soggetti hanno il biomarcatore che cresce, cala, resta fermo o fa una curva durante il test. Ogni soggetto è descritto da solo: è un conteggio, non un test.",
             ["Test", "Biomarcatore"] + trend_headers("Soggetti"), trend_rows(counts, TESTS, TESTS),
             block_col=0, group_starts=(3, 8))

    rows = [[test, *summary(cog, cog_stats, col(cog, f"{test} RT mean"))] for test in TESTS]
    sh.table("1.3 Tempi di risposta",
             "Tempo medio di risposta di ogni soggetto, in secondi (solo le prove con risposta). Media, mediana, minimo e massimo fra i soggetti.",
             ["Test", "Soggetti", "Media (s)", "Mediana (s)", "Minimo (s)", "Massimo (s)"], rows)

    rows = []
    for test in TESTS:
        for label, key in (("Risposte sbagliate", "errors"), ("Risposte non date in tempo", "timeouts")):
            rows.append([test, label, *summary(cog, cog_stats, col(cog, f"{test} {key}"))])
    sh.table("1.4 Errori",
             "Numero di prove sbagliate e di prove senza risposta in tempo, per soggetto. Media, mediana, minimo e massimo fra i soggetti.",
             ["Test", "Misura", "Soggetti", "Media", "Mediana", "Minimo", "Massimo"], rows, block_col=0)

    rows = []
    for test in TESTS:
        measures = [("Tempo di risposta (s)", col(cog, f"{test} RT mean")),
                    ("Risposte sbagliate", col(cog, f"{test} errors"))]
        measures += [(f"{name} (Δ%)", col(cog, f"{test} {code} ")) for code, name in BIOMARKERS]
        for label, column in measures:
            _, _, _, lo, hi = summary(cog, cog_stats, column)
            rows.append([test, label, lo, holders(cog, column, lo), hi, holders(cog, column, hi)])
    sh.table("1.5 Casi particolari: chi ha il valore più basso e più alto",
             "Per ogni misura, il valore minimo e massimo del gruppo e il soggetto (o i soggetti) che lo ha.",
             ["Test", "Misura", "Minimo", "Chi", "Massimo", "Chi"], rows, block_col=0)

    rows = []
    for test in TESTS:
        sub = trends[trends["Task"] == test]
        for code, name in BIOMARKERS:
            raw = sub.loc[sub[col(sub, f"{code} trend (")] == "∩ rises then falls", "Subject"]
            rows.append([test, name, len(raw), ", ".join(raw) or "nessuno"])
    sh.table("1.6 Casi particolari: picchi durante il test",
             "Soggetti in cui il biomarcatore sale, tocca un massimo a metà test e poi scende (andamento \"sale poi scende\").",
             ["Test", "Biomarcatore", "Soggetti con un picco", "Chi"],
             rows, block_col=0)
    sh.finish()


def action_numbers(table):
    """``(correct, wrong, seconds)`` of an action table of variations.xlsx.

    The duration is the sum of the intervals between the selections
    (``interval_01`` runs from the start of the action to the first correct one).
    """
    seconds = sum(float(v) for k, v in table.items() if k.startswith("interval_") and pd.notna(v))
    return int(table.get("correct_selections", 0)), int(table.get("wrong_selections", 0)), seconds


def assembly_itr(tables, choices):
    """ITR of the Assemble actions of one session.

    Returns:
        dict: ``{action: ITR}`` for the three Assemble actions, plus ``"all"``:
        the three together (their selections and their seconds summed).
    """
    out, correct, wrong, seconds = {}, 0, 0, 0.0
    for action in ITR_ACTIONS:
        if action not in tables:
            continue
        c, w, t = action_numbers(tables[action])
        out[action] = wolpaw_itr(c, w, t, choices) if choices >= 2 else None
        correct, wrong, seconds = correct + c, wrong + w, seconds + t
    out["all"] = wolpaw_itr(correct, wrong, seconds, choices) if choices >= 2 else None
    return out


def sheet_nextmind(wb, data, counts):
    sh = Sheet(wb, "nextmind")
    cal_mean, cal_mean_stats = data["cal_mean"]
    vise_mean, vise_mean_stats = data["vise_mean"]
    rows = []
    for block, frame, stats in (("Calibrazione", cal_mean, cal_mean_stats), ("Montaggio", vise_mean, vise_mean_stats)):
        for code, name in BIOMARKERS:
            rows.append([block, name, *summary(frame, stats, col(frame, f"{code} "))])
    sh.table("2.1 Livello dei biomarcatori",
             "Quanto il biomarcatore sta sopra (+) o sotto (-) il riposo, in %. Per ogni soggetto si usa la media delle sue calibrazioni e dei suoi montaggi. Media, mediana, minimo e massimo fra i soggetti.",
             ["Task", "Biomarcatore", "Soggetti", "Media (Δ%)", "Mediana (Δ%)", "Minimo (Δ%)", "Massimo (Δ%)"], rows, block_col=0)

    tasks = [t for t in dict.fromkeys(k[0] for k in counts) if t.startswith(("Calibration", "Vise Task"))]
    labels = [t.replace("Calibration", "Calibrazione").replace("Vise Task", "Montaggio") for t in tasks]
    sh.table("2.2 Andamento dei biomarcatori durante il task",
             "Quante sessioni hanno il biomarcatore che cresce, cala, resta fermo o fa una curva. Ogni sessione è descritta da sola: è un conteggio, non un test.",
             ["Sessione", "Biomarcatore"] + trend_headers("Sessioni"), trend_rows(counts, tasks, labels),
             block_col=0, group_starts=(3, 8))

    trends = data["trends"]
    rows = []
    for block, prefix in (("Calibrazione", "Calibration"), ("Montaggio", "Vise Task")):
        t = trends[trends["Task"].astype(str).str.startswith(prefix)]
        for code, name in BIOMARKERS:
            column = f"{code} change start → end"
            per = t.groupby("Subject")[column].apply(lambda v: pd.to_numeric(v, errors="coerce").mean()).dropna()
            n, mean, med, lo, hi = describe(per.values)
            rows.append([block, name, n, mean, med, lo, ", ".join(per.index[per == lo]), hi,
                         ", ".join(per.index[per == hi]), int((per < 0).sum()), int((per > 0).sum())])
    sh.table("2.3 Variazione dall'inizio alla fine del task",
             "Di quanti punti di Δ% il biomarcatore cambia fra l'inizio e la fine del task (valore alla fine meno valore all'inizio; negativo = cala). Per ogni soggetto, media delle sue sessioni. Ultime due colonne: in quanti soggetti cala e in quanti sale.",
             ["Task", "Biomarcatore", "Soggetti", "Media (punti)", "Mediana (punti)", "Minimo (punti)", "Chi",
              "Massimo (punti)", "Chi", "Cala in (soggetti)", "Sale in (soggetti)"],
             rows, block_col=0, group_starts=(3, 9))

    rows = [["Calibrazione", "Tempo per attivare il bersaglio (s)",
             *summary(cal_mean, cal_mean_stats, col(cal_mean, "Onset to maxConfidence"))],
            ["Montaggio", "Durata del montaggio (s)", *summary(vise_mean, vise_mean_stats, "Task duration (s)")]]
    sh.table("2.4 Tempi",
             "Calibrazione: secondi dall'inizio di un trial al momento in cui il bersaglio si attiva (solo i trial attivati). Montaggio: secondi passati nelle 4 azioni. Per ogni soggetto, media delle sue sessioni.",
             ["Task", "Misura", "Soggetti", "Media (s)", "Mediana (s)", "Minimo (s)", "Massimo (s)"], rows)

    not_activated = cal_mean["Trials per session"] - cal_mean[col(cal_mean, "Successes per session")]
    rows = [["Calibrazione", "Trial non attivati per calibrazione (su 12)", *describe(not_activated)],
            ["Montaggio", "Selezioni sbagliate per montaggio", *summary(vise_mean, vise_mean_stats, "Wrong selections")]]
    sh.table("2.5 Errori",
             "Calibrazione: trial in cui il bersaglio non si è attivato. Montaggio: selezioni del pezzo sbagliato. Per ogni soggetto, media delle sue sessioni. Media, mediana, minimo e massimo fra i soggetti.",
             ["Task", "Misura", "Soggetti", "Media", "Mediana", "Minimo", "Massimo"], rows)

    labels = (("all", "Le tre azioni Assemble insieme"),) + tuple((a, a) for a in ITR_ACTIONS)
    rows = [[label, *describe(data["itr_vise_subject"][key].values())] for key, label in labels]
    sh.table("2.6 ITR del montaggio",
             "Bit al minuto (formula di Wolpaw): selezioni corrette e sbagliate nel tempo delle azioni. Explode Vise è escluso (un solo tag). Scelte possibili (N) = tag visibili insieme in ogni Assemble (neuroTagQtyLevel): con 4 i tag sono tutti a schermo e restano selezionabili fino alla fine dell'azione. Per ogni soggetto, media dei suoi montaggi.",
             ["Azioni", "Soggetti", "Media (bit/min)", "Mediana (bit/min)", "Minimo (bit/min)", "Massimo (bit/min)"], rows)

    sus, sus_stats, items = data["sus"], data["sus_stats"], data["sus_items"]
    score = col(sus, "SUS score")
    sh.table("2.7 SUS: punteggio",
             "Punteggio del questionario di usabilità, da 0 a 100. Media, mediana, minimo e massimo fra i soggetti.",
             ["Misura", "Soggetti", "Media", "Mediana", "Minimo", "Massimo"],
             [["Punteggio SUS", *summary(sus, sus_stats, score)]])
    order = ["Best imaginable", "Excellent", "Good", "Okay", "Poor"]
    limits = {"Best imaginable": "da 84,1", "Excellent": "da 77,2", "Good": "da 71,1",
              "Okay": "da 51,7", "Poor": "sotto 51,7"}
    rows = [[r, limits[r], int((sus["Rating"] == r).sum()), ", ".join(sus.loc[sus["Rating"] == r, "Subject"]) or "nessuno"]
            for r in order]
    sh.table("2.8 SUS: giudizio a parole",
             "Quanti soggetti cadono in ogni giudizio.",
             ["Giudizio", "Punteggio", "Soggetti", "Chi"], rows)
    rows = []
    for i in range(1, 11):
        kind = "positiva: 5 è la risposta migliore" if i % 2 else "negativa: 1 è la risposta migliore"
        _, mean, median, lo, hi = summary(sus, sus_stats, f"Q{i}")
        rows.append([f"Q{i}", items.get(f"Q{i}", ""), kind, mean, median, int(lo), int(hi)])
    sh.table("2.9 SUS: le 10 domande",
             "Risposta da 1 (per niente d'accordo) a 5 (del tutto d'accordo). Media, mediana, minimo e massimo fra i soggetti.",
             ["Domanda", "Testo", "Tipo", "Risposta media", "Risposta mediana", "Minimo", "Massimo"], rows)

    rows = []
    for subject in vise_mean["Subject"]:
        for st in data["settings"].get(subject, []):
            values = []
            for key, _ in SETTINGS:
                v = pd.to_numeric(st.get(key), errors="coerce")
                values.append(st.get(key) if pd.isna(v) else (int(v) if float(v).is_integer() else float(v)))
            rows.append([subject, *values])
    sh.table("2.10 Impostazioni del NextMind scelte dal soggetto per il montaggio",
             "Una riga per soggetto: le impostazioni sono uguali nei suoi due montaggi. Fra parentesi il nome del campo nel file nextmind_settings.csv.",
             ["Soggetto"] + [label for _, label in SETTINGS], rows)
    sh.finish()


def sheet_cases(wb, data, cases):
    sh = Sheet(wb, "casi_particolari")
    cal, _ = data["cal"]
    vise, _ = data["vise"]
    cal_mean, cal_mean_stats = data["cal_mean"]
    vise_mean, vise_mean_stats = data["vise_mean"]
    sus, sus_stats, trends = data["sus"], data["sus_stats"], data["trends"]
    by_code, action_subject = data["by_code"], data["action_subject"]
    score = col(sus, "SUS score")
    succ = col(cal, "Successes")
    succ_mean = col(cal_mean, "Successes per session")
    onset, onset_mean = col(cal, "Onset to maxConfidence"), col(cal_mean, "Onset to maxConfidence")

    def median(frame, column):
        return float(pd.to_numeric(frame[column], errors="coerce").median())

    rows = []
    for subject, role, why in cases:
        d = vise_mean.loc[vise_mean["Subject"] == subject, "Task duration (s)"]
        s = sus.loc[sus["Subject"] == subject, score]
        rows.append([role, subject, why, float(d.iloc[0]) if len(d) else None, float(s.iloc[0]) if len(s) else None])
    sh.table("3.1 Chi sono i casi",
             "Medio, migliore e peggiore sono scelti sulla durata del montaggio (media dei due montaggi). Gli altri hanno un punteggio SUS fino a 60.",
             ["Caso", "Soggetto", "Perché", "Durata media del montaggio (s)", "Punteggio SUS"], rows)

    def biomarker_rows(frame, group, group_stats, task_label):
        out = []
        for subject, role, _ in cases:
            for _, r in frame[frame["Subject"] == subject].iterrows():
                n = str(r["Session"]).rsplit("_", 1)[1]
                tr = trends[(trends["Subject"] == subject) & (trends["Task"] == f"{task_label} {n}")]
                t = tr.iloc[0] if len(tr) else None
                for code, name in BIOMARKERS:
                    column, gcol = col(frame, f"{code} "), col(group, f"{code} ")
                    value = float(r[column])
                    out.append([role, subject, int(n), name, value,
                                float(group_stats.loc["Mean", gcol]), median(group, gcol),
                                TREND_IT.get(t[col(tr, f"{code} trend (")], "n/d") if t is not None else "n/d",
                                float(t[f"{code} change start → end"]) if t is not None else None])
        return out

    bio_headers = ["Caso", "Soggetto", "Sessione", "Biomarcatore", "Livello (Δ%)",
                   "Media del gruppo (Δ%)", "Mediana del gruppo (Δ%)",
                   "Andamento", "Variazione inizio → fine"]
    sh.table("3.2 Calibrazione intera: biomarcatori",
             "Una riga per ogni calibrazione del soggetto e per ogni biomarcatore. Livello: % rispetto al riposo. Media e mediana del gruppo: un valore per soggetto. Andamento: cosa fa durante la calibrazione.",
             bio_headers, biomarker_rows(cal, cal_mean, cal_mean_stats, "Calibration"),
             block_col=1, group_starts=(5, 7))

    rows = []
    for subject, role, _ in cases:
        for _, r in cal[cal["Subject"] == subject].iterrows():
            rows.append([role, subject, int(str(r["Session"]).rsplit("_", 1)[1]),
                         float(r[onset]) if pd.notna(r[onset]) else None,
                         int(r[succ]), int(r["Trials"] - r[succ])])
    not_activated = cal_mean["Trials per session"] - cal_mean[succ_mean]
    rows.append(["Media del gruppo", "", "", float(cal_mean_stats.loc["Mean", onset_mean]),
                 float(cal_mean_stats.loc["Mean", succ_mean]), float(not_activated.mean())])
    rows.append(["Mediana del gruppo", "", "", median(cal_mean, onset_mean), median(cal_mean, succ_mean),
                 float(not_activated.median())])
    sh.table("3.3 Calibrazione intera: tempi ed errori",
             "Una riga per ogni calibrazione. Ogni calibrazione ha 12 trial. Media e mediana del gruppo: un valore per soggetto (la media delle sue calibrazioni).",
             ["Caso", "Soggetto", "Sessione", "Tempo per attivare il bersaglio (s)", "Trial attivati",
              "Trial non attivati"], rows, block_col=1)

    sh.table("3.4 Montaggio intero: biomarcatori",
             "Una riga per ogni montaggio del soggetto e per ogni biomarcatore. Livello: % rispetto al riposo. Media e mediana del gruppo: un valore per soggetto. Andamento: cosa fa durante il montaggio.",
             bio_headers, biomarker_rows(vise, vise_mean, vise_mean_stats, "Vise Task"),
             block_col=1, group_starts=(5, 7))

    rows = []
    for subject, role, _ in cases:
        for _, r in vise[vise["Subject"] == subject].iterrows():
            rows.append([role, subject, int(str(r["Session"]).rsplit("_", 1)[1]), float(r["Task duration (s)"]),
                         int(r["Correct selections"]), int(r["Wrong selections"]),
                         data["itr_vise_session"].get((subject, r["Session"]), {}).get("all")])
    _, itr_mean, itr_median, _, _ = describe(data["itr_vise_subject"]["all"].values())
    rows.append(["Media del gruppo", "", "", float(vise_mean_stats.loc["Mean", "Task duration (s)"]),
                 float(vise_mean_stats.loc["Mean", "Correct selections"]),
                 float(vise_mean_stats.loc["Mean", "Wrong selections"]), itr_mean])
    rows.append(["Mediana del gruppo", "", "", median(vise_mean, "Task duration (s)"),
                 median(vise_mean, "Correct selections"), median(vise_mean, "Wrong selections"), itr_median])
    sh.table("3.5 Montaggio intero: tempi, errori, ITR",
             "Una riga per ogni montaggio. Durata e selezioni: tutte e 4 le azioni. ITR: bit al minuto delle tre azioni Assemble insieme (Explode Vise escluso). Media e mediana del gruppo: un valore per soggetto (la media dei suoi due montaggi).",
             ["Caso", "Soggetto", "Sessione", "Durata (s)", "Selezioni corrette", "Selezioni sbagliate",
              "ITR delle tre Assemble (bit/min)"],
             rows, block_col=1)

    metrics = [by_code[code] for code, _ in BIOMARKERS] + ["correct_selection_interval", "wrong_selections"]
    rows = []
    for subject, role, _ in cases:
        for _, r in vise[vise["Subject"] == subject].iterrows():
            t = data["session_tables"].get((subject, r["Session"]), {})
            for action in ACTIONS:
                a = t.get(action)
                if not a:
                    continue
                levels = [float(a.get(by_code[code])) for code, _ in BIOMARKERS]
                rows.append([role, subject, int(str(r["Session"]).rsplit("_", 1)[1]), action, *levels,
                             float(a.get("correct_selection_interval")), int(a.get("wrong_selections")),
                             data["itr_vise_session"].get((subject, r["Session"]), {}).get(action)])
    group = group_action_tables()
    for action in ACTIONS:
        t = group.get(action)
        if t:
            rows.append(["Media del gruppo", "", "", action,
                         *[float(t.get(m)) for m in metrics[:3]],
                         *[float(t.get(m)) for m in metrics[3:]],
                         describe(data["itr_vise_subject"].get(action, {}).values())[1]])
    for action in ACTIONS:
        per = action_subject.get(action, {})
        if per:
            med = [float(np.nanmedian([v.get(m, np.nan) for v in per.values()])) for m in metrics]
            rows.append(["Mediana del gruppo", "", "", action, *med[:3], *med[3:],
                         describe(data["itr_vise_subject"].get(action, {}).values())[2]])
    sh.table("3.6 Montaggio per azione",
             "Le 4 azioni di ogni montaggio. Livello dei biomarcatori (% rispetto al riposo), secondi fra una selezione corretta e la successiva, selezioni sbagliate, ITR dell'azione (Explode Vise: non calcolabile, un solo tag). Media e mediana del gruppo: un valore per soggetto (la media dei suoi due montaggi).",
             ["Caso", "Soggetto", "Sessione", "Azione", "CL (Δ%)", "CS (Δ%)", "AT (Δ%)",
              "Secondi fra due selezioni corrette", "Selezioni sbagliate", "ITR (bit/min)"],
             rows, block_col=1, group_starts=(4, 7))

    rows = []
    for subject, role, _ in cases:
        r = sus[sus["Subject"] == subject]
        if len(r):
            r = r.iloc[0]
            rows.append([role, subject, float(r[score]), r["Rating"], *[int(r[f"Q{i}"]) for i in range(1, 11)]])
    rows.append(["Media del gruppo", "", float(sus_stats.loc["Mean", score]), "",
                 *[float(sus_stats.loc["Mean", f"Q{i}"]) for i in range(1, 11)]])
    rows.append(["Mediana del gruppo", "", median(sus, score), "",
                 *[median(sus, f"Q{i}") for i in range(1, 11)]])
    sh.table("3.7 SUS",
             "Punteggio (0-100), giudizio a parole e le 10 risposte (da 1 a 5). Domande dispari: 5 è la risposta migliore. Domande pari: 1 è la risposta migliore.",
             ["Caso", "Soggetto", "Punteggio", "Giudizio"] + [f"Q{i}" for i in range(1, 11)], rows, group_starts=(4,))

    sh.finish()


def ignored_recordings():
    """``IGNORE_RECORDINGS`` of modules/CONSTANTS.py (left out of the single-session trends)."""
    f = ROOT / "modules" / "CONSTANTS.py"
    m = re.search(r"^IGNORE_RECORDINGS\s*=\s*\[(.*?)\]", f.read_text(encoding="utf-8"), re.M | re.S) if f.is_file() else None
    return re.findall(r"['\"](Sub\d+)['\"]", m.group(1)) if m else []


def inclusion_rows(cog, cal, vise, sus, data, cases):
    """One readme row per subject: what the subject is in and what it is left out of."""
    ignored = ignored_recordings()
    roles = {s: r for s, r, _ in cases}
    out = []
    for subject in sorted(set(cal["Subject"]) | set(cog["Subject"]), key=lambda x: int(re.sub(r"\D", "", x))):
        c = cog[cog["Subject"] == subject]
        tests = [t for t in TESTS if len(c) and pd.notna(c.iloc[0].get(col(cog, f"{t} RT mean")))]
        n_cal, n_vise = int((cal["Subject"] == subject).sum()), int((vise["Subject"] == subject).sum())
        parts = [f"Test cognitivi: {', '.join(tests) or 'nessuno'}.", f"Calibrazioni: {n_cal}.", f"Montaggi: {n_vise}."]
        out_of = [f"{t} (test non registrato)" for t in TESTS if t not in tests]
        if subject in ignored:
            out_of.append("andamenti delle singole sessioni NextMind, tabella 2.2 (IGNORE_RECORDINGS in modules/CONSTANTS.py)")
        if not n_vise:
            out_of.append("montaggio, ITR, impostazioni (2.10) e scelta dei casi: non ha fatto il montaggio")
        elif subject not in data["itr_vise_subject"]["all"]:
            out_of.append("ITR (1 tag visibile alla volta: nessuna scelta)")
        parts.append("Escluso da: " + "; ".join(out_of) + "." if out_of else "Incluso in tutte le tabelle di gruppo.")
        if (sus["Subject"] == subject).any():
            parts.append("SUS: sì" + (", ma riguarda solo la calibrazione." if not n_vise else "."))
        if subject in roles:
            parts.append(f"Caso particolare: {roles[subject]}.")
        out.append((subject, " ".join(parts)))
    return out


# =============================================================================
# README
# =============================================================================

def readme_sections(n_subjects, n_vise, inclusion):
    return [
        ("Cosa è questo file", [
            ("Contenuto",
             "La valutazione dell'esperimento in tre schede: i test cognitivi, i task con il NextMind, "
             "i casi particolari. La spiegazione a parole è in evaluation.docx."),
            ("Da dove vengono i numeri",
             "Dai file già prodotti: RESULTS/subject_summary.xlsx, RESULTS/variation_summary.xlsx e i "
             "variations.xlsx dei soggetti. Qui non si ricalcola niente dall'EEG."),
            ("Cosa viene calcolato qui",
             "Solo quello che non è in nessun file, partendo dai valori già salvati: l'ITR del montaggio "
             "(formula di Wolpaw), i trial non attivati (trial meno trial attivati), le mediane."),
            ("Cosa viene letto da RECORDS",
             "Solo le impostazioni del NextMind (nextmind_settings.csv di ogni soggetto). Non sono nei "
             "file prodotti dall'analisi."),
            ("Soggetti",
             f"{n_subjects} soggetti hanno fatto test cognitivi e calibrazione; {n_vise} hanno fatto anche il "
             f"montaggio. Il numero usato è scritto in ogni tabella."),
        ]),
        ("Parole usate in tutte le schede", [
            ("Biomarcatori",
             "Tre misure ricavate dall'EEG: carico cognitivo (CL), stress cognitivo (CS), attenzione (AT)."),
            ("Livello (Δ%)",
             "Quanto il biomarcatore sta sopra o sotto il valore a riposo, in percentuale. 0 = come a riposo; "
             "+50 = 50% sopra il riposo; -30 = 30% sotto. È la media su tutta la durata del task: dice "
             "quanto è alto, non se sale o scende."),
            ("Andamento",
             "Cosa fa il biomarcatore dall'inizio alla fine del task: cresce, cala, resta fermo, sale poi "
             "scende, scende poi sale. \"Fermo\" vuol dire che non si riesce a mostrare una direzione."),
            ("Variazione inizio → fine",
             "Di quanti punti di Δ% il biomarcatore cambia fra l'inizio e la fine del task. Come si ottiene: "
             "il task è diviso in 10 parti uguali; di ogni parte si prende il valore centrale (mediana); si "
             "traccia la linea che segue meglio questi 10 punti (una curva, se il biomarcatore sale e poi "
             "scende o il contrario); la variazione è il valore della linea alla fine meno quello all'inizio. Esempio: inizio +40%, fine +10% → variazione -30 punti. "
             "Negativa = cala, positiva = sale. Già calcolata nell'analisi (subject_summary.xlsx, scheda trends)."),
            ("Andamento di un soggetto",
             "Descrive quel soggetto e basta: usa solo i suoi dati. Non è una prova: le finestre EEG si "
             "sovrappongono, quindi il p di un soggetto viene più piccolo del vero. Per questo non si "
             "corregge e le tabelle contano i soggetti, senza test (trends.xlsx, scheda subject_task_trends)."),
            ("Media, Mediana, Minimo, Massimo",
             "Calcolati fra i soggetti, con un valore per soggetto. Se il soggetto ha più sessioni (per "
             "esempio 3 calibrazioni), il suo valore è la media delle sue sessioni, già salvata in "
             "subject_summary.xlsx (schede calibration_mean e visechallenge_mean). Così ogni soggetto "
             "conta una volta. La mediana è il valore centrale: metà dei soggetti sta sotto, metà sopra. "
             "A differenza della media, un solo valore estremo non la sposta."),
            ("Soggetti / Sessioni", "Quanti soggetti (o quante sessioni) hanno un valore per quella misura."),
            ("Media del gruppo, Mediana del gruppo",
             "Righe o colonne grigie nelle tabelle dei casi: media e mediana dei soggetti, calcolate come "
             "sopra (un valore per soggetto). Servono a confrontare il caso con gli altri."),
            ("ITR",
             "Information Transfer Rate, in bit al minuto: quanta informazione il soggetto trasmette al "
             "sistema. Formula di Wolpaw: bit per selezione = log2(N) + P·log2(P) + (1-P)·log2((1-P)/(N-1)), "
             "con P = quota di selezioni corrette e N = scelte possibili; ITR = bit per selezione × "
             "selezioni / minuti. Montaggio: si usano solo le tre azioni Assemble (4 selezioni corrette "
             "ciascuna); Explode Vise ha un solo tag, quindi nessuna scelta, ed è escluso. N = tag "
             "visibili insieme in ogni azione Assemble (neuroTagQtyLevel, tabella 2.10): con 4 i tag sono "
             "tutti a schermo e restano selezionabili fino alla fine dell'azione. Per un'azione: selezioni corrette e sbagliate e "
             "durata di quell'azione. Per le tre insieme: selezioni e durate sommate. Con 1 tag "
             "visibile alla volta non c'è scelta e l'ITR non è calcolabile (cella vuota). Più alto = meglio."),
            ("SUS",
             "System Usability Scale: questionario di 10 domande sull'usabilità, punteggio da 0 a 100. "
             "Giudizio a parole: Best imaginable da 84,1; Excellent da 77,2; Good da 71,1; Okay da 51,7; "
             "Poor sotto."),
        ]),
        ("Scheda test_cognitivi", [
            ("1.1", "Livello dei tre biomarcatori in Stroop, SART e Arithmetic."),
            ("1.2", "Andamento dei biomarcatori durante ogni test: numero di soggetti per tipo di andamento."),
            ("1.3", "Tempo di risposta medio."),
            ("1.4", "Risposte sbagliate e risposte non date in tempo."),
            ("1.5", "Chi ha il valore più basso e più alto in ogni misura."),
            ("1.6", "Chi ha un picco a metà test (andamento \"sale poi scende\")."),
        ]),
        ("Scheda nextmind", [
            ("2.1", "Livello dei biomarcatori in calibrazione e nel montaggio (interi)."),
            ("2.2", "Andamento durante ogni sessione. Calibrazione 1, 2, 3: la prima, seconda, terza "
                    "calibrazione di chi le ha fatte. Montaggio 1 e 2: il primo e il secondo."),
            ("2.3", "Variazione dall'inizio alla fine della calibrazione e del montaggio: un valore per soggetto, e in quanti soggetti il biomarcatore cala o sale."),
            ("2.4", "Tempi: quanto serve per attivare il bersaglio in calibrazione; quanto dura il montaggio."),
            ("2.5", "Errori: trial non attivati in calibrazione; selezioni sbagliate nel montaggio."),
            ("2.6", "ITR del montaggio."),
            ("2.7 - 2.9", "SUS: punteggio, giudizio a parole, risposta a ognuna delle 10 domande."),
            ("2.10", "Le impostazioni del NextMind che ogni soggetto ha scelto prima del montaggio."),
        ]),
        ("Scheda casi_particolari", [
            ("3.1", "Chi sono i casi e perché sono stati scelti."),
            ("3.2 - 3.3", "Calibrazione intera di ogni caso: biomarcatori, poi tempi ed errori."),
            ("3.4 - 3.5", "Montaggio intero di ogni caso: biomarcatori, poi tempi, errori e ITR."),
            ("3.6", "Le 4 azioni del montaggio: Explode Vise (aprire la morsa), Assemble Left, Center, "
                    "Right (montare i pezzi di sinistra, centro, destra), con l'ITR di ogni azione Assemble."),
            ("3.7", "SUS di ogni caso, con le 10 risposte."),
        ]),
        ("Chi è incluso in cosa", inclusion),
    ]


# =============================================================================
# MAIN
# =============================================================================

def main():
    for f in (SUBJECTS_FILE, GROUP_FILE, TRENDS_FILE):
        if not f.is_file():
            raise SystemExit(f"{f} non trovato: eseguire prima le opzioni 5 e 9 di VALIDATION.py.")

    cog, cog_stats = read_sheet("cognitive_tests")
    cal, cal_stats = read_sheet("calibration")
    cal_mean, cal_mean_stats = read_sheet("calibration_mean")
    vise, vise_stats = read_sheet("visechallenge")
    vise_mean, vise_mean_stats = read_sheet("visechallenge_mean")
    trends = read_trends()
    sus_raw = pd.read_excel(SUBJECTS_FILE, sheet_name="sus")
    sus, sus_stats = read_sheet("sus")
    items = {str(r["Subject"]): re.sub(r"\s*\[.*\]\s*$", "", str(r["Q1"]))
             for _, r in sus_raw.iterrows() if re.match(r"^Q\d+$", str(r["Subject"]))}

    # biomarker name (ratio.tli.avg ...) -> CL / CS / AT, read from the column headers
    for code, _ in BIOMARKERS:
        name = re.search(r"\((.+)\)", col(cal, f"{code} ")).group(1)
        _BIOMARKER_NAMES[name.lower()] = code
    counts = group_trend_counts(trends)

    # ITR: one value per session, then the mean of the sessions of each subject
    settings = {s: nextmind_settings(s) for s in vise_mean["Subject"]}
    itr_vise_session, session_tables = {}, {}
    for _, r in vise.iterrows():
        tags = pd.to_numeric((settings.get(r["Subject"]) or [{}])[0].get("neuroTagQtyLevel"), errors="coerce")
        session_tables[(r["Subject"], r["Session"])] = action_tables(r["Subject"], r["Session"])
        itr_vise_session[(r["Subject"], r["Session"])] = assembly_itr(
            session_tables[(r["Subject"], r["Session"])], 0 if pd.isna(tags) else int(tags))

    # Each action: one value per subject (mean of the subject's sessions), for the medians
    by_code = {code: name for name, code in _BIOMARKER_NAMES.items()}
    metrics = [by_code[c] for c, _ in BIOMARKERS] + ["correct_selection_interval", "wrong_selections"]
    action_subject = {}
    for (subject, _), tables in session_tables.items():
        for action, t in tables.items():
            if action in ACTIONS:
                acc = action_subject.setdefault(action, {}).setdefault(subject, {})
                for m in metrics:
                    acc.setdefault(m, []).append(float(t.get(m, np.nan)))
    for per in action_subject.values():
        for subject, acc in per.items():
            per[subject] = {m: float(np.nanmean(v)) for m, v in acc.items()}


    def per_subject(sessions):
        out = {}
        for (subject, _), value in sessions.items():
            if value is not None:
                out.setdefault(subject, []).append(value)
        return {s: sum(v) / len(v) for s, v in out.items()}

    data = {"cal": (cal, cal_stats), "cal_mean": (cal_mean, cal_mean_stats),
            "vise": (vise, vise_stats), "vise_mean": (vise_mean, vise_mean_stats),
            "trends": trends, "sus": sus, "sus_stats": sus_stats, "sus_items": items,
            "itr_vise_session": itr_vise_session, "session_tables": session_tables,
            "action_subject": action_subject, "by_code": by_code,
            "itr_vise_subject": {key: per_subject({k: v.get(key) for k, v in itr_vise_session.items()})
                                 for key in ("all",) + ITR_ACTIONS},
            "settings": settings}

    # Cases: on the mean duration of the assembly sessions
    duration = vise_mean.set_index("Subject")["Task duration (s)"]
    mean_duration = float(vise_mean_stats.loc["Mean", "Task duration (s)"])
    best, worst = duration.idxmin(), duration.idxmax()
    average = (duration - mean_duration).abs().idxmin()
    score = col(sus, "SUS score")
    low = [s for s in sus.loc[sus[score] <= SUS_LOW, "Subject"] if s in duration.index]
    cases = [(average, "Medio", "durata del montaggio più vicina alla media del gruppo"),
             (best, "Migliore", "montaggio più veloce"),
             (worst, "Peggiore" + (f"; SUS ≤ {SUS_LOW:g}" if worst in low else ""), "montaggio più lento")]
    cases += [(s, f"SUS ≤ {SUS_LOW:g}", f"punteggio SUS fino a {SUS_LOW:g}") for s in low if s != worst]

    wb = Workbook()
    wb.remove(wb.active)
    sheet_cognitive(wb, cog, cog_stats, trends, counts)
    sheet_nextmind(wb, data, counts)
    sheet_cases(wb, data, cases)
    write_readme(wb, readme_sections(len(cal_mean), len(vise_mean),
                                     inclusion_rows(cog, cal, vise, sus, data, cases)))
    wb.save(OUTPUT)
    print(f"Scritto: {OUTPUT}")
    for subject, role, _ in cases:
        print(f"  {role:22s} {subject}")


if __name__ == "__main__":
    main()
