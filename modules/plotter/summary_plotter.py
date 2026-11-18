"""Group-level summary bar plots (from variation_summary.xlsx) and their Tkinter viewer."""

from .. import CONSTANTS as cst
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
import openpyxl
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from ..logging_utils import debug, error, info, warning
from .trend import TREND_ALPHA, TREND_BINS, TREND_MIN_DELTA, classify_trend, trend_text
from .utils import close_tk_window


def _sheet_index(sheet_name):
    """Session number of a ``calibration_<n>`` / ``visechallenge_<n>`` sheet (1 if none)."""
    m = re.search(r"_(\d+)$", str(sheet_name))
    return int(m.group(1)) if m else 1


def _safe_tight_layout(fig):
    """Apply ``tight_layout`` without making the export fail.

    On some figures matplotlib cannot compute the layout and raises an
    exception or emits a ``UserWarning``. In a headless export this must not
    stop anything: the figure is saved anyway, with the default layout, and
    the reason goes to the debug messages.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            fig.tight_layout()
        except Exception as e:
            debug(f"tight_layout not applicable to this figure: {e}")


#: gid of the value labels written next to the bars (see _declutter_value_labels).
VALUE_LABEL_GID = "value_label"


def _value_label(ax, x, y, text, va, fontsize=8):
    """Write the value of a bar at ``(x, y)``; overlaps are fixed later by _declutter_value_labels."""
    return ax.text(x, y, text, ha='center', va=va, fontsize=fontsize, fontweight='bold', gid=VALUE_LABEL_GID)


def _figure_renderer(fig):
    """A renderer of ``fig``, to measure the size of its texts."""
    get = getattr(fig.canvas, "get_renderer", None)
    if get is not None:
        return get()
    try:
        return fig._get_renderer()
    except Exception:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        return FigureCanvasAgg(fig).get_renderer()


def _declutter_value_labels(fig, rounds=4):
    """Move the bar value labels of ``fig`` so that none overlaps another.

    The labels are placed one at a time, the one closest to zero first. A
    label that overlaps one already placed is pushed away from its bar: up if
    it sits above the bar, down if it sits below. Then the Y limits grow to
    contain every label. Growing the limits brings the labels closer to each
    other, so the check is repeated a few times.
    """
    try:
        renderer = _figure_renderer(fig)
    except Exception as e:
        debug(f"no renderer to place the value labels: {e}")
        return
    from matplotlib.transforms import Bbox

    def _box(t):
        """Extent of a label in pixels, with a small margin so labels never touch."""
        b = t.get_window_extent(renderer)
        return Bbox.from_extents(b.x0 - 6, b.y0 - 2, b.x1 + 6, b.y1 + 2)

    for ax in fig.axes:
        texts = [t for t in ax.texts if t.get_gid() == VALUE_LABEL_GID and t.get_visible()]
        if not texts:
            continue
        for _ in range(rounds):
            moved = False
            placed = []
            for t in sorted(texts, key=lambda t: abs(t.get_position()[1])):
                box = _box(t)
                for _guard in range(60):
                    hit = next((b for b in placed if box.overlaps(b)), None)
                    if hit is None:
                        break
                    shift = (hit.y1 - box.y0 + 2) if t.get_va() == 'bottom' else -(box.y1 - hit.y0 + 2)
                    px, py = ax.transData.transform(t.get_position())
                    t.set_position(ax.transData.inverted().transform((px, py + shift)))
                    box = _box(t)
                    moved = True
                placed.append(box)
            inv = ax.transData.inverted()
            ys = [inv.transform((0, y))[1] for b in placed for y in (b.y0, b.y1)]
            lo, hi = ax.get_ylim()
            new_lo, new_hi = min(lo, min(ys)), max(hi, max(ys))
            if new_lo < lo or new_hi > hi:
                pad = 0.04 * (new_hi - new_lo)
                ax.set_ylim(new_lo - pad if new_lo < lo else lo, new_hi + pad if new_hi > hi else hi)
                moved = True
            if not moved:
                break


def _save_pdf(fig, path):
    """Save the figure as a vector PDF and return the written path.

    Collects the common tail of every export: layout, saving and a progress
    line on the terminal.
    """
    _safe_tight_layout(fig)
    _declutter_value_labels(fig)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    print(f"  -> Saved {path.name}")
    return path


#: PDFs of the cognitive tasks: (view, file name, size in inches).
_TASKS_PDF = (
    (0, "1_tasks_cognitive_variations.pdf", (8.5, 4.8)),
    (1, "1_tasks_reaction_times.pdf", (7.0, 4.5)),
    (2, "1_tasks_responses_accuracy.pdf", (8.5, 4.8)),
)

#: PDFs of the calibration. View ``None`` means the renderer gets the whole
#: figure, because it draws two side-by-side panels instead of one.
_CALIB_PDF = (
    (0, "2_calibration_cognitive_variations.pdf", (7.5, 4.8)),
    (None, "2_calibration_performance.pdf", (10.0, 4.5)),
)

#: PDFs of each visechallenge condition. The file name gets the prefix
#: ``3_visetask_<condition number>_``. Same convention as ``_CALIB_PDF`` for
#: view ``None``.
_VISE_PDF = (
    (0, "global_cognitive_variations.pdf", (7.5, 4.8)),
    (None, "global_performance.pdf", (10.0, 4.5)),
    (4, "action_cognitive_variations.pdf", (9.5, 4.8)),
    (5, "action_selection_interval.pdf", (7.5, 4.5)),
    (6, "assembly_phases_cognitive_differences.pdf", (9.5, 4.8)),
)

#: Views of the comparison by background sound: task -> [(view key, combobox label)].
#: The PDF of each view is ``4_sound_<calibration|visetask>_<view key>.pdf``.
SOUND_VIEWS = {
    "calibration": [
        ("cognitive", "Cognitive Variations % (CL, CS, AT)"),
        ("time", "Mean Time to maxConfidence == 1 (s)"),
        ("succ", "Trials with maxConfidence == 1 Count"),
    ],
    "visechallenge": [
        ("cognitive", "Global: Cognitive Variations %"),
        ("selections", "Global: Selections (Correct vs Wrong)"),
        ("dur", "Global: Mean Action Duration (s)"),
        ("int", "Global: Mean Interval between 2 Correct Selections (s)"),
    ],
}

#: Bar color of each sound category in the single-value views.
_SOUND_COLORS = {"No sound": "#7f8c8d", "Ambient": "#16a085", "Office": "#8e44ad"}


class SummaryPlotter:
    """
    Data aggregator and renderer for group-level summary bar plots.
    Loads aggregated group statistics (Mean ± Std) directly from variation_summary.xlsx
    without recomputing variations or subtracting baseline.
    """

    @staticmethod
    def _format_biomarker_latex(bm_code):
        """
        Format internal biomarker identifier into clean LaTeX mathtext or extended name.
        """
        code = str(bm_code).strip()
        clean = code
        if clean.startswith("ratio."):
            clean = clean[len("ratio."):]
        elif clean.startswith("band."):
            clean = clean[len("band."):]
        if clean.endswith(".avg"):
            clean = clean[:-len(".avg")]

        clean_lower = clean.lower()
        if clean_lower == "tli":
            return "Task Load Index"
        elif clean_lower == "ei":
            return "Engagement Index"
        elif clean_lower == "btr":
            return "Beta-to-Theta Ratio"
        elif clean_lower in ["betah", "beta_high", "betahigh"]:
            return r"$\beta_{\mathrm{high}}$"
        elif clean_lower in ["betal", "beta_low", "betalow"]:
            return r"$\beta_{\mathrm{low}}$"
        elif clean_lower == "beta":
            return r"$\beta$"
        elif clean_lower == "alpha":
            return r"$\alpha$"
        elif clean_lower == "theta":
            return r"$\theta$"
        elif clean_lower == "gamma":
            return r"$\gamma$"
        elif clean_lower == "delta":
            return r"$\delta$"
        return clean

    @staticmethod
    def _get_cognitive_metric_label(dim_name, bm_code, newline=False):
        """
        Combine cognitive dimension name and biomarker LaTeX string.
        """
        bm_str = SummaryPlotter._format_biomarker_latex(bm_code)
        sep = "\n" if newline else " "
        return f"{dim_name}{sep}({bm_str})"

    @staticmethod
    def _get_mean_std(val):
        """
        Safely unpack (mean, std) tuple, list, or single value.
        """
        if val is None:
            return 0.0, 0.0
        if isinstance(val, (tuple, list)):
            if len(val) == 2 and not isinstance(val[0], (tuple, list)):
                m, s = val
                return float(m) if m is not None and not np.isnan(m) else 0.0, float(s) if s is not None and not np.isnan(s) else 0.0
            elif len(val) > 2:
                arr = [x for x in val if x is not None and not np.isnan(x)]
                if not arr:
                    return 0.0, 0.0
                return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            elif len(val) == 1:
                m = val[0]
                return float(m) if m is not None and not np.isnan(m) else 0.0, 0.0
            else:
                return 0.0, 0.0
        try:
            return float(val), 0.0
        except (ValueError, TypeError) as e:
            debug(f"non-numeric value in the sheet, read as 0.0: {val!r} ({e})")
            return 0.0, 0.0

    @staticmethod
    def _parse_sheet_sections(ws):
        """
        Parse multi-table worksheet into a dictionary of DataFrames keyed by section title.
        """
        sections = {}
        current_sec = None
        headers = None
        current_rows = []

        for r in ws.iter_rows(values_only=True):
            if not r or not any(r):
                continue
            first_val = str(r[0]).strip() if r[0] is not None else ""
            if not first_val:
                continue
            if first_val.lower().startswith("task:") or first_val.lower().startswith("action:") or first_val == "Global":
                if current_sec and current_rows and headers:
                    sections[current_sec] = pd.DataFrame(current_rows, columns=headers)
                current_sec = first_val
                headers = None
                current_rows = []
                continue
            if first_val == "Metric":
                headers = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(r)]
                continue
            if headers is not None:
                current_rows.append(r[:len(headers)])

        if current_sec and current_rows and headers:
            sections[current_sec] = pd.DataFrame(current_rows, columns=headers)
        elif not current_sec and current_rows and headers:
            sections["_default_"] = pd.DataFrame(current_rows, columns=headers)

        return sections

    @staticmethod
    def _parse_wide_sheet(ws):
        """Parse a side-by-side sheet of ``variation_summary.xlsx``.

        Each section (``Global``, ``Action: ...`` or ``_default_`` when untitled)
        has a ``Metric`` header row whose group labels read ``<name> (sessions:
        n, subjects: k)`` (or ``<name> (subjects: k)``), and a sub-header row
        with the columns of each group (Mean, Std, N and, for the transitions,
        p).

        Returns:
            dict: ``{section: {name: {"df": DataFrame(Metric, <sub-columns>),
            "sessions": n}}}``, groups in sheet order; ``sessions`` is the
            first count of the label.
        """
        label_re = re.compile(r"^(.*?)\s*\((?:sessions|subjects):\s*(\d+)")
        sections = {}
        section = "_default_"
        groups = None  # [(name, n_sessions, first column)]
        sub_cols = ("Mean", "Std", "N")
        expect_sub = False
        for r in ws.iter_rows(values_only=True):
            if expect_sub and r and r[0] is None:
                # Sub-header: the column names of the first group
                expect_sub = False
                if groups:
                    c0 = groups[0][2]
                    width = groups[1][2] - c0 if len(groups) > 1 else len(r) - c0
                    sub_cols = tuple(str(v) for v in r[c0:c0 + width] if v is not None)
                continue
            if not r or r[0] is None or not str(r[0]).strip():
                continue
            first = str(r[0]).strip()
            rest = [c for c in r[1:] if c is not None and str(c).strip()]
            if first == "Metric":
                groups = []
                for col, val in enumerate(r[1:], 1):
                    m = label_re.match(str(val)) if val is not None else None
                    if m:
                        groups.append((m.group(1), int(m.group(2)), col))
                sections[section] = {name: {"df": [], "sessions": n} for name, n, _ in groups}
                expect_sub = True
                continue
            if not rest:  # section title
                section = first
                groups = None
                continue
            if groups:
                for name, _, col in groups:
                    vals = (list(r[col:col + len(sub_cols)]) + [None] * len(sub_cols))[:len(sub_cols)]
                    row = {"Metric": first}
                    row.update({c: pd.to_numeric(v, errors="coerce") for c, v in zip(sub_cols, vals)})
                    sections[section][name]["df"].append(row)
        for sec in sections.values():
            for g in sec.values():
                g["df"] = pd.DataFrame(g["df"], columns=["Metric", *sub_cols])
        return sections

    @staticmethod
    def _extract_metric_ms(df, metric_names):
        """
        Safely extract (Mean, Std) for specified metric name(s) from a section DataFrame.
        """
        if df is None or df.empty:
            return 0.0, 0.0
        if isinstance(metric_names, str):
            metric_names = [metric_names]
        sub = df[df["Metric"].isin(metric_names)]
        if sub.empty:
            return 0.0, 0.0
        row = sub.iloc[0]
        m = row["Mean"] if "Mean" in row else 0.0
        s = row["Std"] if "Std" in row else 0.0
        try:
            m_val = float(m) if pd.notna(m) else 0.0
        except (ValueError, TypeError) as e:
            debug(f"non-numeric mean, read as 0.0: {m!r} ({e})")
            m_val = 0.0
        try:
            s_val = float(s) if pd.notna(s) else 0.0
        except (ValueError, TypeError) as e:
            debug(f"non-numeric standard deviation, read as 0.0: {s!r} ({e})")
            s_val = 0.0
        return m_val, s_val

    @staticmethod
    def _cond_display_name(cond_key):
        """
        Convert condition key (e.g. 'visechallenge_1') to 'Vise Task 1'.
        """
        m = re.match(r"^visechallenge_(\d+)$", cond_key)
        if m:
            return f"Vise Task {m.group(1)}"
        return cond_key.replace("visechallenge_", "Vise Task ").title()

    @staticmethod
    def load_summary_data(results_root=None, validation_dir=None):
        """Load the group summary data directly from ``RESULTS/variation_summary.xlsx``.

        Reading the report instead of recomputing the variations keeps the
        plots numerically identical to the report tables. The report is built
        first if missing. The winning biomarkers of load, stress and attention
        come from ``validation/global.xlsx`` (sheet ``closest``).

        Args:
            results_root: the ``RESULTS`` folder; defaults to ``./RESULTS``.
            validation_dir: the validation folder; defaults to
                ``<results_root>/validation``.

        Returns:
            dict | None: subjects, biomarkers and the mean/std values of the
            cognitive tasks, calibration, Vise conditions, the changes between
            consecutive NextMind sessions and the background-sound groups;
            None if the report cannot be found or built.
        """
        if results_root is None:
            results_root = Path(os.getcwd()) / "RESULTS"
        else:
            results_root = Path(results_root)

        if validation_dir is None:
            validation_dir = results_root / "validation"
        else:
            validation_dir = Path(validation_dir)

        summary_file = results_root / "variation_summary.xlsx"
        if not summary_file.is_file():
            try:
                from modules.validation.variation_evaluation import build_global_report
                build_global_report(results_root, summary_file)
            except Exception as e:
                warning(f"Could not generate variation_summary.xlsx: {e}")

        if not summary_file.is_file():
            error(f"Summary file not found: {summary_file}")
            return None

        recordings = sorted([
            d for d in os.listdir(results_root)
            if (results_root / d).is_dir() and d.startswith("Sub")
        ])

        # Winning biomarkers determination
        global_file = validation_dir / "global.xlsx"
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

        wb = openpyxl.load_workbook(summary_file, data_only=True)

        # Baseline fallback for biomarkers if needed
        if "baseline" in wb.sheetnames:
            sec_bl = SummaryPlotter._parse_sheet_sections(wb["baseline"])
            df_bl = sec_bl.get("_default_")
            if df_bl is not None and not df_bl.empty:
                bms = df_bl["Metric"].dropna().tolist()
                if len(bms) >= 3 and cl_bm == "ratio.tli.avg" and cs_bm == "band.betah.avg" and at_bm == "ratio.ei.avg":
                    cl_bm, cs_bm, at_bm = bms[0], bms[1], bms[2]

        summary_data = {
            "subjects": recordings,
            "biomarkers": {"CL": cl_bm, "CS": cs_bm, "AT": at_bm},
            "cognitive_tasks": {},
            "calibration": {},
            "visechallenge": {},
        }

        # 1. Cognitive Tasks
        if "cognitive_task" in wb.sheetnames:
            sec_cog = SummaryPlotter._parse_sheet_sections(wb["cognitive_task"])
            task_key_map = {
                "sart": ["Task: SART", "Task: sart", "SART"],
                "stroop": ["Task: Stroop", "Task: stroop", "Stroop"],
                "arithmetic": ["Task: Arithmetic", "Task: arithmetic", "Arithmetic", "Task: Arithm", "Arithm"]
            }
            for t_canonical, possible_keys in task_key_map.items():
                df_task = None
                for k in possible_keys:
                    if k in sec_cog:
                        df_task = sec_cog[k]
                        break
                if df_task is None:
                    for k in sec_cog.keys():
                        if t_canonical in k.lower():
                            df_task = sec_cog[k]
                            break

                summary_data["cognitive_tasks"][t_canonical] = {
                    "cl": SummaryPlotter._extract_metric_ms(df_task, cl_bm),
                    "cs": SummaryPlotter._extract_metric_ms(df_task, cs_bm),
                    "at": SummaryPlotter._extract_metric_ms(df_task, at_bm),
                    "rt": SummaryPlotter._extract_metric_ms(df_task, "reactionTime"),
                    "corr": SummaryPlotter._extract_metric_ms(df_task, ["correct_responses", "correct_responses_count"]),
                    "err": SummaryPlotter._extract_metric_ms(df_task, ["error_responses", "error_responses_count"]),
                    "timeout": SummaryPlotter._extract_metric_ms(df_task, ["timeout_responses", "timeout_responses_count"]),
                }

        # 2. Calibration: the "CalibrationMean" group of the side-by-side sheet
        if "calibration" in wb.sheetnames:
            cal_groups = SummaryPlotter._parse_wide_sheet(wb["calibration"]).get("_default_", {})
            df_cal = (cal_groups.get("CalibrationMean") or {}).get("df")
            summary_data["calibration"] = {
                "cl": SummaryPlotter._extract_metric_ms(df_cal, cl_bm),
                "cs": SummaryPlotter._extract_metric_ms(df_cal, cs_bm),
                "at": SummaryPlotter._extract_metric_ms(df_cal, at_bm),
                "time": SummaryPlotter._extract_metric_ms(df_cal, "diff_onset_maxconf_sec"),
                "succ": SummaryPlotter._extract_metric_ms(df_cal, "maxConfidence_success_count"),
            }

        # 3. Vise Task conditions: one column group "Vise Task <n>" per condition
        # (the pooled "ViseChallengeMean" group is not a condition)
        if "visechallenge" in wb.sheetnames:
            conds = SummaryPlotter._vise_conditions(
                SummaryPlotter._parse_wide_sheet(wb["visechallenge"]), cl_bm, cs_bm, at_bm,
            )
            summary_data["visechallenge"] = {
                "visechallenge_" + name.rsplit(" ", 1)[-1]: cond
                for name, cond in conds.items() if re.match(r"^Vise Task \d+$", name)
            }

        # 4. Change between consecutive NextMind sessions
        summary_data["transitions"] = {}
        if "nextmind_transitions" in wb.sheetnames:
            # One table per kind of transition (or one untitled table in the
            # files written before the split): the groups of all of them
            parsed = SummaryPlotter._parse_wide_sheet(wb["nextmind_transitions"])
            for name, g in ((n, g) for groups in parsed.values() for n, g in groups.items()):
                df = g["df"]
                entry = {"n": g["sessions"]}
                for key, bm in (("cl", cl_bm), ("cs", cs_bm), ("at", at_bm)):
                    entry[key] = SummaryPlotter._extract_metric_ms(df, bm)
                    p_row = df[df["Metric"] == bm]["p"] if "p" in df.columns else []
                    entry[f"p_{key}"] = float(p_row.iloc[0]) if len(p_row) and pd.notna(p_row.iloc[0]) else None
                summary_data["transitions"][name] = entry

        # 5. Comparison by background sound: a workbook of its own, written
        # only if a sound is defined (older summaries keep the two sheets in
        # variation_summary.xlsx itself)
        sound_file = results_root / "variation_summary_sound.xlsx"
        wb_sound = openpyxl.load_workbook(sound_file, data_only=True) if sound_file.is_file() else wb
        summary_data["sound"] = SummaryPlotter._load_sound_data(wb_sound, cl_bm, cs_bm, at_bm)

        return summary_data

    @staticmethod
    def _vise_conditions(sections, cl_bm, cs_bm, at_bm, key=lambda name: name):
        """Per-group Vise data (global and per action) of a parsed side-by-side Vise sheet.

        Returns:
            dict: ``{key(name): {"global": {...}, "actions": {action: {...}}, "n": sessions}}``.
        """
        def _metrics(df, with_dur):
            out = {
                "cl": SummaryPlotter._extract_metric_ms(df, cl_bm),
                "cs": SummaryPlotter._extract_metric_ms(df, cs_bm),
                "at": SummaryPlotter._extract_metric_ms(df, at_bm),
                "corr": SummaryPlotter._extract_metric_ms(df, ["correct_selections", "correct_selections_sum"]),
                "wrong": SummaryPlotter._extract_metric_ms(df, ["wrong_selections", "wrong_selections_sum"]),
                "int": SummaryPlotter._extract_metric_ms(df, "correct_selection_interval"),
            }
            if with_dur:
                out["dur"] = SummaryPlotter._extract_metric_ms(df, "action_duration")
            return out

        result = {}
        for name, g in sections.get("Global", {}).items():
            if not g["sessions"]:
                continue
            cond = {"global": _metrics(g["df"], True), "actions": {}, "n": g["sessions"]}
            for sec_name, groups in sections.items():
                if sec_name.startswith("Action:") and name in groups and groups[name]["sessions"]:
                    cond["actions"][sec_name.replace("Action:", "").strip()] = _metrics(groups[name]["df"], False)
            result[key(name)] = cond
        return result

    @staticmethod
    def _load_sound_data(wb, cl_bm, cs_bm, at_bm):
        """Read ``calibration_sound`` and ``vise_sound`` of ``variation_summary_sound.xlsx``.

        Returns:
            dict: ``{"calibration": {label: values}, "visechallenge": {label:
            values}}``, categories in code order (no sound,
            ambient, office) and each ``values`` dict with the session count
            under ``"n"``. Empty dicts if the sheets are missing.
        """
        from modules.validation.sound_background import SOUND_LABELS
        sound = {"calibration": {}, "visechallenge": {}}
        order = list(SOUND_LABELS.values())

        def _cog(df):
            """The three cognitive biomarkers of a section."""
            return {
                "cl": SummaryPlotter._extract_metric_ms(df, cl_bm),
                "cs": SummaryPlotter._extract_metric_ms(df, cs_bm),
                "at": SummaryPlotter._extract_metric_ms(df, at_bm),
            }

        # Calibration: one column group per sound (empty categories skipped)
        if "calibration_sound" in wb.sheetnames:
            for label, g in SummaryPlotter._parse_wide_sheet(wb["calibration_sound"]).get("_default_", {}).items():
                if not g["sessions"]:
                    continue
                sound["calibration"][label] = {
                    **_cog(g["df"]), "n": g["sessions"],
                    "time": SummaryPlotter._extract_metric_ms(g["df"], "diff_onset_maxconf_sec"),
                    "succ": SummaryPlotter._extract_metric_ms(g["df"], "maxConfidence_success_count"),
                }

        # Vise Challenge: the Global section of the side-by-side sheet
        if "vise_sound" in wb.sheetnames:
            for label, cond in SummaryPlotter._vise_conditions(
                    SummaryPlotter._parse_wide_sheet(wb["vise_sound"]), cl_bm, cs_bm, at_bm).items():
                sound["visechallenge"][label] = {**cond["global"], "n": cond["n"]}

        def _sorted(d):
            """Same dict, keys in category order."""
            return {k: d[k] for k in sorted(d, key=lambda x: order.index(x) if x in order else len(order))}

        sound["calibration"] = _sorted(sound["calibration"])
        sound["visechallenge"] = _sorted(sound["visechallenge"])
        return sound

    @staticmethod
    def has_sound_data(data):
        """True if the summary has at least one background-sound category."""
        s = (data or {}).get("sound") or {}
        return bool(s.get("calibration") or s.get("visechallenge"))

    @staticmethod
    def _draw_category_bars(ax, labels, means, stds, colors, fmt):
        """One bar per sound category, with its mean written above it."""
        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, width=0.35, capsize=5, color=colors, edgecolor="#1c2833", alpha=0.9)
        highs = [m + s for m, s in zip(means, stds)]
        y_max = max(highs) if highs and max(highs) > 0 else 1.0
        SummaryPlotter._label_bars(ax, [(bars, means, stds)], y_max * 0.03, fmt, 9, False)
        ax.set_ylim(0, y_max * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, fontweight='bold')
        ax.set_xlim(-0.6, len(labels) - 0.4)

    @staticmethod
    def render_sound_plot(ax, data, task, view_key):
        """
        Render the comparison by background sound of calibration or Vise Task
        (``task`` = "calibration" / "visechallenge"); ``view_key`` is one of
        the keys of ``SOUND_VIEWS[task]``.
        Returns (default_title, default_xlabel, default_ylabel).
        """
        ax.clear()
        sound = (data or {}).get("sound") or {}
        task_title = "NextMind Calibration" if task == "calibration" else "Vise Task"
        src = sound.get(task, {})
        if not src:
            ax.text(0.5, 0.5, "No background sound defined for this task", ha='center', va='center')
            return f"{task_title} - Background Sound", "", "Value"

        cats = list(src.keys())
        xlabels = [f"{c}\n(n={src[c].get('n', 0)})" for c in cats]
        cat_colors = [_SOUND_COLORS.get(c, "#7f8c8d") for c in cats]
        def_xl = "Background sound"

        if view_key == "cognitive":
            SummaryPlotter._draw_cognitive_groups(
                ax, data, xlabels,
                (SummaryPlotter._mean_std_series(src, cats, "cl"),
                 SummaryPlotter._mean_std_series(src, cats, "cs"),
                 SummaryPlotter._mean_std_series(src, cats, "at")),
                xtick_fontsize=9)
            def_title = rf"{task_title} by Background Sound - Cognitive Variations ($\mu \pm \sigma$)"
            def_yl = "Variation (%)"

        elif view_key == "selections":
            c_m, c_s = SummaryPlotter._mean_std_series(src, cats, "corr")
            w_m, w_s = SummaryPlotter._mean_std_series(src, cats, "wrong")
            x = np.arange(len(cats))
            w = 0.3
            b1 = ax.bar(x - w / 2, c_m, yerr=c_s, width=w, capsize=4, label="Correct", color="#27ae60", edgecolor="#196f3d", alpha=0.9)
            b2 = ax.bar(x + w / 2, w_m, yerr=w_s, width=w, capsize=4, label="Wrong", color="#c0392b", edgecolor="#78281f", alpha=0.9)
            highs = [v + s for v, s in zip(c_m + w_m, c_s + w_s)]
            y_max = max(highs) if highs and max(highs) > 0 else 1.0
            SummaryPlotter._label_bars(ax, [(b1, c_m, c_s), (b2, w_m, w_s)], y_max * 0.03,
                                       lambda v, s: f"{v:.1f}", 8, False)
            ax.set_ylim(0, y_max * 1.35)
            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, fontsize=9, fontweight='bold')
            ax.set_xlim(-0.6, len(cats) - 0.4)
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
            def_title = rf"{task_title} by Background Sound - Selections ($\mu \pm \sigma$)"
            def_yl = "Count"

        elif view_key in ("time", "succ", "dur", "int"):
            names = {
                "time": ("Time to Max Confidence", "Time (s)", lambda v, s: f"{v:.2f} s"),
                "succ": ("Successful Trials", "Count", lambda v, s: f"{v:.1f}"),
                "dur": ("Action Duration", "Time (s)", lambda v, s: f"{v:.2f} s"),
                "int": ("Selection Interval", "Time (s)", lambda v, s: f"{v:.2f} s"),
            }
            name, def_yl, fmt = names[view_key]
            means, stds = SummaryPlotter._mean_std_series(src, cats, view_key)
            SummaryPlotter._draw_category_bars(ax, xlabels, means, stds, cat_colors, fmt)
            def_title = rf"{task_title} by Background Sound - {name} ($\mu \pm \sigma$)"

        else:
            ax.text(0.5, 0.5, "View not supported", ha='center', va='center')
            return task_title, "", ""

        ax.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)
        return def_title, def_xl, def_yl

    @staticmethod
    def _mean_std_series(container, keys, field):
        """Two parallel lists: the means and the deviations of a series.

        ``container[k][field]`` is passed to :meth:`_get_mean_std` for every
        ``k`` in ``keys``.
        """
        pairs = [SummaryPlotter._get_mean_std(container[k][field]) for k in keys]
        return [m for m, s in pairs], [s for m, s in pairs]

    @staticmethod
    def _label_bars(ax, gruppi, text_pad, fmt, fontsize, signed):
        """Write the mean above every bar (the deviation is the error bar).

        Args:
            ax: the axes to write on.
            gruppi: list of ``(bars, means, deviations)`` triples.
            text_pad: distance between the top of the bar and the text.
            fmt: function taking mean and deviation and returning the string.
            fontsize: font size.
            signed: if true, negative bars get the label below instead of
                above. Count views do not need it because their values are
                never negative.
        """
        for b_list, m_list, s_list in gruppi:
            for rect, val, sval in zip(b_list, m_list, s_list):
                if signed and val < 0:
                    y_pos, va = val - sval - text_pad, 'top'
                else:
                    y_pos, va = val + sval + text_pad, 'bottom'
                _value_label(ax, rect.get_x() + rect.get_width() / 2, y_pos, fmt(val, sval), va, fontsize)

    @staticmethod
    def _draw_cognitive_groups(ax, data, xlabels, series, xtick_fontsize=10):
        """Three side-by-side bar series, one per cognitive biomarker.

        Used for the variations per task, per action and for the differences
        between assembly phases: only the data, the X labels and their font
        size change.

        Args:
            ax: the axes to draw on.
            data: the summary dict, used for the biomarker names.
            xlabels: one label per group of three bars.
            series: three ``(means, deviations)`` pairs in the order CL, CS,
                AT, each with one value per label.
            xtick_fontsize: font size of the X tick labels.
        """
        (cl_m, cl_s), (cs_m, cs_s), (at_m, at_s) = series
        x = np.arange(len(xlabels))
        w = 0.25

        lbl_cl, lbl_cs, lbl_at = SummaryPlotter._cognitive_labels(data, newline=False)

        b1 = ax.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label=lbl_cl, color="#2b5c8f", edgecolor="#1a365d", alpha=0.9)
        b2 = ax.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label=lbl_cs, color="#c0392b", edgecolor="#78281f", alpha=0.9)
        b3 = ax.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label=lbl_at, color="#27ae60", edgecolor="#196f3d", alpha=0.9)

        all_vals = cl_m + cs_m + at_m
        all_stds = cl_s + cs_s + at_s
        y_min = min(0, np.nanmin(np.array(all_vals) - np.array(all_stds))) if all_vals else -10
        y_max = max(0, np.nanmax(np.array(all_vals) + np.array(all_stds))) if all_vals else 10
        y_range = max(1.0, y_max - y_min)

        SummaryPlotter._label_bars(
            ax, [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)],
            y_range * 0.04, lambda v, s: f"{v:+.1f}%", 8, True)

        pad_top = max(y_range * 0.45, 2.0)
        pad_bottom = max(y_range * 0.15, 1.0)
        ax.set_ylim(y_min - pad_bottom, y_max + pad_top)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=xtick_fontsize, fontweight='bold')
        ax.set_xlim(-0.6, len(xlabels) - 0.4)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

    @staticmethod
    def _render_tasks_cognitive(ax, data, t_data, valid_tasks, task_labels):
        """View 0: the variations of the three cognitive biomarkers for each task."""
        SummaryPlotter._draw_cognitive_groups(
            ax, data, task_labels,
            (SummaryPlotter._mean_std_series(t_data, valid_tasks, "cl"),
             SummaryPlotter._mean_std_series(t_data, valid_tasks, "cs"),
             SummaryPlotter._mean_std_series(t_data, valid_tasks, "at")),
            xtick_fontsize=10)

        return r"Cognitive Tasks - Cognitive Variations ($\mu \pm \sigma$)", "", "Variation (%)"

    @staticmethod
    def _render_tasks_reaction_times(ax, t_data, valid_tasks, task_labels):
        """View 1: the mean reaction time of each task."""
        rt_m, rt_s = SummaryPlotter._mean_std_series(t_data, valid_tasks, "rt")

        x = np.arange(len(valid_tasks))
        w = 0.35
        bars = ax.bar(x, rt_m, yerr=rt_s, width=w, capsize=4, color="#34495e", edgecolor="#1c2833", alpha=0.9)
        y_max = max([m + s for m, s in zip(rt_m, rt_s)]) if rt_m else 2.0

        SummaryPlotter._label_bars(
            ax, [(bars, rt_m, rt_s)], y_max * 0.03,
            lambda v, s: f"{v:.2f} s", 9, False)

        ax.set_ylim(0, y_max * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=10, fontweight='bold')
        ax.set_xlim(-0.6, len(valid_tasks) - 0.4)

        return r"Cognitive Tasks - Reaction Times ($\mu \pm \sigma$)", "", "Time (s)"

    @staticmethod
    def _render_tasks_accuracy(ax, t_data, valid_tasks, task_labels):
        """View 2: correct, wrong and timed-out responses for each task."""
        c_m, c_s = SummaryPlotter._mean_std_series(t_data, valid_tasks, "corr")
        e_m, e_s = SummaryPlotter._mean_std_series(t_data, valid_tasks, "err")
        to_m, to_s = SummaryPlotter._mean_std_series(t_data, valid_tasks, "timeout")

        x = np.arange(len(valid_tasks))
        w = 0.25
        b1 = ax.bar(x - w, c_m, yerr=c_s, width=w, capsize=4, label="Correct", color="#27ae60", edgecolor="#196f3d", alpha=0.9)
        b2 = ax.bar(x, e_m, yerr=e_s, width=w, capsize=4, label="Error", color="#c0392b", edgecolor="#78281f", alpha=0.9)
        b3 = ax.bar(x + w, to_m, yerr=to_s, width=w, capsize=4, label="Timeout", color="#e67e22", edgecolor="#a04000", alpha=0.9)

        all_high = [v + s for v, s in zip(c_m + e_m + to_m, c_s + e_s + to_s)]
        y_max = max(all_high) if all_high and max(all_high) > 0 else 10.0

        SummaryPlotter._label_bars(
            ax, [(b1, c_m, c_s), (b2, e_m, e_s), (b3, to_m, to_s)],
            y_max * 0.03, lambda v, s: f"{v:.1f}", 8, False)

        ax.set_ylim(0, y_max * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=10, fontweight='bold')
        ax.set_xlim(-0.6, len(valid_tasks) - 0.4)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        return r"Cognitive Tasks - Response Accuracy ($\mu \pm \sigma$)", "", "Count"

    @staticmethod
    def render_tasks_plot(ax, data, view_idx=0):
        """
        Render group-level summary bar plot for cognitive tasks onto given matplotlib Axes.
        Returns (default_title, default_xlabel, default_ylabel).
        """
        ax.clear()
        t_data = data["cognitive_tasks"] if data else {}
        valid_tasks = [t for t in ["sart", "stroop", "arithmetic"] if t in t_data]
        task_display_names = {
            "sart": "SART",
            "stroop": "Stroop",
            "arithmetic": "Arithmetic"
        }
        task_labels = [task_display_names.get(t, t.upper()) for t in valid_tasks]

        if not valid_tasks:
            ax.text(0.5, 0.5, "Cognitive tasks data not available", ha='center', va='center')
            return "Cognitive Tasks", "", "Value"

        if view_idx == 0:
            def_title, def_xl, def_yl = SummaryPlotter._render_tasks_cognitive(
                ax, data, t_data, valid_tasks, task_labels)
        elif view_idx == 1:
            def_title, def_xl, def_yl = SummaryPlotter._render_tasks_reaction_times(
                ax, t_data, valid_tasks, task_labels)
        else:
            def_title, def_xl, def_yl = SummaryPlotter._render_tasks_accuracy(
                ax, t_data, valid_tasks, task_labels)

        ax.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)
        return def_title, def_xl, def_yl

    @staticmethod
    def _cognitive_biomarkers(data):
        """The codes of the three cognitive biomarkers, in the order CL, CS, AT.

        The values come from ``data["biomarkers"]``; if the key is missing, or
        ``data`` is empty, the three default codes written here are used.
        """
        bms = data.get("biomarkers", {}) if data else {}
        return (bms.get("CL", "ratio.tli.avg"),
                bms.get("CS", "band.betah.avg"),
                bms.get("AT", "ratio.ei.avg"))

    @staticmethod
    def _cognitive_labels(data, newline=True):
        """The X-axis labels of the three cognitive biomarkers."""
        cl_bm, cs_bm, at_bm = SummaryPlotter._cognitive_biomarkers(data)
        return [
            SummaryPlotter._get_cognitive_metric_label("Cognitive Load", cl_bm, newline=newline),
            SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", cs_bm, newline=newline),
            SummaryPlotter._get_cognitive_metric_label("Attention", at_bm, newline=newline)
        ]

    @staticmethod
    def _draw_cognitive_triplet(ax, cats, vals, stds):
        """Draw the three cognitive biomarker bars with their deviation.

        Shared by several views: three side-by-side bars, the
        mean written above the bar if the value is positive and
        below if negative, Y limits derived from the values plus the
        deviation, and the dashed zero line.
        """
        colors = ["#2b5c8f", "#c0392b", "#27ae60"]
        bars = ax.bar([0, 1, 2], vals, yerr=stds, capsize=5, width=0.35, color=colors, edgecolor="#1c2833", alpha=0.9)

        y_min = min(0, np.nanmin(np.array(vals) - np.array(stds))) if vals else -10
        y_max = max(0, np.nanmax(np.array(vals) + np.array(stds))) if vals else 10
        y_range = max(1.0, y_max - y_min)
        text_pad = y_range * 0.04

        for rect, val, sval in zip(bars, vals, stds):
            if val >= 0:
                y_pos = val + sval + text_pad
                va = 'bottom'
            else:
                y_pos = val - sval - text_pad
                va = 'top'
            _value_label(ax, rect.get_x() + rect.get_width() / 2, y_pos, f"{val:+.1f}%", va, 9)

        pad_axis = max(y_range * 0.22, 1.0)
        ax.set_ylim(y_min - pad_axis, y_max + pad_axis)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(cats, fontsize=9, fontweight='bold')
        ax.set_xlim(-0.6, 2.6)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    @staticmethod
    def _draw_single_bar(ax, value, std, color, edgecolor, xlabel, text):
        """Draw a single bar with its deviation and a label above it.

        Used by the views that report a single performance number: the time
        to reach max confidence, the count of successful trials, and the
        equivalent views of the other plots.
        """
        bars = ax.bar([0], [value], yerr=[std], capsize=5, width=0.35, color=color, edgecolor=edgecolor, alpha=0.9)
        y_max = max(value + std, 1.0)
        text_pad = y_max * 0.03
        _value_label(ax, bars[0].get_x() + bars[0].get_width() / 2, value + std + text_pad, text, 'bottom', 9)

        ax.set_ylim(0, y_max * 1.35)
        ax.set_xticks([0])
        ax.set_xticklabels([xlabel], fontsize=9, fontweight='bold')
        ax.set_xlim(-0.7, 0.7)

    @staticmethod
    def render_transitions_plot(ax, data):
        """Change of CL, CS and AT from one NextMind session to the next (sheet ``nextmind_transitions``).

        One group of three bars per transition (mean ± std of the per-subject
        changes); the bars whose change differs from 0 at p < 0.05 (Wilcoxon
        signed-rank, uncorrected) get a thick black edge.
        Returns (default_title, default_xlabel, default_ylabel).
        """
        ax.clear()
        trans = (data or {}).get("transitions") or {}
        if not trans:
            ax.text(0.5, 0.5, "NextMind transitions not available", ha='center', va='center')
            return "NextMind Transitions", "", "Change (Δ%)"
        names = list(trans.keys())
        short = {"Calibration": "Cal.", "Last calibration": "Last cal.", "Vise Task": "Vise"}

        def _short(name):
            for long_txt, short_txt in short.items():
                name = name.replace(long_txt, short_txt)
            return name

        xlabels = [f"{_short(n)}\n(n={trans[n]['n']})" for n in names]
        SummaryPlotter._draw_cognitive_groups(
            ax, data, xlabels,
            (SummaryPlotter._mean_std_series(trans, names, "cl"),
             SummaryPlotter._mean_std_series(trans, names, "cs"),
             SummaryPlotter._mean_std_series(trans, names, "at")),
            xtick_fontsize=9)
        # Bars in drawing order: all CL, then all CS, then all AT
        bars = [p for p in ax.patches][:3 * len(names)]
        for k_idx, key in enumerate(("cl", "cs", "at")):
            for t_idx, name in enumerate(names):
                p_val = trans[name].get(f"p_{key}")
                if p_val is not None and p_val < 0.05:
                    bar = bars[k_idx * len(names) + t_idx]
                    bar.set_edgecolor("black")
                    bar.set_linewidth(2.2)
        ax.text(0.01, 0.02, r"Thick black edge: change $\neq$ 0, p < 0.05 (Wilcoxon signed-rank, uncorrected)",
                transform=ax.transAxes, fontsize=8, style='italic', color="#333333")

        def_title = r"NextMind - Change between Consecutive Sessions ($\Delta\mu \pm \sigma$)"
        def_xl = "Transition"
        def_yl = "Change of the Mean Variation (Δ%)"
        ax.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)
        return def_title, def_xl, def_yl

    @staticmethod
    def render_calib_plot(ax, data, view_idx=0):
        """
        Render group-level summary bar plot for calibration onto given matplotlib Axes.
        Returns (default_title, default_xlabel, default_ylabel).
        """
        ax.clear()
        c_data = data.get("calibration", {}) if data else {}

        if view_idx == 0:
            src = c_data
            def_title = r"NextMind Calibration - Cognitive Variations ($\mu \pm \sigma$)"
            def_yl = "Variation (%)"

            cl_m, cl_s = SummaryPlotter._get_mean_std(src.get("cl"))
            cs_m, cs_s = SummaryPlotter._get_mean_std(src.get("cs"))
            at_m, at_s = SummaryPlotter._get_mean_std(src.get("at"))
            SummaryPlotter._draw_cognitive_triplet(
                ax, SummaryPlotter._cognitive_labels(data),
                [cl_m, cs_m, at_m], [cl_s, cs_s, at_s])
            def_xl = ""

        elif view_idx == 1:
            t_m, t_s = SummaryPlotter._get_mean_std(c_data.get("time"))
            SummaryPlotter._draw_single_bar(
                ax, t_m, t_s, "#8e44ad", "#512e5f",
                "Time to Max Confidence", f"{t_m:.2f} s")

            def_title = r"NextMind Calibration - Time to Max Confidence ($\mu \pm \sigma$)"
            def_xl = ""
            def_yl = "Time (s)"

        elif view_idx == 2:
            s_m, s_s = SummaryPlotter._get_mean_std(c_data.get("succ"))
            SummaryPlotter._draw_single_bar(
                ax, s_m, s_s, "#2980b9", "#1b4f72",
                "Successful Trials", f"{s_m:.1f}")

            def_title = r"NextMind Calibration - Successful Trials ($\mu \pm \sigma$)"
            def_xl = ""
            def_yl = "Count"

        else:
            ax.text(0.5, 0.5, "View not supported", ha='center', va='center')
            return "NextMind Calibration", "", ""

        ax.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)
        return def_title, def_xl, def_yl

    @staticmethod
    def render_calib_performance_plot(fig, data):
        """
        Render 2-subplot performance figure for Calibration:
        Subplot 1: Time to Max Confidence (s)
        Subplot 2: Successful Trials (Count)
        """
        fig.clear()
        fig.suptitle("NextMind Calibration", fontsize=13, fontweight="bold", y=0.98)

        c_data = data.get("calibration", {}) if data else {}
        t_m, t_s = SummaryPlotter._get_mean_std(c_data.get("time"))
        s_m, s_s = SummaryPlotter._get_mean_std(c_data.get("succ"))

        # Subplot 1: Time (s)
        ax1 = fig.add_subplot(1, 2, 1)
        bars1 = ax1.bar([0], [t_m], yerr=[t_s], capsize=5, width=0.35, color="#8e44ad", edgecolor="#512e5f", alpha=0.9)
        y_max1 = max(t_m + t_s, 1.0)
        _value_label(ax1, bars1[0].get_x() + bars1[0].get_width() / 2, t_m + t_s + y_max1 * 0.03, f"{t_m:.2f} s", 'bottom', 9)
        ax1.set_ylim(0, y_max1 * 1.35)
        ax1.set_xticks([0])
        ax1.set_xticklabels(["Time to Max Confidence"], fontsize=9, fontweight='bold')
        ax1.set_xlim(-0.7, 0.7)
        ax1.set_title(r"Time to Max Confidence ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=10)
        ax1.set_ylabel("Time (s)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("")
        ax1.grid(axis='y', linestyle=':', alpha=0.6)
        ax1.set_axisbelow(True)

        # Subplot 2: Count
        ax2 = fig.add_subplot(1, 2, 2)
        bars2 = ax2.bar([0], [s_m], yerr=[s_s], capsize=5, width=0.35, color="#2980b9", edgecolor="#1b4f72", alpha=0.9)
        y_max2 = max(s_m + s_s, 1.0)
        _value_label(ax2, bars2[0].get_x() + bars2[0].get_width() / 2, s_m + s_s + y_max2 * 0.03, f"{s_m:.1f}", 'bottom', 9)
        ax2.set_ylim(0, y_max2 * 1.35)
        ax2.set_xticks([0])
        ax2.set_xticklabels(["Successful Trials"], fontsize=9, fontweight='bold')
        ax2.set_xlim(-0.7, 0.7)
        ax2.set_title(r"Successful Trials ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=10)
        ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
        ax2.set_xlabel("")
        ax2.grid(axis='y', linestyle=':', alpha=0.6)
        ax2.set_axisbelow(True)

    @staticmethod
    def _render_vise_action_intervals(ax, c_dict, task_title):
        """View 5: the interval between correct selections, one bar per action."""
        act_names = list(c_dict["actions"].keys())
        if not act_names:
            ax.text(0.5, 0.5, "No actions found for this condition", ha='center', va='center')
            return f"{task_title} - Selection Interval per Action", "", "Value", False

        int_m, int_s = SummaryPlotter._mean_std_series(c_dict["actions"], act_names, "int")

        action_palette = ["#2980b9", "#8e44ad", "#d35400", "#16a085", "#2c3e50", "#e74c3c", "#f39c12"]
        colors = [action_palette[i % len(action_palette)] for i in range(len(act_names))]

        x = np.arange(len(act_names))
        bars = ax.bar(x, int_m, yerr=int_s, width=0.35, capsize=5, color=colors, edgecolor="#1c2833", alpha=0.9)
        all_high = [v + s for v, s in zip(int_m, int_s)]
        y_max = max(all_high) if all_high and max(all_high) > 0 else 10.0

        SummaryPlotter._label_bars(
            ax, [(bars, int_m, int_s)], y_max * 0.03,
            lambda v, s: f"{v:.2f} s", 9, False)

        ax.set_ylim(0, y_max * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels(act_names, fontsize=9, fontweight='bold')
        ax.set_xlim(-0.6, len(act_names) - 0.4)

        return (rf"{task_title} - Selection Interval per Action ($\mu \pm \sigma$)",
                "", "Time (s)", True)

    @staticmethod
    def _assembly_phase_differences(actions):
        """The cognitive differences between consecutive assembly phases.

        Finds the actions by keyword (explode, left, center, right) and, for
        each transition between two phases that are present, computes for the
        three biomarkers the difference of the means and the combined
        deviation as the root of the sum of squares.

        Returns:
            tuple: the labels of the valid transitions, then one
            ``(differences, deviations)`` pair per biomarker, in the order CL,
            CS, AT.
        """
        def _find_act(kw):
            """First action whose name contains ``kw`` (case-insensitive), or None."""
            for a in actions:
                if kw.lower() in a.lower():
                    return a
            return None

        transitions = [
            (_find_act("explode"), _find_act("left"), "AssembleL - Explode"),
            (_find_act("left"), _find_act("center"), "AssembleC - AssembleL"),
            (_find_act("center"), _find_act("right"), "AssembleR - AssembleC"),
        ]

        valid_trans = []
        cl_diffs, cs_diffs, at_diffs = [], [], []
        cl_stds, cs_stds, at_stds = [], [], []

        for a1, a2, lbl in transitions:
            if a1 and a2 and a1 in actions and a2 in actions:
                valid_trans.append(lbl)
                for bm_k, m_list, s_list in [("cl", cl_diffs, cl_stds), ("cs", cs_diffs, cs_stds), ("at", at_diffs, at_stds)]:
                    m1, s1 = SummaryPlotter._get_mean_std(actions[a1].get(bm_k))
                    m2, s2 = SummaryPlotter._get_mean_std(actions[a2].get(bm_k))
                    diff_m = m2 - m1
                    diff_s = float(np.sqrt(s1**2 + s2**2)) if (not np.isnan(s1) and not np.isnan(s2)) else 0.0
                    m_list.append(diff_m)
                    s_list.append(diff_s)

        return (valid_trans, (cl_diffs, cl_stds), (cs_diffs, cs_stds),
                (at_diffs, at_stds))

    @staticmethod
    def _render_vise_phase_differences(ax, data, c_dict, task_title):
        """View 6: how much the cognitive load changes from one phase to the next."""
        title = f"{task_title} - Assembly Phases Cognitive Differences"
        actions = c_dict.get("actions", {})
        if not actions:
            ax.text(0.5, 0.5, "No actions found for this condition", ha='center', va='center')
            return title, "", "Value", False

        valid_trans, cl, cs, at = SummaryPlotter._assembly_phase_differences(actions)
        if not valid_trans:
            ax.text(0.5, 0.5, "Incomplete assembly actions for phase differences", ha='center', va='center')
            return title, "", "Value", False

        SummaryPlotter._draw_cognitive_groups(ax, data, valid_trans, (cl, cs, at),
                                              xtick_fontsize=9)

        return (rf"{task_title} - Assembly Phase Cognitive Differences ($\Delta\mu \pm \sigma$)",
                "", "Difference of Means (Δ%)", True)

    @staticmethod
    def render_vise_plot(ax, data, cond_key, view_idx=0):
        """
        Render group-level summary bar plot for a Vise Task condition onto given matplotlib Axes.
        Returns (default_title, default_xlabel, default_ylabel).
        """
        ax.clear()
        cond_keys = list(data.get("visechallenge", {}).keys()) if data else []
        if not cond_keys or cond_key not in data["visechallenge"]:
            ax.text(0.5, 0.5, "Vise Task data not available", ha='center', va='center')
            return "Vise Task", "", "Value"

        task_title = SummaryPlotter._cond_display_name(cond_key)
        c_dict = data["visechallenge"][cond_key]

        if view_idx == 0:
            src = c_dict["global"]
            def_title = rf"{task_title} - Global Cognitive Variations ($\mu \pm \sigma$)"
            def_yl = "Variation (%)"

            cl_m, cl_s = SummaryPlotter._get_mean_std(src.get("cl"))
            cs_m, cs_s = SummaryPlotter._get_mean_std(src.get("cs"))
            at_m, at_s = SummaryPlotter._get_mean_std(src.get("at"))
            SummaryPlotter._draw_cognitive_triplet(
                ax, SummaryPlotter._cognitive_labels(data),
                [cl_m, cs_m, at_m], [cl_s, cs_s, at_s])
            def_xl = ""

        elif view_idx == 1:
            g = c_dict["global"]
            c_m, c_s = SummaryPlotter._get_mean_std(g.get("corr"))
            w_m, w_s = SummaryPlotter._get_mean_std(g.get("wrong"))

            cats = ["Correct", "Wrong"]
            vals = [c_m, w_m]
            stds = [c_s, w_s]
            bars = ax.bar([0, 1], vals, yerr=stds, capsize=5, width=0.35, color=["#27ae60", "#c0392b"], edgecolor="#1c2833", alpha=0.9)
            y_max = max([v + s for v, s in zip(vals, stds)]) if vals else 10.0
            text_pad = max(y_max * 0.03, 0.1)

            for rect, val, sval in zip(bars, vals, stds):
                _value_label(ax, rect.get_x() + rect.get_width() / 2, val + sval + text_pad, f"{val:.1f}", 'bottom', 9)

            ax.set_ylim(0, max(y_max * 1.35, 1.0))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(cats, fontsize=9, fontweight='bold')
            ax.set_xlim(-0.6, 1.6)

            def_title = rf"{task_title} - Selections ($\mu \pm \sigma$)"
            def_xl = ""
            def_yl = "Count"

        elif view_idx in (2, 3):
            g = c_dict["global"]
            if view_idx == 2:
                field, color, edge = "dur", "#34495e", "#1c2833"
                tick_label, display_name = "Action Duration", "Action Duration"
            else:
                field, color, edge = "int", "#16a085", "#0e6251"
                tick_label, display_name = "Selection Interval", "Selection Interval"

            v_m, v_s = SummaryPlotter._get_mean_std(g.get(field))
            SummaryPlotter._draw_single_bar(ax, v_m, v_s, color, edge, tick_label,
                                            f"{v_m:.2f} s")

            def_title = rf"{task_title} - {display_name} ($\mu \pm \sigma$)"
            def_xl = ""
            def_yl = "Time (s)"

        elif view_idx == 4:
            act_names = list(c_dict["actions"].keys())
            if not act_names:
                ax.text(0.5, 0.5, "No actions found for this condition", ha='center', va='center')
                return f"{task_title} - Cognitive Variations per Action", "", "Value"

            SummaryPlotter._draw_cognitive_groups(
                ax, data, act_names,
                (SummaryPlotter._mean_std_series(c_dict["actions"], act_names, "cl"),
                 SummaryPlotter._mean_std_series(c_dict["actions"], act_names, "cs"),
                 SummaryPlotter._mean_std_series(c_dict["actions"], act_names, "at")),
                xtick_fontsize=9)

            def_title = rf"{task_title} - Cognitive Variations per Action ($\mu \pm \sigma$)"
            def_xl = ""
            def_yl = "Variation (%)"

        elif view_idx == 5:
            def_title, def_xl, def_yl, complete = \
                SummaryPlotter._render_vise_action_intervals(ax, c_dict, task_title)
            if not complete:
                return def_title, def_xl, def_yl

        elif view_idx == 6:
            def_title, def_xl, def_yl, complete = \
                SummaryPlotter._render_vise_phase_differences(ax, data, c_dict, task_title)
            if not complete:
                return def_title, def_xl, def_yl

        else:
            ax.text(0.5, 0.5, "View not supported", ha='center', va='center')
            return f"{task_title}", "", ""

        ax.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)
        return def_title, def_xl, def_yl

    @staticmethod
    def render_vise_global_performance_plot(fig, data, cond_key):
        """
        Render 2-subplot global performance figure for Vise Task condition:
        Subplot 1: Action Duration & Selection Interval (s)
        Subplot 2: Selections (Correct vs Wrong Counts)
        """
        fig.clear()
        task_title = SummaryPlotter._cond_display_name(cond_key)
        fig.suptitle(task_title, fontsize=13, fontweight="bold", y=0.98)

        g = data.get("visechallenge", {}).get(cond_key, {}).get("global", {})
        d_m, d_s = SummaryPlotter._get_mean_std(g.get("dur"))
        i_m, i_s = SummaryPlotter._get_mean_std(g.get("int"))
        c_m, c_s = SummaryPlotter._get_mean_std(g.get("corr"))
        w_m, w_s = SummaryPlotter._get_mean_std(g.get("wrong"))

        # Subplot 1: Durations & Intervals (Time (s))
        ax1 = fig.add_subplot(1, 2, 1)
        bars1 = ax1.bar([0, 1], [d_m, i_m], yerr=[d_s, i_s], capsize=5, width=0.35, color=["#34495e", "#16a085"], edgecolor="#1c2833", alpha=0.9)
        y_max1 = max(d_m + d_s, i_m + i_s, 1.0)
        text_pad1 = y_max1 * 0.03
        _value_label(ax1, bars1[0].get_x() + bars1[0].get_width() / 2, d_m + d_s + text_pad1, f"{d_m:.2f} s", 'bottom', 9)
        _value_label(ax1, bars1[1].get_x() + bars1[1].get_width() / 2, i_m + i_s + text_pad1, f"{i_m:.2f} s", 'bottom', 9)
        ax1.set_ylim(0, y_max1 * 1.35)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["Action Duration", "Selection Interval"], fontsize=9, fontweight='bold')
        ax1.set_xlim(-0.6, 1.6)
        ax1.set_title(r"Durations & Intervals ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=10)
        ax1.set_ylabel("Time (s)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("")
        ax1.grid(axis='y', linestyle=':', alpha=0.6)
        ax1.set_axisbelow(True)

        # Subplot 2: Selections (Count)
        ax2 = fig.add_subplot(1, 2, 2)
        bars2 = ax2.bar([0, 1], [c_m, w_m], yerr=[c_s, w_s], capsize=5, width=0.35, color=["#27ae60", "#c0392b"], edgecolor="#1c2833", alpha=0.9)
        y_max2 = max(c_m + c_s, w_m + w_s, 1.0)
        text_pad2 = max(y_max2 * 0.03, 0.1)
        _value_label(ax2, bars2[0].get_x() + bars2[0].get_width() / 2, c_m + c_s + text_pad2, f"{c_m:.1f}", 'bottom', 9)
        _value_label(ax2, bars2[1].get_x() + bars2[1].get_width() / 2, w_m + w_s + text_pad2, f"{w_m:.1f}", 'bottom', 9)
        ax2.set_ylim(0, y_max2 * 1.35)
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["Correct", "Wrong"], fontsize=9, fontweight='bold')
        ax2.set_xlim(-0.6, 1.6)
        ax2.set_title(r"Selections ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=10)
        ax2.set_ylabel("Count", fontsize=10, fontweight="bold")
        ax2.set_xlabel("")
        ax2.grid(axis='y', linestyle=':', alpha=0.6)
        ax2.set_axisbelow(True)

    @staticmethod
    def export_all_summary_plots(output_dir=None, results_root=None):
        """
        Headless exporter: generate and save all group-level summary bar plots as vector PDFs.
        Saves 13 academic-grade PDF files to output_dir (default: RESULTS/plots).
        """
        if output_dir is None:
            output_dir = Path(os.getcwd()) / "RESULTS" / "plots"
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        data = SummaryPlotter.load_summary_data(results_root=results_root)
        if not data or not data["subjects"]:
            warning("No summary data available to export plots.")
            return []

        saved_files = []
        print(f"\n[INFO] Exporting summary bar plots to PDF in: {output_dir}")

        # 1. Cognitive Tasks (Prefix: 1_tasks_)
        for view_idx, fname, figsize in _TASKS_PDF:
            fig = Figure(figsize=figsize, dpi=150)
            SummaryPlotter.render_tasks_plot(fig.add_subplot(1, 1, 1), data, view_idx)
            saved_files.append(_save_pdf(fig, output_dir / fname))

        # 2. Calibration (Prefix: 2_calibration_)
        for view_idx, fname, figsize in _CALIB_PDF:
            fig = Figure(figsize=figsize, dpi=150)
            if view_idx is None:
                SummaryPlotter.render_calib_performance_plot(fig, data)
            else:
                SummaryPlotter.render_calib_plot(fig.add_subplot(1, 1, 1), data, view_idx)
            saved_files.append(_save_pdf(fig, output_dir / fname))

        # 3. Vise Task conditions (Prefix: 3_visetask_x_)
        for c_key in list(data["visechallenge"].keys()):
            m = re.match(r"^visechallenge_(\d+)$", c_key)
            prefix = f"3_visetask_{m.group(1) if m else '1'}_"
            for view_idx, fname, figsize in _VISE_PDF:
                fig = Figure(figsize=figsize, dpi=150)
                if view_idx is None:
                    SummaryPlotter.render_vise_global_performance_plot(fig, data, c_key)
                else:
                    SummaryPlotter.render_vise_plot(
                        fig.add_subplot(1, 1, 1), data, c_key, view_idx)
                saved_files.append(_save_pdf(fig, output_dir / (prefix + fname)))

        # 4. Comparison by background sound (Prefix: 4_sound_), only if defined,
        #    in a folder of its own: <output_dir>/sound/
        if SummaryPlotter.has_sound_data(data):
            sound_dir = output_dir / "sound"
            sound_dir.mkdir(parents=True, exist_ok=True)
            for task, tag in (("calibration", "calibration"), ("visechallenge", "visetask")):
                if not data["sound"].get(task):
                    continue
                for view_key, _label in SOUND_VIEWS[task]:
                    fig = Figure(figsize=(8.5, 4.8), dpi=150)
                    SummaryPlotter.render_sound_plot(fig.add_subplot(1, 1, 1), data, task, view_key)
                    saved_files.append(_save_pdf(fig, sound_dir / f"4_sound_{tag}_{view_key}.pdf"))

        # 5. Change between consecutive NextMind sessions
        if data.get("transitions"):
            fig = Figure(figsize=(9.5, 5.0), dpi=150)
            SummaryPlotter.render_transitions_plot(fig.add_subplot(1, 1, 1), data)
            saved_files.append(_save_pdf(fig, output_dir / "5_nextmind_transitions.pdf"))

        print(f"[OK] Successfully exported {len(saved_files)} summary plot PDFs to: {output_dir}\n")
        return saved_files


class SummaryPlotsApp:
    """
    Interactive UI for group-level summary bar plots organized by tabs
    with customizable labels and vector PDF export.
    """
    def __init__(self, data):
        self.data = data
        self.root = tk.Tk()
        self.root.title("Global Summary Plots - Validation")
        self.root.geometry("1240x840")

        try:
            self.root.state('zoomed')
        except Exception:
            try:
                self.root.attributes('-zoomed', True)
            except Exception as e:
                debug(f"window maximization not supported by the window manager: {e}")

        try:
            self.root.attributes('-topmost', True)
            self.root.attributes('-topmost', False)
            self.root.lift()
            self.root.focus_force()
        except Exception as e:
            debug(f"could not bring the window to the front: {e}")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=8, pady=8)

        # Tabs
        self.tab_tasks = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_tasks, text="COGNITIVE TASKS")
        self._init_tasks_tab()

        self.tab_calib = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_calib, text="CALIBRATION")
        self._init_calib_tab()

        self.tab_vise = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_vise, text="VISE TASK")
        self._init_vise_tab()

        if SummaryPlotter.has_sound_data(self.data):
            self.tab_sound = ttk.Frame(self.notebook)
            self.notebook.add(self.tab_sound, text="BACKGROUND SOUND")
            self._init_sound_tab()

        if self.data.get("transitions"):
            self.tab_trans = ttk.Frame(self.notebook)
            self.notebook.add(self.tab_trans, text="NEXTMIND TRANSITIONS")
            self._init_transitions_tab()

    def _on_close(self):
        """Close the window (shared implementation in plotter/utils.py)."""
        close_tk_window(self.root)

    # -------------------------------------------------------------------------
    # TAB 1: COGNITIVE TASKS
    # -------------------------------------------------------------------------
    def _init_tasks_tab(self):
        """Build the cognitive tasks tab: view selector, plot, label editor, PDF export."""
        ctrl_frame = ttk.Frame(self.tab_tasks)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="View:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_tasks_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=42, font=("Arial", 10),
            values=[
                "Cognitive Variations % (CL, CS, AT)",
                "Mean Response Times (s)",
                "Accuracy / Responses (Correct, Error, Timeout)"
            ]
        )
        self.combo_tasks_view.current(0)
        self.combo_tasks_view.pack(side='left', padx=6)
        self.combo_tasks_view.bind("<<ComboboxSelected>>", lambda e: self._render_tasks_plot())

        plot_frame = ttk.Frame(self.tab_tasks)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_tasks = Figure(figsize=(10, 5), dpi=100)
        self.ax_tasks = self.fig_tasks.add_subplot(1, 1, 1)
        self.canvas_tasks = FigureCanvasTkAgg(self.fig_tasks, master=plot_frame)
        self.toolbar_tasks = NavigationToolbar2Tk(self.canvas_tasks, plot_frame)
        self.toolbar_tasks.update()
        self.canvas_tasks.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_tasks, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Title:").pack(side='left', padx=(0, 4))
        self.entry_tasks_title = ttk.Entry(row1, width=52)
        self.entry_tasks_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="X Axis:").pack(side='left', padx=(0, 4))
        self.entry_tasks_xlabel = ttk.Entry(row1, width=22)
        self.entry_tasks_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Y Axis:").pack(side='left', padx=(0, 4))
        self.entry_tasks_ylabel = ttk.Entry(row1, width=25)
        self.entry_tasks_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Update Labels", command=self._apply_tasks_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Export PDF", command=lambda: self._export_pdf(self.fig_tasks, "cognitive_tasks")).pack(side='right', padx=6)

        self.lbl_tasks_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_tasks_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_tasks_plot()

    def _render_tasks_plot(self):
        """Redraw the cognitive tasks plot for the selected view and reset the label fields."""
        view_idx = self.combo_tasks_view.current()
        def_title, def_xl, def_yl = SummaryPlotter.render_tasks_plot(self.ax_tasks, self.data, view_idx)

        self.entry_tasks_title.delete(0, 'end')
        self.entry_tasks_title.insert(0, def_title)
        self.entry_tasks_xlabel.delete(0, 'end')
        self.entry_tasks_xlabel.insert(0, def_xl)
        self.entry_tasks_ylabel.delete(0, 'end')
        self.entry_tasks_ylabel.insert(0, def_yl)

        self.fig_tasks.tight_layout()

        _declutter_value_labels(self.fig_tasks)
        self.canvas_tasks.draw()

    def _apply_tasks_labels(self):
        """Apply the edited title and axis labels to the cognitive tasks plot."""
        self.ax_tasks.set_title(self.entry_tasks_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_tasks.set_xlabel(self.entry_tasks_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_tasks.set_ylabel(self.entry_tasks_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_tasks.tight_layout()
        _declutter_value_labels(self.fig_tasks)
        self.canvas_tasks.draw()
        self.lbl_tasks_status.config(text="✓ Plot labels updated!")
        self.root.after(3000, lambda: self.lbl_tasks_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 2: CALIBRATION
    # -------------------------------------------------------------------------
    def _init_calib_tab(self):
        """Build the calibration tab: view selector, plot, label editor, PDF export."""
        ctrl_frame = ttk.Frame(self.tab_calib)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="View:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_calib_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=42, font=("Arial", 10),
            values=[
                "Cognitive Variations % (CL, CS, AT)",
                "Mean Time to maxConfidence == 1 (s)",
                "Trials with maxConfidence == 1 Count",
            ]
        )
        self.combo_calib_view.current(0)
        self.combo_calib_view.pack(side='left', padx=6)
        self.combo_calib_view.bind("<<ComboboxSelected>>", lambda e: self._render_calib_plot())

        plot_frame = ttk.Frame(self.tab_calib)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_calib = Figure(figsize=(10, 5), dpi=100)
        self.ax_calib = self.fig_calib.add_subplot(1, 1, 1)
        self.canvas_calib = FigureCanvasTkAgg(self.fig_calib, master=plot_frame)
        self.toolbar_calib = NavigationToolbar2Tk(self.canvas_calib, plot_frame)
        self.toolbar_calib.update()
        self.canvas_calib.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_calib, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Title:").pack(side='left', padx=(0, 4))
        self.entry_calib_title = ttk.Entry(row1, width=52)
        self.entry_calib_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="X Axis:").pack(side='left', padx=(0, 4))
        self.entry_calib_xlabel = ttk.Entry(row1, width=22)
        self.entry_calib_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Y Axis:").pack(side='left', padx=(0, 4))
        self.entry_calib_ylabel = ttk.Entry(row1, width=25)
        self.entry_calib_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Update Labels", command=self._apply_calib_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Export PDF", command=lambda: self._export_pdf(self.fig_calib, "calibration")).pack(side='right', padx=6)

        self.lbl_calib_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_calib_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_calib_plot()

    def _render_calib_plot(self):
        """Redraw the calibration plot for the selected view and reset the label fields."""
        view_idx = self.combo_calib_view.current()
        def_title, def_xl, def_yl = SummaryPlotter.render_calib_plot(self.ax_calib, self.data, view_idx)

        self.entry_calib_title.delete(0, 'end')
        self.entry_calib_title.insert(0, def_title)
        self.entry_calib_xlabel.delete(0, 'end')
        self.entry_calib_xlabel.insert(0, def_xl)
        self.entry_calib_ylabel.delete(0, 'end')
        self.entry_calib_ylabel.insert(0, def_yl)

        self.fig_calib.tight_layout()

        _declutter_value_labels(self.fig_calib)
        self.canvas_calib.draw()

    def _apply_calib_labels(self):
        """Apply the edited title and axis labels to the calibration plot."""
        self.ax_calib.set_title(self.entry_calib_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_calib.set_xlabel(self.entry_calib_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_calib.set_ylabel(self.entry_calib_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_calib.tight_layout()
        _declutter_value_labels(self.fig_calib)
        self.canvas_calib.draw()
        self.lbl_calib_status.config(text="✓ Plot labels updated!")
        self.root.after(3000, lambda: self.lbl_calib_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 3: VISE CHALLENGE
    # -------------------------------------------------------------------------
    def _init_vise_tab(self):
        """Build the Vise Task tab: condition and view selectors, plot, label editor, PDF export."""
        ctrl_frame = ttk.Frame(self.tab_vise)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        cond_list = list(self.data["visechallenge"].keys())
        disp_conds = [SummaryPlotter._cond_display_name(c) for c in cond_list] if cond_list else ["No Conditions"]

        ttk.Label(ctrl_frame, text="Condition:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_vise_cond = ttk.Combobox(ctrl_frame, state="readonly", width=18, font=("Arial", 10), values=disp_conds)
        self.combo_vise_cond.current(0)
        self.combo_vise_cond.pack(side='left', padx=(0, 16))
        self.combo_vise_cond.bind("<<ComboboxSelected>>", lambda e: self._render_vise_plot())

        ttk.Label(ctrl_frame, text="View:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_vise_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=46, font=("Arial", 10),
            values=[
                "Global: Cognitive Variations %",
                "Global: Selections (Correct vs Wrong)",
                "Global: Mean Action Duration (s)",
                "Global: Mean Interval between 2 Correct Selections (s)",
                "Per Action: Cognitive Variations %",
                "Per Action: Mean Interval between 2 Correct Selections (s)",
                "Assembly Phases: Cognitive Differences (Δ%)",
            ]
        )
        self.combo_vise_view.current(0)
        self.combo_vise_view.pack(side='left', padx=6)
        self.combo_vise_view.bind("<<ComboboxSelected>>", lambda e: self._render_vise_plot())

        plot_frame = ttk.Frame(self.tab_vise)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_vise = Figure(figsize=(10, 5), dpi=100)
        self.ax_vise = self.fig_vise.add_subplot(1, 1, 1)
        self.canvas_vise = FigureCanvasTkAgg(self.fig_vise, master=plot_frame)
        self.toolbar_vise = NavigationToolbar2Tk(self.canvas_vise, plot_frame)
        self.toolbar_vise.update()
        self.canvas_vise.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_vise, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Title:").pack(side='left', padx=(0, 4))
        self.entry_vise_title = ttk.Entry(row1, width=52)
        self.entry_vise_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="X Axis:").pack(side='left', padx=(0, 4))
        self.entry_vise_xlabel = ttk.Entry(row1, width=22)
        self.entry_vise_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Y Axis:").pack(side='left', padx=(0, 4))
        self.entry_vise_ylabel = ttk.Entry(row1, width=25)
        self.entry_vise_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Update Labels", command=self._apply_vise_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Export PDF", command=lambda: self._export_pdf(self.fig_vise, "visetask")).pack(side='right', padx=6)

        self.lbl_vise_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_vise_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_vise_plot()

    def _render_vise_plot(self):
        """Redraw the Vise Task plot for the selected condition and view."""
        cond_keys = list(self.data["visechallenge"].keys())
        if not cond_keys:
            self.ax_vise.clear()
            self.ax_vise.text(0.5, 0.5, "Vise Task data not available", ha='center', va='center')
            self.canvas_vise.draw()
            return

        cond_idx = self.combo_vise_cond.current()
        cond_key = cond_keys[cond_idx if 0 <= cond_idx < len(cond_keys) else 0]
        view_idx = self.combo_vise_view.current()

        def_title, def_xl, def_yl = SummaryPlotter.render_vise_plot(self.ax_vise, self.data, cond_key, view_idx)

        self.entry_vise_title.delete(0, 'end')
        self.entry_vise_title.insert(0, def_title)
        self.entry_vise_xlabel.delete(0, 'end')
        self.entry_vise_xlabel.insert(0, def_xl)
        self.entry_vise_ylabel.delete(0, 'end')
        self.entry_vise_ylabel.insert(0, def_yl)

        self.fig_vise.tight_layout()

        _declutter_value_labels(self.fig_vise)
        self.canvas_vise.draw()

    def _apply_vise_labels(self):
        """Apply the edited title and axis labels to the Vise Task plot."""
        self.ax_vise.set_title(self.entry_vise_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_vise.set_xlabel(self.entry_vise_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_vise.set_ylabel(self.entry_vise_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_vise.tight_layout()
        _declutter_value_labels(self.fig_vise)
        self.canvas_vise.draw()
        self.lbl_vise_status.config(text="✓ Plot labels updated!")
        self.root.after(3000, lambda: self.lbl_vise_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 4: BACKGROUND SOUND (only when some session has a sound category)
    # -------------------------------------------------------------------------
    def _init_sound_tab(self):
        """Build the background-sound tab: task and view selectors, plot, label editor, PDF export."""
        ctrl_frame = ttk.Frame(self.tab_sound)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        self.sound_tasks = [t for t in ("calibration", "visechallenge") if self.data["sound"].get(t)]
        task_names = {"calibration": "NextMind Calibration", "visechallenge": "Vise Task"}

        ttk.Label(ctrl_frame, text="Task:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_sound_task = ttk.Combobox(ctrl_frame, state="readonly", width=22, font=("Arial", 10),
                                             values=[task_names[t] for t in self.sound_tasks])
        self.combo_sound_task.current(0)
        self.combo_sound_task.pack(side='left', padx=(0, 16))
        self.combo_sound_task.bind("<<ComboboxSelected>>", lambda e: self._on_sound_task_changed())

        ttk.Label(ctrl_frame, text="View:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_sound_view = ttk.Combobox(ctrl_frame, state="readonly", width=46, font=("Arial", 10))
        self.combo_sound_view.pack(side='left', padx=6)
        self.combo_sound_view.bind("<<ComboboxSelected>>", lambda e: self._render_sound_plot())

        plot_frame = ttk.Frame(self.tab_sound)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_sound = Figure(figsize=(10, 5), dpi=100)
        self.ax_sound = self.fig_sound.add_subplot(1, 1, 1)
        self.canvas_sound = FigureCanvasTkAgg(self.fig_sound, master=plot_frame)
        self.toolbar_sound = NavigationToolbar2Tk(self.canvas_sound, plot_frame)
        self.toolbar_sound.update()
        self.canvas_sound.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_sound, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Title:").pack(side='left', padx=(0, 4))
        self.entry_sound_title = ttk.Entry(row1, width=52)
        self.entry_sound_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="X Axis:").pack(side='left', padx=(0, 4))
        self.entry_sound_xlabel = ttk.Entry(row1, width=22)
        self.entry_sound_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Y Axis:").pack(side='left', padx=(0, 4))
        self.entry_sound_ylabel = ttk.Entry(row1, width=25)
        self.entry_sound_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Update Labels", command=self._apply_sound_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Export PDF", command=lambda: self._export_pdf(self.fig_sound, "sound")).pack(side='right', padx=6)

        self.lbl_sound_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_sound_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._on_sound_task_changed()

    def _sound_task(self):
        """The task key selected in the background-sound tab."""
        idx = self.combo_sound_task.current()
        return self.sound_tasks[idx if 0 <= idx < len(self.sound_tasks) else 0]

    def _on_sound_task_changed(self):
        """Refill the view list for the selected task and redraw."""
        views = SOUND_VIEWS[self._sound_task()]
        self.combo_sound_view.config(values=[label for _k, label in views])
        self.combo_sound_view.current(0)
        self._render_sound_plot()

    def _render_sound_plot(self):
        """Redraw the background-sound comparison for the selected task and view."""
        task = self._sound_task()
        views = SOUND_VIEWS[task]
        v_idx = self.combo_sound_view.current()
        view_key = views[v_idx if 0 <= v_idx < len(views) else 0][0]

        def_title, def_xl, def_yl = SummaryPlotter.render_sound_plot(self.ax_sound, self.data, task, view_key)

        self.entry_sound_title.delete(0, 'end')
        self.entry_sound_title.insert(0, def_title)
        self.entry_sound_xlabel.delete(0, 'end')
        self.entry_sound_xlabel.insert(0, def_xl)
        self.entry_sound_ylabel.delete(0, 'end')
        self.entry_sound_ylabel.insert(0, def_yl)

        self.fig_sound.tight_layout()

        _declutter_value_labels(self.fig_sound)
        self.canvas_sound.draw()

    def _apply_sound_labels(self):
        """Apply the edited title and axis labels to the background-sound plot."""
        self.ax_sound.set_title(self.entry_sound_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_sound.set_xlabel(self.entry_sound_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_sound.set_ylabel(self.entry_sound_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_sound.tight_layout()
        _declutter_value_labels(self.fig_sound)
        self.canvas_sound.draw()
        self.lbl_sound_status.config(text="✓ Plot labels updated!")
        self.root.after(3000, lambda: self.lbl_sound_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 5: NEXTMIND TRANSITIONS
    # -------------------------------------------------------------------------
    def _init_transitions_tab(self):
        """Build the NextMind transitions tab: plot, label editor, PDF export."""
        plot_frame = ttk.Frame(self.tab_trans)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_trans = Figure(figsize=(10, 5), dpi=100)
        self.ax_trans = self.fig_trans.add_subplot(1, 1, 1)
        self.canvas_trans = FigureCanvasTkAgg(self.fig_trans, master=plot_frame)
        self.toolbar_trans = NavigationToolbar2Tk(self.canvas_trans, plot_frame)
        self.toolbar_trans.update()
        self.canvas_trans.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_trans, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)
        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        entries = {}
        for key, text, width in (("title", "Title:", 52), ("xlabel", "X Axis:", 22), ("ylabel", "Y Axis:", 25)):
            ttk.Label(row1, text=text).pack(side='left', padx=(0, 4))
            entries[key] = ttk.Entry(row1, width=width)
            entries[key].pack(side='left', padx=(0, 12))
        self.entries_trans = entries
        ttk.Button(row1, text="Update Labels", command=self._apply_transitions_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Export PDF",
                   command=lambda: self._export_pdf(self.fig_trans, "nextmind_transitions")).pack(side='right', padx=6)
        self.lbl_trans_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_trans_status.pack(anchor='w', padx=8, pady=(0, 4))

        defaults = SummaryPlotter.render_transitions_plot(self.ax_trans, self.data)
        for key, val in zip(("title", "xlabel", "ylabel"), defaults):
            entries[key].delete(0, 'end')
            entries[key].insert(0, val)
        self.fig_trans.tight_layout()
        _declutter_value_labels(self.fig_trans)
        self.canvas_trans.draw()

    def _apply_transitions_labels(self):
        """Apply the edited title and axis labels to the transitions plot."""
        self.ax_trans.set_title(self.entries_trans["title"].get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_trans.set_xlabel(self.entries_trans["xlabel"].get(), fontsize=10, fontweight="bold")
        self.ax_trans.set_ylabel(self.entries_trans["ylabel"].get(), fontsize=10, fontweight="bold")
        self.fig_trans.tight_layout()
        _declutter_value_labels(self.fig_trans)
        self.canvas_trans.draw()
        self.lbl_trans_status.config(text="✓ Plot labels updated!")
        self.root.after(3000, lambda: self.lbl_trans_status.config(text=""))

    def _export_pdf(self, fig, prefix):
        """Ask for a file name (default under RESULTS/plots, RESULTS/plots/sound for the sound tab) and save the figure as PDF."""
        default_name = f"plot_summary_{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_dir = Path(os.getcwd()) / "RESULTS" / "plots"
        if prefix == "sound":
            out_dir = out_dir / "sound"
        out_dir.mkdir(parents=True, exist_ok=True)
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Plot as PDF",
            initialdir=str(out_dir),
            initialfile=default_name,
            filetypes=[("PDF Document", "*.pdf"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                fig.savefig(file_path, format="pdf", bbox_inches="tight")
                print(f"[OK] Summary plot PDF saved to: {file_path}")
                if prefix == "cognitive_tasks":
                    self.lbl_tasks_status.config(text=f"✓ Exported to: {os.path.basename(file_path)}")
                elif prefix == "calibration":
                    self.lbl_calib_status.config(text=f"✓ Exported to: {os.path.basename(file_path)}")
                elif prefix == "sound":
                    self.lbl_sound_status.config(text=f"✓ Exported to: {os.path.basename(file_path)}")
                else:
                    self.lbl_vise_status.config(text=f"✓ Exported to: {os.path.basename(file_path)}")
            except Exception as e:
                error(f"Unable to save PDF: {e}")


class SubjectVariationsTab:
    """
    Renders per-subject summary plots for cognitive variations, time course,
    behavioral metrics, and cohort deviation across tasks in PLOTTER.py.
    """

    @classmethod
    def build_headless(cls, results_base, records_base=None, selected_metrics=None, metric_labels=None):
        """
        Build a data-only instance (no Tkinter widgets, no mainloop) whose _draw_* methods
        can render the per-subject plots onto plain matplotlib Figures.
        Used by export_subject_variation_plots() for the single-subject summary (Option 10).
        """
        obj = cls.__new__(cls)
        obj.parent = None
        obj.results_base = Path(results_base)
        obj.records_base = Path(records_base) if records_base else None
        obj.selected_metrics = selected_metrics or []
        obj.metric_labels = metric_labels or {}
        obj.results_root = obj.results_base.parent
        obj._canvases = {}
        obj._current_views = {}
        obj.data = obj._load_data()
        return obj

    def __init__(self, parent_frame, results_base, records_base=None, selected_metrics=None, metric_labels=None):
        """
        Args:
            parent_frame: Tk frame that hosts the notebook of the tab.
            results_base: ``RESULTS/<subject>`` folder.
            records_base: matching ``RECORDS/`` folder, optional.
            selected_metrics: metrics chosen by the validation (kept for callers).
            metric_labels: display labels of the metrics.
        """
        self.parent = parent_frame
        self.results_base = Path(results_base)
        self.records_base = Path(records_base) if records_base else None
        self.selected_metrics = selected_metrics or []
        self.metric_labels = metric_labels or {}
        self.results_root = self.results_base.parent

        self.data = self._load_data()

        self.notebook = ttk.Notebook(self.parent)
        self.notebook.pack(fill="both", expand=True, padx=5, pady=5)

        self.tab_cog = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_cog, text="COGNITIVE TASKS")

        self.tab_calib = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_calib, text="CALIBRATION")

        self.tab_vise = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_vise, text="VISE TASK")

        self.tab_dev = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_dev, text="SCOSTAMENTO DALLA MEDIA")

        self._canvases = {}
        self._current_views = {}

        self._init_cog_tab()
        self._init_calib_tab()
        self._init_vise_tab()
        self._init_dev_tab()

        self.notebook.bind("<<NotebookTabChanged>>", lambda e: self._render_current_active_tab())
        self.parent.bind("<Visibility>", lambda e: self._render_current_active_tab())
        self.parent.after(150, self._render_current_active_tab)

    def _load_data(self):
        """
        Load subject variations from variations.xlsx and task time-series CSVs,
        and group-level summary data from variation_summary.xlsx.
        """
        group_data = SummaryPlotter.load_summary_data(self.results_root)
        cl_bm = group_data.get("biomarkers", {}).get("CL", "ratio.tli.avg") if group_data else "ratio.tli.avg"
        cs_bm = group_data.get("biomarkers", {}).get("CS", "band.betah.avg") if group_data else "band.betah.avg"
        at_bm = group_data.get("biomarkers", {}).get("AT", "ratio.ei.avg") if group_data else "ratio.ei.avg"
        bm_dict = {"CL": cl_bm, "CS": cs_bm, "AT": at_bm}

        var_file = self.results_base / "variations.xlsx"
        if not var_file.is_file():
            for alt_name in ["variation_summary.xlsx", "report.xlsx"]:
                alt_p = self.results_base / alt_name
                if alt_p.is_file():
                    var_file = alt_p
                    break

        wb = openpyxl.load_workbook(var_file, data_only=True) if var_file.is_file() else None

        ar_dir = self.results_base / "TASK_RECORD" / "ANALYSIS_RES"
        task_dirs = sorted(d for d in ar_dir.iterdir() if d.is_dir()) if ar_dir.is_dir() else []

        def _task_dir(keyword, idx=None):
            """Analysis folder of a task; with ``idx``, the n-th session as in the report.

            Same rule as ``variation_evaluation``: the folder ending in ``_<idx>``,
            else (first session only) the one folder of that task without index.
            """
            cands = [d for d in task_dirs if keyword in d.name.lower()]
            if idx is None:
                return cands[0] if cands else None
            exact = next((d for d in cands if re.search(rf"_{idx}$", d.name)), None)
            if exact is None and idx == 1:
                exact = next((d for d in cands if not re.search(r"_\d+$", d.name)), None)
            return exact

        def _trends(fld):
            """Time-course class of CL, CS and AT over the epochs of a task folder."""
            out = {k: None for k in bm_dict}
            if not fld:
                return out
            # Same files as the levels of variations.xlsx and the trends sheets:
            # 1_cognitive_load, 2_attention, 3_stress.
            from modules.validation.variation_evaluation import _load_task_eeg
            try:
                df_v = _load_task_eeg(fld)
            except Exception as e:
                warning(f"could not read the biomarker files of {fld.name}: {e}")
                return out
            for bm_k, bm_code in bm_dict.items():
                col = next((c for c in df_v.columns if c.lower() == bm_code.lower()), None)
                if col:
                    out[bm_k] = classify_trend(pd.to_numeric(df_v[col], errors="coerce").to_numpy())
            return out

        # Background sound of every calibration / Vise session (codes 1-3; missing = undefined)
        sounds = {}
        try:
            from modules.validation.sound_background import SOUND_LABELS, subject_session_sounds
            rec_dir = self.records_base
            if rec_dir is None or not Path(rec_dir).is_dir():
                from modules.validation.variation_evaluation import _find_subject_records_dir
                rec_dir = _find_subject_records_dir(self.results_base.name, self.results_root)
            sounds = {k: SOUND_LABELS[c] for k, c in subject_session_sounds(rec_dir).items()}
        except Exception as e:
            warning(f"could not read the background sound of the sessions: {e}")

        def _session_label(base, sheet):
            """Axis label of a session (the background sound is not shown on the axis)."""
            snd = sounds.get(sheet)
            return base

        res = {
            "biomarkers": bm_dict,
            "cognitive_tasks": {},
            "calibrations": {},
            "visechallenges": {},
            "group_data": group_data,
            "sounds": sounds,
        }

        if wb and "cognitive_task" in wb.sheetnames:
            sec_cog = SummaryPlotter._parse_sheet_sections(wb["cognitive_task"])
            task_key_map = {
                "sart": ["Task: SART", "Task: sart", "SART"],
                "stroop": ["Task: Stroop", "Task: stroop", "Stroop"],
                "arithmetic": ["Task: Arithmetic", "Task: arithmetic", "Arithmetic", "Task: Arithm", "Arithm"]
            }
            for t_can, possible_keys in task_key_map.items():
                df_task = None
                for k in possible_keys:
                    if k in sec_cog:
                        df_task = sec_cog[k]
                        break
                if df_task is None:
                    for k in sec_cog.keys():
                        if t_can in k.lower():
                            df_task = sec_cog[k]
                            break
                if df_task is not None:
                    res["cognitive_tasks"][t_can] = {
                        "cl": SummaryPlotter._extract_metric_ms(df_task, cl_bm),
                        "cs": SummaryPlotter._extract_metric_ms(df_task, cs_bm),
                        "at": SummaryPlotter._extract_metric_ms(df_task, at_bm),
                        "trend": _trends(_task_dir(t_can)),
                        "rt": SummaryPlotter._extract_metric_ms(df_task, "reactionTime"),
                        "corr": SummaryPlotter._extract_metric_ms(df_task, ["correct_responses", "correct_responses_count"]),
                        "err": SummaryPlotter._extract_metric_ms(df_task, ["error_responses", "error_responses_count"]),
                        "timeout": SummaryPlotter._extract_metric_ms(df_task, ["timeout_responses", "timeout_responses_count"]),
                    }

        if wb:
            cal_sheets = sorted([s for s in wb.sheetnames if s.startswith("calibration_")], key=_sheet_index)
            for sname in cal_sheets:
                c_idx = _sheet_index(sname)
                sec_c = SummaryPlotter._parse_sheet_sections(wb[sname])
                df_c = sec_c.get("_default_")
                res["calibrations"][sname] = {
                    "index": c_idx,
                    "label": _session_label(f"Calibrazione {c_idx}", sname),
                    "sound": sounds.get(sname),
                    "cl": SummaryPlotter._extract_metric_ms(df_c, cl_bm),
                    "cs": SummaryPlotter._extract_metric_ms(df_c, cs_bm),
                    "at": SummaryPlotter._extract_metric_ms(df_c, at_bm),
                    "trend": _trends(_task_dir("calibration", c_idx)),
                    "time": SummaryPlotter._extract_metric_ms(df_c, "diff_onset_maxconf_sec"),
                    "succ": SummaryPlotter._extract_metric_ms(df_c, "maxConfidence_success_count"),
                }

        if wb:
            vise_sheets = sorted([s for s in wb.sheetnames if s.startswith("visechallenge_")], key=_sheet_index)
            for sname in vise_sheets:
                v_idx = _sheet_index(sname)
                sec_v = SummaryPlotter._parse_sheet_sections(wb[sname])
                df_glob = sec_v.get("Global")
                res["visechallenges"][sname] = {
                    "index": v_idx,
                    "label": _session_label(f"Vise Task {v_idx}", sname),
                    "sound": sounds.get(sname),
                    "cl": SummaryPlotter._extract_metric_ms(df_glob, cl_bm),
                    "cs": SummaryPlotter._extract_metric_ms(df_glob, cs_bm),
                    "at": SummaryPlotter._extract_metric_ms(df_glob, at_bm),
                    "trend": _trends(_task_dir("vise", v_idx)),
                    "dur": SummaryPlotter._extract_metric_ms(df_glob, "action_duration"),
                    "int": SummaryPlotter._extract_metric_ms(df_glob, "correct_selection_interval"),
                    "corr": SummaryPlotter._extract_metric_ms(df_glob, ["correct_selections", "correct_selections_sum"]),
                    "wrong": SummaryPlotter._extract_metric_ms(df_glob, ["wrong_selections", "wrong_selections_sum"]),
                }

        return res

    def _init_cog_tab(self):
        """Build the cognitive tasks tab (view selector and plot)."""
        ctrl_frame = ttk.Frame(self.tab_cog)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Vista:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_cog_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=62, font=("Arial", 10),
            values=[
                "Variazione Media % (CL, CS, AT)",
                "Andamento Temporale (Crescente, Decrescente, Costante, ∩, ∪)",
                "Tempi di Risposta Medi (s)",
                "Accuratezza Risposte (Corrette, Errori, Timeout)",
            ]
        )
        self.combo_cog_view.current(0)
        self.combo_cog_view.pack(side='left', padx=6)
        self.combo_cog_view.bind("<<ComboboxSelected>>", lambda e: self._render_cog_plot())

        plot_frame = ttk.Frame(self.tab_cog)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

        self._canvases["cog"] = (fig, ax, canvas, toolbar)

    def _init_calib_tab(self):
        """Build the calibration tab (view selector and plot)."""
        ctrl_frame = ttk.Frame(self.tab_calib)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Vista:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_calib_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=62, font=("Arial", 10),
            values=[
                "Variazione Media % (CL, CS, AT)",
                "Andamento Temporale (Crescente, Decrescente, Costante, ∩, ∪)",
                "Tempo a maxConfidence == 1 (s)",
                "Trial con maxConfidence == 1 (Conteggio)",
            ]
        )
        self.combo_calib_view.current(0)
        self.combo_calib_view.pack(side='left', padx=6)
        self.combo_calib_view.bind("<<ComboboxSelected>>", lambda e: self._render_calib_plot())

        plot_frame = ttk.Frame(self.tab_calib)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

        self._canvases["calib"] = (fig, ax, canvas, toolbar)

    def _init_vise_tab(self):
        """Build the Vise Task tab (view selector and plot)."""
        ctrl_frame = ttk.Frame(self.tab_vise)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Vista:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_vise_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=62, font=("Arial", 10),
            values=[
                "Variazione Media % (CL, CS, AT)",
                "Andamento Temporale (Crescente, Decrescente, Costante, ∩, ∪)",
                "Durata Media Azione (s)",
                "Intervallo Selezione Corretta (s)",
                "Selezioni Corrette ed Errori (Conteggio)",
            ]
        )
        self.combo_vise_view.current(0)
        self.combo_vise_view.pack(side='left', padx=6)
        self.combo_vise_view.bind("<<ComboboxSelected>>", lambda e: self._render_vise_plot())

        plot_frame = ttk.Frame(self.tab_vise)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

        self._canvases["vise"] = (fig, ax, canvas, toolbar)

    def _init_dev_tab(self):
        """Build the tab with the deviation from the group mean."""
        ctrl_frame = ttk.Frame(self.tab_dev)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(
            ctrl_frame,
            text="Scostamento rispetto alla media di gruppo (RESULTS/variation_summary.xlsx):",
            font=("Arial", 10, "bold")
        ).pack(side='left', padx=6)

        plot_frame = ttk.Frame(self.tab_dev)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

        self._canvases["dev"] = (fig, ax, canvas, toolbar)

    def _render_current_active_tab(self):
        """Redraw the plot of the currently selected tab."""
        try:
            curr_idx = self.notebook.index(self.notebook.select())
        except Exception as e:
            debug(f"active tab not readable, redrawing the first one: {e}")
            curr_idx = 0

        if curr_idx == 0:
            self._render_cog_plot()
        elif curr_idx == 1:
            self._render_calib_plot()
        elif curr_idx == 2:
            self._render_vise_plot()
        elif curr_idx == 3:
            self._render_dev_plot()

    def _redraw(self, key, draw, v_idx=None):
        """Redraw the canvas ``key`` with ``draw`` if the selected view changed.

        The figure is cleared and gets a fresh single axes every time, because
        the time-course view replaces it with a grid of axes.
        """
        if self._current_views.get(key) == (v_idx if v_idx is not None else 0):
            return
        fig, _, canvas, toolbar = self._canvases[key]
        fig.clf()
        ax = fig.add_subplot(1, 1, 1)
        self._canvases[key] = (fig, ax, canvas, toolbar)
        if v_idx is None:
            draw(ax)
        else:
            draw(ax, v_idx)
        _safe_tight_layout(fig)
        _declutter_value_labels(fig)
        canvas.draw()
        self._current_views[key] = v_idx if v_idx is not None else 0

    def _render_cog_plot(self):
        """Redraw the cognitive tasks plot if the selected view changed."""
        self._redraw("cog", self._draw_cognitive_tasks, self.combo_cog_view.current())

    def _render_calib_plot(self):
        """Redraw the calibration plot if the selected view changed."""
        self._redraw("calib", self._draw_calibration, self.combo_calib_view.current())

    def _render_vise_plot(self):
        """Redraw the Vise Task plot if the selected view changed."""
        self._redraw("vise", self._draw_vise, self.combo_vise_view.current())

    def _render_dev_plot(self):
        """Draw the deviation-from-cohort plot once."""
        self._redraw("dev", self._draw_dev)

    @staticmethod
    def _format_bars_with_err(ax, b_lists, unit="%", fmt=None):
        """Write the mean of every bar of ``(bars, means, stds)`` groups and fit the Y limits.

        The deviation is the error bar, so the label holds only the mean.
        """
        all_vals = []
        all_stds = []
        for b_list, m_list, s_list in b_lists:
            all_vals.extend([m for m in m_list if pd.notna(m)])
            all_stds.extend([s for s in s_list if pd.notna(s)])
        if not all_vals:
            return
        y_min = min(0.0, float(np.nanmin(np.array(all_vals) - np.array(all_stds))))
        y_max = max(0.0, float(np.nanmax(np.array(all_vals) + np.array(all_stds))))
        y_range = max(1.0, y_max - y_min)
        text_pad = y_range * 0.04
        for b_list, m_list, s_list in b_lists:
            for rect, val, sval in zip(b_list, m_list, s_list):
                if pd.isna(val):
                    continue
                sval_clean = 0.0 if pd.isna(sval) else float(sval)
                val = float(val)
                if val >= 0:
                    y_pos = val + sval_clean + text_pad
                    va = 'bottom'
                else:
                    y_pos = val - sval_clean - text_pad
                    va = 'top'
                label = fmt.format(val=val, sval=sval_clean) if fmt else f"{val:+.1f}{unit}"
                _value_label(ax, rect.get_x() + rect.get_width() / 2, y_pos, label, va)
        pad_top = max(y_range * 0.40, 2.0)
        pad_bottom = max(y_range * 0.15, 1.0)
        ax.set_ylim(y_min - pad_bottom, y_max + pad_top)

    @staticmethod
    def _format_bars_single(ax, b_lists, fmt="{val:+.2f}%", is_positive_only=False):
        """Label ``(bars, values)`` groups with their value and fit the Y limits."""
        all_vals = []
        for b_list, v_list in b_lists:
            all_vals.extend([v for v in v_list if pd.notna(v)])
        if not all_vals:
            return
        if is_positive_only:
            y_max = max(1.0, float(np.nanmax(all_vals)))
            text_pad = y_max * 0.03
            for b_list, v_list in b_lists:
                for rect, val in zip(b_list, v_list):
                    if pd.isna(val):
                        continue
                    val = float(val)
                    _value_label(ax, rect.get_x() + rect.get_width() / 2, val + text_pad, fmt.format(val=val), 'bottom')
            ax.set_ylim(0, y_max * 1.35)
        else:
            y_min = min(0.0, float(np.nanmin(all_vals)))
            y_max = max(0.0, float(np.nanmax(all_vals)))
            y_range = max(1.0, y_max - y_min)
            text_pad = y_range * 0.04
            for b_list, v_list in b_lists:
                for rect, val in zip(b_list, v_list):
                    if pd.isna(val):
                        continue
                    val = float(val)
                    if val >= 0:
                        y_pos = val + text_pad
                        va = 'bottom'
                    else:
                        y_pos = val - text_pad
                        va = 'top'
                    _value_label(ax, rect.get_x() + rect.get_width() / 2, y_pos, fmt.format(val=val), va)
            pad_top = max(y_range * 0.40, 2.0)
            pad_bottom = max(y_range * 0.15, 1.0)
            ax.set_ylim(y_min - pad_bottom, y_max + pad_top)

    # Line color of each time-course class (flat in gray, rising/falling and parabolic in color).
    _TREND_COLORS = {"up": "#c0392b", "down": "#2471a3", "flat": "#7f8c8d", "peak": "#8e44ad", "valley": "#d68910"}

    def _draw_trend(self, ax, sessions, title):
        """Grid of time courses: one row per metric (CL, CS, AT), one column per session.

        Each cell shows the block medians of the metric over the task, the curve
        that supports its class (see ``modules.plotter.trend``) and the class.
        The axes passed in are replaced by the grid on the same figure.

        Args:
            ax: the axes of the figure to draw on.
            sessions: ``(label, trend)`` pairs, ``trend`` mapping CL/CS/AT to a
                ``classify_trend`` result or None.
            title: figure title.
        """
        fig = ax.figure
        fig.clf()
        if not sessions:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "Nessuna sessione disponibile", ha='center', va='center')
            ax.set_axis_off()
            return

        bm = self.data["biomarkers"]
        rows = [
            ("CL", SummaryPlotter._get_cognitive_metric_label("Cognitive Load", bm["CL"], newline=True)),
            ("CS", SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", bm["CS"], newline=True)),
            ("AT", SummaryPlotter._get_cognitive_metric_label("Attention", bm["AT"], newline=True)),
        ]
        axes = fig.subplots(len(rows), len(sessions), squeeze=False, sharex=True)
        xs = np.linspace(0.0, 1.0, 101)

        for r, (key, row_label) in enumerate(rows):
            results = [trend.get(key) if trend else None for _, trend in sessions]
            row_vals = [v for res in results if res is not None for v in res["y"]]
            if row_vals:
                lo, hi = min(min(row_vals), 0.0), max(max(row_vals), 0.0)
                pad = max(hi - lo, 1.0)
                y_lim = (lo - 0.12 * pad, hi + 0.38 * pad)  # room on top for the class label
            for c, ((s_label, _), res) in enumerate(zip(sessions, results)):
                cax = axes[r][c]
                cax.axhline(0, color='gray', linestyle='--', linewidth=0.7)
                cax.grid(linestyle=':', alpha=0.5)
                if r == 0:
                    cax.set_title(s_label, fontsize=10, fontweight='bold')
                if c == 0:
                    cax.set_ylabel(f"{row_label}\nVariazione (%)", fontsize=8.5, fontweight='bold')
                if r == len(rows) - 1:
                    cax.set_xlabel("Avanzamento task (%)", fontsize=8.5)
                if res is None:
                    cax.text(0.5, 0.5, "n.d.", transform=cax.transAxes, ha='center', va='center', color='gray')
                    continue
                color = self._TREND_COLORS[res["code"]]
                cax.plot(res["t"] * 100, res["y"], 'o-', color="#566573", alpha=0.55, linewidth=1.0, markersize=3.5)
                cax.plot(xs * 100, np.polynomial.polynomial.polyval(xs, res["fit"]), color=color,
                         linewidth=2.4 if res["code"] != "flat" else 1.4,
                         linestyle='-' if res["code"] != "flat" else ':')
                cax.text(0.03, 0.95, trend_text(res), transform=cax.transAxes, ha='left', va='top',
                         fontsize=8.5, fontweight='bold', color=color,
                         bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.9))
                if row_vals:
                    cax.set_ylim(*y_lim)
            for cax in axes[r][1:]:
                cax.tick_params(labelleft=False)
            axes[r][0].set_xlim(0, 100)

        fig.suptitle(f"{title}\nMediane di {TREND_BINS} blocchi temporali; classe da fit lineare/quadratico "
                     f"(p < {TREND_ALPHA:g}, variazione $\\geq$ {TREND_MIN_DELTA:g} punti %)",
                     fontsize=10.5, fontweight='bold')

    def _draw_cognitive_tasks(self, ax, view_idx):
        """Draw the subject's cognitive tasks view.

        Views: 0 mean variation, 1 time course, 2 response times,
        3 response accuracy.
        """
        ax.clear()
        t_data = self.data["cognitive_tasks"]
        valid_tasks = [t for t in ["sart", "stroop", "arithmetic"] if t in t_data]
        if not valid_tasks:
            ax.text(0.5, 0.5, "Dati task cognitivi non disponibili per questo soggetto", ha='center', va='center')
            return
        task_labels = [t.title() if t != "sart" else "SART" for t in valid_tasks]
        cl_bm = self.data["biomarkers"]["CL"]
        cs_bm = self.data["biomarkers"]["CS"]
        at_bm = self.data["biomarkers"]["AT"]
        lbl_cl = SummaryPlotter._get_cognitive_metric_label("Cognitive Load", cl_bm, newline=False)
        lbl_cs = SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", cs_bm, newline=False)
        lbl_at = SummaryPlotter._get_cognitive_metric_label("Attention", at_bm, newline=False)

        x = np.arange(len(valid_tasks))
        w = 0.25

        if view_idx == 0:  # Mean variation %
            cl_ms = [t_data[t]["cl"] for t in valid_tasks]
            cs_ms = [t_data[t]["cs"] for t in valid_tasks]
            at_ms = [t_data[t]["at"] for t in valid_tasks]
            cl_m, cl_s = [m for m, s in cl_ms], [s for m, s in cl_ms]
            cs_m, cs_s = [m for m, s in cs_ms], [s for m, s in cs_ms]
            at_m, at_s = [m for m, s in at_ms], [s for m, s in at_ms]

            b1 = ax.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label=lbl_cl, color="#2b5c8f", edgecolor="#1a365d", alpha=0.9)
            b2 = ax.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label=lbl_cs, color="#c0392b", edgecolor="#78281f", alpha=0.9)
            b3 = ax.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label=lbl_at, color="#27ae60", edgecolor="#196f3d", alpha=0.9)

            self._format_bars_with_err(ax, [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)], unit="%")
            ax.set_title(r"Task Cognitivi - Variazione Media ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Variazione (%)", fontsize=10, fontweight="bold")
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        elif view_idx == 1:  # Time course of CL, CS and AT
            self._draw_trend(ax, [(lbl, t_data[t]["trend"]) for t, lbl in zip(valid_tasks, task_labels)], "Task Cognitivi - Andamento Temporale")
            return

        elif view_idx == 2:  # Mean response times (s)
            rt_ms = [t_data[t]["rt"] for t in valid_tasks]
            rt_m, rt_s = [m for m, s in rt_ms], [s for m, s in rt_ms]
            b = ax.bar(x, rt_m, yerr=rt_s, width=0.35, capsize=4, color="#34495e", edgecolor="#1c2833", alpha=0.9)
            self._format_bars_with_err(ax, [(b, rt_m, rt_s)], unit=" s", fmt="{val:.2f} s")
            ax.set_title(r"Task Cognitivi - Tempi di Risposta Medi ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Tempo (s)", fontsize=10, fontweight="bold")

        elif view_idx == 3:  # Response accuracy
            c_vals = [t_data[t]["corr"][0] for t in valid_tasks]
            e_vals = [t_data[t]["err"][0] for t in valid_tasks]
            to_vals = [t_data[t]["timeout"][0] for t in valid_tasks]

            b1 = ax.bar(x - w, c_vals, width=w, label="Corrette", color="#27ae60", edgecolor="#196f3d", alpha=0.9)
            b2 = ax.bar(x, e_vals, width=w, label="Errori", color="#c0392b", edgecolor="#78281f", alpha=0.9)
            b3 = ax.bar(x + w, to_vals, width=w, label="Timeout", color="#e67e22", edgecolor="#a04000", alpha=0.9)

            self._format_bars_single(ax, [(b1, c_vals), (b2, e_vals), (b3, to_vals)], fmt="{val:.0f}", is_positive_only=True)
            ax.set_title("Task Cognitivi - Accuratezza Risposte", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Conteggio", fontsize=10, fontweight="bold")
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=10, fontweight='bold')
        ax.set_xlim(-0.6, len(valid_tasks) - 0.4)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)

    def _draw_calibration(self, ax, view_idx):
        """Draw the subject's calibration view.

        Views: 0 mean variation, 1 time course, 2 time to max confidence,
        3 trials reaching max confidence. Every calibration of the subject is
        shown.
        """
        ax.clear()
        cal_data = self.data["calibrations"]
        valid_cals = list(cal_data.keys())  # session order
        if not valid_cals:
            ax.text(0.5, 0.5, "Dati calibrazione non disponibili per questo soggetto", ha='center', va='center')
            return
        cal_labels = [cal_data[k]["label"] for k in valid_cals]
        cl_bm = self.data["biomarkers"]["CL"]
        cs_bm = self.data["biomarkers"]["CS"]
        at_bm = self.data["biomarkers"]["AT"]
        lbl_cl = SummaryPlotter._get_cognitive_metric_label("Cognitive Load", cl_bm, newline=False)
        lbl_cs = SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", cs_bm, newline=False)
        lbl_at = SummaryPlotter._get_cognitive_metric_label("Attention", at_bm, newline=False)

        x = np.arange(len(valid_cals))
        w = 0.25

        if view_idx == 0:  # Mean variation %
            cl_ms = [cal_data[k]["cl"] for k in valid_cals]
            cs_ms = [cal_data[k]["cs"] for k in valid_cals]
            at_ms = [cal_data[k]["at"] for k in valid_cals]
            cl_m, cl_s = [m for m, s in cl_ms], [s for m, s in cl_ms]
            cs_m, cs_s = [m for m, s in cs_ms], [s for m, s in cs_ms]
            at_m, at_s = [m for m, s in at_ms], [s for m, s in at_ms]

            b1 = ax.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label=lbl_cl, color="#2b5c8f", edgecolor="#1a365d", alpha=0.9)
            b2 = ax.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label=lbl_cs, color="#c0392b", edgecolor="#78281f", alpha=0.9)
            b3 = ax.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label=lbl_at, color="#27ae60", edgecolor="#196f3d", alpha=0.9)

            self._format_bars_with_err(ax, [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)], unit="%")
            ax.set_title(r"NextMind Calibrazione - Variazione Media ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Variazione (%)", fontsize=10, fontweight="bold")
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        elif view_idx == 1:  # Time course of CL, CS and AT
            self._draw_trend(ax, [(cal_data[k]["label"], cal_data[k]["trend"]) for k in valid_cals], "NextMind Calibrazione - Andamento Temporale")
            return

        elif view_idx == 2:  # Time to maxConfidence == 1 (s)
            t_ms = [cal_data[k]["time"] for k in valid_cals]
            t_m, t_s = [m for m, s in t_ms], [s for m, s in t_ms]
            b = ax.bar(x, t_m, yerr=t_s, width=0.35, capsize=4, color="#8e44ad", edgecolor="#512e5f", alpha=0.9)
            self._format_bars_with_err(ax, [(b, t_m, t_s)], unit=" s", fmt="{val:.2f} s")
            ax.set_title(r"NextMind Calibrazione - Tempo a maxConfidence == 1 ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Tempo (s)", fontsize=10, fontweight="bold")

        elif view_idx == 3:  # Trials with maxConfidence == 1 (count)
            succ_vals = [cal_data[k]["succ"][0] for k in valid_cals]
            b = ax.bar(x, succ_vals, width=0.35, color="#2980b9", edgecolor="#1b4f72", alpha=0.9)
            self._format_bars_single(ax, [(b, succ_vals)], fmt="{val:.0f}", is_positive_only=True)
            ax.set_title("NextMind Calibrazione - Trial con maxConfidence == 1", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Conteggio", fontsize=10, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(cal_labels, fontsize=10, fontweight='bold')
        ax.set_xlim(-0.6, len(valid_cals) - 0.4)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)

    def _draw_vise(self, ax, view_idx):
        """Draw the subject's Vise Task view.

        Views: 0 mean variation, 1 time course, 2 action duration,
        3 correct-selection interval, 4 selections.
        """
        ax.clear()
        vise_data = self.data["visechallenges"]
        valid_vises = list(vise_data.keys())  # session order
        if not valid_vises:
            ax.text(0.5, 0.5, "Dati Vise Task non disponibili per questo soggetto", ha='center', va='center')
            return
        vise_labels = [vise_data[k]["label"] for k in valid_vises]
        cl_bm = self.data["biomarkers"]["CL"]
        cs_bm = self.data["biomarkers"]["CS"]
        at_bm = self.data["biomarkers"]["AT"]
        lbl_cl = SummaryPlotter._get_cognitive_metric_label("Cognitive Load", cl_bm, newline=False)
        lbl_cs = SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", cs_bm, newline=False)
        lbl_at = SummaryPlotter._get_cognitive_metric_label("Attention", at_bm, newline=False)

        x = np.arange(len(valid_vises))
        w = 0.25

        if view_idx == 0:  # Mean variation %
            cl_ms = [vise_data[k]["cl"] for k in valid_vises]
            cs_ms = [vise_data[k]["cs"] for k in valid_vises]
            at_ms = [vise_data[k]["at"] for k in valid_vises]
            cl_m, cl_s = [m for m, s in cl_ms], [s for m, s in cl_ms]
            cs_m, cs_s = [m for m, s in cs_ms], [s for m, s in cs_ms]
            at_m, at_s = [m for m, s in at_ms], [s for m, s in at_ms]

            b1 = ax.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label=lbl_cl, color="#2b5c8f", edgecolor="#1a365d", alpha=0.9)
            b2 = ax.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label=lbl_cs, color="#c0392b", edgecolor="#78281f", alpha=0.9)
            b3 = ax.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label=lbl_at, color="#27ae60", edgecolor="#196f3d", alpha=0.9)

            self._format_bars_with_err(ax, [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)], unit="%")
            ax.set_title(r"Vise Challenge - Variazione Media ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Variazione (%)", fontsize=10, fontweight="bold")
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        elif view_idx == 1:  # Time course of CL, CS and AT
            self._draw_trend(ax, [(vise_data[k]["label"], vise_data[k]["trend"]) for k in valid_vises], "Vise Challenge - Andamento Temporale")
            return

        elif view_idx == 2:  # Mean action duration (s)
            dur_ms = [vise_data[k]["dur"] for k in valid_vises]
            dur_m, dur_s = [m for m, s in dur_ms], [s for m, s in dur_ms]
            b = ax.bar(x, dur_m, yerr=dur_s, width=0.35, capsize=4, color="#16a085", edgecolor="#0e6655", alpha=0.9)
            self._format_bars_with_err(ax, [(b, dur_m, dur_s)], unit=" s", fmt="{val:.2f} s")
            ax.set_title(r"Vise Challenge - Durata Media Singola Azione ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Tempo (s)", fontsize=10, fontweight="bold")

        elif view_idx == 3:  # Correct selection interval (s)
            int_ms = [vise_data[k]["int"] for k in valid_vises]
            int_m, int_s = [m for m, s in int_ms], [s for m, s in int_ms]
            b = ax.bar(x, int_m, yerr=int_s, width=0.35, capsize=4, color="#d35400", edgecolor="#873600", alpha=0.9)
            self._format_bars_with_err(ax, [(b, int_m, int_s)], unit=" s", fmt="{val:.2f} s")
            ax.set_title(r"Vise Challenge - Intervallo tra Selezioni Corrette ($\mu \pm \sigma$)", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Tempo (s)", fontsize=10, fontweight="bold")

        elif view_idx == 4:  # Correct and wrong selections (count)
            c_vals = [vise_data[k]["corr"][0] for k in valid_vises]
            w_vals = [vise_data[k]["wrong"][0] for k in valid_vises]

            b1 = ax.bar(x - 0.17, c_vals, width=0.34, label="Corrette", color="#27ae60", edgecolor="#196f3d", alpha=0.9)
            b2 = ax.bar(x + 0.17, w_vals, width=0.34, label="Errori", color="#c0392b", edgecolor="#78281f", alpha=0.9)

            self._format_bars_single(ax, [(b1, c_vals), (b2, w_vals)], fmt="{val:.0f}", is_positive_only=True)
            ax.set_title("Vise Challenge - Selezioni Corrette ed Errori Totali", fontsize=11, fontweight="bold", pad=12)
            ax.set_ylabel("Conteggio", fontsize=10, fontweight="bold")
            ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(vise_labels, fontsize=10, fontweight='bold')
        ax.set_xlim(-0.6, len(valid_vises) - 0.4)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)

    def _draw_dev(self, ax):
        """Draw the difference between the subject's and the group's mean variations per task."""
        ax.clear()
        group_data = self.data["group_data"]
        if not group_data:
            ax.text(0.5, 0.5, "Dati riassuntivi di coorte (variation_summary.xlsx) non disponibili", ha='center', va='center')
            return

        cl_bm = self.data["biomarkers"]["CL"]
        cs_bm = self.data["biomarkers"]["CS"]
        at_bm = self.data["biomarkers"]["AT"]
        lbl_cl = SummaryPlotter._get_cognitive_metric_label("Cognitive Load", cl_bm, newline=False)
        lbl_cs = SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", cs_bm, newline=False)
        lbl_at = SummaryPlotter._get_cognitive_metric_label("Attention", at_bm, newline=False)

        task_keys = []
        task_labels = []
        cl_deltas = []
        cs_deltas = []
        at_deltas = []

        cog_sub = self.data["cognitive_tasks"]
        cog_grp = group_data.get("cognitive_tasks", {})
        for t in ["sart", "stroop", "arithmetic"]:
            if t in cog_sub and t in cog_grp:
                s_cl = cog_sub[t]["cl"][0]
                s_cs = cog_sub[t]["cs"][0]
                s_at = cog_sub[t]["at"][0]

                g_cl = SummaryPlotter._get_mean_std(cog_grp[t]["cl"])[0]
                g_cs = SummaryPlotter._get_mean_std(cog_grp[t]["cs"])[0]
                g_at = SummaryPlotter._get_mean_std(cog_grp[t]["at"])[0]

                task_keys.append(t)
                task_labels.append(t.title() if t != "sart" else "SART")
                cl_deltas.append(s_cl - g_cl)
                cs_deltas.append(s_cs - g_cs)
                at_deltas.append(s_at - g_at)

        # Calibrations and Vise sessions: every session of the subject, each one
        # against the cohort sessions with the same background sound
        # (sound_* sheets). Without a sound, the reference is the cohort
        # 'calibration' sheet (every calibration of every subject) or the Vise
        # condition with the same index.
        sound_grp = group_data.get("sound") or {}
        vise_grp = group_data.get("visechallenge", {})
        for task, sessions, base in (
            ("calibration", self.data["calibrations"], "Calibrazione"),
            ("visechallenge", self.data["visechallenges"], "Vise Task"),
        ):
            for s_key, s_info in sessions.items():
                snd = s_info.get("sound")
                ref = sound_grp.get(task, {}).get(snd) if snd else None
                if ref is None and task == "calibration":
                    ref = group_data.get("calibration") or None
                elif ref is None:
                    ref = (vise_grp.get(s_key) or {}).get("global")
                if not ref:
                    continue
                task_keys.append(s_key)
                task_labels.append(f"{base} {s_info['index']}")
                cl_deltas.append(s_info["cl"][0] - SummaryPlotter._get_mean_std(ref["cl"])[0])
                cs_deltas.append(s_info["cs"][0] - SummaryPlotter._get_mean_std(ref["cs"])[0])
                at_deltas.append(s_info["at"][0] - SummaryPlotter._get_mean_std(ref["at"])[0])

        if not task_keys:
            ax.text(0.5, 0.5, "Nessun task disponibile per il calcolo dello scostamento", ha='center', va='center')
            return

        x = np.arange(len(task_keys))
        w = 0.25

        b1 = ax.bar(x - w, cl_deltas, width=w, label=f"{lbl_cl} (Δ%)", color="#2b5c8f", edgecolor="#1a365d", alpha=0.9)
        b2 = ax.bar(x, cs_deltas, width=w, label=f"{lbl_cs} (Δ%)", color="#c0392b", edgecolor="#78281f", alpha=0.9)
        b3 = ax.bar(x + w, at_deltas, width=w, label=f"{lbl_at} (Δ%)", color="#27ae60", edgecolor="#196f3d", alpha=0.9)

        self._format_bars_single(ax, [(b1, cl_deltas), (b2, cs_deltas), (b3, at_deltas)], fmt="{val:+.1f}%")
        ax.set_title("Scostamento del Soggetto dalla Media di Coorte (Δ%)", fontsize=11, fontweight="bold", pad=12)
        ax.set_ylabel("Differenza dalla Media di Coorte (Δ%)", fontsize=10, fontweight="bold")
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=9, fontweight='bold')
        ax.set_xlim(-0.6, len(task_keys) - 0.4)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        ax.set_axisbelow(True)



# Per-subject plot catalogue: (draw method name, view index, output filename, figure size).
# A view index of None means the draw method takes no view argument.
SUBJECT_PLOT_SPECS = [
    ("_draw_cognitive_tasks", 0, "1_tasks_cognitive_variations.pdf", (8.5, 4.8)),
    ("_draw_cognitive_tasks", 1, "1_tasks_time_course.pdf", (10.0, 7.5)),
    ("_draw_cognitive_tasks", 2, "1_tasks_reaction_times.pdf", (7.0, 4.5)),
    ("_draw_cognitive_tasks", 3, "1_tasks_responses_accuracy.pdf", (8.5, 4.8)),
    ("_draw_calibration", 0, "2_calibration_cognitive_variations.pdf", (7.5, 4.8)),
    ("_draw_calibration", 1, "2_calibration_time_course.pdf", (10.0, 7.5)),
    ("_draw_calibration", 2, "2_calibration_time_to_maxconfidence.pdf", (7.0, 4.5)),
    ("_draw_calibration", 3, "2_calibration_trials_maxconfidence.pdf", (7.0, 4.5)),
    ("_draw_vise", 0, "3_visetask_cognitive_variations.pdf", (7.5, 4.8)),
    ("_draw_vise", 1, "3_visetask_time_course.pdf", (8.0, 7.5)),
    ("_draw_vise", 2, "3_visetask_action_duration.pdf", (7.0, 4.5)),
    ("_draw_vise", 3, "3_visetask_selection_interval.pdf", (7.0, 4.5)),
    ("_draw_vise", 4, "3_visetask_selections_accuracy.pdf", (7.5, 4.8)),
    ("_draw_dev", None, "4_deviation_from_cohort_mean.pdf", (11.0, 5.2)),
]


def export_subject_variation_plots(results_base, output_dir, records_base=None, verbose=True):
    """
    Headless exporter: render every per-subject summary bar plot of SubjectVariationsTab
    as a vector PDF, without opening any Tkinter window.

    Args:
        results_base: the subject RESULTS directory (e.g. RESULTS/Sub146__112124_26nov02).
        output_dir: destination directory for the PDF files.
        records_base: optional matching RECORDS directory for the subject.

    Returns:
        list[Path]: the PDF files written.
    """
    results_base = Path(results_base)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        tab = SubjectVariationsTab.build_headless(results_base, records_base=records_base)
    except Exception as exc:
        warning(f"Could not load per-subject plot data for {results_base.name}: {exc}")
        return []

    saved_files = []
    if verbose:
        info(f"Exporting per-subject plots to PDF in: {output_dir}")

    for method_name, view_idx, fname, fsize in SUBJECT_PLOT_SPECS:
        draw = getattr(tab, method_name, None)
        if draw is None:
            continue
        try:
            fig = Figure(figsize=fsize, dpi=150)
            ax = fig.add_subplot(1, 1, 1)
            if view_idx is None:
                draw(ax)
            else:
                draw(ax, view_idx)
            _safe_tight_layout(fig)
            _declutter_value_labels(fig)
            out_p = output_dir / fname
            fig.savefig(out_p, format="pdf", bbox_inches="tight")
            saved_files.append(out_p)
            if verbose:
                print(f"  -> Saved {out_p.name}")
        except Exception as exc:
            print(f"  [WARNING] Could not render {fname}: {exc}")

    if verbose:
        print(f"[OK] Exported {len(saved_files)} per-subject plot PDFs to: {output_dir}")
    return saved_files


def export_all_summary_plots(output_dir=None, results_root=None):
    """
    Export all group-level summary bar plots to PDF format in the target directory (default: RESULTS/plots).
    """
    return SummaryPlotter.export_all_summary_plots(output_dir=output_dir, results_root=results_root)


def run_summary_plots(headless=False, output_dir=None):
    """
    Entrypoint to load group-level summary data and launch SummaryPlotsApp,
    or headlessly export all PDF plots if headless=True.
    """
    if headless:
        return SummaryPlotter.export_all_summary_plots(output_dir=output_dir)

    print("\n[INFO] Loading summary data for global plots...")
    data = SummaryPlotter.load_summary_data()
    if not data or not data["subjects"]:
        warning("No data available to generate summary plots.")
        return None

    info(f"Found {len(data['subjects'])} subjects. Launching graphical interface...")
    app = SummaryPlotsApp(data)
    app.root.mainloop()
    return None
