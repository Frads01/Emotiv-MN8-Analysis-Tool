"""Box plots of the cognitive variations (CL, CS, AT) per task, and their Tkinter viewers.

One box plot per task, three boxes each (CL, CS, AT): the cognitive tasks
(sart, stroop, arithmetic), the nextmind tasks (calibration_1 ... N, vise1)
and the actions of vise1.

- One subject: the box is drawn from the windows the subject recorded during
  the task (``variation_evaluation.collect_subject_samples``, the same windows
  as ``variations.xlsx``).
- Group: one value per subject, the median of those windows; the subjects of
  IGNORE_RECORDINGS are left out.

The behavioral metrics are only in the report tables. Older versions (bars,
then one box value per session, with the background-sound, transition and
assembly-phase plots) are in ``LEGACY/removed_2026-11-19/modules/plotter/``.
"""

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
    """Write the value of a box or bar at ``(x, y)``; overlaps are fixed later by _declutter_value_labels.

    The white background keeps it readable over outlier dots and whiskers.
    """
    return ax.text(x, y, text, ha='center', va=va, fontsize=fontsize, fontweight='bold', gid=VALUE_LABEL_GID,
                   zorder=5, bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8))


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


class SummaryPlotter:
    """
    Reader of the group report (variation_summary.xlsx, used by the deviation
    tab of ``SubjectVariationsTab``) and box drawing shared by the plots.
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
    def winning_biomarkers(results_root, validation_dir=None, summary_file=None):
        """Codes of the CL, CS and AT biomarkers: ``{"cl", "cs", "at": code}``.

        From the ``closest`` sheet of ``validation/global.xlsx``; without it,
        the first three metrics of the ``baseline`` sheet of the summary
        workbook, else ``ratio.tli.avg``, ``band.betah.avg``, ``ratio.ei.avg``.
        """
        results_root = Path(results_root)
        validation_dir = Path(validation_dir) if validation_dir is not None else results_root / "validation"
        summary_file = Path(summary_file) if summary_file is not None else results_root / "variation_summary.xlsx"
        defaults = ("ratio.tli.avg", "band.betah.avg", "ratio.ei.avg")
        cl_bm, cs_bm, at_bm = defaults
        global_file = validation_dir / "global.xlsx"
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
        if (cl_bm, cs_bm, at_bm) == defaults and summary_file.is_file():
            try:
                wb = openpyxl.load_workbook(summary_file, data_only=True)
                if "baseline" in wb.sheetnames:
                    df_bl = SummaryPlotter._parse_sheet_sections(wb["baseline"]).get("_default_")
                    if df_bl is not None and not df_bl.empty:
                        found = df_bl["Metric"].dropna().tolist()
                        if len(found) >= 3:
                            cl_bm, cs_bm, at_bm = found[0], found[1], found[2]
            except Exception as e:
                debug(f"no baseline sheet to read the biomarkers from: {e}")
        return {"cl": cl_bm, "cs": cs_bm, "at": at_bm}

    @staticmethod
    def load_summary_data(results_root=None, validation_dir=None, summary_file=None,
                          subjects=None, include_sound=True):
        """Load the group summary data directly from ``RESULTS/variation_summary.xlsx``.

        Reading the report instead of recomputing the variations keeps the
        plots numerically identical to the report tables. The report is built
        first if missing. The winning biomarkers of load, stress and attention
        come from ``validation/global.xlsx`` (sheet ``closest``).

        Args:
            results_root: the ``RESULTS`` folder; defaults to ``./RESULTS``.
            validation_dir: the validation folder; defaults to
                ``<results_root>/validation``.
            summary_file: the workbook to read instead of
                ``<results_root>/variation_summary.xlsx``; it is not built
                when missing (the single-subject plots pass a workbook of
                one subject, see ``export_subject_variation_plots``).
            subjects: the subject folders the workbook covers; default every
                ``Sub*`` folder of ``results_root``.
            include_sound: read the background-sound workbook.

        Returns:
            dict | None: subjects, biomarkers and the mean/std values of the
            cognitive tasks, calibration, Vise conditions and background-sound groups;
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

        own_file = summary_file is not None
        summary_file = Path(summary_file) if own_file else results_root / "variation_summary.xlsx"
        if not summary_file.is_file() and not own_file:
            try:
                from modules.validation.variation_evaluation import build_global_report
                build_global_report(results_root, summary_file)
            except Exception as e:
                warning(f"Could not generate variation_summary.xlsx: {e}")

        if not summary_file.is_file():
            error(f"Summary file not found: {summary_file}")
            return None

        recordings = list(subjects) if subjects is not None else sorted([
            d for d in os.listdir(results_root)
            if (results_root / d).is_dir() and d.startswith("Sub")
        ])

        bms = SummaryPlotter.winning_biomarkers(results_root, validation_dir, summary_file)
        cl_bm, cs_bm, at_bm = bms["cl"], bms["cs"], bms["at"]
        wb = openpyxl.load_workbook(summary_file, data_only=True)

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
                }

        # 2. Calibration: one "Calibration <n>" group per calibration index
        if "calibration" in wb.sheetnames:
            cal_groups = SummaryPlotter._parse_wide_sheet(wb["calibration"]).get("_default_", {})
            summary_data["calibration"] = {
                f"calibration_{m.group(1)}": {
                    "cl": SummaryPlotter._extract_metric_ms(g["df"], cl_bm),
                    "cs": SummaryPlotter._extract_metric_ms(g["df"], cs_bm),
                    "at": SummaryPlotter._extract_metric_ms(g["df"], at_bm),
                }
                for name, g in cal_groups.items()
                for m in [re.match(r"^Calibration (\d+)$", name)] if m and g["sessions"]
            }

        # 3. Vise Task conditions: one column group "Vise Task <n>" per condition
        # (older files also have a pooled "ViseChallengeMean" group: not a condition)
        if "visechallenge" in wb.sheetnames:
            conds = SummaryPlotter._vise_conditions(
                SummaryPlotter._parse_wide_sheet(wb["visechallenge"]), cl_bm, cs_bm, at_bm,
            )
            summary_data["visechallenge"] = {
                "visechallenge_" + name.rsplit(" ", 1)[-1]: cond
                for name, cond in conds.items() if re.match(r"^Vise Task \d+$", name)
            }

        # 5. Comparison by background sound: a workbook of its own, written
        # only if a sound is defined (older summaries keep the two sheets in
        # variation_summary.xlsx itself)
        if include_sound:
            sound_file = results_root / "variation_summary_sound.xlsx"
            wb_sound = openpyxl.load_workbook(sound_file, data_only=True) if sound_file.is_file() else wb
            summary_data["sound"] = SummaryPlotter._load_sound_data(wb_sound, cl_bm, cs_bm, at_bm)
        else:
            summary_data["sound"] = {"calibration": {}, "visechallenge": {}}

        return summary_data

    @staticmethod
    def _vise_conditions(sections, cl_bm, cs_bm, at_bm, key=lambda name: name):
        """Per-group Vise data (global and per action) of a parsed side-by-side Vise sheet.

        Returns:
            dict: ``{key(name): {"global": {...}, "actions": {action: {...}}, "n": sessions}}``.
        """
        def _metrics(df):
            return {
                "cl": SummaryPlotter._extract_metric_ms(df, cl_bm),
                "cs": SummaryPlotter._extract_metric_ms(df, cs_bm),
                "at": SummaryPlotter._extract_metric_ms(df, at_bm),
            }

        result = {}
        for name, g in sections.get("Global", {}).items():
            if not g["sessions"]:
                continue
            cond = {"global": _metrics(g["df"]), "actions": {}, "n": g["sessions"]}
            for sec_name, groups in sections.items():
                if sec_name.startswith("Action:") and name in groups and groups[name]["sessions"]:
                    cond["actions"][sec_name.replace("Action:", "").strip()] = _metrics(groups[name]["df"])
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

    #: Edge color of the boxes, whiskers, medians and mean markers.
    BOX_EDGE = "#1c2833"

    @staticmethod
    def draw_boxes(ax, xlabels, series, fmt, signed=True, xtick_fontsize=10, legend=True):
        """Box plots of one or more series, one box per series at every X position.

        Box: first to third quartile, line at the median, whiskers to the last
        value within 1.5 IQR, dots beyond. A position with one value only gets
        a diamond of the series color, one without values nothing. The median
        is written above the upper whisker.

        Args:
            ax: the axes to draw on.
            xlabels: one label per X position.
            series: ``(legend label or None, color or list of colors per X
                position, [values per X position])`` triples.
            fmt: function from the median to the label text.
            signed: the values can be negative (dashed line at zero).
            xtick_fontsize: font size of the X tick labels.
            legend: draw the legend of the series that have a label.

        Returns:
            list: per series, the box patch of every X position (None where
            there is no box).
        """
        from matplotlib.patches import Patch

        k = max(len(series), 1)
        x = np.arange(len(xlabels))
        step = 0.8 / k
        width = min(step * 0.8, 0.35)
        offsets = (np.arange(k) - (k - 1) / 2) * step
        values = [[np.asarray([] if d is None else d, dtype=float).ravel() for d in dists]
                  for _, _, dists in series]
        values = [[v[np.isfinite(v)] for v in row] for row in values]
        flat = np.concatenate([v for row in values for v in row] or [np.array([])])
        if flat.size:
            lo, hi = float(min(flat.min(), 0.0)), float(max(flat.max(), 0.0))
        else:
            lo, hi = 0.0, 1.0
        span = (hi - lo) or abs(hi) or 1.0
        edge = SummaryPlotter.BOX_EDGE

        boxes, handles = [], []
        for s_idx, ((label, colors, _dists), row) in enumerate(zip(series, values)):
            row_boxes = []
            for x_idx, vals in enumerate(row):
                color = colors[x_idx % len(colors)] if isinstance(colors, (list, tuple)) else colors
                pos = x[x_idx] + offsets[s_idx]
                if vals.size == 0:
                    row_boxes.append(None)
                    continue
                if vals.size == 1:
                    ax.plot([pos], vals, linestyle="none", marker="D", markersize=7, color=color,
                            markeredgecolor=edge, zorder=3)
                    row_boxes.append(None)
                    top = float(vals[0])
                else:
                    bp = ax.boxplot(
                        [vals], positions=[pos], widths=width, patch_artist=True, showmeans=False,
                        manage_ticks=False,
                        boxprops=dict(facecolor=color, edgecolor=edge, alpha=0.75),
                        medianprops=dict(color=edge, linewidth=1.6),
                        whiskerprops=dict(color=edge), capprops=dict(color=edge),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=color,
                                        markeredgecolor="none", alpha=0.6))
                    row_boxes.append(bp["boxes"][0])
                    # Above the upper whisker, next to its box even when outliers are higher
                    top = float(np.max(bp["whiskers"][1].get_ydata()))
                _value_label(ax, pos, top + span * 0.02, fmt(float(np.median(vals))), 'bottom', 8)
            boxes.append(row_boxes)
            if label:
                face = colors if not isinstance(colors, (list, tuple)) else colors[0]
                handles.append(Patch(facecolor=face, edgecolor=edge, alpha=0.75, label=label))

        # Room on top for the one-row legend
        ax.set_ylim(lo - span * 0.08, hi + span * (0.30 if legend and handles else 0.15))
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=xtick_fontsize, fontweight='bold')
        ax.set_xlim(-0.6, len(xlabels) - 0.4)
        if signed:
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        if legend and handles:
            ax.legend(handles=handles, loc="upper center", ncol=len(handles), framealpha=0.9, fontsize=8.5,
                      handlelength=1.4, columnspacing=1.2)
        return boxes

#: The cognitive tasks, in plot order: (samples key, label).
COGNITIVE_TASKS = (("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Arithmetic"))

#: The viseX tasks of the "nextmind tasks" figure and of the actions figure.
NEXTMIND_VISE = ("visechallenge_1",)

#: Box color of each cognitive biomarker.
_COG_COLORS = {"cl": "#2b5c8f", "cs": "#c0392b", "at": "#27ae60"}


def task_label(key, italian=False):
    """Axis label of a task: ``sart`` -> ``SART``, ``calibration_2`` -> ``Calibration 2``, ``visechallenge_1`` -> ``Vise 1``."""
    if key in dict(COGNITIVE_TASKS):
        return dict(COGNITIVE_TASKS)[key]
    if key.startswith("calibration_"):
        return f"{'Calibrazione' if italian else 'Calibration'} {_sheet_index(key)}"
    if key.startswith("visechallenge_"):
        return f"Vise {_sheet_index(key)}"
    return str(key)


def subject_task_windows(samples, biomarkers):
    """Window values of CL, CS and AT in every task of one subject.

    Args:
        samples: ``variation_evaluation.collect_subject_samples`` of the
            subject (the windows ``variations.xlsx`` is computed from).
        biomarkers: ``{"cl", "cs", "at": biomarker code}``.

    Returns:
        dict: ``{"cognitive": {task: values}, "nextmind": {task: values},
        "actions": {viseX: {action: values}}}``, every ``values`` a
        ``{"cl", "cs", "at": array}`` dict. Tasks in plot order: sart,
        stroop, arithmetic; calibration_1 ... calibration_N, then the viseX of
        ``NEXTMIND_VISE``, whose actions are the only ones given.
    """
    def bio(sample):
        vals = {k.lower(): v for k, v in (sample.get("bio") or {}).items()}
        return {key: np.asarray(vals.get(bm.lower(), []), dtype=float) for key, bm in biomarkers.items()}

    out = {"cognitive": {}, "nextmind": {}, "actions": {}}
    for key, _label in COGNITIVE_TASKS:
        if samples.get(key):
            out["cognitive"][key] = bio(samples[key])
    for key in sorted((k for k in samples if k.startswith("calibration_")), key=_sheet_index):
        out["nextmind"][key] = bio(samples[key])
    for key in sorted((k for k in samples if k.startswith("visechallenge_")), key=_sheet_index):
        if key in NEXTMIND_VISE:
            out["nextmind"][key] = bio(samples[key])
            out["actions"][key] = {act: bio(a) for act, a in (samples[key].get("actions") or {}).items()}
    return out


def _subject_samples(results_dir, biomarkers, records_dir=None):
    """``collect_subject_samples`` of one subject, without its progress output."""
    import contextlib
    import io
    from modules.validation.variation_evaluation import _find_subject_records_dir, collect_subject_samples
    results_dir = Path(results_dir)
    if records_dir is None or not Path(records_dir).is_dir():
        records_dir = _find_subject_records_dir(results_dir.name, results_dir.parent)
    with contextlib.redirect_stdout(io.StringIO()):
        return collect_subject_samples(results_dir, records_dir, list(biomarkers.values()))


def group_task_medians(results_root, biomarkers):
    """The values of the group box plots: one per subject per task.

    For every subject and task (and every action of vise1) the value is
    the median of the CL, CS and AT windows the subject recorded during it.
    ``calibration_<n>`` collects the subjects who did an n-th calibration.
    The subjects of IGNORE_RECORDINGS are left out.

    Args:
        results_root: the ``RESULTS`` folder.
        biomarkers: ``{"cl", "cs", "at": biomarker code}``.

    Returns:
        dict: the shape of :func:`subject_task_windows` with the list of the
        subject medians instead of the window values, plus ``"subjects"``,
        the subjects used.
    """
    from modules.validation.utils import is_ignored_recording
    results_root = Path(results_root)
    out = {"cognitive": {}, "nextmind": {}, "actions": {}, "subjects": []}

    def _add(store, key, vals):
        entry = store.setdefault(key, {k: [] for k in biomarkers})
        for k, arr in vals.items():
            arr = arr[np.isfinite(arr)]
            if arr.size:
                entry[k].append(float(np.median(arr)))

    for subj_dir in sorted(d for d in results_root.iterdir() if d.is_dir() and d.name.startswith("Sub")):
        if is_ignored_recording(subj_dir.name):
            continue
        try:
            windows = subject_task_windows(_subject_samples(subj_dir, biomarkers), biomarkers)
        except Exception as e:
            warning(f"{subj_dir.name} left out of the group box plots: {e}")
            continue
        if not (windows["cognitive"] or windows["nextmind"]):
            continue
        out["subjects"].append(subj_dir.name)
        for part in ("cognitive", "nextmind"):
            for key, vals in windows[part].items():
                _add(out[part], key, vals)
        for vise, acts in windows["actions"].items():
            for act, vals in acts.items():
                _add(out["actions"].setdefault(vise, {}), act, vals)

    order = [k for k, _ in COGNITIVE_TASKS]
    out["cognitive"] = {k: out["cognitive"][k] for k in order if k in out["cognitive"]}
    out["nextmind"] = dict(sorted(out["nextmind"].items(),
                                  key=lambda kv: (kv[0].startswith("visechallenge_"), _sheet_index(kv[0]))))
    out["actions"] = dict(sorted(out["actions"].items(), key=lambda kv: _sheet_index(kv[0])))
    return out


def render_task_boxes(ax, boxes, biomarkers, title, label=task_label, show_n=False,
                      ylabel="Variation (%)", xtick_fontsize=10):
    """Three boxes per task, CL, CS and AT, with the median written above each.

    Args:
        ax: the axes to draw on.
        boxes: ``{task: {"cl", "cs", "at": values}}`` in plot order.
        biomarkers: ``{"cl", "cs", "at": biomarker code}``, for the legend.
        title: the plot title.
        label: function from a task key to its axis label.
        show_n: write under each task the number of values of its boxes
            (the subjects, in the group plots).
        ylabel: the Y axis label.
        xtick_fontsize: font size of the task labels.
    """
    ax.clear()
    keys = list(boxes)
    if not keys:
        ax.text(0.5, 0.5, "No data", ha='center', va='center')
        ax.set_axis_off()
        return
    xlabels = [f"{label(k)}\n(n={max(len(v) for v in boxes[k].values())})" if show_n else label(k) for k in keys]
    names = {"cl": SummaryPlotter._get_cognitive_metric_label("Cognitive Load", biomarkers["cl"]),
             "cs": SummaryPlotter._get_cognitive_metric_label("Cognitive Stress", biomarkers["cs"]),
             "at": SummaryPlotter._get_cognitive_metric_label("Attention", biomarkers["at"])}
    SummaryPlotter.draw_boxes(
        ax, xlabels, [(names[m], _COG_COLORS[m], [boxes[k][m] for k in keys]) for m in ("cl", "cs", "at")],
        lambda v: f"{v:+.1f}%", signed=True, xtick_fontsize=xtick_fontsize)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)


def box_figures(boxes, biomarkers, group=True, italian=False):
    """Every box plot figure of ``boxes``: ``[(file name, tab label, figure size, draw(ax))]``.

    Args:
        boxes: :func:`group_task_medians` (``group``) or
            :func:`subject_task_windows` of one subject.
        biomarkers: ``{"cl", "cs", "at": biomarker code}``.
        group: one value per subject (else the windows of one subject).
        italian: Italian titles and labels.
    """
    if italian:
        note = "mediana di ogni soggetto" if group else "box plot sulle finestre"
        names = ("Task cognitivi", "Task nextmind", "Azioni Vise {n}", "TASK COGNITIVI", "TASK NEXTMIND",
                 "AZIONI VISE {n}", "Variazione (%)")
    else:
        note = "one value per subject: the median of its windows" if group else "box plot over the windows"
        names = ("Cognitive Tasks", "NextMind Tasks", "Vise {n} Actions", "COGNITIVE TASKS", "NEXTMIND TASKS",
                 "VISE {n} ACTIONS", "Variation (%)")
    lbl = lambda k: task_label(k, italian)  # noqa: E731
    figs = []
    if boxes.get("cognitive"):
        figs.append(("1_cognitive_tasks.pdf", names[3], (8.5, 4.8),
                     lambda ax: render_task_boxes(ax, boxes["cognitive"], biomarkers,
                                                  f"{names[0]} - CL, CS, AT ({note})", lbl, group, names[6])))
    if boxes.get("nextmind"):
        figs.append(("2_nextmind_tasks.pdf", names[4], (9.5, 4.8),
                     lambda ax: render_task_boxes(ax, boxes["nextmind"], biomarkers,
                                                  f"{names[1]} - CL, CS, AT ({note})", lbl, group, names[6])))
    for vise, acts in (boxes.get("actions") or {}).items():
        n = _sheet_index(vise)
        figs.append((f"3_vise{n}_actions.pdf", names[5].format(n=n), (9.5, 4.8),
                     lambda ax, acts=acts, n=n: render_task_boxes(
                         ax, acts, biomarkers, f"{names[2].format(n=n)} - CL, CS, AT ({note})",
                         lambda a: a, group, names[6], xtick_fontsize=9)))
    return figs


def export_box_figures(figs, output_dir, verbose=True):
    """Save every figure of :func:`box_figures` as a PDF in ``output_dir``; return the paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for fname, _tab, size, draw in figs:
        fig = Figure(figsize=size, dpi=150)
        draw(fig.add_subplot(1, 1, 1))
        saved.append(_save_pdf(fig, output_dir / fname))
    if verbose:
        print(f"[OK] {len(saved)} box plot PDFs saved to: {output_dir}")
    return saved


def load_group_boxes(results_root=None):
    """Biomarkers and :func:`group_task_medians` of the whole group, or None without subjects."""
    results_root = Path(results_root) if results_root is not None else Path(os.getcwd()) / "RESULTS"
    biomarkers = SummaryPlotter.winning_biomarkers(results_root)
    boxes = group_task_medians(results_root, biomarkers)
    if not boxes["subjects"]:
        warning("No subject available for the group box plots.")
        return None
    return {"biomarkers": biomarkers, "boxes": boxes}


class SummaryPlotsApp:
    """Window with the group box plots, one tab per figure, editable titles and PDF export."""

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
        for fname, tab_label, _size, draw in box_figures(data["boxes"], data["biomarkers"], group=True):
            self._add_tab(tab_label, fname, draw)

    def _on_close(self):
        """Close the window (shared implementation in plotter/utils.py)."""
        close_tk_window(self.root)

    def _add_tab(self, text, fname, draw):
        """One tab: the plot, the title / axis label fields and the PDF export."""
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=text)
        plot_frame = ttk.Frame(tab)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)
        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        NavigationToolbar2Tk(canvas, plot_frame).update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(tab, text="Text Customization & PDF Export")
        edit_frame.pack(fill='x', padx=10, pady=6)
        row = ttk.Frame(edit_frame)
        row.pack(fill='x', padx=6, pady=4)
        entries = {}
        for key, label, width in (("title", "Title:", 52), ("xlabel", "X Axis:", 22), ("ylabel", "Y Axis:", 25)):
            ttk.Label(row, text=label).pack(side='left', padx=(0, 4))
            entries[key] = ttk.Entry(row, width=width)
            entries[key].pack(side='left', padx=(0, 12))
        status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        status.pack(anchor='w', padx=8, pady=(0, 4))

        def _refresh():
            fig.tight_layout()
            _declutter_value_labels(fig)
            canvas.draw()

        def _apply():
            ax.set_title(entries["title"].get(), fontsize=11, fontweight="bold", pad=12)
            ax.set_xlabel(entries["xlabel"].get(), fontsize=10, fontweight="bold")
            ax.set_ylabel(entries["ylabel"].get(), fontsize=10, fontweight="bold")
            _refresh()
            status.config(text="✓ Plot labels updated!")
            self.root.after(3000, lambda: status.config(text=""))

        ttk.Button(row, text="Update Labels", command=_apply).pack(side='left', padx=6)
        ttk.Button(row, text="Export PDF",
                   command=lambda: self._export_pdf(fig, fname, status)).pack(side='right', padx=6)

        draw(ax)
        for key, value in (("title", ax.get_title()), ("xlabel", ax.get_xlabel()), ("ylabel", ax.get_ylabel())):
            entries[key].insert(0, value)
        _refresh()

    def _export_pdf(self, fig, fname, status):
        """Ask for a file name (default under RESULTS/plots) and save the figure as PDF."""
        out_dir = Path(os.getcwd()) / "RESULTS" / "plots"
        out_dir.mkdir(parents=True, exist_ok=True)
        file_path = filedialog.asksaveasfilename(
            parent=self.root, title="Save Plot as PDF", initialdir=str(out_dir), initialfile=fname,
            filetypes=[("PDF Document", "*.pdf"), ("All Files", "*.*")])
        if not file_path:
            return
        try:
            fig.savefig(file_path, format="pdf", bbox_inches="tight")
            print(f"[OK] Summary plot PDF saved to: {file_path}")
            status.config(text=f"✓ Exported to: {os.path.basename(file_path)}")
        except Exception as e:
            error(f"Unable to save PDF: {e}")


class SubjectVariationsTab:
    """
    The "RIASSUNTO VARIAZIONI" tab of PLOTTER.py: box plots of CL, CS and AT
    over the windows of every task (cognitive tasks, nextmind tasks, viseX
    actions), their time course, and the deviation from the group mean.
    """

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

        self._canvases = {}
        self._current_views = {}
        self._tabs = []  # (key, combobox or None, draw function), in tab order
        views = ["Variazione % (CL, CS, AT), box plot sulle finestre",
                 "Andamento Temporale (Crescente, Decrescente, Costante, ∩, ∪)"]
        self._add_tab("cog", "TASK COGNITIVI", "Vista:", views, self._draw_cognitive_tasks)
        self._add_tab("nextmind", "TASK NEXTMIND", "Vista:", views, self._draw_nextmind)
        self._vise_keys = list(self.data["windows"]["actions"])
        if self._vise_keys:
            self._add_tab("actions", "AZIONI VISE", "Vise:",
                          [task_label(k, italian=True) for k in self._vise_keys], self._draw_actions)
        self._add_tab("dev", "SCOSTAMENTO DALLA MEDIA",
                      "Scostamento rispetto alla media di gruppo (RESULTS/variation_summary.xlsx):", None,
                      lambda ax, _v: self._draw_dev(ax))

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
                }

        # Windows of CL, CS and AT in every task, for the box plots
        cog = {"cl": cl_bm, "cs": cs_bm, "at": at_bm}
        res["cog"] = cog
        try:
            res["windows"] = subject_task_windows(_subject_samples(self.results_base, cog, self.records_base), cog)
        except Exception as e:
            warning(f"could not read the windows of the subject: {e}")
            res["windows"] = {"cognitive": {}, "nextmind": {}, "actions": {}}

        return res

    def _add_tab(self, key, text, caption, views, draw):
        """A tab with a caption, an optional view selector and one plot."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=text)
        ctrl_frame = ttk.Frame(frame)
        ctrl_frame.pack(fill='x', padx=10, pady=6)
        ttk.Label(ctrl_frame, text=caption, font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        combo = None
        if views:
            combo = ttk.Combobox(ctrl_frame, state="readonly", width=62, font=("Arial", 10), values=views)
            combo.current(0)
            combo.pack(side='left', padx=6)
            combo.bind("<<ComboboxSelected>>", lambda e: self._render_current_active_tab())
        plot_frame = ttk.Frame(frame)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)
        fig = Figure(figsize=(10, 5), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        self._canvases[key] = (fig, ax, canvas, toolbar)
        self._tabs.append((key, combo, draw))

    def _render_current_active_tab(self):
        """Redraw the plot of the currently selected tab."""
        try:
            curr_idx = self.notebook.index(self.notebook.select())
        except Exception as e:
            debug(f"active tab not readable, redrawing the first one: {e}")
            curr_idx = 0
        if 0 <= curr_idx < len(self._tabs):
            key, combo, draw = self._tabs[curr_idx]
            self._redraw(key, draw, combo.current() if combo is not None else 0)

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
        draw(ax, v_idx)
        _safe_tight_layout(fig)
        _declutter_value_labels(fig)
        canvas.draw()
        self._current_views[key] = v_idx if v_idx is not None else 0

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

    _BOX_TITLE = "CL, CS, AT (box plot sulle finestre)"

    def _draw_cognitive_tasks(self, ax, view_idx):
        """Cognitive tasks of the subject: 0 box plot over the windows, 1 time course."""
        if view_idx == 1:
            t_data = self.data["cognitive_tasks"]
            self._draw_trend(ax, [(task_label(t), t_data[t]["trend"]) for t, _ in COGNITIVE_TASKS if t in t_data],
                             "Task cognitivi - Andamento Temporale")
            return
        render_task_boxes(ax, self.data["windows"]["cognitive"], self.data["cog"],
                          f"Task cognitivi - {self._BOX_TITLE}", ylabel="Variazione (%)")

    def _draw_nextmind(self, ax, view_idx):
        """Nextmind tasks of the subject (calibrations, vise1): 0 box plot over the windows, 1 time course."""
        if view_idx == 1:
            sessions = [(task_label(k, italian=True), v["trend"]) for k, v in self.data["calibrations"].items()]
            sessions += [(task_label(k, italian=True), v["trend"]) for k, v in self.data["visechallenges"].items()
                         if k in NEXTMIND_VISE]
            self._draw_trend(ax, sessions, "Task nextmind - Andamento Temporale")
            return
        render_task_boxes(ax, self.data["windows"]["nextmind"], self.data["cog"],
                          f"Task nextmind - {self._BOX_TITLE}", lambda k: task_label(k, italian=True),
                          ylabel="Variazione (%)")

    def _draw_actions(self, ax, view_idx):
        """Actions of the selected viseX, box plot over the windows of each action."""
        vise = self._vise_keys[view_idx if 0 <= view_idx < len(self._vise_keys) else 0]
        render_task_boxes(ax, self.data["windows"]["actions"][vise], self.data["cog"],
                          f"Azioni {task_label(vise, italian=True)} - {self._BOX_TITLE}", lambda a: a,
                          ylabel="Variazione (%)", xtick_fontsize=9)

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
        # (sound_* sheets). Without a sound, the reference is the cohort column
        # with the same index ('Calibration <n>' or 'Vise Task <n>').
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
                    ref = (group_data.get("calibration") or {}).get(s_key)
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



def export_subject_variation_plots(results_base, output_dir, records_base=None, verbose=True):
    """Option 10: the box plots of one subject (windows of every task) as PDFs in ``output_dir``.

    Same figures as the group (``1_cognitive_tasks.pdf``, ``2_nextmind_tasks.pdf``,
    ``3_vise<n>_actions.pdf``), each box drawn from the windows of the subject.

    Returns:
        list[Path]: the PDF files written.
    """
    results_base = Path(results_base)
    biomarkers = SummaryPlotter.winning_biomarkers(results_base.parent)
    try:
        windows = subject_task_windows(_subject_samples(results_base, biomarkers, records_base), biomarkers)
    except Exception as exc:
        warning(f"Could not read the windows of {results_base.name}: {exc}")
        return []
    return export_box_figures(box_figures(windows, biomarkers, group=False), output_dir, verbose)


def export_all_summary_plots(output_dir=None, results_root=None):
    """Option 6, headless: the group box plots as PDFs (default ``<RESULTS>/plots``)."""
    results_root = Path(results_root) if results_root is not None else Path(os.getcwd()) / "RESULTS"
    data = load_group_boxes(results_root)
    if data is None:
        return []
    output_dir = Path(output_dir) if output_dir is not None else results_root / "plots"
    print(f"\n[INFO] Group box plots of {len(data['boxes']['subjects'])} subjects, saved to: {output_dir}")
    return export_box_figures(box_figures(data["boxes"], data["biomarkers"], group=True), output_dir)


def run_summary_plots(headless=False, output_dir=None):
    """Option 6: open the window of the group box plots, or export them with ``headless``."""
    if headless:
        return export_all_summary_plots(output_dir=output_dir)
    print("\n[INFO] Loading the group box plots...")
    data = load_group_boxes()
    if data is None:
        return None
    info(f"Found {len(data['boxes']['subjects'])} subjects. Launching graphical interface...")
    app = SummaryPlotsApp(data)
    app.root.mainloop()
    return None
