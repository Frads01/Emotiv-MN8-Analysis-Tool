"""Per-task plots of the selected EEG metrics, Emotiv PM indexes and network predictions."""

import os
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import to_rgb, to_hex
import numpy as np
import pandas as pd

import modules.CONSTANTS as cst
from .utils import _extend_step, plot_smooth_line
from ..logging_utils import debug, warning


# Re-exported to keep the module interface unchanged: the implementation lives
# in results_paths.py, shared with data_loader.py.
from .results_paths import (  # noqa: E402,F401
    confidence_color,
    get_metric_components,
    numeric_time,
    result_kind,
)


class MetricPlotter:
    """Renders interactive plots of selected EEG metrics, ratios, and performance metrics."""

    NEXTMIND_STATUS_COLORS = {
        "success": "green",
        "timeout": "blue",
        "aborted": "red",
    }
    #: Curve colors of the selected metrics, in order (CL, CS, AT first): the
    #: Okabe-Ito palette, chosen to stay distinct when curves overlap and for
    #: colour-blind readers.
    PALETTE = (
        "#0072B2",  # blue (CL)
        "#FF8000",  # orange (CS)
        "#00CC00",  # green (AT)
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#000000",  # black
    )
    #: Same colors for the same meaning in every plot: load / workload, stress, attention.
    LOAD_COLOR, STRESS_COLOR, ATTENTION_COLOR = PALETTE[0], PALETTE[1], PALETTE[2]
    THRESHOLD_LABELS = {
        3: ("Low", "Medium", "High"),
        4: ("Low", "Normal", "Moderate", "High"),
    }

    def __init__(self, save_dir, all_tasks_data, selected_metrics, metric_labels=None, records_base=None, results_base=None, clip_plotted_data=None, show_scaled=False):
        """
        Args:
            save_dir: folder where the PDF files are saved.
            all_tasks_data: output of ``DataLoader.load_all`` (per-task data).
            selected_metrics: metric names to plot; each gets a palette color.
            metric_labels: optional ``{metric: label}`` for the titles.
            records_base: recording folder in ``RECORDS/`` (PM, markers).
            results_base: matching ``RESULTS/`` folder; derived if not given.
            clip_plotted_data: clip negative variations to 0; defaults to
                ``cst.BASELINE_PLOT_CLIP``.
            show_scaled: plot the ``scaled`` PM/inference series instead of
                the ``smoothed`` ones.
        """
        self.save_dir = save_dir
        self.all_tasks_data = all_tasks_data
        self.selected_metrics = selected_metrics
        self.metric_labels = metric_labels or {}
        self.records_base = records_base
        if results_base is not None:
            self.results_base = results_base
        elif records_base:
            from .data_loader import DataLoader
            self.results_base = DataLoader._resolve_results_session_dir(records_base)
        else:
            self.results_base = None
        self._pm_df_cache = None
        self.clip_plotted_data = getattr(cst, "BASELINE_PLOT_CLIP", False) if clip_plotted_data is None else bool(clip_plotted_data)
        self.show_scaled = bool(show_scaled)
        self.metric_colors = {
            metric: self.PALETTE[i % len(self.PALETTE)]
            for i, metric in enumerate(selected_metrics)
        }
        self.set_role_colors(getattr(cst, "PLOT_COLOR_CL", self.LOAD_COLOR),
                             getattr(cst, "PLOT_COLOR_CS", self.STRESS_COLOR),
                             getattr(cst, "PLOT_COLOR_AT", self.ATTENTION_COLOR))
        self._threshold_cache = {}
        self._continuous_range_cache = {}
        # Display options (changed from the PLOTTER window): the baseline median
        # line, the max confidence table of the calibrations, the text size
        self.show_baseline = bool(getattr(cst, "PLOT_SHOW_BASELINE", True))
        self.show_calibration_box = bool(getattr(cst, "PLOT_SHOW_CALIBRATION_BOX", True))
        self.font_scale = float(getattr(cst, "PLOT_FONT_SCALE", 1.0))
        # Export style (curve export): no title, Italian texts, the legend
        # names each metric by its meaning and biomarker
        self.export_labels = False
        # Size in inches of the single plots (one metric, or all of them, of one task)
        self.single_figsize = (16, 5)
        # Legend labels of the metric curves drawn so far (one legend column for them)
        self._curve_labels = set()
        # False: the figures are not written when drawn, only remembered with
        # their PDF path, so the GUI can save the one shown (see save_shown_figure).
        self.auto_save = True
        os.makedirs(self.save_dir, exist_ok=True)

    def _metric_role(self, metric):
        """``"cl"``, ``"cs"`` or ``"at"``: what a selected metric measures.

        From its label (``COGNITIVE LOAD - ...``, ``STRESS - ...``,
        ``ATTENTION - ...``), else from its position (the validation lists
        them as CL, CS, AT); None for a fourth metric.
        """
        label = str(self.metric_labels.get(metric, "")).upper()
        if "LOAD" in label:
            return "cl"
        if "STRESS" in label:
            return "cs"
        if "ATTENTION" in label or "ENGAGEMENT" in label:
            return "at"
        idx = list(self.selected_metrics).index(metric) if metric in self.selected_metrics else -1
        return {0: "cl", 1: "cs", 2: "at"}.get(idx)

    #: Name of each meaning in the export legend (the exported plots are in Italian).
    ROLE_NAMES = {"cl": "Carico cognitivo", "cs": "Stress", "at": "Attenzione"}

    #: Texts of the plots translated in the exported plots (whole text).
    ITALIAN = {
        "Threshold level": "Livello di soglia",
        "Time (MM:SS)": "Tempo (MM:SS)",
        "Variation (%)": "Variazione (%)",
        "Low": "Basso", "Medium": "Medio", "Normal": "Normale", "Moderate": "Moderato", "High": "Alto",
        "NextMind calibration trial": "Trial di calibrazione NextMind",
        "NextMind trial": "Trial NextMind",
        "Max confidence": "Confidence massima",
        "Reference window": "Finestra di riferimento",
        "Baseline (one per metric)": "Baseline (una per metrica)",
    }
    #: Words translated inside a text (the status of the Vise actions).
    ITALIAN_WORDS = {"(Success)": "(successo)", "(Timeout)": "(timeout)", "(Aborted)": "(interrotta)"}

    def _level_labels(self, n_levels):
        """Tick labels of the threshold levels, in Italian in the exported plots.

        Translated here and not by ``_translate``: matplotlib writes the fixed
        tick labels again at every draw.
        """
        labels = self.THRESHOLD_LABELS[n_levels]
        return [self.ITALIAN.get(lbl, lbl) for lbl in labels] if self.export_labels else list(labels)

    def _translate(self, fig, texts=None):
        """Write the texts of ``fig`` (or only ``texts``) in Italian (export plots only)."""
        from matplotlib.text import Text
        for text in (texts if texts is not None else fig.findobj(Text)):
            old = text.get_text()
            new = self.ITALIAN.get(old, old)
            for en, it in self.ITALIAN_WORDS.items():
                new = new.replace(en, it)
            if new != old:
                text.set_text(new)

    def role_label(self, metric):
        """Legend name of a metric by meaning and biomarker, e.g. ``Cognitive Load (Task Load Index)``."""
        from .summary_plotter import SummaryPlotter
        name = self.ROLE_NAMES.get(self._metric_role(metric), self._short_metric_label(metric).title())
        return SummaryPlotter._get_cognitive_metric_label(name, metric)

    @staticmethod
    def short_task_name(task_name, task_data=None):
        """Plain task name for the export titles: SART, Stroop, Aritmetica, Calibrazione n, Vise n."""
        name = str(task_name).lower()
        for key, label in (("sart", "SART"), ("stroop", "Stroop"), ("arithmetic", "Aritmetica"),
                           ("baseline", "Baseline")):
            if key in name:
                return label
        m = re.search(r"_(\d+)$", name)
        n = f" {m.group(1)}" if m else ""
        if "calibration" in name or "calibrazione" in name:
            return f"Calibrazione{n}"
        if "vise" in name:
            return f"Vise{n}"
        return MetricPlotter._task_label(task_name, task_data)

    def set_role_colors(self, cl, cs, at):
        """Color of every curve by meaning: cognitive load, stress, attention.

        Sets the color of each selected metric (by :meth:`_metric_role`) and of
        the PM / inference curves with the same meaning; the other metrics keep
        their palette color.
        """
        self.LOAD_COLOR, self.STRESS_COLOR, self.ATTENTION_COLOR = cl, cs, at
        by_role = {"cl": cl, "cs": cs, "at": at}
        for i, metric in enumerate(self.selected_metrics):
            self.metric_colors[metric] = by_role.get(self._metric_role(metric), self.PALETTE[i % len(self.PALETTE)])

    def role_colors(self):
        """``{"cl", "cs", "at": color}`` in use."""
        return {"cl": self.LOAD_COLOR, "cs": self.STRESS_COLOR, "at": self.ATTENTION_COLOR}

    #: Legend labels of the PM / inference curves (curve column of the legend).
    CURVE_LABELS = {"Cognitive Stress", "Attention", "MSD (Stress)", "STEW (Workload)"}
    #: Legend labels of the reference lines (their own legend column).
    REFERENCE_LABELS = {"Baseline", "Baseline (one per metric)", "Reference window"}

    def _legend_columns(self, handles, labels, by_rows=True):
        """Legend entries grouped by kind of data: one row per kind (or one column).

        Kinds, in order: the curves (metrics, T7 / T8, PM and inferences), the
        reference lines (baseline median, reference window), the task events
        (trials, max confidence, actions, task bands). Duplicates and hidden
        labels are dropped; the shorter groups are padded with invisible
        entries, and the entries are given column by column, since that is
        how the legend fills its grid. With ``by_rows`` False each kind gets a
        column instead (``_layout`` uses it when the rows are too wide).

        Returns:
            tuple: ``(handles, labels, number of columns)``.
        """
        from matplotlib.patches import Rectangle
        groups = {"curves": [], "reference": [], "events": []}
        curves = self.CURVE_LABELS | getattr(self, "_curve_labels", set())
        seen = set()
        for handle, label in zip(handles, labels):
            if not label or label.startswith("_") or label in seen:
                continue
            seen.add(label)
            kind = "curves" if label in curves else "reference" if label in self.REFERENCE_LABELS else "events"
            groups[kind].append((handle, label))
        kinds = [g for g in groups.values() if g]
        if not kinds:
            return [], [], 1
        size = max(len(g) for g in kinds)
        kinds = [g + [(Rectangle((0, 0), 0, 0, visible=False), "")] * (size - len(g)) for g in kinds]
        if by_rows:
            # Column by column: entry c of every row, then entry c + 1 ...
            grid = [kinds[r][c] for c in range(size) for r in range(len(kinds))]
            ncol = size
        else:
            grid = [entry for g in kinds for entry in g]
            ncol = len(kinds)
        return [h for h, _ in grid], [lbl for _, lbl in grid], ncol

    #: Keyword arguments of every legend of the plots.
    LEGEND_KW = {"fontsize": "small", "framealpha": 0.9}

    def _make_legend(self, owner, handles, labels, by_rows=True, expand=False, fontsize=None):
        """Legend of an axes (above its plot area) or of a figure, grouped by kind of data.

        The entries are kept on the legend (``source_entries``), so that
        ``_layout`` can lay it out again by columns when the rows are wider
        than the plot. With ``expand`` an axes legend spans the whole width of
        the plot (export style of the single plots). ``fontsize`` replaces the
        "small" text, so the handles and the spacing grow with it.
        """
        grouped_h, grouped_l, ncol = self._legend_columns(handles, labels, by_rows)
        if not grouped_h:
            return None
        kw = dict(self.LEGEND_KW, fontsize=fontsize) if fontsize else self.LEGEND_KW
        if hasattr(owner, "legends"):  # a figure
            legend = owner.legend(grouped_h, grouped_l, loc="upper center", ncol=ncol, frameon=True, **kw)
        elif expand:
            legend = owner.legend(grouped_h, grouped_l, loc="lower left", bbox_to_anchor=(0.0, 1.0, 1.0, 0.0),
                                  mode="expand", ncol=ncol, borderaxespad=1.0, **kw)
            legend.set_gid(MetricPlotter.ABOVE_AXES_GID)
        else:
            legend = owner.legend(grouped_h, grouped_l, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                                  ncol=ncol, borderaxespad=0.3, **kw)
            legend.set_gid(MetricPlotter.ABOVE_AXES_GID)
        legend.source_entries = (list(handles), list(labels), by_rows)
        return legend

    def _fit_legends(self, fig, renderer):
        """Rebuild the legends at their final text size, by columns (one per kind of data) if the rows are too wide.

        In the export plots the legend of a single plot then spans the whole
        width of the plot (thesis style).
        """
        export = bool(getattr(self, "export_labels", False))
        candidates = [(ax, ax.get_legend(), ax.get_window_extent(renderer).width) for ax in fig.axes]
        candidates += [(fig, leg, fig.bbox.width * 0.98) for leg in list(fig.legends)]
        for owner, legend, room in candidates:
            source = getattr(legend, "source_entries", None) if legend is not None else None
            if source is None:
                continue
            is_axes = not hasattr(owner, "legends")
            expand = export and is_axes
            fontsize = max((t.get_fontsize() for t in legend.get_texts() if t.get_text()), default=None)
            by_rows = source[2]
            if by_rows:
                # An expanded legend packs its columns closer: a little more room
                by_rows = legend.get_window_extent(renderer).width <= room * (1.08 if expand else 1.0)
            # Rebuilt anyway at the final text size, so the handles and the
            # spacing grow with the text
            legend.remove()
            new = self._make_legend(owner, source[0], source[1], by_rows=by_rows, expand=expand,
                                    fontsize=fontsize)
            if new is None:
                continue
            if export:
                self._translate(fig, new.get_texts())

    def _figure_legend(self, fig, handles, labels):
        """One legend for a figure of several plots, one row per kind of data (placed by ``_layout``)."""
        self._make_legend(fig, handles, labels)

    #: gid of the legends drawn above their plot area (see ``_refresh_legend``).
    ABOVE_AXES_GID = "legend_above_axes"

    #: gid of the max confidence table, placed by ``_layout``.
    CALIBRATION_BOX_GID = "calibration_box"

    def _layout(self, fig, rect=None):
        """Scale every text of ``fig`` by ``font_scale``, then lay the figure out.

        Called once per figure, after it is drawn and before it is shown or
        saved, so a larger text is also larger in the PDF. The sizes are
        measured after the scaling, so nothing overlaps at any text size:

        - the figure title (``suptitle``) goes at the top, the figure legends
          (one row above the subplots) right under it, the subplots below;
        - the max confidence table goes below the subplots, centered, its
          calibrations side by side, so the subplots keep the whole width.

        Then ``tight_layout`` fits the subplots in the space left (``rect``,
        as for ``tight_layout``, can only shrink it).
        """
        scale = float(getattr(self, "font_scale", 1.0) or 1.0)
        if abs(scale - 1.0) > 1e-6:
            from matplotlib.text import Text
            tick_labels = set()
            for ax in fig.axes:
                for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                    ticks = axis.get_major_ticks()
                    size = ticks[0].label1.get_fontsize() if ticks else plt.rcParams["font.size"]
                    ax.tick_params(axis=name, which="both", labelsize=size * scale)
                    tick_labels.update(id(t) for t in axis.get_ticklabels(which="both"))
            for text in fig.findobj(Text):
                if id(text) not in tick_labels and text.get_text():
                    text.set_fontsize(text.get_fontsize() * scale)

        if getattr(self, "export_labels", False):
            self._translate(fig)

        left, bottom, right, top = rect if rect is not None else (0.0, 0.0, 1.0, 1.0)
        try:
            renderer = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()
            box = next((t for t in fig.texts if t.get_gid() == self.CALIBRATION_BOX_GID), None)
            if box is not None:
                # The table goes below the plots: the figure grows by its height,
                # so the plots keep their size
                pad_px = box.get_fontsize() * self.BOX_PAD * fig.dpi / 72.0
                box_px = box.get_window_extent(renderer).height + 2 * pad_px + 24.0
                fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() + box_px / fig.dpi)
            width, height = fig.bbox.width, fig.bbox.height
            self._fit_legends(fig, renderer)
            # A legend above the plot area (_refresh_legend): the axes title goes above it
            for ax in fig.axes:
                legend = ax.get_legend()
                if legend is not None and legend.get_gid() == self.ABOVE_AXES_GID:
                    legend_pt = legend.get_window_extent(renderer).height * 72.0 / fig.dpi
                    ax._set_title_offset_trans(legend_pt + 8.0)
            gap = 6.0 / height  # 6 pixels
            y = 1.0 - gap
            title = fig._suptitle
            if title is not None and title.get_text():
                title.set_y(y)
                title.set_verticalalignment("top")
                y -= title.get_window_extent(renderer).height / height + gap
            for legend in fig.legends:
                legend.set_loc("upper center")
                legend.set_bbox_to_anchor((0.5, y), transform=fig.transFigure)
                y -= legend.get_window_extent(renderer).height / height + gap
            if (title is not None and title.get_text()) or fig.legends:
                top = min(top, y)
            if box is not None:
                # Below the plots, centered: the plots keep the whole width
                box.set_position((0.5, gap + pad_px / height))
                box.set_horizontalalignment("center")
                box.set_verticalalignment("bottom")
                box_h = (box.get_window_extent(renderer).height + 2 * pad_px) / height
                bottom = max(bottom, box_h + 3 * gap)
        except Exception as e:
            debug(f"figure title, legend and table not measured, default layout: {e}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.tight_layout(rect=(left, bottom, right, top))
        box = next((t for t in fig.texts if t.get_gid() == self.CALIBRATION_BOX_GID), None)
        if box is not None:
            try:
                self._frame_calibration_box(fig, box)
            except Exception as e:
                debug(f"max confidence table not framed: {e}")

    #: Padding of the max confidence table, in units of its text size.
    BOX_PAD = 1.0

    def _frame_calibration_box(self, fig, box):
        """Frame the max confidence table across the whole width of the plots, the text centered."""
        from matplotlib.patches import FancyBboxPatch
        plots = [ax.get_position() for ax in fig.axes if ax.get_visible()]
        if not plots:
            return
        x0, x1 = min(b.x0 for b in plots), max(b.x1 for b in plots)
        box.set_x((x0 + x1) / 2)
        renderer = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()
        ext = box.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        pad_y = box.get_fontsize() * self.BOX_PAD / 72.0 / fig.get_figheight()
        x0, x1 = min(x0, ext.x0), max(x1, ext.x1)
        round_r = box.get_fontsize() * 0.4 / 72.0 / fig.get_figheight()
        fig.patches.append(FancyBboxPatch(
            (x0, ext.y0 - pad_y), x1 - x0, ext.height + 2 * pad_y, transform=fig.transFigure, figure=fig,
            boxstyle=f"round,pad=0,rounding_size={round_r}", facecolor="#F4F6F7", edgecolor="#AAB7B8",
            zorder=box.get_zorder() - 0.1, mutation_aspect=fig.get_figwidth() / fig.get_figheight()))

    def _save_figure(self, fig, filename):
        """Remember the PDF path of ``fig``, writing the file if ``auto_save`` is set."""
        fig.pdf_path = os.path.join(self.save_dir, filename)
        if self.auto_save:
            fig.savefig(fig.pdf_path, bbox_inches="tight")

    @staticmethod
    def save_shown_figure(frame):
        """Save as PDF the figure embedded in ``frame``; return its path, or None if there is none."""
        fig = getattr(frame, "figure", None)
        path = getattr(fig, "pdf_path", None)
        if path is None:
            return None
        fig.savefig(path, bbox_inches="tight")
        return path

    def plot_single_metric(self, task_name, task_data, metric, parent_frame=None):
        """Plot one metric (average channel plus T7/T8) for one task and save it as PDF.

        Behavioral trials are shaded in the background; the curves are drawn
        whole, also where the EEG quality is low.
        """
        fig, ax = plt.subplots(figsize=self.single_figsize)
        payload = task_data["metrics"].get(metric)
        if payload is None:
            self._empty_axis(ax, metric)
        else:
            df = payload["df"]
            x, t_global_start = self._time_axis(df)
            self._plot_metric_components(
                ax, x, payload, metric,
            )
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            if self._is_baseline(task_name) and t_global_start is not None:
                self._plot_baseline_reference_window(ax, df, x)
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            base_color = self.metric_colors[metric]
            main_color = self._darken(base_color, 0.65)
            metric_formatted = self.metric_labels.get(metric, metric).upper()
            task_formatted = self._task_label(task_name, task_data).upper()
            if not self.export_labels:  # the exported plots have no title (thesis style)
                ax.set_title(f"{task_formatted} - {metric_formatted}", loc="left", color=main_color,
                             fontweight="bold")

        right = self._calibration_box(fig, [(self._task_label(task_name, task_data), task_data)
                                            for _ in [0] if self._is_calibration(task_name)])
        self._layout(fig, rect=(0, 0, right, 1))
        filename = f"{self._safe_name(task_name)}_{self._safe_name(metric)}.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_single_task_metrics_stacked(self, task_name, task_data, parent_frame=None):
        """Plot the selected metrics (with T7/T8 components) stacked vertically sharing the time axis."""
        n_metrics = len(self.selected_metrics)
        fig, axes = plt.subplots(n_metrics, 1, figsize=(self.single_figsize[0], 4.3 * n_metrics),
                                 sharex=True, squeeze=False)
        axes_flat = axes.ravel()
        t_global_start = None

        for idx, metric in enumerate(self.selected_metrics):
            ax = axes_flat[idx]
            payload = task_data["metrics"].get(metric)
            if payload is None:
                self._empty_axis(ax, metric)
            else:
                df = payload["df"]
                x, t_start = self._time_axis(df)
                if t_global_start is None:
                    t_global_start = t_start
                self._plot_metric_components(ax, x, payload, metric)
                if self._is_baseline(task_name) and t_global_start is not None:
                    self._plot_baseline_reference_window(ax, df, x)

            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            self._format_axis(ax, show_x_label=(idx == n_metrics - 1))
            self._refresh_legend(ax)
            if not self.export_labels:
                base_color = self.metric_colors[metric]
                main_color = self._darken(base_color, 0.65)
                metric_formatted = self.metric_labels.get(metric, metric).upper()
                ax.set_title(metric_formatted, loc="left", color=main_color, fontweight="bold")

        right = self._calibration_box(fig, [(self._task_label(task_name, task_data), task_data)
                                            for _ in [0] if self._is_calibration(task_name)])
        self._layout(fig, rect=(0, 0, right, 1))
        filename = f"{self._safe_name(task_name)}_metrics_stacked.pdf"
        self._save_figure(fig, filename)
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_multi_trial_metric(self, group_name, trial_tuples, metric, parent_frame=None):
        """Plot one metric for several trials of the same task, one subplot per trial.

        Args:
            group_name: name of the task group, used in title and file name.
            trial_tuples: list of ``(task_name, task_data, label_prefix)``.
            parent_frame: Tk frame to embed the figure in, or None for a window.
        """
        n_trials = len(trial_tuples)
        if n_trials <= 3:
            nrows = 1
            ncols = max(n_trials, 1)
            figsize = (max(5.5 * ncols, 12), 6.5)
        else:
            import math
            nrows = 2
            ncols = math.ceil(n_trials / 2)
            figsize = (max(5.0 * ncols, 12), 9.0)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, squeeze=False)
        axes_flat = axes.ravel()

        base_color = self.metric_colors[metric]
        main_color = self._darken(base_color, 0.65)
        metric_formatted = self.metric_labels.get(metric, metric).upper()

        legend_handles = []
        legend_labels = []

        for idx, (_t_name, t_data, prefix) in enumerate(trial_tuples):
            ax = axes_flat[idx]
            sub_label = f"{prefix}{idx + 1}" if prefix else f"Trial {idx + 1}"
            payload = t_data["metrics"].get(metric)
            if payload is None:
                self._empty_axis(ax, metric)
            else:
                df = payload["df"]
                x, t_global_start = self._time_axis(df)
                self._plot_metric_components(
                    ax, x, payload, metric,
                )
                self._plot_test_results(ax, t_data.get("df_test_res"), t_global_start)
                self._format_axis(ax, show_x_label=True)
                ax.set_title(sub_label, loc="center", fontsize=11, fontweight="bold")

                if not legend_handles:
                    h, l = ax.get_legend_handles_labels()
                    if h:
                        legend_handles = h
                        legend_labels = l

            leg = ax.get_legend()
            if leg is not None:
                leg.remove()

        for extra_ax in axes_flat[n_trials:]:
            extra_ax.set_visible(False)

        fig.suptitle(f"{group_name} - {metric_formatted}", fontsize=14, fontweight="bold", color=main_color, y=0.98)
        if legend_handles:
            self._figure_legend(fig, legend_handles, legend_labels)

        right = self._calibration_box(fig, self._calibration_trials(trial_tuples))
        self._layout(fig, rect=(0, 0.02, right, 0.94))
        filename = f"{self._safe_name(group_name)}_{self._safe_name(metric)}.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_unified_nextmind_metric(self, group_name, trial_tuples, metric, parent_frame=None, records_base=None):
        """Plot a metric over the NextMind tasks (calibration + Vise) as one continuous curve."""
        fig, ax = plt.subplots(figsize=(16, 5))

        unified_payload = self._unified_payload(trial_tuples, metric)
        if unified_payload is None:
            self._empty_axis(ax, metric)
        else:
            combined_df = unified_payload["df"]
            x, t_global_start = self._time_axis(combined_df)
            self._plot_metric_components(
                ax, x, unified_payload, metric,
            )
            rec_base = records_base or self.records_base
            self._plot_nextmind_marker_intervals(ax, t_global_start, records_base=rec_base)
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)

            base_color = self.metric_colors[metric]
            main_color = self._darken(base_color, 0.65)
            metric_formatted = self.metric_labels.get(metric, metric).upper()
            ax.set_title(f"{group_name.upper()} - {metric_formatted}", loc="left", color=main_color, fontweight="bold")

        right = self._calibration_box(fig, self._calibration_trials(trial_tuples))
        self._layout(fig, rect=(0, 0, right, 1))
        filename = f"{self._safe_name(group_name)}_{self._safe_name(metric)}_unified.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    @staticmethod
    def _unified_payload(trial_tuples, metric):
        """One payload of ``metric`` over all the trials, sorted by time; None if no trial has the metric."""
        dfs, col_map = [], None
        for _, t_data, _ in trial_tuples:
            payload = t_data.get("metrics", {}).get(metric)
            if payload is not None:
                dfs.append(payload["df"])
                if col_map is None:
                    col_map = payload.get("columns")
        if not dfs or col_map is None:
            return None
        combined_df = pd.concat(dfs, ignore_index=True)
        if "start_timestamp" in combined_df.columns:
            combined_df = (combined_df.drop_duplicates(subset=["start_timestamp"])
                           .sort_values("start_timestamp").reset_index(drop=True))
        return {"df": combined_df, "columns": col_map}

    # ------------------------------------------------------------------
    # All the selected metrics in one plot
    # ------------------------------------------------------------------
    def combined_title(self):
        """Title part of the combined plot: the short labels of the selected metrics."""
        return " + ".join(self._short_metric_label(m).upper() for m in self.selected_metrics)

    def _short_metric_label(self, metric):
        """Label of a metric without the metric code (``Cognitive Load - ratio.tli.avg`` -> ``Cognitive Load``)."""
        return str(self.metric_labels.get(metric, metric)).split(" - ")[0]

    def _plot_combined_components(self, ax, payloads):
        """Draw the main channel of every metric of ``payloads`` on one axis, T7/T8 left out.

        Each metric has its own ``N_THRESH`` thresholds (evenly spaced, see
        ``_compute_thresholds``), so every curve is moved linearly onto a
        common scale where its thresholds fall on the levels 0, 1, ...,
        ``N_THRESH - 1``: the k-th threshold of every metric is the same Y
        value, labeled as in the single-metric plots. ``cst.Y_PLOT_RANGE``
        acts as there: ``threshold`` clips to the first and last level,
        ``discrete`` also snaps to the nearest level, ``continue`` keeps the
        whole curve. The baseline (variation 0) of every metric falls at a
        different level, drawn as a dashed line of the metric color. A metric
        without thresholds (too few values) is left out.

        Args:
            ax: the axes to draw on.
            payloads: ``{metric: payload or None}``.

        Returns:
            tuple: ``(drawn, t_global_start, first payload drawn)``.
        """
        mode = getattr(cst, "Y_PLOT_RANGE", "continue")
        clip_enabled = getattr(self, "clip_plotted_data", getattr(cst, "BASELINE_PLOT_CLIP", False))
        n_levels = int(cst.N_THRESH)
        levels = np.arange(n_levels, dtype=float)
        bounded = mode in {"threshold", "discrete"}

        t_global_start, first_payload, all_y = None, None, []
        for metric, payload in payloads.items():
            if payload is None:
                continue
            thresholds = self._metric_thresholds(metric, clip_enabled)
            _base, primary, _secondaries = get_metric_components(metric)
            column = payload["columns"].get(primary)
            if thresholds is None or column is None:
                debug(f"{metric}: no thresholds or no '{primary}' channel, left out of the combined plot")
                continue
            x, t_start = self._time_axis(payload["df"])
            if first_payload is None:
                t_global_start, first_payload = t_start, payload

            y = pd.to_numeric(payload["df"][column], errors="coerce").to_numpy(dtype=float)
            if clip_enabled:
                y = np.maximum(y, 0.0)
            scale = (n_levels - 1) / float(thresholds[-1] - thresholds[0])
            y = (y - float(thresholds[0])) * scale
            if bounded:
                y = np.clip(y, levels[0], levels[-1])
                if mode == "discrete":
                    y = self._snap_to_thresholds(y, levels)
            all_y.extend(y[np.isfinite(y)])

            color = self.metric_colors[metric]
            kwargs = {"color": color, "alpha": 1.0, "linewidth": 2.0, "linestyle": "-",
                      "label": self.role_label(metric) if self.export_labels else self._short_metric_label(metric),
                      "zorder": 4}
            self._curve_labels.add(kwargs["label"])
            x_arr = np.asarray(x, dtype=float)
            if mode == "discrete":
                x_plot, y_plot = _extend_step(x_arr, y)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                plot_smooth_line(ax, x_arr, y, **kwargs)
            if getattr(self, "show_baseline", True):
                ax.axhline((0.0 - float(thresholds[0])) * scale, color=color, linestyle="--",
                           linewidth=0.6, alpha=0.45, zorder=2, label="_nolegend_")

        if first_payload is None:
            return False, None, None

        if getattr(self, "show_baseline", True):
            ax.plot([], [], color="#4D4D4D", linestyle="--", linewidth=0.6, alpha=0.6,
                    label="Baseline (one per metric)")
        for value in levels:
            ax.axhline(value, color="gray", linestyle=":", linewidth=0.6, alpha=0.5, zorder=1)
        ax.set_yticks(levels)
        ax.set_yticklabels(self._level_labels(n_levels))
        ax.set_ylabel("Threshold level")
        lo, hi = levels[0], levels[-1]
        if not bounded and all_y:
            lo, hi = min(lo, float(np.min(all_y))), max(hi, float(np.max(all_y)))
        pad = (hi - lo) * 0.08
        ax.set_ylim(lo - pad, hi + pad)
        return True, t_global_start, first_payload

    def plot_single_combined(self, task_name, task_data, parent_frame=None):
        """Plot every selected metric of one task in one axis (see ``_plot_combined_components``)."""
        fig, ax = plt.subplots(figsize=self.single_figsize)
        payloads = {m: task_data["metrics"].get(m) for m in self.selected_metrics}
        drawn, t_global_start, first = self._plot_combined_components(ax, payloads)
        if not drawn:
            self._empty_axis(ax, "metrics")
        else:
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            if self._is_baseline(task_name) and t_global_start is not None:
                self._plot_baseline_reference_window(ax, first["df"], self._time_axis(first["df"])[0])
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            task_formatted = self._task_label(task_name, task_data).upper()
            if not self.export_labels:  # the exported plots have no title (thesis style)
                ax.set_title(f"{task_formatted} - {self.combined_title()}", loc="left", fontweight="bold")

        right = self._calibration_box(fig, [(self._task_label(task_name, task_data), task_data)
                                            for _ in [0] if self._is_calibration(task_name)])
        self._layout(fig, rect=(0, 0, right, 1))
        self._save_figure(fig, f"{self._safe_name(task_name)}_combined.pdf")
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_multi_trial_combined(self, group_name, trial_tuples, parent_frame=None, vertical=False):
        """Every selected metric in one axis, one subplot per trial."""
        import math
        n_trials = len(trial_tuples)
        if vertical:
            nrows, ncols = max(n_trials, 1), 1
            figsize = (16.0, 4.8 * nrows)
        elif n_trials <= 3:
            nrows, ncols = 1, max(n_trials, 1)
            figsize = (max(5.5 * ncols, 12), 6.5)
        else:
            nrows, ncols = 2, math.ceil(n_trials / 2)
            figsize = (max(5.0 * ncols, 12), 9.0)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, squeeze=False)
        axes_flat = axes.ravel()

        legend_handles, legend_labels = [], []
        for idx, (_t_name, t_data, prefix) in enumerate(trial_tuples):
            ax = axes_flat[idx]
            payloads = {m: t_data["metrics"].get(m) for m in self.selected_metrics}
            drawn, t_global_start, _ = self._plot_combined_components(ax, payloads)
            if not drawn:
                self._empty_axis(ax, "metrics")
            else:
                self._plot_test_results(ax, t_data.get("df_test_res"), t_global_start)
                self._format_axis(ax, show_x_label=True)
                ax.set_title(f"{prefix}{idx + 1}" if prefix else f"Trial {idx + 1}",
                             loc="center", fontsize=11, fontweight="bold")
                if not legend_handles:
                    legend_handles, legend_labels = ax.get_legend_handles_labels()
            leg = ax.get_legend()
            if leg is not None:
                leg.remove()
        for extra_ax in axes_flat[n_trials:]:
            extra_ax.set_visible(False)

        if not self.export_labels:  # the exported plots have no title (thesis style)
            fig.suptitle(f"{group_name} - {self.combined_title()}", fontsize=14, fontweight="bold", y=0.98)
        if legend_handles:
            self._figure_legend(fig, legend_handles, legend_labels)
        right = self._calibration_box(fig, self._calibration_trials(trial_tuples))
        self._layout(fig, rect=(0, 0.02, right, 0.94))
        suffix = "_vertical" if vertical else ""
        self._save_figure(fig, f"{self._safe_name(group_name)}_combined{suffix}.pdf")
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_unified_nextmind_combined(self, group_name, trial_tuples, parent_frame=None, records_base=None):
        """Every selected metric over the NextMind tasks (calibration + Vise) as continuous curves."""
        fig, ax = plt.subplots(figsize=(16, 5))
        payloads = {m: self._unified_payload(trial_tuples, m) for m in self.selected_metrics}
        drawn, t_global_start, _ = self._plot_combined_components(ax, payloads)
        if not drawn:
            self._empty_axis(ax, "metrics")
        else:
            self._plot_nextmind_marker_intervals(ax, t_global_start, records_base=records_base or self.records_base)
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            ax.set_title(f"{group_name.upper()} - {self.combined_title()}", loc="left", fontweight="bold")

        right = self._calibration_box(fig, self._calibration_trials(trial_tuples))
        self._layout(fig, rect=(0, 0, right, 1))
        self._save_figure(fig, f"{self._safe_name(group_name)}_combined_unified.pdf")
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    # ------------------------------------------------------------------
    # Max and mean of every calibration, next to the plot
    # ------------------------------------------------------------------
    @staticmethod
    def _is_calibration(task_name):
        """True for a NextMind calibration task."""
        name = str(task_name).lower()
        return "calibration" in name or "calibrazione" in name

    def _calibration_trials(self, trial_tuples):
        """``(label, task data)`` of the calibrations among ``trial_tuples``, labeled as in the subplots."""
        multi = len(trial_tuples) > 1 or bool(trial_tuples and trial_tuples[0][2])
        out = []
        for idx, (t_name, t_data, prefix) in enumerate(trial_tuples):
            if not self._is_calibration(t_name):
                continue
            if prefix:
                # Numbered among the calibrations only, as C1, C2, ... in the subplots
                label = f"{prefix}{sum(1 for t in trial_tuples[:idx + 1] if t[2] == prefix)}"
            else:
                label = f"Trial {idx + 1}" if multi else self._task_label(t_name, t_data)
            out.append((label, t_data))
        return out

    @staticmethod
    def _trial_confidences(task_data):
        """Max confidence of every trial of a calibration, in trial order (empty if none)."""
        df = task_data.get("df_test_res")
        if df is None or df.empty or "maxConfidence" not in df.columns:
            return np.array([], dtype=float)
        if "onsetTime" in df.columns:
            df = df.assign(_t=pd.to_numeric(df["onsetTime"], errors="coerce")).sort_values("_t")
        return pd.to_numeric(df["maxConfidence"], errors="coerce").to_numpy(dtype=float)

    def _calibration_box(self, fig, trials):
        """Write, on the right of ``fig``, the max confidence of every trial of every calibration.

        One block per calibration session: the max confidence reached in each
        trial (T1, T2, ... as numbered on the shaded trials of the plot) and
        their mean over the session.

        Args:
            fig: the figure.
            trials: ``(label, task data)`` of the calibrations; nothing is
                written if empty or without results.

        Returns:
            float: the right edge to pass to ``tight_layout`` (1.0 without box).
        """
        if not getattr(self, "show_calibration_box", True):
            return 1.0
        blocks = [(label, self._trial_confidences(t_data)) for label, t_data in trials]
        blocks = [(label, conf) for label, conf in blocks if conf.size]
        if not blocks:
            return 1.0
        columns = []
        for label, conf in blocks:
            cells = [f"T{i + 1:<2} {c:4.2f}" if np.isfinite(c) else f"T{i + 1:<2}  n.d." for i, c in enumerate(conf)]
            mean = np.nanmean(conf) if np.isfinite(conf).any() else np.nan
            columns.append([str(label)]
                           + ["   ".join(cells[i:i + 3]) for i in range(0, len(cells), 3)]
                           + [f"media sessione {mean:4.2f}" if np.isfinite(mean) else "media sessione n.d."])
        # The calibrations side by side, one column each
        widths = [max(len(line) for line in col) for col in columns]
        rows = max(len(col) for col in columns)
        lines = ["CONFIDENCE MASSIMA PER TRIAL", ""]
        for r in range(rows):
            lines.append("      ".join((col[r] if r < len(col) else "").ljust(w) for col, w in zip(columns, widths)))
        # Placed below the plots by _layout, once its size is known
        fig.text(0.5, 0.0, "\n".join(lines).rstrip(), ha="center", va="bottom", fontsize=8.5,
                 family="monospace", multialignment="left", gid=self.CALIBRATION_BOX_GID)
        # The frame, as wide as the plots, is drawn by _layout (_frame_calibration_box)
        return 1.0  # the room below is made by _layout

    def _baseline_offsets(self):
        """Seconds discarded at the start and at the end of the baseline.

        Read from the ``analysis_settings.json`` saved with the results, so
        the plot shows the window that was really used even if ``cst`` has
        changed since; without that file the current ``cst`` values are used.
        """
        saved = {}
        if self.results_base:
            settings_path = os.path.join(self.results_base, "analysis_settings.json")
            if os.path.isfile(settings_path):
                import json
                try:
                    with open(settings_path, encoding="utf-8") as f:
                        saved = json.load(f).get("constants", {})
                except (OSError, ValueError) as e:
                    warning(f"could not read {settings_path}: {e}")
        return tuple(
            float(saved.get(name, getattr(cst, name)))
            for name in ("BASELINE_START_OFFSET", "BASELINE_END_OFFSET")
        )

    def _plot_baseline_reference_window(self, ax, df, x):
        """Mark with two vertical lines the part of the baseline used as reference.

        The whole baseline stays visible: the lines bound the window left
        after discarding ``BASELINE_START_OFFSET`` and ``BASELINE_END_OFFSET``,
        the only part that feeds the baseline statistics. ``x`` must be in
        seconds from the recording start. Returns the two X positions, or
        None if nothing was drawn.
        """
        if not {"tmin", "tmax"}.issubset(df.columns):
            return None
        start_offset, end_offset = self._baseline_offsets()
        if start_offset <= 0 and end_offset <= 0:
            return None

        # tmin/tmax are relative to the baseline start, x to the recording start.
        x = np.asarray(x, dtype=float)
        tmin = pd.to_numeric(df["tmin"], errors="coerce").to_numpy(dtype=float)
        tmax = pd.to_numeric(df["tmax"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(tmin)
        if not valid.any() or not np.isfinite(tmax).any():
            return None
        first = int(np.flatnonzero(valid)[0])
        baseline_start = x[first] - tmin[first]
        baseline_end = baseline_start + float(np.nanmax(tmax))

        ref_start = baseline_start + start_offset
        ref_end = baseline_end - end_offset
        if ref_end <= ref_start:
            return None
        for position, label in ((ref_start, "Reference window"), (ref_end, "_nolegend_")):
            ax.axvline(position, color="black", linestyle="-.", linewidth=1.0, alpha=0.7, zorder=3, label=label)
        return ref_start, ref_end

    @staticmethod
    def _plot_nextmind_marker_intervals(ax, t_global_start, records_base=None):
        """Shade the calibration (gray) and Vise Challenge (gold) marker intervals."""
        if not records_base:
            return
        marker_files = sorted(Path(records_base).glob("*_intervalMarker.csv"))
        if not marker_files:
            return
        try:
            markers = pd.read_csv(marker_files[0])
        except Exception as e:
            warning(f"could not read the marker file {marker_files[0]}, "
                    f"the task bands are not drawn: {e}")
            return

        has_cal_label = False
        has_vise_label = False

        for _, row in markers.iterrows():
            m_type = str(row.get("type", "")).lower()
            ts = pd.to_numeric(row.get("timestamp"), errors="coerce")
            dur = pd.to_numeric(row.get("duration"), errors="coerce")
            if not np.isfinite(ts) or not np.isfinite(dur):
                continue

            start = float(ts)
            end = start + float(dur)
            if t_global_start is not None:
                start -= t_global_start
                end -= t_global_start

            if "calibration" in m_type or "calibrazione" in m_type:
                label = "Calibrazione" if not has_cal_label else "_nolegend_"
                ax.axvspan(start, end, color="#808080", alpha=0.15, zorder=0, label=label)
                has_cal_label = True
            elif "vise" in m_type:
                label = "Vise Challenge" if not has_vise_label else "_nolegend_"
                ax.axvspan(start, end, color="#F1C40F", alpha=0.15, zorder=0, label=label)
                has_vise_label = True

    def _get_pm_data(self):
        """Load (and cache) the raw Emotiv PM export of the subject, or None."""
        if self._pm_df_cache is not None:
            return self._pm_df_cache
        if not self.records_base:
            return None
        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(self.records_base)
        for folder in folders:
            candidates = sorted(list(Path(folder).glob("*.pm.bp.csv")) + list(Path(folder).glob("*pm.bp*.csv")))
            for cand in candidates:
                if cand.is_file():
                    try:
                        df = pd.read_csv(cand, skiprows=1)
                        if "Timestamp" in df.columns:
                            self._pm_df_cache = df
                            return df
                    except Exception as exc:
                        print(f"Could not load PM data from {cand}: {exc}")
        return None

    def _slice_pm_for_task(self, task_data: dict):
        """Return the Emotiv stress and attention series of a task.

        Looked up, in order, in the task metric frames, in the task
        ``3_stress``/``2_attention`` files and finally in the raw PM export.

        Returns:
            tuple: ``(stress, attention, t_global_start)``, where each series
            is an ``(x, y)`` pair or None.
        """
        ref_df = None
        for p in task_data.get("metrics", {}).values():
            if isinstance(p, dict) and "df" in p and isinstance(p["df"], pd.DataFrame):
                ref_df = p["df"]
                break

        t_global_start = None
        if ref_df is not None:
            _, t_global_start = self._time_axis(ref_df)

        suffix = "scaled" if getattr(self, "show_scaled", False) else "smoothed"
        col_stress = f"pm.stress.{suffix}"
        col_att = f"pm.attention.{suffix}"

        stress_res = None
        att_res = None

        # 1. Look for col_stress and col_att directly in the task metric frames
        for p in task_data.get("metrics", {}).values():
            if not (isinstance(p, dict) and "df" in p and isinstance(p["df"], pd.DataFrame)):
                continue
            df_cur = p["df"]
            if "start_timestamp" not in df_cur.columns:
                continue
            ts_vals = pd.to_numeric(df_cur["start_timestamp"], errors="coerce")
            t_min = float(ts_vals.dropna().min()) if ts_vals.notna().any() else 0.0
            x_time = (ts_vals.to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_vals.to_numpy(dtype=float) - t_min)

            if stress_res is None and col_stress in df_cur.columns:
                y_st = pd.to_numeric(df_cur[col_stress], errors="coerce").to_numpy(dtype=float)
                mask_st = np.isfinite(x_time) & np.isfinite(y_st)
                if mask_st.any():
                    stress_res = (x_time[mask_st], y_st[mask_st])

            if att_res is None and col_att in df_cur.columns:
                y_at = pd.to_numeric(df_cur[col_att], errors="coerce").to_numpy(dtype=float)
                mask_at = np.isfinite(x_time) & np.isfinite(y_at)
                if mask_at.any():
                    att_res = (x_time[mask_at], y_at[mask_at])

        # 2. If missing, look in the task folder (3_stress and 2_attention)
        task_dir = task_data.get("task_dir")
        if not task_dir:
            first_p = next(iter(task_data.get("metrics", {}).values()), None)
            if isinstance(first_p, dict) and "source" in first_p:
                task_dir = Path(first_p["source"]).parent.parent

        if task_dir and Path(task_dir).is_dir():
            task_path = Path(task_dir)
            if stress_res is None:
                str_files = [f for f in (task_path / "3_stress").glob("*.csv") if not f.stem.endswith("_norm") and "stats" not in f.stem.lower()]
                if str_files:
                    try:
                        df_st = pd.read_csv(str_files[0])
                        if col_stress in df_st.columns and "start_timestamp" in df_st.columns:
                            ts_vals = pd.to_numeric(df_st["start_timestamp"], errors="coerce")
                            t_min = float(ts_vals.dropna().min()) if ts_vals.notna().any() else 0.0
                            x_time = (ts_vals.to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_vals.to_numpy(dtype=float) - t_min)
                            y_st = pd.to_numeric(df_st[col_stress], errors="coerce").to_numpy(dtype=float)
                            mask = np.isfinite(x_time) & np.isfinite(y_st)
                            if mask.any():
                                stress_res = (x_time[mask], y_st[mask])
                    except Exception as e:
                        warning(f"could not read the Emotiv stress CSV: {e}")

            if att_res is None:
                att_files = [f for f in (task_path / "2_attention").glob("*.csv") if not f.stem.endswith("_norm") and "stats" not in f.stem.lower()]
                if att_files:
                    try:
                        df_at = pd.read_csv(att_files[0])
                        if col_att in df_at.columns and "start_timestamp" in df_at.columns:
                            ts_vals = pd.to_numeric(df_at["start_timestamp"], errors="coerce")
                            t_min = float(ts_vals.dropna().min()) if ts_vals.notna().any() else 0.0
                            x_time = (ts_vals.to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_vals.to_numpy(dtype=float) - t_min)
                            y_at = pd.to_numeric(df_at[col_att], errors="coerce").to_numpy(dtype=float)
                            mask = np.isfinite(x_time) & np.isfinite(y_at)
                            if mask.any():
                                att_res = (x_time[mask], y_at[mask])
                    except Exception as e:
                        warning(f"could not read the Emotiv attention CSV: {e}")

        if stress_res is not None or att_res is not None:
            return stress_res, att_res, t_global_start

        # 3. Fall back to the raw PM file
        pm_df = self._get_pm_data()
        if pm_df is None or pm_df.empty or ref_df is None or "start_timestamp" not in ref_df.columns:
            return None, None, t_global_start

        ts_vals = pd.to_numeric(ref_df["start_timestamp"], errors="coerce")
        t_min = float(ts_vals.min())
        if "tmax" in ref_df.columns and "tmin" in ref_df.columns:
            dur = pd.to_numeric(ref_df["tmax"], errors="coerce") - pd.to_numeric(ref_df["tmin"], errors="coerce")
            t_max = float((ts_vals + dur).max())
        else:
            t_max = float(ts_vals.max()) + 4.0

        mask = (pm_df["Timestamp"] >= t_min) & (pm_df["Timestamp"] <= t_max)
        sub = pm_df.loc[mask]
        if sub.empty:
            return None, None, t_global_start

        if "PM.CognitiveStress.Scaled" in sub.columns:
            sub_st = sub[["Timestamp", "PM.CognitiveStress.Scaled"]].dropna()
            x_st = (sub_st["Timestamp"].to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (sub_st["Timestamp"].to_numpy(dtype=float) - t_min)
            y_st = sub_st["PM.CognitiveStress.Scaled"].to_numpy(dtype=float)
            stress_res = (x_st, y_st)

        if "PM.Attention.Scaled" in sub.columns:
            sub_at = sub[["Timestamp", "PM.Attention.Scaled"]].dropna()
            x_at = (sub_at["Timestamp"].to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (sub_at["Timestamp"].to_numpy(dtype=float) - t_min)
            y_at = sub_at["PM.Attention.Scaled"].to_numpy(dtype=float)
            att_res = (x_at, y_at)

        return stress_res, att_res, t_global_start

    def _load_inference_series_for_task(self, task_name: str, task_data: dict, ds: str):
        """Return the TSception series (``ds`` = ``"stew"`` or ``"msd"``) of a task.

        Looked up in the task metric frames, then in the task metric folder,
        then in the FULL_RECORD ``_norm`` files restricted to the task time.

        Returns:
            tuple: ``(x, y, t_global_start)``; ``x`` and ``y`` are None if not found.
        """
        suffix = "scaled" if getattr(self, "show_scaled", False) else "smoothed"
        target_col = f"tsc.{ds}.{suffix}"
        subfolder = "1_cognitive_load" if ds == "stew" else "3_stress"

        ref_df = None
        for p in task_data.get("metrics", {}).values():
            if isinstance(p, dict) and "df" in p and isinstance(p["df"], pd.DataFrame):
                ref_df = p["df"]
                break

        t_global_start = None
        if ref_df is not None:
            _, t_global_start = self._time_axis(ref_df)

        # 1. Look directly in the task metric frames
        for p in task_data.get("metrics", {}).values():
            if not (isinstance(p, dict) and "df" in p and isinstance(p["df"], pd.DataFrame)):
                continue
            df_task = p["df"]
            if target_col in df_task.columns and "start_timestamp" in df_task.columns:
                ts_task = pd.to_numeric(df_task["start_timestamp"], errors="coerce")
                if ts_task.notna().any():
                    t_min = float(ts_task.dropna().min())
                    x_time = (ts_task.to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_task.to_numpy(dtype=float) - t_min)
                    y_series = pd.to_numeric(df_task[target_col], errors="coerce").to_numpy(dtype=float)
                    valid = np.isfinite(x_time) & np.isfinite(y_series)
                    if valid.any():
                        return x_time[valid], y_series[valid], t_global_start

        # 2. Look in the task folder (subfolder 1_cognitive_load or 3_stress)
        task_dir = task_data.get("task_dir")
        if not task_dir:
            first_p = next(iter(task_data.get("metrics", {}).values()), None)
            if isinstance(first_p, dict) and "source" in first_p:
                task_dir = Path(first_p["source"]).parent.parent

        if task_dir and Path(task_dir).is_dir():
            task_path = Path(task_dir)
            inf_files = [f for f in (task_path / subfolder).glob("*.csv") if not f.stem.endswith("_norm") and "stats" not in f.stem.lower()]
            if inf_files:
                try:
                    df_inf = pd.read_csv(inf_files[0])
                    if target_col in df_inf.columns and "start_timestamp" in df_inf.columns:
                        ts_task = pd.to_numeric(df_inf["start_timestamp"], errors="coerce")
                        if ts_task.notna().any():
                            t_min = float(ts_task.dropna().min())
                            x_time = (ts_task.to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_task.to_numpy(dtype=float) - t_min)
                            y_series = pd.to_numeric(df_inf[target_col], errors="coerce").to_numpy(dtype=float)
                            valid = np.isfinite(x_time) & np.isfinite(y_series)
                            if valid.any():
                                return x_time[valid], y_series[valid], t_global_start
                except Exception as e:
                    warning(f"could not read the inference CSV of the task: {e}")

        # 3. Check the _norm.csv files of FULL_RECORD
        df_norm = None
        if self.results_base:
            norm_candidates = sorted(list(Path(self.results_base).glob(f"FULL_RECORD*/{subfolder}/*_norm.csv")))
            if norm_candidates:
                try:
                    df_norm = pd.read_csv(norm_candidates[0])
                except Exception as e:
                    warning(f"could not read {norm_candidates[0]}, the normalized "
                            f"curve is not drawn: {e}")
                    df_norm = None

        if df_norm is not None and target_col in df_norm.columns and ref_df is not None and "start_timestamp" in ref_df.columns:
            ts_ref = pd.to_numeric(ref_df["start_timestamp"], errors="coerce")
            t_min = float(ts_ref.min())
            t_max = float(ts_ref.max())

            ts_norm = pd.to_numeric(df_norm["start_timestamp"], errors="coerce")
            mask = (ts_norm >= t_min - 1e-4) & (ts_norm <= t_max + 1e-4)
            sub_norm = df_norm.loc[mask].copy()
            if not sub_norm.empty:
                x_time = (ts_norm[mask].to_numpy(dtype=float) - t_global_start) if t_global_start is not None else (ts_norm[mask].to_numpy(dtype=float) - t_min)
                y_series = pd.to_numeric(sub_norm[target_col], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(x_time) & np.isfinite(y_series)
                if valid.any():
                    return x_time[valid], y_series[valid], t_global_start

        return None, None, t_global_start

    def plot_single_pm(self, task_name, task_data, parent_frame=None):
        """Plot the Emotiv stress and attention indexes of one task and save it as PDF."""
        fig, ax = plt.subplots(figsize=(16, 5))
        stress_data, att_data, t_global_start = self._slice_pm_for_task(task_data)

        has_data = False
        if stress_data is not None and len(stress_data[0]):
            x_st, y_st = stress_data
            plot_smooth_line(ax, x_st, y_st, color=self.STRESS_COLOR, label="Cognitive Stress", linewidth=2.0, zorder=3)
            has_data = True

        if att_data is not None and len(att_data[0]):
            x_at, y_at = att_data
            plot_smooth_line(ax, x_at, y_at, color=self.ATTENTION_COLOR, label="Attention", linewidth=2.0, zorder=3)
            has_data = True

        if not has_data:
            self._empty_axis(ax, "PM METRICS: Nessun dato")
        else:
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            task_formatted = self._task_label(task_name, task_data).upper()
            ax.set_title(f"{task_formatted} - PM METRICS", loc="left", color=self.LOAD_COLOR, fontweight="bold")

        self._layout(fig)
        filename = f"{self._safe_name(task_name)}_pm_metrics.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_multi_trial_pm(self, group_name, trial_tuples, parent_frame=None):
        """Plot the Emotiv indexes for several trials of a task, one subplot per trial.

        Args:
            group_name: name of the task group, used in title and file name.
            trial_tuples: list of ``(task_name, task_data, label_prefix)``.
            parent_frame: Tk frame to embed the figure in, or None for a window.
        """
        n_trials = len(trial_tuples)
        if n_trials <= 3:
            nrows = 1
            ncols = max(n_trials, 1)
            figsize = (max(5.5 * ncols, 12), 6.5)
        else:
            import math
            nrows = 2
            ncols = math.ceil(n_trials / 2)
            figsize = (max(5.0 * ncols, 12), 9.0)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, squeeze=False)
        axes_flat = axes.ravel()
        legend_handles = []
        legend_labels = []

        for idx, (_t_name, t_data, prefix) in enumerate(trial_tuples):
            ax = axes_flat[idx]
            sub_label = f"{prefix}{idx + 1}" if prefix else f"Trial {idx + 1}"
            stress_data, att_data, t_global_start = self._slice_pm_for_task(t_data)

            has_data = False
            if stress_data is not None and len(stress_data[0]):
                x_st, y_st = stress_data
                plot_smooth_line(ax, x_st, y_st, color=self.STRESS_COLOR, label="Cognitive Stress", linewidth=2.0, zorder=3)
                has_data = True

            if att_data is not None and len(att_data[0]):
                x_at, y_at = att_data
                plot_smooth_line(ax, x_at, y_at, color=self.ATTENTION_COLOR, label="Attention", linewidth=2.0, zorder=3)
                has_data = True

            if not has_data:
                self._empty_axis(ax, "PM METRICS")
            else:
                self._plot_test_results(ax, t_data.get("df_test_res"), t_global_start)
                ax.set_ylim(0.0, 1.0)
                ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
                if idx % ncols == 0:
                    ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
                self._format_axis(ax, show_x_label=True)
                ax.set_title(sub_label, loc="center", fontsize=11, fontweight="bold")

                if not legend_handles:
                    h, l = ax.get_legend_handles_labels()
                    if h:
                        legend_handles = h
                        legend_labels = l

            leg = ax.get_legend()
            if leg is not None:
                leg.remove()

        for extra_ax in axes_flat[n_trials:]:
            extra_ax.set_visible(False)

        fig.suptitle(f"{group_name} - PM METRICS", fontsize=14, fontweight="bold", color=self.LOAD_COLOR, y=0.98)
        if legend_handles:
            self._figure_legend(fig, legend_handles, legend_labels)

        self._layout(fig, rect=(0, 0.02, 1, 0.94))
        filename = f"{self._safe_name(group_name)}_pm_metrics.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_unified_nextmind_pm(self, group_name, trial_tuples, parent_frame=None, records_base=None):
        """Plot the Emotiv indexes over the NextMind tasks as one continuous curve."""
        fig, ax = plt.subplots(figsize=(16, 5))
        all_x_st, all_y_st = [], []
        all_x_at, all_y_at = [], []
        t_global_start = None

        for _, t_data, _ in trial_tuples:
            st_data, at_data, t_gs = self._slice_pm_for_task(t_data)
            if t_global_start is None and t_gs is not None:
                t_global_start = t_gs
            if st_data is not None and len(st_data[0]):
                all_x_st.append(st_data[0])
                all_y_st.append(st_data[1])
            if at_data is not None and len(at_data[0]):
                all_x_at.append(at_data[0])
                all_y_at.append(at_data[1])

        has_data = False
        if all_x_st:
            x_st = np.concatenate(all_x_st)
            y_st = np.concatenate(all_y_st)
            idx_sort = np.argsort(x_st)
            plot_smooth_line(ax, x_st[idx_sort], y_st[idx_sort], color=self.STRESS_COLOR, label="Cognitive Stress", linewidth=2.0, zorder=3)
            has_data = True

        if all_x_at:
            x_at = np.concatenate(all_x_at)
            y_at = np.concatenate(all_y_at)
            idx_sort = np.argsort(x_at)
            plot_smooth_line(ax, x_at[idx_sort], y_at[idx_sort], color=self.ATTENTION_COLOR, label="Attention", linewidth=2.0, zorder=3)
            has_data = True

        if not has_data:
            self._empty_axis(ax, "PM METRICS: Nessun dato")
        else:
            rec_base = records_base or self.records_base
            self._plot_nextmind_marker_intervals(ax, t_global_start, records_base=rec_base)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            ax.set_title(f"{group_name.upper()} - PM METRICS", loc="left", color=self.LOAD_COLOR, fontweight="bold")

        self._layout(fig)
        filename = f"{self._safe_name(group_name)}_pm_metrics_unified.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_single_inferences(self, task_name, task_data, parent_frame=None):
        """Plot the MSD (stress) and STEW (workload) predictions of one task and save it as PDF."""
        fig, ax = plt.subplots(figsize=(16, 5))
        x_msd, y_msd, t_gs_m = self._load_inference_series_for_task(task_name, task_data, "msd")
        x_stew, y_stew, t_gs_s = self._load_inference_series_for_task(task_name, task_data, "stew")
        t_global_start = t_gs_m if t_gs_m is not None else t_gs_s

        has_data = False
        if x_msd is not None and len(x_msd):
            plot_smooth_line(ax, x_msd, y_msd, color=self.STRESS_COLOR, label="MSD (Stress)", linewidth=2.0, zorder=3)
            has_data = True

        if x_stew is not None and len(x_stew):
            plot_smooth_line(ax, x_stew, y_stew, color=self.LOAD_COLOR, label="STEW (Workload)", linewidth=2.0, zorder=3)
            has_data = True

        if not has_data:
            self._empty_axis(ax, "INFERENCES: Nessun dato")
        else:
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            task_formatted = self._task_label(task_name, task_data).upper()
            ax.set_title(f"{task_formatted} - INFERENCES (MSD & STEW)", loc="left", color=self.LOAD_COLOR, fontweight="bold")

        self._layout(fig)
        filename = f"{self._safe_name(task_name)}_inferences.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_multi_trial_inferences(self, group_name, trial_tuples, parent_frame=None):
        """Plot the network predictions for several trials of a task, one subplot per trial.

        Args:
            group_name: name of the task group, used in title and file name.
            trial_tuples: list of ``(task_name, task_data, label_prefix)``.
            parent_frame: Tk frame to embed the figure in, or None for a window.
        """
        n_trials = len(trial_tuples)
        if n_trials <= 3:
            nrows = 1
            ncols = max(n_trials, 1)
            figsize = (max(5.5 * ncols, 12), 6.5)
        else:
            import math
            nrows = 2
            ncols = math.ceil(n_trials / 2)
            figsize = (max(5.0 * ncols, 12), 9.0)

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, squeeze=False)
        axes_flat = axes.ravel()
        legend_handles = []
        legend_labels = []

        for idx, (t_name, t_data, prefix) in enumerate(trial_tuples):
            ax = axes_flat[idx]
            sub_label = f"{prefix}{idx + 1}" if prefix else f"Trial {idx + 1}"
            x_msd, y_msd, t_gs_m = self._load_inference_series_for_task(t_name, t_data, "msd")
            x_stew, y_stew, t_gs_s = self._load_inference_series_for_task(t_name, t_data, "stew")
            t_global_start = t_gs_m if t_gs_m is not None else t_gs_s

            has_data = False
            if x_msd is not None and len(x_msd):
                plot_smooth_line(ax, x_msd, y_msd, color=self.STRESS_COLOR, label="MSD (Stress)", linewidth=2.0, zorder=3)
                has_data = True

            if x_stew is not None and len(x_stew):
                plot_smooth_line(ax, x_stew, y_stew, color=self.LOAD_COLOR, label="STEW (Workload)", linewidth=2.0, zorder=3)
                has_data = True

            if not has_data:
                self._empty_axis(ax, "INFERENCES")
            else:
                self._plot_test_results(ax, t_data.get("df_test_res"), t_global_start)
                ax.set_ylim(0.0, 1.0)
                ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
                if idx % ncols == 0:
                    ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
                self._format_axis(ax, show_x_label=True)
                ax.set_title(sub_label, loc="center", fontsize=11, fontweight="bold")

                if not legend_handles:
                    h, l = ax.get_legend_handles_labels()
                    if h:
                        legend_handles = h
                        legend_labels = l

            leg = ax.get_legend()
            if leg is not None:
                leg.remove()

        for extra_ax in axes_flat[n_trials:]:
            extra_ax.set_visible(False)

        fig.suptitle(f"{group_name} - INFERENCES (MSD & STEW)", fontsize=14, fontweight="bold", color=self.LOAD_COLOR, y=0.98)
        if legend_handles:
            self._figure_legend(fig, legend_handles, legend_labels)

        self._layout(fig, rect=(0, 0.02, 1, 0.94))
        filename = f"{self._safe_name(group_name)}_inferences.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_unified_nextmind_inferences(self, group_name, trial_tuples, parent_frame=None, records_base=None):
        """Plot the network predictions over the NextMind tasks as one continuous curve."""
        fig, ax = plt.subplots(figsize=(16, 5))
        all_x_msd, all_y_msd = [], []
        all_x_stew, all_y_stew = [], []
        t_global_start = None

        for t_name, t_data, _ in trial_tuples:
            x_m, y_m, t_gs_m = self._load_inference_series_for_task(t_name, t_data, "msd")
            x_s, y_s, t_gs_s = self._load_inference_series_for_task(t_name, t_data, "stew")
            if t_global_start is None:
                t_global_start = t_gs_m if t_gs_m is not None else t_gs_s
            if x_m is not None and len(x_m):
                all_x_msd.append(x_m)
                all_y_msd.append(y_m)
            if x_s is not None and len(x_s):
                all_x_stew.append(x_s)
                all_y_stew.append(y_s)

        has_data = False
        if all_x_msd:
            x_msd = np.concatenate(all_x_msd)
            y_msd = np.concatenate(all_y_msd)
            idx_sort = np.argsort(x_msd)
            plot_smooth_line(ax, x_msd[idx_sort], y_msd[idx_sort], color=self.STRESS_COLOR, label="MSD (Stress)", linewidth=2.0, zorder=3)
            has_data = True

        if all_x_stew:
            x_stew = np.concatenate(all_x_stew)
            y_stew = np.concatenate(all_y_stew)
            idx_sort = np.argsort(x_stew)
            plot_smooth_line(ax, x_stew[idx_sort], y_stew[idx_sort], color=self.LOAD_COLOR, label="STEW (Workload)", linewidth=2.0, zorder=3)
            has_data = True

        if not has_data:
            self._empty_axis(ax, "INFERENCES: Nessun dato")
        else:
            rec_base = records_base or self.records_base
            self._plot_nextmind_marker_intervals(ax, t_global_start, records_base=rec_base)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Scaled [0, 1]" if getattr(self, "show_scaled", False) else "Smoothed [0, 1]")
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            ax.set_title(f"{group_name.upper()} - INFERENCES (MSD & STEW)", loc="left", color=self.LOAD_COLOR, fontweight="bold")

        self._layout(fig)
        filename = f"{self._safe_name(group_name)}_inferences_unified.pdf"
        self._save_figure(fig, filename)
        # Close the figure: plt.subplots registers it in a global pyplot list,
        # so without this line it stays in memory even after saving. With one
        # figure per metric per task, Matplotlib's 20-open-figures warning is
        # reached quickly.
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    # ------------------------------------------------------------------
    # Signal quality (Emotiv EQ and CQ from the raw recording)
    # ------------------------------------------------------------------
    QUALITY_PANELS = (
        ("EQ", "EQ.OVERALL", ("EQ.T7", "EQ.T8")),
        ("CQ", "CQ.Overall", ("CQ.T7", "CQ.T8")),
    )
    QUALITY_CHANNEL_COLORS = {"T7": "#3B82C4", "T8": "#E68632"}

    def plot_signal_quality(self, group_name, trial_tuples, unified=False, parent_frame=None):
        """Plot EQ and CQ over the time window of each trial of a task group.

        One column per trial (a single one spanning all trials when
        ``unified``), with EQ on top and CQ below. The X axis is the same as
        in the metric plots, the red bands are the intervals to discard
        (``EQ.OVERALL`` below ``cst.EQ_REJECT_THRESH``; see
        ``DataLoader.eq_below_threshold``). The task markers are the same
        as in the metric plots: the trials of each task (correct, wrong,
        timeout; NextMind trials, selections and max confidence), or the
        calibration and Vise Challenge intervals when ``unified``.
        """
        if unified:
            starts = [t["start_timestamp"] for _, t, _ in trial_tuples if np.isfinite(t["start_timestamp"])]
            ends = [t["end_timestamp"] for _, t, _ in trial_tuples if np.isfinite(t["end_timestamp"])]
            first = min(trial_tuples, key=lambda tt: tt[1]["start_timestamp"])[1]
            windows = [(group_name, first, min(starts, default=np.nan), max(ends, default=np.nan))]
        else:
            windows = []
            multi = len(trial_tuples) > 1 or bool(trial_tuples[0][2])
            for idx, (_, t_data, prefix) in enumerate(trial_tuples):
                label = (f"{prefix}{idx + 1}" if prefix else f"Trial {idx + 1}") if multi else group_name
                windows.append((label, t_data, t_data["start_timestamp"], t_data["end_timestamp"]))

        n = len(windows)
        blocks_per_row = n if n <= 3 else int(np.ceil(n / 2))
        block_rows = 1 if n <= 3 else 2
        fig, axes = plt.subplots(2 * block_rows, blocks_per_row, squeeze=False,
                                 figsize=(max(5.5 * blocks_per_row, 16 if n == 1 else 12), 5.5 * block_rows))

        legend = None
        for idx, (label, t_data, t_start, t_end) in enumerate(windows):
            r, c = 2 * (idx // blocks_per_row), idx % blocks_per_row
            ax_eq, ax_cq = axes[r, c], axes[r + 1, c]
            ax_cq.sharex(ax_eq)
            t0 = self._task_time_origin(t_data, t_start)
            share = self._draw_quality_panels(
                ax_eq, ax_cq, t_data.get("signal_quality"), t0, t_start, t_end,
                t_data.get("dirty_intervals"),
            )
            if share is not None:
                for ax in (ax_eq, ax_cq):
                    if unified:
                        self._plot_nextmind_marker_intervals(ax, t0, records_base=self.records_base)
                    else:
                        self._plot_test_results(ax, t_data.get("df_test_res"), t0)
                    # The legends are drawn once for the whole figure (_quality_legends)
                    if ax.get_legend() is not None:
                        ax.get_legend().remove()
            # On two lines when there are several columns: side by side the titles would touch
            sep = "\n" if n > 1 else "  -  "
            title = label if share is None else f"{label}{sep}da scartare: {share:.0%} del tempo"
            ax_eq.set_title(title, loc="left", fontweight="bold")
            if legend is None:
                legend = (ax_eq.get_legend_handles_labels(), ax_cq.get_legend_handles_labels())
        if block_rows == 2:
            # Hide the unused columns of the second block row (odd number of trials)
            for c in range(n - blocks_per_row, blocks_per_row):
                axes[2, c].set_visible(False)
                axes[3, c].set_visible(False)

        self._quality_legends(fig, axes, legend)
        fig.suptitle(f"{group_name} - QUALITÀ SEGNALE", fontsize=14, fontweight="bold", y=0.995)
        self._layout(fig, rect=(0, 0, 1, 0.97))
        filename = f"{self._safe_name(group_name)}_signal_quality.pdf"
        self._save_figure(fig, filename)
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    def plot_session_quality(self, title, parent_frame=None):
        """Plot EQ and CQ over the whole session, with the tasks shaded and named."""
        tasks = list(self.all_tasks_data.values())
        quality = next((t.get("signal_quality") for t in tasks if t.get("signal_quality") is not None), None)
        dirty = tasks[0].get("dirty_intervals") if tasks else None
        fig, (ax_eq, ax_cq) = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
        if quality is None or quality.empty:
            share = self._draw_quality_panels(ax_eq, ax_cq, None, 0.0, np.nan, np.nan, None)
        else:
            t0 = float(quality["Timestamp"].iloc[0])
            share = self._draw_quality_panels(ax_eq, ax_cq, quality, t0, -np.inf, np.inf, dirty)
            for i, (task_name, t_data) in enumerate(self.all_tasks_data.items()):
                s, e = t_data["start_timestamp"], t_data["end_timestamp"]
                if not (np.isfinite(s) and np.isfinite(e)):
                    continue
                for ax in (ax_eq, ax_cq):
                    ax.axvspan(s - t0, e - t0, color="#7F7F7F", alpha=0.10 if i % 2 else 0.18, lw=0, zorder=0)
                ax_eq.text((s + e) / 2 - t0, 1.01, self._task_label(task_name, t_data), rotation=90,
                           transform=ax_eq.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
        suffix = "" if share is None else f"  -  da scartare: {share:.0%} del tempo"
        fig.suptitle(f"{title} - QUALITÀ SEGNALE SESSIONE{suffix}", fontsize=14, fontweight="bold")
        self._quality_legends(fig, np.array([[ax_eq], [ax_cq]]),
                              (ax_eq.get_legend_handles_labels(), ax_cq.get_legend_handles_labels()))
        self._layout(fig, rect=(0, 0, 1, 0.93))
        self._save_figure(fig, "session_signal_quality.pdf")
        plt.close(fig)
        self._display_figure(fig, parent_frame)

    @staticmethod
    def _eq_threshold():
        return float(getattr(cst, "EQ_REJECT_THRESH", 50.0))

    def _task_time_origin(self, task_data, fallback):
        """Unix time of x = 0 in the metric plots of a task, so the quality plot shares their axis."""
        for payload in task_data.get("metrics", {}).values():
            _, t0 = self._time_axis(payload["df"])
            if t0 is not None:
                return t0
        return fallback

    def _draw_quality_panels(self, ax_eq, ax_cq, quality, t0, t_start, t_end, dirty_intervals):
        """Draw EQ on ``ax_eq`` and CQ on ``ax_cq`` between ``t_start`` and ``t_end`` (Unix time).

        Per-channel values (0-4) are multiplied by 25 to share the 0-100 axis
        of the overall ones.

        Returns:
            float | None: fraction of the window to discard (see
            ``DataLoader.eq_below_threshold``), None if there is no data.
        """
        thresh = self._eq_threshold()
        window = None
        if quality is not None and not quality.empty:
            ts = quality["Timestamp"]
            window = quality[(ts >= t_start) & (ts <= t_end)]
        if window is None or window.empty:
            for ax in (ax_eq, ax_cq):
                ax.text(0.5, 0.5, "EQ/CQ non disponibili per questo intervallo",
                        transform=ax.transAxes, ha="center", va="center", color="gray")
                ax.set_yticks([])
            return None

        x = window["Timestamp"].to_numpy(dtype=float) - t0
        for ax, (name, overall_col, channel_cols) in zip((ax_eq, ax_cq), self.QUALITY_PANELS):
            for col in channel_cols:
                if col in window.columns:
                    ch = col.split(".")[-1]
                    ax.step(x, window[col].to_numpy(dtype=float) * 25, where="post", lw=0.9, alpha=0.75,
                            color=self.QUALITY_CHANNEL_COLORS.get(ch), label=f"{ch} (0-4 ×25)")
            if overall_col in window.columns:
                ax.step(x, window[overall_col].to_numpy(dtype=float), where="post", lw=1.6,
                        color="#222222", label=f"{name} overall")
            for s, e in dirty_intervals or []:
                if e >= t_start and s <= t_end:
                    ax.axvspan(max(s, t_start) - t0, min(e, t_end) - t0 + 0.5, color="#C44E52",
                               alpha=0.15, lw=0, zorder=0)
            ax.set_ylim(-5, 105)
            ax.set_ylabel(f"{name} (%)")
            self._format_axis(ax, show_x_label=ax is ax_cq)
        ax_eq.axhline(thresh, color="#C44E52", ls="--", lw=1,
                      label=f"soglia scarto (EQ overall < {thresh:g})")
        ax_eq.set_xlim(x[0], x[-1] + 0.5)

        from .data_loader import DataLoader
        return float(np.mean(DataLoader.eq_below_threshold(window)))

    @staticmethod
    def _quality_legends(fig, axes, legend):
        """One legend for the EQ panels and one for the CQ panels, at the right of the first block."""
        if not legend:
            return
        (h_eq, l_eq), (h_cq, l_cq) = legend
        if h_eq:
            axes[0, -1].legend(h_eq, l_eq, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small")
        if h_cq:
            axes[1, -1].legend(h_cq, l_cq, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small")

    def _plot_metric_components(self, ax, x, payload, metric):
        """Draw the channels of a metric on ``ax`` and set up its Y axis.

        The primary channel is drawn bold in the metric color, T7 (dashed) and
        T8 (dotted) thin, in a lighter tint of the same color. With
        ``cst.Y_PLOT_RANGE`` set to ``threshold`` or ``discrete`` the values
        are clipped (and snapped) to the metric thresholds; with
        ``continue`` the Y range is shared by all the tasks of the metric.
        The curves are drawn whole, also where the EEG quality is low (the
        "QUALITÀ SEGNALE" tabs show those intervals).
        """
        mode = getattr(cst, "Y_PLOT_RANGE", "continue")
        base_color = self.metric_colors[metric]
        channel_color = self._lighten(base_color, 0.4)
        channel_style = {"T7": "--", "T8": ":"}

        base_metric, primary, secondaries = get_metric_components(metric)
        components_to_plot = secondaries + [primary]

        clip_enabled = getattr(self, "clip_plotted_data", getattr(cst, "BASELINE_PLOT_CLIP", False))
        thresholds = self._metric_thresholds(metric, clip_enabled) if mode in {"threshold", "discrete"} else None

        all_y_vals = []
        for component in components_to_plot:
            column = payload["columns"].get(component)
            if column is None:
                continue
            y = pd.to_numeric(payload["df"][column], errors="coerce").to_numpy(dtype=float)

            if thresholds is not None:
                y = np.clip(y, thresholds[0], thresholds[-1])
                if mode == "discrete":
                    y = self._snap_to_thresholds(y, thresholds)
            elif clip_enabled:
                y = np.maximum(y, 0.0)

            all_y_vals.extend(y[np.isfinite(y)])

            is_primary = (component == primary)
            color = base_color if is_primary else channel_color
            linewidth = 2.2 if is_primary else 1.2
            linestyle = "-" if is_primary else channel_style.get(component, "--")
            alpha = 1.0 if is_primary else 0.9
            zorder = 4 if is_primary else 2

            ch_name = "Combinato" if is_primary else component
            comp_label = component.upper() if component == "avg" else component

            kwargs = {
                "color": color,
                "alpha": alpha,
                "linewidth": linewidth,
                "linestyle": linestyle,
                "label": (f"{self.role_label(metric)} {ch_name}" if self.export_labels
                          else f"{base_metric}.{comp_label}"),
                "zorder": zorder,
            }
            self._curve_labels.add(kwargs["label"])

            x_arr = np.asarray(x, dtype=float)
            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(x_arr, y)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                plot_smooth_line(ax, x_arr, y, **kwargs)

        # Baseline median (variation 0) and axes
        if getattr(self, "show_baseline", True):
            ax.axhline(
                0.0,
                color="#4D4D4D",
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
                zorder=2,
                label="Baseline",
            )
        if getattr(cst, "USE_LOG_FOR_VARIATION", True):
            unit_str = "dB"
        elif getattr(cst, "USE_STD_FOR_VARIATION", False):
            unit_str = "Z-score"
        else:
            unit_str = "%"
        # With thresholds the ticks are the levels (Low ... High), as in the combined plot
        ax.set_ylabel("Threshold level" if thresholds is not None else f"Variation ({unit_str})")

        if thresholds is not None:
            for value in thresholds:
                ax.axhline(value, color="gray", linestyle=":", linewidth=0.6, alpha=0.5, zorder=1)
            ax.set_yticks(thresholds)
            ax.set_yticklabels(self._level_labels(len(thresholds)))
            y_min, y_max = float(thresholds[0]), float(thresholds[-1])
        else:
            rng = self._metric_continuous_range(metric)
            if rng is not None:
                y_min, y_max = rng
            elif all_y_vals:
                all_y_arr = np.asarray(all_y_vals, dtype=float)
                y_min = float(all_y_arr.min())
                y_max = float(all_y_arr.max())
            else:
                y_min, y_max = 0.0, 1.0

            if clip_enabled:
                y_min = 0.0
                y_max = max(y_max, 0.0)

        span = max(y_max - y_min, 0.1)
        padding = max(span * 0.08, 0.2 if unit_str == "dB" else 0.05)
        ax.set_ylim(y_min - padding, y_max + padding)

    def _metric_continuous_range(self, metric):
        """Min/max of a metric over all the tasks, cached; None if there are no values."""
        clip_enabled = getattr(self, "clip_plotted_data", getattr(cst, "BASELINE_PLOT_CLIP", False))
        cache_key = (metric, clip_enabled)
        if hasattr(self, "_continuous_range_cache") and cache_key in self._continuous_range_cache:
            return self._continuous_range_cache[cache_key]

        values = []
        for _task_name, task_data in self.all_tasks_data.items():
            payload = task_data.get("metrics", {}).get(metric)
            if payload is None:
                continue
            component = "avg" if "avg" in payload.get("columns", {}) else next(iter(payload.get("columns", {})), None)
            if not component:
                continue
            series = self._component_values(payload, component)
            if series.size:
                if clip_enabled:
                    series = np.maximum(series, 0.0)
                values.extend(series[np.isfinite(series)].tolist())

        if not values:
            if not hasattr(self, "_continuous_range_cache"):
                self._continuous_range_cache = {}
            self._continuous_range_cache[cache_key] = None
            return None

        arr = np.asarray(values, dtype=float)
        y_min = float(arr.min())
        y_max = float(arr.max())
        if not hasattr(self, "_continuous_range_cache"):
            self._continuous_range_cache = {}
        self._continuous_range_cache[cache_key] = (y_min, y_max)
        return y_min, y_max

    def _metric_thresholds(self, metric, clip_baseline=False):
        """Thresholds of a metric over this plotter's tasks, cached per metric and clipping."""
        cache_key = (metric, bool(clip_baseline))
        if cache_key not in self._threshold_cache:
            self._threshold_cache[cache_key] = self.thresholds_from_tasks(self.all_tasks_data, metric, clip_baseline)
        return self._threshold_cache[cache_key]

    @staticmethod
    def thresholds_from_tasks(all_tasks_data, metric, clip_baseline=False):
        """Thresholds of a metric, computed over the tasks chosen by ``cst.THRESH_TASKS``.

        ``all_tasks_data`` has the shape built by ``DataLoader``:
        ``{task_name: {"metrics": {metric: payload}}}``. ``"all"`` uses every
        task, ``"cognitive"`` only ``cst.VALIDATION_TASKS``; the baseline is
        included if ``cst.INCLUDE_BASELINE``. Shared by the metric plots and
        the subject bar plots, so both show the same thresholds.

        Raises:
            ValueError: if ``cst.THRESH_TASKS`` is not ``"all"`` or ``"cognitive"``.
        """
        task_source = cst.THRESH_TASKS
        if task_source not in {"all", "cognitive"}:
            raise ValueError(f'THRESH_TASKS must be "all" or "cognitive", got {task_source!r}')

        values = []
        include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", True))
        for task_name, task_data in all_tasks_data.items():
            if MetricPlotter._is_baseline(task_name):
                if not include_baseline:
                    continue
            elif task_source == "cognitive" and not MetricPlotter._is_cognitive_task(task_name):
                continue
            payload = task_data["metrics"].get(metric)
            if payload is None:
                continue
            component = "avg" if "avg" in payload["columns"] else next(iter(payload["columns"]), None)
            series = MetricPlotter._component_values(payload, component) if component else np.array([])
            if series.size:
                values.extend(series.tolist())

        return MetricPlotter._compute_thresholds(np.asarray(values, dtype=float), clip_baseline)

    @classmethod
    def threshold_level(cls, value, thresholds):
        """Label of the threshold nearest to ``value`` (clipped to the limits), or None."""
        if thresholds is None or not np.isfinite(value):
            return None
        snapped = cls._snap_to_thresholds(np.clip([value], thresholds[0], thresholds[-1]), thresholds)[0]
        return cls.THRESHOLD_LABELS[len(thresholds)][int(np.flatnonzero(thresholds == snapped)[0])]

    @staticmethod
    def _compute_thresholds(data, clip_baseline=False):
        """Compute ``N_THRESH`` evenly spaced thresholds between the DOWNLIM and UPLIM percentiles.

        The first and last thresholds are also the values the curves are
        clipped to. With ``clip_baseline`` the first threshold is the baseline
        (0). Returns None if there is not enough data or the two bounds
        coincide.

        Raises:
            ValueError: if ``N_THRESH`` is not 3 or 4, or the percentile
                limits are invalid.
        """
        n_thresh = cst.N_THRESH
        if n_thresh not in MetricPlotter.THRESHOLD_LABELS:
            raise ValueError(f"N_THRESH must be 3 or 4, got {n_thresh}")
        if not 0.0 <= cst.DOWNLIM < cst.UPLIM <= 100.0:
            raise ValueError(f"Invalid percentile limits: DOWNLIM={cst.DOWNLIM}, UPLIM={cst.UPLIM}")

        data = data[np.isfinite(data)]
        if data.size < n_thresh:
            return None

        low, high = np.percentile(data, [cst.DOWNLIM, cst.UPLIM])
        if clip_baseline:
            low = 0.0
        if high <= low:
            return None
        return np.linspace(low, high, n_thresh)

    @staticmethod
    def _snap_to_thresholds(values, thresholds):
        """Snap each value to the nearest threshold, leaving missing data as NaN."""
        values = np.asarray(values, dtype=float)
        midpoints = (thresholds[:-1] + thresholds[1:]) / 2.0
        snapped = thresholds[np.digitize(values, midpoints)]
        return np.where(np.isfinite(values), snapped, np.nan)

    @staticmethod
    def _component_values(payload, component):
        """Finite values of one channel of a metric payload (empty array if missing)."""
        if payload is None or component not in payload.get("columns", {}):
            return np.array([], dtype=float)
        values = pd.to_numeric(
            payload["df"][payload["columns"][component]],
            errors="coerce",
        ).to_numpy(dtype=float)
        return values[np.isfinite(values)]

    @staticmethod
    def _time_axis(df):
        """X values in seconds from the recording start, and that start (Unix time).

        The start is derived from ``start_timestamp - start_timestamp_rel``;
        without timestamps the row index is used and the start is None.
        """
        if "start_timestamp" in df.columns:
            absolute = pd.to_numeric(df["start_timestamp"], errors="coerce").to_numpy(dtype=float)
            if "start_timestamp_rel" in df.columns:
                relative = pd.to_numeric(df["start_timestamp_rel"], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(absolute) & np.isfinite(relative)
                if valid.any():
                    first = int(np.flatnonzero(valid)[0])
                    global_start = absolute[first] - relative[first]
                    return absolute - global_start, global_start
            valid = absolute[np.isfinite(absolute)]
            if valid.size:
                global_start = float(valid[0])
                return absolute - global_start, global_start
        return np.arange(len(df), dtype=float), None

    @staticmethod
    def _plot_test_results(ax, df, t_global_start):
        """Shade the behavioral trials (green correct, blue timeout, red wrong) or NextMind trials."""

        if df is None or df.empty:
            return

        result_kind = MetricPlotter._result_kind(df)
        # The legend is built once by the caller (_refresh_legend or _figure_legend)
        if result_kind == "nextmind_calibration":
            MetricPlotter._plot_nextmind_calibration_results(ax, df, t_global_start)
            return
        if result_kind == "nextmind":
            MetricPlotter._plot_nextmind_results(ax, df, t_global_start)
            return

        for _, row in df.iterrows():
            is_correct = MetricPlotter._as_bool(row.get("isCorrect", False))
            is_timeout = MetricPlotter._as_bool(row.get("isTimeout", False))
            onset = pd.to_numeric(row.get("onsetTime", row.get("responseTime")), errors="coerce")
            response = pd.to_numeric(row.get("responseTime"), errors="coerce")
            if not np.isfinite(onset) or not np.isfinite(response):
                continue
            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start
            color = "green" if is_correct else "blue" if is_timeout else "red"
            start, end = sorted((float(onset), float(response)))
            ax.axvspan(start, end, color=color, alpha=0.1, zorder=0)

    # The implementations of these helpers live in results_paths.py, shared
    # with ComparisonPlotter.
    _result_kind = staticmethod(result_kind)

    @staticmethod
    def _plot_nextmind_calibration_results(ax, df, t_global_start):
        """Shade and number the calibration trials and mark the max-confidence instants; True if anything was drawn.

        Trial band and line share the color of the max confidence, red (0) to green (1).
        """
        has_label_interval = False
        has_label_confidence = False
        changed_legend = False
        top = ax.get_xaxis_transform()  # x in data, y in axes fraction

        if "onsetTime" in df.columns:
            df = df.assign(_t=pd.to_numeric(df["onsetTime"], errors="coerce")).sort_values("_t")
        for trial_no, (_, row) in enumerate(df.iterrows(), start=1):
            onset = MetricPlotter._numeric_time(row, "onsetTime", fallback="effectiveOnsetTime")
            response = MetricPlotter._numeric_time(row, "responseTime")
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            start, end = sorted((float(onset), float(response)))
            interval_label = "NextMind calibration trial" if not has_label_interval else "_nolegend_"
            # Same red-to-green color as the max confidence line of the trial, lighter
            confidence = pd.to_numeric(row.get("maxConfidence"), errors="coerce")
            ax.axvspan(start, end, color=MetricPlotter._confidence_color(confidence), alpha=0.08,
                       zorder=0, label=interval_label)
            # Trial number, as in the max confidence box next to the plot
            ax.text((start + end) / 2, 0.985, f"T{trial_no}", transform=top, ha="center", va="top",
                    fontsize=7, color="#566573")
            has_label_interval = True
            changed_legend = True

            confidence_time = MetricPlotter._numeric_time(row, "maxConfidenceTime")
            if not np.isfinite(confidence_time):
                continue
            if t_global_start is not None:
                confidence_time -= t_global_start

            confidence_label = "Max confidence" if not has_label_confidence else "_nolegend_"
            ax.axvline(
                float(confidence_time),
                color=MetricPlotter._confidence_color(confidence),
                linestyle="-",
                linewidth=1.2,
                alpha=0.75,
                zorder=1,
                label=confidence_label,
            )
            has_label_confidence = True
            changed_legend = True

        return changed_legend

    @staticmethod
    def _parse_selection_triggers(raw_val):
        """Parse the JSON ``selectionTriggers`` field into a list (empty if invalid)."""
        import json
        if not raw_val or pd.isna(raw_val):
            return []
        if isinstance(raw_val, list):
            return raw_val
        if isinstance(raw_val, str):
            try:
                return json.loads(raw_val)
            except Exception as e:
                debug(f"unparsable JSON field, treated as empty: {e}")
                return []
        return []

    @staticmethod
    def _plot_nextmind_results(ax, df, t_global_start):
        """Shade the NextMind trials by status and mark their selection triggers; True if anything was drawn."""
        labels_seen = set()
        changed_legend = False

        for _, row in df.iterrows():
            onset = MetricPlotter._numeric_time(row, "onsetTime", fallback="responseTime")
            response = MetricPlotter._numeric_time(row, "responseTime")
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            status = str(row.get("completionStatus", "")).strip()
            color = MetricPlotter.NEXTMIND_STATUS_COLORS.get(status.lower(), "gray")
            action = str(row.get("action", "")).strip()
            label = f"{action} ({status})" if action and status else action or status or "NextMind trial"
            legend_label = label if label not in labels_seen else "_nolegend_"
            labels_seen.add(label)

            start, end = sorted((float(onset), float(response)))
            ax.axvspan(start, end, color=color, alpha=0.1, zorder=0, label=legend_label)
            changed_legend = True

            # Draw the selectionTriggers (dashed line, green if correct, red if not)
            triggers = MetricPlotter._parse_selection_triggers(row.get("selectionTriggers"))
            for trig in triggers:
                if not isinstance(trig, dict):
                    continue
                t_unix = pd.to_numeric(trig.get("timestampUnix", trig.get("timestamp")), errors="coerce")
                if not np.isfinite(t_unix):
                    continue
                if t_global_start is not None:
                    t_unix -= t_global_start
                is_corr = MetricPlotter._as_bool(trig.get("isCorrect", False))
                trig_color = "green" if is_corr else "red"
                ax.axvline(
                    float(t_unix),
                    color=trig_color,
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.5,
                    zorder=1,
                )

        return changed_legend

    _numeric_time = staticmethod(numeric_time)

    _confidence_color = staticmethod(confidence_color)

    def _refresh_legend(self, ax):
        """Rebuild the legend of ``ax`` above its plot area, one row per kind of data.

        See ``_legend_columns``; ``_layout`` raises the title over the legend.
        """
        self._make_legend(ax, *ax.get_legend_handles_labels())

    @staticmethod
    def _as_bool(value):
        """Interpret booleans and strings such as ``"yes"``/``"1"`` as a bool."""
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}
        return bool(value)

    @staticmethod
    def _format_axis(ax, show_x_label):
        """Format the X axis as MM:SS and add a light grid."""
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda value, _: f"{int(value // 60):02d}:{int(value % 60):02d}")
        )
        if show_x_label:
            ax.set_xlabel("Time (MM:SS)")
        ax.grid(True, alpha=0.2, linestyle="--")

    @staticmethod
    def _display_figure(fig, parent_frame):
        """Show the figure in a window, or embed it with a toolbar in a Tk frame."""
        if parent_frame is None:
            if plt.get_backend().lower() == "agg":
                plt.close(fig)
            else:
                plt.show()
                plt.close(fig)
            return

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        parent_frame.figure = fig  # used by save_shown_figure
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, parent_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _lighten(color, amount):
        """``color`` mixed with white: ``amount`` 0 keeps it, 1 gives white."""
        rgb = np.array(to_rgb(color))
        return to_hex(rgb + (1.0 - rgb) * float(amount))

    @staticmethod
    def _darken(color, factor):
        """Return ``color`` with its RGB components multiplied by ``factor``."""
        rgb = np.asarray(to_rgb(color)) * factor
        return to_hex(np.clip(rgb, 0.0, 1.0))

    @staticmethod
    def _empty_axis(ax, metric):
        """Show a "no data" placeholder on an axis."""
        ax.set_title(metric, loc="left")
        ax.text(0.5, 0.5, "Nessun dato", ha="center", va="center", transform=ax.transAxes)

    @staticmethod
    def _is_baseline(task_name):
        """True for ``baseline`` and ``baseline_*`` tasks (step prefix ignored)."""
        if not task_name:
            return False
        name = re.sub(r"^\d+_", "", str(task_name).lower())
        return name == "baseline" or name.startswith("baseline_")

    @staticmethod
    def _is_cognitive_task(task_name):
        """True if the task is one of ``cst.VALIDATION_TASKS``."""
        name = str(task_name).lower()
        return any(task in name for task in cst.VALIDATION_TASKS)

    @staticmethod
    def _task_label(task_name, task_data=None):
        """Display name of a task (from ``task_data`` if available)."""
        if task_data and isinstance(task_data, dict) and "display_name" in task_data:
            return task_data["display_name"]
        if not task_name:
            return "Task"
        label = re.sub(r"^\d+_", "", str(task_name))
        return label.replace("_", " ").title()

    @staticmethod
    def _safe_name(value):
        """File-system-safe version of a string."""
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "task"
