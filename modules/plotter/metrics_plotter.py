import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import to_rgb, to_hex
import numpy as np
import pandas as pd

import modules.CONSTANTS as cst
from .utils import _extend_step, clip_data_series


def get_metric_components(metric_str: str):
    metric_str = str(metric_str).strip()
    parts = metric_str.split('.')
    if len(parts) >= 3:
        primary = parts[-1]
        base_metric = ".".join(parts[:-1])
    else:
        primary = "avg"
        base_metric = metric_str

    if primary in {"avg_af", "af_pz"}:
        secondaries = ["AF3", "AF4"]
    elif primary in {"avg_all", "avg"}:
        secondaries = ["T7", "T8"]
    else:
        secondaries = ["T7", "T8"]

    return base_metric, primary, secondaries


class MetricPlotter:
    """Visualizza soltanto le metriche EEG scelte dal ranking globale."""

    NEXTMIND_STATUS_COLORS = {
        "success": "green",
        "timeout": "blue",
        "aborted": "red",
    }
    PALETTE = (
        "#E68632",  # arancio
        "#3B82C4",  # blu
        "#3B9B6D",  # verde
        "#A66BBE",  # viola
        "#C44E52",  # rosso
        "#1B9E77",  # verde ottanio
        "#D95F02",  # arancio/ruggine
        "#7570B3",  # indaco
    )

    def __init__(self, save_dir, all_tasks_data, selected_metrics, metric_labels=None):
        self.save_dir = save_dir
        self.all_tasks_data = all_tasks_data
        self.selected_metrics = selected_metrics
        self.metric_labels = metric_labels or {}
        self.metric_colors = {
            metric: self.PALETTE[i % len(self.PALETTE)]
            for i, metric in enumerate(selected_metrics)
        }
        self._threshold_cache = {}
        self._baseline_reference = self._load_baseline_reference()
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_task(self, task_name, task_data, parent_frame=None):
        n_metrics = len(self.selected_metrics)
        fig, axes = plt.subplots(
            n_metrics,
            1,
            figsize=(16, max(4.2 * n_metrics, 5)),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]

        for index, metric in enumerate(self.selected_metrics):
            ax = axes[index]
            payload = task_data["metrics"].get(metric)
            if payload is None:
                self._empty_axis(ax, metric)
                continue

            df = payload["df"]
            x, t_global_start = self._time_axis(df)
            self._plot_metric_components(ax, x, payload, metric)
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            self._format_axis(ax, show_x_label=(index == n_metrics - 1))

        fig.suptitle(self._task_label(task_name, task_data), fontsize=16, fontweight="bold")
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        fig.subplots_adjust(hspace=0.22)

        filename = f"{self._safe_name(task_name)}_selected_metrics.png"
        fig.savefig(os.path.join(self.save_dir, filename), dpi=300, bbox_inches="tight")
        self._display_figure(fig, parent_frame)

    def plot_single_metric(self, task_name, task_data, metric, parent_frame=None):
        fig, ax = plt.subplots(figsize=(16, 5))
        payload = task_data["metrics"].get(metric)
        if payload is None:
            self._empty_axis(ax, metric)
        else:
            df = payload["df"]
            x, t_global_start = self._time_axis(df)
            self._plot_metric_components(ax, x, payload, metric)
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            self._format_axis(ax, show_x_label=True)
            base_color = self.metric_colors[metric]
            main_color = self._darken(base_color, 0.65)
            metric_formatted = self.metric_labels.get(metric, metric).upper()
            task_formatted = self._task_label(task_name, task_data).upper()
            ax.set_title(f"{task_formatted} - {metric_formatted}", loc="left", color=main_color, fontweight="bold")

        fig.tight_layout()
        self._display_figure(fig, parent_frame)

    def plot_summary_dashboard(self, parent_frame=None):
        baseline_name = next(
            (name for name in self.all_tasks_data if self._is_baseline(name)),
            None,
        )
        task_names = [
            name for name in self.all_tasks_data
            if not self._is_baseline(name)
        ]

        if not task_names:
            return

        fig, axes = plt.subplots(
            len(task_names),
            1,
            figsize=(16, max(4.5 * len(task_names), 5)),
            squeeze=False,
        )
        axes = axes[:, 0]

        for ax, task_name in zip(axes, task_names):
            self._plot_summary_task(
                ax,
                task_name,
                self.all_tasks_data[task_name],
                self.all_tasks_data.get(baseline_name) if baseline_name else None,
            )

        baseline_label = self._task_label(baseline_name) if baseline_name else "0"
        fig.suptitle(
            f"Variazioni medie ± std rispetto alla mediana di {baseline_label}",
            fontsize=15,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.02, 1, 0.96))
        fig.subplots_adjust(hspace=0.45)
        fig.savefig(
            os.path.join(self.save_dir, "summary_selected_metrics.png"),
            dpi=300,
            bbox_inches="tight",
        )
        self._display_figure(fig, parent_frame)

    def plot_single_summary_task(self, task_name, task_data, baseline_data, baseline_name=None, parent_frame=None):
        fig, ax = plt.subplots(figsize=(16, 6))
        self._plot_summary_task(ax, task_name, task_data, baseline_data)
        ax.set_title(f"SUMMARY - {task_name.replace('_', ' ').upper()}", loc="left", fontweight="bold")
        baseline_label = self._task_label(baseline_name) if baseline_name else "0"
        fig.suptitle(
            f"Variazione media ± std rispetto alla mediana di {baseline_label}",
            fontsize=14,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.02, 1, 0.95))
        self._display_figure(fig, parent_frame)

    def _plot_metric_components(self, ax, x, payload, metric):
        mode = getattr(cst, "Y_PLOT_RANGE", "threshold")
        thresholds = self._metric_thresholds(metric) if mode in {"threshold", "discrete"} else None
        base_color = self.metric_colors[metric]
        main_color = self._darken(base_color, 0.65)

        base_metric, primary, secondaries = get_metric_components(metric)
        components_to_plot = secondaries + [primary]

        for component in components_to_plot:
            column = payload["columns"].get(component)
            if column is None:
                continue
            y = pd.to_numeric(payload["df"][column], errors="coerce").to_numpy(dtype=float)
            y = clip_data_series(y)
            if thresholds is not None:
                y = self._semantic_scale(y, thresholds)

            is_primary = (component == primary)
            color = main_color if is_primary else base_color
            linewidth = 2.0 if is_primary else 1.0
            linestyle = "-" if is_primary else "--"
            alpha = 1.0 if is_primary else 0.5
            zorder = 4 if is_primary else 2

            comp_label = component.upper() if component in {"avg", "avg_af", "avg_all", "af_pz"} else component

            kwargs = {
                "color": color,
                "alpha": alpha,
                "linewidth": linewidth,
                "linestyle": linestyle,
                "label": f"{base_metric}.{comp_label}",
                "zorder": zorder,
            }
            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(np.asarray(x), y)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                ax.plot(x, y, **kwargs)

        baseline_value = (
            self._metric_baseline_value(metric, payload)
            if not getattr(cst, "CLIP_PLOTTED_DATA", False)
            else None
        )
        if baseline_value is not None:
            baseline_y = (
                self._semantic_scale(np.asarray([baseline_value], dtype=float), thresholds)[0]
                if thresholds is not None
                else baseline_value
            )
            if np.isfinite(baseline_y):
                ax.axhline(
                    baseline_y,
                    color="gray",
                    linestyle="--",
                    linewidth=0.8,
                    alpha=0.55,
                    zorder=1,
                    label="Baseline",
                )

        if thresholds is not None:
            ticks = np.linspace(0.0, 1.0, 4)
            ax.set_yticks(ticks)
            ax.set_yticklabels(["Low", "Normal", "Moderate", "High"], fontsize=8)
            ax.set_ylim(-0.2, 1.2)
        else:
            ax.set_ylabel("Normalized value")
            ax.set_ylim(-0.2, 1.2)

        title_text = self.metric_labels.get(metric, metric)
        ax.set_title(title_text, loc="left", color=main_color, fontweight="bold")
        ax.legend(loc="upper right", fontsize="small", ncol=3)

    def _plot_summary_task(self, ax, task_name, task_data, baseline_data):
        x_centers = np.arange(len(self.selected_metrics), dtype=float)
        width = 0.23

        for metric_index, metric in enumerate(self.selected_metrics):
            task_payload = task_data["metrics"].get(metric)
            baseline_payload = baseline_data["metrics"].get(metric) if baseline_data else None

            base_metric, primary, secondaries = get_metric_components(metric)
            components_to_plot = secondaries + [primary]
            offsets = {secondaries[0]: -width, secondaries[1]: 0.0, primary: width} if len(secondaries) >= 2 else {primary: 0.0}

            for component in components_to_plot:
                values = self._component_values(task_payload, component)
                baseline_values = self._component_values(baseline_payload, component)
                if values.size == 0:
                    continue

                baseline_median = float(np.nanmedian(baseline_values)) if baseline_values.size else 0.0
                adjusted = values - baseline_median
                mean = float(np.nanmean(adjusted))
                std = float(np.nanstd(adjusted))
                base_color = self.metric_colors[metric]
                color = self._darken(base_color, 0.65) if component == primary else base_color
                alpha = 1.0 if component == primary else 0.5

                ax.bar(
                    metric_index + offsets.get(component, 0.0),
                    mean,
                    width=width,
                    yerr=std,
                    capsize=4,
                    color=color,
                    alpha=alpha,
                    edgecolor=color,
                    label=component.upper() if metric_index == 0 else None,
                    zorder=3,
                )

        ax.set_title(self._task_label(task_name), loc="left", fontweight="bold")
        ax.set_xticks(x_centers)
        ax.set_xticklabels(self.selected_metrics)
        ax.set_ylabel("Mean variation ± std from baseline median")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.yaxis.grid(True, linestyle=":", alpha=0.45, zorder=0)
        ax.legend(loc="upper right", ncol=3, fontsize="small")

    def _metric_thresholds(self, metric):
        if metric in self._threshold_cache:
            return self._threshold_cache[metric]

        values = []
        include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", True))
        for task_name, task_data in self.all_tasks_data.items():
            if self._is_baseline(task_name) and not include_baseline:
                continue
            payload = task_data["metrics"].get(metric)
            if payload is None:
                continue
            component = "avg" if "avg" in payload["columns"] else next(iter(payload["columns"]), None)
            series = self._component_values(payload, component) if component else np.array([])
            if series.size:
                values.extend(clip_data_series(series).tolist())

        data = np.asarray(values, dtype=float)
        data = data[np.isfinite(data)]
        if data.size < 4 or np.unique(data).size < 3:
            self._threshold_cache[metric] = None
            return None

        if getattr(cst, "THRESH_MODE", "tertile") == "kmeans":
            from sklearn.cluster import KMeans

            model = KMeans(n_clusters=4, random_state=42, n_init=10)
            points = np.sort(model.fit(data.reshape(-1, 1)).cluster_centers_.ravel())
        else:
            points = np.percentile(data, [0.0, 33.33, 66.66, 100.0])

        thresholds = np.asarray(points, dtype=float)
        for index in range(1, len(thresholds)):
            if thresholds[index] <= thresholds[index - 1]:
                thresholds[index] = thresholds[index - 1] + np.finfo(float).eps * 1e6
        self._threshold_cache[metric] = thresholds
        return thresholds

    @staticmethod
    def _semantic_scale(values, thresholds):
        return np.interp(values, thresholds, np.linspace(0.0, 1.0, len(thresholds)))

    def _load_baseline_reference(self):
        task_record_dir = Path(self.save_dir).resolve().parents[1]
        baseline_ref_path = task_record_dir / "baseline_reference" / "baseline_reference_norm.csv"
        if not baseline_ref_path.is_file():
            print(f"Baseline reference not found: {baseline_ref_path}")
            return {}

        try:
            df_ref = pd.read_csv(baseline_ref_path)
        except Exception as exc:
            print(f"Could not load baseline reference {baseline_ref_path}: {exc}")
            return {}

        if df_ref.empty:
            return {}

        row = df_ref.iloc[0]
        return {
            str(key): pd.to_numeric(value, errors="coerce")
            for key, value in row.items()
            if str(key).endswith(".baseline_norm")
        }

    def _baseline_value(self, metric, component):
        if not self._baseline_reference:
            return None

        parts = str(metric).split(".")
        if len(parts) != 2:
            return None

        metric_type, metric_name = parts[0].lower(), parts[1]
        if metric_type == "band":
            prefix = "bp."
        elif metric_type == "ratio":
            prefix = "ratio."
        else:
            return None

        suffix = f".{metric_name}.{component}.baseline_norm"
        matches = [
            value
            for key, value in sorted(self._baseline_reference.items())
            if key.startswith(prefix) and key.endswith(suffix)
        ]
        for value in matches:
            if np.isfinite(value):
                return float(value)
        return None

    def _metric_baseline_value(self, metric, payload):
        columns = payload.get("columns", {}) if payload else {}
        base_metric, primary, secondaries = get_metric_components(metric)
        components = [primary] + secondaries
        for component in components:
            if component not in columns:
                continue
            value = self._baseline_value(metric, component)
            if value is not None:
                return value
        return None

    @staticmethod
    def _component_values(payload, component):
        if payload is None or component not in payload.get("columns", {}):
            return np.array([], dtype=float)
        values = pd.to_numeric(
            payload["df"][payload["columns"][component]],
            errors="coerce",
        ).to_numpy(dtype=float)
        return values[np.isfinite(values)]

    @staticmethod
    def _time_axis(df):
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
        if df is None or df.empty:
            return

        result_kind = MetricPlotter._result_kind(df)
        if result_kind == "nextmind_calibration":
            if MetricPlotter._plot_nextmind_calibration_results(ax, df, t_global_start):
                MetricPlotter._refresh_legend(ax)
            return
        if result_kind == "nextmind":
            if MetricPlotter._plot_nextmind_results(ax, df, t_global_start):
                MetricPlotter._refresh_legend(ax)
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

    @staticmethod
    def _result_kind(df):
        columns = {str(col).lower() for col in df.columns}
        if {"maxconfidencetime", "maxconfidence"} & columns:
            return "nextmind_calibration"
        if "completionstatus" in columns:
            return "nextmind"
        return "standard"

    @staticmethod
    def _plot_nextmind_calibration_results(ax, df, t_global_start):
        has_label_interval = False
        has_label_confidence = False
        changed_legend = False

        for _, row in df.iterrows():
            onset = MetricPlotter._numeric_time(row, "onsetTime", fallback="effectiveOnsetTime")
            response = MetricPlotter._numeric_time(row, "responseTime")
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            start, end = sorted((float(onset), float(response)))
            interval_label = "NextMind calibration trial" if not has_label_interval else "_nolegend_"
            ax.axvspan(start, end, color="gray", alpha=0.1, zorder=0, label=interval_label)
            has_label_interval = True
            changed_legend = True

            confidence_time = MetricPlotter._numeric_time(row, "maxConfidenceTime")
            if not np.isfinite(confidence_time):
                continue
            if t_global_start is not None:
                confidence_time -= t_global_start

            confidence = pd.to_numeric(row.get("maxConfidence"), errors="coerce")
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
        import json
        if not raw_val or pd.isna(raw_val):
            return []
        if isinstance(raw_val, list):
            return raw_val
        if isinstance(raw_val, str):
            try:
                return json.loads(raw_val)
            except Exception:
                return []
        return []

    @staticmethod
    def _plot_nextmind_results(ax, df, t_global_start):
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

            # Tracciamento dei selectionTriggers (linea tratteggiata verde se True, rossa se False)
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

    @staticmethod
    def _numeric_time(row, column, fallback=None):
        value = pd.to_numeric(row.get(column), errors="coerce")
        if np.isfinite(value):
            return float(value)
        if fallback is None:
            return np.nan
        return pd.to_numeric(row.get(fallback), errors="coerce")

    @staticmethod
    def _confidence_color(value):
        confidence = pd.to_numeric(value, errors="coerce")
        if not np.isfinite(confidence):
            confidence = 0.0
        confidence = float(np.clip(confidence, 0.0, 1.0))
        red = np.asarray((1.0, 0.0, 0.0))
        green = np.asarray((0.0, 0.7, 0.0))
        return tuple(red + (green - red) * confidence)

    @staticmethod
    def _refresh_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        unique_handles = []
        unique_labels = []
        seen = set()
        for handle, label in zip(handles, labels):
            if not label or label.startswith("_") or label in seen:
                continue
            seen.add(label)
            unique_handles.append(handle)
            unique_labels.append(label)
        if unique_handles:
            ax.legend(unique_handles, unique_labels, loc="upper right", fontsize="small", ncol=3)

    @staticmethod
    def _as_bool(value):
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}
        return bool(value)

    @staticmethod
    def _format_axis(ax, show_x_label):
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda value, _: f"{int(value // 60):02d}:{int(value % 60):02d}")
        )
        if show_x_label:
            ax.set_xlabel("Time (MM:SS)")
        ax.grid(True, alpha=0.2, linestyle="--")

    @staticmethod
    def _display_figure(fig, parent_frame):
        if parent_frame is None:
            plt.show()
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, parent_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _darken(color, factor):
        rgb = np.asarray(to_rgb(color)) * factor
        return to_hex(np.clip(rgb, 0.0, 1.0))

    @staticmethod
    def _empty_axis(ax, metric):
        ax.set_title(metric, loc="left")
        ax.text(0.5, 0.5, "Nessun dato", ha="center", va="center", transform=ax.transAxes)

    @staticmethod
    def _is_baseline(task_name):
        if not task_name:
            return False
        name = re.sub(r"^\d+_", "", str(task_name).lower())
        return name == "baseline" or name.startswith("baseline_")

    @staticmethod
    def _task_label(task_name, task_data=None):
        if task_data and isinstance(task_data, dict) and "display_name" in task_data:
            return task_data["display_name"]
        if not task_name:
            return "Task"
        label = re.sub(r"^\d+_", "", str(task_name))
        return label.replace("_", " ").title()

    @staticmethod
    def _safe_name(value):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "task"
