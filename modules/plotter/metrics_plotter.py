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
    """Renders interactive plots of selected EEG metrics, ratios, and performance metrics."""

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

    def __init__(self, save_dir, all_tasks_data, selected_metrics, metric_labels=None, records_base=None):
        self.save_dir = save_dir
        self.all_tasks_data = all_tasks_data
        self.selected_metrics = selected_metrics
        self.metric_labels = metric_labels or {}
        self.records_base = records_base
        self.metric_colors = {
            metric: self.PALETTE[i % len(self.PALETTE)]
            for i, metric in enumerate(selected_metrics)
        }
        self._threshold_cache = {}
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
            self._plot_metric_components(
                ax, x, payload, metric,
                dirty_intervals=task_data.get("dirty_intervals"),
                t_global_start=t_global_start,
            )
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            self._format_axis(ax, show_x_label=(index == n_metrics - 1))
            self._refresh_legend(ax)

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
            self._plot_metric_components(
                ax, x, payload, metric,
                dirty_intervals=task_data.get("dirty_intervals"),
                t_global_start=t_global_start,
            )
            self._plot_test_results(ax, task_data.get("df_test_res"), t_global_start)
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)
            base_color = self.metric_colors[metric]
            main_color = self._darken(base_color, 0.65)
            metric_formatted = self.metric_labels.get(metric, metric).upper()
            task_formatted = self._task_label(task_name, task_data).upper()
            ax.set_title(f"{task_formatted} - {metric_formatted}", loc="left", color=main_color, fontweight="bold")

        fig.tight_layout()
        filename = f"{self._safe_name(task_name)}_{self._safe_name(metric)}.png"
        fig.savefig(os.path.join(self.save_dir, filename), dpi=300, bbox_inches="tight")
        self._display_figure(fig, parent_frame)

    def plot_multi_trial_metric(self, group_name, trial_tuples, metric, parent_frame=None):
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

        for idx, (t_name, t_data, prefix) in enumerate(trial_tuples):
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
                    dirty_intervals=t_data.get("dirty_intervals"),
                    t_global_start=t_global_start,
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
            fig.legend(
                legend_handles,
                legend_labels,
                loc="upper right",
                bbox_to_anchor=(0.99, 0.99),
                ncol=min(len(legend_handles), 4),
                fontsize="small",
                frameon=True,
            )

        fig.tight_layout(rect=(0, 0.02, 1, 0.94))
        filename = f"{self._safe_name(group_name)}_{self._safe_name(metric)}.png"
        fig.savefig(os.path.join(self.save_dir, filename), dpi=300, bbox_inches="tight")
        self._display_figure(fig, parent_frame)

    def plot_unified_nextmind_metric(self, group_name, trial_tuples, metric, parent_frame=None, records_base=None):
        """Traccia la metrica per NextMind (Calibrazione + Vise) in un unico plot continuo."""
        fig, ax = plt.subplots(figsize=(16, 5))

        dfs = []
        col_map = None
        dirty_intervals = None
        for _, t_data, _ in trial_tuples:
            if dirty_intervals is None and "dirty_intervals" in t_data:
                dirty_intervals = t_data.get("dirty_intervals")
            payload = t_data.get("metrics", {}).get(metric)
            if payload is not None:
                dfs.append(payload["df"])
                if col_map is None:
                    col_map = payload.get("columns")

        if not dfs or col_map is None:
            self._empty_axis(ax, metric)
        else:
            combined_df = pd.concat(dfs, ignore_index=True)
            if "start_timestamp" in combined_df.columns:
                combined_df = combined_df.drop_duplicates(subset=["start_timestamp"]).sort_values("start_timestamp").reset_index(drop=True)

            unified_payload = {"df": combined_df, "columns": col_map}
            x, t_global_start = self._time_axis(combined_df)
            self._plot_metric_components(
                ax, x, unified_payload, metric,
                dirty_intervals=dirty_intervals,
                t_global_start=t_global_start,
            )
            rec_base = records_base or self.records_base
            self._plot_nextmind_marker_intervals(ax, t_global_start, records_base=rec_base)
            self._format_axis(ax, show_x_label=True)
            self._refresh_legend(ax)

            base_color = self.metric_colors[metric]
            main_color = self._darken(base_color, 0.65)
            metric_formatted = self.metric_labels.get(metric, metric).upper()
            ax.set_title(f"{group_name.upper()} - {metric_formatted}", loc="left", color=main_color, fontweight="bold")

        fig.tight_layout()
        filename = f"{self._safe_name(group_name)}_{self._safe_name(metric)}_unified.png"
        fig.savefig(os.path.join(self.save_dir, filename), dpi=300, bbox_inches="tight")
        self._display_figure(fig, parent_frame)

    @staticmethod
    def _plot_nextmind_marker_intervals(ax, t_global_start, records_base=None):
        if not records_base:
            return
        marker_files = sorted(Path(records_base).glob("*_intervalMarker.csv"))
        if not marker_files:
            return
        try:
            markers = pd.read_csv(marker_files[0])
        except Exception:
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

    def _plot_metric_components(self, ax, x, payload, metric, dirty_intervals=None, t_global_start=None):
        mode = getattr(cst, "Y_PLOT_RANGE", "continue")
        base_color = self.metric_colors[metric]
        main_color = self._darken(base_color, 0.65)

        base_metric, primary, secondaries = get_metric_components(metric)
        components_to_plot = secondaries + [primary]

        thresholds = self._metric_thresholds(metric) if mode in {"threshold", "discrete"} else None

        all_y_vals = []
        for component in components_to_plot:
            column = payload["columns"].get(component)
            if column is None:
                continue
            y = pd.to_numeric(payload["df"][column], errors="coerce").to_numpy(dtype=float)
            y = clip_data_series(y)

            is_percentage = not getattr(cst, "USE_LOG_FOR_VARIATION", False) and not getattr(cst, "USE_STD_FOR_VARIATION", False)
            clip_enabled = getattr(cst, "CLIP_PLOTTED_DATA", False) and is_percentage

            if mode == "threshold" and thresholds is not None:
                y = self._semantic_scale(y, thresholds)
                if clip_enabled:
                    bl_val = float(self._semantic_scale(np.array([0.0]), thresholds)[0])
                    y = np.maximum(y - bl_val, 0.0)
            elif mode == "discrete" and thresholds is not None:
                y = self._discrete_scale(y, thresholds)

            all_y_vals.extend(y[np.isfinite(y)])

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

            if is_primary:
                if dirty_intervals:
                    self._plot_segmented_primary_curve(
                        ax, x, y, dirty_intervals, t_global_start, mode, thresholds, kwargs
                    )
                else:
                    x_arr = np.asarray(x, dtype=float)
                    if mode == "discrete" and thresholds is not None:
                        x_plot, y_plot = _extend_step(x_arr, y)
                        ax.step(x_plot, y_plot, where="post", **kwargs)
                    else:
                        self._plot_smooth_line(ax, x_arr, y, **kwargs)
            else:
                if dirty_intervals:
                    self._plot_segmented_secondary_curve(
                        ax, x, y, dirty_intervals, t_global_start, mode, thresholds, kwargs
                    )
                else:
                    x_arr = np.asarray(x, dtype=float)
                    if mode == "discrete" and thresholds is not None:
                        x_plot, y_plot_step = _extend_step(x_arr, y)
                        ax.step(x_plot, y_plot_step, where="post", **kwargs)
                    else:
                        self._plot_smooth_line(ax, x_arr, y, **kwargs)

        # Baseline e assi
        is_percentage = not getattr(cst, "USE_LOG_FOR_VARIATION", False) and not getattr(cst, "USE_STD_FOR_VARIATION", False)
        clip_enabled = getattr(cst, "CLIP_PLOTTED_DATA", False) and is_percentage

        if mode in {"threshold", "discrete"} and thresholds is not None:
            bl_val = float(self._semantic_scale(np.array([0.0]), thresholds)[0])
            if clip_enabled and mode == "threshold":
                ax.axhline(
                    0.0,
                    color="gray",
                    linestyle="--",
                    linewidth=0.8,
                    alpha=0.6,
                    zorder=1,
                    label="Baseline (0)",
                )
                max_h = max(1.0 - bl_val, 0.1)
                ax.set_ylim(-0.02, max_h + 0.02)
                raw_ticks = [0.0, 0.333, 0.667, 1.0]
                labels_map = ["Low", "Normal", "Moderate", "High"]
                shifted_ticks = []
                shifted_labels = []
                for t, l in zip(raw_ticks, labels_map):
                    st = t - bl_val
                    if st >= -1e-4:
                        shifted_ticks.append(max(st, 0.0))
                        shifted_labels.append(l if st > 1e-4 else "Baseline (0)")
                if not any(abs(t - 0.0) < 1e-4 for t in shifted_ticks):
                    shifted_ticks.insert(0, 0.0)
                    shifted_labels.insert(0, "Baseline (0)")
                ax.set_yticks(shifted_ticks)
                ax.set_yticklabels(shifted_labels)
            else:
                ax.axhline(
                    bl_val,
                    color="gray",
                    linestyle="--",
                    linewidth=0.8,
                    alpha=0.6,
                    zorder=1,
                    label="Baseline (0)",
                )
                ax.set_ylim(-0.02, 1.02)
                ax.set_yticks([0.0, 0.333, 0.667, 1.0])
                ax.set_yticklabels(["Low", "Normal", "Moderate", "High"])
            if mode != "threshold":
                ax.set_ylabel("Level (Semantic)")
            else:
                ax.set_ylabel("")
        else:
            ax.axhline(
                0.0,
                color="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.6,
                zorder=1,
                label="Baseline",
            )
            if getattr(cst, "USE_LOG_FOR_VARIATION", True):
                unit_str = "dB"
            elif getattr(cst, "USE_STD_FOR_VARIATION", False):
                unit_str = "Z-score"
            else:
                unit_str = "%"
            ax.set_ylabel(f"Variation ({unit_str})")

            if all_y_vals:
                all_y_arr = np.asarray(all_y_vals, dtype=float)
                y_min = float(all_y_arr.min())
                y_max = float(all_y_arr.max())
                if not clip_enabled:
                    y_min = min(y_min, 0.0)
                y_max = max(y_max, 0.0)
                span = max(y_max - y_min, 0.1)
                padding = max(span * 0.08, 0.2 if unit_str == "dB" else 0.05)
                ax.set_ylim(y_min - padding, y_max + padding)

    def _metric_thresholds(self, metric):
        if metric in self._threshold_cache:
            return self._threshold_cache[metric]

        plot_norm = getattr(cst, "PLOT_NORM", "percentile").lower()

        if plot_norm == "mad":
            mad_source = getattr(cst, "MAD_SOURCE", "baseline").lower()
            values = []
            for task_name, task_data in self.all_tasks_data.items():
                is_bl = self._is_baseline(task_name)
                norm_name = re.sub(r"^\d+_", "", str(task_name).lower())
                valid_cog = getattr(cst, "VALIDATION_TASKS", ["stroop", "sart", "arithmetic"])
                is_cog = is_bl or norm_name in valid_cog or any(t in norm_name for t in valid_cog)

                if mad_source == "baseline" and not is_bl:
                    continue
                elif mad_source == "cognitive" and not is_cog:
                    continue

                payload = task_data["metrics"].get(metric)
                if payload is None:
                    continue
                component = "avg" if "avg" in payload["columns"] else next(iter(payload["columns"]), None)
                series = self._component_values(payload, component) if component else np.array([])
                if series.size:
                    values.extend(series[np.isfinite(series)].tolist())

            data = np.asarray(values, dtype=float)
            data = data[np.isfinite(data)]
            if data.size == 0:
                self._threshold_cache[metric] = None
                return None

            median_m = float(np.median(data))
            mad_val = float(np.median(np.abs(data - median_m)))
            s = max(1.4826 * mad_val, 1e-12)

            points = [
                median_m - 2.0 * s,
                median_m - 1.0 * s,
                median_m + 1.0 * s,
                median_m + 2.0 * s,
            ]
            thresholds = np.asarray(points, dtype=float)
            for index in range(1, len(thresholds)):
                if thresholds[index] <= thresholds[index - 1]:
                    thresholds[index] = thresholds[index - 1] + 1e-6
            self._threshold_cache[metric] = thresholds
            return thresholds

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
                values.extend(series[np.isfinite(series)].tolist())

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
            points = np.percentile(data, [0.0, 33.333, 66.667, 100.0])

        thresholds = np.asarray(points, dtype=float)
        for index in range(1, len(thresholds)):
            if thresholds[index] <= thresholds[index - 1]:
                thresholds[index] = thresholds[index - 1] + 1e-6
        self._threshold_cache[metric] = thresholds
        return thresholds

    @staticmethod
    def _semantic_scale(values, thresholds):
        if thresholds is None or len(thresholds) < 2:
            return values
        return np.interp(values, thresholds, np.linspace(0.0, 1.0, len(thresholds)))

    @staticmethod
    def _discrete_scale(values, thresholds):
        if thresholds is None or len(thresholds) < 2:
            return values
        if getattr(cst, "PLOT_NORM", "percentile").lower() == "mad" and len(thresholds) == 4:
            bin_edges = [thresholds[1], thresholds[2], thresholds[3]]
            idx = np.digitize(values, bin_edges)
            level_values = np.array([0.0, 0.333, 0.667, 1.0])
            idx_clamped = np.clip(idx, 0, len(level_values) - 1)
            return level_values[idx_clamped]

        bin_edges = thresholds[1:-1]
        idx = np.digitize(values, bin_edges)
        level_values = np.linspace(0.0, 1.0, len(bin_edges) + 1)
        idx_clamped = np.clip(idx, 0, len(level_values) - 1)
        return level_values[idx_clamped]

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
    def _plot_smooth_line(ax, x, y, **kwargs):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if not np.any(valid):
            return

        x_val = x[valid]
        y_val = y[valid]

        if getattr(cst, "INTERPOLATE_GRAPHS", True) and len(x_val) >= 4:
            try:
                from scipy.interpolate import PchipInterpolator

                dx = np.diff(x_val)
                if np.all(dx > 0):
                    pchip = PchipInterpolator(x_val, y_val)
                    num_pts = max(len(x_val) * 8, 300)
                    xs = np.linspace(x_val[0], x_val[-1], num_pts)
                    ys = pchip(xs)
                    ax.plot(xs, ys, **kwargs)
                    return
            except Exception:
                pass

        ax.plot(x, y, **kwargs)

    @staticmethod
    def _plot_segmented_primary_curve(ax, x, y, dirty_intervals, t_global_start, mode, thresholds, kwargs):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        if not dirty_intervals or len(x_arr) == 0:
            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(x_arr, y_arr)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                MetricPlotter._plot_smooth_line(ax, x_arr, y_arr, **kwargs)
            return

        rel_dirty = []
        for s_abs, e_abs in dirty_intervals:
            s_rel = s_abs - t_global_start if t_global_start is not None else s_abs
            e_rel = e_abs - t_global_start if t_global_start is not None else e_abs
            rel_dirty.append((s_rel, e_rel))

        is_dirty = np.zeros(len(x_arr), dtype=bool)
        for s_rel, e_rel in rel_dirty:
            is_dirty |= (x_arr >= s_rel) & (x_arr <= e_rel)

        label_used = False
        i = 0
        n = len(x_arr)
        while i < n:
            start_idx = i
            current_status = is_dirty[i]
            while i < n and is_dirty[i] == current_status:
                i += 1
            end_idx = min(i + 1, n)

            seg_x = x_arr[start_idx:end_idx]
            seg_y = y_arr[start_idx:end_idx]

            seg_kwargs = kwargs.copy()
            if label_used:
                seg_kwargs["label"] = "_nolegend_"
            else:
                label_used = True

            if current_status:
                seg_kwargs["linestyle"] = kwargs.get("linestyle", "-")
                seg_kwargs["alpha"] = 0.6
            else:
                seg_kwargs["linestyle"] = kwargs.get("linestyle", "-")
                seg_kwargs["alpha"] = kwargs.get("alpha", 1.0)

            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(seg_x, seg_y)
                ax.step(x_plot, y_plot, where="post", **seg_kwargs)
            else:
                MetricPlotter._plot_smooth_line(ax, seg_x, seg_y, **seg_kwargs)

    @staticmethod
    def _plot_segmented_secondary_curve(ax, x, y, dirty_intervals, t_global_start, mode, thresholds, kwargs):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        if not dirty_intervals or len(x_arr) == 0:
            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(x_arr, y_arr)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                MetricPlotter._plot_smooth_line(ax, x_arr, y_arr, **kwargs)
            return

        reject_thresh = float(getattr(cst, "EQ_REJECT_THRESH", 50.0))
        if reject_thresh <= 50.0:
            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(x_arr, y_arr)
                ax.step(x_plot, y_plot, where="post", **kwargs)
            else:
                MetricPlotter._plot_smooth_line(ax, x_arr, y_arr, **kwargs)
            return

        rel_dirty = []
        for s_abs, e_abs in dirty_intervals:
            s_rel = s_abs - t_global_start if t_global_start is not None else s_abs
            e_rel = e_abs - t_global_start if t_global_start is not None else e_abs
            rel_dirty.append((s_rel, e_rel))

        is_dirty = np.zeros(len(x_arr), dtype=bool)
        for s_rel, e_rel in rel_dirty:
            is_dirty |= (x_arr >= s_rel) & (x_arr <= e_rel)

        label_used = False
        i = 0
        n = len(x_arr)
        while i < n:
            start_idx = i
            current_status = is_dirty[i]
            while i < n and is_dirty[i] == current_status:
                i += 1
            end_idx = min(i, n)

            # Quando la curva main è tratteggiata (dirty), le curve in background NON compaiono
            if current_status:
                continue

            seg_x = x_arr[start_idx:end_idx]
            seg_y = y_arr[start_idx:end_idx]
            if len(seg_x) == 0:
                continue

            seg_kwargs = kwargs.copy()
            if label_used:
                seg_kwargs["label"] = "_nolegend_"
            else:
                label_used = True

            if mode == "discrete" and thresholds is not None:
                x_plot, y_plot = _extend_step(seg_x, seg_y)
                ax.step(x_plot, y_plot, where="post", **seg_kwargs)
            else:
                MetricPlotter._plot_smooth_line(ax, seg_x, seg_y, **seg_kwargs)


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
            ax.legend(unique_handles, unique_labels, loc="upper right", fontsize="small", ncol=min(len(unique_handles), 4), framealpha=0.6)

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
            if plt.get_backend().lower() == "agg":
                plt.close(fig)
            else:
                plt.show()
                plt.close(fig)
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
