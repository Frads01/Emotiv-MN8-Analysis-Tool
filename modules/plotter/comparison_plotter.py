"""Overlay plots of EEG metrics, Emotiv PM indexes and TSception predictions."""

import os

from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import add_plot_tooltips
import shutil
import re
import glob

from .utils import _extend_step, plot_smooth_line
from ..logging_utils import debug, warning
from .results_paths import (
    confidence_color,
    numeric_time,
    resolve_results_session_dir,
    result_kind,
    task_result_candidates,
    time_formatter,
)


class ComparisonPlotter:
    """Overlay of EEG metric curves, Emotiv PM indexes and network predictions.

    Draws them on a common time axis, with the task intervals, the behavioral
    results (correct/wrong/timeout trials, NextMind trials) and the baseline
    reference, and saves the figures under ``FULL_RECORD/PLOTS/comparison``.

    Args:
        save_dir: output folder; derived from ``base_dir`` if not given.
        analysis_corr_dir: folder of the correlation analysis (kept for
            callers, not used for the output path).
        base_dir: session folder in ``RECORDS/`` or ``RESULTS/``.
        reset_dir: if True, delete the old ``comparison`` and
            ``statistic_plots`` folders first.
        show_norm: plot the normalized (``_norm``) curves instead of the raw ones.
    """

    NEXTMIND_STATUS_COLORS = {
        "success": "green",
        "timeout": "blue",
        "aborted": "red",
    }

    def __init__(self, save_dir=None, analysis_corr_dir=None, base_dir=None, reset_dir=False, show_norm=True):
        self.analysis_corr_dir = analysis_corr_dir
        self.base_dir = base_dir
        self.show_norm = show_norm
        self._last_curve_fig = None
        self._last_window_geometry = None
        self._task_result_cache = {}
        self._warned_missing_task_results = set()

        if save_dir:
            self.save_dir = save_dir
            self.plots_root = os.path.dirname(save_dir)
        elif base_dir:
            results_base = self._resolve_results_session_dir(base_dir) or base_dir
            self.plots_root = os.path.join(results_base, 'FULL_RECORD', 'PLOTS')
            self.save_dir = os.path.join(self.plots_root, 'comparison')
        else:
            self.plots_root = 'PLOTS'
            self.save_dir = os.path.join(self.plots_root, 'comparison')

        if reset_dir and self.plots_root and os.path.isdir(self.plots_root):
            # Only remove comparison and old statistic_plots, keep metrics and other dirs
            for sub in ('comparison', 'statistic_plots'):
                p = os.path.join(self.plots_root, sub)
                if os.path.isdir(p):
                    shutil.rmtree(p)

        os.makedirs(self.save_dir, exist_ok=True)
        self._baseline_reference_stats = self._load_baseline_reference_stats()
        

    def _metric_display_name(self, metric_key: str) -> str:
        """Display name (Stress, Attention, Load) of a metric or ratio key."""
        mapping = {
            'bar': 'Stress',
            'ei': 'Attention',
            'tli': 'Load',
            'stress': 'Stress',
            'att': 'Attention',
            'load': 'Load'
        }
        return mapping.get(metric_key, metric_key.upper())

    def _capture_window_geometry(self, fig):
        """Remember the size and position of the figure window."""
        if fig is None:
            return
        try:
            manager = getattr(fig.canvas, 'manager', None)
            window = getattr(manager, 'window', None)
            if window is not None and hasattr(window, 'wm_geometry'):
                self._last_window_geometry = window.wm_geometry()
        except Exception as e:
            debug(f"could not read the window geometry: {e}")

    def _apply_window_geometry(self, fig):
        """Restore the remembered window size and position on a new figure."""
        if fig is None or not self._last_window_geometry:
            return
        try:
            manager = getattr(fig.canvas, 'manager', None)
            window = getattr(manager, 'window', None)
            if window is not None and hasattr(window, 'wm_geometry'):
                window.wm_geometry(self._last_window_geometry)
        except Exception as e:
            debug(f"could not restore the window geometry: {e}")

    def _bind_window_geometry_tracking(self, fig):
        """Capture the window geometry when the figure is closed."""
        if fig is None:
            return
        try:
            fig.canvas.mpl_connect('close_event', lambda event: self._capture_window_geometry(event.canvas.figure))
        except Exception as e:
            debug(f"could not hook the window geometry tracking: {e}")

    # The implementations of these helpers live in results_paths.py, shared
    # with DataLoader and MetricPlotter. They are kept here as static methods
    # so that the class interface does not change.
    _resolve_results_session_dir = staticmethod(resolve_results_session_dir)

    @staticmethod
    def _resolve_records_session_dir(results_session_dir: str | None) -> str | None:
        """Inverse of ``resolve_results_session_dir``: map a ``RESULTS/`` path to ``RECORDS/``."""
        if not results_session_dir:
            return results_session_dir

        norm_path = os.path.normpath(results_session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]

        for i, part in enumerate(parts):
            if part.lower() == 'results':
                parts[i] = 'RECORDS'
                mapped_tail = os.path.join(*parts) if parts else ''
                if has_root:
                    mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
                return f"{drive}{mapped_tail}" if drive else mapped_tail

        return results_session_dir

    @staticmethod
    def _normalize_task_name(task_name: str | None) -> str:
        """Canonical task token used to look up results (see results_paths.py)."""
        if not task_name:
            return ''
        token = ''.join(ch if ch.isalnum() else '_' for ch in str(task_name).strip().lower()).strip('_')
        token = re.sub(r'^\d+_', '', token)
        token = re.sub(r'_\d+$', '', token)
        compact = token.replace('_', '')
        if 'calibration' in compact or 'calibrazione' in compact:
            return 'nextmind_calibration'
        if 'vise' in compact:
            return 'vise_challenge'
        if 'nextmind' in compact:
            return 'nextmind'
        if 'stroop' in token:
            return 'stroop'
        if 'sart' in token:
            return 'sart'
        if 'arith' in token:
            return 'arithmetic'
        return token

    def _load_baseline_reference_stats(self):
        """Read the ``*.baseline_norm`` values of ``baseline_reference_norm.csv``.

        Returns:
            dict | None: ``{column: value}``, or None if the file is missing.
        """
        if not self.base_dir:
            return None

        results_base = self._resolve_results_session_dir(self.base_dir) or self.base_dir
        candidates = [
            os.path.join(results_base, 'baseline_reference', 'baseline_reference_norm.csv'),
            os.path.join(results_base, 'FULL_RECORD_1', 'baseline_reference', 'baseline_reference_norm.csv'),
            os.path.join(results_base, 'FULL_RECORD', 'baseline_reference', 'baseline_reference_norm.csv'),
        ]
        candidates.extend(glob.glob(os.path.join(results_base, 'FULL_RECORD_*', 'baseline_reference', 'baseline_reference_norm.csv')))
        baseline_ref_path = next((p for p in candidates if os.path.isfile(p)), None)

        if not baseline_ref_path:
            return None

        try:
            df_ref = pd.read_csv(baseline_ref_path)
            if df_ref.empty:
                return None

            row = df_ref.iloc[0].to_dict()
            # Load every column ending with .baseline_norm
            return {k: pd.to_numeric(v, errors='coerce') for k, v in row.items() if k.endswith('.baseline_norm')}
        except Exception as e:
            warning(f"Could not load baseline reference stats: {e}")
            return None

    def _get_baseline_value(self, key: str) -> float | None:
        """Return the baseline value of a canonical key, or None if missing.

        The key has the form ``<prefix>.<metric>.<channel>.<dimension>.<suffix>``,
        for example ``ratio.tli.avg.load.baseline_norm``.
        """
        baseline_ref = self._baseline_reference_stats or {}
        value = baseline_ref.get(key)
        if value is None or not np.isfinite(float(value)):
            return None
        return float(value)

    def load_analysis_settings(self) -> str:
        """Return the analysis settings saved in the RESULTS folder of the subject.

        ``analysis_settings.json`` is preferred; the older
        ``analysis_settings.txt`` is read if the JSON is missing. Returns an
        empty string if neither exists.
        """
        if not self.base_dir:
            return ""
        try:
            results_base = self._resolve_results_session_dir(self.base_dir) or self.base_dir
            settings_json = os.path.join(results_base, "analysis_settings.json")
            if os.path.isfile(settings_json):
                import json
                with open(settings_json, "r", encoding="utf-8") as f:
                    return json.dumps(json.load(f), indent=2)
            settings_path = os.path.join(results_base, "analysis_settings.txt")
            if os.path.isfile(settings_path):
                with open(settings_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
        except Exception as e:
            print(f"[ComparisonPlotter] Could not load analysis_settings: {e}")
        return ""

    def _load_task_results(self, task_name: str):
        """Load (and cache) the behavioral results file of a task, or None."""
        task_norm = self._normalize_task_name(task_name)
        if task_norm in self._task_result_cache:
            return self._task_result_cache[task_norm]

        records_base = self._resolve_records_session_dir(self.base_dir) if self.base_dir else None
        if not records_base:
            self._task_result_cache[task_norm] = None
            return None

        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(records_base)

        path = None
        for fld in folders:
            for filename in self._task_result_candidates(task_norm):
                cand_path = os.path.join(fld, filename)
                if os.path.isfile(cand_path):
                    path = cand_path
                    break
            if path:
                break

        if path is None:
            if task_norm not in self._warned_missing_task_results:
                warning(f"Task results not found for: {task_norm}")
                self._warned_missing_task_results.add(task_norm)
            self._task_result_cache[task_norm] = None
            return None

        try:
            df = pd.read_csv(path)
        except Exception as e:
            warning(f"Could not load task results {os.path.basename(path)}: {e}")
            df = None

        self._task_result_cache[task_norm] = df
        return df

    @staticmethod
    def _task_result_candidates(task_name: str) -> list[str]:
        """File names that may hold the results of a task (see results_paths.py)."""
        # The normalization stays the one of this class: the results_paths.py
        # docstring explains why the two versions are not merged.
        return task_result_candidates(
            task_name, ComparisonPlotter._normalize_task_name(task_name))

    def _get_task_marker_bounds(self, task_name: str | None):
        """Return the ``(timestamp_start, timestamp_end)`` intervals of a task from the validated markers.

        Markers are validated and selected with the same protocol as the
        pipeline (``DataManager``). For split trials (``..._2``) only that
        trial is returned. None if nothing matches.
        """
        task_norm = self._normalize_task_name(task_name)
        if not task_norm or not self.base_dir:
            return None

        records_dir = self._resolve_records_session_dir(self.base_dir) or self.base_dir
        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(records_dir)

        records_markers = []
        for r_idx, fld in enumerate(folders):
            m_files = glob.glob(os.path.join(fld, '*_intervalMarker.csv'))
            if not m_files:
                m_files = glob.glob(os.path.join(fld, '**', '*_intervalMarker.csv'), recursive=True)
            if not m_files:
                continue
            try:
                df_cur = pd.read_csv(m_files[0])
                s_ts = float(df_cur.iloc[0]['timestamp']) if not df_cur.empty and 'timestamp' in df_cur.columns else None
                cur_valid = []
                for _, row in df_cur.iterrows():
                    ok, _ = DataManager.is_marker_valid(row.to_dict(), session_start_ts=s_ts, record_dir=fld)
                    if ok:
                        cur_valid.append(row.to_dict())
                records_markers.append((r_idx, fld, cur_valid))
            except Exception as e:
                warning(f"could not read the marker CSV for the task bounds: {e}")

        if not records_markers:
            return None

        bl_tuple, tasks = DataManager.filter_and_select_subject_markers(records_markers)

        def _bounds_from_dict(m, is_bl=False):
            ts = float(m.get('timestamp', 0))
            dur = float(m.get('duration', 0))
            return ts, ts + max(0.0, dur)

        if task_norm == 'baseline':
            return [_bounds_from_dict(bl_tuple[1], is_bl=True)]

        trial_match = re.search(r'_(\d+)$', str(task_name))
        t_idx = int(trial_match.group(1)) - 1 if trial_match else None

        if 'calibration' in task_norm:
            calib_tasks = [t for _, t in tasks if 'calibration' in str(t.get('type', '')).lower()]
            if t_idx is not None:
                if 0 <= t_idx < len(calib_tasks):
                    return [_bounds_from_dict(calib_tasks[t_idx])]
                return None
            return [_bounds_from_dict(t) for t in calib_tasks] if calib_tasks else None

        if 'vise' in task_norm:
            vise_tasks = [t for _, t in tasks if 'vise' in str(t.get('type', '')).lower()]
            if t_idx is not None:
                if 0 <= t_idx < len(vise_tasks):
                    return [_bounds_from_dict(vise_tasks[t_idx])]
                return None
            return [_bounds_from_dict(t) for t in vise_tasks] if vise_tasks else None

        if task_norm == 'nextmind':
            nm_tasks = [t for _, t in tasks if any(k in str(t.get('type', '')).lower() for k in ('calibration', 'vise', 'nextmind'))]
            return [_bounds_from_dict(t) for t in nm_tasks] if nm_tasks else None

        for _, t in tasks:
            t_type = self._normalize_task_name(str(t.get('type', '')))
            if task_norm == t_type:
                return [_bounds_from_dict(t)]

        return None

    @staticmethod
    def _bounds_mask(values, task_bounds):
        """Boolean mask of ``values`` inside the outer task bounds (all True if none)."""
        bounds = task_bounds or []
        if not bounds:
            return pd.Series(True, index=values.index)
        t_start, t_end = ComparisonPlotter._outer_bounds(bounds)
        if t_start is None or t_end is None:
            return pd.Series(True, index=values.index)
        return (values >= t_start) & (values <= t_end)

    @staticmethod
    def _outer_bounds(task_bounds):
        """Earliest start and latest end of a list of intervals, or ``(None, None)``."""
        bounds = task_bounds or []
        if not bounds:
            return None, None
        return min(start for start, _ in bounds), max(end for _, end in bounds)

    @staticmethod
    def _plot_task_results_errors(ax, df, t_global_start):
        """Shade the trials of the behavioral results on the plot.

        Cognitive tests: green for correct, blue for timeout, red for wrong.
        NextMind files are delegated to the dedicated helpers. Times are
        shifted by ``t_global_start`` when given.
        """
        if df is None or df.empty:
            return

        result_kind = ComparisonPlotter._result_kind(df)
        if result_kind == 'nextmind_calibration':
            ComparisonPlotter._plot_nextmind_calibration_results(ax, df, t_global_start)
            return
        if result_kind == 'nextmind':
            ComparisonPlotter._plot_nextmind_results(ax, df, t_global_start)
            return

        for _, row in df.iterrows():
            is_correct = ComparisonPlotter._as_bool(row.get('isCorrect', False))
            is_timeout = ComparisonPlotter._as_bool(row.get('isTimeout', False))

            onset_raw = row.get('onsetTime', row.get('responseTime'))
            response_raw = row.get('responseTime')
            onset = pd.to_numeric(onset_raw, errors='coerce')
            response = pd.to_numeric(response_raw, errors='coerce')
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            color = 'green' if is_correct else 'blue' if is_timeout else 'red'
            start, end = sorted((float(onset), float(response)))
            ax.axvspan(start, end, alpha=0.1, color=color, zorder=0)

    _result_kind = staticmethod(result_kind)

    @staticmethod
    def _plot_nextmind_calibration_results(ax, df, t_global_start):
        """Shade the NextMind calibration trials and mark the max-confidence instants."""
        has_label_interval = False
        has_label_confidence = False

        for _, row in df.iterrows():
            onset = ComparisonPlotter._numeric_time(row, 'effectiveOnsetTime', fallback='onsetTime')
            response = ComparisonPlotter._numeric_time(row, 'responseTime')
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            start, end = sorted((float(onset), float(response)))
            interval_label = 'NextMind calibration trial' if not has_label_interval else '_nolegend_'
            ax.axvspan(start, end, color='gray', alpha=0.1, zorder=0, label=interval_label)
            has_label_interval = True

            confidence_time = ComparisonPlotter._numeric_time(row, 'maxConfidenceTime')
            if not np.isfinite(confidence_time):
                continue
            if t_global_start is not None:
                confidence_time -= t_global_start

            confidence = pd.to_numeric(row.get('maxConfidence'), errors='coerce')
            confidence_label = 'Max confidence' if not has_label_confidence else '_nolegend_'
            ax.axvline(
                float(confidence_time),
                color=ComparisonPlotter._confidence_color(confidence),
                linestyle='-',
                linewidth=1.2,
                alpha=0.75,
                zorder=1,
                label=confidence_label,
            )
            has_label_confidence = True

    @staticmethod
    def _plot_nextmind_results(ax, df, t_global_start):
        """Shade the NextMind trials, colored by completion status."""
        labels_seen = set()

        for _, row in df.iterrows():
            onset = ComparisonPlotter._numeric_time(row, 'onsetTime', fallback='responseTime')
            response = ComparisonPlotter._numeric_time(row, 'responseTime')
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            status = str(row.get('completionStatus', '')).strip()
            color = ComparisonPlotter.NEXTMIND_STATUS_COLORS.get(status.lower(), 'gray')
            action = str(row.get('action', '')).strip()
            label = f'{action} ({status})' if action and status else action or status or 'NextMind trial'
            legend_label = label if label not in labels_seen else '_nolegend_'
            labels_seen.add(label)

            start, end = sorted((float(onset), float(response)))
            ax.axvspan(start, end, alpha=0.1, color=color, zorder=0, label=legend_label)

    _numeric_time = staticmethod(numeric_time)

    _confidence_color = staticmethod(confidence_color)

    @staticmethod
    def _as_bool(value):
        """Interpret booleans and strings such as ``"yes"``/``"1"`` as a bool."""
        if isinstance(value, str):
            return value.strip().lower() in {'true', '1', 'yes', 'y'}
        return bool(value)

    def _plot_nextmind_marker_intervals(self, ax, t_global_start):
        """Shade the marker intervals of the calibration (gray) and Vise Challenge (gold) tasks."""
        if not self.base_dir:
            return
        records_dir = self._resolve_records_session_dir(self.base_dir) or self.base_dir
        marker_files = glob.glob(os.path.join(records_dir, '*_intervalMarker.csv'))
        if not marker_files:
            marker_files = glob.glob(os.path.join(records_dir, '**', '*_intervalMarker.csv'), recursive=True)
        if not marker_files:
            return

        try:
            df_marker = pd.read_csv(marker_files[0])
        except Exception as e:
            warning(f"could not read the marker file {marker_files[0]}, "
                    f"the task labels are not shown: {e}")
            return

        has_cal_label = False
        has_vise_label = False

        for _, row in df_marker.iterrows():
            m_type = str(row.get('type', '')).lower()
            ts = pd.to_numeric(row.get('timestamp'), errors='coerce')
            dur = pd.to_numeric(row.get('duration'), errors='coerce')
            if not np.isfinite(ts) or not np.isfinite(dur):
                continue

            start = float(ts)
            end = start + float(dur)
            if t_global_start is not None:
                start -= t_global_start
                end -= t_global_start

            if 'calibration' in m_type or 'calibrazione' in m_type:
                label = 'Calibrazione' if not has_cal_label else '_nolegend_'
                ax.axvspan(start, end, color='#808080', alpha=0.15, zorder=0, label=label)
                has_cal_label = True
            elif 'vise' in m_type:
                label = 'Vise Challenge' if not has_vise_label else '_nolegend_'
                ax.axvspan(start, end, color='#F1C40F', alpha=0.15, zorder=0, label=label)
                has_vise_label = True

    @staticmethod
    def _find_raw_eeg_file(records_dir: str | None) -> str | None:
        """Return the raw Emotiv EEG export of a recording folder, or None.

        Marker, results, settings and normalized files are skipped.
        """
        if not records_dir or not os.path.isdir(records_dir):
            return None
        candidates = (
            glob.glob(os.path.join(records_dir, "*.pm.bp.fe.csv")) +
            glob.glob(os.path.join(records_dir, "*.pm.bp.csv")) +
            glob.glob(os.path.join(records_dir, "*_record.csv")) +
            glob.glob(os.path.join(records_dir, "*.csv")) +
            glob.glob(os.path.join(records_dir, "**", "*.pm.bp.fe.csv"), recursive=True) +
            glob.glob(os.path.join(records_dir, "**", "*.pm.bp.csv"), recursive=True) +
            glob.glob(os.path.join(records_dir, "**", "*.csv"), recursive=True)
        )
        for f in candidates:
            name_lower = os.path.basename(f).lower()
            if any(name_lower.endswith(s) for s in ["_intervalmarker.csv", "_results.csv", "_result.csv", "_info.csv", "_settings.csv", ".nohead.csv", "_norm.csv", "_norm_global.csv"]):
                continue
            return f
        return None

    @staticmethod
    def _load_raw_eeg_df(raw_file: str | None) -> pd.DataFrame | None:
        """Read a raw Emotiv CSV (skipping the title line) with a ``Timestamp`` column."""
        if not raw_file or not os.path.isfile(raw_file):
            return None
        try:
            with open(raw_file, "r", encoding="utf-8", errors="ignore") as fp:
                first_line = fp.readline()
            skip = 1 if first_line.strip().startswith("title:") or "timestamp:" in first_line.lower() else 0
            df = pd.read_csv(raw_file, skiprows=skip, low_memory=False)
            time_col = "Timestamp" if "Timestamp" in df.columns else ("OriginalTimestamp" if "OriginalTimestamp" in df.columns else None)
            if time_col and time_col != "Timestamp":
                df["Timestamp"] = df[time_col]
            return df
        except Exception as e:
            print(f"[plotter] Error reading the raw file {raw_file}: {e}")
            return None

    @staticmethod
    def _curve_metric_from_filename(filename):
        """Ratio key (tli, bar, ei) matching a load/stress/attention file name, or None."""
        fname = os.path.basename(filename).lower()
        if 'load' in fname:
            return 'tli'
        if 'stress' in fname:
            return 'bar'
        if 'attention' in fname:
            return 'ei'
        return None

    def _apply_trend(self, x, y, method, ssa_components=2):
        """Return the trend of ``y`` for the method chosen in the GUI.

        ``"Originale"`` returns the data unchanged, ``"Regressione"`` a
        degree-4 polynomial fit; the other methods are handled below. The
        input is returned unchanged with fewer than 3 points or on failure.
        """
        if not method or method == "Originale":
            return y
        if len(y) < 3:
            return y
        import numpy as np
        if method == "Regressione":
            try:
                coeffs = np.polyfit(x, y, 4)
                return np.polyval(coeffs, x)
            except Exception as e:
                warning(f"degree-4 regression failed, drawing the raw curve "
                        f"without smoothing: {e}")
                return y
        elif method == "Singular Spectrum Analysis (SSA)":
            try:
                N = len(y)
                L = max(2, min(N // 6, 8))
                K = N - L + 1
                X = np.column_stack([y[i:i+L] for i in range(K)])
                U, s, Vt = np.linalg.svd(X, full_matrices=False)
                recon = np.zeros((L, K))
                for i in range(min(ssa_components, len(s))):
                    recon += s[i] * np.outer(U[:, i], Vt[i, :])
                X0 = recon
                g = np.zeros(N)
                count = np.zeros(N)
                for i in range(L):
                    for j in range(K):
                        g[i + j] += X0[i, j]
                        count[i + j] += 1
                return g / count
            except Exception as e:
                print(f"[Trend SSA Error] {e}")
                return y
        return y

    def plot_curve_comparison(self, eeg_norm_global_files, emotiv_path=None, network_path=None, selected_series=None, embedded_ax=None, embedded_fig=None, trend_method=None, show_original_bg=False, ssa_components=2, show_baseline=True, trend_pm=False, prob_class_1=False, task_name=None, show_norm=None):
        """Draw the comparison plot of the selected EEG curves, Emotiv PM and network predictions.

        All series are aligned on absolute Unix timestamps, restricted to the
        task interval and shown on an MM:SS axis relative to the task start.
        EEG curves go on the main axis; PM indexes and discrete or probability
        network outputs go on a secondary axis. Behavioral trials or NextMind
        intervals are shaded in the background.

        Args:
            eeg_norm_global_files: metric CSV files (load/stress/attention) of
                the task; swapped for their ``_norm``/raw sibling according to
                ``show_norm``.
            emotiv_path: unused, kept for call-site compatibility.
            network_path: optional ``{dataset: inference CSV}``, used when the
                metric files have no ``tsc.*`` columns.
            selected_series: per metric key (``tli``, ``bar``, ``ei``) the
                ``bands``, ``ratios``, ``pm_fields`` and ``network`` series to
                draw, plus an optional ``eeg_quality`` list; a default
                selection is used if None.
            embedded_ax, embedded_fig: draw into an existing (Tk-embedded)
                figure instead of a new window.
            trend_method: trend applied to the curves (see :meth:`_apply_trend`).
            show_original_bg: also draw the original curve, faded, behind the trend.
            ssa_components: number of SSA components for the SSA trend.
            show_baseline: draw the baseline reference as a horizontal line.
            trend_pm: apply the trend also to the scaled PM curves.
            prob_class_1: draw the network probability instead of the class.
            task_name: task name, used for bounds, results and title.
            show_norm: overrides the instance setting.

        Returns:
            The mplcursors cursor of the tooltips, or None if nothing was drawn.
        """
        import pandas as pd
        import numpy as np

        if show_norm is None:
            show_norm = getattr(self, 'show_norm', True)

        # Resolve files according to show_norm
        resolved_files = []
        for fp in eeg_norm_global_files:
            if not show_norm and fp.lower().endswith('_norm.csv'):
                raw_cand = re.sub(r'_norm\.csv$', '.csv', fp, flags=re.IGNORECASE)
                resolved_files.append(raw_cand if os.path.isfile(raw_cand) else fp)
            elif show_norm and not fp.lower().endswith('_norm.csv'):
                norm_cand = re.sub(r'\.csv$', '_norm.csv', fp, flags=re.IGNORECASE)
                resolved_files.append(norm_cand if os.path.isfile(norm_cand) else fp)
            else:
                resolved_files.append(fp)
        eeg_norm_global_files = resolved_files

        # Accumulate in lists and concat once per metric after the loop:
        # concatenating at every iteration would copy the whole frame each time.
        eeg_frames = {}
        t0, t1 = None, None
        t_global_start = None
        task_name = task_name or "Task"
        task_bounds = self._get_task_marker_bounds(task_name)

        # Load the EEG data
        for fpath in eeg_norm_global_files:
            try:
                df = pd.read_csv(fpath)
            except Exception as e:
                warning(f"could not read the EEG CSV {os.path.basename(fpath)}: {e}")
                continue

            if df.empty or 'start_timestamp' not in df.columns:
                continue

            if task_bounds is not None:
                ts_abs = pd.to_numeric(df['start_timestamp'], errors='coerce')
                df = df[self._bounds_mask(ts_abs, task_bounds)].copy()
                if df.empty:
                    continue

            # Identify the task
            if task_name == "Task":
                path_parts = fpath.split(os.sep)
                if "ANALYSIS_RES" in path_parts:
                    idx = path_parts.index("ANALYSIS_RES")
                    if idx + 1 < len(path_parts):
                        task_name = path_parts[idx + 1]
                else:
                    task_name = os.path.basename(os.path.dirname(fpath))

            metric_key = self._curve_metric_from_filename(fpath)
            if not metric_key:
                continue

            eeg_frames.setdefault(metric_key, []).append(df)

        eeg_dfs = {
            mk: (frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True))
            for mk, frames in eeg_frames.items()
        }

        for mk in list(eeg_dfs.keys()):
            if not eeg_dfs[mk].empty and 'start_timestamp' in eeg_dfs[mk].columns:
                eeg_dfs[mk] = eeg_dfs[mk].sort_values('start_timestamp').reset_index(drop=True)
                if t_global_start is None and 'start_timestamp_rel' in eeg_dfs[mk].columns:
                    t_global_start = (eeg_dfs[mk]['start_timestamp'] - eeg_dfs[mk]['start_timestamp_rel']).iloc[0]

        for mk, df_m in eeg_dfs.items():
            cur_t0 = pd.to_numeric(df_m['start_timestamp'], errors='coerce').min()
            cur_t1 = pd.to_numeric(df_m['start_timestamp'], errors='coerce').max()
            if t_global_start is not None:
                cur_t0 -= t_global_start
                cur_t1 -= t_global_start
            if pd.notna(cur_t0) and (t0 is None or cur_t0 < t0):
                t0 = cur_t0
            if pd.notna(cur_t1) and (t1 is None or cur_t1 > t1):
                t1 = cur_t1

        if not eeg_dfs or t0 is None or t_global_start is None:
            warning("no valid EEG data found for the plot")
            return

        # Load the network outputs, preferring the tsc series already merged into the EEG frames
        net_frames = {}
        for ds_key, m_key, lbl_hi, lbl_lo in (('stew', 'tli', 'HighMWL', 'LowMWL'), ('msd', 'bar', 'Stress', 'Relax')):
            df_m = eeg_dfs.get(m_key)
            if df_m is not None and isinstance(df_m, pd.DataFrame):
                col_tsc = next((c for c in [f"tsc.{ds_key}.scaled", f"tsc.{ds_key}.smoothed"] if c in df_m.columns), None)
                if col_tsc:
                    ts_col = 'start_timestamp' if 'start_timestamp' in df_m.columns else ('Timestamp' if 'Timestamp' in df_m.columns else None)
                    if ts_col:
                        vals = pd.to_numeric(df_m[col_tsc], errors='coerce')
                        ts_vals = pd.to_numeric(df_m[ts_col], errors='coerce')
                        preds = (vals >= 0.5).astype(int)
                        labels = preds.map({1: lbl_hi, 0: lbl_lo})
                        net_frames[ds_key] = pd.DataFrame({
                            'timestamp': ts_vals,
                            'PROB_CLASS_1': vals,
                            'PREDICTION': preds,
                            'LABEL': labels,
                        })

        if isinstance(network_path, dict):
            for ds_key in ('sam40', 'stew', 'msd'):
                if ds_key not in net_frames:
                    ds_path = network_path.get(ds_key)
                    if ds_path and os.path.isfile(ds_path):
                        try:
                            net_frames[ds_key] = pd.read_csv(ds_path)
                        except Exception as e:
                            print(f"[plotter] Error reading the network file {os.path.basename(ds_path)}: {e}")

        selection_default = {
            'tli': {'network': True, 'bands': [], 'ratios': ['ratio.tli.avg'], 'pm_fields': []},
            'bar': {'network': True, 'bands': [], 'ratios': ['ratio.bar.avg'], 'pm_fields': ['pm.stress.scaled', 'pm.stress.smoothed']},
            'ei': {'network': False, 'bands': [], 'ratios': ['ratio.ei.avg'], 'pm_fields': ['pm.attention.scaled', 'pm.attention.smoothed']},
        }
        selection = selected_series if isinstance(selected_series, dict) else selection_default

        if embedded_ax is not None and embedded_fig is not None:
            fig = embedded_fig
            ax = embedded_ax
            ax.clear()
        else:
            if self._last_curve_fig is not None:
                try:
                    if plt.fignum_exists(self._last_curve_fig.number):
                        fig = self._last_curve_fig
                except Exception as e:
                    debug(f"previous figure not reusable, creating a new one: {e}")
                    fig = None

            if fig is None:
                fig, ax = plt.subplots(1, 1, figsize=(10, 5))
                self._last_curve_fig = fig
                self._apply_window_geometry(fig)
                self._bind_window_geometry_tracking(fig)
            else:
                fig.clf()
                ax = fig.add_subplot(1, 1, 1)

        plotted = 0
        all_x = []
        ax_secondary = None
        ax_secondary_mode = None
        discrete_levels_y = [0.0, 0.33, 0.66, 1.0]
        discrete_levels_labels = ['Low', 'Normal', 'Moderate', 'High']
        last_discrete_thr = None
        last_m_key = None

        m_key_to_cat = {'tli': 'load', 'bar': 'stress', 'ei': 'att'}
        lines_for_tooltips = []

        for m_key in ('tli', 'bar', 'ei'):
            metric_selection = selection.get(m_key, {})
            plot_network = metric_selection.get('network', False)
            selected_bands = metric_selection.get('bands', [])
            selected_ratios = metric_selection.get('ratios', [])
            selected_pm_fields = metric_selection.get('pm_fields', [])
            cat = m_key_to_cat.get(m_key, m_key)

            # EEG Ratios
            if selected_ratios and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                ratio_cols = [c for c in selected_ratios if c in df_m.columns]
                if ratio_cols and 'start_timestamp' in df_m.columns:
                    eeg_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                    if t_global_start is not None:
                        eeg_x = eeg_x - t_global_start
                    for col in ratio_cols:
                        eeg_y = pd.to_numeric(df_m[col], errors='coerce').to_numpy()
                        mask = np.isfinite(eeg_x) & np.isfinite(eeg_y)
                        if mask.any():
                            # Baseline suffix for the legend

                            
                            parts = col.split('.')
                            bl_val = None
                            if len(parts) >= 3:
                                bl_suffix_key = "baseline_norm" if show_norm else "baseline"
                                # col is already canonical (ratio.<index>.<channel>):
                                # the key adds the dimension and the suffix.
                                bl_key = f"{col}.{cat}.{bl_suffix_key}"
                                bl_val = self._get_baseline_value(bl_key)

                            bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                            x_vals = eeg_x[mask]
                            y_vals = eeg_y[mask]
                            if trend_method:
                                y_vals = self._apply_trend(x_vals, y_vals, trend_method, ssa_components=ssa_components)
                            line = plot_smooth_line(ax, x_vals, y_vals, linewidth=1.5, label=f'EEG {col}{bl_suffix}')
                            if show_original_bg and trend_method and trend_method != "Originale":
                                plot_smooth_line(ax, x_vals, eeg_y[mask], linestyle='-', linewidth=0.8, alpha=0.4, color=line.get_color(), zorder=line.get_zorder()-1, label='_nolegend_')
                            lines_for_tooltips.append(line)
                            all_x.append(x_vals); plotted += 1
                            
                            if show_baseline and bl_val is not None:
                                ax.axhline(bl_val, color=line.get_color(), linestyle='--', linewidth=0.8, alpha=0.6)

            # EEG Bands
            if selected_bands and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                if 'start_timestamp' in df_m.columns:
                    band_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                    if t_global_start is not None:
                        band_x = band_x - t_global_start
                    for col in selected_bands:
                        if col not in df_m.columns: continue
                        band_y = pd.to_numeric(df_m[col], errors='coerce').to_numpy()
                        mask = np.isfinite(band_x) & np.isfinite(band_y)
                        if mask.any():
                            parts = col.split('.')
                            bl_val = None
                            if len(parts) >= 3:
                                bl_suffix_key = "baseline_norm" if show_norm else "baseline"
                                # col is already canonical (band.<band>.<channel>).
                                bl_key = f"{col}.{cat}.{bl_suffix_key}"
                                bl_val = self._get_baseline_value(bl_key)

                            bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                            x_vals = band_x[mask]
                            y_vals = band_y[mask]
                            if trend_method:
                                y_vals = self._apply_trend(x_vals, y_vals, trend_method, ssa_components=ssa_components)
                            line = plot_smooth_line(ax, x_vals, y_vals, linewidth=1.0, alpha=0.8, label=f'EEG {col}{bl_suffix}')
                            if show_original_bg and trend_method and trend_method != "Originale":
                                plot_smooth_line(ax, x_vals, band_y[mask], linestyle='-', linewidth=0.5, alpha=0.4, color=line.get_color(), zorder=line.get_zorder()-1, label='_nolegend_')
                            lines_for_tooltips.append(line)
                            all_x.append(x_vals); plotted += 1
                            
                            if show_baseline and bl_val is not None:
                                ax.axhline(bl_val, color=line.get_color(), linestyle=':', linewidth=0.8, alpha=0.6)

            # Emotiv PM
            if selected_pm_fields and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                pm_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                if t_global_start is not None:
                    pm_x = pm_x - t_global_start
                for col in selected_pm_fields:
                    actual_col = col
                    if actual_col not in df_m.columns:
                        if not show_norm and (col.endswith('.scaled') or col.endswith('.smoothed')):
                            alt = col.rsplit('.', 1)[0] + '.raw'
                            if alt in df_m.columns:
                                actual_col = alt
                        elif show_norm and col.endswith('.raw'):
                            alt = col.rsplit('.', 1)[0] + '.scaled'
                            if alt in df_m.columns:
                                actual_col = alt
                    if actual_col not in df_m.columns: continue
                    pm_y = pd.to_numeric(df_m[actual_col], errors='coerce').to_numpy()
                    mask = np.isfinite(pm_x) & np.isfinite(pm_y)
                    if mask.any():
                        if ax_secondary is None: ax_secondary = ax.twinx()
                        ax_secondary_mode = 'pm'

                        bl_val = None
                        if 'scaled' not in actual_col:
                            pm_key = 'attention' if 'attention' in actual_col else ('stress' if 'stress' in actual_col else None)
                            if pm_key:
                                bl_suffix_key = "baseline_norm" if show_norm else "baseline"
                                bl_key = f"pm.{pm_key}.{bl_suffix_key}"
                                bl_val = self._get_baseline_value(bl_key)

                        bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                        x_vals = pm_x[mask]
                        y_vals = pm_y[mask]
                        applied_trend = False
                        if trend_method and (trend_pm or not actual_col.endswith('.scaled')):
                            y_vals = self._apply_trend(x_vals, y_vals, trend_method, ssa_components=ssa_components)
                            applied_trend = True
                        pm_color = 'darkgreen' if actual_col.endswith('.scaled') else 'purple'
                        line, = ax_secondary.plot(x_vals, y_vals, linestyle='--', alpha=0.7, 
                                         linewidth=1.0, label=f'PM {actual_col}{bl_suffix}', color=pm_color)
                        if show_original_bg and applied_trend and trend_method != "Originale":
                            ax_secondary.plot(x_vals, pm_y[mask], linestyle='-', linewidth=0.5, alpha=0.4, color=line.get_color(), zorder=line.get_zorder()-1, label='_nolegend_')

                        if show_baseline and bl_val is not None:
                            ax_secondary.axhline(bl_val, color=pm_color, linestyle=':', linewidth=0.8, alpha=0.6)

                        lines_for_tooltips.append(line)
                        all_x.append(x_vals); plotted += 1

            # Direct TSC Neural Inference curves from norm CSVs (.smoothed, .scaled) or raw CSVs (.raw)
            if plot_network and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                tsc_cols = [col for col in (plot_network if isinstance(plot_network, list) else []) if isinstance(col, str) and col.startswith('tsc.')]
                if tsc_cols and 'start_timestamp' in df_m.columns:
                    tsc_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                    if t_global_start is not None:
                        tsc_x = tsc_x - t_global_start
                    for col in tsc_cols:
                        actual_col = col
                        if actual_col not in df_m.columns:
                            if not show_norm and (col.endswith('.scaled') or col.endswith('.smoothed')):
                                alt = col.rsplit('.', 1)[0] + '.raw'
                                if alt in df_m.columns:
                                    actual_col = alt
                            elif show_norm and col.endswith('.raw'):
                                alt = col.rsplit('.', 1)[0] + '.scaled'
                                if alt in df_m.columns:
                                    actual_col = alt
                        if actual_col not in df_m.columns:
                            continue
                        tsc_y = pd.to_numeric(df_m[actual_col], errors='coerce').to_numpy()
                        mask = np.isfinite(tsc_x) & np.isfinite(tsc_y)
                        if mask.any():
                            x_vals = tsc_x[mask]
                            y_vals = tsc_y[mask]
                            col_clean = actual_col.lower()
                            color = '#1f77b4' if 'stew' in col_clean else '#ff7f0e'
                            ls = '-' if col_clean.endswith('.scaled') else ('--' if col_clean.endswith('.smoothed') else ':')
                            line = plot_smooth_line(ax, x_vals, y_vals, linestyle=ls, linewidth=1.5, alpha=0.85, label=f'TSC {actual_col}', color=color)
                            lines_for_tooltips.append(line)
                            all_x.append(x_vals)
                            plotted += 1

            # Neural Network Prediction (SAM40 / fallback)
            if plot_network:
                ds_keys = ['sam40', 'msd'] if m_key == 'bar' else ['stew'] if m_key == 'tli' else []
                if isinstance(plot_network, list):
                    ds_keys = [ds for ds in ds_keys if ds in plot_network]
                for ds_key in ds_keys:
                    df_net = net_frames.get(ds_key)
                    if df_net is not None and not df_net.empty:
                        target_col_name = 'PROB_CLASS_1' if prob_class_1 else 'PREDICTION'
                        pred_col = next((c for c in df_net.columns if c.upper() == target_col_name.upper()), None)
                        if not pred_col and prob_class_1:
                            pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            use_prob = prob_class_1 and (pred_col.upper() == 'PROB_CLASS_1')
                            
                            if not use_prob:
                                if ds_key == 'stew':
                                    unique_preds = [0, 1]
                                    unique_labels = ['LowMWL', 'HighMWL']
                                elif ds_key in ('sam40', 'msd'):
                                    unique_preds = [0, 1]
                                    unique_labels = ['Relax', 'Stress']
                                elif label_col:
                                    df_pairs = df_net[[pred_col, label_col]].dropna().drop_duplicates()
                                    df_pairs[pred_col] = pd.to_numeric(df_pairs[pred_col], errors='coerce')
                                    df_pairs = df_pairs.dropna(subset=[pred_col]).sort_values(by=pred_col)
                                    unique_preds = df_pairs[pred_col].tolist()
                                    unique_labels = df_pairs[label_col].tolist()
                                else:
                                    unique_preds = sorted(df_net[pred_col].dropna().unique())
                                    unique_labels = [f"Class {p}" for p in unique_preds]

                                N = len(unique_preds)
                                discrete_levels_y = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                discrete_levels_labels = unique_labels
                                pred_to_y = {float(pred): y for pred, y in zip(unique_preds, discrete_levels_y)}

                            net_x = pd.to_numeric(df_net['timestamp'], errors='coerce')
                            if t_global_start is not None:
                                net_x = net_x - t_global_start

                            if net_x is not None:
                                xv = net_x.to_numpy(dtype=float)
                                pred_vals = pd.to_numeric(df_net[pred_col], errors='coerce').to_numpy()
                                range_mask = (xv >= t0) & (xv <= t1)
                                xv, pred_vals = xv[range_mask], pred_vals[range_mask]

                                xv_list = []
                                yv_list = []
                                for xi, pv in zip(xv, pred_vals):
                                    if pd.notna(pv):
                                        if use_prob:
                                            xv_list.append(xi)
                                            yv_list.append(float(pv))
                                        elif pv in pred_to_y:
                                            xv_list.append(xi)
                                            yv_list.append(pred_to_y[pv])

                                if xv_list:
                                    if ax_secondary is None: ax_secondary = ax.twinx()
                                    ax_secondary_mode = 'nn_prob' if use_prob else 'nn'
                                    if use_prob:
                                        yv_plot = np.array(yv_list)
                                        applied_trend = False
                                        if trend_method and trend_method != "Originale" and ds_key in ('stew', 'msd'):
                                            yv_plot = self._apply_trend(np.array(xv_list), yv_plot, trend_method, ssa_components=ssa_components)
                                            applied_trend = True
                                        line, = ax_secondary.plot(np.array(xv_list), yv_plot, linewidth=1.0, alpha=0.5,
                                                         color='black', label=f'TSCeption-{ds_key.upper()} (Prob)')
                                        if show_original_bg and applied_trend:
                                            ax_secondary.plot(np.array(xv_list), np.array(yv_list), linestyle='-', linewidth=0.5, alpha=0.4, color=line.get_color(), zorder=line.get_zorder()-1, label='_nolegend_')
                                    else:
                                        dt_last = None
                                        if 'end' in df_net.columns and 'start' in df_net.columns and not df_net.empty:
                                            last_row = df_net.iloc[-1]
                                            dt_last = float(last_row['end']) - float(last_row['start'])
                                        xv_arr, yv_arr = _extend_step(np.array(xv_list), np.array(yv_list), dt=dt_last)
                                        line, = ax_secondary.step(xv_arr, yv_arr, where='post', linewidth=1.0, alpha=0.5,
                                                         color='black', label=f'TSCeption-{ds_key.upper()}')
                                    lines_for_tooltips.append(line)
                                    all_x.append(np.array(xv_list)); plotted += 1

        # EEG Quality
        selected_eq = selection.get('eeg_quality', [])
        if selected_eq:
            records_dir = self._resolve_records_session_dir(self.base_dir) or self.base_dir
            raw_file = self._find_raw_eeg_file(records_dir)
            if raw_file:
                try:
                    df_raw = self._load_raw_eeg_df(raw_file)
                    if df_raw is not None and not df_raw.empty and 'Timestamp' in df_raw.columns:
                        t_start, t_end = self._outer_bounds(task_bounds) if task_bounds is not None else (None, None)
                        if (t_start is None or t_end is None) and t_global_start is not None and t0 is not None and t1 is not None:
                            t_start = t_global_start + t0
                            t_end = t_global_start + t1

                        if t_start is not None and t_end is not None:
                            raw_ts = pd.to_numeric(df_raw['Timestamp'], errors='coerce')
                            mask_raw = self._bounds_mask(raw_ts, task_bounds) if task_bounds is not None else (raw_ts >= t_start) & (raw_ts <= t_end)
                            df_task_raw = df_raw[mask_raw].copy()

                            if not df_task_raw.empty:
                                for col in selected_eq:
                                    matched_col = next((c for c in df_task_raw.columns if c.lower() == col.lower()), None)
                                    if matched_col:
                                        vals = pd.to_numeric(df_task_raw[matched_col], errors='coerce')
                                        if col.upper() == 'EQ.OVERALL':
                                            y_vals = vals / 100.0
                                        else:
                                            y_vals = np.where(vals > 4.0, vals / 100.0, vals / 4.0)

                                        x_vals = pd.to_numeric(df_task_raw['Timestamp'], errors='coerce').to_numpy()
                                        if t_global_start is not None:
                                            x_vals = x_vals - t_global_start

                                        mask_finite = np.isfinite(x_vals) & np.isfinite(y_vals)
                                        if mask_finite.any():
                                            xv = x_vals[mask_finite]
                                            yv = y_vals[mask_finite]
                                            line = plot_smooth_line(ax, xv, yv,
                                                            linestyle='--', linewidth=1.0,
                                                            alpha=0.7, label=f'EEG {col}')
                                            lines_for_tooltips.append(line)
                                            all_x.append(xv)
                                            plotted += 1

                                            if t0 is None or x_vals[mask_finite].min() < t0:
                                                t0 = x_vals[mask_finite].min()
                                            if t1 is None or x_vals[mask_finite].max() > t1:
                                                t1 = x_vals[mask_finite].max()
                except Exception as e:
                    print(f"[plotter] Error loading or plotting the EEG quality: {e}")

        if plotted == 0:
            print("[plotter] No curve selected or available."); return

        cursor = add_plot_tooltips(lines_for_tooltips, t_global_start=0)

        # Axes setup
        if show_norm:
            if last_discrete_thr:
                it = sorted(last_discrete_thr.items(), key=lambda x: x[1])
                ticks = np.linspace(0.0, 1.0, len(it))
                ax.set_yticks(ticks)
                ax.set_yticklabels([f'{k.capitalize()} {self._metric_display_name(last_m_key)}' for k, _ in it], fontsize=8)
            else:
                ax.set_yticks(np.linspace(0.0, 1.0, 6))
            ax.set_ylim(-0.1, 1.1)
        else:
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)
            y_min, y_max = ax.get_ylim()
            if y_min != y_max:
                pad = (y_max - y_min) * 0.05
                ax.set_ylim(y_min - pad, y_max + pad)
            
        ax.set_ylabel("")

        if ax_secondary is not None:
            ax_secondary.set_ylabel("")
            if ax_secondary_mode == 'nn':
                ax_secondary.set_yticks(discrete_levels_y)
                ax_secondary.set_yticklabels(discrete_levels_labels, fontsize=8, color='blue')
            elif ax_secondary_mode == 'nn_prob':
                ax_secondary.set_yticks(np.linspace(0.0, 1.0, 6))
                ax_secondary.set_yticklabels([f"{val:.1f}" for val in np.linspace(0.0, 1.0, 6)], fontsize=8, color='blue')
            else:
                ax_secondary.set_yticks(np.linspace(0.0, 1.0, 6))
            ax_secondary.set_ylim(-0.1, 1.1)

        duration = t1 - t0
        if duration <= 0: duration = 100
        pad = duration * 0.05
        ax.set_xlim(t0 - pad, t1 + pad)
        ax.xaxis.set_major_locator(ticker.LinearLocator(numticks=5))
        
        ax.set_xlabel("Time (MM:SS)")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))
        current_task_norm = self._normalize_task_name(task_name)
        if current_task_norm == 'nextmind':
            self._plot_nextmind_marker_intervals(ax, t_global_start)
        elif current_task_norm:
            df_res = self._load_task_results(current_task_norm)
            self._plot_task_results_errors(ax, df_res, t_global_start)

        subj_str = ""
        if self.base_dir:
            folder_name = os.path.basename(os.path.normpath(self.base_dir))
            m = re.match(r"^Sub(\d+)", folder_name)
            if m:
                subj_str = f" - Soggetto {m.group(1)}"

        ax.set_title(f"{task_name.upper()}{subj_str}")
        ax.grid(True, alpha=0.2, axis='x')
        
        h1, l1 = ax.get_legend_handles_labels()
        if ax_secondary:
            h2, l2 = ax_secondary.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='lower left', fontsize='x-small', ncol=3, framealpha=0.5)
        else:
            ax.legend(loc='lower left', fontsize='x-small', ncol=2, framealpha=0.5)

        if embedded_ax is None:
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)
        else:
            embedded_fig.tight_layout()
        return cursor
