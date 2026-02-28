import os
import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
import mplcursors
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.figure import Figure
from scipy.interpolate import make_interp_spline
import seaborn as sns

import CONSTANTS as cst


def _setup_ax(ax, title, ylabel, xlabel='Time (s)'):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=cst.INTERPOLATE_GRAPHS):
    if interp and len(x) > 3:
        try:
            xs = np.linspace(x.min(), x.max(), 256)
            spline = make_interp_spline(x, y, k=2)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
            return line
        except Exception:
            pass

    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line


class DataLoader:
    @staticmethod
    def load_csv_dialog(title, header=0):
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)
        path = filedialog.askopenfilename(title=title, filetypes=[("CSV files", "*.csv")])
        if not path:
            raise ValueError(f"File {title} not selected")
        return pd.read_csv(path, header=header)

    @classmethod
    def load_raw_emotiv(cls):
        try:
            df_raw = cls.load_csv_dialog("Select RAW EMOTIV file", header=1)
            cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8',
                            'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled',
                            'EQ.OVERALL']
            available_cols = [str(c) for c in cols_to_keep if c in df_raw.columns]
            return df_raw[available_cols].copy()
        except Exception:
            print("No Emotiv RAW file selected. Exiting...")
            return None

    @classmethod
    def load_computed_metrics(cls):
        print("Select Computed Metrics files (Cancel to skip specific metric)...")
        metrics_map = {}

        try:
            df_att = cls.load_csv_dialog("Select CALCULATED ATTENTION file")
            metrics_map['att'] = df_att
        except Exception:
            print("Skipping Attention")

        try:
            df_stress = cls.load_csv_dialog("Select CALCULATED COGNITIVE STRESS file")
            metrics_map['stress'] = df_stress
        except Exception:
            print("Skipping Stress")

        try:
            df_load = cls.load_csv_dialog("Select CALCULATED COGNITIVE LOAD file")
            metrics_map['load'] = df_load
        except Exception:
            print("Skipping Load")

        return metrics_map

    @classmethod
    def load_test_results(cls):
        try:
            return cls.load_csv_dialog("Select TEST RESULT file")
        except Exception:
            print("No test result loaded.")
            return None

    @classmethod
    def load_ml_results(cls):
        print("Select DeepAttNet Results file (Cancel to skip)...")
        df_mwl, df_str = None, None
        prob_map_mwl = {'Relaxed': 'prob_relax', 'NormalWL': 'prob_normal', 'HighWL': 'prob_high'}
        prob_map_str = {'Relax': 'relax', 'Stress': 'stress'}

        try:
            df_mwl = cls.load_csv_dialog("Select DEEPATTNET LOAD RESULTS file")
            df_str = cls.load_csv_dialog("Select DEEPATTNET STRESS RESULTS file")
        except Exception as e:
            print(f"Skipping DeepAttNet Results: {e}")

        return df_mwl, df_str, prob_map_mwl, prob_map_str


class BasePlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_raw(self, raw, task_name):
        if not cst.PLOT_RAW: return
        fig = raw.plot(picks="eeg", exclude="bads", show=False)
        fig.canvas.manager.set_window_title(f"{task_name} Raw EEG")
        plt.show()

    def plot_psd(self, psd, task_name):
        if not cst.PLOT_PSD: return
        fig = psd.plot(picks="eeg", exclude="bads", average=True, amplitude=False, show=False)
        fig.canvas.manager.set_window_title(f"{task_name} PSD")
        plt.show()

    def plot_bandpowers(self, results, task_name):
        if not cst.PLOT_BANDPOWERS: return

        print("Plotting Bandpowers...")
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in cst.BANDS.keys():
                y = np.array([e['bandpower'][ch][band] for e in results]) * 1e12
                l = _plot_line(ax, times, y, label=band)
                lines.append(l)

            _setup_ax(ax, f'{ch} Bandpowers', 'Power (uV^2/Hz)')
            mplcursors.cursor(lines, hover=True).connect("add", lambda sel: sel.annotation.set_text(
                f"{sel.artist.get_label()}: {sel.target[1]:.2e}"))

        fig.suptitle(f"{task_name} - Bandpowers")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"bp_{task_name}.png"))
        plt.show()

    def plot_ratios(self, results, task_name):
        if not cst.PLOT_RATIO: return

        print("Plotting Ratios...")
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ratio in cst.RATIOS.keys():
            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

            for i, ch in enumerate(['T7', 'T8']):
                y = np.array([e['ratios'][ratio][ch] for e in results])
                _plot_line(axes[i], times, y, label=f'{ratio.upper()} {ch}',
                           color='tab:blue' if i == 0 else 'tab:orange')
                _setup_ax(axes[i], f'{ch} - {ratio.upper()}', 'Ratio')

            y_avg = np.array([e['ratios'][ratio]['avg'] for e in results])
            _plot_line(axes[2], times, y_avg, label=f'{ratio.upper()} Avg', color='tab:red')
            _setup_ax(axes[2], f'Average - {ratio.upper()}', 'Ratio')

            fig.suptitle(f"{task_name} - {ratio.upper()}")
            plt.tight_layout()
            fig.savefig(os.path.join(self.save_dir, f"ratio_{ratio}_{task_name}.png"))
            plt.show()

    def plot_variations(self, results, task_name, bl_stats=None):
        if not cst.PLOT_VARIATIONS: return

        print("Plotting Variations...")
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in cst.BANDS.keys():
                y = np.array([e['variations'][ch][band] for e in results]) * 1e12
                l = _plot_line(ax, times, y, label=band)
                lines.append(l)

                if bl_stats:
                    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

            _setup_ax(ax, f'{ch} - Variations (%)', 'Variation (%)')

            cursor = mplcursors.cursor(lines, hover=True)
            cursor.connect("add", lambda sel: sel.annotation.set_text(
                f"{sel.artist.get_label()}\nx: {sel.target[0]:.1f}s\ny: {sel.target[1]:.1f}%"))

        fig.suptitle(f"{task_name} - Variations")
        plt.tight_layout()
        plt.show()

    def plot_correlation(self, clean_s1, clean_s2, df, label1, label2, pearson_p,
                         pearson_r, spearman_p, spearman_r, was_resampled):

        if not cst.PLOT_CORRELATION:
            return

        plt.figure(figsize=(14, 5))

        plt.subplot(1, 2, 1)
        plt.plot(clean_s1.values, label=f"{label1} (Aligned)", alpha=0.8, linewidth=1.5)
        plt.plot(clean_s2.values, label=f"{label2} (Aligned)", alpha=0.8, linewidth=1.5, linestyle='--')

        title_suffix = " [Resampled]" if was_resampled else ""
        plt.title(f"Aligned Time Series{title_suffix} (N={len(df)})")
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)

        plt.subplot(1, 2, 2)
        sns.regplot(x=clean_s1, y=clean_s2, ci=95,
                    scatter_kws={'alpha': 0.5, 's': 30},
                    line_kws={'color': 'red', 'lw': 1.5})

        stats_text = (f"Pearson r: {pearson_r:.3f} (p={pearson_p:.3e})\n"
                      f"Spearman rho: {spearman_r:.3f} (p={spearman_p:.3e})")

        plt.title("Correlation Analysis")
        plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        plt.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.show()

    def _add_band_annotations(self, ax, times, freqs):
        bands = cst.BANDS_TFR if hasattr(cst, 'BANDS_TFR') else cst.BANDS

        for band_name, (fmin, fmax) in bands.items():
            if band_name in ['beta', 'gamma']:
                continue

            ax.axhline(fmin, color='white', linestyle='--', alpha=0.5, linewidth=0.8)
            ax.axhline(fmax, color='white', linestyle='--', alpha=0.5, linewidth=0.8)

            ax.text(times[-1] * 0.98, (fmin + fmax) / 2,
                    band_name.upper(), color='white',
                    va='center', ha='right', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    def _format_time_axis(self, ax):
        from matplotlib.ticker import FuncFormatter

        def time_formatter(x, pos):
            mins = int(x // 60)
            secs = int(x % 60)
            return f"{mins:02d}:{secs:02d}"

        ax.xaxis.set_major_formatter(FuncFormatter(time_formatter))


class MetricPlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'metric_plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_metrics(self, algo_df, emo_df, metric_type,
                     deepattnet_df=None,
                     prob_map=None,
                     test_res=None):

        cfg = self._get_metric_config(metric_type)
        if not cfg:
            print(f"Config not found for metric: {metric_type}")
            return

        if algo_df.empty:
            print("Computed DataFrame is empty.")
            return

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

        t_min = algo_df['start_timestamp'].min()
        t_max = algo_df['start_timestamp'].max()
        t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]
        x_calc = algo_df['start_timestamp_rel']

        self._apply_overlays([ax1, ax2, ax3], emo_df, test_res, t_min, t_max, t_offset)

        self._plot_band_variations(ax1, algo_df, x_calc, cfg)
        self._plot_ratio_variations(ax2, algo_df, x_calc, cfg)

        self._populate_validation_axis(ax3, deepattnet_df, emo_df, prob_map, cfg.get('col_emo'), x_calc, t_min, t_max,
                                       t_offset)

        self._finalize_and_save(fig, ax1, ax2, ax3, cfg['title'], metric_type)

    def _apply_overlays(self, axes, emo_df, test_res, t_min, t_max, t_offset):
        for ax in axes:
            self._plot_eeg_quality_overlay(ax, emo_df, t_min, t_max, t_offset)
            if test_res is not None:
                self._plot_test_results(ax, test_res, t_offset)

    def _populate_validation_axis(self, ax, deepattnet_df, emo_df, prob_map, col_emo, x_calc, t_min, t_max, t_offset):
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        has_emo = col_emo and col_emo in emo_df.columns

        if not has_deep and not has_emo:
            self._plot_text_center(ax, "No data loaded.")
            return

        ax_twin = None
        if has_deep:
            ax_twin = self._plot_network_pred(ax, deepattnet_df, prob_map, x_calc)

        if has_emo:
            target_ax = ax_twin if ax_twin else ax
            self._plot_emotiv_pred(target_ax, emo_df, col_emo, t_min, t_max, t_offset)

        if ax_twin is not None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_twin.get_legend_handles_labels()
            ax_twin.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small', ncol=2)
        else:
            ax.legend(loc='upper left', fontsize='small')

    def _finalize_and_save(self, fig, ax1, ax2, ax3, title, metric_type):
        self._format_xaxis(ax3)
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)
        ax3.grid(True, alpha=0.3)

        plt.suptitle(f"{title} Analysis", fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.1)

        self._export_aio_plot_as_image(metric_type)
        self._export_single_plots_as_image(ax1, ax2, ax3, fig, metric_type)

        plt.show()

    def _plot_band_variations(self, ax, df, x, cfg, show_levels=cst.SHOW_LEVELS):
        bands = cfg.get('bands', [])
        type = cfg.get('title', [])
        colors = ['red', 'deepskyblue', 'indianred', 'dodgerblue']
        level_labels = ['Baseline', 'Low', 'Moderate', 'High']

        for i, band in enumerate(bands):
            channels = ['T7', 'T8']
            for ch in channels:
                if show_levels and f"variations_normalized.bp.{band}.{ch}" in df.columns:
                    col_name = f"variations_normalized.bp.{band}.{ch}"
                else:
                    col_name = f"variations.bp.{band}.{ch}"

                data_to_plot = df[col_name]
                c = colors[i if ch == 'T7' else i + 2]

                if col_name in df.columns:
                    _plot_line(ax, x, data_to_plot, label=f"{band} {ch}".upper(), color=c, alpha=0.8)

        if show_levels:
            ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(level_labels)
            ax.set_ylim(-0.2, 3.2)
            ax.set_ylabel(f"{type} Level")
        else:
            ax.set_ylim(0, 1)
            ax.set_ylabel("Value (0-1)")

        ax.legend(loc='upper right', ncol=2, fontsize='small')
        ax.set_title("Band Power Variations", fontsize=10, loc='left')
        ax.grid(True, alpha=0.3, linestyle='--')

    def _plot_ratio_variations(self, ax, df, x, cfg, show_levels=cst.SHOW_LEVELS):
        ratios = cfg.get('ratios', [])
        type = cfg.get('title', [])
        colors = ['seagreen', 'deepskyblue', 'lime', 'dodgerblue']
        level_labels = ['Baseline', 'Low', 'Moderate', 'High']

        for i, ratio in enumerate(ratios):
            c = colors[i]
            channels = ['avg']

            for ch in channels:
                if show_levels and f"variations_normalized.ratio.{ratio}.{ch}" in df.columns:
                    col_name = f"variations_normalized.ratio.{ratio}.{ch}"
                else:
                    col_name = f"variations.ratio.{ratio}.{ch}"

                data_to_plot = df[col_name]

                if col_name in df.columns:
                    _plot_line(ax, x, data_to_plot, label=f"{ratio} {ch}".upper(), color=c, alpha=0.8)

        if show_levels:
            ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(level_labels)
            ax.set_ylim(-0.2, 3.2)
            ax.set_ylabel(f"{type} Level")
        else:
            ax.set_ylim(0, 1)
            ax.set_ylabel("Value (0-1)")

        ax.legend(loc='upper right', ncol=3, fontsize='small')
        ax.set_title("Ratio Variations", fontsize=10, loc='left')
        ax.grid(True, alpha=0.3, linestyle='--')

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference):
        rel_min = x_reference.min()
        rel_max = x_reference.max()

        midpoints = (deep_df['start_t'] + deep_df['end_t']) / 2
        mask = (midpoints >= rel_min) & (midpoints <= rel_max)
        df_crop = deep_df.loc[mask].copy()

        if df_crop.empty:
            return None

        max_plot_idx = int(np.ceil(rel_max)) + 5
        max_data_idx = int(np.ceil(df_crop['end_t'].max()))
        array_len = max(max_plot_idx, max_data_idx) + 1

        level_order = list(prob_map.keys())
        timeline_probs = np.zeros((array_len, len(level_order)))
        counts = np.zeros((array_len))

        for _, row in df_crop.iterrows():
            s, e = int(round(row['start_t'])), int(round(row['end_t']))
            if s >= array_len: continue
            e = min(e, array_len)

            for i, col_name in enumerate(prob_map.values()):
                val = row.get(col_name, 0)
                timeline_probs[s:e, i] += val
            counts[s:e] += 1

        counts[counts == 0] = 1
        avg_probs = timeline_probs / counts[:, np.newaxis]
        winning_class_idx = np.argmax(avg_probs, axis=1)

        ax_probs = ax.twinx()
        colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']
        t_axis = np.arange(array_len)
        plot_mask = (t_axis >= rel_min) & (t_axis <= rel_max)

        for i, level in enumerate(level_order):
            ax_probs.plot(t_axis[plot_mask], avg_probs[plot_mask, i], label=f'DA-{level}',
                          color=colors[i % len(colors)], linewidth=1, alpha=0.3, linestyle='--')

        ax.step(t_axis[plot_mask], winning_class_idx[plot_mask], where='post',
                color='gray', label='DA-Class', zorder=1, alpha=1)

        ax.set_yticks(range(len(level_order)))
        ax.set_yticklabels(level_order, fontsize=8)
        ax.set_ylabel('DeepAttNet Class')
        ax.set_ylim(-0.5, len(level_order) - 0.5)

        ax_probs.set_ylabel('DA Prob', color='gray')

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset):
        mask = (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
        raw_crop = raw_df.loc[mask].copy()

        last_before = raw_df[raw_df['Timestamp'] < t_min].tail(1)
        first_after = raw_df[raw_df['Timestamp'] > t_max].head(1)

        if not raw_crop.empty:
            if not last_before.empty and pd.isna(raw_crop[col_emo].iloc[0]):
                raw_crop.iloc[0, raw_crop.columns.get_loc(col_emo)] = last_before[col_emo].values[0]
            if not first_after.empty and pd.isna(raw_crop[col_emo].iloc[-1]):
                raw_crop.iloc[-1, raw_crop.columns.get_loc(col_emo)] = first_after[col_emo].values[0]

            raw_crop[col_emo] = raw_crop[col_emo].interpolate(method='linear')

            x_emo = raw_crop['Timestamp'] - t_offset
            y_emo = raw_crop[col_emo]

            ax.plot(x_emo, y_emo, label=f"Emotiv: {col_emo}", color='black', linewidth=1.5)

            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled")

        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, linestyle='--')

    def _plot_eeg_quality_overlay(self, ax, raw_df, t_min, t_max, t_offset):
        col_eq = 'EQ.OVERALL'
        if col_eq not in raw_df.columns:
            return

        mask = (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
        df_crop = raw_df.loc[mask].copy()

        if df_crop.empty:
            return

        df_crop['t_rel'] = df_crop['Timestamp'] - t_offset
        sample_interval = 0.5

        bad_quality_mask = df_crop[col_eq].notna() & (df_crop[col_eq] < 100)
        df_bad = df_crop[bad_quality_mask].copy()

        if df_bad.empty:
            return

        intervals = []
        current_start = None
        current_end = None
        prev_t = None
        min_quality = None

        for idx, row in df_bad.iterrows():
            t_rel = row['t_rel']
            quality = row[col_eq]

            if prev_t is None or (t_rel - prev_t) > sample_interval * 1.5:
                if current_start is not None:
                    intervals.append((current_start, current_end, min_quality))

                current_start = t_rel - sample_interval / 2
                current_end = t_rel + sample_interval / 2
                min_quality = quality
            else:
                current_end = t_rel + sample_interval / 2
                min_quality = min(min_quality, quality)

            prev_t = t_rel

        if current_start is not None:
            intervals.append((current_start, current_end, min_quality))

        for t_start, t_end, quality in intervals:
            alpha = 0.3
            color = 'red' if quality < 50 else 'orange'
            ax.axvspan(t_start, t_end, alpha=alpha, color=color, zorder=0)

    def _format_xaxis(self, ax):
        def time_formatter(x, pos):
            m = int(x // 60)
            s = int(x % 60)
            return f"{m:02d}:{s:02d}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(20))
        ax.set_xlabel("Time (MM:SS)")

    def _plot_test_results(self, ax, df, t_offset):
        if df.empty: return

        for _, row in df.iterrows():
            if row.get('isTimeout', False):
                color = 'blue'
            elif row.get('isCorrect', False):
                color = 'white'
            else:
                color = 'red'

            e_rel = row['responseTime'] - t_offset
            ax.axvline(x=e_rel, color=color, linestyle='--', alpha=0.2)

    def _plot_text_center(self, ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color=color, fontsize=12)

    def _get_metric_config(self, metric_type):
        try:
            base_cfg = cst.METRICS_CONFIG.get(metric_type, {})
        except:
            base_cfg = {}

        emo_cols = {
            'att': 'PM.Attention.Scaled',
            'stress': 'PM.CognitiveStress.Scaled',
            'load': None
        }

        config = {
            'title': base_cfg.get('label', metric_type.capitalize()),
            'bands': base_cfg.get('bands', []),
            'ratios': base_cfg.get('ratios', []),
            'col_emo': emo_cols.get(metric_type)
        }
        return config

    def _export_single_plots_as_image(self, ax1, ax2, ax3, fig: Figure, metric_type):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        axes_config = [
            ("bands", ax1),
            ("ratios", ax2),
            ("validation", ax3)
        ]

        for suffix, ax in axes_config:
            x_labels_hidden = not ax.xaxis.get_tick_params()['labelbottom']
            if x_labels_hidden:
                ax.tick_params(axis='x', labelbottom=True)

            bbox = ax.get_tightbbox(renderer).expanded(1.02, 1.02).transformed(fig.dpi_scale_trans.inverted())
            part_path = os.path.join(self.save_dir, f"{metric_type}_{suffix}.png")
            plt.savefig(part_path, bbox_inches=bbox, dpi=300)

            if x_labels_hidden:
                ax.tick_params(axis='x', labelbottom=False)

    def _export_aio_plot_as_image(self, metric_type):
        full_path = os.path.join(self.save_dir, f"{metric_type}_full.png")
        plt.savefig(full_path, dpi=300)
        print(f"Saved full plot to: {full_path}")


def main():
    print("--- DATA LOADING ---")

    df_raw = DataLoader.load_raw_emotiv()
    if df_raw is None:
        return

    metrics_map = DataLoader.load_computed_metrics()
    if not metrics_map:
        print("No metrics loaded. Exiting...")
        return

    df_test_res = DataLoader.load_test_results()
    df_mwl, df_str, prob_map_mwl, prob_map_str = DataLoader.load_ml_results()

    metric_plotter = MetricPlotter()

    for key, df in metrics_map.items():
        print(f"Plotting {key.upper()}...")

        dan_df = None
        dan_prob_map = None

        if key == 'load' and df_mwl is not None:
            dan_df = df_mwl
            dan_prob_map = prob_map_mwl
        elif key == 'stress' and df_str is not None:
            dan_df = df_str
            dan_prob_map = prob_map_str

        metric_plotter.plot_metrics(
            df,
            df_raw,
            metric_type=key,
            deepattnet_df=dan_df,
            prob_map=dan_prob_map,
            test_res=df_test_res
        )


if __name__ == "__main__":
    main()