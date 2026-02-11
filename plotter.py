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

import CONSTANTS as cst


def _setup_ax(ax, title, ylabel, xlabel='Time (s)'):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=cst.INTERPOLATE_GRAPHS):
    """Helper to plot lines with optional spline interpolation."""
    if interp and len(x) > 3:
        try:
            xs = np.linspace(x.min(), x.max(), 256)
            spline = make_interp_spline(x, y, k=1)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
            return line
        except Exception:
            pass  # Fallback if spline fails

    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line


class BasePlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_raw(self, raw, task_name):
        if not cst.PRINT_RAW: return
        fig = raw.plot(picks="eeg", exclude="bads", show=False)
        fig.canvas.manager.set_window_title(f"{task_name} Raw EEG")
        plt.show()

    def plot_psd(self, psd, task_name):
        if not cst.PRINT_PSD: return
        fig = psd.plot(picks="eeg", exclude="bads", average=True, amplitude=False, show=False)
        fig.canvas.manager.set_window_title(f"{task_name} PSD")
        plt.show()

    def plot_bandpowers(self, results, task_name):
        if not cst.PRINT_BANDPOWERS: return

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
        if not cst.PRINT_RATIO: return

        print("Plotting Ratios...")
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ratio in cst.RATIOS.keys():
            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

            # T7 and T8
            for i, ch in enumerate(['T7', 'T8']):
                y = np.array([e['ratios'][ratio][ch] for e in results])
                _plot_line(axes[i], times, y, label=f'{ratio.upper()} {ch}',
                           color='tab:blue' if i == 0 else 'tab:orange')
                _setup_ax(axes[i], f'{ch} - {ratio.upper()}', 'Ratio')

            # AVG
            y_avg = np.array([e['ratios'][ratio]['avg'] for e in results])
            _plot_line(axes[2], times, y_avg, label=f'{ratio.upper()} Avg', color='tab:red')
            _setup_ax(axes[2], f'Average - {ratio.upper()}', 'Ratio')

            fig.suptitle(f"{task_name} - {ratio.upper()}")
            plt.tight_layout()
            fig.savefig(os.path.join(self.save_dir, f"ratio_{ratio}_{task_name}.png"))
            plt.show()

    def plot_variations(self, results, task_name, bl_stats=None):
        if not cst.PRINT_VARIATIONS: return

        print("Plotting Variations...")
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in cst.BANDS.keys():
                y = np.array([e['variations'][ch][band] for e in results]) * 1e12
                l = _plot_line(ax, times, y, label=band)
                lines.append(l)

                # Optional: Plot Baseline Reference line (usually 0 for variations)
                if bl_stats:
                    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

            _setup_ax(ax, f'{ch} - Variations (%)', 'Variation (%)')

            cursor = mplcursors.cursor(lines, hover=True)
            cursor.connect("add", lambda sel: sel.annotation.set_text(
                f"{sel.artist.get_label()}\nx: {sel.target[0]:.1f}s\ny: {sel.target[1]:.1f}%"))

        fig.suptitle(f"{task_name} - Variations")
        plt.tight_layout()
        plt.show()


class MetricPlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'metric_plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_metrics(self, comp_df, raw_df, metric_type,
                     deepattnet_df=None,
                     prob_map=None,
                     test_res=None):

        cfg = self._get_metric_config(metric_type)
        if not cfg:
            print(f"Config not found for metric: {metric_type}")
            return

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

        if comp_df.empty:
            print("Computed DataFrame is empty.")
            return

        t_min = comp_df['start_timestamp'].min()
        t_max = comp_df['start_timestamp'].max()
        t_offset = comp_df['start_timestamp'].iloc[0] - comp_df['start_timestamp_rel'].iloc[0]
        x_calc = comp_df['start_timestamp_rel']

        # --- AX1: Band Variations ---
        self._plot_band_variations(ax1, comp_df, x_calc, cfg)

        # --- AX2: Ratio Variations ---
        self._plot_ratio_variations(ax2, comp_df, x_calc, cfg)

        # --- AX3: Validation (DeepAttNet + Emotiv) ---
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        col_emo = cfg.get('col_emo')
        has_emo = col_emo and col_emo in raw_df.columns

        if not has_deep and not has_emo:
            self._plot_text_center(ax3, "No data loaded.")
            ax3.grid(True, alpha=0.3)
        else:
            ax3_twin = None

            # Plot DeepAttNet if available
            if has_deep:
                ax3_twin = self._plot_network_pred(ax3, deepattnet_df, prob_map, x_calc)

            # Plot Emotiv if available
            if has_emo:
                target_ax = ax3_twin if ax3_twin else ax3
                self._plot_emotiv_pred(target_ax, raw_df, col_emo, t_min, t_max, t_offset)

            # Merge Legends if we used twin axis
            if ax3_twin is not None:
                h1, l1 = ax3.get_legend_handles_labels()
                h2, l2 = ax3_twin.get_legend_handles_labels()
                ax3_twin.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small', ncol=2)
            else:
                ax3.legend(loc='upper left', fontsize='small')

        # 5. Plot test results (intervals) on all axes
        if test_res is not None:
            for ax in [ax1, ax2, ax3]:
                self._plot_test_results(ax, test_res, t_offset)

        # 6. Formatting & Layout
        # Formattazione Asse X: MM:SS ogni 5 secondi
        self._format_xaxis(ax3)

        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)

        plt.suptitle(f"{cfg['title']} Analysis", fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.1)

        # --- SAVE OPTION 1: All-in-One ---
        self._export_aio_plot_as_image(metric_type)

        # --- SAVE OPTION 2: Individual Subplots ---
        self._export_single_plots_as_image(ax1, ax2, ax3, fig, metric_type)

        plt.show()

    # -------------------------------------------------------------------------
    # Plotting Methods
    # -------------------------------------------------------------------------

    def _plot_band_variations(self, ax, df, x, cfg, show_levels=cst.SHOW_LEVELS):
        bands = cfg.get('bands', [])
        type = cfg.get('title', [])
        colors = ['seagreen', 'deepskyblue', 'lime', 'dodgerblue']

        level_labels = ['Baseline', 'Low', 'Moderate', 'High']

        for i, band in enumerate(bands):
            channels = ['T7', 'T8']

            for ch in channels:
                col_name = f"variations.bp.{band}.{ch}"
                c = colors[i if ch == 'T7' else i+2]

                if col_name in df.columns:
                    data_series = df[col_name]

                    pmin = np.percentile(data_series, 2.5)
                    pmax = np.percentile(data_series, 97.5)

                    if show_levels:
                        data_clipped = np.clip(data_series, pmin, pmax)
                        data_to_plot = (data_clipped - pmin) / (pmax - pmin) * 3
                    else:
                        data_to_plot = data_series

                    _plot_line(ax, x, data_to_plot, label=f"{band} {ch}".upper(), color=c, alpha=0.8)

        if show_levels:
            ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(level_labels)
            ax.set_ylim(-0.2, 3.2)
            ax.set_ylabel(f"{type} Level")
        else:
            ax.set_ylabel("Variation (%)")

        ax.legend(loc='upper right', ncol=2, fontsize='small')
        ax.set_title("Band Power Variations", fontsize=10, loc='left')
        ax.grid(True, alpha=0.3, linestyle='--')

    def _plot_ratio_variations(self, ax, df, x, cfg, show_levels=cst.SHOW_LEVELS):
        """Plotta le variazioni delle ratio dal campo 'variations.ratio'."""
        ratios = cfg.get('ratios', [])
        type = cfg.get('title', [])
        colors = ['red', 'deepskyblue', 'indianred', 'dodgerblue']
        level_labels = ['Baseline', 'Low', 'Moderate', 'High']

        for i, ratio in enumerate(ratios):
            c = colors[i]
            channels = ['avg']

            for ch in channels:
                col_name = f"variations.ratio.{ratio}.{ch}"

                if col_name in df.columns:
                    data_series = df[col_name]

                    pmin = np.percentile(data_series, 2.5)
                    pmax = np.percentile(data_series, 97.5)

                    if show_levels:
                        data_clipped = np.clip(data_series, pmin, pmax)
                        data_to_plot = (data_clipped - pmin) / (pmax - pmin) * 3
                    else:
                        data_to_plot = data_series

                    _plot_line(ax, x, data_to_plot, label=f"{ratio} {ch}".upper(), color=c, alpha=0.8)

        if show_levels:
            ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(level_labels)
            ax.set_ylim(-0.2, 3.2)
            ax.set_ylabel(f"{type} Level")
        else:
            ax.set_ylabel("Variation (%)")

        ax.legend(loc='upper right', ncol=3, fontsize='small')
        ax.set_title("Ratio Variations", fontsize=10, loc='left')
        ax.grid(True, alpha=0.3, linestyle='--')

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference):
        rel_min = x_reference.min()
        rel_max = x_reference.max()

        # Calculate interval midpoints for masking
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
        # ax_probs.set_ylim(0, 1.05)

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset):
        """Plotta la linea di riferimento Emotiv (sull'asse passato)."""
        mask = (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
        raw_crop = raw_df.loc[mask].copy()

        # Interpolazione bordi (precedente e successivo) per evitare gap nel grafico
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

            # Se l'asse non ha label o è generico, lo nominiamo
            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled")

        # ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, linestyle='--')

    # -------------------------------------------------------------------------
    # Helpers: Formatting & Config
    # -------------------------------------------------------------------------

    def _format_xaxis(self, ax):
        """Formatta l'asse X in Minuti:Secondi con tick ogni 5 secondi."""

        def time_formatter(x, pos):
            m = int(x // 60)
            s = int(x % 60)
            return f"{m:02d}:{s:02d}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(20))  # Tick ogni 5 secondi
        ax.set_xlabel("Time (MM:SS)")

    def _plot_test_results(self, ax, df, t_offset):
        """Evidenzia le aree di test (colori per corretto/errato/timeout)."""
        if df.empty: return

        for _, row in df.iterrows():
            if row.get('isTimeout', False):
                color = 'yellow'
            elif row.get('isCorrect', False):
                color = 'green'
            else:
                color = 'red'

            start = row['onsetTime'] - df['onsetTime'].iloc[0]
            # s_rel = row['onsetTime'] - t_offset
            e_rel = row['responseTime'] - t_offset

            # ax.axvspan(s_rel, e_rel, color=color, alpha=0.1)
            ax.axvline(x=e_rel, color=color, linestyle='--', alpha=0.2)

    def _plot_text_center(self, ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color=color, fontsize=12)

    def _get_metric_config(self, metric_type):
        try:
            base_cfg = cst.METRICS_CONFIG.get(metric_type, {})
        except:
            base_cfg = {}

        # Mapping specifico per le colonne Emotiv (hardcoded o da config)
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
        # We need the renderer to calculate the specific bbox of each axis
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        axes_config = [
            ("bands", ax1),
            ("ratios", ax2),
            ("validation", ax3)
        ]

        for suffix, ax in axes_config:
            # Check if x-labels are hidden (due to sharex) and temporarily enable them
            # so the saved image has a time axis
            x_labels_hidden = not ax.xaxis.get_tick_params()['labelbottom']
            if x_labels_hidden:
                ax.tick_params(axis='x', labelbottom=True)

            # Get the bounding box of the specific axis + labels
            # expanded slightly (1.02) to avoid cropping text
            bbox = ax.get_tightbbox(renderer).expanded(1.02, 1.02).transformed(fig.dpi_scale_trans.inverted())

            part_path = os.path.join(self.save_dir, f"{metric_type}_{suffix}.png")
            plt.savefig(part_path, bbox_inches=bbox, dpi=300)

            # Restore original state (optional, only matters if plt.show() is called after)
            if x_labels_hidden:
                ax.tick_params(axis='x', labelbottom=False)

    def _export_aio_plot_as_image(self, metric_type):
        full_path = os.path.join(self.save_dir, f"{metric_type}_full.png")
        plt.savefig(full_path, dpi=300)
        print(f"Saved full plot to: {full_path}")


# --- MAIN ---

def load_csv_dialog(title, header=0):
    root = tk.Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)
    path = filedialog.askopenfilename(title=title, filetypes=[("CSV files", "*.csv")])
    if not path: raise ValueError(f"File {title} not selected")
    return pd.read_csv(path, header=header)


def main():
    print("--- DATA LOADING ---")
    try:
        try:
            # 1. Load Raw (Emotiv PM)
            df_raw = load_csv_dialog("Select RAW EMOTIV file", header=1)
        except Exception:
            print("No Emotiv RAW file selected. Exiting...")

        # Isolate specific columns defined by user
        cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8', 'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled']
        available_cols = [str(c) for c in cols_to_keep if c in df_raw.columns]
        df_raw = df_raw[available_cols].copy()

        metric_plotter = MetricPlotter()

        # 2. Load Computed Metrics
        print("Select Computed Metrics files (Cancel to skip specific metric)...")
        metrics_map = {}
        try:
            df_att = load_csv_dialog("Select CALCULATED ATTENTION file")
            metrics_map['att'] = df_att
        except Exception:
            print("Skipping Attention")

        try:
            df_stress = load_csv_dialog("Select CALCULATED COGNITIVE STRESS file")
            metrics_map['stress'] = df_stress
        except Exception:
            print("Skipping Stress")

        try:
            df_load = load_csv_dialog("Select CALCULATED COGNITIVE LOAD file")
            metrics_map['load'] = df_load
        except Exception:
            print("Skipping Load")

        if not metrics_map:
            print("No metrics loaded. Exiting...")
            return

    except Exception as e:
        print(f"Error loading files: {e}")
        return

    df_test_res = None

    try:
        df_test_res = load_csv_dialog("Select TEST RESULT file")
    except Exception:
        print("No test result loaded.")

    # 2. Load ML Results
    print("Select DeepAttNet Results file (Cancel to skip)...")
    try:
        df_mwl = load_csv_dialog("Select DEEPATTNET LOAD RESULTS file")
        prob_map_mwl = {
            'Relaxed': 'prob_relax',
            'NormalWL': 'prob_normal',
            'HighWL': 'prob_high'
        }
        df_str = load_csv_dialog("Select DEEPATTNET STRESS RESULTS file")
        prob_map_str = {
            'Relax': 'relax',
            'Stress': 'stress',
        }

    except Exception as e:
        print(f"Skipping DeepAttNet Results: {e}")

    # --- PLOTTING ---

    for key, df in metrics_map.items():
        print(f"Plotting {key.upper()}...")

        # Determine which DeepAttNet results to pass based on metric type
        dan_df = None
        dan_prob_map = None

        if key == 'load' and 'df_mwl' in locals():
            dan_df = df_mwl
            dan_prob_map = prob_map_mwl
        elif key == 'stress' and 'df_str' in locals():
            dan_df = df_str
            dan_prob_map = prob_map_str

        metric_plotter.plot_metrics(df,
                                    df_raw,
                                    metric_type=key,
                                    deepattnet_df=dan_df,
                                    prob_map=dan_prob_map,
                                    test_res=df_test_res)


if __name__ == "__main__":
    main()
