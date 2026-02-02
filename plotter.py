import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
import mplcursors
import tkinter as tk
from tkinter import filedialog
import CONSTANTS as cst


def _setup_ax(ax, title, ylabel, xlabel='Time (s)'):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=False):
    """Helper to plot lines with optional spline interpolation."""
    if interp and len(x) > 3:
        try:
            xs = np.linspace(x.min(), x.max(), 300)
            spline = make_interp_spline(x, y, k=1)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
            return line
        except Exception:
            pass  # Fallback if spline fails

    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line


class Plotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_psd(self, psd, task_name):
        if not cst.PRINT_PSD: return
        fig = psd.plot(picks="eeg", exclude="bads", average=True, amplitude=False, show=False)
        fig.canvas.manager.set_window_title(f"{task_name} PSD")
        plt.show()

    def plot_bandpowers(self, results, task_name):
        if not cst.PRINT_BANDPOWERS: return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in cst.BANDS.keys():
                y = np.array([e['bandpower'][ch][band] for e in results]) * 1e12
                l = _plot_line(ax, times, y, label=band, interp=cst.INTERPOLATE_GRAPHS)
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

        times = np.array([e['start_timestamp_rel'] for e in results])

        for ratio in cst.RATIOS.keys():
            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

            # T7 and T8
            for i, ch in enumerate(['T7', 'T8']):
                y = np.array([e['ratios'][ch][ratio] for e in results])
                _plot_line(axes[i], times, y, label=f'{ratio.upper()} {ch}',
                                color='tab:blue' if i == 0 else 'tab:orange', interp=cst.INTERPOLATE_GRAPHS)
                _setup_ax(axes[i], f'{ch} - {ratio.upper()}', 'Ratio')

            # AVG
            y_avg = np.array([e['ratios']['avg'][ratio] for e in results])
            _plot_line(axes[2], times, y_avg, label=f'{ratio.upper()} Avg', color='tab:red',
                            interp=cst.INTERPOLATE_GRAPHS)
            _setup_ax(axes[2], f'Average - {ratio.upper()}', 'Ratio')

            fig.suptitle(f"{task_name} - {ratio.upper()}")
            plt.tight_layout()
            fig.savefig(os.path.join(self.save_dir, f"ratio_{ratio}_{task_name}.png"))
            plt.show()

    def plot_variations(self, results, task_name, bl_stats=None):
        if not cst.PRINT_ERDS and __name__ != "__main__": return

        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])

        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in cst.BANDS.keys():
                y = np.array([e['variations'][ch][band] for e in results]) * 1e12
                l = _plot_line(ax, times, y, label=band, interp=cst.INTERPOLATE_GRAPHS)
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

    def plot_metrics(self, comp_df, raw_df, metric_type, show_comb=cst.SHOW_FINAL_COMB, deepattnet_df=None, prob_map=None, test_res=None):
        # Configuration for column mapping and titles
        config = {
            'att': {
                'col_calc': 'ATTENTION',
                'col_emo': 'PM.Attention.Scaled',
                'title': 'Attention',
                'bands': cst.METRICS_CONFIG['att']['bands'],
                'ratios': cst.METRICS_CONFIG['att']['ratios'],
            },
            'stress': {
                'col_calc': 'STRESS',
                'col_emo': 'PM.CognitiveStress.Scaled',
                'title': 'Stress',
                'bands': cst.METRICS_CONFIG['stress']['bands'],
                'ratios': cst.METRICS_CONFIG['stress']['ratios'],
            },
            'load': {
                'col_calc': 'COGNITIVE_LOAD',
                'col_emo': None,
                'title': 'Cognitive Load',
                'bands': cst.METRICS_CONFIG['cognload']['bands'],
                'ratios': cst.METRICS_CONFIG['cognload']['ratios'],
            }
        }

        cfg = config.get(metric_type)
        if not cfg: return

        fig = plt.figure(figsize=(16, 12))
        ax1 = plt.subplot(2, 2, 1)
        ax3 = plt.subplot(2, 2, 2, sharex=ax1)
        ax2 = plt.subplot(2, 2, 3, sharex=ax1)
        ax4 = plt.subplot(2, 2, 4, sharex=ax1)

        # Common time limits
        t_min = comp_df['start_timestamp'].min()
        t_max = comp_df['start_timestamp'].max()
        t_offset = comp_df['start_timestamp'].iloc[0] - comp_df['start_timestamp_rel'].iloc[0]

        # 1. Background/Main Plot for ax1
        x_calc = comp_df['start_timestamp_rel']
        
        # Style for bands based on show_comb
        band_style = '--' if show_comb else '-'
        band_alpha = 0.4 if show_comb else 1.0
        
        # Determine which axis to use for bands
        # If show_comb is False, bands are the main plot, so use ax1 directly
        ax_bands = ax1.twinx() if show_comb else ax1

        for band in cfg.get('bands', []):
            for ch in ['T7', 'T8']:
                col = f"variations.{band}.{ch}"
                if col in comp_df.columns:
                    y_band = comp_df[col]
                    _plot_line(ax_bands, x_calc, y_band, label=f"{ch} {band}", color=None, style=band_style, alpha=band_alpha, interp=True)

        if show_comb:
            ax_bands.set_ylabel("Variation (%)", color='gray', alpha=0.6)
            ax_bands.tick_params(axis='y', labelcolor='gray')
            ax_bands.grid(False)
            
            # Plot main metric
            y_calc = comp_df[cfg['col_calc']]
            _plot_line(ax1, x_calc, y_calc, label=f"Computed {cfg['col_calc']}", color='tab:blue', interp=True)

            ax1.set_ylabel("Standardized Index", color='tab:blue')
            ax1.grid(True, alpha=0.3)
            ax1.set_zorder(ax_bands.get_zorder() + 1)
            ax1.patch.set_visible(False)
            
            # Combined legend for ax1 and ax_bands
            lines, labels = ax1.get_legend_handles_labels()
            lines2, labels2 = ax_bands.get_legend_handles_labels()
            ax1.legend(lines + lines2, labels + labels2, loc='upper right')
        else:
            # Only bands plotted
            ax1.set_ylabel("Variation (%)")
            ax1.legend(loc='upper right')
            ax1.grid(True, alpha=0.3)

        # 2. Plot Emotiv PM (if available)
        if cfg['col_emo'] and cfg['col_emo'] in raw_df.columns:
            last_before = raw_df[raw_df['Timestamp'] < t_min].tail(1)
            first_after = raw_df[raw_df['Timestamp'] > t_max].head(1)

            mask = (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
            raw_crop = raw_df.loc[mask].copy()

            if not last_before.empty and pd.isna(raw_crop[cfg['col_emo']].iloc[0]):
                raw_crop.loc[raw_crop.index[0], cfg['col_emo']] = last_before[cfg['col_emo']].values[0]

            if not first_after.empty and pd.isna(raw_crop[cfg['col_emo']].iloc[-1]):
                raw_crop.loc[raw_crop.index[-1], cfg['col_emo']] = first_after[cfg['col_emo']].values[0]

            raw_crop[cfg['col_emo']] = raw_crop[cfg['col_emo']].interpolate(method='linear')

            x_emo = raw_crop['Timestamp'] - t_offset
            y_emo = raw_crop[cfg['col_emo']]

            ax2.plot(x_emo, y_emo, label=f"Emotiv {cfg['col_emo']}", color='tab:orange', alpha=0.7)
            ax2.set_ylabel("Scaled Metric (0-1)")
            # ax2.set_ylim(0, 1)
            ax2.legend(loc='upper right')
        else:
            ax2.text(0.5, 0.5, "No Emotiv Reference Data Available", ha='center', transform=ax2.transAxes)

        ax2.grid(True, alpha=0.3)

        # 3. Plot Ratios
        for r_key in cfg.get('ratios', []):
            col_avg = f"ratios.{r_key}.avg"
            if col_avg in comp_df.columns:
                y_ratio = comp_df[col_avg]
                _plot_line(ax3, x_calc, y_ratio, label=f"Ratio {r_key.upper()}", interp=True)

        ax3.set_ylabel("Ratios")
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)

        # 4. Plot DeepAttNet results (if available)
        if deepattnet_df is not None and prob_map is not None:
            time_col = 'start_t'
            end_col = 'end_t'
            level_order = list(prob_map.keys())
            rel_min = comp_df['start_timestamp_rel'].min()
            rel_max = comp_df['start_timestamp_rel'].max()

            mask = (deepattnet_df[end_col] >= rel_min) & (deepattnet_df[time_col] <= rel_max)
            df_crop = deepattnet_df.loc[mask].copy()

            if not df_crop.empty:
                df_crop['start_idx'] = (df_crop[time_col]).round().astype(int)
                df_crop['end_idx'] = (df_crop[end_col]).round().astype(int)

                max_plot_idx = int(np.ceil(rel_max)) + 10  # +10 buffer
                max_data_idx = int(np.ceil(df_crop['end_idx'].max()))
                array_len = max(max_plot_idx, max_data_idx) + 1

                timeline_probs = np.zeros((array_len, len(level_order)))
                counts = np.zeros((array_len))

                for _, row in df_crop.iterrows():
                    s = int(row['start_idx'])
                    e = int(row['end_idx'])

                    if s >= array_len: continue
                    e = min(e, array_len)

                    if s >= e: continue

                    for i, col_name in enumerate(prob_map.values()):
                        val = row[col_name] if col_name in row else 0
                        timeline_probs[s:e, i] += val
                    counts[s:e] += 1

                counts[counts == 0] = 1
                avg_probs = timeline_probs / counts[:, np.newaxis]
                winning_class_idx = np.argmax(avg_probs, axis=1)

                ax4_probs = ax4.twinx()
                colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']
                t_axis = np.arange(array_len)

                plot_mask = (t_axis >= rel_min) & (t_axis <= rel_max)

                if not np.any(plot_mask):
                    plot_mask = slice(None)

                for i, level in enumerate(level_order):
                    ax4_probs.plot(t_axis[plot_mask], avg_probs[plot_mask, i], label=f'{level}',
                                   color=colors[i % len(colors)], linewidth=1.5, alpha=0.4, linestyle='--')

                ax4.step(t_axis[plot_mask], winning_class_idx[plot_mask], where='post',
                         color='black', label='Decision', zorder=10)

                ax4.set_yticks(range(len(level_order)))
                ax4.set_yticklabels(level_order, fontsize=9, fontweight='bold')
                ax4.set_ylabel('DeepAttNet')
                ax4.set_ylim(-0.5, len(level_order) - 0.5)

                ax4_probs.set_ylabel('Prob', color='gray')
                ax4_probs.tick_params(axis='y', labelcolor='gray')
                ax4_probs.set_ylim(0, 1.05)

                # Legenda Combinata
                h1, l1 = ax4.get_legend_handles_labels()
                h2, l2 = ax4_probs.get_legend_handles_labels()
                ax4.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='x-small', ncol=2, framealpha=0.8)

            else:
                ax4.text(0.5, 0.5, f"No Overlap Data\n(Req: {rel_min:.1f}-{rel_max:.1f}s)",
                         ha='center', va='center', transform=ax4.transAxes, color='red')
        else:
            ax4.text(0.5, 0.5, "DeepAttNet Results Not Provided", ha='center', transform=ax4.transAxes)

        ax4.grid(True, alpha=0.3)

        # Bottom label for ax2 and ax4 since they are in the second row
        ax2.set_xlabel("Time (s) from recording start")
        ax4.set_xlabel("Time (s) from recording start")
        # Ensure ax3 doesn't have xlabel if it's in the top row (it currently does in the code I'm replacing)
        ax3.set_xlabel("") 

        plt.suptitle(cfg['title'])
        plt.tight_layout()
        plt.show()

    def plot_deepattnet_results(self, df, prob_map, time_col='start_t', end_col='end_t', title='Classification Timeline'):
        level_order = list(prob_map.keys())
        max_time = int(np.ceil(df[end_col].max()))

        # 1. Data Aggregation
        timeline_probs = np.zeros((max_time + 1, len(level_order)))
        counts = np.zeros((max_time + 1))

        for _, row in df.iterrows():
            start = int(row[time_col])
            end = int(row[end_col])
            end = min(end, max_time)

            if start >= end: continue

            for i, col_name in enumerate(prob_map.values()):
                timeline_probs[start:end, i] += row[col_name]
            counts[start:end] += 1

        counts[counts == 0] = 1
        avg_probs = timeline_probs / counts[:, np.newaxis]
        winning_class_idx = np.argmax(avg_probs, axis=1)

        # 2. Plotting
        fig, ax1 = plt.subplots(figsize=(16, 6))

        # Create a secondary y-axis for probabilities
        ax2 = ax1.twinx()

        colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']

        # A. Background: Probability Lines (ax2)
        t_axis = np.arange(max_time + 1)
        for i, level in enumerate(level_order):
            ax2.plot(t_axis, avg_probs[:, i], label=f'{level} (prob)',
                     color=colors[i], linewidth=2, alpha=0.4, linestyle='--')

        # B. Foreground: Discrete Step Classification (ax1)
        ax1.step(t_axis, winning_class_idx, where='post',
                 color='black', label='Final Decision', zorder=10)

        # Formatting Left Axis (Classes)
        ax1.set_yticks(range(len(level_order)))
        ax1.set_yticklabels(level_order, fontsize=11, fontweight='bold')
        ax1.set_ylabel('Classification', fontsize=12)
        ax1.set_ylim(-0.5, len(level_order) - 0.5)
        ax1.grid(True, axis='x', linestyle=':', alpha=0.5)

        # Formatting Right Axis (Probabilities)
        ax2.set_ylabel('Probability', fontsize=12)
        ax2.set_ylim(0, 1.05)

        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_xlim(0, max_time)
        plt.title(title, fontsize=14)

        # Combine legends
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc='upper left', framealpha=0.9)

        plt.tight_layout()
        plt.show()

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
        # 1. Load Raw (Emotiv PM)
        df_raw = load_csv_dialog("Select RAW EMOTIV file", header=1)

        # Isolate specific columns defined by user
        cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8', 'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled']
        available_cols = [str(c) for c in cols_to_keep if c in df_raw.columns]
        df_raw = df_raw[available_cols].copy()

        plotter = Plotter()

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
            print("No metrics loaded. Exiting.")
            return

        try:
            df_test_res = load_csv_dialog("Select TEST RESULT file")
        except Exception:
            print("No test result loaded. Exiting")
            return

    except Exception as e:
        print(f"Error loading files: {e}")
        return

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
            
        plotter.plot_metrics(df,
                             df_raw,
                             metric_type=key,
                             deepattnet_df=dan_df,
                             prob_map=dan_prob_map,
                             test_res=df_test_res)


if __name__ == "__main__":
    main()