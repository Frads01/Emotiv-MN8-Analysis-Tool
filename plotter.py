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
            spline = make_interp_spline(x, y, k=2)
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

    def plot_metrics(self, comp_df, raw_df, metric_type, show_comb=False):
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

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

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
            t_min = comp_df['start_timestamp'].min()
            t_max = comp_df['start_timestamp'].max()
            t_offset = comp_df['start_timestamp'].iloc[0] - comp_df['start_timestamp_rel'].iloc[0]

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
        ax3.set_xlabel("Time (s) from recording start")
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)

        plt.suptitle(cfg['title'])
        plt.tight_layout()
        plt.show()

    def plot_deepattnet_results(self, states_sequence, level_order, step_seconds=5, title="Cognitive State Timeline"):
        n_levels = len(level_order)
        level_map = {label: i for i, label in enumerate(level_order)}

        duration = len(states_sequence) * step_seconds
        time_points = np.arange(0, duration, step_seconds)

        df = pd.DataFrame({
            'Time_Min': time_points,
            'State_Label': states_sequence
        })
        df['State_Num'] = df['State_Label'].map(level_map)

        cmap = plt.get_cmap('RdYlBu_r', n_levels)
        colors = {level_order[i]: cmap(i) for i in range(n_levels)}

        fig, ax = plt.subplots(figsize=(15, 6))

        ax.step(df['Time_Min'], df['State_Num'], where='post', color='black', linewidth=1, alpha=0.6)

        for i in range(len(df) - 1):
            t_start = df['Time_Min'].iloc[i]
            t_end = df['Time_Min'].iloc[i + 1]
            label = df['State_Label'].iloc[i]

            if pd.notna(label):
                ax.axvspan(t_start, t_end, color=colors[label], alpha=0.4, lw=0)

        ax.set_yticks(range(n_levels))
        ax.set_yticklabels(level_order, fontsize=11, fontweight='bold')

        y_ticks = ax.get_yticklabels()
        for i, tick in enumerate(y_ticks):
            tick.set_color(colors[level_order[i]])

        ax.set_xlabel('Time (seconds)')
        ax.set_title(title)
        ax.set_ylim(-0.5, n_levels - 0.5)  # Margine sopra e sotto
        ax.grid(True, axis='x', linestyle=':', alpha=0.5)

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

    except Exception as e:
        print(f"Error loading files: {e}")
        return

    # --- PLOTTING ---
    plotter = Plotter()

    for key, df in metrics_map.items():
        print(f"Plotting {key.upper()}...")
        plotter.plot_metrics(df, df_raw, metric_type=key)


if __name__ == "__main__":
    main()