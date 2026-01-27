import base64
import io
from mailbox import FormatError
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
import mplcursors
import os
import glob
import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import CONSTANTS as cst

class Plotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('RESULTS', 'plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_psd(self, psd, id):
        if not cst.PRINT_PSD:
            return

        fig = psd.plot(
            picks="eeg",
            exclude="bads",
            average=True,
            amplitude=False,
            dB=False,
        )

        fig.canvas.manager.set_window_title(f"{cst.TASKS[id]} PSD")
        plt.show()

    def plot_bandpowers(self, results, id, bands=cst.BANDS.keys(), info=None):
        if not cst.PRINT_BANDPOWERS:
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6))
        lines_to_cursor = []

        x = np.array([epoch['start_timestamp_rel'] for epoch in results])
        x_min, x_max = x.min(), x.max()

        # T7
        for band in bands:
            y = np.array([epoch['bandpower']['T7'][band] for epoch in results]) * 1e12
            if cst.INTERPOLATE_GRAPHS:
                xs = np.linspace(x.min(), x.max(), 300)
                spline = make_interp_spline(x, y, k=3)
                ys = spline(xs)
                line, = ax1.plot(xs, ys, label=band)
            else:
                line, = ax1.plot(x, y, label=band)
            lines_to_cursor.append(line)

        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Power (uV^2/Hz)')
        ax1.set_title(f'T7 Bandpowers')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax1.set_xlim(x_min, x_max)
        xticks = np.linspace(x_min, x_max, 7)
        ax1.set_xticks(xticks)
        ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

        # T8
        for band in bands:
            y = np.array([epoch['bandpower']['T8'][band] for epoch in results]) * 1e12
            if cst.INTERPOLATE_GRAPHS:
                xs = np.linspace(x.min(), x.max(), 300)
                spline = make_interp_spline(x, y, k=3)
                ys = spline(xs)
                line, = ax2.plot(xs, ys, label=band)
            else:
                line, = ax2.plot(x, y, label=band)
            lines_to_cursor.append(line)

        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Power (uV^2/Hz)')
        ax2.set_title(f'T8 Bandpowers')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(x_min, x_max)
        xticks = np.linspace(x_min, x_max, 7)
        ax2.set_xticks(xticks)
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

        cursor = mplcursors.cursor(lines_to_cursor, hover=True)
        
        @cursor.connect("add")
        def on_add(sel):
            x_val = sel.target[0]
            y_val = sel.target[1]
            sel.annotation.set(
                text=f"{sel.artist.get_label()}\nx: {x_val:.2f}s\ny: {y_val:.4e}",
                fontsize=9
            )
            sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

        plt.tight_layout()
        fig.canvas.manager.set_window_title(f"{cst.TASKS[id]} Bandpowers")

        # Save figure
        filename = f"bandpowers_step{id}.png"
        filepath = os.path.join(self.save_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches='tight')

        plt.show()

        return

    def plot_ratios(self, results, id, ratios=cst.RATIOS.keys(), info=None):
        if not cst.PRINT_RATIO:
            return

        x = np.array([epoch['start_timestamp_rel'] for epoch in results])
        x_min, x_max = x.min(), x.max()

        if cst.INTERPOLATE_GRAPHS:
            xs = np.linspace(x.min(), x.max(), 300)
        else:
            xs = x

        # Una figura per ogni ratio
        for ratio in ratios:
            fig, (ax_t7, ax_t8, ax_avg) = plt.subplots(3, 1, figsize=(14, 10))
            lines_to_cursor = []

            # T7
            ax_t7_bands = ax_t7.twinx()

            bands_t7 = {
                band: np.array([epoch['bandpower']['T7'][band] for epoch in results])
                for band in cst.RATIOS[ratio]
            }

            for band in cst.RATIOS[ratio]:
                if cst.INTERPOLATE_GRAPHS:
                    spline = make_interp_spline(x, bands_t7[band], k=3)
                    ys = spline(xs)
                else:
                    ys = bands_t7[band]
                ax_t7_bands.plot(xs, ys, label=band, alpha=0.3, linestyle='--')

            y_ratio_t7 = np.array([epoch['ratios']['T7'][ratio] for epoch in results])
            if cst.INTERPOLATE_GRAPHS:
                spline = make_interp_spline(x, y_ratio_t7, k=3)
                ys_ratio_t7 = spline(xs)
            else:
                ys_ratio_t7 = y_ratio_t7
            line_ratio_t7, = ax_t7.plot(xs, ys_ratio_t7, label=f'{ratio.upper()} T7', color='blue', linewidth=2)
            lines_to_cursor.append(line_ratio_t7)

            ax_t7.set_xlabel('Time (s)')
            ax_t7.set_ylabel('Ratio')
            ax_t7_bands.set_ylabel('Power', alpha=0.5)
            ax_t7.set_title(f'T7 - {ratio.upper()}')
            lines1, labels1 = ax_t7.get_legend_handles_labels()
            lines2, labels2 = ax_t7_bands.get_legend_handles_labels()
            ax_t7.legend(lines1 + lines2, labels1 + labels2)
            ax_t7.grid(True, alpha=0.3)
            ax_t7.set_xlim(x_min, x_max)
            xticks = np.linspace(x_min, x_max, 7)
            ax_t7.set_xticks(xticks)
            ax_t7.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

            # T8
            ax_t8_bands = ax_t8.twinx()

            bands_t8 = {
                band: np.array([epoch['bandpower']['T8'][band] for epoch in results])
                for band in cst.RATIOS[ratio]
            }

            for band in cst.RATIOS[ratio]:
                if cst.INTERPOLATE_GRAPHS:
                    spline = make_interp_spline(x, bands_t8[band], k=3)
                    ys = spline(xs)
                else:
                    ys = bands_t8[band]
                ax_t8_bands.plot(xs, ys, label=band, alpha=0.3, linestyle='--')

            y_ratio_t8 = np.array([epoch['ratios']['T8'][ratio] for epoch in results])
            if cst.INTERPOLATE_GRAPHS:
                spline = make_interp_spline(x, y_ratio_t8, k=3)
                ys_ratio_t8 = spline(xs)
            else:
                ys_ratio_t8 = y_ratio_t8
            line_ratio_t8, = ax_t8.plot(xs, ys_ratio_t8, label=f'{ratio.upper()} T8', color='orange', linewidth=2)
            lines_to_cursor.append(line_ratio_t8)

            ax_t8.set_xlabel('Time (s)')
            ax_t8.set_ylabel('Ratio')
            ax_t8_bands.set_ylabel('Power (V^2/Hz)', alpha=0.5)
            ax_t8.set_title(f'T8 - {ratio.upper()}')
            lines1, labels1 = ax_t8.get_legend_handles_labels()
            lines2, labels2 = ax_t8_bands.get_legend_handles_labels()
            ax_t8.legend(lines1 + lines2, labels1 + labels2)
            ax_t8.grid(True, alpha=0.3)
            ax_t8.set_xlim(x_min, x_max)
            xticks = np.linspace(x_min, x_max, 7)
            ax_t8.set_xticks(xticks)
            ax_t8.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

            # AVG
            # Curve T7 e T8 tratteggiate con alpha=0.3
            ax_avg.plot(xs, ys_ratio_t7, label=f'{ratio.upper()} T7', color='blue', linewidth=1, linestyle='--', alpha=0.3)
            ax_avg.plot(xs, ys_ratio_t8, label=f'{ratio.upper()} T8', color='orange', linewidth=1, linestyle='--', alpha=0.3)

            # Curva AVG in rosso
            y_ratio_avg = np.array([epoch['ratios']['avg'][ratio] for epoch in results])
            if cst.INTERPOLATE_GRAPHS:
                spline = make_interp_spline(x, y_ratio_avg, k=3)
                ys_ratio_avg = spline(xs)
            else:
                ys_ratio_avg = y_ratio_avg
            line_ratio_avg, = ax_avg.plot(xs, ys_ratio_avg, label=f'{ratio.upper()} AVG', color='red', linewidth=2)
            lines_to_cursor.append(line_ratio_avg)

            ax_avg.set_xlabel('Time (s)')
            ax_avg.set_ylabel('Ratio')
            ax_avg.set_title(f'AVG - {ratio.upper()}')
            ax_avg.legend()
            ax_avg.grid(True, alpha=0.3)
            ax_avg.set_xlim(x_min, x_max)
            xticks = np.linspace(x_min, x_max, 7)
            ax_avg.set_xticks(xticks)
            ax_avg.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

            cursor = mplcursors.cursor(lines_to_cursor, hover=True)

            @cursor.connect("add")
            def on_add(sel):
                x_val = sel.target[0]
                y_val = sel.target[1]
                sel.annotation.set(
                    text=f"{sel.artist.get_label()}\nx: {x_val:.2f}s\ny: {y_val:.4e}",
                    fontsize=9
                )
                sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

            fig.tight_layout()
            fig.canvas.manager.set_window_title(f"{cst.TASKS[id]} - {ratio.upper()}")

            # Salva il plot
            save_path = os.path.join(self.save_dir, f'ratio_{ratio}_step{id}.png')
            fig.savefig(save_path, dpi=300, bbox_inches='tight')

            plt.show()

        return

    def plot_erds(self, erds, baseline_global, epoch_bp, bands=cst.BANDS.keys()):
        if not cst.PRINT_ERDS:
            return

        x = np.array([epoch['start_timestamp_rel'] for epoch in epoch_bp])
        x_min, x_max = x.min(), x.max()

            
        for idx, band in enumerate(bands):
            fig, (ax_t7, ax_t8) = plt.subplots(2, 1, figsize=(14, 6))
            lines_to_cursor = []

            # T7
            ax_t7_bands = ax_t7.twinx()

            y_erds_t7 = np.array([epoch[band]['T7'] for epoch in erds])
            y_bp_t7 = np.array([epoch['bandpower']['T7'][band] for epoch in epoch_bp])

            if cst.INTERPOLATE_GRAPHS:
                xs = np.linspace(x.min(), x.max(), 300)
                spline_erds_t7 = make_interp_spline(x, y_erds_t7, k=3)
                ys_erds_t7 = spline_erds_t7(xs)
                line_erds_t7, = ax_t7.plot(xs, ys_erds_t7, label=f'Variations {band}', color='red', linewidth=2)

                spline_bp_t7 = make_interp_spline(x, y_bp_t7, k=3)
                ys_bp_t7 = spline_bp_t7(xs)
                line_bp_t7, = ax_t7_bands.plot(xs, ys_bp_t7, label=f'{band} power', alpha=0.3, linestyle='--')
            else:
                line_erds_t7, = ax_t7.plot(x, y_erds_t7, label=f'Variations {band}', color='red', linewidth=2)
                line_bp_t7, = ax_t7_bands.plot(x, y_bp_t7, label=f'{band} power', alpha=0.3, linestyle='--')

            lines_to_cursor.append(line_erds_t7)
            lines_to_cursor.append(line_bp_t7)
            ax_t7_bands.axhline(y=baseline_global['T7'][band]['median'], label=f'Baseline {band}', alpha=0.3, linestyle='--', color='green')

            ax_t7.set_xlabel('Time (s)')
            ax_t7.set_ylabel('Variations (%)')
            ax_t7_bands.set_ylabel('Power (V^2/Hz)', alpha=0.5)
            ax_t7.set_title(f'T7 - {band.upper()} Variations')
            lines1, labels1 = ax_t7.get_legend_handles_labels()
            lines2, labels2 = ax_t7_bands.get_legend_handles_labels()
            ax_t7.legend(lines1 + lines2, labels1 + labels2)
            ax_t7.grid(True, alpha=0.3)

            ax_t7.set_xlim(x_min, x_max)
            xticks = np.linspace(x_min, x_max, 7)
            ax_t7.set_xticks(xticks)
            ax_t7.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

            baseline_val_t7 = baseline_global['T7'][band]['median']
            ax_t7_bands.axhline(y=0, alpha=0)
            fig.canvas.draw()
            current_yticks_t7 = [t for t in ax_t7_bands.get_yticks()]
            min_dist = (max(current_yticks_t7) - min(current_yticks_t7)) * 0.1 if current_yticks_t7 else 0
            if all(abs(t - baseline_val_t7) > min_dist for t in current_yticks_t7):
                new_yticks_t7 = sorted(current_yticks_t7 + [baseline_val_t7])
                ax_t7_bands.set_yticks(new_yticks_t7)
            
            ax_t7_bands.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.2e}'))
            fig.canvas.draw()
            for label in ax_t7_bands.get_yticklabels():
                try:
                    val = float(label.get_text().replace('−', '-').replace('×10', 'e').replace('^', ''))
                    if abs(val - baseline_val_t7) / max(abs(baseline_val_t7), 1e-15) < 0.01:
                        label.set_fontweight('bold')
                        label.set_color('green')
                except:
                    pass

            # T8
            ax_t8_bands = ax_t8.twinx()

            y_erds_t8 = np.array([epoch[band]['T8'] for epoch in erds])
            y_bp_t8 = np.array([epoch['bandpower']['T8'][band] for epoch in epoch_bp])

            if cst.INTERPOLATE_GRAPHS:
                xs = np.linspace(x.min(), x.max(), 300)
                spline_erds_t8 = make_interp_spline(x, y_erds_t8, k=3)
                ys_erds_t8 = spline_erds_t8(xs)
                line_erds_t8, = ax_t8.plot(xs, ys_erds_t8, label=f'Variations {band}', color='red', linewidth=2)

                spline_bp_t8 = make_interp_spline(x, y_bp_t8, k=3)
                ys_bp_t8 = spline_bp_t8(xs)
                line_bp_t8, = ax_t8_bands.plot(xs, ys_bp_t8, label=f'{band} power', alpha=0.3, linestyle='--')
            else:
                line_erds_t8, = ax_t8.plot(x, y_erds_t8, label=f'Variations {band}', color='red', linewidth=2)
                line_bp_t8, = ax_t8_bands.plot(x, y_bp_t8, label=f'{band} power', alpha=0.3, linestyle='--')

            lines_to_cursor.append(line_erds_t8)
            lines_to_cursor.append(line_bp_t8)
            ax_t8_bands.axhline(y=baseline_global['T8'][band]['median'], label=f'Baseline {band}', alpha=0.3, linestyle='--', color='green')

            ax_t8.set_xlabel('Time (s)')
            ax_t8.set_ylabel('Variations (%)')
            ax_t8_bands.set_ylabel('Power (V^2/Hz)', alpha=0.5)
            ax_t8.set_title(f'T8 - {band.upper()} Variations')
            lines1, labels1 = ax_t8.get_legend_handles_labels()
            lines2, labels2 = ax_t8_bands.get_legend_handles_labels()
            ax_t8.legend(lines1 + lines2, labels1 + labels2)
            ax_t8.grid(True, alpha=0.3)

            ax_t8.set_xlim(x_min, x_max)
            xticks = np.linspace(x_min, x_max, 7)
            ax_t8.set_xticks(xticks)
            ax_t8.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.1f}'))

            baseline_val_t8 = baseline_global['T8'][band]['median']
            fig.canvas.draw()
            current_yticks_t8 = [t for t in ax_t8_bands.get_yticks()]
            min_dist = (max(current_yticks_t8) - min(current_yticks_t8)) * 0.1 if current_yticks_t8 else 0
            if all(abs(t - baseline_val_t8) > min_dist for t in current_yticks_t8):
                new_yticks_t8 = sorted(current_yticks_t8 + [baseline_val_t8])
                ax_t8_bands.set_yticks(new_yticks_t8)
            
            ax_t8_bands.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f'{v:.2e}'))
            fig.canvas.draw()
            for label in ax_t8_bands.get_yticklabels():
                try:
                    val = float(label.get_text().replace('−', '-').replace('×10', 'e').replace('^', ''))
                    if abs(val - baseline_val_t8) / max(abs(baseline_val_t8), 1e-15) < 0.01:
                        label.set_fontweight('bold')
                        label.set_color('green')
                except:
                    pass
            
            cursor = mplcursors.cursor(lines_to_cursor, hover=True)
            
            @cursor.connect("add")
            def on_add(sel):
                x_val = sel.target[0]
                y_val = sel.target[1]
                sel.annotation.set(
                    text=f"{sel.artist.get_label()}\nx: {x_val:.2f}s\ny: {y_val:.4e}",
                    fontsize=9
                )
                sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

            fig.tight_layout()
            fig.canvas.manager.set_window_title(f'Variations - {band.upper()}')

            # Save figure
            filename = f"erds_{band}.png"
            filepath = os.path.join(self.save_dir, filename)
            fig.savefig(filepath, dpi=300, bbox_inches='tight')

            plt.show()

        return

    def plot_distribution(self, data_array, id=None):
        data = np.random.normal(loc=50, scale=15, size=1000)
        print(f"Media: {np.mean(data):.2f}")
        print(f"Deviazione Standard: {np.std(data):.2f}")

        plt.figure(figsize=(10, 6))

        sns.histplot(data, kde=True, stat="density", label='Dati Reali', color='skyblue')

        mu, std = stats.norm.fit(data)
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 100)
        p = stats.norm.pdf(x, mu, std)

        plt.plot(x, p, 'r--', linewidth=2, label=f'Fit Normale (mu={mu:.2f}, std={std:.2f})')
        plt.title(f'{id}')
        plt.legend()
        plt.show()

    def plot_combination(self, times, bands, indexes, type=None):
        if (not cst.PRINT_COGNLOAD and type == 'cognload') or \
            (not cst.PRINT_ATTENTION and type == 'att') or \
            (not cst.PRINT_STRESS and type == 'stress'):
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        try:
            for i, band_data in enumerate(bands):
                ax1.plot(times, band_data,
                         linestyle='--',
                         alpha=0.7,
                         label=f'{cst.METRICS_CONFIG[type][0][i]}')
        except TypeError:
            ax1.plot(times, bands, linestyle='--', color='gray', label=f'{cst.METRICS_CONFIG[type][0]}')

        ax1.set_ylabel("Variation (%)")
        ax1.set_title("Bands (Reference)")
        ax1.grid(True, which='both', linestyle=':', alpha=0.6)
        ax1.legend(loc='upper right')

        try:
            for i, index_data in enumerate(indexes):
                ax2.plot(times, index_data,
                         linewidth=2,
                         label=f'{cst.METRICS_CONFIG[type][1][i]}')
        except TypeError:
            ax2.plot(times, indexes, linewidth=2, color='blue', label=f'{cst.METRICS_CONFIG[type][1]}')

        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Value")
        ax2.set_title("Indexes")
        ax2.grid(True, which='both', linestyle='-', alpha=0.3)
        ax2.legend(loc='upper right')

        title = ""
        match type:
            case "cognload":
                title = "Cognitive Load"
            case "att":
                title = "Attention"
            case "stress":
                title = "Stress"

        plt.suptitle(f"{title}")
        plt.tight_layout()
        plt.show()


def parse_csv(contents, header_row=1):
    def parse_csv_to_dict(filepath, header_row=1):
        try:
            return pd.read_csv(filepath, header=header_row).to_dict(orient='list')

        except Exception as e:
            raise e

    if contents is None:
        return None
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        s = io.StringIO(decoded.decode('utf-8', errors='ignore'))
        return parse_csv_to_dict(s, header_row=header_row)
    except Exception as e:
        raise e

def process_data(emo_csvs, res_csvs):

    emo_data, res_data = {}, {}

    for p in emo_csvs:
        p = str(p)
        if "intervalMarker" in os.path.basename(p):
            key, h_row = 'markers', 0
        else:
            key, h_row = 'data', 1

        emo_data[key] = pd.read_csv(p, header=h_row)

    for p in res_csvs:
        p = str(p)
        fn = os.path.basename(p)
        vn = os.path.splitext(fn)[0]
        res_data[vn] = pd.read_csv(p, header=h_row)

    return emo_data, res_data

# -----------------

def main():
    root = tk.Tk()
    root.withdraw()
    plot = Plotter()

    # emofolder = filedialog.askdirectory(title="Select Emotiv folder")
    # resfolder = filedialog.askdirectory(title="Select Result folder")

    emofolder = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\records\AIO-stroop_251222_163940"
    resfolder = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\RESULTS\record_20251222_163633_MN8_413186_2025\csv"

    if emofolder and resfolder:
        emo_csvs = list(Path(emofolder).rglob('*.csv'))
        res_csvs = list(Path(resfolder).rglob('*.csv'))

        if emo_csvs and res_csvs:
            print(f"Found {len(emo_csvs) + len(res_csvs)} .csv file:")
            for file in emo_csvs + res_csvs:
                print(f"- {file}")
        else:
            raise FileNotFoundError(".csv not found.")

    else:
        raise FileNotFoundError(emofolder, resfolder)

    emo_data, res_data = process_data(emo_csvs, res_csvs)

    # for k, v in res_data.items():
    #     for h, c in v.items():
    #         if isinstance(c, pd.Series):
    #             plot.plot_distribution(c[1], id=h)
    #         else:
    #             plot.plot_distribution(c, id=h)

    # Plot Cognitive Load
    cl_res = {k: v for k, v in res_data.items() if k.endswith('cognitive_load')}
    for k, v in cl_res.items():
        print(f"{k}, {v}")

    # Plot Attention
    att_res = {k: v for k, v in res_data.items() if k.endswith('attention')}
    for k, v in att_res.items():
        print(f"{k}, {v}")

    # Plot Stress
    stress_res = {k: v for k, v in res_data.items() if k.endswith('stress')}
    for k, v in stress_res.items():
        print(f"{k}, {v}")


    return


if __name__ == "__main__":
    main()