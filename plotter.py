import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import mplcursors
import os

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

        fig.canvas.manager.set_window_title(f"{cst.STEP[id]} PSD")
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
        fig.canvas.manager.set_window_title(f"{cst.STEP[id]} Bandpowers")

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
            fig.canvas.manager.set_window_title(f"{cst.STEP[id]} - {ratio.upper()}")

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
                line_erds_t7, = ax_t7.plot(xs, ys_erds_t7, label=f'ERDS {band}', color='red', linewidth=2)

                spline_bp_t7 = make_interp_spline(x, y_bp_t7, k=3)
                ys_bp_t7 = spline_bp_t7(xs)
                line_bp_t7, = ax_t7_bands.plot(xs, ys_bp_t7, label=f'{band} power', alpha=0.3, linestyle='--')
            else:
                line_erds_t7, = ax_t7.plot(x, y_erds_t7, label=f'ERDS {band}', color='red', linewidth=2)
                line_bp_t7, = ax_t7_bands.plot(x, y_bp_t7, label=f'{band} power', alpha=0.3, linestyle='--')

            lines_to_cursor.append(line_erds_t7)
            lines_to_cursor.append(line_bp_t7)
            ax_t7_bands.axhline(y=baseline_global['T7'][band]['median'], label=f'Baseline {band}', alpha=0.3, linestyle='--', color='green')

            ax_t7.set_xlabel('Time (s)')
            ax_t7.set_ylabel('ERDS (%)')
            ax_t7_bands.set_ylabel('Power (V^2/Hz)', alpha=0.5)
            ax_t7.set_title(f'T7 - {band.upper()} ERDS')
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
                line_erds_t8, = ax_t8.plot(xs, ys_erds_t8, label=f'ERDS {band}', color='red', linewidth=2)

                spline_bp_t8 = make_interp_spline(x, y_bp_t8, k=3)
                ys_bp_t8 = spline_bp_t8(xs)
                line_bp_t8, = ax_t8_bands.plot(xs, ys_bp_t8, label=f'{band} power', alpha=0.3, linestyle='--')
            else:
                line_erds_t8, = ax_t8.plot(x, y_erds_t8, label=f'ERDS {band}', color='red', linewidth=2)
                line_bp_t8, = ax_t8_bands.plot(x, y_bp_t8, label=f'{band} power', alpha=0.3, linestyle='--')

            lines_to_cursor.append(line_erds_t8)
            lines_to_cursor.append(line_bp_t8)
            ax_t8_bands.axhline(y=baseline_global['T8'][band]['median'], label=f'Baseline {band}', alpha=0.3, linestyle='--', color='green')

            ax_t8.set_xlabel('Time (s)')
            ax_t8.set_ylabel('ERDS (%)')
            ax_t8_bands.set_ylabel('Power (V^2/Hz)', alpha=0.5)
            ax_t8.set_title(f'T8 - {band.upper()} ERDS')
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
            fig.canvas.manager.set_window_title(f'ERDS - {band.upper()}')

            # Save figure
            filename = f"erds_{band}.png"
            filepath = os.path.join(self.save_dir, filename)
            fig.savefig(filepath, dpi=300, bbox_inches='tight')

            plt.show()

        return


    def plot_cognitive_load(self, bands, ratio):
        if not cst.PRINT_COGNLOAD:
            return



        return


    def plot_attention(self):
        if not cst.PRINT_ATTENTION:
            return

        return


    def plot_stress(self):
        if not cst.PRINT_STRESS:
            return

        return