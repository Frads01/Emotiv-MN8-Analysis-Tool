from . import *
import shutil
from .utils import _plot_line, _setup_ax, _variation_unit_label


class BasePlotter:
    def __init__(self, save_dir=None, reset_dir=False):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'base_plots')
        if reset_dir and os.path.isdir(self.save_dir):
            shutil.rmtree(self.save_dir)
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

    def plot_bandpowers(self, results, task_name, bands_filter=None):
        if not cst.PLOT_BANDPOWERS: return
        print("Plotting Bandpowers...")
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        times = np.array([e['start_timestamp_rel'] for e in results])
        if bands_filter is None:
            bands_filter = list(results[0]['bandpower']['T7'].keys())
        for ax, ch in zip(axes, ['T7', 'T8']):
            lines = []
            for band in bands_filter:
                if band in results[0]['bandpower'][ch]:
                    y = np.array([e['bandpower'][ch][band] for e in results])
                    l = _plot_line(ax, times, y, label=band)
                    lines.append(l)
            _setup_ax(ax, f'{ch} Bandpowers', 'Power (µV²/Hz)')
            mplcursors.cursor(lines, hover=True).connect("add", lambda sel: sel.annotation.set_text(
                f"{sel.artist.get_label()}: {sel.target[1]:.2e}"))
        fig.suptitle(f"{task_name} - Bandpowers")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"bp_{task_name}.png"))
        plt.show()

    def plot_ratios(self, results, task_name, ratios_filter=None):
        if not cst.PLOT_RATIO: return
        print("Plotting Ratios...")
        times = np.array([e['start_timestamp_rel'] for e in results])
        if ratios_filter is None:
            ratios_filter = list(results[0]['ratios'].keys())
        for ratio in ratios_filter:
            if ratio not in results[0]['ratios']:
                continue
            # AA ha solo avg — usa 2 pannelli invece di 3
            is_avg_only = results[0]['ratios'][ratio].get('T7') is None
            n_panels = 1 if is_avg_only else 3
            fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=True)
            if n_panels == 1:
                axes = [axes]
            if not is_avg_only:
                for i, ch in enumerate(['T7', 'T8']):
                    y = np.array([e['ratios'][ratio][ch] for e in results])
                    _plot_line(axes[i], times, y, label=f'{ratio.upper()} {ch}',
                               color='tab:blue' if i == 0 else 'tab:orange')
                    _setup_ax(axes[i], f'{ch} - {ratio.upper()}', 'Ratio (linear)')
            y_avg = np.array([e['ratios'][ratio]['avg'] for e in results])
            _plot_line(axes[-1], times, y_avg, label=f'{ratio.upper()} Avg', color='tab:red')
            _setup_ax(axes[-1], f'Average - {ratio.upper()}', 'Ratio (linear)')
            fig.suptitle(f"{task_name} - {ratio.upper()}")
            plt.tight_layout()
            fig.savefig(os.path.join(self.save_dir, f"ratio_{ratio}_{task_name}.png"))
            plt.show()

    def plot_variations(self, bp_results=None, ratio_results=None,
                        task_name="", bl_stats=None, bands_filter=None, ratios_filter=None):
        if not cst.PLOT_VARIATIONS: return
        print("Plotting Variations...")

        # FIX #1 — palette estesa per evitare IndexError con >2 bande
        bp_colors     = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71',
                         '#9b59b6', '#f39c12', '#1abc9c', '#e91e63']
        ratio_colors  = ['#16a085', '#8e44ad', '#27ae60', '#2980b9',
                         '#c0392b', '#d35400', '#7f8c8d', '#2c3e50']

        unit_bp    = _variation_unit_label('bp')
        unit_ratio = _variation_unit_label('ratio')

        num_plots = sum([bp_results is not None,
                         ratio_results is not None])
        if num_plots == 0:
            return

        fig, axes = plt.subplots(num_plots, 2, figsize=(16, 5 * num_plots), sharex=True)
        if num_plots == 1:
            axes = axes.reshape(1, -1)

        times = None
        if bp_results:
            times = np.array([e['start_timestamp_rel'] for e in bp_results])
        elif ratio_results:
            times = np.array([e['start_timestamp_rel'] for e in ratio_results])

        plot_idx = 0

        # ---- Band Power Variations ----
        if bp_results:
            if bands_filter is None:
                bands_filter = list(cst.BANDS.keys())
            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, band in enumerate(bands_filter):
                    if band in bp_results[0]['bandpower'][ch]:
                        y = np.array([e['bandpower'][ch][band] for e in bp_results])
                        color = bp_colors[i % len(bp_colors)]
                        l = _plot_line(ax, times, y, label=band.upper(), color=color)
                        lines.append(l)
                ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
                _setup_ax(ax, f'{ch} — Band Power Variations', unit_bp)
                if lines:
                    cursor = mplcursors.cursor(lines, hover=True)
                    cursor.connect("add", lambda sel: sel.annotation.set_text(
                        f"{sel.artist.get_label()}\nt: {sel.target[0]:.1f}s\n"
                        f"val: {sel.target[1]:.2f}"))
            plot_idx += 1

        # ---- Ratio Variations ----
        if ratio_results:
            if ratios_filter is None:
                ratios_filter = list(ratio_results[0]['ratios'].keys())

            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, ratio in enumerate(ratios_filter):
                    if ratio not in ratio_results[0]['ratios']:
                        continue
                    color = ratio_colors[i % len(ratio_colors)]
                    # FIX #5 — AA (avg-only): plotta avg come tratteggiato
                    has_channel = ratio_results[0]['ratios'][ratio].get(ch) is not None
                    if has_channel:
                        y = np.array([e['ratios'][ratio][ch] for e in ratio_results])
                        l = _plot_line(ax, times, y, label=ratio.upper(), color=color)
                    else:
                        y = np.array([e['ratios'][ratio]['avg'] for e in ratio_results])
                        l = _plot_line(ax, times, y, label=f'{ratio.upper()} (avg)',
                                       color=color, style='--')
                    lines.append(l)

                ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
                _setup_ax(ax, f'{ch} — Ratio Variations', unit_ratio)
                if lines:
                    cursor = mplcursors.cursor(lines, hover=True)
                    cursor.connect("add", lambda sel: sel.annotation.set_text(
                        f"{sel.artist.get_label()}\nt: {sel.target[0]:.1f}s\n"
                        f"val: {sel.target[1]:.2f}"))
            plot_idx += 1


        fig.suptitle(f"{task_name} — All Variations  [{unit_bp} / {unit_ratio}]")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"variations_{task_name}.png"))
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