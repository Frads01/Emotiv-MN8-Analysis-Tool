"""Base EEG plotting helpers for raw traces, PSD, TFR, bandpowers, and ratios."""

import os
import shutil

import matplotlib.pyplot as plt
import numpy as np

from .. import CONSTANTS as cst
from .utils import plot_line, _setup_ax, _variation_unit_label, add_plot_tooltips


class BasePlotter:
    """Create and save low-level diagnostic plots for EEG segments."""

    def __init__(self, save_dir=None, reset_dir=False):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'base_plots')
        if reset_dir and os.path.isdir(self.save_dir):
            shutil.rmtree(self.save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_raw(self, raw, task_name):
        """Save channel-wise raw EEG traces for one task segment."""
        data, times = raw.get_data(picks="eeg", return_times=True)
        ch_names = raw.ch_names
        
        fig, axes = plt.subplots(len(ch_names), 1, figsize=(12, 3 * len(ch_names)), sharex=True)
        if len(ch_names) == 1:
            axes = [axes]
            
        for i, ch_name in enumerate(ch_names):
            axes[i].plot(times, data[i] * 1e6, color='#2c3e50', linewidth=0.8)  # Convert V to µV
            _setup_ax(axes[i], f"{ch_name} Raw Signal", "Amplitude (µV)")
            axes[i].grid(True, linestyle='--', alpha=0.5)
            
        fig.suptitle(f"{task_name} - Raw EEG Signals", fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f"raw_{task_name}.png")
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    def plot_psd(self, raw, task_name):
        """Save channel-wise Welch PSD plots with configured band highlights."""
        n_fft = min(256, int(raw.n_times))
        spectrum = raw.compute_psd(
            method='welch', fmin=1.0, fmax=45.0,
            n_fft=256,
            n_per_seg=256,
            n_overlap=128,
            verbose=False
        )
        psds, freqs = spectrum.get_data(return_freqs=True)
        ch_names = raw.ch_names
        
        fig, axes = plt.subplots(len(ch_names), 1, figsize=(12, 3 * len(ch_names)), sharex=True)
        if len(ch_names) == 1:
            axes = [axes]
            
        for i, ch_name in enumerate(ch_names):
            psd_uv = psds[i] * 1e12  # Convert to µV²/Hz
            axes[i].plot(freqs, psd_uv, color='#e74c3c', linewidth=1.5)
            
            # Highlight frequency bands (excluding 'beta')
            colors = ['#3498db', '#2ecc71', '#9b59b6', '#f1c40f', '#e67e22']
            color_idx = 0
            for band, (fmin, fmax) in cst.BANDS.items():
                if band == 'beta':
                    continue
                band_mask = (freqs >= fmin) & (freqs <= fmax)
                axes[i].fill_between(freqs[band_mask], psd_uv[band_mask], alpha=0.2, 
                                     color=colors[color_idx % len(colors)], label=f"{band.upper()} ({fmin}-{fmax} Hz)")
                color_idx += 1
            
            _setup_ax(axes[i], f"{ch_name} Power Spectral Density", "PSD (µV²/Hz)")
            axes[i].set_yscale('log')
            axes[i].set_xlabel("Frequency (Hz)")
            axes[i].grid(True, linestyle='--', alpha=0.5, which="both")
            axes[i].legend(loc='upper right')
            
        fig.suptitle(f"{task_name} - PSD of Bands", fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f"psd_{task_name}.png")
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    def plot_tfr(self, raw, task_name):
        """Save channel-wise Morlet time-frequency representations."""
        import mne
        from mne.time_frequency import tfr_array_morlet
        
        sfreq = raw.info['sfreq']
        ch_names = raw.ch_names
        data = raw.get_data(picks="eeg")
        times = raw.times
        
        freqs = np.linspace(4.0, 30.0, 100)
        data_reshaped = data[np.newaxis, :, :]
        n_cycles = freqs / 2.0
        
        power = tfr_array_morlet(
            data_reshaped, sfreq=sfreq, freqs=freqs, 
            n_cycles=n_cycles, output='power', verbose=False
        )
        power = power[0]  # shape: (n_channels, n_freqs, n_times)
        
        fig, axes = plt.subplots(len(ch_names), 1, figsize=(12, 4 * len(ch_names)), sharex=True)
        if len(ch_names) == 1:
            axes = [axes]
            
        for i, ch_name in enumerate(ch_names):
            power_db = 10 * np.log10(np.maximum(power[i] * 1e12, 1e-5))  # Convert to dB (µV²)
            im = axes[i].pcolormesh(
                times, freqs, power_db, 
                shading='gouraud', cmap='jet'
            )
            
            self._add_band_annotations(axes[i], times, freqs)
            _setup_ax(axes[i], f"{ch_name} Time-Frequency Representation (Morlet Wavelet)", "Frequency (Hz)")
            self._format_time_axis(axes[i])
            
            cbar = fig.colorbar(im, ax=axes[i], pad=0.02)
            cbar.set_label('Power (dB re 1 µV²)')
            
        fig.suptitle(f"{task_name} - Time-Frequency Analysis", fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f"tfr_{task_name}.png")
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    def plot_bandpowers(self, results, task_name, bands_filter=None, bl_stats=None):
        """Plot per-channel bandpower time series when enabled in constants."""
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
                    
                    # Recupero BL info se disponibile
                    l = plot_line(ax, times, y, label=f"{band}")
                    lines.append(l)
            _setup_ax(ax, f'{ch} Bandpowers', 'Power (µV²/Hz)')
            add_plot_tooltips(lines, unit='µV²/Hz')
        fig.suptitle(f"{task_name} - Bandpowers")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"bp_{task_name}.png"))
        plt.show()

    def plot_ratios(self, results, task_name, ratios_filter=None, bl_stats=None):
        """Plot ratio time series when enabled in constants."""
        if not cst.PLOT_RATIO: return
        print("Plotting Ratios...")
        times = np.array([e['start_timestamp_rel'] for e in results])
        if ratios_filter is None:
            ratios_filter = list(results[0]['ratios'].keys())
        for ratio in ratios_filter:
            if ratio not in results[0]['ratios']:
                continue
            # Configurazione pannelli per metriche
            is_avg_only = results[0]['ratios'][ratio].get('T7') is None
            n_panels = 1 if is_avg_only else 3
            fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=True)
            if n_panels == 1:
                axes = [axes]
            if not is_avg_only:
                for i, ch in enumerate(['T7', 'T8']):
                    y = np.array([e['ratios'][ratio][ch] for e in results])
                    
                    l = plot_line(axes[i], times, y, label=f'{ratio.upper()} {ch}',
                              color='tab:blue' if i == 0 else 'tab:orange')
                    _setup_ax(axes[i], f'{ch} - {ratio.upper()}', 'Ratio (linear)')
                    add_plot_tooltips([l])
            
            y_avg = np.array([e['ratios'][ratio]['avg'] for e in results])
            l_avg = plot_line(axes[-1], times, y_avg, label=f'{ratio.upper()} Avg', color='tab:red')
            _setup_ax(axes[-1], f'Average - {ratio.upper()}', 'Ratio (linear)')
            add_plot_tooltips([l_avg])
            fig.suptitle(f"{task_name} - {ratio.upper()}")
            plt.tight_layout()
            fig.savefig(os.path.join(self.save_dir, f"ratio_{ratio}_{task_name}.png"))
            plt.show()

    def plot_variations(self, bp_results=None, ratio_results=None,
                        task_name="", bl_stats=None, bands_filter=None, ratios_filter=None):
        """Plot bandpower and ratio variations when enabled in constants."""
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
            # Assumiamo bl_stats sia un dizionario con 'bp' e 'ratio' keys o che sia passato direttamente il bp_stats
            bp_bl = bl_stats.get('bp') if isinstance(bl_stats, dict) and 'bp' in bl_stats else bl_stats
            
            if bands_filter is None:
                bands_filter = list(cst.BANDS.keys())
            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, band in enumerate(bands_filter):
                    if band in bp_results[0]['bandpower'][ch]:
                        y = np.array([e['bandpower'][ch][band] for e in bp_results])
                        color = bp_colors[i % len(bp_colors)]
                        
                        l = plot_line(ax, times, y, label=f"{band.upper()}", color=color)
                        lines.append(l)
                ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
                _setup_ax(ax, f'{ch} — Band Power Variations', unit_bp)
                add_plot_tooltips(lines, unit='%')
            plot_idx += 1

        # ---- Ratio Variations ----
        if ratio_results:
            rt_bl = bl_stats.get('ratio') if isinstance(bl_stats, dict) and 'ratio' in bl_stats else bl_stats

            if ratios_filter is None:
                ratios_filter = list(ratio_results[0]['ratios'].keys())

            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, ratio in enumerate(ratios_filter):
                    if ratio not in ratio_results[0]['ratios']:
                        continue
                    color = ratio_colors[i % len(ratio_colors)]

                    has_channel = ratio_results[0]['ratios'][ratio].get(ch) is not None
                    if has_channel:
                        y = np.array([e['ratios'][ratio][ch] for e in ratio_results])
                        l = plot_line(ax, times, y, label=f"{ratio.upper()}", color=color)
                    else:
                        y = np.array([e['ratios'][ratio]['avg'] for e in ratio_results])
                        l = plot_line(ax, times, y, label=f'{ratio.upper()} (avg)',
                                      color=color, style='--')
                    lines.append(l)

                ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
                _setup_ax(ax, f'{ch} — Ratio Variations', unit_ratio)
                add_plot_tooltips(lines)
            plot_idx += 1


        fig.suptitle(f"{task_name} — All Variations  [{unit_bp} / {unit_ratio}]")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"variations_{task_name}.png"))
        plt.show()

    def _add_band_annotations(self, ax, times, freqs):
        """Annotate frequency bands on a time-frequency axis."""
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
        """Format seconds as MM:SS on an axis."""
        from matplotlib.ticker import FuncFormatter
        def time_formatter(x, pos):
            mins = int(x // 60)
            secs = int(x % 60)
            return f"{mins:02d}:{secs:02d}"
        ax.xaxis.set_major_formatter(FuncFormatter(time_formatter))
