import os
import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mplcursors
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.figure import Figure
from scipy.interpolate import make_interp_spline
import seaborn as sns

import CONSTANTS as cst


# ---------------------------------------------------------------------------
# Configurazione livelli cognitivi (coerente con classifier.py)
# ---------------------------------------------------------------------------

_LEVEL_COLORS = {
    'very_low':  '#2980b9',
    'low':       '#85c1e9',
    'neutral':   '#95a5a6',
    'high':      '#f39c12',
    'very_high': '#e74c3c',
}
_LEVEL_LABELS = {
    'very_low':  'Molto basso',
    'low':       'Basso',
    'neutral':   'Neutro',
    'high':      'Elevato',
    'very_high': 'Molto elevato',
}
_LEVEL_ORDER = ['very_low', 'low', 'neutral', 'high', 'very_high']


def _draw_z_threshold_lines(ax):
    """
    Linee orizzontali tratteggiare alle soglie Z-score documentate (Pope 1995).
    Da usare su qualsiasi asse che mostri variazioni normalizzate.
    """
    for z_val, color, label in [
        (-1.0, '#2980b9', 'very_low / low'),
        (-0.5, '#85c1e9', 'low / neutral'),
        ( 0.5, '#f39c12', 'neutral / high'),
        ( 1.0, '#e74c3c', 'high / very_high'),
    ]:
        ax.axhline(z_val, color=color, linestyle='--', linewidth=0.8,
                   alpha=0.6, label=f'z={z_val:+.1f} ({label})', zorder=1)


def _z_to_level(z_val):
    if z_val is None or np.isnan(z_val): return 'neutral'
    if z_val < -1.0: return 'very_low'
    if z_val < -0.5: return 'low'
    if z_val <  0.5: return 'neutral'
    if z_val <  1.0: return 'high'
    return 'very_high'


# ---------------------------------------------------------------------------
# Helpers globali (invariati)
# ---------------------------------------------------------------------------

def _setup_ax(ax, title, ylabel, xlabel='Time (s)', x_data=None, y_data=None):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if y_data is not None:
        y_min, y_max = np.nanmin(y_data), np.nanmax(y_data)
        y_range = y_max - y_min
        margin = y_range * 0.2
        ax.set_ylim(y_min - margin, y_max + margin)

    if x_data is not None:
        x_min, x_max = np.nanmin(x_data), np.nanmax(x_data)
        x_range = x_max - x_min
        margin = x_range * 0.2
        ax.set_xlim(x_min - margin, x_max + margin)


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


# ---------------------------------------------------------------------------
# DataLoader (invariato)
# ---------------------------------------------------------------------------

class DataLoader:

    @classmethod
    def load_all(cls):
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        # --- 1. File Emotiv **.pm.bp.csv ---
        print("Select Emotiv **.pm.bp.csv file: ", end="")
        emotiv_path = filedialog.askopenfilename(
            title="Select Emotiv pm.bp.csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not emotiv_path:
            raise ValueError("Emotiv file is required")
        print(emotiv_path)

        base_dir = os.path.dirname(emotiv_path)

        # --- 2. File risultati task ---
        print("Select task result CSV file: ", end="")
        result_path = filedialog.askopenfilename(
            title="Select task result CSV",
            initialdir=base_dir,
            filetypes=[("CSV files", "*.csv")]
        )
        print(result_path if result_path else "skipped")

        # Ricava il nome del task dal filename (es. "stroop_result.csv" → "stroop")
        task_name = None
        if result_path:
            basename = os.path.splitext(os.path.basename(result_path))[0]  # "stroop_result"
            task_name = basename.replace('_results', '').strip()
            print(f"Task detected: {task_name}")

        # --- 3. Caricamento Emotiv ---
        df_raw = cls._load_emotiv_from_path(emotiv_path)

        # --- 4. Caricamento risultati task ---
        df_test_res = None
        if result_path:
            try:
                df_test_res = pd.read_csv(result_path)
                print(f"Task results loaded: {os.path.basename(result_path)}")
            except Exception as e:
                print(f"Could not load task result file: {e}")

        # --- 5. Ricerca ricorsiva SAM40 / STEW ---
        df_mwl, df_str = cls._find_inference_files(base_dir)

        prob_map_mwl = {'Relaxed': 'prob_relax', 'NormalWL': 'prob_normal', 'HighWL': 'prob_high'}
        prob_map_str = {'Relax': 'relax', 'Stress': 'stress'}

        # --- 6. Ricerca metriche algoritmo in ANALYSIS_RES/{task}/ ---
        metrics_map = cls._find_algo_metrics(base_dir, task_name) if task_name else {}

        return df_raw, metrics_map, df_test_res, df_mwl, df_str, prob_map_mwl, prob_map_str, task_name

    # ------------------------------------------------------------------
    # Helpers interni
    # ------------------------------------------------------------------

    @classmethod
    def _load_emotiv_from_path(cls, path):
        try:
            df_raw = pd.read_csv(path, header=1)
            cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8',
                            'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled',
                            'EQ.OVERALL']
            available_cols = [c for c in cols_to_keep if c in df_raw.columns]
            print(f"Emotiv loaded: {os.path.basename(path)} ({len(df_raw)} rows)")
            return df_raw[available_cols].copy()
        except Exception as e:
            print(f"Error loading Emotiv file: {e}")
            return None

    @classmethod
    def _find_inference_files(cls, base_dir):
        """Cerca ricorsivamente file con 'sam40' o 'stew' nel nome (case-insensitive)."""
        df_mwl, df_str = None, None

        for dirpath, _, filenames in os.walk(base_dir):
            for fname in filenames:
                lower = fname.lower()
                full  = os.path.join(dirpath, fname)
                if 'stew' in lower and df_mwl is None:
                    try:
                        df_mwl = pd.read_csv(full)
                        print(f"STEW (MWL) inference loaded: {fname}")
                    except Exception as e:
                        print(f"Could not load STEW file {fname}: {e}")
                elif 'sam40' in lower and df_str is None:
                    try:
                        df_str = pd.read_csv(full)
                        print(f"SAM40 (Stress) inference loaded: {fname}")
                    except Exception as e:
                        print(f"Could not load SAM40 file {fname}: {e}")

        if df_mwl is None:
            print("[WARNING] No STEW inference file found.")
        if df_str is None:
            print("[WARNING] No SAM40 inference file found.")

        return df_mwl, df_str

    @classmethod
    def _find_algo_metrics(cls, base_dir, task_name):
        """
        Cerca in ANALYSIS_RES/{task_name}/ i file:
          1_{task}_cognitive_load.csv  → key 'load'
          2_{task}_stress.csv          → key 'stress'
          3_{task}_attention.csv       → key 'att'
        """
        metrics_map = {}
        task_path = os.path.join(base_dir, 'ANALYSIS_RES', task_name)

        if not os.path.isdir(task_path):
            print(f"[WARNING] Metrics folder not found: {task_path}")
            return metrics_map

        file_patterns = [
            ('load', f'1_{task_name}_cognitive_load.csv'),
            ('stress', f'2_{task_name}_stress.csv'),
            ('att', f'3_{task_name}_attention.csv'),
        ]

        for key, fname in file_patterns:
            fpath = os.path.join(task_path, fname)
            if os.path.isfile(fpath):
                try:
                    metrics_map[key] = pd.read_csv(fpath)
                    print(f"Algo metric loaded [{key}]: {fname}")
                except Exception as e:
                    print(f"Could not load {fname}: {e}")
            else:
                print(f"[WARNING] Not found: {fname}")

        return metrics_map

    # ------------------------------------------------------------------
    # Metodi legacy (mantenuti per compatibilità)
    # ------------------------------------------------------------------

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
            available_cols = [c for c in cols_to_keep if c in df_raw.columns]
            return df_raw[available_cols].copy()
        except Exception:
            print("No Emotiv RAW file selected. Exiting...")
            return None


# ---------------------------------------------------------------------------
# BasePlotter (invariato)
# ---------------------------------------------------------------------------

class BasePlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'base_plots')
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

            _setup_ax(ax, f'{ch} Bandpowers', 'Power (uV^2/Hz)')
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

    def plot_entropy(self, task_entropy, task_name):
        if not cst.PLOT_ENTROPY:
            return

        times = np.array([e['start_timestamp_rel'] for e in task_entropy])

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        for ax, ch in zip(axes, ['T7', 'T8']):
            y = np.array([e['spectral_entropy'][ch] for e in task_entropy])
            _plot_line(ax, times, y, label=f'{ch} Entropy', color='purple')
            _setup_ax(ax, f'{ch} Spectral Entropy', 'Entropy')

        fig.suptitle(f"{task_name} - Spectral Entropy")
        plt.tight_layout()
        fig.savefig(os.path.join(self.save_dir, f"entropy_{task_name}.png"))
        plt.show()

    def plot_variations(self, bp_results=None, ratio_results=None, entropy_results=None,
                        task_name="", bl_stats=None, bands_filter=None, ratios_filter=None):
        if not cst.PLOT_VARIATIONS: return

        print("Plotting Variations...")

        bp_colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71', '#9b59b6', '#f39c12']
        ratio_colors = ['#16a085', '#8e44ad', '#27ae60', '#2980b9', '#c0392b', '#d35400']
        entropy_colors = ['#9b59b6', '#8e44ad']

        num_plots = sum([bp_results is not None, ratio_results is not None, entropy_results is not None])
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
        elif entropy_results:
            times = np.array([e['start_timestamp_rel'] for e in entropy_results])

        plot_idx = 0

        if bp_results:
            if bands_filter is None:
                bands_filter = list(cst.BANDS.keys())

            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, band in enumerate(bands_filter):
                    if band in bp_results[0]['bandpower'][ch]:
                        y = np.array([e['bandpower'][ch][band] for e in bp_results])
                        color = bp_colors[i % len(bp_colors)]
                        l = _plot_line(ax, times, y, label=band, color=color)
                        lines.append(l)

                if bl_stats:
                    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

                _setup_ax(ax, f'{ch} - BP Variations (%)', 'Variation (%)')

                if lines:
                    cursor = mplcursors.cursor(lines, hover=True)
                    cursor.connect("add", lambda sel: sel.annotation.set_text(
                        f"{sel.artist.get_label()}\nx: {sel.target[0]:.1f}s\ny: {sel.target[1]:.1f}%"))

            plot_idx += 1

        if ratio_results:
            if ratios_filter is None:
                ratios_filter = list(ratio_results[0]['ratios'].keys())

            for ax, ch in zip(axes[plot_idx], ['T7', 'T8']):
                lines = []
                for i, ratio in enumerate(ratios_filter):
                    if ratio in ratio_results[0]['ratios'] and ch in ratio_results[0]['ratios'][ratio]:
                        y = np.array([e['ratios'][ratio][ch] for e in ratio_results])
                        color = ratio_colors[i % len(ratio_colors)]
                        l = _plot_line(ax, times, y, label=ratio.upper(), color=color)
                        lines.append(l)

                if bl_stats:
                    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

                _setup_ax(ax, f'{ch} - Ratio Variations (%)', 'Variation (%)')

                if lines:
                    cursor = mplcursors.cursor(lines, hover=True)
                    cursor.connect("add", lambda sel: sel.annotation.set_text(
                        f"{sel.artist.get_label()}\nx: {sel.target[0]:.1f}s\ny: {sel.target[1]:.1f}%"))

            plot_idx += 1

        if entropy_results:
            for i, (ax, ch) in enumerate(zip(axes[plot_idx], ['T7', 'T8'])):
                y = np.array([e['spectral_entropy'][ch] for e in entropy_results])
                color = entropy_colors[i % len(entropy_colors)]
                l = _plot_line(ax, times, y, label='Spectral Entropy', color=color)

                if bl_stats:
                    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

                _setup_ax(ax, f'{ch} - Entropy Variations (%)', 'Variation (%)')

                cursor = mplcursors.cursor([l], hover=True)
                cursor.connect("add", lambda sel: sel.annotation.set_text(
                    f"{sel.artist.get_label()}\nx: {sel.target[0]:.1f}s\ny: {sel.target[1]:.1f}%"))

        fig.suptitle(f"{task_name} - All Variations")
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


# ---------------------------------------------------------------------------
# StatisticPlotter (invariato)
# ---------------------------------------------------------------------------

class StatisticPlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'statistic_plots')
        os.makedirs(self.save_dir, exist_ok=True)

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


# ---------------------------------------------------------------------------
# MetricPlotter — modificato
# ---------------------------------------------------------------------------

class MetricPlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'metric_plots')
        os.makedirs(self.save_dir, exist_ok=True)

    def _get_metric_config(self, metric_type, task_name=None):
        metric_labels = {
            'stress': 'Stress',
            'att': 'Attention',
            'load': 'Cognitive Load',
        }
        base_label = metric_labels.get(metric_type, metric_type.upper())

        # Se task_name fornito, aggiungilo al titolo (plot individuali)
        # Altrimenti solo la metrica (summary dashboard)
        full_label = f"{base_label} ({task_name.capitalize()} Task)" if task_name else base_label

        metrics_setup = {
            'stress': {'label': full_label, 'bands': ['betaH', 'alpha'], 'ratios': ['bar']},
            'att': {'label': full_label, 'bands': ['betaL'], 'ratios': ['ei']},
            'load': {'label': full_label, 'bands': ['theta'], 'ratios': ['tli']},
        }

        emo_cols = {
            'att':    'PM.Attention.Scaled',
            'stress': 'PM.CognitiveStress.Scaled',
            'load':   None
        }

        cfg = metrics_setup.get(metric_type, {})
        return {
            'title':   cfg.get('label', metric_type.upper()),
            'bands':   cfg.get('bands', []),
            'ratios':  cfg.get('ratios', []),
            'col_emo': emo_cols.get(metric_type),
        }

    # ------------------------------------------------------------------
    # Metodo principale — aggiunto parametro opzionale `classifications`
    # ------------------------------------------------------------------

    def plot_metrics(self, algo_df, emo_df, metric_type,
                     deepattnet_df=None, prob_map=None, test_res=None,
                     classifications=None, task_name=None):
        """
        Args:
            classifications : list[EpochClassification] da classifier.py (opzionale).
                              Se fornito, ax4 mostra i livelli cognitivi dal classifier.
                              Se None, comportamento identico all'originale.
        """
        cfg = self._get_metric_config(metric_type, task_name=task_name)
        if not cfg or algo_df.empty:
            return

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(16, 20), sharex=True)
        t_min    = algo_df['start_timestamp'].min()
        t_max    = algo_df['start_timestamp'].max()
        t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]
        x_calc   = algo_df['start_timestamp_rel']

        self._apply_overlays([ax1, ax2, ax3, ax4], emo_df, test_res, t_min, t_max, t_offset)

        # ax1: ratio variations + soglie Z documentate (Pope 1995)
        self._plot_ratio_variations(ax1, algo_df, x_calc, cfg)

        # ax2: band power variations (invariato)
        self._plot_band_variations(ax2, algo_df, x_calc, cfg)

        # ax3: entropy (invariato)
        self._plot_entropy_variations(ax3, algo_df, x_calc)

        # ax4: livelli cognitivi dal classifier se disponibili, altrimenti Emotiv/DAN
        if classifications is not None:
            self._plot_cognitive_levels(ax4, classifications, metric_type)
            # Emotiv come twin axis per confronto diretto
            if cfg['col_emo'] and cfg['col_emo'] in emo_df.columns:
                ax4_twin = ax4.twinx()
                self._plot_emotiv_pred(ax4_twin, emo_df, cfg['col_emo'], t_min, t_max, t_offset)
                ax4_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
        else:
            self._populate_validation_axis(
                ax4, deepattnet_df, emo_df, prob_map,
                cfg.get('col_emo'), x_calc, t_min, t_max, t_offset)

        self._finalize_and_save(fig, ax1, ax2, ax3, ax4, cfg['title'], metric_type)

    # ------------------------------------------------------------------
    # Nuovo: livelli cognitivi dal classifier su ax4
    # ------------------------------------------------------------------

    def _plot_cognitive_levels(self, ax, classifications, metric_type):
        """
        Tre layer sovrapposti su ax4:
          1. Sfondo colorato per livello Z epoca per epoca
          2. Indice composito [0,1] come linea continua
          3. Distribuzione % dei livelli come testo annotato
        """
        if not classifications:
            self._plot_text_center(ax, "Nessuna classificazione disponibile.")
            return

        from collections import Counter

        times      = np.array([c.start_timestamp_rel for c in classifications])
        composites = np.array([c.composite.get(metric_type) for c in classifications], dtype=float)
        levels     = [c.z_level.get(metric_type, {}).get('avg', 'neutral') for c in classifications]

        # 1. Sfondo colorato
        dt = np.diff(times)
        dt = np.append(dt, dt[-1])
        for t, level, d in zip(times, levels, dt):
            ax.axvspan(t, t + d, facecolor=_LEVEL_COLORS.get(level, '#95a5a6'),
                       alpha=0.20, lw=0, zorder=0)

        # 2. Indice composito
        valid = ~np.isnan(composites)
        if valid.any():
            ax.plot(times[valid], composites[valid],
                    color='#2c3e50', linewidth=2,
                    label='Indice composito [0–1]', zorder=3)
            ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Indice composito")

        # 3. Distribuzione % livelli
        dist  = Counter(levels)
        total = len(levels)
        dist_text = "\n".join(
            f"{_LEVEL_LABELS.get(lv, lv)}: {100 * dist.get(lv, 0) / total:.0f}%"
            for lv in _LEVEL_ORDER
        )
        ax.text(0.99, 0.97, dist_text, transform=ax.transAxes, fontsize=7.5,
                va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

        # Legenda colori
        patches = [
            mpatches.Patch(facecolor=_LEVEL_COLORS[lv], alpha=0.5, label=_LEVEL_LABELS[lv])
            for lv in _LEVEL_ORDER
        ]
        ax.legend(handles=patches, loc='upper left', fontsize=7.5, ncol=5, framealpha=0.85)
        ax.set_title(
            f"Livelli cognitivi — {metric_type.upper()}  (Z-score, Pope 1995 / Berka 2007)",
            fontsize=9, loc='left')

    # ------------------------------------------------------------------
    # _plot_ratio_variations — soglie Z al posto di fixed_thresholds
    # ------------------------------------------------------------------

    def _plot_ratio_variations(self, ax, df, x, cfg):
        ratios   = cfg.get('ratios', [])
        colors   = ['seagreen', 'deepskyblue', 'lime', 'dodgerblue']
        ref_data = None

        for i, ratio in enumerate(ratios):
            target_col = f"variations.ratio.{ratio}.avg"
            if target_col in df.columns:
                data = df[target_col]
                ax.plot(x, data, label=f"AVG {ratio.upper()}",
                        color=colors[i % len(colors)], alpha=0.9, linewidth=2.0)
                if ref_data is None:
                    ref_data = data.dropna().values

        # Colorazione sfondo con i 5 livelli Z (sostituisce le soglie fisse 33/66)
        if ref_data is not None and len(ref_data) > 0:
            self._apply_z_level_background(ax, x.values[:len(ref_data)], ref_data)

        # Linee threshold Z documentate (Pope 1995)
        _draw_z_threshold_lines(ax)

        ax.set_ylabel("AVG Ratio (Z-score / Variation)")
        ax.legend(loc='upper right', ncol=2, fontsize='small')
        ax.set_title("Global Ratio Variations", fontsize=10, loc='left')

    def _apply_z_level_background(self, ax, x_arr, data_arr):
        """Sfondo colorato con i 5 livelli Z-score (Pope 1995)."""
        current_level = None
        start_idx     = 0

        for i in range(min(len(x_arr), len(data_arr))):
            level = _z_to_level(data_arr[i])
            if level != current_level:
                if current_level is not None:
                    ax.axvspan(x_arr[start_idx], x_arr[i],
                               facecolor=_LEVEL_COLORS[current_level],
                               alpha=0.12, lw=0, zorder=0)
                current_level = level
                start_idx     = i

        if current_level is not None and start_idx < len(x_arr):
            dt = x_arr[-1] - x_arr[-2] if len(x_arr) > 1 else 1
            ax.axvspan(x_arr[start_idx], x_arr[-1] + dt,
                       facecolor=_LEVEL_COLORS[current_level],
                       alpha=0.12, lw=0, zorder=0)

    # ------------------------------------------------------------------
    # Metodi invariati dall'originale
    # ------------------------------------------------------------------

    def plot_summary_dashboard(self, task_data_dict, emo_df, test_res=None):
        fig, axes = plt.subplots(3, 2, figsize=(20, 15), sharex='row')

        summary_cfg = {
            'stroop': {'color': 'red', 'type': 'stress', 'title': 'Stress'},
            'sart': {'color': 'blue', 'type': 'att', 'title': 'Attention'},
            'arithmetic': {'color': 'green', 'type': 'load', 'title': 'Cognitive Load'},
        }

        for i, (task, info) in enumerate(summary_cfg.items()):
            data = task_data_dict.get(task)
            if data is None or data['algo_df'].empty:
                continue

            algo_df       = data['algo_df']
            x             = algo_df['start_timestamp_rel']
            cfg           = self._get_metric_config(info['type'])
            ax_left, ax_right = axes[i, 0], axes[i, 1]

            self._plot_summary_ratios(ax_left, algo_df, x, cfg, info['color'])
            ax_left.set_title(f"{info['title']} - AVG Ratios & Components", loc='left')

            t_min    = algo_df['start_timestamp'].min()
            t_max    = algo_df['start_timestamp'].max()
            t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]

            self._apply_overlays([ax_left, ax_right], emo_df, test_res, t_min, t_max, t_offset)

            # Se presenti le classificazioni, usale nel pannello destro
            classifications = data.get('classifications')
            if classifications:
                self._plot_cognitive_levels(ax_right, classifications, info['type'])
            else:
                self._populate_validation_axis(
                    ax_right, data.get('network_df'), emo_df, data.get('prob_map'),
                    cfg.get('col_emo'), x, t_min, t_max, t_offset)

            ax_right.set_title(f"{info['title']} - Livelli Cognitivi / Validazione", loc='left')

        plt.suptitle("Multi-Task Performance Summary", fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(self.save_dir, "summary_dashboard.png"), dpi=300)
        plt.show()

    def _plot_summary_ratios(self, ax, df, x, cfg, main_color):
        ratio_name = cfg['ratios'][0] if cfg['ratios'] else ""
        col_ratio  = f"variations.ratio.{ratio_name}.avg"

        if col_ratio in df.columns:
            data = df[col_ratio]
            ax.plot(x, data, color=main_color, linewidth=2, label=f"AVG Ratio: {ratio_name.upper()}")

        for band in cfg.get('bands', []):
            for ch in ['T7', 'T8']:
                col_band = f"variations.bp.{band}.{ch}"
                if col_band in df.columns:
                    ax.plot(x, df[col_band], color='gray', linestyle='--', alpha=0.3, linewidth=0.8)

        ax.set_ylabel("Metric Level")
        ax.legend(loc='upper right', fontsize='x-small')

    def _plot_band_variations(self, ax, df, x, cfg):
        bands  = cfg.get('bands', [])
        colors = ['red', 'deepskyblue', 'indianred', 'dodgerblue']

        for i, band in enumerate(bands):
            for ch in ['T7', 'T8']:
                col_name = f"variations.bp.{band}.{ch}"
                if col_name in df.columns:
                    c = colors[i if ch == 'T7' else i + 2]
                    ax.plot(x, df[col_name], label=f"{band} {ch}".upper(), color=c, alpha=0.8)

        ax.set_ylabel("Band Power Variation")
        ax.legend(loc='upper right', ncol=2, fontsize='small')
        ax.set_title("Band Power Variations", fontsize=10, loc='left')

    def _plot_entropy_variations(self, ax, df, x):
        for i, ch in enumerate(['T7', 'T8']):
            col = f"variations.entropy.{ch}"
            if col in df.columns:
                ax.plot(x, df[col], label=f"Entropy {ch}",
                        color=['purple', 'magenta'][i], alpha=0.8)

        ax.set_ylim(0, 1)
        ax.set_ylabel("Entropy Value")
        ax.legend(loc='upper right', fontsize='small')
        ax.set_title("Shannon Entropy", fontsize=10, loc='left')

    def _apply_overlays(self, axes, emo_df, test_res, t_min, t_max, t_offset):
        for ax in axes:
            self._plot_eeg_quality_overlay(ax, emo_df, t_min, t_max, t_offset)
            if test_res is not None:
                self._plot_test_results(ax, test_res, t_offset)

    def _populate_validation_axis(self, ax, deepattnet_df, emo_df, prob_map,
                                  col_emo, x_calc, t_min, t_max, t_offset):
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        has_emo  = col_emo and col_emo in emo_df.columns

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

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference):
        rel_min, rel_max = x_reference.min(), x_reference.max()
        midpoints = (deep_df['start_t'] + deep_df['end_t']) / 2
        df_crop   = deep_df.loc[(midpoints >= rel_min) & (midpoints <= rel_max)].copy()

        if df_crop.empty: return None

        array_len   = max(int(np.ceil(rel_max)) + 5, int(np.ceil(df_crop['end_t'].max()))) + 1
        level_order = list(prob_map.keys())
        timeline_probs = np.zeros((array_len, len(level_order)))
        counts         = np.zeros(array_len)

        for _, row in df_crop.iterrows():
            s, e = int(round(row['start_t'])), min(int(round(row['end_t'])), array_len)
            if s >= array_len: continue
            for i, col_name in enumerate(prob_map.values()):
                timeline_probs[s:e, i] += row.get(col_name, 0)
            counts[s:e] += 1

        counts[counts == 0] = 1
        avg_probs         = timeline_probs / counts[:, np.newaxis]
        winning_class_idx = np.argmax(avg_probs, axis=1)

        ax_probs  = ax.twinx()
        colors    = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']
        t_axis    = np.arange(array_len)
        plot_mask = (t_axis >= rel_min) & (t_axis <= rel_max)

        for i, level in enumerate(level_order):
            ax_probs.plot(t_axis[plot_mask], avg_probs[plot_mask, i],
                          label=f'DA-{level}', color=colors[i % len(colors)],
                          linewidth=1, alpha=0.3, linestyle='--')

        ax.step(t_axis[plot_mask], winning_class_idx[plot_mask],
                where='post', color='gray', label='DA-Class', zorder=1)
        ax.set_yticks(range(len(level_order)))
        ax.set_yticklabels(level_order, fontsize=8)
        ax.set_ylabel('DeepAttNet Class')
        ax.set_ylim(-0.5, len(level_order) - 0.5)
        ax_probs.set_ylabel('DA Prob', color='gray')

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset):
        raw_crop = raw_df.loc[(raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)].copy()
        if not raw_crop.empty:
            last_before = raw_df[raw_df['Timestamp'] < t_min].tail(1)
            first_after  = raw_df[raw_df['Timestamp'] > t_max].head(1)
            if not last_before.empty and pd.isna(raw_crop[col_emo].iloc[0]):
                raw_crop.iloc[0, raw_crop.columns.get_loc(col_emo)] = last_before[col_emo].values[0]
            if not first_after.empty and pd.isna(raw_crop[col_emo].iloc[-1]):
                raw_crop.iloc[-1, raw_crop.columns.get_loc(col_emo)] = first_after[col_emo].values[0]
            raw_crop[col_emo] = raw_crop[col_emo].interpolate(method='linear')
            ax.plot(raw_crop['Timestamp'] - t_offset, raw_crop[col_emo],
                    label=f"Emotiv: {col_emo}", color='black', linewidth=1.5)
            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled")
        ax.set_ylim(0, 1)

    def _plot_eeg_quality_overlay(self, ax, raw_df, t_min, t_max, t_offset):
        col_eq = 'EQ.OVERALL'
        if col_eq not in raw_df.columns: return

        df_crop = raw_df.loc[(raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)].copy()
        if df_crop.empty: return

        df_crop['t_rel'] = df_crop['Timestamp'] - t_offset
        df_bad = df_crop[df_crop[col_eq].notna() & (df_crop[col_eq] < 100)]
        if df_bad.empty: return

        intervals, prev_t, current_start = [], None, None
        sample_interval = 0.5

        for _, row in df_bad.iterrows():
            t_rel, quality = row['t_rel'], row[col_eq]
            if prev_t is None or (t_rel - prev_t) > sample_interval * 1.5:
                if current_start is not None:
                    intervals.append((current_start, current_end, min_quality))
                current_start = t_rel - sample_interval / 2
                current_end   = t_rel + sample_interval / 2
                min_quality   = quality
            else:
                current_end = t_rel + sample_interval / 2
                min_quality = min(min_quality, quality)
            prev_t = t_rel

        if current_start is not None:
            intervals.append((current_start, current_end, min_quality))

        for t_start, t_end, quality in intervals:
            ax.axvspan(t_start, t_end, alpha=0.3,
                       color='red' if quality < 50 else 'orange', zorder=0)

    def _plot_test_results(self, ax, df, t_offset):
        if df.empty: return
        for _, row in df.iterrows():
            color = 'blue' if row.get('isTimeout', False) else 'white' if row.get('isCorrect', False) else 'red'
            ax.axvline(x=row['responseTime'] - t_offset, color=color, linestyle='--', alpha=0.2)

    def _plot_text_center(self, ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center',
                transform=ax.transAxes, color=color, fontsize=12)

    def _format_xaxis(self, ax):
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, pos: f"{int(x // 60):02d}:{int(x % 60):02d}"))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(20))
        ax.set_xlabel("Time (MM:SS)")

    def _finalize_and_save(self, fig, ax1, ax2, ax3, ax4, title, metric_type):
        self._format_xaxis(ax4)
        for ax in [ax1, ax2, ax3, ax4]:
            ax.grid(True, alpha=0.2, linestyle='--')
        plt.suptitle(f"{title} Analysis", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.subplots_adjust(hspace=0.2)
        plt.savefig(os.path.join(self.save_dir, f"{metric_type}_full.png"), dpi=300)
        plt.show()

    def _export_single_plots_as_image(self, ax1, ax2, ax3, ax4, fig, metric_type):
        pass


# ---------------------------------------------------------------------------
# main (invariato)
# ---------------------------------------------------------------------------

def main():
    print("--- DATA LOADING ---")

    # Sostituisce i 4 load separati con un'unica chiamata
    (df_raw, metrics_map, df_test_res, df_mwl,
     df_str, prob_map_mwl, prob_map_str, task_name) = DataLoader.load_all()

    if df_raw is None:
        return
    if not metrics_map:
        print("No metrics loaded. Exiting...")
        return

    # Il resto del main rimane invariato
    metric_plotter = MetricPlotter()
    task_data_dict = {}

    for key, df in metrics_map.items():
        print(f"Plotting {key.upper()}...")

        dan_df, dan_prob_map, task_assigned = None, None, None

        if key == 'load':
            task_assigned = 'arithmetic'
            if df_mwl is not None:
                dan_df, dan_prob_map = df_mwl, prob_map_mwl
        elif key == 'stress':
            task_assigned = 'stroop'
            if df_str is not None:
                dan_df, dan_prob_map = df_str, prob_map_str
        elif key == 'att':
            task_assigned = 'sart'

        if task_assigned:
            task_data_dict[task_assigned] = {
                'algo_df':    df,
                'network_df': dan_df,
                'prob_map':   dan_prob_map,
                # 'classifications': <list[EpochClassification] da classify_task()>
            }

        metric_plotter.plot_metrics(
            df, df_raw, metric_type=key,
            task_name=task_name,  # <-- aggiunge il task al titolo
            deepattnet_df=dan_df, prob_map=dan_prob_map,
            test_res=df_test_res,
        )

    if task_data_dict:
        print("Plotting Summary Dashboard...")
        metric_plotter.plot_summary_dashboard(task_data_dict, df_raw, test_res=df_test_res)


if __name__ == "__main__":
    main()