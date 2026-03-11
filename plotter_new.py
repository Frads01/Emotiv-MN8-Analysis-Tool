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
    Linee orizzontali tratteggiate alle soglie Z-score documentate (Pope 1995).
    Da usare su qualsiasi asse che mostri variazioni normalizzate (post-NORMALIZE_DATA).
    """
    for z_val, color, label in [
        (-1.0, '#2980b9', 'very_low / low'),
        (-0.5, '#85c1e9', 'low / neutral'),
        ( 0.5, '#f39c12', 'neutral / high'),
        ( 1.0, '#e74c3c', 'high / very_high'),
    ]:
        ax.axhline(z_val, color=color, linestyle='--', linewidth=0.8,
                   alpha=0.6, label=f'z={z_val:+.1f} ({label})', zorder=1)


# ---------------------------------------------------------------------------
# Mappa label contestuali per metrica — asimmetria fisiologica
#
# Le soglie ±0.5 SD e ±1.5 SD sono simmetriche, ma il loro significato
# fisiologico non lo è: per TLI/EI/BAR la zona positiva è quella
# interpretativa principale; per alpha e BTR è quella negativa (ERD/fatica).
#
# Formato: { metric_key: (lbl_very_low, lbl_low, lbl_neutral, lbl_high, lbl_very_high) }
# Ordine label: dal basso verso l'alto sull'asse Y.
#
# Riferimenti: Pope et al. (1995), Klimesch (1999), Craig et al. (2012),
#              Freeman et al. (1999), Pfurtscheller & Lopes da Silva (1999)
# ---------------------------------------------------------------------------

_METRIC_LEVEL_LABELS = {
    # TLI = Theta/Alpha — sale con carico cognitivo e WM
    'tli': (
        'Sotto baseline',      # < −1.5 SD  → molto più rilassato del resting
        'Lieve riduzione',     # −1.5→−0.5  → carico sotto baseline
        'Baseline (neutro)',   # −0.5→+0.5  → intorno al resting state
        'Carico moderato',     # +0.5→+1.5  → aumento theta/alpha
        'Carico elevato',      # > +1.5 SD  → alto sforzo cognitivo
    ),
    # EI = BetaH/(Alpha+Theta) — sale con engagement/focus
    'ei': (
        'Disengagement',       # < −1.5 SD  → perdita attenzione, drowsiness
        'Engagement ridotto',  # −1.5→−0.5
        'Baseline (neutro)',
        'Engagement moderato', # +0.5→+1.5
        'Alto engagement',     # > +1.5 SD  → focus elevato
    ),
    # BAR = BetaH/Alpha — sale con arousal/stress acuto
    'bar': (
        'Rilassamento marcato',# < −1.5 SD
        'Sotto baseline',      # −1.5→−0.5
        'Baseline (neutro)',
        'Arousal moderato',    # +0.5→+1.5
        'Stress/Arousal alto', # > +1.5 SD
    ),
    # BTR = Beta/Theta — sale con vigilanza, scende con fatica
    'btr': (
        'Fatica elevata',      # < −1.5 SD  → forte calo vigilanza
        'Fatica moderata',     # −1.5→−0.5
        'Baseline (neutro)',
        'Vigilanza moderata',  # +0.5→+1.5
        'Alta vigilanza',      # > +1.5 SD
    ),
    # Alpha (banda) — ERD: scende con engagement visivo/attentivo
    'alpha': (
        'ERD marcato',         # < −1.5 SD  → forte soppressione alpha (attivo)
        'ERD moderato',        # −1.5→−0.5
        'Baseline (neutro)',
        'ERS moderato',        # +0.5→+1.5  → idle/rilassamento
        'ERS marcato',         # > +1.5 SD  → idle profondo
    ),
    # Theta (banda) — sale con WM e attenzione sostenuta
    'theta': (
        'Sotto baseline',
        'Lieve riduzione',
        'Baseline (neutro)',
        'Attivazione moderata',
        'Attivazione elevata',
    ),
    # BetaH (banda) — sale con stress e arousal
    'betah': (
        'Sotto baseline',
        'Lieve riduzione',
        'Baseline (neutro)',
        'Arousal moderato',
        'Stress/Arousal alto',
    ),
    # BetaL (banda) — sale con attenzione motoria/sensoriale
    'betal': (
        'Sotto baseline',
        'Lieve riduzione',
        'Baseline (neutro)',
        'Attenzione moderata',
        'Attenzione elevata',
    ),
}

# Label generici di fallback (per metriche non mappate)
_DEFAULT_LEVEL_LABELS_ORDERED = (
    'Molto sotto BL',
    'Sotto baseline',
    'Baseline (neutro)',
    'Sopra baseline',
    'Molto sopra BL',
)


def _get_metric_labels(metric_key):
    """
    Restituisce la tupla di 5 label (very_low→very_high) per la metrica indicata.
    Normalizza la chiave in lowercase per tollerare 'betaH', 'BetaH', ecc.
    """
    if metric_key is None:
        return _DEFAULT_LEVEL_LABELS_ORDERED
    return _METRIC_LEVEL_LABELS.get(
        metric_key.lower(),
        _DEFAULT_LEVEL_LABELS_ORDERED
    )


def _draw_baseline_sd_threshold_lines(ax, sd_baseline, metric_key=None):
    """
    Linee soglia in unità native (% o z-score grezzo) basate sulla SD della baseline.
    Opzione A — approccio accademico (Pope 1995 / Klimesch 1999).

    Soglie simmetriche: ±0.5 SD e ±1.5 SD rispetto allo zero (mediana baseline = 0).
    I label sull'asse Y destro sono invece **contestuali alla metrica** per
    riflettere l'asimmetria fisiologica (es. ERD per alpha vs carico per TLI).

    Parametri
    ----------
    ax          : matplotlib Axes
    sd_baseline : float       — SD della baseline in unità native
    metric_key  : str | None  — chiave metrica ('tli', 'ei', 'bar', 'alpha', ...)
                                Se None usa label generici.
    """
    if sd_baseline is None or sd_baseline <= 1e-12:
        return

    sd     = float(sd_baseline)
    labels = _get_metric_labels(metric_key)   # (very_low, low, neutral, high, very_high)

    # Colori coerenti con _LEVEL_COLORS (blu→azzurro→grigio→arancio→rosso)
    level_colors = ['#2980b9', '#85c1e9', '#95a5a6', '#f39c12', '#e74c3c']

    # ---- Linee soglia ----
    thresholds = [
        (-1.5 * sd, '#2980b9'),
        (-0.5 * sd, '#85c1e9'),
        ( 0.5 * sd, '#f39c12'),
        ( 1.5 * sd, '#e74c3c'),
    ]
    for y_val, color in thresholds:
        ax.axhline(y_val, color=color, linestyle='--', linewidth=0.9,
                   alpha=0.55, zorder=1)

    # ---- Asse Y destro con label contestuali ----
    # Posizioni centrate tra soglie (e agli estremi a ±2 SD)
    tick_positions = [-2.0*sd, -1.0*sd, 0.0, 1.0*sd, 2.0*sd]
    tick_labels    = list(labels)   # (very_low, low, neutral, high, very_high)

    ax_r = ax.secondary_yaxis('right')
    ax_r.set_yticks(tick_positions)
    ax_r.set_yticklabels(tick_labels, fontsize=7.5)
    for tick, color in zip(ax_r.get_yticklabels(), level_colors):
        tick.set_color(color)
        tick.set_fontweight('bold')
    ax_r.set_ylim(ax.get_ylim())

    # Sincronizzazione asse secondario su zoom/pan
    def _sync(_event_ax):
        ax_r.set_ylim(ax.get_ylim())
        try:
            ax.figure.canvas.draw_idle()
        except Exception:
            pass
    ax.callbacks.connect('ylim_changed', _sync)


def _z_to_level(z_val):
    if z_val is None or np.isnan(z_val): return 'neutral'
    if z_val < -1.0: return 'very_low'
    if z_val < -0.5: return 'low'
    if z_val <  0.5: return 'neutral'
    if z_val <  1.0: return 'high'
    return 'very_high'


# ---------------------------------------------------------------------------
# Helpers globali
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
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:

    @classmethod
    def load_all(cls):
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        print("Select Emotiv **.pm.bp.csv file: ", end="")
        emotiv_path = filedialog.askopenfilename(
            title="Select Emotiv pm.bp.csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not emotiv_path:
            raise ValueError("Emotiv file is required")
        print(emotiv_path)

        base_dir = os.path.dirname(emotiv_path)

        print("Select task result CSV file: ", end="")
        result_path = filedialog.askopenfilename(
            title="Select task result CSV",
            initialdir=base_dir,
            filetypes=[("CSV files", "*.csv")]
        )
        print(result_path if result_path else "skipped")

        task_name = None
        if result_path:
            basename = os.path.splitext(os.path.basename(result_path))[0]
            task_name = basename.replace('_results', '').strip()
            print(f"Task detected: {task_name}")

        df_raw = cls._load_emotiv_from_path(emotiv_path)

        df_test_res = None
        if result_path:
            try:
                df_test_res = pd.read_csv(result_path)
                print(f"Task results loaded: {os.path.basename(result_path)}")
            except Exception as e:
                print(f"Could not load task result file: {e}")

        df_mwl, df_str = cls._find_inference_files(base_dir)

        prob_map_mwl = {'Relaxed': 'prob_relax', 'NormalWL': 'prob_normal', 'HighWL': 'prob_high'}
        prob_map_str = {'Relax': 'relax', 'Stress': 'stress'}

        metrics_map = cls._find_algo_metrics(base_dir, task_name) if task_name else {}

        return df_raw, metrics_map, df_test_res, df_mwl, df_str, prob_map_mwl, prob_map_str, task_name, base_dir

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
        metrics_map = {}
        task_path = os.path.join(base_dir, 'ANALYSIS_RES', task_name)
        if not os.path.isdir(task_path):
            print(f"[WARNING] Metrics folder not found: {task_path}")
            return metrics_map
        file_patterns = [
            ('load',   f'1_{task_name}_cognitive_load.csv'),
            ('stress', f'2_{task_name}_stress.csv'),
            ('att',    f'3_{task_name}_attention.csv'),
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
# BasePlotter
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
                sd_for_threshold = None
                for i, band in enumerate(bands_filter):
                    if band in bp_results[0]['bandpower'][ch]:
                        y = np.array([e['bandpower'][ch][band] for e in bp_results])
                        color = bp_colors[i % len(bp_colors)]
                        l = _plot_line(ax, times, y, label=band.upper(), color=color)
                        lines.append(l)
                    # Recupera SD baseline dalla prima banda disponibile
                    if sd_for_threshold is None:
                        sd_key = f'{ch}_sd_bl'
                        sd_val = bp_results[0].get('bandpower', {}).get(ch, {}).get(sd_key)
                        # Formato alternativo se salvato direttamente nel dict banda
                        if sd_val is None and band in bp_results[0].get('bandpower', {}).get(ch, {}):
                            pass  # non disponibile in questo formato
                        if sd_val is not None:
                            sd_for_threshold = float(sd_val)

                ax.axhline(0, color='gray', linestyle=':', alpha=0.5,
                           label='Baseline (mediana)')
                first_band = bands_filter[0] if bands_filter else None
                if sd_for_threshold is not None and not getattr(cst, 'NORMALIZE_DATA', False):
                    _draw_baseline_sd_threshold_lines(ax, sd_for_threshold, metric_key=first_band)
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
                sd_for_threshold = None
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
                    # Recupera SD baseline dalla prima ratio disponibile
                    if sd_for_threshold is None:
                        sd_key = f'{ch}_sd_bl'
                        sd_val = ratio_results[0]['ratios'][ratio].get(sd_key)
                        if sd_val is not None:
                            try:
                                sd_for_threshold = float(sd_val)
                            except (TypeError, ValueError):
                                pass

                ax.axhline(0, color='gray', linestyle=':', alpha=0.5,
                           label='Baseline (mediana)')
                first_ratio = ratios_filter[0] if ratios_filter else None
                if sd_for_threshold is not None and not getattr(cst, 'NORMALIZE_DATA', False):
                    _draw_baseline_sd_threshold_lines(ax, sd_for_threshold, metric_key=first_ratio)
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


# ---------------------------------------------------------------------------
# StatisticPlotter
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
# Helpers unità di misura — modulo-level per uso condiviso tra classi
# ---------------------------------------------------------------------------

def _variation_unit_label(data_type='bp'):
    if getattr(cst, 'NORMALIZE_DATA', False):
        match getattr(cst, 'NORM_MODE', ''):
            case 'robust':   return 'Normalized — robust (IQR units)'
            case 'standard': return 'Normalized — standard (Z-score)'
            case 'minMax':   return 'Normalized [0–1]'
            case 'emotiv':   return 'Normalized — Emotiv sigmoid [0–1]'
    # Solo se NORMALIZE_DATA=False: legge i flag grezzi
    if data_type == 'bp' and getattr(cst, 'IS_LOG', False):
        return 'Variation (dB)'
    if getattr(cst, 'USE_STD_FOR_VARIATION', False):
        return 'Variation (Z-score vs baseline)'
    return 'Variation (% vs baseline)'


# ---------------------------------------------------------------------------
# MetricPlotter
# ---------------------------------------------------------------------------

class MetricPlotter:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir if save_dir else os.path.join('PLOTS', 'metric_plots')
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"MetricPlotter initialized with save_dir: {os.path.abspath(self.save_dir)}")

    def _get_metric_config(self, metric_type, task_name=None):
        metric_labels = {
            'stress': 'Stress',
            'att':    'Attention',
            'load':   'Cognitive Load',
        }
        base_label = metric_labels.get(metric_type, metric_type.upper())
        full_label = f"{base_label} ({task_name.capitalize()} Task)" if task_name else base_label

        metrics_setup = {
            'stress': {'label': full_label, 'bands': ['betaH', 'alpha'], 'ratios': ['bar']},
            'att':    {'label': full_label, 'bands': ['betaL'],          'ratios': ['ei']},
            'load':   {'label': full_label, 'bands': ['theta'],          'ratios': ['tli']},
        }
        emo_cols = {
            'att':    'PM.Attention.Scaled',
            'stress': 'PM.CognitiveStress.Scaled',
            'load':   None,
        }
        cfg = metrics_setup.get(metric_type, {})
        return {
            'title':   cfg.get('label', metric_type.upper()),
            'bands':   cfg.get('bands', []),
            'ratios':  cfg.get('ratios', []),
            'col_emo': emo_cols.get(metric_type),
        }

    # ------------------------------------------------------------------
    # Metodo principale
    # ------------------------------------------------------------------

    def plot_metrics(self, algo_df, emo_df, metric_type,
                     deepattnet_df=None, prob_map=None, test_res=None,
                     classifications=None, task_name=None, show_eq=False):
        """
        Args:
            show_eq: Se True, mostra le box di qualità EEG. Default: False
        """
        cfg = self._get_metric_config(metric_type, task_name=task_name)
        if not cfg or algo_df.empty:
            return

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
        t_min = algo_df['start_timestamp'].min()
        t_max = algo_df['start_timestamp'].max()
        t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]
        x_calc = algo_df['start_timestamp_rel']

        # FIX #8/#9 — guard su emo_df prima di passarlo agli overlay
        if emo_df is not None and not emo_df.empty:
            self._apply_overlays([ax1, ax2, ax3], emo_df, test_res, t_min, t_max, t_offset, show_eq=show_eq)

        self._plot_ratio_variations(ax1, algo_df, x_calc, cfg)
        self._plot_band_variations(ax2, algo_df, x_calc, cfg)

        if classifications is not None:
            self._plot_cognitive_levels(ax3, classifications, metric_type)
            if (emo_df is not None and cfg['col_emo'] and
                    cfg['col_emo'] in emo_df.columns):
                ax3_twin = ax3.twinx()
                self._plot_emotiv_pred(ax3_twin, emo_df, cfg['col_emo'], t_min, t_max, t_offset)
                ax3_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
        else:
            self._populate_validation_axis(
                ax3, deepattnet_df, emo_df, prob_map,
                cfg.get('col_emo'), x_calc, t_min, t_max, t_offset)

        self._finalize_and_save(fig, ax1, ax2, ax3, cfg['title'], metric_type)

    # ------------------------------------------------------------------
    # Livelli cognitivi (ax4)
    # ------------------------------------------------------------------

    def _plot_cognitive_levels(self, ax, classifications, metric_type):
        if not classifications:
            self._plot_text_center(ax, "Nessuna classificazione disponibile.")
            return

        from collections import Counter

        times      = np.array([c.start_timestamp_rel for c in classifications])
        composites = np.array([c.composite.get(metric_type) for c in classifications], dtype=float)
        levels     = [c.z_level.get(metric_type, {}).get('avg', 'neutral') for c in classifications]

        dt = np.diff(times)
        dt = np.append(dt, dt[-1])
        for t, level, d in zip(times, levels, dt):
            ax.axvspan(t, t + d, facecolor=_LEVEL_COLORS.get(level, '#95a5a6'),
                       alpha=0.20, lw=0, zorder=0)

        valid = ~np.isnan(composites)
        # FIX #10 — set_ylim sempre, non condizionale
        ax.set_ylim(0, 1)
        ax.set_ylabel("Indice composito [0–1]")
        if valid.any():
            ax.plot(times[valid], composites[valid],
                    color='#2c3e50', linewidth=2,
                    label='Indice composito', zorder=3)
            ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)

        dist  = Counter(levels)
        total = len(levels)
        dist_text = "\n".join(
            f"{_LEVEL_LABELS.get(lv, lv)}: {100 * dist.get(lv, 0) / total:.0f}%"
            for lv in _LEVEL_ORDER
        )
        ax.text(0.99, 0.97, dist_text, transform=ax.transAxes, fontsize=7.5,
                va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

        patches = [
            mpatches.Patch(facecolor=_LEVEL_COLORS[lv], alpha=0.5, label=_LEVEL_LABELS[lv])
            for lv in _LEVEL_ORDER
        ]
        ax.legend(handles=patches, loc='upper left', fontsize=7.5, ncol=5, framealpha=0.85)
        ax.set_title(
            f"Livelli cognitivi — {metric_type.upper()}  (Z-score, Pope 1995 / Berka 2007)",
            fontsize=9, loc='left')

    # ------------------------------------------------------------------
    # Ratio variations (ax1)
    # ------------------------------------------------------------------

    def _plot_ratio_variations(self, ax, df, x, cfg):
        ratios   = cfg.get('ratios', [])
        colors   = ['seagreen', 'deepskyblue', 'coral', 'dodgerblue',
                    'mediumpurple', 'darkorange']

        # Se NORMALIZE_DATA=True usa le colonne '_norm' (smoothed+normalized),
        # altrimenti usa le colonne smoothed grezze.
        use_norm = getattr(cst, 'NORMALIZE_DATA', False)
        suffix   = '_norm' if use_norm else ''

        sd_for_threshold = None

        for i, ratio in enumerate(ratios):
            col = f"variations.ratio.{ratio}.avg{suffix}"
            # Fallback alla colonna smoothed se _norm non esiste ancora
            if col not in df.columns:
                col = f"variations.ratio.{ratio}.avg"
            if col in df.columns:
                ax.plot(x, df[col], label=f"AVG {ratio.upper()}",
                        color=colors[i % len(colors)], alpha=0.9, linewidth=2.0)
            if sd_for_threshold is None:
                for sd_col in (f"variations.ratio.{ratio}.avg_sd_bl",
                               f"variations.ratio.{ratio}.T7_sd_bl"):
                    if sd_col in df.columns:
                        sd_vals = df[sd_col].dropna()
                        if not sd_vals.empty:
                            sd_for_threshold = float(sd_vals.iloc[0])
                            break

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.6,
                   label='Baseline (mediana)')

        first_ratio = ratios[0] if ratios else None
        if sd_for_threshold is not None and not use_norm:
            _draw_baseline_sd_threshold_lines(ax, sd_for_threshold, metric_key=first_ratio)
        else:
            _draw_z_threshold_lines(ax)

        ax.set_ylabel(_variation_unit_label('ratio'))
        ax.legend(loc='upper right', ncol=2, fontsize='small')

    def _apply_z_level_background(self, ax, x_arr, data_arr):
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
    # Band power variations (ax2)
    # ------------------------------------------------------------------

    def _plot_band_variations(self, ax, df, x, cfg):
        bands  = cfg.get('bands', [])
        colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71',
                  '#9b59b6', '#f39c12', '#1abc9c', '#e91e63']

        use_norm = getattr(cst, 'NORMALIZE_DATA', False)
        suffix   = '_norm' if use_norm else ''

        sd_for_threshold = None

        for i, band in enumerate(bands):
            for j, ch in enumerate(['T7', 'T8']):
                col = f"variations.bp.{band}.{ch}{suffix}"
                if col not in df.columns:
                    col = f"variations.bp.{band}.{ch}"
                if col in df.columns:
                    color = colors[(i * 2 + j) % len(colors)]
                    ax.plot(x, df[col],
                            label=f"{band.upper()} {ch}",
                            color=color, alpha=0.8)
            if sd_for_threshold is None:
                for sd_col in (f"variations.bp.{band}.T7_sd_bl",
                               f"variations.bp.{band}.T8_sd_bl"):
                    if sd_col in df.columns:
                        sd_vals = df[sd_col].dropna()
                        if not sd_vals.empty:
                            sd_for_threshold = float(sd_vals.iloc[0])
                            break

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.6,
                   label='Baseline (mediana)')

        first_band = bands[0] if bands else None
        if sd_for_threshold is not None and not use_norm:
            _draw_baseline_sd_threshold_lines(ax, sd_for_threshold, metric_key=first_band)
        else:
            _draw_z_threshold_lines(ax)

        ax.set_ylabel(_variation_unit_label('bp'))
        ax.legend(loc='upper right', ncol=2, fontsize='small')


    # ------------------------------------------------------------------
    # Summary dashboard
    # ------------------------------------------------------------------

    def plot_summary_dashboard(self, task_data_dict, emo_df, test_res=None, show_eq=False):
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))

        summary_cfg = {
            'stroop': {'color': 'red', 'type': 'stress', 'title': 'Stress'},
            'sart': {'color': 'blue', 'type': 'att', 'title': 'Attention'},
            'arithmetic': {'color': 'green', 'type': 'load', 'title': 'Cognitive Load'},
        }

        deepattnet_axes = []

        for i, (task, info) in enumerate(summary_cfg.items()):
            data = task_data_dict.get(task)
            if data is None or data['algo_df'].empty:
                continue

            algo_df = data['algo_df']
            x = algo_df['start_timestamp_rel']
            cfg = self._get_metric_config(info['type'])
            ax_left, ax_right = axes[i, 0], axes[i, 1]

            t_min = algo_df['start_timestamp'].min()
            t_max = algo_df['start_timestamp'].max()
            t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]

            x_min_rel = x.min()
            x_max_rel = x.max()

            self._plot_summary_ratios(ax_left, algo_df, x, cfg, info['color'], info['title'])

            if emo_df is not None and not emo_df.empty:
                self._apply_overlays([ax_left, ax_right], emo_df, test_res,
                                     t_min, t_max, t_offset, show_eq=show_eq)

            ax_left.set_xlim(x_min_rel, x_max_rel)

            classifications = data.get('classifications')
            if classifications:
                self._plot_cognitive_levels(ax_right, classifications, info['type'])

                if emo_df is not None and not emo_df.empty:
                    col_emo = cfg.get('col_emo')
                    if col_emo and col_emo in emo_df.columns:
                        ax_right_twin = ax_right.twinx()
                        self._plot_emotiv_pred(ax_right_twin, emo_df, col_emo,
                                               t_min, t_max, t_offset)
                        ax_right_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
                        ax_right_twin.set_xlim(x_min_rel, x_max_rel)
            else:
                self._populate_validation_axis(
                    ax_right, data.get('network_df'), emo_df, data.get('prob_map'),
                    cfg.get('col_emo'), x, t_min, t_max, t_offset)

                if data.get('network_df') is not None:
                    deepattnet_axes.append((ax_right, len(data.get('prob_map', {})) or 3))

            if emo_df is not None and not emo_df.empty:
                self._apply_overlays([ax_right], emo_df, test_res,
                                     t_min, t_max, t_offset, show_eq=show_eq)

            ax_right.set_xlim(x_min_rel, x_max_rel)

            # Titoli
            ax_left.set_title(f"{info['title']} — Ratio & Band Variations",
                              loc='left', fontsize=10)
            ax_right.set_title(f"{info['title']} — Emotiv / DeepAttNet",
                               loc='left', fontsize=10)

            # ============================================================
            # FORMATTAZIONE ASSI X: 8 tick
            # Label SOLO per riga in basso (i == 2 = Cognitive Load)
            # ============================================================
            show_label = (i == 2)  # True solo per ultima riga

            for ax in [ax_left, ax_right]:
                self._format_xaxis(ax, num_ticks=8, show_label=show_label)

                # Padding
                y_min, y_max = ax.get_ylim()
                y_range = y_max - y_min
                if y_range > 0:
                    y_margin = y_range * 0.1
                    ax.set_ylim(y_min - y_margin, y_max + y_margin)

                x_min, x_max = ax.get_xlim()
                x_range = x_max - x_min
                if x_range > 0:
                    x_margin = x_range * 0.01
                    ax.set_xlim(x_min - x_margin, x_max + x_margin)

        plt.suptitle("Multi-Task Performance Summary", fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])

        # Fix ylim DeepAttNet
        for ax, n_levels in deepattnet_axes:
            y_min_fixed = -0.5
            y_max_fixed = n_levels - 0.5
            ax.set_ylim(y_min_fixed, y_max_fixed)
            ax.autoscale(enable=False, axis='y')
            ax.margins(y=0)

        plt.savefig(os.path.join(self.save_dir, "summary_dashboard.png"), dpi=300)
        plt.show()

    def _plot_summary_ratios(self, ax, df, x, cfg, main_color, metric_title):
        """
        FIX #2 — ylabel con unità corretta, label bande visibili in legenda,
        titolo descrittivo con nome metrica.
        """
        ratio_name = cfg['ratios'][0] if cfg['ratios'] else ""
        col_ratio  = f"variations.ratio.{ratio_name}.avg"

        if col_ratio in df.columns:
            ax.plot(x, df[col_ratio], color=main_color, linewidth=2,
                    label=f"{ratio_name.upper()} avg")

        # Bande: visibili con label e colori distinti (non più grigie senza label)
        band_colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']
        for bi, band in enumerate(cfg.get('bands', [])):
            for ci, ch in enumerate(['T7', 'T8']):
                col_band = f"variations.bp.{band}.{ch}"
                if col_band in df.columns:
                    color = band_colors[(bi * 2 + ci) % len(band_colors)]
                    ax.plot(x, df[col_band], color=color, linestyle='--',
                            alpha=0.5, linewidth=0.9,
                            label=f"{band.upper()} {ch}")

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
        # FIX #2 — unità corretta per tipo dato misto (ratio + bp)
        # Il ratio principale è sull'asse sinistro → usa unità ratio
        ax.set_ylabel(_variation_unit_label('ratio'))
        ax.set_title(f"{metric_title} — Ratio & Band Variations", loc='left')
        ax.legend(loc='upper right', fontsize='x-small', ncol=2)

    # ------------------------------------------------------------------
    # Metodi invariati
    # ------------------------------------------------------------------

    def _apply_overlays(self, axes, emo_df, test_res, t_min, t_max, t_offset, show_eq=False):
        """
        Applica overlay ai grafici.

        Args:
            show_eq: Se True, mostra le box di qualità EEG. Default: False
        """
        for ax in axes:
            self._plot_eeg_quality_overlay(ax, emo_df, t_min, t_max, t_offset)
            if test_res is not None:
                self._plot_test_results(ax, test_res, t_offset)

    def _populate_validation_axis(self, ax, deepattnet_df, emo_df, prob_map,
                                  col_emo, x_calc, t_min, t_max, t_offset):
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        has_emo = (emo_df is not None and not emo_df.empty and
                   col_emo and col_emo in emo_df.columns)

        if not has_deep and not has_emo:
            self._plot_text_center(ax, "No data loaded.")
            return

        # Calcola limiti comuni
        x_min_rel = x_calc.min()
        x_max_rel = x_calc.max()

        ax_twin = None
        if has_deep:
            ax_twin = self._plot_network_pred(ax, deepattnet_df, prob_map, x_calc)
            if ax_twin:
                ax_twin.set_xlim(x_min_rel, x_max_rel)  # FIX: Twin axis

        if has_emo:
            target_ax = ax_twin if ax_twin else ax
            self._plot_emotiv_pred(target_ax, emo_df, col_emo, t_min, t_max, t_offset)
            target_ax.set_xlim(x_min_rel, x_max_rel)  # FIX: Emotiv axis

        # FIX: Forza xlim anche sull'asse principale
        ax.set_xlim(x_min_rel, x_max_rel)

        if ax_twin is not None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_twin.get_legend_handles_labels()
            ax_twin.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small', ncol=2)
        else:
            ax.legend(loc='upper left', fontsize='small')

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference):
        rel_min, rel_max = x_reference.min(), x_reference.max()

        level_order = list(prob_map.keys())

        # ============================================================
        # COSTRUISCI TIMELINE CON RISOLUZIONE ALTA (0.1s o 0.01s)
        # ============================================================
        RESOLUTION = 0.01  # 100ms di risoluzione (o usa 0.01 per 10ms)

        # Calcola numero di bin
        duration = rel_max - rel_min
        num_bins = int(np.ceil(duration / RESOLUTION))

        timeline_probs = np.zeros((num_bins, len(level_order)))
        counts = np.zeros(num_bins)

        # Riempi timeline
        for _, row in deep_df.iterrows():
            # Skippa finestre completamente fuori dal range
            if row['end_t'] < rel_min or row['start_t'] > rel_max:
                continue

            # Taglia agli estremi
            s_abs = max(row['start_t'], rel_min)
            e_abs = min(row['end_t'], rel_max)

            # Converti in indici bin (relativi a rel_min)
            s_idx = int(np.floor((s_abs - rel_min) / RESOLUTION))
            e_idx = int(np.ceil((e_abs - rel_min) / RESOLUTION))

            # Clamp agli estremi dell'array
            s_idx = max(0, s_idx)
            e_idx = min(num_bins, e_idx)

            if s_idx >= num_bins or e_idx <= 0:
                continue

            for i, col_name in enumerate(prob_map.values()):
                timeline_probs[s_idx:e_idx, i] += row.get(col_name, 0)
            counts[s_idx:e_idx] += 1

        counts[counts == 0] = 1
        avg_probs = timeline_probs / counts[:, np.newaxis]
        winning_class_idx = np.argmax(avg_probs, axis=1)

        # ============================================================
        # ASSE TEMPORALE (parte da rel_min con step RESOLUTION)
        # ============================================================
        t_axis = np.linspace(rel_min, rel_min + num_bins * RESOLUTION, num_bins)

        # ============================================================
        # PLOT
        # ============================================================
        ax_probs = ax.twinx()
        colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']

        for i, level in enumerate(level_order):
            ax_probs.plot(t_axis, avg_probs[:, i],
                          label=f'DA-{level}', color=colors[i % len(colors)],
                          linewidth=1, alpha=0.3, linestyle='--')

        ax.step(t_axis, winning_class_idx,
                where='post', color='gray', label='DA-Class', zorder=1, linewidth=1.5)

        # ============================================================
        # LIMITI ESATTI
        # ============================================================
        ax.set_xlim(rel_min, rel_max)
        ax_probs.set_xlim(rel_min, rel_max)

        ax.set_yticks(range(len(level_order)))
        ax.set_yticklabels(level_order, fontsize=8)
        ax.set_ylabel('DeepAttNet Class')
        ax.set_ylim(-0.5, len(level_order) - 0.5)
        ax_probs.set_ylabel('DA Prob', color='gray')

        # ============================================================
        # DEBUG
        # ============================================================
        print(f"\n[DeepAttNet] Range: [{rel_min:.2f}, {rel_max:.2f}]s")
        print(f"[DeepAttNet] Resolution: {RESOLUTION}s, Bins: {num_bins}")
        print(f"[DeepAttNet] t_axis: [{t_axis[0]:.2f}, {t_axis[-1]:.2f}]s")
        print(f"[DeepAttNet] Primo dato: t={t_axis[0]:.2f}s, classe={level_order[winning_class_idx[0]]}")
        print(f"[DeepAttNet] Ultimo dato: t={t_axis[-1]:.2f}s, classe={level_order[winning_class_idx[-1]]}\n")

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset):
        raw_crop = raw_df.loc[
            (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
            ].copy()

        if raw_crop.empty:
            print(f"  ⚠️  WARNING: Emotiv crop empty for [{t_min}, {t_max}]")
            return

        # Patch bordi per interpolazione
        if not raw_crop.empty:
            last_before = raw_df[raw_df['Timestamp'] < t_min].tail(1)
            first_after = raw_df[raw_df['Timestamp'] > t_max].head(1)

            if not last_before.empty and pd.isna(raw_crop[col_emo].iloc[0]):
                raw_crop.iloc[0, raw_crop.columns.get_loc(col_emo)] = \
                    last_before[col_emo].values[0]
            if not first_after.empty and pd.isna(raw_crop[col_emo].iloc[-1]):
                raw_crop.iloc[-1, raw_crop.columns.get_loc(col_emo)] = \
                    first_after[col_emo].values[0]

            raw_crop[col_emo] = raw_crop[col_emo].interpolate(method='linear')

            # Plot
            t_rel = raw_crop['Timestamp'] - t_offset
            ax.plot(t_rel, raw_crop[col_emo],
                    label=f"Emotiv: {col_emo}", color='black', linewidth=1.5)

            # VERIFICA: Check range temporale
            print(f"  Emotiv plotted range: [{t_rel.min():.2f}, {t_rel.max():.2f}]")

            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled [0–1]")

        ax.set_ylim(0, 1)

    def _plot_eeg_quality_overlay(self, ax, raw_df, t_min, t_max, t_offset, show_eq=False):
        """
        Mostra intervalli di qualità EEG scadente.

        Args:
            show_eq: Se True, mostra le box grigie con alpha=0.5. Default: False
        """
        if not show_eq:
            return

        col_eq = 'EQ.OVERALL'
        if col_eq not in raw_df.columns: return
        df_crop = raw_df.loc[
            (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
        ].copy()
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
            ax.axvspan(t_start, t_end, alpha=0.1, color='gray', zorder=0)

    def _plot_test_results(self, ax, df, t_offset):
        """
        Mostra solo i test sbagliati o missati (timeout) come box colorate.

        - Rosso (alpha=0.1): risposta sbagliata
        - Blu (alpha=0.1): timeout/missato
        - Box dall'onsetTime al responseTime
        """
        if df.empty:
            return

        for _, row in df.iterrows():
            # Skippa le risposte corrette
            if row.get('isCorrect', False):
                continue

            # Determina il colore in base al tipo di errore
            if row.get('isTimeout', False):
                color = 'blue'  # Missato/Timeout
            else:
                color = 'red'   # Sbagliato

            # Calcola l'intervallo temporale dell'evento
            onset_time = row.get('onsetTime', row.get('responseTime')) - t_offset
            response_time = row['responseTime'] - t_offset

            # Disegna la box dall'onset al response
            ax.axvspan(onset_time, response_time, alpha=0.2, color=color, zorder=0)

    def _plot_text_center(self, ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center',
                transform=ax.transAxes, color=color, fontsize=12)

    def _format_xaxis(self, ax, num_ticks=12, show_label=True):
        """
        Formatta asse X con tick MM:SS uniformemente spaziati.

        Args:
            num_ticks: Numero di tick (default 12)
            show_label: Se True mostra "Time (MM:SS)"
        """

        def time_formatter(val, pos):
            mins = int(val // 60)
            secs = int(val % 60)
            return f"{mins:02d}:{secs:02d}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))

        # Genera tick uniformi
        x_min, x_max = ax.get_xlim()
        all_ticks = np.linspace(x_min, x_max, num_ticks)
        ax.set_xticks(all_ticks)

        if show_label:
            ax.set_xlabel("Time (MM:SS)", fontsize=10)
        else:
            ax.set_xlabel("")

        # Callback per zoom
        def on_xlims_change(event_ax):
            if event_ax != ax:
                return
            new_x_min, new_x_max = ax.get_xlim()
            new_ticks = np.linspace(new_x_min, new_x_max, num_ticks)
            ax.set_xticks(new_ticks)
            ax.figure.canvas.draw_idle()

        # Disconnetti vecchi callback
        try:
            cid_list = list(ax.callbacks.callbacks.get('xlim_changed', {}).keys())
            for cid in cid_list:
                ax.callbacks.disconnect(cid)
        except:
            pass

        ax.callbacks.connect('xlim_changed', on_xlims_change)

    def _finalize_and_save(self, fig, ax1, ax2, ax3, title, metric_type):
        # ============================================================
        # FORMATTAZIONE ASSI X: 12 tick, label solo su ax3
        # ============================================================
        self._format_xaxis(ax1, num_ticks=12, show_label=False)
        self._format_xaxis(ax2, num_ticks=12, show_label=False)
        self._format_xaxis(ax3, num_ticks=12, show_label=True)  # ← Solo questo

        # ============================================================
        # PADDING
        # ============================================================
        for ax in [ax1, ax2]:
            y_min, y_max = ax.get_ylim()
            y_range = y_max - y_min
            if y_range > 0:
                y_margin = y_range * 0.1
                ax.set_ylim(y_min - y_margin, y_max + y_margin)

            x_min, x_max = ax.get_xlim()
            x_range = x_max - x_min
            if x_range > 0:
                x_margin = x_range * 0.01
                ax.set_xlim(x_min - x_margin, x_max + x_margin)

            ax.grid(True, alpha=0.2, linestyle='--')

        # ax3: solo padding X
        x_min, x_max = ax3.get_xlim()
        x_range = x_max - x_min
        if x_range > 0:
            x_margin = x_range * 0.01
            ax3.set_xlim(x_min - x_margin, x_max + x_margin)

        ax3.grid(True, alpha=0.2, linestyle='--')

        # ============================================================
        # TIGHT_LAYOUT
        # ============================================================
        plt.suptitle(f"{title} Analysis", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        plt.subplots_adjust(hspace=0.25)

        # ============================================================
        # FIX YLIM DEEPATTNET
        # ============================================================
        has_deepattnet = any('DA-' in line.get_label() for line in ax3.get_lines())

        if has_deepattnet:
            n_levels = len(ax3.get_yticklabels())
            y_min_fixed = -0.5
            y_max_fixed = n_levels - 0.5
            ax3.set_ylim(y_min_fixed, y_max_fixed)
            ax3.autoscale(enable=False, axis='y')
            ax3.margins(y=0)
        else:
            y_min, y_max = ax3.get_ylim()
            y_range = y_max - y_min
            if y_range > 0:
                y_margin = y_range * 0.12
                ax3.set_ylim(y_min - y_margin, y_max + y_margin)

        plt.savefig(os.path.join(self.save_dir, f"{metric_type}_full.png"), dpi=300)
        plt.show()

    def _export_single_plots_as_image(self, ax1, ax2, ax3, fig, metric_type):
        pass


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("--- DATA LOADING ---")

    (df_raw, metrics_map, df_test_res, df_mwl,
     df_str, prob_map_mwl, prob_map_str, task_name, base_dir) = DataLoader.load_all()

    if df_raw is None:
        return
    if not metrics_map:
        print("No metrics loaded. Exiting...")
        return

    # Determina la directory di salvataggio per i plot
    if base_dir:
        plots_dir = os.path.join(base_dir, 'PLOTS')
        print(f"Plots will be saved in: {plots_dir}")
    else:
        plots_dir = 'PLOTS'
        print(f"Using default plots directory: {plots_dir}")

    metric_plotter = MetricPlotter(save_dir=os.path.join(plots_dir, 'metric_plots'))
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
            }

        metric_plotter.plot_metrics(
            df, df_raw, metric_type=key,
            task_name=task_name,
            deepattnet_df=dan_df, prob_map=dan_prob_map,
            test_res=df_test_res,
        )

    if task_data_dict:
        print("Plotting Summary Dashboard...")
        metric_plotter.plot_summary_dashboard(task_data_dict, df_raw, test_res=df_test_res)


if __name__ == "__main__":
    main()