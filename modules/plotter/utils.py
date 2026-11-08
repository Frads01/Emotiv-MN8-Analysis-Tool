import os
from scipy.interpolate import make_interp_spline

import numpy as np

from .. import CONSTANTS as cst
from ..logging_utils import debug

def save_metrics_plot(fig, save_dir, filename, dpi=300, bbox_inches='tight'):
    """Saves metrics plot figure to specified directory."""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    print(f"[plotter] Salvato grafico metrics: {filename}")


def plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=cst.INTERPOLATE_GRAPHS):
    if interp and len(x) > 3:
        try:
            spline = make_interp_spline(x, y, k=2)
            xs = np.linspace(x.min(), x.max(), 300)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
        except Exception as e:
            debug(f"interpolazione spline non riuscita, viene disegnata la spezzata: {e}")
            line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
        return line

    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line

# ---------------------------------------------------------------------------
# Helpers unità di misura — modulo-level per uso condiviso tra classi
# ---------------------------------------------------------------------------

def _variation_unit_label(data_type='bp'):
    """Returns Y-axis label consistent with variation scaling in CONSTANTS."""
    if getattr(cst, 'USE_LOG_FOR_VARIATION', False) and data_type == 'bp':
        return 'Variation (dB)'
    if getattr(cst, 'USE_STD_FOR_VARIATION', False):
        return 'Variation (Z-score vs baseline)'
    if getattr(cst, 'IS_ROBUST_SCALING', False):
        if getattr(cst, 'CLIP_OUTLIERS', False):
            clip_val = getattr(cst, 'ROBUST_CLIP_IQR', 3.0)
            return f'Robust scale [+-{clip_val:.0f} IQR task]'
        return 'Robust scale (IQR units, task)'
    return 'Variation (% vs baseline)'


def add_plot_tooltips(lines, unit='', t_global_start=None):
    """Enables interactive hover tooltips for Matplotlib line artists using mplcursors."""
    if not getattr(cst, 'PLOT_TOOLTIPS', True) or not lines:
        return None

    import mplcursors
    cursor = mplcursors.cursor(lines, hover=True)

    @cursor.connect("add")
    def on_add(sel):
        label = sel.artist.get_label()
        t_abs = sel.target[0]  # Timestamp assoluto dall'asse X
        v = sel.target[1]

        # Formattazione unità di misura
        unit_str = f" {unit}" if unit else ""

        # Conversione timestamp in formato relativo MM:SS
        if t_global_start is not None:
            t_rel = t_abs - t_global_start
            mins = int(t_rel // 60)
            secs = int(t_rel % 60)
            time_str = f"{mins:02d}:{secs:02d}"
        else:
            time_str = f"{t_abs:.1f}s"

        sel.annotation.set_text(
            f"{label}\nt: {time_str}\nval: {v:.2f}{unit_str}"
        )

    return cursor


def _extend_step(x, y, dt=None):
    """Extends final step interval for step plots."""
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 2:
        return x, y
    if dt is None:
        dt = x[-1] - x[-2]  # durata dell'ultimo intervallo
    return np.append(x, x[-1] + dt), np.append(y, y[-1])

def clip_data_series(series_data, clip_enabled=None):
    """Clips series at zero when baseline clipping is enabled."""
    if clip_enabled is None:
        clip_enabled = getattr(cst, "BASELINE_PLOT_CLIP", False)
    if clip_enabled:
        return np.maximum(series_data, 0.0)
    return series_data


def close_tk_window(root):
    """Chiude una finestra Tkinter senza far fallire la chiusura dell'applicazione.

    Fa due cose in sequenza, ognuna protetta per conto suo: esce dal ciclo di
    eventi con ``quit()`` e poi distrugge la finestra con ``destroy()``. Se la
    prima non riesce si tenta comunque la seconda, perche` una finestra non
    distrutta lascia il processo appeso.

    I fallimenti vengono registrati con ``debug`` e non con ``warning``: a
    questo punto l'utente ha gia` chiuso la finestra e un avviso sarebbe solo
    rumore.

    Era scritta due volte, identica, come metodo ``_on_close`` di
    ``SummaryPlotsApp`` in summary_plotter.py e di
    ``InteractiveCurveComparisonApp`` in validation/curve_comparison.py.

    Args:
        root: la finestra radice Tkinter.
    """
    try:
        root.quit()
    except Exception as e:
        debug(f"uscita dal ciclo di eventi Tk non riuscita: {e}")
    try:
        root.destroy()
    except Exception as e:
        debug(f"distruzione della finestra non riuscita: {e}")
