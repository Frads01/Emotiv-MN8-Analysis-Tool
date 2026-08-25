import os
import re
from scipy.interpolate import make_interp_spline, CubicSpline

from . import *

def save_metrics_plot(fig, save_dir, filename, dpi=300, bbox_inches='tight'):
    """
    Salva un plot delle metriche nella cartella specificata.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    print(f"[plotter] Salvato grafico metrics: {filename}")


def _annotate_stat(ax, stars, cohens_d, n_eff, label, y_frac=0.97):
    """Annotazione statistica compatta: 'TLI avg: * | d=+0.62 (medium) | N=45'"""
    if stars == "ns" and (cohens_d is None or (isinstance(cohens_d, float) and (np.isnan(cohens_d) or abs(cohens_d) < 0.2))):
        return
    d_label = ""
    if cohens_d is not None and isinstance(cohens_d, float) and not np.isnan(cohens_d):
        for thr, lbl in [(0.2,"negligible"),(0.5,"small"),(0.8,"medium"),(float("inf"),"large")]:
            if abs(cohens_d) < thr:
                d_label = lbl
                break
        d_label = f"d={cohens_d:+.2f} ({d_label})"
    parts = [p for p in [stars, d_label, f"N={n_eff}"] if p]
    text  = f"{label}: {chr(124).join(parts)}"
    is_sig = stars != "ns"
    ax.text(0.01, y_frac, text,
            transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
            color="#c0392b" if is_sig else "#7f8c8d",
            fontweight="bold" if is_sig else "normal",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.75, edgecolor="none"),
            zorder=5)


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


def plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=cst.INTERPOLATE_GRAPHS):
    if interp and len(x) > 3:
        try:
            spline = make_interp_spline(x, y, k=2)
            xs = np.linspace(x.min(), x.max(), 300)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
        except Exception:
            line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
        return line

    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line

# ---------------------------------------------------------------------------
# Helpers unità di misura — modulo-level per uso condiviso tra classi
# ---------------------------------------------------------------------------

def _variation_unit_label(data_type='bp'):
    """
    Etichetta asse Y coerente con la scala effettivamente usata in std_metrics.py.

    Priorità:
      1. USE_LOG_FOR_VARIATION (solo bp)  → 'Variation (dB)'
      2. USE_STD_FOR_VARIATION             → 'Variation (Z-score vs baseline)'
      3. IS_ROBUST_SCALING=True            → 'Robust scale (IQR units, task)'
         con annotazione clip se CLIP_OUTLIERS=True
      4. Fallback                          → 'Variation (% vs baseline)'
    """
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
    """
    Abilita i tooltip interattivi per una lista di linee Matplotlib
    usando mplcursors, se PLOT_TOOLTIPS è True.

    Args:
        lines: Lista di linee Matplotlib
        unit: Unità di misura per il valore
        t_global_start: Timestamp globale di inizio per convertire timestamp assoluti in relativi (MM:SS)
    """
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
    """Estensione intervallo finale per ax.step."""
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 2:
        return x, y
    if dt is None:
        dt = x[-1] - x[-2]  # durata dell'ultimo intervallo
    return np.append(x, x[-1] + dt), np.append(y, y[-1])

def clip_data_series(series_data):
    """Applica l'eventuale clipping comune alle serie mostrate dal plotter."""
    is_percentage = not getattr(cst, "USE_LOG_FOR_VARIATION", False) and not getattr(cst, "USE_STD_FOR_VARIATION", False)
    if getattr(cst, "CLIP_PLOTTED_DATA", False) and is_percentage:
        return np.maximum(series_data, 0.0)
    return series_data
