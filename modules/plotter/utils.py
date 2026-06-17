import os
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline

from .. import CONSTANTS as cst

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
    """Apply common labels, grid, legend, and optional axis margins."""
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
    """Plot a line, optionally using quadratic spline interpolation."""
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

def clip_data_series(series_data, target_type):
    """Esegue il clipping dei dati rispetto alla baseline."""
    if getattr(cst, "CLIP_DATA", False):
        targets = getattr(cst, "CLIP_TARGETS", [])
        if target_type in targets:
            return np.maximum(series_data, 0.0)
    return series_data

def compute_thresholds_for_series(all_tasks_data, metric_key, col_name):
    """Compute semantic low/normal/moderate/high thresholds for a metric column."""
    values = []
    target_type = 'ratio' if col_name.startswith('ratio') else ('band' if col_name.startswith('band') else 'pm')

    for task_name, task_dict in all_tasks_data.items():
        if not getattr(cst, "INCLUDE_BASELINE", True) and "baseline_" in task_name.lower():
            continue
        df = task_dict.get('metrics_map', {}).get(metric_key)
        if df is not None and not df.empty and col_name in df.columns:
            y = pd.to_numeric(df[col_name], errors='coerce').to_numpy()
            y = y[np.isfinite(y)]
            y = clip_data_series(y, target_type)
            values.extend(y.tolist())

    valid_data = np.asarray(values, dtype=float)
    clip_active = getattr(cst, "CLIP_DATA", False)

    if clip_active and target_type in getattr(cst, "CLIP_TARGETS", []):
        # low=0 per definizione (baseline shiftata), percentili solo sopra baseline
        eps = np.finfo(float).eps * 1e3
        above_baseline = valid_data[valid_data > eps]

        if len(above_baseline) < 3:
            return None

        if getattr(cst, "THRESH_MODE", "tertile") == "kmeans":
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=4, random_state=42, n_init=10)
            km.fit(above_baseline.reshape(-1, 1))
            centers = np.sort(km.cluster_centers_.ravel()).tolist()
            low, normal, moderate, high = centers[0], centers[1], centers[2], centers[3]
        else:
            low = 0
            normal, moderate, high = np.percentile(above_baseline, [33.33, 66.66, 100.0])

        return {
            "low":      float(low),
            "normal":   float(normal),
            "moderate": float(moderate),
            "high":     float(high),
        }

    else:
        # Calcolo soglie su intera distribuzione (CLIP_DATA=False)
        if len(valid_data) < 4 or np.unique(valid_data).size < 3:
            return None

        if getattr(cst, "THRESH_MODE", "tertile") == "kmeans":
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=4, random_state=42, n_init=10)
            km.fit(valid_data.reshape(-1, 1))
            split_points = np.sort(km.cluster_centers_.ravel()).tolist()
        else:
            split_points = [float(p) for p in np.percentile(valid_data, [0.0, 33.33, 66.66, 100.0])]

        return {
            "low":      split_points[0],
            "normal":   split_points[1],
            "moderate": split_points[2],
            "high":     split_points[3],
        }
