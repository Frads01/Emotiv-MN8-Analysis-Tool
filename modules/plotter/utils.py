"""Shared plotting helpers: saving, line drawing, tooltips, axis labels, Tk shutdown."""

import os
from scipy.interpolate import PchipInterpolator

import numpy as np

from .. import CONSTANTS as cst
from ..logging_utils import debug, warning

def save_metrics_plot(fig, save_dir, filename, dpi=300, bbox_inches='tight'):
    """Save a Matplotlib figure into ``save_dir`` (created if needed)."""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    print(f"[plotter] Saved metrics plot: {filename}")


def plot_smooth_line(ax, x, y, interp=None, **kwargs):
    """Draw a curve, smoothed with PCHIP if ``interp`` (default ``cst.INTERPOLATE_GRAPHS``).

    It is the only graphical smoothing function of the plotters: it affects
    only the drawing, not the data. PCHIP goes through every point without
    overshooting the local maxima and minima, so it does not invent peaks.
    It needs at least four valid points and strictly increasing X values;
    otherwise the plain polyline is drawn, with NaNs left as gaps.

    Returns:
        matplotlib.lines.Line2D | None: the drawn line, or None if there is
        no valid point.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        return None

    if interp is None:
        interp = getattr(cst, "INTERPOLATE_GRAPHS", True)

    x_val = x[valid]
    y_val = y[valid]
    if interp and len(x_val) >= 4 and np.all(np.diff(x_val) > 0):
        try:
            xs = np.linspace(x_val[0], x_val[-1], max(len(x_val) * 8, 300))
            line, = ax.plot(xs, PchipInterpolator(x_val, y_val)(xs), **kwargs)
            return line
        except Exception as e:
            warning(f"PCHIP interpolation failed, drawing the line without smoothing: {e}")

    line, = ax.plot(x, y, **kwargs)
    return line

# ---------------------------------------------------------------------------
# Unit-of-measure helpers, module level so that every class can share them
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
        """Fill the tooltip with label, time (MM:SS if a start is known) and value."""
        label = sel.artist.get_label()
        t_abs = sel.target[0]  # absolute timestamp from the X axis
        v = sel.target[1]

        # Unit of measure
        unit_str = f" {unit}" if unit else ""

        # Convert the timestamp to relative MM:SS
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
        dt = x[-1] - x[-2]  # duration of the last interval
    return np.append(x, x[-1] + dt), np.append(y, y[-1])

def clip_data_series(series_data, clip_enabled=None):
    """Clips series at zero when baseline clipping is enabled."""
    if clip_enabled is None:
        clip_enabled = getattr(cst, "BASELINE_PLOT_CLIP", False)
    if clip_enabled:
        return np.maximum(series_data, 0.0)
    return series_data


def close_tk_window(root):
    """Close a Tkinter window without making the application shutdown fail.

    Does two things in sequence, each guarded on its own: leaves the event
    loop with ``quit()`` and then destroys the window with ``destroy()``. If
    the first fails the second is still attempted, because a window that is
    not destroyed leaves the process hanging.

    Failures are logged with ``debug`` rather than ``warning``: at this point
    the user has already closed the window and a warning would just be noise.

    Used as the ``_on_close`` handler of the Tkinter windows, such as
    ``InteractiveCurveComparisonApp``.

    Args:
        root: the Tkinter root window.
    """
    try:
        root.quit()
    except Exception as e:
        debug(f"could not leave the Tk event loop: {e}")
    try:
        root.destroy()
    except Exception as e:
        debug(f"could not destroy the window: {e}")


def format_biomarker(bm_code):
    """Short name of a biomarker code, as mathtext for the bands: ``ratio.tli.avg`` -> ``TLI``."""
    clean = str(bm_code).strip()
    for prefix in ("ratio.", "band."):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    if clean.endswith(".avg"):
        clean = clean[:-len(".avg")]
    names = {
        "tli": "TLI", "ei": "EI", "btr": "BTR", "bar": "BAR",
        "betah": r"$\beta_{\mathrm{high}}$", "beta_high": r"$\beta_{\mathrm{high}}$",
        "betahigh": r"$\beta_{\mathrm{high}}$",
        "betal": r"$\beta_{\mathrm{low}}$", "beta_low": r"$\beta_{\mathrm{low}}$",
        "betalow": r"$\beta_{\mathrm{low}}$",
        "beta": r"$\beta$", "alpha": r"$\alpha$", "theta": r"$\theta$",
        "gamma": r"$\gamma$", "delta": r"$\delta$",
    }
    return names.get(clean.lower(), clean)


def cognitive_metric_label(dim_name, bm_code, newline=False):
    """Name of a cognitive dimension with its biomarker: ``Cognitive Load (TLI)``."""
    sep = "\n" if newline else " "
    return f"{dim_name}{sep}({format_biomarker(bm_code)})"
