"""Shape of a metric over the duration of a task: rising, falling, flat or U-shaped.

The epoch series is first reduced to the medians of ``n_bins`` consecutive
blocks of equal length (the median ignores the isolated artefacts of the
epochs). The blocks are then fitted with a quadratic and a linear model of the
normalized time ``t`` in [0, 1]:

* **∩ / ∪** -- the quadratic term is significant (t-test, ``alpha``), the vertex
  falls inside the task (``VERTEX_RANGE``) and both arms change by at least
  ``min_delta`` percentage points;
* **↗ / ↘** -- otherwise, the slope of the linear fit is significant and the
  fitted change from start to end is at least ``min_delta``;
* **→** -- neither: the metric stays flat within its noise.

The test uses the block-to-block scatter as noise, so a short or noisy task
needs a larger change to leave the flat class.
"""

import numpy as np
from scipy import stats

#: Number of time blocks the epochs are split into.
TREND_BINS = 10

#: Significance level of the slope and of the quadratic term.
TREND_ALPHA = 0.05

#: Smallest change (percentage points) that counts as a rise or a fall.
TREND_MIN_DELTA = 5.0

#: The vertex must fall in this part of the task to call the curve parabolic.
VERTEX_RANGE = (0.2, 0.8)

#: Trend code -> (symbol, Italian label). The symbols are matplotlib mathtext:
#: the plot fonts (Arial, Latin Modern Roman) have no arrow or cap/cup glyphs.
TREND_LABELS = {
    "up": (r"$\nearrow$", "Crescente"),
    "down": (r"$\searrow$", "Decrescente"),
    "flat": (r"$\rightarrow$", "Costante"),
    "peak": (r"$\cap$", "Sale poi scende"),
    "valley": (r"$\cup$", "Scende poi sale"),
}


def _fit(t, y, degree):
    """Least-squares polynomial fit; returns (coefficients low->high, p-value of the top term)."""
    X = np.column_stack([t ** k for k in range(degree + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - (degree + 1)
    resid = y - X @ beta
    s2 = float(resid @ resid) / dof
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[degree, degree])
    if se == 0:
        p = 0.0 if beta[degree] != 0 else 1.0
    else:
        p = float(2 * stats.t.sf(abs(beta[degree] / se), dof))
    return beta, p


def bin_medians(values, n_bins=TREND_BINS):
    """Medians of ``n_bins`` consecutive blocks of an epoch series.

    Args:
        values: the metric value of every epoch, in time order (NaN skipped).
        n_bins: number of time blocks.

    Returns:
        numpy.ndarray | None: the ``n_bins`` block medians, in time order;
        None with fewer than three epochs per block.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3 * n_bins:
        return None
    return np.array([np.median(c) for c in np.array_split(vals, n_bins)])


def classify_points(y, alpha=TREND_ALPHA, min_delta=TREND_MIN_DELTA):
    """Classify a series of block medians.

    The points are placed evenly in [0, 1], each at the centre of its block.
    ``classify_trend`` calls it on the medians of one task; it can also take
    the medians of several tasks put one after the other.

    Args:
        y: the block medians, in time order.
        alpha: significance level of the fitted terms.
        min_delta: smallest change, in the units of ``y``, that counts.

    Returns:
        dict: see :func:`classify_trend`.
    """
    y = np.asarray(y, dtype=float)
    t = (np.arange(len(y)) + 0.5) / len(y)

    quad, p_quad = _fit(t, y, 2)
    a, b, c = quad
    if p_quad < alpha and c != 0:
        t_v = -b / (2 * c)
        if VERTEX_RANGE[0] <= t_v <= VERTEX_RANGE[1]:
            f = lambda x: a + b * x + c * x * x
            arms = (float(f(t_v) - f(0.0)), float(f(1.0) - f(t_v)))
            if min(abs(arms[0]), abs(arms[1])) >= min_delta:
                return {
                    "code": "peak" if c < 0 else "valley", "t": t, "y": y,
                    "fit": quad, "delta": float(f(1.0) - f(0.0)), "arms": arms, "p": p_quad,
                }

    lin, p_lin = _fit(t, y, 1)
    delta = float(lin[1])
    if p_lin < alpha and abs(delta) >= min_delta:
        code = "up" if delta > 0 else "down"
    else:
        code = "flat"
    return {"code": code, "t": t, "y": y, "fit": lin, "delta": delta, "arms": None, "p": p_lin}


def classify_trend(values, n_bins=TREND_BINS, alpha=TREND_ALPHA, min_delta=TREND_MIN_DELTA):
    """Classify the time course of one metric over a task.

    Args:
        values: the metric value of every epoch, in time order (NaN skipped).
        n_bins: number of time blocks.
        alpha: significance level of the fitted terms.
        min_delta: smallest change, in the units of ``values``, that counts.

    Returns:
        dict | None: None with fewer than three epochs per block, otherwise
        ``code`` (a ``TREND_LABELS`` key), ``t`` and ``y`` (block centres in
        [0, 1] and block medians), ``fit`` (polynomial coefficients, low to
        high, of the curve that supports the class), ``delta`` (fitted end
        minus start), ``arms`` (rise/fall before and after the vertex, only
        for the parabolic classes) and ``p`` (p-value of the deciding term).
    """
    y = bin_medians(values, n_bins)
    if y is None:
        return None
    return classify_points(y, alpha, min_delta)


def trend_text(result, unit="%"):
    """Short plot label of a ``classify_trend`` result, e.g. ``$\\cup$ Scende poi sale (-62 / +52%)``.

    ``%`` is not a mathtext special character outside ``$...$``, so the label
    can go straight into ``Axes.text``.
    """
    if result is None:
        return "n.d."
    symbol, label = TREND_LABELS[result["code"]]
    if result["arms"] is not None:
        a1, a2 = result["arms"]
        return f"{symbol} {label} ({a1:+.0f} / {a2:+.0f}{unit})"
    if result["code"] == "flat":
        return f"{symbol} {label}"
    return f"{symbol} {label} ({result['delta']:+.0f}{unit})"
