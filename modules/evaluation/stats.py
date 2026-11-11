"""
modules.evaluation.stats
========================
Pure statistical helpers of ``EVALUATION.py``: no file reading, the output
depends only on the arguments.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

__all__ = [
    "wolpaw_bits", "itr_bits_per_min", "sus_scores", "spearman",
    "correlation_family", "center_distance", "select_cases", "percentile_in",
    "trend_stats", "paired_test", "two_group_test", "kruskal_test",
]

#: SUS items of the two Lewis & Sauro (2009) sub-scales.
SUS_USABLE_ITEMS = (1, 2, 3, 5, 6, 7, 8, 9)
SUS_LEARNABLE_ITEMS = (4, 10)


def wolpaw_bits(p, n_targets):
    """Bits per selection of the Wolpaw formula.

    Accuracy at or below chance (1/N) gives 0, accuracy 1 gives log2(N).
    """
    if p is None or pd.isna(p) or n_targets < 2:
        return np.nan
    if p >= 1:
        return float(np.log2(n_targets))
    if p <= 1.0 / n_targets:
        return 0.0
    return float(np.log2(n_targets) + p * np.log2(p)
                 + (1 - p) * np.log2((1 - p) / (n_targets - 1)))


def itr_bits_per_min(correct, wrong, duration_s, n_targets):
    """Information transfer rate (bit/min) of a run of selections."""
    total = correct + wrong
    if not total or not duration_s or pd.isna(duration_s) or duration_s <= 0:
        return np.nan
    return wolpaw_bits(correct / total, n_targets) * total / (duration_s / 60.0)


def sus_scores(items):
    """SUS total and Lewis & Sauro sub-scales from the raw 1-5 answers.

    Args:
        items: DataFrame with columns 1..10 (the item number), one row per
            subject.

    Returns:
        DataFrame: ``SUS``, ``SUS usable``, ``SUS learnable`` (all 0-100).
    """
    contrib = pd.DataFrame(index=items.index)
    for k in range(1, 11):
        x = pd.to_numeric(items[k], errors="coerce")
        contrib[k] = (x - 1) if k % 2 == 1 else (5 - x)
    return pd.DataFrame({
        "SUS": contrib.sum(axis=1, min_count=10) * 2.5,
        "SUS usable": contrib[list(SUS_USABLE_ITEMS)].sum(axis=1, min_count=8) * 100 / 32,
        "SUS learnable": contrib[list(SUS_LEARNABLE_ITEMS)].sum(axis=1, min_count=2) * 100 / 8,
    }, index=items.index)


def spearman(x, y):
    """Pairwise-complete Spearman: (N, rho, p); NaN when not computable."""
    d = pd.concat([pd.Series(x), pd.Series(y)], axis=1).apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 3 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return len(d), np.nan, np.nan
    r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return len(d), float(r), float(p)


def _robust_mask(x, z_limit):
    z = (x - x.mean()) / x.std()
    return z.abs() < z_limit


def correlation_family(df, target, predictors, family, outlier_z=2.0):
    """Spearman of ``target`` against every predictor, corrected as one family.

    Holm controls the chance of even one false positive in the family, FDR
    (Benjamini-Hochberg) the expected share of false positives among the
    significant results. ``rho w/o outliers`` repeats the test without the
    subjects with |z| >= ``outlier_z`` on either variable.
    """
    rows = []
    for col in predictors:
        if col == target or col not in df:
            continue
        n, r, p = spearman(df[col], df[target])
        pair = df[[col, target]].apply(pd.to_numeric, errors="coerce").dropna()
        keep = _robust_mask(pair[col], outlier_z) & _robust_mask(pair[target], outlier_z)
        n_r, r_r, p_r = spearman(pair[col][keep], pair[target][keep])
        rows.append({"family": family, "target": target, "variable": col, "N": n, "rho": r, "p": p,
                     "N w/o outliers": n_r, "rho w/o outliers": r_r, "p w/o outliers": p_r})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    ok = out["p"].notna()
    out["p Holm"] = np.nan
    out["p FDR"] = np.nan
    if ok.any():
        out.loc[ok, "p Holm"] = multipletests(out.loc[ok, "p"], method="holm")[1]
        out.loc[ok, "p FDR"] = multipletests(out.loc[ok, "p"], method="fdr_bh")[1]
    out["tests in family"] = int(ok.sum())
    return out.sort_values("p").reset_index(drop=True)


def center_distance(df, features, center="mean"):
    """Euclidean distance of every row from the cohort center, on z-scores."""
    x = df[features].apply(pd.to_numeric, errors="coerce")
    z = (x - x.agg(center)) / x.std()
    return np.sqrt((z ** 2).sum(axis=1, min_count=1)).sort_values()


def select_cases(df, duration_col, average_method="duration", features=None):
    """Worst (longest), best (shortest) and average subject.

    ``average_method``: ``duration`` picks the subject whose duration is
    closest to the cohort mean; ``multivariate`` the one closest to the mean
    of ``features`` (z-scored).
    """
    dur = pd.to_numeric(df[duration_col], errors="coerce").dropna()
    worst, best = dur.idxmax(), dur.idxmin()
    pool = df.drop(index=[worst, best])
    if average_method == "multivariate" and features:
        dist = center_distance(df, features, "mean").drop(index=[worst, best], errors="ignore")
        average = dist.idxmin()
    else:
        average = (pd.to_numeric(pool[duration_col], errors="coerce") - dur.mean()).abs().idxmin()
    return {"worst": worst, "average": average, "best": best}


def percentile_in(values, value):
    """Percentile rank (0-100, ties counted half) of ``value`` in ``values``."""
    v = pd.Series(values).dropna()
    if v.empty or pd.isna(value):
        return np.nan
    return float(((v < value).mean() + 0.5 * (v == value).mean()) * 100)


def trend_stats(t_min, y, n_bins=10):
    """Level, variability and trend of one epoch series.

    Args:
        t_min: epoch start times in minutes.
        y: the metric values.
        n_bins: bins of normalized time for the shape curve.

    Returns:
        tuple[dict, np.ndarray]: the statistics and the binned curve.
    """
    d = pd.DataFrame({"t": np.asarray(t_min, float), "y": np.asarray(y, float)}).dropna()
    if len(d) < 3:
        return {}, np.full(n_bins, np.nan)
    lr = stats.linregress(d.t, d.y)
    span = d.t.max() - d.t.min()
    x = (d.t - d.t.min()) / span if span > 0 else d.t * 0
    bins = pd.cut(x, np.linspace(0, 1, n_bins + 1), include_lowest=True, labels=False)
    curve = d.y.groupby(bins).mean().reindex(range(n_bins)).to_numpy()
    third = max(len(d) // 3, 1)
    first, last = d.y.iloc[:third].mean(), d.y.iloc[-third:].mean()
    return {
        "mean": d.y.mean(), "std": d.y.std(), "iqr": d.y.quantile(.75) - d.y.quantile(.25),
        "slope per min": lr.slope, "rho time": stats.spearmanr(d.t, d.y)[0],
        "first third": first, "last third": last, "last - first": last - first,
        "duration min": span,
    }, curve


def paired_test(a, b):
    """Two-sided Wilcoxon signed-rank on paired values; NaN if not computable."""
    d = pd.concat([pd.Series(a), pd.Series(b)], axis=1).apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 2 or (d.iloc[:, 1] - d.iloc[:, 0]).abs().sum() == 0:
        return np.nan
    try:
        return float(stats.wilcoxon(d.iloc[:, 0], d.iloc[:, 1]).pvalue)
    except ValueError:
        return np.nan


def two_group_test(a, b):
    """Two-sided Mann-Whitney U; NaN if a group is empty."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if a.empty or b.empty:
        return np.nan
    return float(stats.mannwhitneyu(a, b).pvalue)


def kruskal_test(groups):
    """Kruskal-Wallis over the non-empty groups; NaN if fewer than two."""
    groups = [pd.Series(g).dropna() for g in groups]
    groups = [g for g in groups if not g.empty]
    if len(groups) < 2:
        return np.nan
    try:
        return float(stats.kruskal(*groups).pvalue)
    except ValueError:
        return np.nan
