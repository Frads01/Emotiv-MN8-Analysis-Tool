"""Global processing, external references (PM, TSception) and export of the metrics."""

import json
import os

import numpy as np
import pandas
import pandas as pd

from .. import CONSTANTS as cst
from .std_metrics import StdMetrics
import re
from pathlib import Path

# is_epoch_in_valid_infos lives in features/utils.py, the module that
# produces the epochs, and is re-exported from here.
from ..features.utils import STAT_KEYS, is_epoch_in_valid_infos
from ..logging_utils import warning

# ---------------------------------------------------------------------------
# Canonical form of the column names
# ---------------------------------------------------------------------------
#
# A column name is canonical when the channel is in the LAST position:
#
#     band.<band>.<channel>                 e.g. band.theta.T7
#     ratio.<index>.<channel>               e.g. ratio.tli.avg
#     band.<band>.<channel>.<statistic>     e.g. band.theta.T7.median
#     ratio.<index>.<channel>.<statistic>   e.g. ratio.tli.avg.iqr
#
# The renaming functions below bring into this form the names that
# `pandas.json_normalize` derives from the in-memory dicts, where the order of
# the fields follows the nesting (channel first, then band).
#
# All the rules are IDEMPOTENT: applying them twice gives the same result as
# applying them once. This is guaranteed by the guard on CHANNELS_AND_CLUSTERS:
# the fields are swapped only if the first one is a channel, i.e. only if the
# name is NOT canonical yet. Without the guard an already correct name such as
# `ratio.tli.avg` would be broken into `ratio.avg.tli`.

#: Real channels of the MN8 headset plus the averaged cluster.
#: A name must be swapped when the FIRST field after the prefix is one of
#: these: it means the channel is in the wrong position.
CHANNELS_AND_CLUSTERS = frozenset({"T7", "T8", "avg"})

#: Suffixes that identify a statistics column.
#: They come from ``STAT_KEYS`` in ``modules/features/utils.py``, i.e. from the
#: keys ``_get_stats`` actually produces, so the two lists cannot diverge.
STAT_SUFFIXES = tuple(STAT_KEYS)

#: Regex alternation of the suffixes, from the longest to the shortest.
#: The decreasing order prevents ``mad`` from consuming the prefix of
#: ``mad_scaled`` and leaving the ``$`` anchor without a match.
_RX_STAT = "|".join(re.escape(s) for s in sorted(STAT_SUFFIXES, key=len, reverse=True))


def _valid(v):
    """True if the value is usable, i.e. neither ``None`` nor ``NaN``."""
    return v is not None and not np.isnan(v)


def _to01(v, vmin, vmax):
    """Normalize a value into [0, 1] according to ``cst.NORM_TYPE``.

    Args:
        v: the value to normalize.
        vmin: lower bound of the reference range, computed globally over all
            the tasks.
        vmax: upper bound of the same range.

    Returns:
        float: the value mapped into [0, 1], or ``NaN`` if ``v`` is not
        usable. The computation depends on ``cst.NORM_TYPE``:

            - ``minmax`` rescales linearly between vmin and vmax and saturates
              at the edges;
            - ``center`` uses a range symmetric around zero, of half-width
              ``max(|vmin|, |vmax|)``. It ignores the width ``vmax - vmin``,
              so with vmin equal to vmax the result is not 0.5 unless the
              magnitude is zero too: this is intended;
            - ``exp`` applies a sigmoid centered on the mean of the two bounds.

        With a zero-width range it returns 0.5.

    Raises:
        ValueError: if ``cst.NORM_TYPE`` is not one of the three values above.

    Note: :func:`_to01_val` does the same computation but is more tolerant: it
    accepts ``None`` bounds (returning ``NaN``) and falls back to minmax for an
    unknown ``NORM_TYPE`` instead of raising. The two are kept separate because
    unifying the error branch would change the behavior of their callers.
    """
    if not _valid(v):
        return np.nan

    match cst.NORM_TYPE:
        case "minmax":
            if abs(vmax - vmin) < 1e-12:
                return 0.5
            return float(np.clip((float(v) - vmin) / (vmax - vmin), 0.0, 1.0))
        case "center":
            bound = max(abs(vmin), abs(vmax))
            if bound < 1e-12:
                return 0.5
            return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
        case "exp":
            average = (vmax + vmin) / 2.0
            range_ = vmax - vmin
            scaled = 1.0 / (1 + np.exp(-5.0 * (float(v) - average) / range_))
            return float(scaled)
        case _:
            raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")


def _canonical_name(prefix, first, second, suffix=""):
    """Move the channel to the last position, if it is not there already.

    Args:
        prefix: ``"band."``, ``"ratio."`` or ``""``.
        first: first field after the prefix.
        second: second field after the prefix.
        suffix: trailing statistic, with the leading dot, or an empty string.

    Returns:
        str: the canonical name. If ``first`` is a channel the two fields are
        swapped; otherwise they are kept as they are, because the name is
        already canonical and touching it would break it.
    """
    if first in CHANNELS_AND_CLUSTERS:
        return f"{prefix}{second}.{first}{suffix}"
    return f"{prefix}{first}.{second}{suffix}"


def _remap_output_column_name(col_name):
    """Bring the name of a data column into the canonical form.

    Handles the names produced by ``json_normalize`` on the in-memory
    structures. The recognized forms, with one example each:

    ===============================  ======================
    input                            output
    ===============================  ======================
    ``bandpower.T7.theta``           ``band.theta.T7``
    ``ratios.tli.avg``               ``ratio.tli.avg``
    ``bp.T7.theta``                  ``band.theta.T7``
    ``band.T7.theta``                ``band.theta.T7``
    ``ratio.avg.tli``                ``ratio.tli.avg``
    ``variations.bp.T7.theta``       ``band.theta.T7``
    ``variations.band.T7.theta``     ``band.theta.T7``
    ``variations.ratio.avg.tli``     ``ratio.tli.avg``
    ===============================  ======================

    A name that no rule recognizes is returned unchanged, and so is a value
    that is not a string.
    """
    if not isinstance(col_name, str):
        return col_name

    # bandpower.T7.theta -> band.theta.T7
    m = re.match(r"^bandpower\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # ratios.tli.avg -> ratio.tli.avg
    m = re.match(r"^ratios\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # bp.T7.theta -> band.theta.T7
    m = re.match(r"^bp\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # band.T7.theta -> band.theta.T7   (band.theta.T7 is left unchanged)
    m = re.match(r"^band\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # ratio.avg.tli -> ratio.tli.avg   (ratio.tli.avg is left unchanged)
    m = re.match(r"^ratio\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # variations.bp.T7.theta -> band.theta.T7
    m = re.match(r"^variations\.(?:bp|band)\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # variations.ratio.avg.tli -> ratio.tli.avg
    m = re.match(r"^variations\.ratio\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # Baseline reference, five fields including the cognitive dimension:
    #   bp.load.theta.T7.baseline_norm -> band.theta.T7.load.baseline_norm
    #   ratio.load.tli.avg.baseline    -> ratio.tli.avg.load.baseline
    # The dimension moves after the channel, so the first three fields stay in
    # canonical form. Safety net: `normalize_baseline_reference` already
    # produces the right order, but a producer using the old order would be
    # fixed at export time.
    m = re.match(r"^(bp|band|ratio)\.([^.]+)\.([^.]+)\.([^.]+)\.(baseline|baseline_norm)$",
                 col_name)
    if m:
        testa, dim, metric, channel, suff = m.groups()
        prefix = "ratio." if testa == "ratio" else "band."
        if channel in CHANNELS_AND_CLUSTERS and dim not in CHANNELS_AND_CLUSTERS:
            return f"{prefix}{metric}.{channel}.{dim}.{suff}"
        return col_name

    return col_name


def _remap_stats_column_name(col_name, raw_prefix=""):
    """Bring the name of a statistics column into the canonical form.

    Like :func:`_remap_output_column_name`, but for names ending with one of
    the statistics in :data:`STAT_SUFFIXES`:

    =========================  ============  ===========================
    input                      prefix        output
    =========================  ============  ===========================
    ``bp.T7.theta.min_val``    (any)         ``band.theta.T7.min_val``
    ``band.T7.theta.iqr``      (any)         ``band.theta.T7.iqr``
    ``ratio.avg.tli.max_val``  (any)         ``ratio.tli.avg.max_val``
    ``T7.theta.median``        ``"band."``   ``band.theta.T7.median``
    ``avg.tli.mad_scaled``     ``"ratio."``  ``ratio.tli.avg.mad_scaled``
    ``T7.theta.median``        ``""``        ``theta.T7.median``
    =========================  ============  ===========================

    Args:
        col_name: name of the column.
        raw_prefix: prefix to add to the names that have none, ``"band."`` or
            ``"ratio."``. Needed for the raw statistics files, where
            ``json_normalize`` produces ``T7.theta.median``: the name alone
            does not say whether ``theta`` is a band or an index, so the
            information comes from :func:`save_data_to_file`, which knows the
            subfolder it is writing to. Empty means: add nothing.
    """
    if not isinstance(col_name, str):
        return col_name

    # bp.T7.theta.median -> band.theta.T7.median
    m = re.match(rf"^bp\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2), f".{m.group(3)}")

    # band.T7.theta.median -> band.theta.T7.median
    m = re.match(rf"^band\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2), f".{m.group(3)}")

    # ratio.avg.tli.median -> ratio.tli.avg.median
    m = re.match(rf"^ratio\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2), f".{m.group(3)}")

    # T7.theta.median -> band.theta.T7.median   (raw statistics)
    m = re.match(rf"^([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name(raw_prefix, m.group(1), m.group(2), f".{m.group(3)}")

    return col_name


def load_emotiv_pm(path):
    """
    Loads Emotiv Performance Metrics file (.pm.bp.csv).

    Args:
        path (str): File path to Emotiv CSV.

    Returns:
        list[dict]: List of records containing PM values and timestamps.
    """
    emotiv_rec = pandas.read_csv(path, header=1)
    pm_columns = [col for col in emotiv_rec.columns if "PM." in col or "Timestamp" in col]
    pms = emotiv_rec[pm_columns].to_dict(orient='records')
    return pms


def _interp_on_unix_timestamps(src_timestamp, src_values, dst_timestamp):
    """Linearly interpolate a time series onto new Unix timestamps.

    Non-finite source points are dropped and duplicate timestamps collapsed.
    Destination points more than 8 s outside the source range become ``NaN``;
    closer ones are clamped to the edge values.

    Returns:
        numpy.ndarray: interpolated values, same shape as ``dst_timestamp``.
    """
    src_t = np.asarray(src_timestamp, dtype=float)
    src_v = np.asarray(src_values, dtype=float)
    dst_t = np.asarray(dst_timestamp, dtype=float)

    valid = np.isfinite(src_t) & np.isfinite(src_v)
    if not np.any(valid):
        return np.full(dst_t.shape, np.nan, dtype=float)

    src_t = src_t[valid]
    src_v = src_v[valid]

    order = np.argsort(src_t)
    src_t = src_t[order]
    src_v = src_v[order]

    uniq_t, uniq_idx = np.unique(src_t, return_index=True)
    uniq_v = src_v[uniq_idx]

    if uniq_t.size == 1:
        out = np.full(dst_t.shape, np.nan, dtype=float)
        out[np.isfinite(dst_t)] = float(uniq_v[0])
        return out

    out = np.interp(dst_t, uniq_t, uniq_v)
    # Clamp small boundary discrepancies within 8s; set NaN only for far points
    far_out = (dst_t < uniq_t[0] - 8.0) | (dst_t > uniq_t[-1] + 8.0)
    out[far_out] = np.nan
    return out


def attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats=None, bl_info=None, valid_infos=None):
    """Attach the Emotiv PM indexes (stress, attention) to the metric epochs, in place.

    Each PM series is interpolated on the epoch timestamps (``raw``), smoothed
    like the EEG metrics (``smoothed``; per valid task interval if
    ``valid_infos`` is given) and min-max scaled over the valid tasks only
    (``scaled``). The result goes in ``epoch['pm'][name]``.

    Args:
        metric_pack: ``{metric_key: [epoch, ...]}``; only ``stress`` and
            ``att`` get PM values.
        pm_df_valid: output of ``DataManager.load_emotiv_context``.
        pm_baseline_stats: unused, kept for call-site compatibility.
        bl_info: unused, kept for call-site compatibility.
        valid_infos: list of valid task intervals (``tmin``/``tmax``).
    """
    from .std_metrics import StdMetrics

    pm_timestamp = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)

    # PM sources for MN8 (PM.CognitiveStress and PM.Attention).
    # By design, Emotiv's Scaled field (in [0, 1]) is used as the original .raw series.
    def _get_pm_col(name):
        col_scaled = f'PM.{name}.Scaled'
        if col_scaled in pm_df_valid.columns:
            return pd.to_numeric(pm_df_valid[col_scaled], errors='coerce').to_numpy(dtype=float)
        col_raw = f'PM.{name}.Raw'
        if col_raw in pm_df_valid.columns:
            return pd.to_numeric(pm_df_valid[col_raw], errors='coerce').to_numpy(dtype=float)
        return None

    pm_sources = {}
    stress_vals = _get_pm_col('CognitiveStress')
    if stress_vals is not None:
        pm_sources['stress'] = stress_vals

    att_vals = _get_pm_col('Attention')
    if att_vals is not None:
        pm_sources['attention'] = att_vals

    metric_to_pm = {
        'stress':  [pm for pm in ['stress'] if pm in pm_sources],
        'att':     [pm for pm in ['attention'] if pm in pm_sources],
    }

    smooth_enabled = getattr(cst, "SMOOTH_DATA", False)
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    for metric_key, pm_names in metric_to_pm.items():
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]
        if not any(np.isfinite(dst_timestamps)):
            dst_timestamps = [float(epoch.get('start_timestamp_rel', np.nan)) for epoch in metric_data]

        for pm_name in pm_names:
            raw_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name], dst_timestamps)

            # 1. Smoothing consistent with the EEG settings
            if smooth_enabled and any(np.isfinite(raw_interp)):
                if valid_infos:
                    raw_series_smoothed = pd.Series(raw_interp).copy()
                    for info in valid_infos:
                        seg_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [info])]
                        if not seg_indices:
                            continue
                        i_start = seg_indices[0]
                        i_end = seg_indices[-1]
                        pad_start = max(0, i_start - half_win)
                        pad_end = min(len(raw_interp), i_end + 1 + half_win)
                        ctx_vals = raw_interp[pad_start:pad_end]
                        if any(np.isfinite(ctx_vals)):
                            s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                            offset = i_start - pad_start
                            for k, idx in enumerate(seg_indices):
                                val_s = s_series.iloc[offset + k]
                                raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
                    smoothed_series = raw_series_smoothed.to_numpy(dtype=float)
                else:
                    smoothed_series = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
            else:
                smoothed_series = raw_interp.copy()

            # 2. Scaling over the pool of the valid tasks only
            if valid_infos:
                valid_mask = np.array([is_epoch_in_valid_infos(e, valid_infos) for e in metric_data], dtype=bool)
                pool_vals = smoothed_series[valid_mask]
            else:
                pool_vals = smoothed_series
            pool_finite = pool_vals[np.isfinite(pool_vals)]

            if len(pool_finite) > 0:
                p_min = float(np.min(pool_finite))
                p_max = float(np.max(pool_finite))
            else:
                p_min, p_max = 0.0, 1.0

            scaled_series = np.array([_to01_val(v, p_min, p_max) for v in smoothed_series], dtype=float)

            # 3. Store the three levels (.raw, .smoothed, .scaled)
            for i, epoch in enumerate(metric_data):
                epoch_pm = epoch.setdefault('pm', {})
                epoch_pm[pm_name] = {
                    'raw': float(raw_interp[i]) if np.isfinite(raw_interp[i]) else np.nan,
                    'smoothed': float(smoothed_series[i]) if np.isfinite(smoothed_series[i]) else np.nan,
                    'scaled': float(scaled_series[i]) if np.isfinite(scaled_series[i]) else np.nan,
                }


def attach_tsc_to_metrics(metric_pack, tsc_sources, valid_infos=None):
    """Attach the TSception predictions (STEW for cognitive load, MSD for stress), in place.

    Same three levels as :func:`attach_pm_to_metrics` (``raw``, ``smoothed``,
    ``scaled``), stored in ``epoch['tsc'][dataset]``.

    Args:
        metric_pack: ``{metric_key: [epoch, ...]}``.
        tsc_sources: ``{'stew'|'msd': {'timestamp': [...], 'probs': [...]}}``.
        valid_infos: list of valid task intervals (``tmin``/``tmax``).
    """
    from .std_metrics import StdMetrics

    smooth_enabled = getattr(cst, "SMOOTH_DATA", False)
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    metric_mapping = {
        'stew': 'cl',
        'msd': 'stress',
    }

    for ds_key, metric_key in metric_mapping.items():
        if ds_key not in tsc_sources:
            continue
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        src_data = tsc_sources[ds_key]
        src_ts = src_data.get('timestamp')
        src_probs = src_data.get('probs')
        if src_ts is None or src_probs is None or len(src_ts) == 0:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]
        if not any(np.isfinite(dst_timestamps)):
            dst_timestamps = [float(epoch.get('start_timestamp_rel', np.nan)) for epoch in metric_data]

        raw_interp = _interp_on_unix_timestamps(src_ts, src_probs, dst_timestamps)

        # 1. Smoothing
        if smooth_enabled and any(np.isfinite(raw_interp)):
            if valid_infos:
                raw_series_smoothed = pd.Series(raw_interp).copy()
                for info in valid_infos:
                    seg_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [info])]
                    if not seg_indices:
                        continue
                    i_start = seg_indices[0]
                    i_end = seg_indices[-1]
                    pad_start = max(0, i_start - half_win)
                    pad_end = min(len(raw_interp), i_end + 1 + half_win)
                    ctx_vals = raw_interp[pad_start:pad_end]
                    if any(np.isfinite(ctx_vals)):
                        s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                        offset = i_start - pad_start
                        for k, idx in enumerate(seg_indices):
                            val_s = s_series.iloc[offset + k]
                            raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
                smoothed_series = raw_series_smoothed.to_numpy(dtype=float)
            else:
                smoothed_series = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
        else:
            smoothed_series = raw_interp.copy()

        # 2. Scaling over the valid_infos pool
        if valid_infos:
            valid_mask = np.array([is_epoch_in_valid_infos(e, valid_infos) for e in metric_data], dtype=bool)
            pool_vals = smoothed_series[valid_mask]
        else:
            pool_vals = smoothed_series
        pool_finite = pool_vals[np.isfinite(pool_vals)]

        if len(pool_finite) > 0:
            p_min = float(np.min(pool_finite))
            p_max = float(np.max(pool_finite))
        else:
            p_min, p_max = 0.0, 1.0

        scaled_series = np.array([_to01_val(v, p_min, p_max) for v in smoothed_series], dtype=float)

        # 3. Store in epoch['tsc'][ds_key]
        for i, epoch in enumerate(metric_data):
            epoch_tsc = epoch.setdefault('tsc', {})
            epoch_tsc[ds_key] = {
                'raw': float(raw_interp[i]) if np.isfinite(raw_interp[i]) else np.nan,
                'smoothed': float(smoothed_series[i]) if np.isfinite(smoothed_series[i]) else np.nan,
                'scaled': float(scaled_series[i]) if np.isfinite(scaled_series[i]) else np.nan,
            }


def _filter_metric_extra_fields(data, keep_fields, key='pm'):
    """Copy of ``data`` where ``epoch[key][name]`` keeps only ``keep_fields``.

    Entries left empty are removed, and so is ``epoch[key]`` itself.
    """
    filtered = []
    for epoch in data:
        row = {**epoch}
        pack = row.get(key)
        if isinstance(pack, dict):
            out_pack = {}
            for item_name, item_vals in pack.items():
                if not isinstance(item_vals, dict):
                    continue
                out_vals = {}
                for f in keep_fields:
                    if f in item_vals:
                        out_vals[f] = item_vals[f]
                if out_vals:
                    out_pack[item_name] = out_vals
            if out_pack:
                row[key] = out_pack
            else:
                row.pop(key, None)
        filtered.append(row)
    return filtered


def filter_metric_pm_fields_for_raw(data):
    """Keep only the ``raw`` PM values, for the raw (non-normalized) exports."""
    return _filter_metric_extra_fields(data, keep_fields=('raw',), key='pm')


def filter_metric_pm_fields_for_norm(data):
    """Keep only the ``smoothed`` and ``scaled`` PM values, for the normalized exports."""
    return _filter_metric_extra_fields(data, keep_fields=('smoothed', 'scaled'), key='pm')


def save_data_to_file(save_path, subfolder, var_name, data, ext='csv'):
    """
    Saves structured data (JSON or CSV) inside the target analysis directory.

    Args:
        save_path (str): Subject base directory (e.g. RESULTS/Sub49_...).
        subfolder (str): Relative subfolder (e.g. 'stroop/bp').
        var_name (str): Filename without extension.
        data (dict | list | pd.DataFrame): Data payload.
        ext (str): File extension ('csv' or 'json'). Default is 'csv'.
    """
    # Use save_path directly for path resolution
    if "FULL_RECORD" in save_path:
        parts = subfolder.split('/')
        if len(parts) > 1 and parts[0] == "full_record":
            subfolder = '/'.join(parts[1:])
        path = os.path.join(save_path, subfolder)
    elif subfolder == "baseline_reference":
        path = os.path.join(save_path, subfolder)
    else:
        path = os.path.join(save_path, 'ANALYSIS_RES', subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        df_export = pd.json_normalize(data)
        # First rename the data names, then the statistics, and the latter
        # only on the columns that really end with a statistic (the suffixes
        # come from STAT_SUFFIXES, so every statistic gets the same treatment).
        stat_suffix_dots = tuple(f".{s}" for s in STAT_SUFFIXES)

        # The raw statistics files have columns such as 'T7.theta.median':
        # the name alone does not say whether 'theta' is a band or an index.
        # The subfolder does, so the prefix comes from here.
        raw_prefix = {"bp": "band.", "ratio": "ratio."}.get(
            subfolder.rstrip('/').split('/')[-1], "")

        remapped_cols = []
        for col_name in df_export.columns:
            new_col_name = _remap_output_column_name(col_name)
            if col_name.endswith(stat_suffix_dots):
                new_col_name = _remap_stats_column_name(new_col_name, raw_prefix)
            remapped_cols.append(new_col_name)
        df_export.columns = remapped_cols

        # Strip PM metadata from final exported CSVs
        cols_to_drop = {
            c for c in df_export.columns
            if c in {'csv_counter', 'csv_timestamp'}
        }
        if cols_to_drop:
            df_export = df_export.drop(columns=list(cols_to_drop), errors='ignore')

        import numpy as np
        float_cols = df_export.select_dtypes(include=['float', 'float32', 'float64']).columns
        df_export[float_cols] = df_export[float_cols].round(3)

        for col in ['start_timestamp', 'start_timestamp_rel', 'tmin', 'tmax']:
            if col in df_export.columns:
                df_export[col] = df_export[col].map(
                    lambda x: '' if (x is None or not np.isfinite(x)) else f"{float(x):.3f}"
                )

        df_export.to_csv(full_path, index=False, float_format='%.3f')


def save_task_results(save_path, name_task,
                      t_bp, t_bp_stats,
                      t_ratio, t_ratio_stats,
                      t_vars, t_vars_s,
                      t_metrics):
    """
    Exports single-task results (bandpowers, ratios, variations) to disk.

    Args:
        save_path (str): Subject base directory.
        name_task (str): Task identifier slug.
        t_bp (list): Bandpower records.
        t_bp_stats (dict): Bandpower summary statistics.
        t_ratio (list): Cognitive ratio records.
        t_ratio_stats (dict): Ratio summary statistics.
        t_vars (list): Baseline-relative variation records.
        t_vars_s (dict): Variation summary statistics.
        t_metrics (dict): Cognitive metric outputs from StdMetrics.
    """
    # --- Bandpower ---
    for var_name, data in [
        (f"{name_task}_bp", t_bp),
        (f"{name_task}_bp_stats", t_bp_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/bp", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/bp", var_name, data, "csv")

    # --- Ratio ---
    for var_name, data in [
        (f"{name_task}_ratio", t_ratio),
        (f"{name_task}_ratio_stats", t_ratio_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "csv")

    # --- Variations ---
    for var_name, data in [
        (f"{name_task}_variations", t_vars),
        (f"{name_task}_variations_stats", t_vars_s),
    ]:
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "csv")


def global_winsorization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        valid_infos: list | None = None,
) -> dict:
    """Global winsorization of the variations of all the metrics, in place.

    Percentile limits are computed on a global pool per band/ratio (and
    channel, unless ``cst.POOL_CHANNELS_BY_BAND``), with the same pooling logic
    as the normalization. Baseline tasks enter the pool only if
    ``cst.INCLUDE_BASELINE``. Skipped when winsorization is disabled, when log
    powers are used, or when it is already applied to the raw bands
    (``cst.WINSOR_ON_BANDS``).

    Args:
        all_task_metrics: ``{task_name: {metric_key: [epoch, ...]}}``.
        bands_by_metric: ``{metric_key: [band, ...]}``.
        ratios_by_metric: ``{metric_key: [ratio, ...]}``.
        valid_infos: if given, only epochs inside these intervals feed the pool.

    Returns:
        dict: ``all_task_metrics`` itself.
    """
    if not getattr(cst, "WINSORIZE", False) or cst.GET_LOG_POWER or getattr(cst, "WINSOR_ON_BANDS", True):
        return all_task_metrics

    from collections import defaultdict
    pool = defaultdict(list)

    def _get_pool_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _is_baseline_name(name):
        name = re.sub(r"^\d+_", "", str(name))
        return name == "baseline" or name.startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = "baseline_closed"

    # 1. Collect the values in the global pool
    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline:
                continue
            if re.sub(r"^\d+_", "", str(task_name)) not in {"baseline", chosen_baseline}:
                continue
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                if valid_infos is not None and not is_epoch_in_valid_infos(epoch, valid_infos):
                    continue
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        if _valid(bp.get(ch)):
                            pool[_get_pool_key(metric_key, "bp", band, ch)].append(bp[ch])
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        if _valid(rt.get(ch)):
                            pool[_get_pool_key(metric_key, "ratio", ratio, ch)].append(rt[ch])



    # 2. Percentile limits
    lq, uq = cst.WINSOR_LOWER_Q * 100, cst.WINSOR_UPPER_Q * 100
    limits = {k: np.percentile(v, [lq, uq]) for k, v in pool.items() if v}

    # 3. Clip to the percentile limits
    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        lim = limits.get(_get_pool_key(metric_key, "bp", band, ch))
                        if lim is not None and _valid(bp.get(ch)):
                            bp[ch] = float(np.clip(bp[ch], lim[0], lim[1]))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        lim = limits.get(_get_pool_key(metric_key, "ratio", ratio, ch))
                        if lim is not None and _valid(rt.get(ch)):
                            rt[ch] = float(np.clip(rt[ch], lim[0], lim[1]))



    return all_task_metrics


def smooth_raw_features(bp_list=None, ratio_list=None, valid_infos=None):
    """Temporal smoothing of the raw band powers and ratios, per valid segment.

    Each valid task interval is smoothed on its own, padded with the adjacent
    continuous samples (half a filter window on each side) so that the values
    at the task boundaries are not distorted. The ``avg`` channel is then
    recomputed from T7/T8. Does nothing unless ``cst.SMOOTH_DATA``.

    Args:
        bp_list: per-epoch band powers, modified in place.
        ratio_list: per-epoch ratios, modified in place.
        valid_infos: valid task intervals; if None the whole series is smoothed.

    Returns:
        tuple: ``(bp_list, ratio_list)``.
    """
    if not getattr(cst, "SMOOTH_DATA", True):
        return bp_list, ratio_list

    from .std_metrics import StdMetrics
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    def _smooth_series(epoch_list, extract_fn, assign_fn):
        if valid_infos:
            for info in valid_infos:
                seg_indices = [i for i, e in enumerate(epoch_list) if is_epoch_in_valid_infos(e, [info])]
                if not seg_indices:
                    continue
                i_start, i_end = seg_indices[0], seg_indices[-1]
                pad_start = max(0, i_start - half_win)
                pad_end = min(len(epoch_list), i_end + 1 + half_win)
                ctx_vals = [extract_fn(epoch_list[i]) for i in range(pad_start, pad_end)]
                if any(v is not None and not np.isnan(v) for v in ctx_vals):
                    s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                    offset = i_start - pad_start
                    for k, idx in enumerate(seg_indices):
                        val_s = s_series.iloc[offset + k]
                        assign_fn(epoch_list[idx], float(val_s) if pd.notna(val_s) else np.nan)
        else:
            vals = [extract_fn(e) for e in epoch_list]
            if any(v is not None and not np.isnan(v) for v in vals):
                s_series = StdMetrics._smooth_data(pd.Series(vals))
                for i in range(len(epoch_list)):
                    val_s = s_series.iloc[i]
                    assign_fn(epoch_list[i], float(val_s) if pd.notna(val_s) else np.nan)

    # 1. Bandpower
    if bp_list:
        chans = [ch for ch in bp_list[0]['bandpower'].keys() if ch != 'avg']
        if chans:
            bands = list(bp_list[0]['bandpower'][chans[0]].keys())
            for ch in chans:
                for band in bands:
                    _smooth_series(
                        bp_list,
                        lambda e, c=ch, b=band: e['bandpower'].get(c, {}).get(b, np.nan),
                        lambda e, v, c=ch, b=band: e['bandpower'][c].update({b: v})
                    )
            # Recompute 'avg' for MN8 (T7, T8)
            for epoch in bp_list:
                bp_all = epoch.get('bandpower', {})
                if 'T7' in bp_all and 'T8' in bp_all:
                    for band in bands:
                        if band in bp_all['T7'] and band in bp_all['T8']:
                            v7, v8 = bp_all['T7'][band], bp_all['T8'][band]
                            if v7 is not None and not np.isnan(v7) and v8 is not None and not np.isnan(v8):
                                bp_all.setdefault('avg', {})[band] = round((v7 + v8) / 2.0, 6)

    # 2. Ratio
    if ratio_list:
        ratios_keys = list(ratio_list[0]['ratios'].keys())
        for r in ratios_keys:
            for ch in ratio_list[0]['ratios'][r].keys():
                _smooth_series(
                    ratio_list,
                    lambda e, r_key=r, c=ch: e['ratios'].get(r_key, {}).get(c, np.nan),
                    lambda e, v, r_key=r, c=ch: e['ratios'][r_key].update({c: v})
                )

    return bp_list, ratio_list


def apply_global_processing_pipeline(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        valid_infos: list | None = None,
        skip_winsorize: bool = False,
):
    """
    Executes global processing pipeline:
    1. Winsorization
    2. Global Normalization

    Smoothing is not done here: the metrics arrive already smoothed once, by
    ``StdMetrics.calculate_raw_metrics`` (FULL_RECORD) or by
    ``smooth_raw_features`` on the raw bands (TASK_RECORD).
    """

    # 1. Winsorization
    if getattr(cst, "WINSORIZE", False) and not skip_winsorize:
        all_task_metrics = global_winsorization(
            all_task_metrics=all_task_metrics,
            bands_by_metric=bands_by_metric,
            ratios_by_metric=ratios_by_metric,
            valid_infos=valid_infos,
        )

    # 2. Normalization
    all_task_metrics, global_ranges = global_normalization(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
        valid_infos=valid_infos,
    )

    return all_task_metrics, global_ranges


def global_normalization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        valid_infos: list | None = None,
) -> tuple[dict, dict]:
    """Global [0, 1] normalization of the metric variations, in place.

    The min/max range of every band/ratio (and channel, unless
    ``cst.POOL_CHANNELS_BY_BAND``) is computed over all the tasks (plus the
    baseline if ``cst.INCLUDE_BASELINE``), or over all EEG values together if
    ``cst.NORM_RANGE == "all"``. Each value then gets a ``<channel>_norm``
    sibling computed with :func:`_to01`; channels without their own range use
    the range of ``avg``.

    Args:
        all_task_metrics: ``{task_name: {metric_key: [epoch, ...]}}``.
        bands_by_metric: ``{metric_key: [band, ...]}``.
        ratios_by_metric: ``{metric_key: [ratio, ...]}``.
        baseline_metrics: baseline metric pack, pooled if
            ``cst.INCLUDE_BASELINE``.
        valid_infos: if given, only epochs inside these intervals feed the pool.

    Returns:
        tuple: ``(all_task_metrics, global_range)`` where ``global_range`` maps
        each pool key to its ``(min, max)``.
    """
    from collections import defaultdict

    def _is_baseline_name(name):
        name = re.sub(r"^\d+_", "", str(name))
        return name == "baseline" or name.startswith("baseline_")

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _push_values(container, metric_pack):
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            for epoch in metric_data:
                if valid_infos is not None and not is_epoch_in_valid_infos(epoch, valid_infos):
                    continue
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        k = _get_range_key(metric_key, "bp", band, ch)
                        v = bp.get(ch)
                        if _valid(v): container[k].append(float(v))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        k = _get_range_key(metric_key, "ratio", ratio, ch)
                        v = rt.get(ch)
                        if _valid(v): container[k].append(float(v))



    # 1) Global pool
    global_vals = defaultdict(list)
    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = "baseline_closed"

    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline:
                continue
            if re.sub(r"^\d+_", "", str(task_name)) not in {"baseline", chosen_baseline}:
                continue
        _push_values(global_vals, t_metrics)

    if include_baseline and baseline_metrics:
        _push_values(global_vals, baseline_metrics)

    # # Make sure 0.0 (the baseline) is in the pool so that it maps correctly
    # for k in global_vals:
    #     global_vals[k].append(0.0)

    # 2) Global ranges
    global_range = {}
    if getattr(cst, "NORM_RANGE", None) == "all":
        eeg_vals = []
        for k, vals in global_vals.items():
            if k[0] not in ("pm", "pm_scaled") and vals:
                eeg_vals.extend(vals)
        if eeg_vals:
            arr = np.asarray(eeg_vals, dtype=float)
            eeg_rng = (float(arr.min()), float(arr.max()))
        else:
            eeg_rng = None

        for k, vals in global_vals.items():
            if vals:
                if k[0] not in ("pm", "pm_scaled"):
                    if eeg_rng is not None:
                        global_range[k] = eeg_rng
                else:
                    arr = np.asarray(vals, dtype=float)
                    global_range[k] = (float(arr.min()), float(arr.max()))
    else:
        for k, vals in global_vals.items():
            if vals:
                arr = np.asarray(vals, dtype=float)
                global_range[k] = (float(arr.min()), float(arr.max()))

    # 3) Apply the normalization
    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    rng_avg = global_range.get(_get_range_key(metric_key, "bp", band, "avg"))
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        rng = global_range.get(_get_range_key(metric_key, "bp", band, ch))
                        if rng is None:
                            rng = rng_avg
                        bp[f"{ch}_norm"] = _to01(bp.get(ch), *rng) if rng else np.nan
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    rng_avg = global_range.get(_get_range_key(metric_key, "ratio", ratio, "avg"))
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        rng = global_range.get(_get_range_key(metric_key, "ratio", ratio, ch))
                        if rng is None:
                            rng = rng_avg
                        rt[f"{ch}_norm"] = _to01(rt.get(ch), *rng) if rng else np.nan



    return all_task_metrics, global_range


def normalize_baseline_reference(
        baseline_bp_stats: dict,
        baseline_ratio_stats: dict,
        baseline_pm_stats: dict,
        global_ranges: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
) -> dict:
    """Build the baseline reference in the same [0, 1] space as the metrics.

    The ``baseline`` field holds the original raw value (before the
    variation), while ``baseline_norm`` is where a zero variation (i.e. the
    baseline itself) falls in the global [0, 1] range.

    Args:
        baseline_bp_stats: ``{channel: {band: stats}}`` of the baseline.
        baseline_ratio_stats: ``{channel: {ratio: stats}}`` of the baseline.
        baseline_pm_stats: ``{pm_name: stats}``, optional.
        global_ranges: second output of :func:`global_normalization`.
        bands_by_metric: ``{metric_key: [band, ...]}``.
        ratios_by_metric: ``{metric_key: [ratio, ...]}``.

    Returns:
        dict: ``{"norm_type", "band", "ratio", "pm"}``, nested as
        ``band[band][channel][metric_key] = {"baseline", "baseline_norm"}``.
    """
    global_range_eeg = global_ranges.get("eeg", {})  # Note: updated keys below
    if not global_range_eeg:  # fallback to the whole dict if structure is flat
        global_range_eeg = global_ranges

    bl_center_key = getattr(cst, 'BASELINE_CENTER_STAT', 'median')

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    # The nesting of the dict decides the column names, because json_normalize
    # builds them by joining the keys with a dot. The order is therefore the
    # canonical one: prefix, metric, channel, and only then the cognitive
    # dimension.
    #
    #   out["band"]["theta"]["T7"]["load"]["baseline_norm"]
    #     -> band.theta.T7.load.baseline_norm
    #
    # The dimension (load, att, stress) cannot be omitted: the same band appears
    # under several dimensions with different normalization ranges, so
    # 'band.alpha.T7' alone would be ambiguous between load and stress.
    out = {
        "norm_type": cst.NORM_TYPE,
        "band": {},
        "ratio": {},
        "pm": {}
    }

    # 1. Bandpower
    for metric_key, bands in bands_by_metric.items():
        for band in bands:
            out["band"].setdefault(band, {})
            rng_avg = global_range_eeg.get(_get_range_key(metric_key, "bp", band, "avg"))
            all_bp_chans = list(baseline_bp_stats.keys())
            for ch in all_bp_chans:
                rng_key = _get_range_key(metric_key, "bp", band, ch)
                rng = global_range_eeg.get(rng_key)
                if rng is None:
                    rng = rng_avg

                stats = baseline_bp_stats.get(ch, {}).get(band)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["band"][band].setdefault(ch, {})[metric_key] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 2. Ratios
    for metric_key, ratios in ratios_by_metric.items():
        for ratio in ratios:
            out["ratio"].setdefault(ratio, {})
            rng_avg = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, "avg"))
            all_ratio_chans = list(baseline_ratio_stats.keys())
            for ch in all_ratio_chans:
                rng = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, ch))
                if rng is None:
                    rng = rng_avg

                stats = baseline_ratio_stats.get(ch, {}).get(ratio)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["ratio"][ratio].setdefault(ch, {})[metric_key] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 3. PM (if baseline statistics are given)
    if baseline_pm_stats:
        for pm_name in baseline_pm_stats.keys():
            rng = global_range_eeg.get(("pm", pm_name))
            stats = baseline_pm_stats.get(pm_name)
            raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0
            baseline_norm = _to01(0.0, *rng) if rng else np.nan
            out["pm"][pm_name] = {
                "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                "baseline_norm": baseline_norm,
            }

    return out





def save_processed_global(save_path, name_task, t_metrics):
    """Export the processed (non-normalized) metrics of a task as JSON and CSV.

    The ``*_norm`` values are left out. For ``full_record`` only the ``raw``
    PM/TSception values are kept; for the tasks of TASK_RECORD ``raw``,
    ``smoothed`` and ``scaled`` are kept.

    Args:
        save_path: subject output folder.
        name_task: task name, or ``"full_record"``.
        t_metrics: ``{metric_key: [epoch, ...]}``.
    """
    target_extra_fields = ('raw',) if name_task == "full_record" else ('raw', 'smoothed', 'scaled')

    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx = mcfg["idx"]
        fname = mcfg["fname"]
        folder = f"{name_task}/{idx}_{fname}"
        data = t_metrics.get(metric_key, [])
        if not data:
            continue

        filtered_data = []
        for epoch in data:
            var = epoch.get("variations", {})
            out_var = {"bp": {}, "ratio": {}}

            for band, channels in var.get("bp", {}).items():
                row = {}
                for ch, val in channels.items():
                    if not str(ch).endswith('_norm'):
                        row[ch] = val
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch, val in channels.items():
                    if not str(ch).endswith('_norm'):
                        row[ch] = val
                if row:
                    out_var["ratio"][ratio] = row

            row = {**epoch, "variations": out_var}

            # Filter the PM and TSC fields
            for extra_key in ('pm', 'tsc'):
                pack = epoch.get(extra_key)
                if isinstance(pack, dict):
                    out_pack = {}
                    for item_name, item_vals in pack.items():
                        if not isinstance(item_vals, dict):
                            continue
                        entry = {}
                        for f in target_extra_fields:
                            if f in item_vals:
                                entry[f] = item_vals[f]
                        if entry:
                            out_pack[item_name] = entry
                    if out_pack:
                        row[extra_key] = out_pack
                    else:
                        row.pop(extra_key, None)

            filtered_data.append(row)

        vname = f"{idx}_{name_task}_{fname}"
        if name_task == "full_record":
            subject_token = "full_record"
            components = os.path.normpath(save_path).split(os.sep)
            for comp in reversed(components):
                if comp.startswith("Sub"):
                    subject_token = comp.split('_')[0].lower()
                    break
            vname = f"{idx}_{subject_token}_{fname}"
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


def save_norm_global(save_path, name_task, t_metrics):
    """Export the globally normalized metrics (``*_norm``) of a task as JSON and CSV.

    Only the ``*_norm`` values are kept (renamed to the plain channel name),
    together with the ``smoothed`` and ``scaled`` PM/TSception values.
    Arguments as in :func:`save_processed_global`.
    """
    target_extra_fields = ('smoothed', 'scaled')

    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx = mcfg["idx"]
        fname = mcfg["fname"]
        folder = f"{name_task}/{idx}_{fname}"
        data = t_metrics.get(metric_key, [])

        if not data:
            continue

        filtered_data = []
        for epoch in data:
            var = epoch.get("variations", {})
            out_var = {"bp": {}, "ratio": {}}

            for band, channels in var.get("bp", {}).items():
                row = {}
                for ch_key, val in channels.items():
                    if str(ch_key).endswith('_norm'):
                        ch_name = str(ch_key)[:-5]
                        row[ch_name] = val
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch_key, val in channels.items():
                    if str(ch_key).endswith('_norm'):
                        ch_name = str(ch_key)[:-5]
                        row[ch_name] = val
                if row:
                    out_var["ratio"][ratio] = row

            row = {**epoch, "variations": out_var}

            # Filter the PM and TSC fields for the normalized file
            for extra_key in ('pm', 'tsc'):
                pack = epoch.get(extra_key)
                if isinstance(pack, dict):
                    out_pack = {}
                    for item_name, item_vals in pack.items():
                        if not isinstance(item_vals, dict):
                            continue
                        entry = {}
                        for f in target_extra_fields:
                            if f in item_vals:
                                entry[f] = item_vals[f]
                        if entry:
                            out_pack[item_name] = entry
                    if out_pack:
                        row[extra_key] = out_pack
                    else:
                        row.pop(extra_key, None)

            filtered_data.append(row)

        vname = f"{idx}_{name_task}_{fname}_norm"
        if name_task == "full_record":
            subject_token = "full_record"
            components = os.path.normpath(save_path).split(os.sep)
            for comp in reversed(components):
                if comp.startswith("Sub"):
                    subject_token = comp.split('_')[0].lower()
                    break
            vname = f"{idx}_{subject_token}_{fname}_norm"
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


def _match_task_inference_file(task_name: str, ds: str, inf_dir: str | Path) -> str | None:
    """Matches a task segment name to its corresponding neural inference CSV file."""
    if not inf_dir or not os.path.isdir(str(inf_dir)):
        return None
    candidates = list(Path(inf_dir).glob(f"*inference_results_{ds}_*.csv"))
    clean = re.sub(r"^\d+_", "", str(task_name)).lower()
    trial_m = re.search(r"(\d+)$", clean)
    trial_num = trial_m.group(1) if trial_m else None

    for c in candidates:
        c_clean = c.stem.lower()
        if "baseline" in clean and "baseline" in c_clean:
            return str(c)
        if "stroop" in clean and "stroop" in c_clean:
            return str(c)
        if "arithmetic" in clean and "arithmetic" in c_clean:
            return str(c)
        if "sart" in clean and "sart" in c_clean:
            return str(c)
        if "calibration" in clean and "calibration" in c_clean:
            if trial_num and trial_num in c_clean:
                return str(c)
            elif not trial_num:
                return str(c)
        if ("vise" in clean or "challenge" in clean) and ("vise" in c_clean or "challenge" in c_clean):
            if trial_num and trial_num in c_clean:
                return str(c)
            elif not trial_num:
                return str(c)
    clean_compact = re.sub(r"[^a-z0-9]", "", clean)
    for c in candidates:
        c_clean = re.sub(r"[^a-z0-9]", "", c.stem.lower())
        if clean_compact in c_clean:
            return str(c)
    return None


def _to01_val(v, p1, p2):
    """Tolerant variant of :func:`_to01`.

    Returns ``NaN`` when the value or a bound is missing or not finite, and
    falls back to min-max scaling for an unknown ``cst.NORM_TYPE``.
    """
    if not np.isfinite(v) or p1 is None or p2 is None or not np.isfinite(p1) or not np.isfinite(p2):
        return np.nan
    norm_type = getattr(cst, "NORM_TYPE", "minmax")
    if norm_type == "minmax":
        if abs(p2 - p1) < 1e-12:
            return 0.5
        return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0))
    elif norm_type == "center":
        bound = max(abs(p1), abs(p2))
        if bound < 1e-12:
            return 0.5
        return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
    elif norm_type == "exp":
        average = (p2 + p1) / 2.0
        rng_ = p2 - p1
        return float(1.0 / (1.0 + np.exp(-5.0 * (float(v) - average) / rng_))) if abs(rng_) > 1e-12 else 0.5
    else:
        return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0)) if abs(p2 - p1) >= 1e-12 else 0.5


def _sync_inference_series(df_inf, df_metric, smooth_enabled, valid_infos=None):
    """Interpolate the inference probabilities on the metric epochs, raw and smoothed.

    Uses Unix timestamps when both sides have them, relative timestamps
    otherwise. Smoothing follows the EEG settings, per valid task interval if
    ``valid_infos`` is given.

    Args:
        df_inf: inference results with ``timestamp``/``timestamp_rel`` and
            ``PROB_CLASS_1``.
        df_metric: metric table with ``start_timestamp``/``start_timestamp_rel``.
        smooth_enabled: whether to smooth.
        valid_infos: valid task intervals.

    Returns:
        tuple: ``(raw, smoothed)`` numpy arrays, or ``(None, None)`` if there
        is nothing to align.

    Raises:
        ValueError: if the inference step differs from the analysis step by
            more than 0.05 s (the inference must be re-run with the same
            ``STEP_SEC``).
    """
    if df_inf is None or df_inf.empty or df_metric is None or df_metric.empty:
        return None, None

    src_ts = pd.to_numeric(df_inf.get("timestamp"), errors="coerce").to_numpy(dtype=float) if "timestamp" in df_inf.columns else None
    src_ts_rel = pd.to_numeric(df_inf.get("timestamp_rel"), errors="coerce").to_numpy(dtype=float) if "timestamp_rel" in df_inf.columns else None
    prob_raw = pd.to_numeric(df_inf.get("PROB_CLASS_1"), errors="coerce").to_numpy(dtype=float)

    dst_ts = pd.to_numeric(df_metric.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_metric.columns else None
    dst_ts_rel = pd.to_numeric(df_metric.get("start_timestamp_rel"), errors="coerce").to_numpy(dtype=float) if "start_timestamp_rel" in df_metric.columns else None

    # Step verification: assert inference step == analysis step (no interpolation across different steps/frequencies)
    inf_time = src_ts if src_ts is not None and np.any(np.isfinite(src_ts)) else src_ts_rel
    dst_time = dst_ts if dst_ts is not None and np.any(np.isfinite(dst_ts)) else dst_ts_rel
    if inf_time is not None and dst_time is not None:
        inf_valid = inf_time[np.isfinite(inf_time)]
        dst_valid = dst_time[np.isfinite(dst_time)]
        if len(inf_valid) > 1 and len(dst_valid) > 1:
            inf_diffs = np.diff(np.sort(inf_valid))
            inf_diffs = inf_diffs[inf_diffs > 1e-4]
            dst_diffs = np.diff(np.sort(dst_valid))
            dst_diffs = dst_diffs[dst_diffs > 1e-4]
            inf_step = float(np.nanmedian(inf_diffs)) if len(inf_diffs) > 0 else np.nan
            analysis_step = float(np.nanmedian(dst_diffs)) if len(dst_diffs) > 0 else float(getattr(cst, "STEP_SEC", 0.5))
            if np.isfinite(inf_step) and np.isfinite(analysis_step):
                if abs(inf_step - analysis_step) > 0.05:
                    raise ValueError(
                        f"Time step mismatch: inference={inf_step:.3f}s, expected={analysis_step:.3f}s. "
                        f"Re-run the inference with STEP_SEC={analysis_step:.3f}s."
                    )

    if src_ts is not None and dst_ts is not None and np.any(np.isfinite(src_ts)) and np.any(np.isfinite(dst_ts)):
        raw_interp = _interp_on_unix_timestamps(src_ts, prob_raw, dst_ts)
    elif src_ts_rel is not None and dst_ts_rel is not None:
        raw_interp = _interp_on_unix_timestamps(src_ts_rel, prob_raw, dst_ts_rel)
    else:
        return None, None

    # Smoothing consistent with the EEG settings
    if smooth_enabled and np.any(np.isfinite(raw_interp)):
        half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2
        if valid_infos and "start_timestamp" in df_metric.columns:
            raw_series_smoothed = pd.Series(raw_interp).copy()
            for info in valid_infos:
                tmin_i, tmax_i = info.get("tmin"), info.get("tmax")
                if tmin_i is not None and tmax_i is not None:
                    seg_indices = [
                        i for i, ts_val in enumerate(dst_ts)
                        if np.isfinite(ts_val) and (tmin_i - 1e-5 <= ts_val <= tmax_i + 1e-5)
                    ]
                    if not seg_indices:
                        continue
                    i_start = seg_indices[0]
                    i_end = seg_indices[-1]
                    pad_start = max(0, i_start - half_win)
                    pad_end = min(len(raw_interp), i_end + 1 + half_win)
                    ctx_vals = raw_interp[pad_start:pad_end]
                    if any(np.isfinite(ctx_vals)):
                        s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                        offset = i_start - pad_start
                        for k, idx in enumerate(seg_indices):
                            val_s = s_series.iloc[offset + k]
                            raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
            smoothed_interp = raw_series_smoothed.to_numpy(dtype=float)
        else:
            smoothed_interp = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
    else:
        smoothed_interp = raw_interp.copy()

    return raw_interp, smoothed_interp


def _update_target_metric_files(metric_folder: Path, ds_key: str, raw, smoothed, scaled, is_full_record: bool):
    """Write the inference columns (``tsc.<ds>.raw/.smoothed/.scaled``) into a metric folder.

    Updates in place every CSV and JSON file of the folder, after dropping the
    obsolete alias columns. In FULL_RECORD the non-normalized files get only
    ``raw`` and the ``*_norm`` files get ``smoothed``/``scaled``; in
    TASK_RECORD the non-normalized files get all three. Columns are written
    only when their length matches the file.
    """
    if not metric_folder.is_dir():
        return

    # Always drop the old, obsolete column names
    alias_cols = [
        f"pm.{ds_key}.raw_var", f"{ds_key}.raw_var",
        f"pm.{ds_key}.scaled", f"{ds_key}.scaled",
        f"pm.{ds_key}.raw_norm", f"{ds_key}.raw_norm",
        f"tsc.{ds_key}.raw_var", f"tsc.{ds_key}.raw_norm",
    ]
    if is_full_record:
        non_norm_drops = alias_cols + [f"tsc.{ds_key}.smoothed", f"tsc.{ds_key}.scaled"]
    else:
        non_norm_drops = alias_cols

    # 1. Raw / Non-norm CSV & JSON
    raw_csvs = [f for f in metric_folder.glob("*.csv") if not f.name.endswith("_norm.csv")]
    raw_jsons = [f for f in metric_folder.glob("*.json") if not f.name.endswith("_norm.json")]

    for r_csv in raw_csvs:
        try:
            df = pd.read_csv(r_csv)
            df = df.drop(columns=[c for c in non_norm_drops if c in df.columns], errors="ignore")
            if raw is not None and len(df) == len(raw):
                df[f"tsc.{ds_key}.raw"] = raw
            if not is_full_record:
                if smoothed is not None and len(df) == len(smoothed):
                    df[f"tsc.{ds_key}.smoothed"] = smoothed
                if scaled is not None and len(df) == len(scaled):
                    df[f"tsc.{ds_key}.scaled"] = scaled
            float_cols = df.select_dtypes(include=['float', 'float32', 'float64']).columns
            df[float_cols] = df[float_cols].round(3)
            df.to_csv(r_csv, index=False, float_format='%.3f')
        except Exception as e:
            print(f"Error updating raw csv {r_csv}: {e}")

    for r_json in raw_jsons:
        try:
            with open(r_json, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                for idx, epoch in enumerate(data):
                    epoch_tsc = epoch.setdefault("tsc", {})
                    epoch_tsc.pop("raw_var", None)
                    epoch_tsc.pop("raw_norm", None)
                    val_r = float(raw[idx]) if (raw is not None and idx < len(raw) and np.isfinite(raw[idx])) else np.nan
                    epoch_tsc[ds_key] = {"raw": val_r}
                    if not is_full_record:
                        val_sm = float(smoothed[idx]) if (smoothed is not None and idx < len(smoothed) and np.isfinite(smoothed[idx])) else np.nan
                        val_sc = float(scaled[idx]) if (scaled is not None and idx < len(scaled) and np.isfinite(scaled[idx])) else np.nan
                        epoch_tsc[ds_key]["smoothed"] = val_sm
                        epoch_tsc[ds_key]["scaled"] = val_sc
                with open(r_json, "w") as f:
                    json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error updating raw json {r_json}: {e}")

    # 2. Norm CSV & JSON (only in FULL_RECORD)
    norm_csvs = [f for f in metric_folder.glob("*_norm.csv")]
    norm_jsons = [f for f in metric_folder.glob("*_norm.json")]

    for n_csv in norm_csvs:
        try:
            df_norm = pd.read_csv(n_csv)
            df_norm = df_norm.drop(columns=[c for c in alias_cols if c in df_norm.columns], errors="ignore")
            if smoothed is not None and len(df_norm) == len(smoothed):
                df_norm[f"tsc.{ds_key}.smoothed"] = smoothed
            if scaled is not None and len(df_norm) == len(scaled):
                df_norm[f"tsc.{ds_key}.scaled"] = scaled
            float_cols = df_norm.select_dtypes(include=['float', 'float32', 'float64']).columns
            df_norm[float_cols] = df_norm[float_cols].round(3)
            df_norm.to_csv(n_csv, index=False, float_format='%.3f')
        except Exception as e:
            print(f"Error updating norm csv {n_csv}: {e}")

    for n_json in norm_jsons:
        try:
            with open(n_json, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                for idx, epoch in enumerate(data):
                    epoch_tsc = epoch.setdefault("tsc", {})
                    epoch_tsc.pop("raw_var", None)
                    epoch_tsc.pop("raw_norm", None)
                    val_sm = float(smoothed[idx]) if (smoothed is not None and idx < len(smoothed) and np.isfinite(smoothed[idx])) else np.nan
                    val_sc = float(scaled[idx]) if (scaled is not None and idx < len(scaled) and np.isfinite(scaled[idx])) else np.nan
                    epoch_tsc[ds_key] = {"smoothed": val_sm, "scaled": val_sc}
                with open(n_json, "w") as f:
                    json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error updating norm json {n_json}: {e}")


def attach_inferences_to_results(record_results_dir: str | Path):
    """Merge the saved inference results into the metric files of a recording.

    STEW predictions go into the cognitive-load files (``1_cognitive_load``)
    and MSD predictions into the stress files (``3_stress``), both for
    FULL_RECORD and for every task of TASK_RECORD. The ``scaled`` level is
    min-max scaled over the valid (non-baseline) tasks only.

    Args:
        record_results_dir: ``RESULTS/<subject>`` folder.

    Returns:
        bool: False if the folder does not exist, True otherwise.
    """
    rec_dir = Path(record_results_dir)
    if not rec_dir.is_dir():
        return False

    smooth_enabled = getattr(cst, "SMOOTH_DATA", True)

    # Valid intervals from TASK_RECORD, used as the pool for the scaling
    task_rec_dir = rec_dir / "TASK_RECORD"
    task_res_dir = task_rec_dir / "ANALYSIS_RES"
    valid_task_ranges = []
    if task_res_dir.is_dir():
        for td in sorted(task_res_dir.iterdir()):
            if td.is_dir() and "baseline" not in td.name.lower():
                any_csv = next(td.glob("*/*.csv"), None)
                if any_csv:
                    try:
                        df_t = pd.read_csv(any_csv)
                        if "start_timestamp" in df_t.columns:
                            ts = pd.to_numeric(df_t["start_timestamp"], errors="coerce").dropna()
                            if len(ts) > 0:
                                valid_task_ranges.append((float(ts.min()), float(ts.max()) + getattr(cst, "EPOCH_SEC", 4.0)))
                    except Exception as e:
                        warning(f"could not read the metrics CSV for the reference timestamps: {e}")

    def _is_ts_in_valid_tasks(ts):
        """True if ``ts`` falls in a valid task (always True when there are none)."""
        if not valid_task_ranges or not np.isfinite(ts):
            return True
        return any(t0 - 1e-4 <= ts <= t1 + 1e-4 for t0, t1 in valid_task_ranges)

    # A) FULL_RECORD
    full_dirs = sorted([d for d in rec_dir.iterdir() if d.is_dir() and d.name.startswith("FULL_RECORD")])
    for f_dir in full_dirs:
        inf_dir = f_dir / "INFERENCE"
        if not inf_dir.is_dir():
            continue
        stew_f = next(inf_dir.glob("*inference_results_stew_*.csv"), None)
        msd_f = next(inf_dir.glob("*inference_results_msd_*.csv"), None)
        df_stew = pd.read_csv(stew_f) if stew_f and os.path.isfile(stew_f) else None
        df_msd = pd.read_csv(msd_f) if msd_f and os.path.isfile(msd_f) else None

        # 1_cognitive_load (stew)
        cl_dir = f_dir / "1_cognitive_load"
        if cl_dir.is_dir() and df_stew is not None:
            raw_csv = next((f for f in cl_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
            if raw_csv:
                df_cl = pd.read_csv(raw_csv)
                raw_interp, smoothed_interp = _sync_inference_series(df_stew, df_cl, smooth_enabled)
                if raw_interp is not None and smoothed_interp is not None:
                    # min/max over the pool of valid epochs only
                    ts_arr = pd.to_numeric(df_cl.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_cl.columns else np.array([])
                    if len(ts_arr) == len(smoothed_interp) and valid_task_ranges:
                        mask_valid = np.array([_is_ts_in_valid_tasks(t) for t in ts_arr], dtype=bool)
                        pool_vals = smoothed_interp[mask_valid]
                    else:
                        pool_vals = smoothed_interp
                    pool_finite = pool_vals[np.isfinite(pool_vals)]
                    rng_scl = (float(np.min(pool_finite)), float(np.max(pool_finite))) if len(pool_finite) > 0 else (0.0, 1.0)
                    scaled = np.array([_to01_val(x, *rng_scl) for x in smoothed_interp], dtype=float)
                    _update_target_metric_files(cl_dir, "stew", raw_interp, smoothed_interp, scaled, is_full_record=True)

        # 3_stress (msd)
        str_dir = f_dir / "3_stress"
        if str_dir.is_dir() and df_msd is not None:
            raw_csv = next((f for f in str_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
            if raw_csv:
                df_str = pd.read_csv(raw_csv)
                raw_interp, smoothed_interp = _sync_inference_series(df_msd, df_str, smooth_enabled)
                if raw_interp is not None and smoothed_interp is not None:
                    ts_arr = pd.to_numeric(df_str.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_str.columns else np.array([])
                    if len(ts_arr) == len(smoothed_interp) and valid_task_ranges:
                        mask_valid = np.array([_is_ts_in_valid_tasks(t) for t in ts_arr], dtype=bool)
                        pool_vals = smoothed_interp[mask_valid]
                    else:
                        pool_vals = smoothed_interp
                    pool_finite = pool_vals[np.isfinite(pool_vals)]
                    rng_scl = (float(np.min(pool_finite)), float(np.max(pool_finite))) if len(pool_finite) > 0 else (0.0, 1.0)
                    scaled = np.array([_to01_val(x, *rng_scl) for x in smoothed_interp], dtype=float)
                    _update_target_metric_files(str_dir, "msd", raw_interp, smoothed_interp, scaled, is_full_record=True)

    # B) TASK_RECORD
    task_inf_dir = task_rec_dir / "INFERENCE"
    if task_res_dir.is_dir() and task_inf_dir.is_dir():
        task_dirs = sorted([d for d in task_res_dir.iterdir() if d.is_dir()])
        task_data_cache = {}

        stew_pool_scl = []
        msd_pool_scl = []

        include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))

        for t_dir in task_dirs:
            t_name = t_dir.name
            is_bl = "baseline" in t_name.lower()
            stew_f = _match_task_inference_file(t_name, "stew", task_inf_dir)
            msd_f = _match_task_inference_file(t_name, "msd", task_inf_dir)

            df_stew = pd.read_csv(stew_f) if stew_f and os.path.isfile(stew_f) else None
            df_msd = pd.read_csv(msd_f) if msd_f and os.path.isfile(msd_f) else None

            # Stew sync
            stew_res = (None, None)
            cl_dir = t_dir / "1_cognitive_load"
            if cl_dir.is_dir() and df_stew is not None:
                raw_csv = next((f for f in cl_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
                if raw_csv:
                    df_cl = pd.read_csv(raw_csv)
                    raw_interp, smoothed_interp = _sync_inference_series(df_stew, df_cl, smooth_enabled)
                    stew_res = (raw_interp, smoothed_interp)
                    if (not is_bl or include_baseline) and smoothed_interp is not None:
                        stew_pool_scl.extend(smoothed_interp[np.isfinite(smoothed_interp)])

            # MSD sync
            msd_res = (None, None)
            str_dir = t_dir / "3_stress"
            if str_dir.is_dir() and df_msd is not None:
                raw_csv = next((f for f in str_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
                if raw_csv:
                    df_str = pd.read_csv(raw_csv)
                    raw_interp, smoothed_interp = _sync_inference_series(df_msd, df_str, smooth_enabled)
                    msd_res = (raw_interp, smoothed_interp)
                    if (not is_bl or include_baseline) and smoothed_interp is not None:
                        msd_pool_scl.extend(smoothed_interp[np.isfinite(smoothed_interp)])

            task_data_cache[t_name] = {"stew": stew_res, "msd": msd_res}

        # min/max from the pool of the valid tasks only
        stew_rng_scl = (float(np.min(stew_pool_scl)), float(np.max(stew_pool_scl))) if len(stew_pool_scl) > 0 else (0.0, 1.0)
        msd_rng_scl = (float(np.min(msd_pool_scl)), float(np.max(msd_pool_scl))) if len(msd_pool_scl) > 0 else (0.0, 1.0)

        for t_dir in task_dirs:
            t_name = t_dir.name
            cached = task_data_cache.get(t_name, {})

            # Stew update
            stew_raw, stew_sm = cached.get("stew", (None, None))
            if stew_raw is not None and stew_sm is not None:
                scaled = np.array([_to01_val(x, *stew_rng_scl) for x in stew_sm], dtype=float)
                _update_target_metric_files(t_dir / "1_cognitive_load", "stew", stew_raw, stew_sm, scaled, is_full_record=False)

            # MSD update
            msd_raw, msd_sm = cached.get("msd", (None, None))
            if msd_raw is not None and msd_sm is not None:
                scaled = np.array([_to01_val(x, *msd_rng_scl) for x in msd_sm], dtype=float)
                _update_target_metric_files(t_dir / "3_stress", "msd", msd_raw, msd_sm, scaled, is_full_record=False)

    return True
