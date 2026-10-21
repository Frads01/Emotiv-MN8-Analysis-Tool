from . import *
import re


def _remap_output_column_name(col_name):
    if not isinstance(col_name, str):
        return col_name

    # bandpower.T7.theta -> theta.T7
    match_bandpower = re.match(r"^bandpower\.([^.]+)\.([^.]+)$", col_name)
    if match_bandpower:
        return f"{match_bandpower.group(2)}.{match_bandpower.group(1)}"

    # ratios.tli.avg -> tli.avg
    match_ratios = re.match(r"^ratios\.([^.]+)\.([^.]+)$", col_name)
    if match_ratios:
        return f"{match_ratios.group(1)}.{match_ratios.group(2)}"

    # bp.T7.theta -> band.theta.T7
    match_bp_var = re.match(r"^bp\.([^.]+)\.([^.]+)$", col_name)
    if match_bp_var:
        return f"band.{match_bp_var.group(2)}.{match_bp_var.group(1)}"

    # ratio.avg.tli -> ratio.tli.avg
    match_ratio_var = re.match(r"^ratio\.([^.]+)\.([^.]+)$", col_name)
    if match_ratio_var:
        return f"ratio.{match_ratio_var.group(2)}.{match_ratio_var.group(1)}"

    # variations.bp.theta.T7 -> band.theta.T7
    # variations.bp.T7.theta -> band.theta.T7
    match_variations_bp = re.match(r"^variations\.bp\.([^.]+)\.([^.]+)$", col_name)
    if match_variations_bp:
        first = match_variations_bp.group(1)
        second = match_variations_bp.group(2)
        if first in {"T7", "T8", "avg"}:
            return f"band.{second}.{first}"
        return f"band.{first}.{second}"

    # variations.band.theta.T7 -> band.theta.T7
    match_variations_band = re.match(r"^variations\.band\.([^.]+)\.([^.]+)$", col_name)
    if match_variations_band:
        return f"band.{match_variations_band.group(1)}.{match_variations_band.group(2)}"

    # variations.ratio.tli.avg -> ratio.tli.avg
    # variations.ratio.avg.tli -> ratio.tli.avg
    match_variations_ratio = re.match(r"^variations\.ratio\.([^.]+)\.([^.]+)$", col_name)
    if match_variations_ratio:
        first = match_variations_ratio.group(1)
        second = match_variations_ratio.group(2)
        if first in {"T7", "T8", "avg"}:
            return f"ratio.{second}.{first}"
        return f"ratio.{first}.{second}"

    return col_name


def _remap_stats_column_name(col_name):
    if not isinstance(col_name, str):
        return col_name

    # T7.theta.median -> theta.T7.median
    # avg.tli.median -> tli.avg.median
    match_stats = re.match(r"^([^.]+)\.([^.]+)\.(median|iqr|q25|q75|min|max|mean|std)$", col_name)
    if match_stats:
        return f"{match_stats.group(2)}.{match_stats.group(1)}.{match_stats.group(3)}"

    # bp.T7.theta.median -> band.theta.T7.median
    match_bp_stats = re.match(r"^bp\.([^.]+)\.([^.]+)\.(median|iqr|q25|q75|min|max|mean|std)$", col_name)
    if match_bp_stats:
        return f"band.{match_bp_stats.group(2)}.{match_bp_stats.group(1)}.{match_bp_stats.group(3)}"

    # ratio.avg.tli.median -> ratio.tli.avg.median
    match_ratio_stats = re.match(r"^ratio\.([^.]+)\.([^.]+)\.(median|iqr|q25|q75|min|max|mean|std)$", col_name)
    if match_ratio_stats:
        return f"ratio.{match_ratio_stats.group(2)}.{match_ratio_stats.group(1)}.{match_ratio_stats.group(3)}"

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
    out[(dst_t < uniq_t[0]) | (dst_t > uniq_t[-1])] = np.nan
    return out


def extract_pm_baseline_stats(pm_df_valid, baseline_info):
    t0 = float(baseline_info['start_timestamp'])
    t1 = t0 + float(baseline_info['duration'])

    ts = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)
    mask = np.isfinite(ts) & (ts >= t0) & (ts <= t1)

    empty_stats = {'mean': np.nan, 'std': np.nan, 'median': np.nan, 'iqr': np.nan, 'min_val': np.nan,
                   'max_val': np.nan}

    # Mapping nome_interno → nome_colonna CSV per MN8
    pm_col_map = {}
    if 'PM.CognitiveStress.Raw' in pm_df_valid.columns:
        pm_col_map['stress'] = 'PM.CognitiveStress.Raw'
    if 'PM.Attention.Raw' in pm_df_valid.columns:
        pm_col_map['attention'] = 'PM.Attention.Raw'

    out = {k: dict(empty_stats) for k in pm_col_map}

    if not np.any(mask):
        return out

    for key, col in pm_col_map.items():
        vals = pd.to_numeric(pm_df_valid.loc[mask, col], errors='coerce').to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[key]['mean'] = float(np.mean(vals))
        out[key]['std'] = float(np.std(vals))
        out[key]['median'] = float(np.median(vals))
        out[key]['iqr'] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        out[key]['min_val'] = float(np.min(vals))
        out[key]['max_val'] = float(np.max(vals))

    return out


def attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats, bl_info=None, valid_infos=None):
    from ..features import Variations
    from ..features.utils import is_epoch_in_valid_infos

    pm_timestamp = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)

    # Definizione sorgenti PM per MN8 (PM.CognitiveStress e PM.Attention)
    def _get_pm_col(name, field):
        col = f'PM.{name}.{field}'
        if col in pm_df_valid.columns:
            return pd.to_numeric(pm_df_valid[col], errors='coerce').to_numpy(dtype=float)
        return None

    pm_sources = {}
    # Stress: alimentato da PM.CognitiveStress (MN8)
    stress_raw = _get_pm_col('CognitiveStress', 'Raw')
    stress_scaled = _get_pm_col('CognitiveStress', 'Scaled')
    if stress_raw is not None and stress_scaled is not None:
        pm_sources['stress'] = {'raw': stress_raw, 'scaled': stress_scaled}

    # Attention: alimentato da PM.Attention
    att_raw = _get_pm_col('Attention', 'Raw')
    att_scaled = _get_pm_col('Attention', 'Scaled')
    if att_raw is not None and att_scaled is not None:
        pm_sources['attention'] = {'raw': att_raw, 'scaled': att_scaled}

    # Mapping: metrica → lista di PM da agganciare
    metric_to_pm = {
        'stress':  [pm for pm in ['stress'] if pm in pm_sources],
        'att':     [pm for pm in ['attention'] if pm in pm_sources],
    }

    bl_after_proc = getattr(cst, "BL_MEDIAN_AFTER_PROCESSING", False)

    for metric_key, pm_names in metric_to_pm.items():
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]

        for pm_name in pm_names:
            raw_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name]['raw'], dst_timestamps)
            scaled_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name]['scaled'], dst_timestamps)

            if bl_after_proc and getattr(cst, "SMOOTH_DATA", False):
                from .std_metrics import StdMetrics
                half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2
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
                    raw_interp = raw_series_smoothed.to_numpy()
                else:
                    if any(np.isfinite(raw_interp)):
                        raw_interp = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy()

                if bl_info is not None:
                    bl_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [bl_info])]
                    if bl_indices:
                        bl_vals = raw_interp[bl_indices]
                        bl_vals = bl_vals[np.isfinite(bl_vals)]
                        if bl_vals.size > 0:
                            if pm_name not in pm_baseline_stats:
                                pm_baseline_stats[pm_name] = {}
                            pm_baseline_stats[pm_name]['mean'] = float(np.mean(bl_vals))
                            pm_baseline_stats[pm_name]['std'] = float(np.std(bl_vals))
                            pm_baseline_stats[pm_name]['median'] = float(np.median(bl_vals))
                            pm_baseline_stats[pm_name]['iqr'] = float(np.percentile(bl_vals, 75) - np.percentile(bl_vals, 25))
                            pm_baseline_stats[pm_name]['min_val'] = float(np.min(bl_vals))
                            pm_baseline_stats[pm_name]['max_val'] = float(np.max(bl_vals))

            bl_center_key = cst.BASELINE_CENTER_STAT
            bl_scale_key = cst.BASELINE_SCALE_STAT

            baseline_m = float(pm_baseline_stats.get(pm_name, {}).get(bl_center_key, np.nan))
            baseline_s = float(pm_baseline_stats.get(pm_name, {}).get(bl_scale_key, np.nan))

            for i, epoch in enumerate(metric_data):
                epoch_pm = epoch.setdefault('pm', {})
                epoch_pm_entry = epoch_pm.setdefault(pm_name, {})

                v_raw = raw_interp[i]

                if np.isfinite(v_raw) and np.isfinite(baseline_m):
                    epoch_pm_entry['raw_var'] = Variations().calculate_variation(
                        baseline_m=baseline_m,
                        current_value=v_raw,
                        baseline_s=baseline_s,
                        get_log_variation=False
                    )
                else:
                    epoch_pm_entry['raw_var'] = np.nan

                epoch_pm_entry['scaled'] = float(scaled_interp[i]) if np.isfinite(scaled_interp[i]) else np.nan
                epoch_pm_entry['raw_norm'] = np.nan


def _filter_metric_pm_fields(data, keep_fields):
    filtered = []
    for epoch in data:
        row = {**epoch}
        pm_pack = row.get('pm')
        if isinstance(pm_pack, dict):
            out_pm = {}
            for pm_name, pm_vals in pm_pack.items():
                if not isinstance(pm_vals, dict):
                    continue
                out_vals = {}
                for f in keep_fields:
                    if f in pm_vals:
                        out_vals[f] = pm_vals[f]
                if out_vals:
                    out_pm[pm_name] = out_vals
            if out_pm:
                row['pm'] = out_pm
            else:
                row.pop('pm', None)
        filtered.append(row)
    return filtered


def filter_metric_pm_fields_for_raw(data):
    return _filter_metric_pm_fields(data, keep_fields=('raw', 'raw_var'))


def filter_metric_pm_fields_for_norm(data):
    return _filter_metric_pm_fields(data, keep_fields=('scaled', 'raw_norm'))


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
        remapped_cols = []
        for col_name in df_export.columns:
            new_col_name = _remap_output_column_name(col_name)
            if col_name.endswith('.median') or col_name.endswith('.iqr') or col_name.endswith('.q25') or \
                    col_name.endswith('.q75') or col_name.endswith('.min') or col_name.endswith('.max') or \
                    col_name.endswith('.mean') or col_name.endswith('.std'):
                new_col_name = _remap_stats_column_name(new_col_name)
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
        for col in ['start_timestamp', 'start_timestamp_rel', 'tmin', 'tmax']:
            if col in df_export.columns:
                df_export[col] = df_export[col].map(
                    lambda x: '' if (x is None or not np.isfinite(x)) else f"{float(x):.5f}"
                )

        df_export.to_csv(full_path, index=False)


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


def is_epoch_in_valid_infos(epoch, valid_infos):
    if valid_infos is None:
        return True
    w_start = epoch.get('start_timestamp_rel', epoch.get('tmin'))
    if w_start is None or (isinstance(w_start, float) and np.isnan(w_start)):
        return False
    w_end = epoch.get('tmax', w_start + getattr(cst, 'EPOCH_SEC', 4.0))
    if 'start_timestamp_rel' in epoch and 'tmin' in epoch and not np.isnan(epoch['tmin']):
        w_end = w_start + (w_end - epoch.get('tmin', w_start))

    for info in valid_infos:
        tmin = info.get('tmin')
        tmax = info.get('tmax')
        if tmin is not None and tmax is not None:
            if w_end > tmin + 1e-5 and w_start < tmax - 1e-5:
                return True
    return False


def global_winsorization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        valid_infos: list | None = None,
) -> dict:
    """
    Applica la winsorizzazione globale ai valori raw di tutte le metriche.
    I limiti (percentili) vengono calcolati su un pool globale per banda/ratio,
    coerentemente con la logica di pooling della normalizzazione.
    """
    if not getattr(cst, "WINSORIZE", False) or cst.GET_LOG_POWER or getattr(cst, "WINSOR_ON_BANDS", True):
        return all_task_metrics

    from collections import defaultdict
    pool = defaultdict(list)

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _get_pool_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _is_baseline_name(name):
        name = re.sub(r"^\d+_", "", str(name))
        return name == "baseline" or name.startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = "baseline_closed"

    # 1. Raccolta dati nel pool globale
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

                # PM (Winsorizzazione su raw_var)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        rv = pm_vals.get("raw_var")
                        if _valid(rv):
                            pool[("pm", pm_name)].append(rv)

    # 2. Calcolo percentili
    lq, uq = cst.WINSOR_LOWER_Q * 100, cst.WINSOR_UPPER_Q * 100
    limits = {k: np.percentile(v, [lq, uq]) for k, v in pool.items() if v}

    # 3. Applicazione clipping basato su percentili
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

                # PM (Clipping su raw_var)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        lim = limits.get(("pm", pm_name))
                        rv = pm_vals.get("raw_var")
                        if lim is not None and _valid(rv):
                            pm_vals["raw_var"] = float(np.clip(rv, lim[0], lim[1]))

    return all_task_metrics


def smooth_raw_features(bp_list=None, ratio_list=None, valid_infos=None):
    """
    Applica lo smoothing temporale sui segmenti validi per bandpower e ratio grezzi.
    Preserva gli estremi dei confini del task tramite padding contestuale dai campioni continui adiacenti.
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
            # Ricalcola cluster avg per MN8 (T7, T8)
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


def global_smoothing(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        valid_infos: list | None = None,
):
    """
    Applica lo smoothing a tutte le metriche su base task o per ciascun segmento se valid_infos è fornito.
    """
    if not cst.SMOOTH_DATA:
        return all_task_metrics

    from .std_metrics import StdMetrics

    for task_name, t_metrics in all_task_metrics.items():
        for metric_key, metric_data in t_metrics.items():
            if not metric_data:
                continue

            bands = bands_by_metric.get(metric_key, [])
            ratios = ratios_by_metric.get(metric_key, [])

            def _smooth_series_indices(get_val_func, set_val_func):
                if valid_infos:
                    for info in valid_infos:
                        seg_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [info])]
                        if not seg_indices:
                            continue
                        vals = [get_val_func(metric_data[i]) for i in seg_indices]
                        if any(v is not None and not np.isnan(v) for v in vals):
                            smoothed = StdMetrics._smooth_data(pd.Series(vals))
                            for k, idx in enumerate(seg_indices):
                                v = smoothed.iloc[k]
                                set_val_func(metric_data[idx], float(v) if pd.notna(v) else np.nan)
                else:
                    vals = [get_val_func(e) for e in metric_data]
                    if any(v is not None and not np.isnan(v) for v in vals):
                        smoothed = StdMetrics._smooth_data(pd.Series(vals))
                        for i, v in enumerate(smoothed):
                            set_val_func(metric_data[i], float(v) if pd.notna(v) else np.nan)

            # EEG Smoothing BP
            for band in bands:
                sample_bp_chans = list(metric_data[0]['variations']['bp'].get(band, {}).keys())
                for ch in [c for c in sample_bp_chans if not str(c).endswith('_norm')]:
                    _smooth_series_indices(
                        lambda e, b=band, c=ch: e['variations']['bp'][b].get(c),
                        lambda e, v, b=band, c=ch: e['variations']['bp'][b].update({c: v})
                    )

            # EEG Smoothing Ratio
            for ratio in ratios:
                sample_rt_chans = list(metric_data[0]['variations']['ratio'].get(ratio, {}).keys())
                for ch in [c for c in sample_rt_chans if not str(c).endswith('_norm')]:
                    _smooth_series_indices(
                        lambda e, r=ratio, c=ch: e['variations']['ratio'][r].get(c),
                        lambda e, v, r=ratio, c=ch: e['variations']['ratio'][r].update({c: v})
                    )

            # PM Smoothing
            all_pm_names = set()
            for e in metric_data:
                all_pm_names.update(e.get('pm', {}).keys())
            for pm_name in all_pm_names:
                _smooth_series_indices(
                    lambda e, p=pm_name: e.get('pm', {}).get(p, {}).get('raw_var'),
                    lambda e, v, p=pm_name: (e['pm'][p].update({'raw_var': v}) if 'pm' in e and p in e['pm'] else None)
                )

    return all_task_metrics


def apply_global_processing_pipeline(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        valid_infos: list | None = None,
        skip_winsorize: bool = False,
        skip_smoothing: bool = False,
):
    """
    Executes global processing pipeline:
    1. Winsorization
    2. Smoothing
    3. Global Normalization
    """

    # 1. Winsorization
    if getattr(cst, "WINSORIZE", False) and not skip_winsorize:
        all_task_metrics = global_winsorization(
            all_task_metrics=all_task_metrics,
            bands_by_metric=bands_by_metric,
            ratios_by_metric=ratios_by_metric,
            valid_infos=valid_infos,
        )

    # 2. Smoothing
    if getattr(cst, "SMOOTH_DATA", False) and not skip_smoothing:
        all_task_metrics = global_smoothing(
            all_task_metrics=all_task_metrics,
            bands_by_metric=bands_by_metric,
            ratios_by_metric=ratios_by_metric,
            valid_infos=valid_infos,
        )

    # 3. Normalization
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
    """Unified global [0, 1] normalization for EEG metrics and Emotiv PMs."""
    from collections import defaultdict

    def _valid(v):
        return v is not None and not np.isnan(v)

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

                # PM (Normalizzazione su raw_var e su scaled)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        v = pm_vals.get("raw_var")
                        if _valid(v): container[("pm", pm_name)].append(float(v))

                        v_scaled = pm_vals.get("scaled")
                        if _valid(v_scaled): container[("pm_scaled", pm_name)].append(float(v_scaled))

    # 1) Pool globale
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

    # # Assicuriamoci che lo 0.0 (baseline) sia incluso nel pool per mappare correttamente
    # for k in global_vals:
    #     global_vals[k].append(0.0)

    # 2) Ranges globali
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

    # 3) Applicazione normalizzazione
    def _to01(v, p1, p2):
        if not _valid(v): return np.nan
        match cst.NORM_TYPE:
            case "minmax":
                if abs(p2 - p1) < 1e-12: return 0.5
                return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0))
            case "center":
                bound = max(abs(p1), abs(p2))
                if bound < 1e-12: return 0.5
                return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
            case "exp":
                average = (p2 + p1) / 2.0
                range_  = p2 - p1
                scaled  = 1.0 / (1 + np.exp(-5.0 * (float(v) - average) / range_))
                return float(scaled)
            case _:
                raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")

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

                # PM -> raw_norm (Normalizzazione su raw_var) e normalizzazione diretta su scaled
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        rng = global_range.get(("pm", pm_name))
                        pm_vals["raw_norm"] = _to01(pm_vals.get("raw_var"), *rng) if rng else np.nan

                        rng_scaled = global_range.get(("pm_scaled", pm_name))
                        pm_vals["scaled"] = _to01(pm_vals.get("scaled"), *rng_scaled) if rng_scaled else np.nan

    return all_task_metrics, global_range


def normalize_baseline_reference(
        baseline_bp_stats: dict,
        baseline_ratio_stats: dict,
        baseline_pm_stats: dict,
        global_ranges: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
) -> dict:
    """
    Costruisce un riferimento baseline comune nello stesso spazio [0,1] delle metriche.
    Il campo 'baseline' contiene il valore grezzo originale (pre-variazione),
    mentre 'baseline_norm' è il valore normalizzato nel range globale [0,1].
    """
    global_range_eeg = global_ranges.get("eeg", {})  # Note: updated keys below
    if not global_range_eeg:  # fallback to the whole dict if structure is flat
        global_range_eeg = global_ranges

    bl_center_key = getattr(cst, 'BASELINE_CENTER_STAT', 'median')

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _to01(v, vmin, vmax):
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
                range_  = vmax - vmin
                scaled  = 1.0 / (1 + np.exp(-5.0 * (float(v) - average) / range_))
                return float(scaled)
            case _:
                raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")

    out = {
        "norm_type": cst.NORM_TYPE,
        "bp": {},
        "ratio": {},
        "pm": {}
    }

    # 1. Bandpower
    for metric_key, bands in bands_by_metric.items():
        out["bp"].setdefault(metric_key, {})
        for band in bands:
            out["bp"][metric_key].setdefault(band, {})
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

                out["bp"][metric_key][band][ch] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 2. Ratios
    for metric_key, ratios in ratios_by_metric.items():
        out["ratio"].setdefault(metric_key, {})
        for ratio in ratios:
            out["ratio"][metric_key].setdefault(ratio, {})
            rng_avg = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, "avg"))
            all_ratio_chans = list(baseline_ratio_stats.keys())
            for ch in all_ratio_chans:
                rng = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, ch))
                if rng is None:
                    rng = rng_avg

                stats = baseline_ratio_stats.get(ch, {}).get(ratio)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["ratio"][metric_key][ratio][ch] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 3. PM (Normalizzazione su 0.0 come per EEG)
    for pm_name in baseline_pm_stats.keys():
        rng = global_range_eeg.get(("pm", pm_name))

        stats = baseline_pm_stats.get(pm_name)
        raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

        # PM usa variazioni (raw_var), quindi baseline_var = 0.0
        baseline_norm = _to01(0.0, *rng) if rng else np.nan

        out["pm"][pm_name] = {
            "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
            "baseline_norm": baseline_norm,
        }

    return out





def save_processed_global(save_path, name_task, t_metrics):
    """Exports processed (winsorized and/or smoothed) results."""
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
            pm_pack = epoch.get('pm')
            if isinstance(pm_pack, dict):
                out_pm = {}
                for pm_name, pm_vals in pm_pack.items():
                    if not isinstance(pm_vals, dict):
                        continue
                    entry = {}
                    for f in ('raw_var',):
                        if f in pm_vals:
                            entry[f] = pm_vals[f]
                    if entry:
                        out_pm[pm_name] = entry
                if out_pm:
                    row['pm'] = out_pm
                else:
                    row.pop('pm', None)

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
    """Exports globally normalized results (*_norm), preserving metadata and normalized values."""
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
            pm_pack = epoch.get('pm')
            if isinstance(pm_pack, dict):
                out_pm = {}
                for pm_name, pm_vals in pm_pack.items():
                    if not isinstance(pm_vals, dict):
                        continue
                    entry = {}
                    for f in ('scaled', 'raw_norm'):
                        if f in pm_vals:
                            entry[f] = pm_vals[f]
                    if entry:
                        out_pm[pm_name] = entry
                if out_pm:
                    row['pm'] = out_pm
                else:
                    row.pop('pm', None)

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
