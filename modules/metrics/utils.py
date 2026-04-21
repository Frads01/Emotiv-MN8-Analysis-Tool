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
    Carica il file delle Performance Metrics di Emotiv (.pm.bp.csv).
    
    Args:
        path (str): Percorso del file CSV Emotiv.
        
    Returns:
        list[dict]: Lista di record (righe) contenenti i valori PM e i timestamp.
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

    out = {
        'stress': {'mean': np.nan, 'std': np.nan, 'median': np.nan, 'iqr': np.nan},
        'attention': {'mean': np.nan, 'std': np.nan, 'median': np.nan, 'iqr': np.nan},
    }

    if not np.any(mask):
        return out

    stress_vals = pd.to_numeric(pm_df_valid.loc[mask, 'PM.CognitiveStress.Raw'], errors='coerce').to_numpy(dtype=float)
    attention_vals = pd.to_numeric(pm_df_valid.loc[mask, 'PM.Attention.Raw'], errors='coerce').to_numpy(dtype=float)

    for key, vals in [('stress', stress_vals), ('attention', attention_vals)]:
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        out[key]['mean'] = float(np.mean(vals))
        out[key]['std'] = float(np.std(vals))
        out[key]['median'] = float(np.median(vals))
        out[key]['iqr'] = float(np.percentile(vals, 75) - np.percentile(vals, 25))

    return out


def attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats):
    from ..features import Variations

    pm_timestamp = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)
    pm_sources = {
        'stress': {
            'raw': pd.to_numeric(pm_df_valid['PM.CognitiveStress.Raw'], errors='coerce').to_numpy(dtype=float),
            'emo_scaled': pd.to_numeric(pm_df_valid['PM.CognitiveStress.Scaled'], errors='coerce').to_numpy(dtype=float),
        },
        'attention': {
            'raw': pd.to_numeric(pm_df_valid['PM.Attention.Raw'], errors='coerce').to_numpy(dtype=float),
            'emo_scaled': pd.to_numeric(pm_df_valid['PM.Attention.Scaled'], errors='coerce').to_numpy(dtype=float),
        },
    }

    metric_to_pm = {
        'att': 'attention',
        'stress': 'stress',
    }

    for metric_key, pm_name in metric_to_pm.items():
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]

        raw_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name]['raw'], dst_timestamps)
        emo_scaled_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name]['emo_scaled'], dst_timestamps)

        baseline_mean = float(pm_baseline_stats.get(pm_name, {}).get('median', np.nan))
        baseline_std = float(pm_baseline_stats.get(pm_name, {}).get('iqr', np.nan))

        raw_var = np.full(raw_interp.shape, np.nan, dtype=float)
        for i, raw_val in enumerate(raw_interp):
            if np.isfinite(raw_val) and np.isfinite(baseline_mean) and np.isfinite(baseline_std):
                raw_var[i] = Variations().calculate_variation(
                    baseline_m=baseline_mean,
                    current_value=float(raw_val),
                    baseline_s=float(baseline_std),
                )

        raw_var_series = pd.Series(raw_var, dtype=float)
        if cst.SMOOTH_DATA and len(raw_var_series) > 0:
            raw_var_smooth = StdMetrics._smooth_data(raw_var_series)
        else:
            raw_var_smooth = raw_var_series

        if cst.CLIP_DATA and len(raw_var_smooth) > 0 and not cst.GET_LOG_POWER:
            raw_var_clip = StdMetrics._clip_data(raw_var_smooth)
        else:
            raw_var_clip = raw_var_smooth

        emo_scaled_series = pd.Series(emo_scaled_interp, dtype=float)
        if cst.SMOOTH_DATA and len(emo_scaled_series) > 0:
            emo_scaled_smooth = StdMetrics._smooth_data(emo_scaled_series)
        else:
            emo_scaled_smooth = emo_scaled_series

        for i, epoch in enumerate(metric_data):
            epoch_pm = epoch.setdefault('pm', {})
            epoch_pm_entry = epoch_pm.setdefault(pm_name, {})
            epoch_pm_entry['raw'] = float(raw_interp[i]) if np.isfinite(raw_interp[i]) else np.nan
            epoch_pm_entry['raw_var'] = float(raw_var[i]) if np.isfinite(raw_var[i]) else np.nan
            epoch_pm_entry['emo_scaled'] = float(emo_scaled_interp[i]) if np.isfinite(emo_scaled_interp[i]) else np.nan
            smooth_val = emo_scaled_smooth.iloc[i]
            clip_val = raw_var_clip.iloc[i]
            epoch_pm_entry['smooth'] = float(smooth_val) if pd.notna(smooth_val) else np.nan
            epoch_pm_entry['_scaled_src'] = float(clip_val) if pd.notna(clip_val) else np.nan


def normalize_pm_scaled_global(all_task_metrics):
    pm_values = {'stress': [], 'attention': []}

    for _, t_metrics in all_task_metrics.items():
        for metric_data in t_metrics.values():
            for epoch in metric_data:
                epoch_pm = epoch.get('pm', {})
                for pm_name in ('stress', 'attention'):
                    src_val = epoch_pm.get(pm_name, {}).get('_scaled_src')
                    if src_val is None:
                        continue
                    src_val = float(src_val)
                    if np.isfinite(src_val):
                        pm_values[pm_name].append(src_val)

    pm_ranges = {}
    if cst.NORM_TYPE == 'emotiv':
        for pm_name in ('stress', 'attention'):
            vals = pm_values[pm_name]
            if not vals:
                continue
            scaler = EmotivScaler()
            scaler.fit(vals)
            stats = scaler.stats
            if stats:
                pm_ranges[pm_name] = stats
    else:
        for pm_name in ('stress', 'attention'):
            vals = pm_values[pm_name]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=float)
            pm_ranges[pm_name] = (float(arr.min()), float(arr.max()))

    def _to01(v, p1, p2):
        if v is None or not np.isfinite(v):
            return np.nan

        match cst.NORM_TYPE:
            case 'minmax':
                if abs(p2 - p1) < 1e-12:
                    return 0.5
                return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0))
            case 'center':
                bound = max(abs(p1), abs(p2))
                if bound < 1e-12:
                    return 0.5
                return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
            case 'emotiv':
                return EmotivScaler.sigmoid(float(v), mean=p1, std=p2)
            case _:
                raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")

    for _, t_metrics in all_task_metrics.items():
        for metric_data in t_metrics.values():
            for epoch in metric_data:
                epoch_pm = epoch.get('pm', {})
                for pm_name in ('stress', 'attention'):
                    pack = epoch_pm.get(pm_name)
                    if not isinstance(pack, dict):
                        continue
                    rng = pm_ranges.get(pm_name)
                    src_val = pack.get('_scaled_src')
                    pack['scaled'] = _to01(src_val, *rng) if rng else np.nan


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
    return _filter_metric_pm_fields(data, keep_fields=('emo_scaled', 'smooth', 'scaled'))


def save_data_to_file(save_path, subfolder, var_name, data, ext='csv'):
    """
    Salva i dati in un file (JSON o CSV) all'interno della struttura ANALYSIS_RES.
    Il percorso finale sarà: <save_path>/ANALYSIS_RES/<subfolder>/<var_name>.<ext>
    
    Args:
        save_path (str): Directory base del soggetto (es. results/Sub49_...).
        subfolder (str): Sottocartella relativa (es. 'stroop/bp').
        var_name (str): Nome del file (senza estensione).
        data (dict | list | pd.DataFrame): Dati da salvare.
        ext (str): Estensione del file ('csv' o 'json'). Default 'csv'.
    """
    # Usa save_path direttamente per formare il percorso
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

        # Metadata di contesto PM non esportata nei CSV finali
        cols_to_drop = {
            c for c in df_export.columns
            if c in {'csv_counter', 'csv_timestamp'}
        }
        if cols_to_drop:
            df_export = df_export.drop(columns=list(cols_to_drop), errors='ignore')

        df_export.to_csv(full_path, index=False)


def save_task_results(save_path, name_task,
                      t_bp, t_bp_stats,
                      t_ratio, t_ratio_stats,
                      t_vars, t_vars_s,
                      t_metrics):
    """
    Esporta tutti i risultati di un singolo task (BP, Ratio, Variazioni, Metriche Cognitive).
    Organizza i file in sottocartelle dedicate all'interno di ANALYSIS_RES/<name_task>.
    Per ogni metrica cognitiva, salva sia la versione robust-scaled che quella 
    normalizzata per-task ([0,1]).
    
    Args:
        save_path (str): Directory base del soggetto.
        name_task (str): Nome del task (slug).
        t_bp (list): Dati Bandpower.
        t_bp_stats (dict): Statistiche Bandpower.
        t_ratio (list): Dati Ratio.
        t_ratio_stats (dict): Statistiche Ratio.
        t_vars (list): Variazioni dalla baseline.
        t_vars_s (dict): Statistiche delle variazioni.
        t_metrics (dict): Metriche cognitive prodotte da StdMetrics.
    """
    # --- Bandpower ---
    for var_name, data in [
        (f"{name_task}_bp",       t_bp),
        (f"{name_task}_bp_stats", t_bp_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/bp",    var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/bp",    var_name, data, "csv")

    # --- Ratio ---
    for var_name, data in [
        (f"{name_task}_ratio",       t_ratio),
        (f"{name_task}_ratio_stats", t_ratio_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "csv")

    # --- Variations ---
    for var_name, data in [
        (f"{name_task}_variations",       t_vars),
        (f"{name_task}_variations_stats", t_vars_s),
    ]:
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "csv")

    # --- Metriche cognitive (solo raw) ---
    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx = mcfg['idx']
        fname = mcfg['fname']
        folder = f"{name_task}/{idx}_{fname}"

        raw_data = t_metrics.get(metric_key)
        if raw_data is not None:
            vname = f"{idx}_{name_task}_{fname}"
            raw_data_filtered = filter_metric_pm_fields_for_raw(raw_data)
            save_data_to_file(save_path, folder, vname, raw_data_filtered, "json")
            save_data_to_file(save_path, folder, vname, raw_data_filtered, "csv")


def global_robust_scaling(
    all_task_metrics: dict,
    bands_by_metric: dict,
    ratios_by_metric: dict,
    baseline_metrics: dict | None = None,
) -> tuple[dict, dict]:
    """
    Applica robust scaling globale: (x - median_global) / IQR_global.
    Pool globale = tutti i task + baseline_metrics (solo se presente).
    baseline_metrics deve avere lo stesso formato di t_metrics.
    """
    from collections import defaultdict

    do_clip = bool(getattr(cst, "CLIP_OUTLIERS", False))
    clip_val = float(getattr(cst, "ROBUST_CLIP_IQR", 3.0))

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _push_metric_values(container, metric_pack):
        # source_key: "" -> raw
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        k = (metric_key, "bp", band, ch)
                        v = bp.get(ch)
                        if _valid(v):
                            container[k].append(float(v))

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        k = (metric_key, "ratio", ratio, ch)
                        v = rt.get(ch)
                        if _valid(v):
                            container[k].append(float(v))

    # 1) Raccolta valori RAW globali
    global_raw_vals = defaultdict(list)
    for _, t_metrics in all_task_metrics.items():
        _push_metric_values(global_raw_vals, t_metrics)

    # baseline inclusa solo se variations disponibili
    if baseline_metrics:
        _push_metric_values(global_raw_vals, baseline_metrics)

    # 2) Stats robuste globali
    scaled_stats = {}
    for k, vals in global_raw_vals.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        if iqr < 1e-9:
            iqr = 1.0
        scaled_stats[k] = {
            "median": float(med),
            "iqr": iqr,
        }

    # 3) Applica *_robust ai task
    def _scale(v, st):
        if not _valid(v):
            return np.nan
        out = (float(v) - st["median"]) / st["iqr"]
        if do_clip:
            out = float(np.clip(out, -clip_val, clip_val))
        return float(out)

    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        st = scaled_stats.get((metric_key, "bp", band, ch))
                        bp[f"{ch}_scaled"] = _scale(bp.get(ch), st) if st else np.nan

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        st = scaled_stats.get((metric_key, "ratio", ratio, ch))
                        rt[f"{ch}_scaled"] = _scale(rt.get(ch), st) if st else np.nan

    return all_task_metrics, scaled_stats


def global_normalize_01(
    all_task_metrics: dict,
    bands_by_metric: dict,
    ratios_by_metric: dict,
    baseline_metrics: dict | None = None,
    source: str = "scaled",  # "scaled" oppure "raw"
) -> tuple[dict, dict]:
    """
    Normalizzazione 0-1 globale.
    Pool globale = task + baseline (se calcolata).
    source="scaled" usa *_scaled, source="raw" usa valori raw.
    """
    from collections import defaultdict

    if source not in ("scaled", "raw"):
        raise ValueError("source must be 'scaled' or 'raw'")

    suffix = "_scaled" if source == "scaled" else ""

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _is_baseline_name(name):
        return str(name).startswith("baseline_")

    def _range_key_bp(metric_key, band, ch):
        if getattr(cst, "NORM_POOL_CHANNELS_BY_BAND_RATIO", False):
            return ("bp", band)
        return (metric_key, "bp", band, ch)

    def _range_key_ratio(metric_key, ratio, ch):
        if getattr(cst, "NORM_POOL_CHANNELS_BY_BAND_RATIO", False):
            return ("ratio", ratio)
        return (metric_key, "ratio", ratio, ch)

    def _push_metric_values(container, metric_pack):
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        k = _range_key_bp(metric_key, band, ch)
                        v = bp.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v):
                            container[k].append(float(v))

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        k = _range_key_ratio(metric_key, ratio, ch)
                        v = rt.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v):
                            container[k].append(float(v))

    # 1) Raccoglie valori globali dal source scelto
    global_vals = defaultdict(list)
    include_baselines = bool(getattr(cst, "NORM_INCLUDE_BASELINES", True))
    for task_name, t_metrics in all_task_metrics.items():
        if not include_baselines and _is_baseline_name(task_name):
            continue
        _push_metric_values(global_vals, t_metrics)
    if include_baselines and baseline_metrics:
        _push_metric_values(global_vals, baseline_metrics)

    # 2) Min/max globali
    global_range = {}

    if cst.NORM_TYPE == "emotiv":
        # Fitta uno scaler per chiave sul pool globale
        for k, vals in global_vals.items():
            if not vals:
                continue
            scaler = EmotivScaler()
            scaler.fit(vals)
            stats = scaler.stats
            if stats:
                global_range[k] = stats          # (mean, std)
    else:
        # Comportamento originale: (min, max)
        for k, vals in global_vals.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=float)
            global_range[k] = (float(arr.min()), float(arr.max()))

    # 3) Applica *_norm ai task
    def _to01(v, p1, p2):          # p1/p2 = (min,max) oppure (mean,std)
        if not _valid(v):
            return np.nan

        match cst.NORM_TYPE:
            case "minmax":
                vmin, vmax = p1, p2
                if abs(vmax - vmin) < 1e-12:
                    return 0.5
                return float(np.clip((float(v) - vmin) / (vmax - vmin), 0.0, 1.0))

            case "center":
                vmin, vmax = p1, p2
                bound = max(abs(vmin), abs(vmax))
                if bound < 1e-12:
                    return 0.5
                return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))

            case "emotiv":
                # p1=mean, p2=std  (salvati da EmotivScaler.stats)
                return EmotivScaler.sigmoid(float(v), mean=p1, std=p2)

            case _:
                raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")

    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        src = f"{ch}{suffix}" if suffix else ch
                        rng = global_range.get(_range_key_bp(metric_key, band, ch))
                        bp[f"{ch}_norm"] = _to01(bp.get(src), *rng) if rng else np.nan

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        src = f"{ch}{suffix}" if suffix else ch
                        rng = global_range.get(_range_key_ratio(metric_key, ratio, ch))
                        rt[f"{ch}_norm"] = _to01(rt.get(src), *rng) if rng else np.nan

    return all_task_metrics, global_range


def save_norm_global(save_path, name_task, t_metrics):
    """
    Esporta i risultati normalizzati globalmente (*_norm),
    mantenendo solo metadati + valori normalizzati.
    """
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
                for ch in ("T7", "T8", "avg"):
                    k = f"{ch}_norm"
                    if k in channels:
                        row[ch] = channels[k]
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch in ("T7", "T8", "avg"):
                    k = f"{ch}_norm"
                    if k in channels:
                        row[ch] = channels[k]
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
                    for f in ('emo_scaled', 'smooth', 'scaled'):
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
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


def normalize_baseline_reference_01(
    baseline_bp_stats: dict,
    baseline_ratio_stats: dict,
    global_range: dict,
    bands_by_metric: dict,
    ratios_by_metric: dict,
) -> dict:
    """
    Costruisce un riferimento baseline comune nello stesso spazio [0,1] delle metriche.
    La baseline nel dominio variazioni e' sempre 0, quindi usa solo i range globali.
    """

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _range_key_bp(metric_key, band, ch):
        if getattr(cst, "NORM_POOL_CHANNELS_BY_BAND_RATIO", False):
            return ("bp", band)
        return (metric_key, "bp", band, ch)

    def _range_key_ratio(metric_key, ratio, ch):
        if getattr(cst, "NORM_POOL_CHANNELS_BY_BAND_RATIO", False):
            return ("ratio", ratio)
        return (metric_key, "ratio", ratio, ch)

    def _to01(v, vmin, vmax):  # <-- vmin/vmax qui sono in realtà mean/std quando NORM_TYPE="emotiv"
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
            case "emotiv":  # <-- AGGIUNGI QUESTO
                return EmotivScaler.sigmoid(float(v), mean=vmin, std=vmax)
            case _:
                raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")

    out = {
        "norm_type": cst.NORM_TYPE,
        "bp": {},
        "ratio": {},
    }

    for metric_key, bands in bands_by_metric.items():
        out["bp"].setdefault(metric_key, {})
        for band in bands:
            out["bp"][metric_key].setdefault(band, {})
            for ch in ("T7", "T8", "avg"):
                rng = global_range.get(_range_key_bp(metric_key, band, ch))
                baseline_value = 0.0
                baseline_norm = _to01(baseline_value, *rng) if rng else np.nan
                out["bp"][metric_key][band][ch] = {
                    "baseline": baseline_value,
                    "baseline_norm": baseline_norm,
                }

    for metric_key, ratios in ratios_by_metric.items():
        out["ratio"].setdefault(metric_key, {})
        for ratio in ratios:
            out["ratio"][metric_key].setdefault(ratio, {})
            for ch in ("T7", "T8", "avg"):
                rng = global_range.get(_range_key_ratio(metric_key, ratio, ch))
                baseline_value = 0.0
                baseline_norm = _to01(baseline_value, *rng) if rng else np.nan
                out["ratio"][metric_key][ratio][ch] = {
                    "baseline": baseline_value,
                    "baseline_norm": baseline_norm,
                }

    return out


