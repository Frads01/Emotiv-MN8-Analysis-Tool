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
        'stress': {'mean': np.nan, 'std': np.nan, 'median': np.nan, 'iqr': np.nan, 'min_val': np.nan,
                   'max_val': np.nan},
        'attention': {'mean': np.nan, 'std': np.nan, 'median': np.nan, 'iqr': np.nan, 'min_val': np.nan,
                      'max_val': np.nan},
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
        out[key]['min_val'] = float(np.min(vals))
        out[key]['max_val'] = float(np.max(vals))

    return out


def attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats):
    from ..features import Variations

    pm_timestamp = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)
    pm_sources = {
        'stress': {
            'raw': pd.to_numeric(pm_df_valid['PM.CognitiveStress.Raw'], errors='coerce').to_numpy(dtype=float),
            'emo_scaled': pd.to_numeric(pm_df_valid['PM.CognitiveStress.Scaled'], errors='coerce').to_numpy(
                dtype=float),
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

        baseline_median = float(pm_baseline_stats.get(pm_name, {}).get('median', np.nan))
        baseline_iqr = float(pm_baseline_stats.get(pm_name, {}).get('iqr', np.nan))

        for i, epoch in enumerate(metric_data):
            epoch_pm = epoch.setdefault('pm', {})
            epoch_pm_entry = epoch_pm.setdefault(pm_name, {})

            v_raw = raw_interp[i]
            epoch_pm_entry['raw'] = float(v_raw) if np.isfinite(v_raw) else np.nan

            # Calcolo variazione usando il motore unificato
            if np.isfinite(v_raw) and np.isfinite(baseline_median):
                epoch_pm_entry['raw_var'] = Variations().calculate_variation(
                    baseline_m=baseline_median,
                    current_value=v_raw,
                    baseline_s=baseline_iqr
                )
            else:
                epoch_pm_entry['raw_var'] = np.nan

            epoch_pm_entry['emo_scaled'] = float(emo_scaled_interp[i]) if np.isfinite(emo_scaled_interp[i]) else np.nan
            epoch_pm_entry['smooth'] = np.nan
            epoch_pm_entry['scaled'] = np.nan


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
        save_path (str): Directory base del soggetto (es. RESULTS/Sub49_...).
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
) -> dict:
    """
    Applica la winsorizzazione globale ai valori raw di tutte le metriche.
    I limiti (percentili) vengono calcolati su un pool globale per banda/ratio,
    coerentemente con la logica di pooling della normalizzazione.
    """
    if not getattr(cst, "WINSORIZE", False) or cst.GET_LOG_POWER:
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
        return str(name).startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'closed')}"

    # 1. Raccolta dati nel pool globale
    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline or task_name != chosen_baseline:
                continue
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        if _valid(bp.get(ch)):
                            pool[_get_pool_key(metric_key, "bp", band, ch)].append(bp[ch])
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        if _valid(rt.get(ch)):
                            pool[_get_pool_key(metric_key, "ratio", ratio, ch)].append(rt[ch])

                # PM (Winsorizzazione su RAW)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        rv = pm_vals.get("raw")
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
                    for ch in ("T7", "T8", "avg"):
                        lim = limits.get(_get_pool_key(metric_key, "bp", band, ch))
                        if lim is not None and _valid(bp.get(ch)):
                            bp[ch] = float(np.clip(bp[ch], lim[0], lim[1]))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        lim = limits.get(_get_pool_key(metric_key, "ratio", ratio, ch))
                        if lim is not None and _valid(rt.get(ch)):
                            rt[ch] = float(np.clip(rt[ch], lim[0], lim[1]))

                # PM (Clipping su RAW)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        lim = limits.get(("pm", pm_name))
                        if lim is not None and _valid(pm_vals.get("raw")):
                            pm_vals["raw"] = float(np.clip(pm_vals["raw"], lim[0], lim[1]))

    return all_task_metrics


def global_smoothing(all_task_metrics: dict, bands_by_metric: dict, ratios_by_metric: dict):
    """
    Applica lo smoothing a tutte le metriche di tutti i task.
    Lo smoothing viene applicato per singolo task (serie temporale contigua).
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

            # EEG Smoothing
            for band in bands:
                for ch in ("T7", "T8", "avg"):
                    vals = [e['variations']['bp'][band].get(ch) for e in metric_data]
                    if any(v is not None and not np.isnan(v) for v in vals):
                        smoothed = StdMetrics._smooth_data(pd.Series(vals))
                        for i, v in enumerate(smoothed):
                            metric_data[i]['variations']['bp'][band][ch] = float(v) if pd.notna(v) else np.nan

            for ratio in ratios:
                for ch in ("T7", "T8", "avg"):
                    vals = [e['variations']['ratio'][ratio].get(ch) for e in metric_data]
                    if any(v is not None and not np.isnan(v) for v in vals):
                        smoothed = StdMetrics._smooth_data(pd.Series(vals))
                        for i, v in enumerate(smoothed):
                            metric_data[i]['variations']['ratio'][ratio][ch] = float(v) if pd.notna(v) else np.nan

            # PM Smoothing (Unificato)
            for pm_name in ('stress', 'attention'):
                # 1. Smooth RAW (Input per Normalizzazione)
                vals_r = [e.get('pm', {}).get(pm_name, {}).get('raw') for e in metric_data]
                if any(v is not None and not np.isnan(v) for v in vals_r):
                    smoothed_r = StdMetrics._smooth_data(pd.Series(vals_r))
                    for i, v in enumerate(smoothed_r):
                        if 'pm' in metric_data[i] and pm_name in metric_data[i]['pm']:
                            metric_data[i]['pm'][pm_name]['raw'] = float(v) if pd.notna(v) else np.nan

                # 2. Smooth emo_scaled -> smooth (Per visualizzazione dato originale)
                vals_emo = [e.get('pm', {}).get(pm_name, {}).get('emo_scaled') for e in metric_data]
                if any(v is not None and not np.isnan(v) for v in vals_emo):
                    smoothed_emo = StdMetrics._smooth_data(pd.Series(vals_emo))
                    for i, v in enumerate(smoothed_emo):
                        if 'pm' in metric_data[i] and pm_name in metric_data[i]['pm']:
                            metric_data[i]['pm'][pm_name]['smooth'] = float(v) if pd.notna(v) else np.nan

    return all_task_metrics


def apply_global_processing_pipeline(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
):
    """
    Esegue la pipeline di processamento globale:
    1. Global Winsorization
    2. Smoothing
    3. Global Normalization
    """
    all_task_metrics = global_winsorization(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric
    )

    all_task_metrics = global_smoothing(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric
    )

    all_task_metrics, global_ranges = global_normalization(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
        source="raw"
    )

    return all_task_metrics, global_ranges


def global_robust_scaling(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
) -> tuple[dict, dict]:
    """
    Applica robust scaling globale: (x - median_global) / IQR_global.
    """
    from collections import defaultdict

    do_clip = bool(getattr(cst, "CLIP_OUTLIERS", False))
    clip_val = float(getattr(cst, "ROBUST_CLIP_IQR", 3.0))

    def _valid(v):
        return v is not None and not np.isnan(v)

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

    def _is_baseline_name(name):
        return str(name).startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'closed')}"

    global_raw_vals = defaultdict(list)
    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline or task_name != chosen_baseline:
                continue
        _push_metric_values(global_raw_vals, t_metrics)

    if include_baseline and baseline_metrics:
        _push_metric_values(global_raw_vals, baseline_metrics)

    scaled_stats = {}
    for k, vals in global_raw_vals.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        if iqr < 1e-9:
            iqr = 1.0
        scaled_stats[k] = {"median": float(med), "iqr": iqr}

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


def global_normalization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        source: str = "scaled",
) -> tuple[dict, dict]:
    """
    Normalizzazione 0-1 globale unificata per EEG e PM.
    """
    from collections import defaultdict

    if source not in ("scaled", "raw"):
        raise ValueError("source must be 'scaled' or 'raw'")

    suffix = "_scaled" if source == "scaled" else ""

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _is_baseline_name(name):
        return str(name).startswith("baseline_")

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _push_values(container, metric_pack):
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        k = _get_range_key(metric_key, "bp", band, ch)
                        v = bp.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v): container[k].append(float(v))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        k = _get_range_key(metric_key, "ratio", ratio, ch)
                        v = rt.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v): container[k].append(float(v))

                # PM (Normalizzazione su RAW)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        v = pm_vals.get("raw")
                        if _valid(v): container[("pm", pm_name)].append(float(v))

    # 1) Pool globale
    global_vals = defaultdict(list)
    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'closed')}"

    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline or task_name != chosen_baseline:
                continue
        _push_values(global_vals, t_metrics)

    if include_baseline and baseline_metrics:
        _push_values(global_vals, baseline_metrics)

    # 2) Ranges globali
    global_range = {}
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
                    for ch in ("T7", "T8", "avg"):
                        rng = global_range.get(_get_range_key(metric_key, "bp", band, ch))
                        bp[f"{ch}_norm"] = _to01(bp.get(f"{ch}{suffix}" if suffix else ch), *rng) if rng else np.nan
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        rng = global_range.get(_get_range_key(metric_key, "ratio", ratio, ch))
                        rt[f"{ch}_norm"] = _to01(rt.get(f"{ch}{suffix}" if suffix else ch), *rng) if rng else np.nan

                # PM -> scaled (Normalizzazione su RAW)
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        rng = global_range.get(("pm", pm_name))
                        pm_vals["scaled"] = _to01(pm_vals.get("raw"), *rng) if rng else np.nan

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
            for ch in ("T7", "T8", "avg"):
                rng_key = _get_range_key(metric_key, "bp", band, ch)
                rng = global_range_eeg.get(rng_key)

                stats = baseline_bp_stats.get(ch, {}).get(band)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                # EEG usa variazioni, quindi baseline_var = 0.0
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
            for ch in ("T7", "T8", "avg"):
                rng = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, ch))

                stats = baseline_ratio_stats.get(ch, {}).get(ratio)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["ratio"][metric_key][ratio][ch] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 3. PM (Normalizzazione su RAW)
    for pm_name in ('stress', 'attention'):
        rng = global_range_eeg.get(("pm", pm_name))

        stats = baseline_pm_stats.get(pm_name)
        raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

        # Mappa il valore raw della baseline nello spazio [0, 1]
        baseline_norm = _to01(raw_bl, *rng) if rng else np.nan

        out["pm"][pm_name] = {
            "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
            "baseline_norm": baseline_norm,
        }

    return out
    """
    Costruisce un riferimento baseline comune nello stesso spazio [0,1] delle metriche.
    Il campo 'baseline' contiene il valore grezzo originale (pre-variazione),
    mentre 'baseline_norm' è il valore 0.0 (baseline nel dominio variazioni) 
    normalizzato nel range globale [0,1].
    """
    global_range_eeg = global_ranges.get("eeg", {})
    global_range_pm = global_ranges.get("pm", {})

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
            for ch in ("T7", "T8", "avg"):
                rng_key = _get_range_key(metric_key, "bp", band, ch)
                rng = global_range_eeg.get(rng_key)

                # Valore grezzo originale (per debug/info)
                stats = baseline_bp_stats.get(ch, {}).get(band)
                if isinstance(stats, dict):
                    raw_bl = stats.get(bl_center_key, 0.0)
                    raw_rng = [stats.get('min_val', np.nan), stats.get('max_val', np.nan)]
                else:
                    raw_bl = 0.0
                    raw_rng = [np.nan, np.nan]

                # In dominio variazioni, la baseline è 0.0
                baseline_var = 0.0
                baseline_norm = _to01(baseline_var, *rng) if rng else np.nan

                out["bp"][metric_key][band][ch] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 2. Ratios
    for metric_key, ratios in ratios_by_metric.items():
        out["ratio"].setdefault(metric_key, {})
        for ratio in ratios:
            out["ratio"][metric_key].setdefault(ratio, {})
            for ch in ("T7", "T8", "avg"):
                rng = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, ch))

                # Valore grezzo originale
                stats = baseline_ratio_stats.get(ch, {}).get(ratio)
                if isinstance(stats, dict):
                    raw_bl = stats.get(bl_center_key, 0.0)
                    raw_rng = [stats.get('min_val', np.nan), stats.get('max_val', np.nan)]
                else:
                    raw_bl = 0.0
                    raw_rng = [np.nan, np.nan]

                baseline_var = 0.0
                baseline_norm = _to01(baseline_var, *rng) if rng else np.nan

                out["ratio"][metric_key][ratio][ch] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 3. PM
    for pm_name in ('stress', 'attention'):
        rng = global_range_pm.get(pm_name)

        # Valore grezzo originale
        stats = baseline_pm_stats.get(pm_name)
        if isinstance(stats, dict):
            raw_bl = stats.get(bl_center_key, 0.0)
            raw_rng = [stats.get('min_val', np.nan), stats.get('max_val', np.nan)]
        else:
            raw_bl = 0.0
            raw_rng = [np.nan, np.nan]

        baseline_var = 0.0
        baseline_norm = _to01(baseline_var, *rng) if rng else np.nan

        out["pm"][pm_name] = {
            "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
            "baseline_norm": baseline_norm,
        }

    return out


def compute_global_thresholds(all_task_metrics, baseline_ref=None):
    """
    Calcola le soglie globali per ogni metrica (banda/ratio) e canale (T7, T8, avg).
    Produce 4 punti di split per definire 4 livelli: Low, Normal, Moderate, High.

    Se cst.CREATE_THRESHOLDS_WITH_BASELINE è True, il punto 'Low' viene forzato
    al valore della mediana della baseline (normalizzata) e le restanti soglie
    venogno calcolate sui valori superiori ad essa.
    """
    from collections import defaultdict
    from sklearn.cluster import KMeans

    # Raccolta di tutti i valori per ogni combinazione (kind, name, ch)
    # kind: 'bp' o 'ratio'
    # name: nome della banda o del ratio
    # ch: T7, T8, avg
    data_pool = defaultdict(list)

    def _is_baseline_name(name):
        return str(name).startswith("baseline_")

    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            continue

        for metric_key, metric_data in t_metrics.items():
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get('variations', {})

                # Bandpowers
                bp_map = var.get('bp', {})
                for band_name, ch_map in bp_map.items():
                    for ch in ('T7', 'T8', 'avg'):
                        # Usa il valore normalizzato se disponibile, altrimenti raw
                        val = ch_map.get(f"{ch}_norm", ch_map.get(ch))
                        if val is not None and np.isfinite(val):
                            data_pool[('bp', band_name, ch)].append(float(val))

                # Ratios
                ratio_map = var.get('ratio', {})
                for ratio_name, ch_map in ratio_map.items():
                    for ch in ('T7', 'T8', 'avg'):
                        val = ch_map.get(f"{ch}_norm", ch_map.get(ch))
                        if val is not None and np.isfinite(val):
                            data_pool[('ratio', ratio_name, ch)].append(float(val))

    thresholds = {
        "mode": cst.THRESH_MODE,
        "bp": {},
        "ratio": {}
    }

    use_bl = getattr(cst, "CREATE_THRESHOLDS_WITH_BASELINE", False) and baseline_ref is not None

    for (kind, name, ch), values in data_pool.items():
        if len(values) < 4:  # Minimo campioni per avere senso
            continue

        # Estrazione riferimento baseline se richiesto
        bl_val = None
        if use_bl:
            # Cerchiamo il valore corretto nel dizionario nidificato
            # baseline_ref[kind][metric_key][name][ch]['baseline_norm']
            for m_key in baseline_ref.get(kind, {}):
                possible_val = baseline_ref[kind][m_key].get(name, {}).get(ch, {}).get("baseline_norm")
                if possible_val is not None:
                    bl_val = float(possible_val)
                    break

        # Se usiamo la baseline, filtriamo i valori per il calcolo degli step successivi
        calc_values = values
        use_bl_effective = False
        if use_bl and bl_val is not None:
            above_bl = [v for v in values if v > bl_val]
            if len(above_bl) >= 3:
                calc_values = above_bl
                use_bl_effective = True

        arr = np.asarray(calc_values).reshape(-1, 1)
        unique_vals = np.unique(calc_values)

        if unique_vals.size < 3:
            continue

        split_points = []
        # Calcoliamo 3 o 4 punti a seconda se abbiamo già il primo (baseline)
        n_clusters = 3 if use_bl_effective else 4
        percentiles = [33.3, 66.6, 100.0] if use_bl_effective else [12.5, 37.5, 62.5, 87.5]

        if cst.THRESH_MODE == "kmeans":
            km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            km.fit(arr)
            split_points = np.sort(km.cluster_centers_.ravel()).tolist()
        else:  # quartile/percentile
            pts = np.percentile(calc_values, percentiles)
            split_points = [float(p) for p in pts]

        if use_bl_effective:
            split_points = [bl_val] + split_points[:3]

        # Organizzazione risultati
        target_dict = thresholds[kind].setdefault(name, {})
        target_dict[ch] = {
            "low": split_points[0],
            "normal": split_points[1],
            "moderate": split_points[2],
            "high": split_points[3],
        }

    return thresholds


def save_processed_global(save_path, name_task, t_metrics):
    """
    Esporta i risultati processati (winsorizzati e smoothati) MA NON NORMALIZZATI.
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
                    # Prendiamo il valore processato (sovrascritto da winsor/smooth)
                    if ch in channels:
                        row[ch] = channels[ch]
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch in ("T7", "T8", "avg"):
                    if ch in channels:
                        row[ch] = channels[ch]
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
                    # Vogliamo salvare le variazioni percentuali processate (raw_var)
                    for f in ('raw', 'raw_var'):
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
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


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
