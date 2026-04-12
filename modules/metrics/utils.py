from . import *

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
        pd.json_normalize(data).to_csv(full_path, index=False)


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
            # Manteniamo il nome storico per compatibilita` con loader/thresholds
            vname = f"{idx}_{name_task}_{fname}"
            save_data_to_file(save_path, folder, vname, raw_data, "json")
            save_data_to_file(save_path, folder, vname, raw_data, "csv")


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
                    for ch in ("T7", "T8"):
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
                    for ch in ("T7", "T8"):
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
                    for ch in ("T7", "T8"):
                        k = (metric_key, "bp", band, ch)
                        v = bp.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v):
                            container[k].append(float(v))

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        k = (metric_key, "ratio", ratio, ch)
                        v = rt.get(f"{ch}{suffix}" if suffix else ch)
                        if _valid(v):
                            container[k].append(float(v))

    # 1) Raccoglie valori globali dal source scelto
    global_vals = defaultdict(list)
    for _, t_metrics in all_task_metrics.items():
        _push_metric_values(global_vals, t_metrics)
    if baseline_metrics:
        _push_metric_values(global_vals, baseline_metrics)

    # 2) Min/max globali
    global_range = {}
    for k, vals in global_vals.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        global_range[k] = (float(arr.min()), float(arr.max()))

    # 3) Applica *_norm_global ai task
    def _to01(v, vmin, vmax):
        if not _valid(v):
            return np.nan
        bound = max(abs(vmin), abs(vmax))
        if bound < 1e-12:
            return 0.5
        return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))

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
                    for ch in ("T7", "T8"):
                        src = f"{ch}{suffix}" if suffix else ch
                        rng = global_range.get((metric_key, "bp", band, ch))
                        bp[f"{ch}_scaled"] = _to01(bp.get(src), *rng) if rng else np.nan

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        src = f"{ch}{suffix}" if suffix else ch
                        rng = global_range.get((metric_key, "ratio", ratio, ch))
                        rt[f"{ch}_scaled"] = _to01(rt.get(src), *rng) if rng else np.nan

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
                for ch in ("T7", "T8"):
                    k = f"{ch}_scaled"
                    if k in channels:
                        row[ch] = channels[k]
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch in ("T7", "T8", "avg"):
                    k = f"{ch}_scaled"
                    if k in channels:
                        row[ch] = channels[k]
                if row:
                    out_var["ratio"][ratio] = row

            filtered_data.append({**epoch, "variations": out_var})

        vname = f"{idx}_{name_task}_{fname}_norm"
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")
