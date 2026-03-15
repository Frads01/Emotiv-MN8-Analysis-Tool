from . import *

def load_emotiv_pm(path):
    """Carica il file Performance StdMetrics di Emotiv (.pm.bp.csv)."""
    emotiv_rec = pandas.read_csv(path, header=1)
    pm_columns = [col for col in emotiv_rec.columns if "PM." in col or "Timestamp" in col]
    pms = emotiv_rec[pm_columns].to_dict(orient='records')
    return pms


def save_data_to_file(save_path, subfolder, var_name, data, ext='csv'):
    """
    Salva un singolo file (JSON o CSV) nella struttura di cartelle.

        <save_path>/ANALYSIS_RES/<subfolder>/<var_name>.<ext>

    Parametri
    ----------
    save_path  : directory base del soggetto (es. percorso cartella sessione)
    subfolder  : percorso relativo sotto ANALYSIS_RES (es. "stroop/bp")
    var_name   : nome file senza estensione
    data       : dict, list of dicts, o DataFrame
    ext        : 'json' | 'csv'
    """
    path = os.path.join(os.getcwd(), save_path, 'ANALYSIS_RES', subfolder)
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
    Salva tutti i risultati di un task nella struttura a cartelle:

        ANALYSIS_RES/<name_task>/
            bp/
                <name_task>_bp.json / .csv
                <name_task>_bp_stats.json / .csv
            ratio/
                <name_task>_ratio.json / .csv
                <name_task>_ratio_stats.json / .csv
            variations/
                <name_task>_variations.json / .csv
                <name_task>_variations_stats.json / .csv
            load/
                <name_task>_load.json / .csv          ← robust-scaled (IQR)
                <name_task>_load_norm.json / .csv     ← normalizzato [0,1]
            stress/
                <name_task>_stress.json / .csv
                <name_task>_stress_norm.json / .csv
            att/
                <name_task>_att.json / .csv
                <name_task>_att_norm.json / .csv

    Parametri
    ----------
    save_path  : directory base del soggetto
    name_task  : slug del task (es. 'stroop', 'sart')
    t_metrics  : dict prodotto da StdMetrics.calculate_metrics()
                 chiavi '<key>' (robust-scaled) e '<key>_norm' ([0,1])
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

    # --- Metriche cognitive (per metrica: robust + norm per-task) ---
    # Struttura: ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>[_norm].csv
    # Nota: _norm_global viene salvato separatamente da save_norm_global(),
    #       chiamata in MAIN dopo normalize_global() su tutti i task.
    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx   = mcfg['idx']
        fname = mcfg['fname']
        folder = f"{name_task}/{idx}_{fname}"

        scaled_data = t_metrics.get(metric_key)
        if scaled_data is not None:
            vname = f"{idx}_{name_task}_{fname}"
            save_data_to_file(save_path, folder, vname, scaled_data, "json")
            save_data_to_file(save_path, folder, vname, scaled_data, "csv")

        norm_data = t_metrics.get(f"{metric_key}_norm")
        if norm_data is not None:
            vname_norm = f"{idx}_{name_task}_{fname}_norm"
            save_data_to_file(save_path, folder, vname_norm, norm_data, "json")
            save_data_to_file(save_path, folder, vname_norm, norm_data, "csv")


def normalize_global(all_task_metrics: dict, bands_by_metric: dict, ratios_by_metric: dict) -> dict:
    """
    Normalizzazione [0,1] globale su tutti i task per confronto con Emotiv PM / reti.

    Usa min/max calcolati sull'insieme di tutti i valori robust-scaled di tutti i task,
    per ogni combinazione (metric_key, band/ratio, channel).
    Produce chiavi '_norm_global' senza modificare '_norm' (per-task) esistente.

    Parametri
    ----------
    all_task_metrics : { name_task: t_metrics_dict, ... }
        t_metrics_dict è il dict restituito da StdMetrics.calculate_metrics().
        Ogni metrica ha chiave '<key>' (robust) e '<key>_norm' (per-task).

    bands_by_metric  : { metric_key: [band, ...], ... }
    ratios_by_metric : { metric_key: [ratio, ...], ... }
        Specifica quali bande/ratio appartengono a ciascuna metrica cognitiva.
        Tipicamente letti da cst.METRICS_CONFIG.

    Ritorna
    -------
    all_task_metrics con chiavi '_norm_global' aggiunte in-place per ogni epoca.
    Restituisce anche il dizionario dei range globali per logging/debug:
        { (metric_key, 'bp', band, ch): (vmin, vmax), ... }
    """
    _src = '_robust' if getattr(cst, 'IS_ROBUST_SCALING', False) else ''

    def _get(d, ch):
        return d.get(f'{ch}{_src}' if _src else ch)

    # ── Passo 1: raccolta di tutti i valori robust per ogni (metrica, tipo, chiave, canale) ──
    # Struttura: global_vals[(metric_key, 'bp'|'ratio', key, ch)] = [val, val, ...]

    from collections import defaultdict
    global_vals = defaultdict(list)

    for name_task, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue
            for epoch in metric_data:
                var = epoch.get('variations', {})
                for band in bands:
                    bp = var.get('bp', {}).get(band, {})
                    for ch in ('T7', 'T8'):
                        v = _get(bp, ch)
                        if v is not None and not np.isnan(v):
                            global_vals[(metric_key, 'bp', band, ch)].append(v)
                for ratio in ratios:
                    rt = var.get('ratio', {}).get(ratio, {})
                    for ch in ('T7', 'T8', 'avg'):
                        v = _get(rt, ch)
                        if v is not None and not np.isnan(v):
                            global_vals[(metric_key, 'ratio', ratio, ch)].append(v)

    # ── Passo 2: calcola min/max globale per ogni chiave ──────────────────────────────
    global_range = {}
    for key, vals in global_vals.items():
        arr = np.array(vals)
        vmin, vmax = float(arr.min()), float(arr.max())
        global_range[key] = (vmin, vmax)

    # ── Passo 3: applica normalizzazione in-place ─────────────────────────────────────
    def _g01(v, vmin, vmax):
        if v is None or np.isnan(v):
            return np.nan
        if vmax - vmin < 1e-12:
            return 0.5
        return float(np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0))

    for name_task, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue
            for epoch in metric_data:
                var = epoch.get('variations', {})
                for band in bands:
                    bp = var.get('bp', {}).get(band, {})
                    for ch in ('T7', 'T8'):
                        rng = global_range.get((metric_key, 'bp', band, ch))
                        if rng:
                            bp[f'{ch}_norm_global'] = _g01(_get(bp, ch), *rng)
                for ratio in ratios:
                    rt = var.get('ratio', {}).get(ratio, {})
                    for ch in ('T7', 'T8', 'avg'):
                        rng = global_range.get((metric_key, 'ratio', ratio, ch))
                        if rng:
                            rt[f'{ch}_norm_global'] = _g01(_get(rt, ch), *rng)

    return all_task_metrics, global_range


def save_norm_global(save_path, name_task, t_metrics):
    """
    Salva i file _norm_global per un task (chiamata dopo normalize_global).

        ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>_norm_global.json / .csv
    """
    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx    = mcfg['idx']
        fname  = mcfg['fname']
        folder = f"{name_task}/{idx}_{fname}"
        data   = t_metrics.get(metric_key)
        if data is not None:
            vname = f"{idx}_{name_task}_{fname}_norm_global"
            save_data_to_file(save_path, folder, vname, data, "json")
            save_data_to_file(save_path, folder, vname, data, "csv")