# USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002

from tkinter import Tk, filedialog
from slugify import slugify
import os
import argparse
import json
import numpy as np
from sklearn.cluster import KMeans
import modules.features as features
import modules.metrics as metrics
import modules.processing as processing
import modules.CONSTANTS as cst
import glob


def print_settings_summary():
    """
    Stampa un riepilogo dei parametri di configurazione e dei settings principali
    utilizzati durante l'esecuzione dell'analisi EEG (frequenze, epoche, baseline,
    filtri, preprocessing e metriche cognitive).
    """
    print("\n" + "="*80)
    print(" RIEPILOGO SETTINGS UTILIZZATI ".center(80, "="))
    print("="*80)

    # Parametri di acquisizione
    print(f"\n{'ACQUISIZIONE E CAMPIONAMENTO':^80}")
    print("-" * 80)
    print(f"  Frequenza campionamento: {cst.SAMPLING_FREQ_HZ} Hz")
    print(f"  Canali EEG: {list(cst.CHANS_ENUM.keys())}")

    # Parametri epoching
    print(f"\n{'EPOCHING':^80}")
    print("-" * 80)
    print(f"  Durata epoca: {cst.EPOCH_SEC} s ({cst.EPOCH_SAMPLES} campioni)")
    print(f"  Step epoca: {cst.STEP_SEC} s ({cst.STEP_SAMPLES} campioni)")
    print(f"  Overlap: {cst.OVERLAP_SEC} s ({cst.OVERLAP_SAMPLES} campioni)")
    print(f"  Soglia reiezione: {cst.REJECT_VOLT_V * 1e6:.1f} µV")

    # Baseline
    print(f"\n{'BASELINE':^80}")
    print("-" * 80)
    print(f"  Tipo baseline: {cst.BASELINE_TYPE.upper()}")
    print(f"  Offset inizio: {cst.BASELINE_START_OFFSET} s")
    print(f"  Offset fine: {cst.BASELINE_END_OFFSET} s")

    # Bande di frequenza
    print(f"\n{'BANDE DI FREQUENZA':^80}")
    print("-" * 80)
    for band, (low, high) in cst.BANDS.items():
        print(f"  {band:10s}: {low:5.1f} - {high:5.1f} Hz")
    print(f"  Range totale: {cst.FREQ_RANGE[0]} - {cst.FREQ_RANGE[1]} Hz")

    # Ratios
    print(f"\n{'RATIOS':^80}")
    print("-" * 80)
    for ratio_name, bands in cst.RATIOS.items():
        print(f"  {ratio_name.upper():5s}: {' / '.join(bands)}")

    # Filtraggio
    print(f"\n{'FILTRAGGIO':^80}")
    print("-" * 80)
    print(f"  Passa-alto: {cst.HIGHPASS_FREQ_HZ} Hz")
    print(f"  Passa-basso: {cst.LOWPASS_FREQ_HZ} Hz")
    print(f"  Notch: {', '.join(map(str, cst.NOTCH_FREQ_HZ))} Hz")
    # print(f"  Ordine Butterworth: {cst.BUTTER_ORDER}")

    # Preprocessing
    print(f"\n{'PREPROCESSING':^80}")
    print("-" * 80)
    print(f"  Interpolazione epoche mancanti: {'SÌ' if cst.INTERPOLATE_MISSING_EPOCHS else 'NO'}")
    print(f"  Robust scaling (IQR baseline): SÌ")
    print(f"    → Clip: {'SÌ' if cst.CLIP_DATA else 'NO'}")
    if cst.CLIP_DATA:
        print(f"    → Clip 0-100%")
    print(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
    if cst.SMOOTH_DATA:
        print(f"    → Metodo: {cst.SMOOTH_MODE}")
        print(f"    → Finestra: {cst.SMOOTH_WIN_LEN_SECS} s ({cst.SMOOTH_WIN_LEN_EPOCS} epoche)")

    # Calcoli
    print(f"\n{'METODI DI CALCOLO':^80}")
    print("-" * 80)
    print(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.GET_RELATIVE_POWER else 'NO'}")
    print(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
    print(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
    print(f"  Variazione con LOG : {'SÌ' if cst.USE_LOG_FOR_VARIATION else 'NO'}")

    # Metriche cognitive
    print(f"\n{'METRICHE COGNITIVE':^80}")
    print("-" * 80)
    for metric, config in cst.METRICS_CONFIG.items():
        print(f"  {config['label']}:")
        print(f"    Bande: {', '.join(config['bands'])}")
        print(f"    Ratios: {', '.join(config['ratios'])}")

    print("\n" + "="*80 + "\n")


def load_files(raw_path_csv=None):
    """
    Seleziona il CSV della registrazione EEG e identifica automaticamente:
    - file marker (*_intervalMarker.csv)
    - file Emotiv PM (*.pm.bp.csv)

    Returns:
        tuple: (raw_path_csv, markers_path, emotiv_path)
    """
    if raw_path_csv is None:
        root = Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        print("Select raw EEG CSV file: ", end="")
        raw_path_csv = filedialog.askopenfilename(
            title="Select Raw EEG CSV",
            filetypes=[("CSV files", "*.csv")]
        )
        if not raw_path_csv:
            raise ValueError("Raw EEG CSV file is required")

    raw_name = os.path.basename(raw_path_csv)
    if not raw_name.endswith(".pm.bp.csv"):
        raise ValueError("Selected CSV is not a raw EEG file. Select the recording CSV.")
    print(f"{raw_path_csv}")

    base_dir = os.path.dirname(raw_path_csv)

    marker_candidates = glob.glob(os.path.join(base_dir, "*_intervalMarker.csv"))
    if not marker_candidates:
        raise FileNotFoundError(f"No *_intervalMarker.csv found in: {base_dir}")
    if len(marker_candidates) > 1:
        print(f"[WARNING] Multiple marker files found, using first: {marker_candidates[0]}")
    markers_path = marker_candidates[0]
    print(f"Markers auto-detected: {markers_path}")

    return raw_path_csv, markers_path


def compute_global_ratio_thresholds(all_task_metrics):
    """Calcola soglie globali Low/Medium/High usando tutte le ratio avg normalizzate dei task."""
    values = []

    for task_name, t_metrics in all_task_metrics.items():
        if str(task_name).startswith('baseline_'):
            continue

        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue

            ratio_names = mcfg.get('ratios', [])
            for epoch in metric_data:
                var = epoch.get('variations', {})
                ratio_map = var.get('ratio', {})

                for ratio_name in ratio_names:
                    ratio_data = ratio_map.get(ratio_name, {})
                    value = ratio_data.get('avg_norm', ratio_data.get('avg'))
                    if value is None:
                        continue

                    value = float(value)
                    if np.isfinite(value):
                        values.append(value)

    if len(values) < 3:
        return None

    unique_vals = np.unique(values)
    if unique_vals.size < 3:
        return None

    value_span = float(np.max(values)) - float(np.min(values))
    if value_span <= np.finfo(float).eps:
        return None

    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    km.fit(np.asarray(values, dtype=float).reshape(-1, 1))
    centers = np.sort(km.cluster_centers_.ravel())

    return {
        "low_medium": float((centers[0] + centers[1]) / 2.0),
        "medium_high": float((centers[1] + centers[2]) / 2.0),
        "n_values": int(len(values)),
    }


def main(raw_path_csv=None):
    """
    Punto di ingresso principale dell'applicazione di analisi.
    Coordina il flusso di lavoro:
    1. Caricamento dati e preprocessing iniziale (filtraggio MNE).
    2. Suddivisione della registrazione in segmenti (Baseline Open/Closed e Task).
    3. Calcolo delle potenze di banda (BP) e dei ratio per le baseline.
    4. Loop sui task: calcolo variazioni dalla baseline, calcolo metriche cognitive,
       smoothing, scaling robusto e salvataggio risultati per-task.
    5. Calcolo delle soglie adattive.
    6. Normalizzazione globale cross-task dei risultati per il confronto statistico.
    7. Stampa del riepilogo finale.
    """
    # 1. Loading and Initial Preprocessing
    raw_path_csv, markers_path = load_files(raw_path_csv=raw_path_csv)
    task_raw = processing.data_loader.DataManager.load_raw(raw_path_csv)
    markers = processing.data_loader.DataManager.load_markers(markers_path)
    pm_df_valid = processing.data_loader.DataManager.load_pm_counter_context(raw_path_csv)

    record_name = os.path.basename(os.path.dirname(raw_path_csv))
    save_path = os.path.join("results", record_name)
    
    # Cleanup all'inizio: rimuove i vecchi risultati se presenti
    analysis_res_path = os.path.join(save_path, 'ANALYSIS_RES')
    if os.path.exists(analysis_res_path):
        import shutil
        shutil.rmtree(analysis_res_path)
        print(f"Cleanup: removed old results in {analysis_res_path}")

    # Filter and montage setup (includes EEG + Performance StdMetrics)
    cleaned_raw = processing.mne_processing.MNEProcessing.filter(task_raw)
    cleaned_raw = processing.mne_processing.MNEProcessing.remove_dc(cleaned_raw)
    infos_list, cleaned_raws_list = processing.data_loader.DataManager.split_record(cleaned_raw, markers)

    pm_counter_arr = pm_df_valid['EEG.Counter'].to_numpy()
    pm_timestamp_arr = pm_df_valid['Timestamp'].to_numpy()

    for info in infos_list:
        candidates_idx = pm_df_valid.index[pm_df_valid['Timestamp'] >= float(info['start_timestamp'])]
        if len(candidates_idx) == 0:
            raise ValueError(f"No PM row found for segment start_timestamp={info['start_timestamp']}")

        info['pm_row_ctx'] = {
            'row0': int(candidates_idx[0]),
            'counter': pm_counter_arr,
            'timestamp': pm_timestamp_arr,
        }

    if len(cleaned_raws_list) <= 2:
        raise ValueError("Insufficient segments. Required: Open Baseline, Closed Baseline, Tasks.")

    # 2. Segment Processing (Baselines and Tasks)
    cleaned_epochs_list = [processing.data_loader.MNEProcessing.epoch_data(seg) for seg in cleaned_raws_list]

    all_task_metrics = {}

    # Baseline processing
    baseline_open = {
        'info': infos_list[0],
        'raw': cleaned_raws_list[0],
        'epochs': cleaned_epochs_list[0]
    }

    baseline_closed = {
        'info': infos_list[1],
        'raw': cleaned_raws_list[1],
        'epochs': cleaned_epochs_list[1]
    }

    pm_baseline_open_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline_open['info'])
    pm_baseline_closed_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline_closed['info'])

    blo_bp, blo_bp_s, blo_ratio, blo_ratio_s = features.calculate_task_data(
        baseline_open['epochs'], baseline_open['info']
    )
    blc_bp, blc_bp_s, blc_ratio, blc_ratio_s = features.calculate_task_data(
        baseline_closed['epochs'], baseline_closed['info']
    )

    blo_vars, blo_vars_s = features.calculate_task_variations_from_baseline(
        blo_bp_s,
        blo_ratio_s,
        blo_bp, blo_ratio,
    )
    blc_vars, blc_vars_s = features.calculate_task_variations_from_baseline(
        blc_bp_s,
        blc_ratio_s,
        blc_bp, blc_ratio,
    )

    blo_metrics = metrics.StdMetrics(blo_bp_s, blo_ratio_s).calculate_raw_metrics(blo_vars)
    blc_metrics = metrics.StdMetrics(blc_bp_s, blc_ratio_s).calculate_raw_metrics(blc_vars)

    metrics.attach_pm_to_metrics(blo_metrics, pm_df_valid, pm_baseline_open_stats)
    metrics.attach_pm_to_metrics(blc_metrics, pm_df_valid, pm_baseline_closed_stats)

    BL_BP_STATS, BL_RATIO_STATS = blc_bp_s, blc_ratio_s
    match cst.BASELINE_TYPE:
        case "open":
            BL_BP_STATS, BL_RATIO_STATS = blo_bp_s, blo_ratio_s
        case "closed" | _:
            BL_BP_STATS, BL_RATIO_STATS = blc_bp_s, blc_ratio_s

    metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
    PM_BL_STATS = pm_baseline_closed_stats
    match cst.BASELINE_TYPE:
        case "open":
            PM_BL_STATS = pm_baseline_open_stats
        case "closed" | _:
            PM_BL_STATS = pm_baseline_closed_stats

    for base_name, bp, bp_s, ratio, ratio_s, vars_data, vars_s, base_metrics in [
        ("baseline_open", blo_bp, blo_bp_s, blo_ratio, blo_ratio_s, blo_vars, blo_vars_s, blo_metrics),
        ("baseline_closed", blc_bp, blc_bp_s, blc_ratio, blc_ratio_s, blc_vars, blc_vars_s, blc_metrics),
    ]:
        for name, data, subfolder in [
            (f"{base_name}_bp", bp, f"{base_name}/bp"),
            (f"{base_name}_bp_stats", bp_s, f"{base_name}/bp"),
            (f"{base_name}_ratio", ratio, f"{base_name}/ratio"),
            (f"{base_name}_ratio_stats", ratio_s, f"{base_name}/ratio"),
            (f"{base_name}_variations", vars_data, f"{base_name}/variations"),
            (f"{base_name}_variations_stats", vars_s, f"{base_name}/variations"),
        ]:
            metrics.save_data_to_file(save_path, subfolder, name, data, "json")
            metrics.save_data_to_file(save_path, subfolder, name, data, "csv")

        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            idx = mcfg['idx']
            fname = mcfg['fname']
            folder = f"{base_name}/{idx}_{fname}"

            raw_data = base_metrics.get(metric_key)
            if raw_data is not None:
                vname = f"{idx}_{base_name}_{fname}"
                raw_data_filtered = metrics.filter_metric_pm_fields_for_raw(raw_data)
                metrics.save_data_to_file(save_path, folder, vname, raw_data_filtered, "json")
                metrics.save_data_to_file(save_path, folder, vname, raw_data_filtered, "csv")

    # 3. Task Loop
       # { name_task: t_metrics } — usato per normalizzazione globale

    for idx, (info, raw, epochs) in enumerate(zip(infos_list[2:], cleaned_raws_list[2:], cleaned_epochs_list[2:])):
        name_task = f"{slugify(info['label'])}"
        print(f"\n---- Processing {info['label']} ----")

        t_bp, t_bp_stats, t_ratio, t_ratio_stats = features.calculate_task_data(epochs, info)
        t_vars, t_vars_stats = features.calculate_task_variations_from_baseline(
            BL_BP_STATS,
            BL_RATIO_STATS,
            t_bp, t_ratio
        )

        t_metrics = metric_obj.calculate_raw_metrics(t_vars)
        metrics.attach_pm_to_metrics(t_metrics, pm_df_valid, PM_BL_STATS)

        metrics.save_task_results(
            save_path, name_task,
            t_bp, t_bp_stats,
            t_ratio, t_ratio_stats,
            t_vars, t_vars_stats,
            t_metrics
        )

        all_task_metrics[name_task] = t_metrics
        print(f"Export completed for: {name_task}")

    # 5. Robust scaling globale + normalizzazione globale [0,1]
    print("\n---- Global normalization ----")

    bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
    ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

    # Include anche le baseline nel pool globale per produrre i rispettivi file *_norm.
    all_task_metrics["baseline_open"] = blo_metrics
    all_task_metrics["baseline_closed"] = blc_metrics
    baseline_metrics = None

    # 5.1 robust scaling globale
    # all_task_metrics, _ = metrics.global_robust_scaling(
    #     all_task_metrics=all_task_metrics,
    #     bands_by_metric=bands_by_metric,
    #     ratios_by_metric=ratios_by_metric,
    #     baseline_metrics=baseline_metrics,
    # )

    # 5.2 normalizzazione globale 0-1
    all_task_metrics, global_range = metrics.global_normalize_01(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
        source="raw",
    )
    metrics.normalize_pm_scaled_global(all_task_metrics)

    baseline_reference_norm = metrics.normalize_baseline_reference_01(
        baseline_bp_stats=BL_BP_STATS,
        baseline_ratio_stats=BL_RATIO_STATS,
        global_range=global_range,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
    )
    metrics.save_data_to_file(
        save_path,
        "baseline_reference",
        "baseline_reference_norm",
        baseline_reference_norm,
        "json",
    )
    metrics.save_data_to_file(
        save_path,
        "baseline_reference",
        "baseline_reference_norm",
        baseline_reference_norm,
        "csv",
    )

    global_ratio_thresholds = compute_global_ratio_thresholds(all_task_metrics)
    if global_ratio_thresholds is not None:
        thresholds_path = os.path.join(save_path, 'ANALYSIS_RES', 'global_ratio_thresholds.json')
        os.makedirs(os.path.dirname(thresholds_path), exist_ok=True)
        with open(thresholds_path, 'w', encoding='utf-8') as f:
            json.dump(global_ratio_thresholds, f, indent=4)
        print(f"Global ratio thresholds saved: {thresholds_path}")
    else:
        print("[WARNING] Global ratio thresholds not computed (not enough valid values).")

    # 5.3 salvataggio norm
    for name_task, t_metrics in all_task_metrics.items():
        metrics.save_norm_global(save_path, name_task, t_metrics)
        print(f"  norm saved: {name_task}")
    # Stampa riepilogo settings alla fine
    print_settings_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EEG analysis pipeline")
    parser.add_argument(
        "--raw-path",
        dest="raw_path",
        default=None,
        help="Percorso assoluto del file .pm.bp.csv da processare"
    )
    args = parser.parse_args()
    main(raw_path_csv=args.raw_path)
