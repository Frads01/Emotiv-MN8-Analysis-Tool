# USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002

from tkinter import Tk, filedialog
from slugify import slugify
import copy
import os
import argparse
import shutil
import modules.features as features
import modules.metrics as metrics
import modules.processing as processing
import modules.CONSTANTS as cst
import glob

from modules.features.utils import _get_stats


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
    print("  Interpolazione epoche mancanti: SÌ")
    print("  Winsorization bandpower globale: SÌ (5%-95%)")
    print("  Smoothing dati: NO")

    # Calcoli
    print(f"\n{'METODI DI CALCOLO':^80}")
    print("-" * 80)
    print("  Potenza: assoluta con log-power esportata")
    print(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
    print("  Variazione: logaritmica (dB) rispetto alla baseline")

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
        tuple: (raw_path_csv, markers_path)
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

    # Rimuove la prima riga inutile e salva come .NOHEAD.csv
    nohead_path = raw_path_csv.replace(".pm.bp.csv", ".pm.bp.NOHEAD.csv")
    try:
        with open(raw_path_csv, 'r', encoding='utf-8') as f_in:
            lines = f_in.readlines()
        with open(nohead_path, 'w', encoding='utf-8') as f_out:
            f_out.writelines(lines[1:])
        print(f"File Emotiv senza intestazione salvato in: {nohead_path}")
    except Exception as e:
        print(f"Avviso: Impossibile creare il file NOHEAD: {e}")

    return raw_path_csv, markers_path


def split_epochs_list(epochs_list, info):
    """Return epochs overlapping one marker segment, with segment-relative timing."""
    tmin, tmax = info['tmin'], info['tmax']
    segment_start_unix = info['start_timestamp']
    split_list = []

    for epoch in epochs_list:
        window_start = epoch.get('tmin', epoch['start_timestamp_rel'])
        window_end = epoch.get('tmax', window_start + getattr(cst, 'EPOCH_SEC', 4.0))
        if window_end > tmin + 1e-5 and window_start < tmax - 1e-5:
            clamped_start = max(window_start, tmin)
            clamped_end = min(window_end, tmax)
            epoch_copy = copy.deepcopy(epoch)
            epoch_copy['start_timestamp_rel'] = round(clamped_start, 5)
            epoch_copy['tmin'] = round(clamped_start - tmin, 5)
            epoch_copy['tmax'] = round(clamped_end - tmin, 5)
            epoch_copy['start_timestamp'] = round(segment_start_unix + (clamped_start - tmin), 5)
            split_list.append(epoch_copy)

    for idx, epoch in enumerate(split_list):
        epoch['epoch_idx'] = idx
    return split_list


def recalculate_bp_stats(bp_list):
    """Recompute bandpower stats for a split segment."""
    if not bp_list:
        return {'T7': {}, 'T8': {}, 'avg': {}}

    bp_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    bands = list(bp_list[0]['bandpower']['T7'].keys())
    for ch in ['T7', 'T8', 'avg']:
        for band in bands:
            bp_stats[ch][band] = _get_stats([e['bandpower'][ch][band] for e in bp_list])
    return bp_stats


def recalculate_ratio_stats(ratio_list):
    """Recompute ratio stats for a split segment."""
    if not ratio_list:
        return {'T7': {}, 'T8': {}, 'avg': {}}

    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    ratios = list(ratio_list[0]['ratios'].keys())
    for ch in ['T7', 'T8', 'avg']:
        for ratio_name in ratios:
            vals = [
                e['ratios'][ratio_name][ch]
                for e in ratio_list
                if e['ratios'][ratio_name][ch] is not None
            ]
            ratio_stats[ch][ratio_name] = _get_stats(vals) if vals else None
    return ratio_stats


def recalculate_vars_stats(vars_list):
    """Recompute variation stats for a split segment."""
    if not vars_list:
        return {'bp': {'T7': {}, 'T8': {}, 'avg': {}}, 'ratio': {'T7': {}, 'T8': {}, 'avg': {}}}

    vars_stats = {
        'bp': {'T7': {}, 'T8': {}, 'avg': {}},
        'ratio': {'T7': {}, 'T8': {}, 'avg': {}},
    }
    bands = list(vars_list[0]['bp']['T7'].keys())
    ratios = list(vars_list[0]['ratio']['T7'].keys())
    for ch in ['T7', 'T8', 'avg']:
        for band in bands:
            vals = [e['bp'][ch][band] for e in vars_list]
            vars_stats['bp'][ch][band] = _get_stats(vals)
        for ratio_name in ratios:
            vals = [e['ratio'][ch][ratio_name] for e in vars_list]
            vars_stats['ratio'][ch][ratio_name] = _get_stats(vals)
    return vars_stats


def main(raw_path_csv=None):
    """
    Punto di ingresso principale dell'applicazione di analisi.
    Coordina il flusso di lavoro.
    """
    # 1. Loading and Initial Preprocessing
    raw_path_csv, markers_path = load_files(raw_path_csv=raw_path_csv)
    task_raw = processing.data_loader.DataManager.load_raw(raw_path_csv)
    markers = processing.data_loader.DataManager.load_markers(markers_path)
    pm_df_valid = processing.data_loader.DataManager.load_emotiv_context(raw_path_csv)

    record_name = os.path.basename(os.path.dirname(raw_path_csv))
    save_path = os.path.join("RESULTS", record_name)

    for path_to_clean in [os.path.join(save_path, 'ANALYSIS_RES'), os.path.join(save_path, 'baseline_reference')]:
        if os.path.exists(path_to_clean):
            shutil.rmtree(path_to_clean)
            print(f"Cleanup: removed old RESULTS in {path_to_clean}")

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
        info['pm_df'] = pm_df_valid

    # Rileva gli indici dei segmenti di tipo Baseline
    baseline_indices = [i for i, info in enumerate(infos_list) if "Baseline" in info.get('label', '')]
    num_baselines = len(baseline_indices)

    # Scelta della baseline applicando i criteri definiti
    if num_baselines == 0:
        # Requisito: "se non ce ne sono, lancia un errore."
        raise ValueError("Nessuna baseline trovata nei marker.")
    elif num_baselines == 1:
        # Requisito: "se ce n'è solo 1, prende l'unica presente, SEMPRE con index 0"
        selected_baseline_idx = baseline_indices[0]
    elif num_baselines == 2:
        # Requisito: "se ce ne sono 2, prende quella specificata in BASELINE_TYPE"
        if cst.BASELINE_TYPE.lower() == 'open':
            selected_baseline_idx = baseline_indices[0]
        else:
            selected_baseline_idx = baseline_indices[1]
    else:
        raise ValueError(f"Trovate troppe baseline ({num_baselines}). Massimo consentito: 2.")

    # Isola i task identificando i segmenti che non sono baseline
    task_indices = [i for i in range(len(infos_list)) if i not in baseline_indices]
    if not task_indices:
        raise ValueError("Nessun task trovato nei marker.")

    baseline = {'info': infos_list[selected_baseline_idx]}

    pm_baseline_closed_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline['info'])

    recording_start_ts = float(markers[0]['timestamp']) - float(markers[0]['latency'])

    full_info = {
        'label': 'Full_Record',
        'value': 'Full_Record',
        'marker_id': 'Full_Record',
        'tmin': cst.EPOCH_SEC,
        'tmax': cleaned_raw.times[-1],
        'tmin_win': 0.0,
        'tmax_win': cleaned_raw.times[-1],
        'start_timestamp': recording_start_ts + cst.EPOCH_SEC,
        'duration': cleaned_raw.times[-1],
        'pm_df': pm_df_valid,
        'pm_row_ctx': {
            'row0': 0,
            'counter': pm_df_valid['EEG.Counter'].to_numpy(),
            'timestamp': pm_df_valid['Timestamp'].to_numpy(),
        }
    }

    full_epochs = processing.data_loader.MNEProcessing.epoch_data(cleaned_raw, raw_path_csv, full_info)

    full_bp = features.calculate_bp_only(full_epochs, full_info)
    all_bp = features.global_winsorize_bands({"full": full_bp})
    full_bp = all_bp["full"]
    full_bp_stats, full_ratio, full_ratio_stats = features.calculate_ratios_and_stats(full_bp, full_info)

    bl_tmin, bl_tmax = baseline['info']['tmin'], baseline['info']['tmax']
    bl_bp_winsorized = [
        e for e in full_bp
        if bl_tmin - 0.00001 <= e['start_timestamp_rel'] <= bl_tmax + 0.00001
    ]
    bl_bp_s, bl_ratio_win, bl_ratio_s = features.calculate_ratios_and_stats(
        bl_bp_winsorized,
        baseline['info'],
    )

    BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s
    PM_BL_STATS = pm_baseline_closed_stats

    full_vars, full_vars_stats = features.calculate_task_variations_from_baseline(
        BL_BP_STATS,
        BL_RATIO_STATS,
        full_bp, full_ratio
    )

    metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
    full_metrics = metric_obj.calculate_raw_metrics(full_vars)
    metrics.attach_pm_to_metrics(full_metrics, pm_df_valid, PM_BL_STATS)

    bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
    ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}
    all_task_metrics_full = {"full": full_metrics}

    all_task_metrics_full, global_range = metrics.apply_global_processing_pipeline(
        all_task_metrics=all_task_metrics_full,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=None,
    )
    full_metrics_processed = all_task_metrics_full["full"]

    baseline_reference_norm = metrics.normalize_baseline_reference(
        baseline_bp_stats=BL_BP_STATS,
        baseline_ratio_stats=BL_RATIO_STATS,
        baseline_pm_stats=PM_BL_STATS,
        global_ranges=global_range,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
    )

    analysis_res_path = os.path.join(save_path, 'ANALYSIS_RES')
    full_record_path = os.path.join(save_path, 'FULL_RECORD')
    task_record_path = os.path.join(save_path, 'TASK_RECORD')
    baseline_ref_path = os.path.join(save_path, 'baseline_reference')
    for path_to_clean in [analysis_res_path, full_record_path, task_record_path, baseline_ref_path]:
        if os.path.exists(path_to_clean):
            shutil.rmtree(path_to_clean)
            print(f"Cleanup: removed old RESULTS in {path_to_clean}")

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
    metrics.save_task_results(
        full_record_path, "full_record",
        full_bp, full_bp_stats,
        full_ratio, full_ratio_stats,
        full_vars, full_vars_stats,
        full_metrics_processed
    )


    metrics.save_processed_global(full_record_path, "full_record", full_metrics_processed)
    metrics.save_norm_global(full_record_path, "full_record", full_metrics_processed)

    for info in infos_list:
        label = info['label']
        is_baseline = "Baseline" in label
        name_seg = "baseline" if is_baseline else slugify(label)

        seg_bp = split_epochs_list(full_bp, info)
        seg_ratio = split_epochs_list(full_ratio, info)
        seg_vars = split_epochs_list(full_vars, info)

        seg_bp_stats = recalculate_bp_stats(seg_bp)
        seg_ratio_stats = recalculate_ratio_stats(seg_ratio)
        seg_vars_stats = recalculate_vars_stats(seg_vars)

        seg_metrics = {}
        for metric_key, epochs_list in full_metrics_processed.items():
            seg_metrics[metric_key] = split_epochs_list(epochs_list, info)

        if is_baseline:
            for name, data, subfolder in [
                (f"baseline_bp", seg_bp, "baseline/bp"),
                (f"baseline_bp_stats", seg_bp_stats, "baseline/bp"),
                (f"baseline_ratio", seg_ratio, "baseline/ratio"),
                (f"baseline_ratio_stats", seg_ratio_stats, "baseline/ratio"),
                (f"baseline_variations", seg_vars, "baseline/variations"),
                (f"baseline_variations_stats", seg_vars_stats, "baseline/variations"),
            ]:
                metrics.save_data_to_file(task_record_path, subfolder, name, data, "json")
                metrics.save_data_to_file(task_record_path, subfolder, name, data, "csv")
        else:
            metrics.save_task_results(
                task_record_path, name_seg,
                seg_bp, seg_bp_stats,
                seg_ratio, seg_ratio_stats,
                seg_vars, seg_vars_stats,
                seg_metrics
            )
        metrics.save_processed_global(task_record_path, name_seg, seg_metrics)
        metrics.save_norm_global(task_record_path, name_seg, seg_metrics)
        print(f"  Export split and processed/norm saved to TASK_RECORD for: {name_seg}")

    print_settings_summary()
    return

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
