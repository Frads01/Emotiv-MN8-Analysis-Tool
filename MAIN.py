# USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002

from tkinter import Tk, filedialog
from slugify import slugify
from contextlib import contextmanager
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


def _refresh_derived_epoch_constants():
    """Aggiorna le costanti derivate quando cambiano EPOCH_SEC/STEP_SEC a runtime."""
    cst.OVERLAP_SEC = cst.EPOCH_SEC - cst.STEP_SEC
    cst.EPOCH_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.EPOCH_SEC)
    cst.STEP_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.STEP_SEC)
    cst.OVERLAP_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.OVERLAP_SEC)
    cst.FILTER_WINLEN_EPOCH = max(1, int(cst.FILTER_WINLEN_SEC / cst.STEP_SEC))


@contextmanager
def temporary_processing_settings(**overrides):
    """Applica temporaneamente un profilo di processamento senza contaminare gli altri rami."""
    keys = set(overrides) | {
        "OVERLAP_SEC",
        "EPOCH_SAMPLES",
        "STEP_SAMPLES",
        "OVERLAP_SAMPLES",
        "FILTER_WINLEN_EPOCH",
    }
    previous = {key: getattr(cst, key) for key in keys if hasattr(cst, key)}

    try:
        for key, value in overrides.items():
            setattr(cst, key, value)
        _refresh_derived_epoch_constants()
        yield
    finally:
        for key, value in previous.items():
            setattr(cst, key, value)
        _refresh_derived_epoch_constants()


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
    print(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
    if cst.SMOOTH_DATA:
        print(f"    → Metodo: {cst.FILTER_TYPE}")
        print(f"    → Finestra: {cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)")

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
            import shutil
            shutil.rmtree(path_to_clean)
            print(f"Cleanup: removed old RESULTS in {path_to_clean}")

    if getattr(cst, 'EMOTIV_PROCESSING', False):
        cleaned_raw = processing.emotiv_processing.EmotivProcessing.process(task_raw)
    else:
        cleaned_raw = processing.mne_processing.MNEProcessing.filter(task_raw)
        cleaned_raw = processing.mne_processing.MNEProcessing.remove_dc(cleaned_raw)
    infos_list, cleaned_raws_list = processing.data_loader.DataManager.split_record(cleaned_raw, markers)

    # Salva i grafici dei segnali per canale e delle PSD delle bande dei singoli segmenti
    use_separate_record_pipelines = getattr(cst, 'SEPARATE_RECORD_PIPELINES', True)

    plots_dir = os.path.join(save_path, "TASK_RECORD", "PLOTS") if use_separate_record_pipelines else os.path.join(save_path, "PLOTS")
    from modules.plotter.base_plotter import BasePlotter
    bp_plotter = BasePlotter(save_dir=plots_dir)
    for info, raw_seg in zip(infos_list, cleaned_raws_list):
        seg_label = slugify(info['label'])
        # bp_plotter.plot_raw(raw_seg, seg_label)
        # bp_plotter.plot_psd(raw_seg, seg_label)
        # bp_plotter.plot_tfr(raw_seg, seg_label)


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

    # Scelta della baseline: la baseline valida è sempre quella closed.
    if num_baselines == 0:
        raise ValueError("Nessuna baseline trovata nei marker.")
    else:
        closed_candidates = [
            idx for idx in baseline_indices
            if "closed" in str(infos_list[idx].get('label', '')).lower()
            or "closed" in str(infos_list[idx].get('value', '')).lower()
            or "closed" in str(infos_list[idx].get('marker_id', '')).lower()
        ]
        selected_baseline_idx = closed_candidates[0] if closed_candidates else baseline_indices[0]

    # Isola i task identificando i segmenti che non sono baseline
    task_indices = [i for i in range(len(infos_list)) if i not in baseline_indices]
    if not task_indices:
        raise ValueError("Nessun task trovato nei marker.")

    # 2. Segment Processing (Baselines and Tasks)
    # Nella pipeline FULL_RECORD + TASK_RECORD le epoche vengono create dentro
    # ciascun profilo dedicato, così i due settaggi restano realmente indipendenti.
    if use_separate_record_pipelines:
        cleaned_epochs_list = [None] * len(cleaned_raws_list)
    else:
        cleaned_epochs_list = [
            processing.data_loader.MNEProcessing.epoch_data(seg, raw_path_csv, info)
            for seg, info in zip(cleaned_raws_list, infos_list)
        ]

    all_task_metrics = {}

    baseline = {
        'info': infos_list[selected_baseline_idx],
        'raw': cleaned_raws_list[selected_baseline_idx],
        'epochs': cleaned_epochs_list[selected_baseline_idx]
    }

    pm_baseline_closed_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline['info'])

    if use_separate_record_pipelines:
        analysis_res_path = os.path.join(save_path, 'ANALYSIS_RES')
        full_record_path = os.path.join(save_path, 'FULL_RECORD')
        task_record_path = os.path.join(save_path, 'TASK_RECORD')
        baseline_ref_path = os.path.join(save_path, 'baseline_reference')
        for path_to_clean in [analysis_res_path, full_record_path, task_record_path, baseline_ref_path]:
            if os.path.exists(path_to_clean):
                import shutil
                shutil.rmtree(path_to_clean)
                print(f"Cleanup: removed old RESULTS in {path_to_clean}")

        bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
        ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

        def save_baseline_outputs(base_path, bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s):
            for name, data, subfolder in [
                ("baseline_bp", bl_bp, "baseline/bp"),
                ("baseline_bp_stats", bl_bp_s, "baseline/bp"),
                ("baseline_ratio", bl_ratio, "baseline/ratio"),
                ("baseline_ratio_stats", bl_ratio_s, "baseline/ratio"),
                ("baseline_variations", bl_vars, "baseline/variations"),
                ("baseline_variations_stats", bl_vars_s, "baseline/variations"),
            ]:
                metrics.save_data_to_file(base_path, subfolder, name, data, "json")
                metrics.save_data_to_file(base_path, subfolder, name, data, "csv")

        def save_baseline_reference(base_path, baseline_reference_norm):
            metrics.save_data_to_file(
                base_path,
                "baseline_reference",
                "baseline_reference_norm",
                baseline_reference_norm,
                "json",
            )
            metrics.save_data_to_file(
                base_path,
                "baseline_reference",
                "baseline_reference_norm",
                baseline_reference_norm,
                "csv",
            )

        def interpolate_epoch_dict(d_a, d_b, weight_a, weight_b):
            import copy
            import numpy as np
            res = {}
            for k in d_a:
                v_a = d_a[k]
                v_b = d_b.get(k)
                if isinstance(v_a, dict) and isinstance(v_b, dict):
                    res[k] = interpolate_epoch_dict(v_a, v_b, weight_a, weight_b)
                elif isinstance(v_a, (int, float, np.integer, np.floating)) and isinstance(v_b, (int, float, np.integer, np.floating)):
                    if np.isnan(v_a) or np.isnan(v_b):
                        res[k] = np.nan
                    else:
                        res[k] = v_a * weight_a + v_b * weight_b
                else:
                    res[k] = copy.deepcopy(v_a)
            return res

        def get_interpolated_epoch(epochs_list, t_target):
            import numpy as np
            if not epochs_list:
                return None
            starts = [e.get('tmin', e['start_timestamp_rel']) for e in epochs_list]
            idx_a = None
            idx_b = None
            for idx, s in enumerate(starts):
                if s <= t_target + 1e-6:
                    if idx_a is None or s > starts[idx_a]:
                        idx_a = idx
                if s >= t_target - 1e-6:
                    if idx_b is None or s < starts[idx_b]:
                        idx_b = idx
            if idx_a is None and idx_b is None:
                return None
            if idx_a is None:
                return epochs_list[idx_b]
            if idx_b is None:
                return epochs_list[idx_a]
            t_a = starts[idx_a]
            t_b = starts[idx_b]
            if abs(t_b - t_a) < 1e-5:
                return epochs_list[idx_a]
            weight_b = (t_target - t_a) / (t_b - t_a)
            weight_a = 1.0 - weight_b
            return interpolate_epoch_dict(epochs_list[idx_a], epochs_list[idx_b], weight_a, weight_b)

        def split_epochs_list(epochs_list, info):
            import copy
            tmin, tmax = info['tmin'], info['tmax']
            T_start_unix = info['start_timestamp']
            split_list = []
            for epoch in epochs_list:
                w_start = epoch.get('tmin', epoch['start_timestamp_rel'])
                w_end = epoch.get('tmax', w_start + getattr(cst, 'EPOCH_SEC', 4.0))
                if w_end > tmin + 1e-5 and w_start < tmax - 1e-5:
                    clamped_start = max(w_start, tmin)
                    clamped_end = min(w_end, tmax)

                    interpolated = get_interpolated_epoch(epochs_list, clamped_start)
                    epoch_copy = copy.deepcopy(interpolated if interpolated is not None else epoch)

                    epoch_copy['start_timestamp_rel'] = round(clamped_start, 5)
                    epoch_copy['tmin'] = round(clamped_start - tmin, 5)
                    epoch_copy['tmax'] = round(clamped_end - tmin, 5)
                    epoch_copy['start_timestamp'] = round(T_start_unix + (clamped_start - tmin), 5)
                    split_list.append(epoch_copy)

            for idx, epoch in enumerate(split_list):
                epoch['epoch_idx'] = idx
            return split_list

        def recalculate_bp_stats(bp_list):
            from modules.features.utils import _get_stats
            if not bp_list:
                return {'T7': {}, 'T8': {}, 'avg': {}}
            bp_stats = {'T7': {}, 'T8': {}, 'avg': {}}
            bands = list(bp_list[0]['bandpower']['T7'].keys())
            for ch in ['T7', 'T8', 'avg']:
                for b in bands:
                    bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp_list])
            return bp_stats

        def recalculate_ratio_stats(ratio_list):
            from modules.features.utils import _get_stats
            if not ratio_list:
                return {'T7': {}, 'T8': {}, 'avg': {}}
            ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
            ratios = list(ratio_list[0]['ratios'].keys())
            for ch in ['T7', 'T8', 'avg']:
                for r in ratios:
                    vals = [e['ratios'][r][ch] for e in ratio_list if e['ratios'][r][ch] is not None]
                    ratio_stats[ch][r] = _get_stats(vals) if vals else None
            return ratio_stats

        def recalculate_vars_stats(vars_list):
            from modules.features.utils import _get_stats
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
                for r in ratios:
                    vals = [e['ratio'][ch][r] for e in vars_list]
                    vars_stats['ratio'][ch][r] = _get_stats(vals)
            return vars_stats

        with temporary_processing_settings(**getattr(cst, "FULL_RECORD_SETTINGS", {})):
            print("\n==== Processing FULL_RECORD ====")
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
            full_baseline_epochs = processing.data_loader.MNEProcessing.epoch_data(
                baseline['raw'], raw_path_csv, baseline['info']
            )

            if getattr(cst, "WINSORIZE", False) and getattr(cst, "WINSOR_ON_BANDS", True):
                full_bp = features.calculate_bp_only(full_epochs, full_info)
                all_bp_full = features.global_winsorize_bands({"full": full_bp})
                full_bp = all_bp_full["full"]
                full_bp_stats, full_ratio, full_ratio_stats = features.calculate_ratios_and_stats(full_bp, full_info)

                bl_tmin, bl_tmax = baseline['info']['tmin'], baseline['info']['tmax']
                bl_bp = [
                    e for e in full_bp
                    if bl_tmin - 0.00001 <= e['start_timestamp_rel'] <= bl_tmax + 0.00001
                ]
                bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_ratios_and_stats(bl_bp, baseline['info'])
            else:
                full_bp, full_bp_stats, full_ratio, full_ratio_stats = features.calculate_task_data(
                    full_epochs, full_info
                )
                bl_bp, bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_task_data(
                    full_baseline_epochs, baseline['info']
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

            save_baseline_reference(full_record_path, baseline_reference_norm)
            metrics.save_task_results(
                full_record_path, "full_record",
                full_bp, full_bp_stats,
                full_ratio, full_ratio_stats,
                full_vars, full_vars_stats,
                full_metrics_processed
            )
            metrics.save_processed_global(full_record_path, "full_record", full_metrics_processed)
            metrics.save_norm_global(full_record_path, "full_record", full_metrics_processed)

        with temporary_processing_settings(**getattr(cst, "TASK_RECORD_SETTINGS", {})):
            print("\n==== Processing TASK_RECORD ====")

            recording_start_ts = float(markers[0]['timestamp']) - float(markers[0]['latency'])
            task_full_info = {
                'label': 'Task_Record_Full_Source',
                'value': 'Task_Record_Full_Source',
                'marker_id': 'Task_Record_Full_Source',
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

            task_full_epochs = processing.data_loader.MNEProcessing.epoch_data(
                cleaned_raw, raw_path_csv, task_full_info
            )

            if getattr(cst, "WINSORIZE", False) and getattr(cst, "WINSOR_ON_BANDS", True):
                task_full_bp = features.calculate_bp_only(task_full_epochs, task_full_info)
                all_bp_task = {"full": task_full_bp}
                all_bp_task = features.global_winsorize_bands(all_bp_task)
                task_full_bp = all_bp_task["full"]
                task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_ratios_and_stats(
                    task_full_bp, task_full_info
                )

                bl_tmin, bl_tmax = baseline['info']['tmin'], baseline['info']['tmax']
                bl_bp = [
                    e for e in task_full_bp
                    if bl_tmin - 0.00001 <= e['start_timestamp_rel'] <= bl_tmax + 0.00001
                ]
                bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_ratios_and_stats(bl_bp, baseline['info'])
            else:
                task_full_bp, task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_task_data(
                    task_full_epochs, task_full_info
                )

                bl_tmin, bl_tmax = baseline['info']['tmin'], baseline['info']['tmax']
                bl_bp = [
                    e for e in task_full_bp
                    if bl_tmin - 0.00001 <= e['start_timestamp_rel'] <= bl_tmax + 0.00001
                ]
                bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_ratios_and_stats(bl_bp, baseline['info'])

            BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s
            PM_BL_STATS = pm_baseline_closed_stats

            task_full_vars, task_full_vars_stats = features.calculate_task_variations_from_baseline(
                BL_BP_STATS,
                BL_RATIO_STATS,
                task_full_bp, task_full_ratio
            )

            metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
            task_full_metrics = metric_obj.calculate_raw_metrics(task_full_vars)
            metrics.attach_pm_to_metrics(task_full_metrics, pm_df_valid, PM_BL_STATS)

            all_task_metrics_full_source = {"full": task_full_metrics}
            all_task_metrics_full_source, global_range = metrics.apply_global_processing_pipeline(
                all_task_metrics=all_task_metrics_full_source,
                bands_by_metric=bands_by_metric,
                ratios_by_metric=ratios_by_metric,
                baseline_metrics=None,
            )
            task_full_metrics_processed = all_task_metrics_full_source["full"]

            baseline_reference_norm = metrics.normalize_baseline_reference(
                baseline_bp_stats=BL_BP_STATS,
                baseline_ratio_stats=BL_RATIO_STATS,
                baseline_pm_stats=PM_BL_STATS,
                global_ranges=global_range,
                bands_by_metric=bands_by_metric,
                ratios_by_metric=ratios_by_metric,
            )
            save_baseline_reference(task_record_path, baseline_reference_norm)

            for info in infos_list:
                label = info['label']
                is_baseline = "Baseline" in label
                name_seg = "baseline" if is_baseline else slugify(label)

                seg_bp = split_epochs_list(task_full_bp, info)
                seg_ratio = split_epochs_list(task_full_ratio, info)
                seg_vars = split_epochs_list(task_full_vars, info)

                seg_bp_stats = recalculate_bp_stats(seg_bp)
                seg_ratio_stats = recalculate_ratio_stats(seg_ratio)
                seg_vars_stats = recalculate_vars_stats(seg_vars)

                seg_metrics = {}
                for metric_key, epochs_list in task_full_metrics_processed.items():
                    seg_metrics[metric_key] = split_epochs_list(epochs_list, info)

                if is_baseline:
                    save_baseline_outputs(
                        task_record_path,
                        seg_bp, seg_bp_stats,
                        seg_ratio, seg_ratio_stats,
                        seg_vars, seg_vars_stats
                    )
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
                print(f"  TASK_RECORD split and saved: {name_seg}")

        print_settings_summary()
        return

    if getattr(cst, "WINSORIZE", False) and getattr(cst, "WINSOR_ON_BANDS", True):
        # 1. Calcolo solo i bandpower per baseline e tutti i task
        bl_bp = features.calculate_bp_only(baseline['epochs'], baseline['info'])
        
        task_infos = [infos_list[i] for i in task_indices]
        task_raws = [cleaned_raws_list[i] for i in task_indices]
        task_epochs = [cleaned_epochs_list[i] for i in task_indices]
        
        task_bps = {}
        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            task_bps[name_task] = features.calculate_bp_only(epochs, info)
            
        # 2. Winsorizzazione globale dei bandpower
        all_bp = {"baseline": bl_bp}
        for name_task, bp in task_bps.items():
            all_bp[name_task] = bp
            
        all_bp = features.global_winsorize_bands(all_bp)
        
        # Recupero i bp winsorizzati
        bl_bp = all_bp["baseline"]
        for name_task in task_bps:
            task_bps[name_task] = all_bp[name_task]
            
        # 3. Calcolo ratio e statistiche per baseline e tasks usando i bp winsorizzati
        bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_ratios_and_stats(bl_bp, baseline['info'])
        
        bl_vars, bl_vars_s = features.calculate_task_variations_from_baseline(
            bl_bp_s,
            bl_ratio_s,
            bl_bp, bl_ratio,
        )

        bl_metrics = metrics.StdMetrics(bl_bp_s, bl_ratio_s).calculate_raw_metrics(bl_vars)
        metrics.attach_pm_to_metrics(bl_metrics, pm_df_valid, pm_baseline_closed_stats)

        BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s
        metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
        PM_BL_STATS = pm_baseline_closed_stats

        for base_name, bp, bp_s, ratio, ratio_s, vars_data, vars_s, base_metrics in [
            ("baseline", bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s, bl_metrics),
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

        # Flusso dei tasks con bp winsorizzati
        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            print(f"\n---- Processing {info['label']} ----")

            t_bp = task_bps[name_task]
            t_bp_stats, t_ratio, t_ratio_stats = features.calculate_ratios_and_stats(t_bp, info)
            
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
    else:
        bl_bp, bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_task_data(
            baseline['epochs'], baseline['info']
        )

        bl_vars, bl_vars_s = features.calculate_task_variations_from_baseline(
            bl_bp_s,
            bl_ratio_s,
            bl_bp, bl_ratio,
        )

        bl_metrics = metrics.StdMetrics(bl_bp_s, bl_ratio_s).calculate_raw_metrics(bl_vars)
        metrics.attach_pm_to_metrics(bl_metrics, pm_df_valid, pm_baseline_closed_stats)

        BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s

        metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
        PM_BL_STATS = pm_baseline_closed_stats

        for base_name, bp, bp_s, ratio, ratio_s, vars_data, vars_s, base_metrics in [
            ("baseline", bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s, bl_metrics),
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

        # 3. Task Loop
        # Sostituzione dei vettori statici [2:] con quelli dinamici estratti da task_indices
        task_infos = [infos_list[i] for i in task_indices]
        task_raws = [cleaned_raws_list[i] for i in task_indices]
        task_epochs = [cleaned_epochs_list[i] for i in task_indices]

        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            print(f"\n---- Processing {info['label']} ----")

            try:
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
            except ValueError as e:
                print(f"[WARNING] Skipping task {info['label']}: {e}")

    # 5. Robust scaling globale + normalizzazione globale [0,1]
    print("\n---- Global normalization ----")

    bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
    ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

    # NOTA: le chiamate a 'blo_metrics' che genererebbero errori (poiché mancanti se si carica solo 1 baseline)
    # sono state lasciate identiche, come richiesto, mantenendo l'attuale stato di incoerenza del codice.
    all_task_metrics["baseline"] = bl_metrics
    baseline_metrics = None

    all_task_metrics, global_range = metrics.apply_global_processing_pipeline(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
    )

    baseline_reference_norm = metrics.normalize_baseline_reference(
        baseline_bp_stats=BL_BP_STATS,
        baseline_ratio_stats=BL_RATIO_STATS,
        baseline_pm_stats=PM_BL_STATS,
        global_ranges=global_range,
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

    for name_task, t_metrics in all_task_metrics.items():
        metrics.save_processed_global(save_path, name_task, t_metrics)
        metrics.save_norm_global(save_path, name_task, t_metrics)
        print(f"  processed and norm saved: {name_task}")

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
