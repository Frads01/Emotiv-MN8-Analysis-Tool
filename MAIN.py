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

#region HELPER METHODS

def _refresh_derived_epoch_constants():
    """Updates derived epoch sample counts when EPOCH_SEC or STEP_SEC change at runtime."""
    cst.OVERLAP_SEC = cst.EPOCH_SEC - cst.STEP_SEC
    cst.EPOCH_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.EPOCH_SEC)
    cst.STEP_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.STEP_SEC)
    cst.OVERLAP_SAMPLES = int(cst.SAMPLING_FREQ_HZ * cst.OVERLAP_SEC)
    cst.FILTER_WINLEN_EPOCH = max(1, int(cst.FILTER_WINLEN_SEC / cst.STEP_SEC))


@contextmanager
def temporary_processing_settings(**overrides):
    """Temporarily overrides processing configuration within a context manager."""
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
    """Prints a console summary of active configuration parameters and filtering thresholds."""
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

    # Calculations
    print(f"\n{'METODI DI CALCOLO':^80}")
    print("-" * 80)
    print(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.GET_RELATIVE_POWER else 'NO'}")
    print(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
    print(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
    print(f"  Variazione con LOG : {'SÌ' if cst.USE_LOG_FOR_VARIATION else 'NO'}")

    # Cognitive metrics
    print(f"\n{'METRICHE COGNITIVE':^80}")
    print("-" * 80)
    for metric, config in cst.METRICS_CONFIG.items():
        print(f"  {config['label']}:")
        print(f"    Bande: {', '.join(config['bands'])}")
        print(f"    Ratios: {', '.join(config['ratios'])}")

    print("\n" + "="*80 + "\n")


def load_files(raw_path_csv=None):
    """Select raw EEG CSV and resolve marker and PM context files.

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
    if not (raw_name.endswith(".pm.bp.csv") or raw_name.endswith(".pm.bp.fe.csv")):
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

#endregion

def main(raw_path_csv=None):
    """Main execution pipeline for EEG signal processing, feature extraction, and metric export."""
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

    cleaned_raw = processing.mne_processing.MNEProcessing.filter(task_raw)
    cleaned_raw = processing.mne_processing.MNEProcessing.remove_dc(cleaned_raw)
    infos_list = processing.data_loader.DataManager.build_segment_infos(cleaned_raw, markers)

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

    # Identify baseline segment indices
    baseline_indices = [i for i, info in enumerate(infos_list) if "Baseline" in info.get('label', '')]
    num_baselines = len(baseline_indices)

    # Baseline selection: prefer closed-eyes baseline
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

    # Identify non-baseline task segments
    task_indices = [i for i in range(len(infos_list)) if i not in baseline_indices]
    if not task_indices:
        raise ValueError("Nessun task trovato nei marker.")

    all_task_metrics = {}

    baseline = {
        'info': infos_list[selected_baseline_idx],
    }

    pm_baseline_closed_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline['info'])


    use_separate_record_pipelines = getattr(cst, 'SEPARATE_RECORD_PIPELINES', True)
    if not use_separate_record_pipelines:
        raise ValueError(
            "SEPARATE_RECORD_PIPELINES=False non e' piu' supportato: la pipeline corrente "
            "epoca sempre il record completo e splitta baseline/task solo alla fine."
        )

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
        valid_task_infos = [infos_list[selected_baseline_idx]] + [infos_list[i] for i in task_indices]


        def save_baseline_outputs(base_path, name_task, bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s):
            """Export baseline bandpower, ratio, and variation data structures in JSON and CSV formats."""
            for name, data, subfolder in [
                ("baseline_bp", bl_bp, f"{name_task}/bp"),
                ("baseline_bp_stats", bl_bp_s, f"{name_task}/bp"),
                ("baseline_ratio", bl_ratio, f"{name_task}/ratio"),
                ("baseline_ratio_stats", bl_ratio_s, f"{name_task}/ratio"),
                ("baseline_variations", bl_vars, f"{name_task}/variations"),
                ("baseline_variations_stats", bl_vars_s, f"{name_task}/variations"),
            ]:
                metrics.save_data_to_file(base_path, subfolder, name, data, "json")
                metrics.save_data_to_file(base_path, subfolder, name, data, "csv")

        def save_baseline_reference(base_path, baseline_reference_norm):
            """Export normalized baseline reference data in JSON and CSV formats."""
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
            """Linearly interpolate numerical values between two epoch dictionaries."""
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
            """Retrieve or linearly interpolate an epoch at a target relative timestamp."""
            import numpy as np
            if not epochs_list:
                return None
            starts = [e.get('start_timestamp_rel', e.get('tmin', np.nan)) for e in epochs_list]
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
            """Extract and resample/clamp epochs matching a segment interval."""
            import copy
            tmin, tmax = info['tmin'], info['tmax']
            T_start_unix = info['start_timestamp']
            split_list = []
            for epoch in epochs_list:
                w_start = epoch.get('start_timestamp_rel', epoch.get('tmin'))
                w_end = epoch.get('tmax', w_start + getattr(cst, 'EPOCH_SEC', 4.0))
                if 'start_timestamp_rel' in epoch:
                    w_end = w_start + (w_end - epoch.get('tmin', w_start))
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

        def calculate_bp_stats_from_epochs(bp_list):
            """Compute aggregate statistics across epochs for each channel and band."""
            from modules.features.utils import _get_stats
            if not bp_list:
                return {}
            chans = list(bp_list[0]['bandpower'].keys())
            sample_ch = chans[0]
            bands = list(bp_list[0]['bandpower'][sample_ch].keys())
            bp_stats = {ch: {} for ch in chans}
            for ch in chans:
                for b in bands:
                    bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp_list])
            return bp_stats

        def calculate_ratio_stats_from_epochs(ratio_list):
            """Compute aggregate statistics across epochs for each ratio and channel."""
            from modules.features.utils import _get_stats
            if not ratio_list:
                return {}
            ratios = list(ratio_list[0]['ratios'].keys())
            chans = list(ratio_list[0]['ratios'][ratios[0]].keys())
            ratio_stats = {ch: {} for ch in chans}
            for r in ratios:
                for ch in ratio_list[0]['ratios'][r].keys():
                    if ch not in ratio_stats:
                        ratio_stats[ch] = {}
                    vals = [e['ratios'][r][ch] for e in ratio_list if e['ratios'][r].get(ch) is not None]
                    ratio_stats[ch][r] = _get_stats(vals) if vals else None
            return ratio_stats

        def calculate_variation_stats_from_epochs(vars_list):
            """Compute aggregate statistics across epochs for baseline variations."""
            from modules.features.utils import _get_stats
            if not vars_list:
                return {'bp': {}, 'ratio': {}}
            chans_bp = list(vars_list[0]['bp'].keys())
            chans_ratio = list(vars_list[0]['ratio'].keys())
            vars_stats = {
                'bp': {ch: {} for ch in chans_bp},
                'ratio': {ch: {} for ch in chans_ratio},
            }
            sample_bp_ch = chans_bp[0] if chans_bp else None
            sample_ratio_ch = chans_ratio[0] if chans_ratio else None
            bands = list(vars_list[0]['bp'][sample_bp_ch].keys()) if sample_bp_ch else []
            ratios = list(vars_list[0]['ratio'][sample_ratio_ch].keys()) if sample_ratio_ch else []
            for ch in chans_bp:
                for band in bands:
                    vals = [e['bp'][ch][band] for e in vars_list if band in e['bp'][ch]]
                    vars_stats['bp'][ch][band] = _get_stats(vals)
            for ch in chans_ratio:
                for r in ratios:
                    vals = [e['ratio'][ch][r] for e in vars_list if r in e['ratio'][ch]]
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

            if getattr(cst, "WINSORIZE", False) and getattr(cst, "WINSOR_ON_BANDS", True):
                full_bp = features.calculate_bp_only(full_epochs, full_info)
                all_bp_full = features.global_winsorize_bands({"full": full_bp}, valid_infos=valid_task_infos)
                full_bp = all_bp_full["full"]
                full_bp_stats, full_ratio, full_ratio_stats = features.calculate_ratios_and_stats(full_bp, full_info)
            else:
                full_bp, full_bp_stats, full_ratio, full_ratio_stats = features.calculate_task_data(
                    full_epochs, full_info
                )

            bl_bp = split_epochs_list(full_bp, baseline['info'])
            bl_ratio = split_epochs_list(full_ratio, baseline['info'])
            bl_bp_s = calculate_bp_stats_from_epochs(bl_bp)
            bl_ratio_s = calculate_ratio_stats_from_epochs(bl_ratio)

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
                valid_infos=valid_task_infos,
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
                all_bp_task = features.global_winsorize_bands(all_bp_task, valid_infos=valid_task_infos)
                task_full_bp = all_bp_task["full"]
                task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_ratios_and_stats(
                    task_full_bp, task_full_info
                )
            else:
                task_full_bp, task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_task_data(
                    task_full_epochs, task_full_info
                )

            bl_bp = split_epochs_list(task_full_bp, baseline['info'])
            bl_ratio = split_epochs_list(task_full_ratio, baseline['info'])
            bl_bp_s = calculate_bp_stats_from_epochs(bl_bp)
            bl_ratio_s = calculate_ratio_stats_from_epochs(bl_ratio)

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
                valid_infos=valid_task_infos,
            )
            task_full_metrics_processed = all_task_metrics_full_source["full"]

            def reset_epoch_indices(data):
                """Re-index epoch list sequentially from zero."""
                for idx, epoch in enumerate(data):
                    epoch['epoch_idx'] = idx

            def canonical_segment_name(label, is_baseline):
                """Normalize task segment label into canonical identifier."""
                if is_baseline:
                    return "baseline"
                name = slugify(label)
                compact = name.replace("_", "").replace("-", "").lower()
                if "nextmind" in compact and "calibration" in compact:
                    return "nextmind_calibration"
                if "vise" in compact and ("challenge" in compact or "challange" in compact):
                    return "nextmind_vise"
                return name

            def build_step_names(infos):
                """Build ordered mapping of canonical task names with numeric prefixes."""
                step_names = {}
                next_index = 0
                for info in infos:
                    label = info['label']
                    is_baseline = "Baseline" in label
                    canonical_name = canonical_segment_name(label, is_baseline)
                    if canonical_name in step_names:
                        continue
                    step_names[canonical_name] = f"{next_index}_{canonical_name}"
                    next_index += 1
                return step_names

            segment_outputs = {}
            step_names = build_step_names(infos_list)

            for info in infos_list:
                label = info['label']
                is_baseline = "Baseline" in label
                canonical_name = canonical_segment_name(label, is_baseline)
                name_seg = step_names[canonical_name]

                seg_bp = split_epochs_list(task_full_bp, info)
                seg_ratio = split_epochs_list(task_full_ratio, info)
                seg_vars = split_epochs_list(task_full_vars, info)

                seg_metrics = {}
                for metric_key, epochs_list in task_full_metrics_processed.items():
                    seg_metrics[metric_key] = split_epochs_list(epochs_list, info)

                bucket = segment_outputs.setdefault(
                    name_seg,
                    {
                        'is_baseline': is_baseline,
                        'bp': [],
                        'ratio': [],
                        'vars': [],
                        'metrics': {},
                    },
                )
                bucket['bp'].extend(seg_bp)
                bucket['ratio'].extend(seg_ratio)
                bucket['vars'].extend(seg_vars)
                for metric_key, metric_epochs in seg_metrics.items():
                    bucket['metrics'].setdefault(metric_key, []).extend(metric_epochs)

            for name_seg, bucket in segment_outputs.items():
                reset_epoch_indices(bucket['bp'])
                reset_epoch_indices(bucket['ratio'])
                reset_epoch_indices(bucket['vars'])
                for metric_epochs in bucket['metrics'].values():
                    reset_epoch_indices(metric_epochs)

                seg_bp_stats = calculate_bp_stats_from_epochs(bucket['bp'])
                seg_ratio_stats = calculate_ratio_stats_from_epochs(bucket['ratio'])
                seg_vars_stats = calculate_variation_stats_from_epochs(bucket['vars'])

                if bucket['is_baseline']:
                    save_baseline_outputs(
                        task_record_path,
                        name_seg,
                        bucket['bp'], seg_bp_stats,
                        bucket['ratio'], seg_ratio_stats,
                        bucket['vars'], seg_vars_stats
                    )
                else:
                    metrics.save_task_results(
                        task_record_path, name_seg,
                        bucket['bp'], seg_bp_stats,
                        bucket['ratio'], seg_ratio_stats,
                        bucket['vars'], seg_vars_stats,
                        bucket['metrics']
                    )

                metrics.save_processed_global(task_record_path, name_seg, bucket['metrics'])
                print(f"  TASK_RECORD split and saved: {name_seg}")

        print_settings_summary()
        return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EEG analysis pipeline")
    parser.add_argument(
        "--raw-path",
        dest="raw_path",
        default=None,
        help="Absolute path to .pm.bp.csv or .pm.bp.fe.csv file to process"
    )
    args = parser.parse_args()
    main(raw_path_csv=args.raw_path)
