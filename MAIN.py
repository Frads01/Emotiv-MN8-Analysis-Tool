"""EEG analysis pipeline: preprocessing, feature extraction, metrics and export for one recording."""

from tkinter import Tk, filedialog
from slugify import slugify
from contextlib import contextmanager
import os
import argparse
import numpy as np
import modules.features as features
import modules.metrics as metrics
import modules.processing as processing
import modules.CONSTANTS as cst
import glob
from modules.logging_utils import warning
import time
import threading as _threading

#region PROGRESS

#: Start instant, reset at every call of :func:`main`.
_PROGRESS_START = time.perf_counter()

#: The two phases run on different threads: without this lock the lines of two
#: threads could end up mixed on the same terminal line.
_PROGRESS_LOCK = _threading.Lock()

#: Optional ``callable(stage, message)`` that receives every progress line.
#: ANALYSIS_MULTI uses it to show on the console what each worker process is
#: doing, since the standard output of the workers is captured.
_PROGRESS_LISTENER = None


def set_progress_listener(listener):
    """Set the callable notified of every progress line, or None to remove it."""
    global _PROGRESS_LISTENER
    _PROGRESS_LISTENER = listener


def _progress(stage, message):
    """Print a progress line with the seconds elapsed since the start.

    Shows at a glance whether the pipeline is moving or stuck: each line says
    which phase it is in and how long it has been running. A few dozen lines
    are printed per run, so the cost is not measurable.

    Args:
        stage: short name of the phase, for example ``"FULL_RECORD"``.
        message: what it is doing now.
    """
    elapsed = time.perf_counter() - _PROGRESS_START
    with _PROGRESS_LOCK:
        print(f"[{elapsed:7.1f}s] [{stage}] {message}", flush=True)
    listener = _PROGRESS_LISTENER
    if listener is not None:
        try:
            listener(stage, message)
        except Exception as exc:
            # The progress display must never stop the analysis
            warning(f"progress listener failed: {exc}")

#endregion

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
    """Temporarily overrides processing configuration within a context manager.

    It modifies the CONSTANTS module, shared by all the threads: it is not
    thread-safe. Two blocks with different settings must not be active at the
    same time (this is why FULL_RECORD and TASK_RECORD run in sequence).
    """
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
    print(" SUMMARY OF THE SETTINGS USED ".center(80, "="))
    print("="*80)

    # Acquisition parameters
    print(f"\n{'ACQUISITION AND SAMPLING':^80}")
    print("-" * 80)
    print(f"  Sampling frequency: {cst.SAMPLING_FREQ_HZ} Hz")
    print(f"  EEG channels: {list(cst.CHANS_ENUM.keys())}")

    # Epoching parameters
    print(f"\n{'EPOCHING':^80}")
    print("-" * 80)
    print(f"  Epoch length: {cst.EPOCH_SEC} s ({cst.EPOCH_SAMPLES} samples)")
    print(f"  Epoch step: {cst.STEP_SEC} s ({cst.STEP_SAMPLES} samples)")
    print(f"  Overlap: {cst.OVERLAP_SEC} s ({cst.OVERLAP_SAMPLES} samples)")
    print(f"  Rejection threshold: {cst.REJECT_VOLT_V * 1e6:.1f} µV")

    # Baseline
    print(f"\n{'BASELINE':^80}")
    print("-" * 80)
    print(f"  Baseline type: {cst.BASELINE_TYPE.upper()}")
    print(f"  Start offset: {cst.BASELINE_START_OFFSET} s")
    print(f"  End offset: {cst.BASELINE_END_OFFSET} s")

    # Frequency bands
    print(f"\n{'FREQUENCY BANDS':^80}")
    print("-" * 80)
    for band, (low, high) in cst.BANDS.items():
        print(f"  {band:10s}: {low:5.1f} - {high:5.1f} Hz")
    print(f"  Total range: {cst.FREQ_RANGE[0]} - {cst.FREQ_RANGE[1]} Hz")

    # Ratios
    print(f"\n{'RATIOS':^80}")
    print("-" * 80)
    for ratio_name, bands in cst.RATIOS.items():
        print(f"  {ratio_name.upper():5s}: {' / '.join(bands)}")

    # Filtering
    print(f"\n{'FILTERING':^80}")
    print("-" * 80)
    print(f"  High-pass: {cst.HIGHPASS_FREQ_HZ} Hz")
    print(f"  Low-pass: {cst.LOWPASS_FREQ_HZ} Hz")
    print(f"  Notch: {', '.join(map(str, cst.NOTCH_FREQ_HZ))} Hz")
    # print(f"  Butterworth order: {cst.BUTTER_ORDER}")

    # Preprocessing
    print(f"\n{'PREPROCESSING':^80}")
    print("-" * 80)
    print(f"  Missing epoch interpolation: {'YES' if cst.INTERPOLATE_MISSING_EPOCHS else 'NO'}")
    print("  Robust scaling (IQR baseline): YES")
    print(f"  Data smoothing: {'YES' if cst.SMOOTH_DATA else 'NO'}")
    if cst.SMOOTH_DATA:
        print(f"    → Method: {cst.FILTER_TYPE}")
        print(f"    → Window: {cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epochs)")

    # Calculations
    print(f"\n{'COMPUTATION METHODS':^80}")
    print("-" * 80)
    print(f"  Relative power (vs absolute): {'YES' if cst.GET_RELATIVE_POWER else 'NO'}")
    print(f"  Ratios from averaged bands: {'YES' if cst.USE_BAND_AVG else 'NO'}")
    print(f"  STD variation (vs %): {'YES' if cst.USE_STD_FOR_VARIATION else 'NO'}")
    print(f"  LOG variation: {'YES' if cst.USE_LOG_FOR_VARIATION else 'NO'}")

    # Cognitive metrics
    print(f"\n{'COGNITIVE METRICS':^80}")
    print("-" * 80)
    for _metric, config in cst.METRICS_CONFIG.items():
        print(f"  {config['label']}:")
        print(f"    Bands: {', '.join(config['bands'])}")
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
        warning(f"Multiple marker files found, using first: {marker_candidates[0]}")
    markers_path = marker_candidates[0]
    print(f"Markers auto-detected: {markers_path}")

    return raw_path_csv, markers_path

#endregion

def main(raw_path_csv=None, checkpoint_dir=None, preloaded_models=None):
    """Main execution pipeline for EEG signal processing, feature extraction, and metric export.

    Args:
        raw_path_csv: the ``.pm.bp.csv`` file to process; asked with a dialog
            when missing.
        checkpoint_dir: folder with the TSception weights used by the
            inference. Defaults to ``network/weights/final_weights``.
        preloaded_models: models already loaded with
            ``network.inference.preload_checkpoints``, to avoid reloading
            them for every recording.

    Returns:
        dict: ``{"ok": bool, "error": str}`` with the outcome of the
        inference, which never fails the analysis.
    """
    global _PROGRESS_START
    _PROGRESS_START = time.perf_counter()
    _progress("START", "reading the input files")

    # 1. Loading and Initial Preprocessing
    raw_path_csv, markers_path = load_files(raw_path_csv=raw_path_csv)
    folders, subject_meta = processing.data_loader.DataManager.get_subject_recording_folders(raw_path_csv)
    print(f"[SESSION] Subject: {subject_meta['subject_id']} (Found {len(folders)} associated folder(s)):")
    for f in folders:
        print(f"  -> {f}")

    records_data = []
    records_markers = []
    for r_idx, fld in enumerate(folders):
        eeg_candidates = sorted(glob.glob(os.path.join(fld, "*.pm.bp*.csv")))
        if not eeg_candidates:
            raise FileNotFoundError(f"No .pm.bp*.csv found in: {fld}")
        cur_eeg = eeg_candidates[0]
        marker_candidates = sorted(glob.glob(os.path.join(fld, "*_intervalMarker.csv")))
        if not marker_candidates:
            raise FileNotFoundError(f"No *_intervalMarker.csv found in: {fld}")
        cur_markers_path = marker_candidates[0]

        _progress("READ", f"folder {r_idx + 1}/{len(folders)}: reading {os.path.basename(cur_eeg)}")
        cur_task_raw = processing.data_loader.DataManager.load_raw(cur_eeg)
        cur_markers = processing.data_loader.DataManager.load_markers(cur_markers_path)
        cur_pm_df_valid = processing.data_loader.DataManager.load_emotiv_context(cur_eeg)
        cur_cleaned_raw = processing.mne_processing.MNEProcessing.filter(cur_task_raw)
        cur_cleaned_raw = processing.mne_processing.MNEProcessing.remove_dc(cur_cleaned_raw)
        _progress("READ", f"folder {r_idx + 1}/{len(folders)}: filters applied, "
                          f"{cur_cleaned_raw.times[-1]:.0f} s of signal")

        s_ts = float(cur_markers[0]['timestamp']) - float(cur_markers[0]['latency']) if cur_markers else 0.0
        cur_valid_markers = []
        for m in cur_markers:
            ok, reason = processing.data_loader.DataManager.is_marker_valid(
                m, session_start_ts=s_ts, record_dir=fld
            )
            if ok:
                cur_valid_markers.append(m)
            else:
                print(f"  [DISCARD] {os.path.basename(fld)} marker '{m.get('type')}': {reason}")

        records_data.append({
            'r_idx': r_idx,
            'folder': fld,
            'raw_path_csv': cur_eeg,
            'markers_path': cur_markers_path,
            'cleaned_raw': cur_cleaned_raw,
            'pm_df_valid': cur_pm_df_valid,
            'valid_markers': cur_valid_markers,
            'session_start_ts': s_ts,
        })
        records_markers.append((r_idx, fld, cur_valid_markers))

    sel_bl_tuple, sel_tasks_tuples = processing.data_loader.DataManager.filter_and_select_subject_markers(records_markers)

    bl_marker = sel_bl_tuple[1]
    bl_r_idx = sel_bl_tuple[0]
    bl_raw = records_data[bl_r_idx]['cleaned_raw']
    bl_pm = records_data[bl_r_idx]['pm_df_valid']
    bl_tmin = float(bl_marker['latency'])
    bl_dur = float(bl_marker['duration'])
    bl_start_ts = float(bl_marker['timestamp'])
    bl_tmax = bl_tmin + bl_dur
    bl_info = {
        'label': bl_marker.get('type', 'Baseline_Closed'),
        'value': bl_marker.get('marker_value', ''),
        'marker_id': bl_marker.get('marker_id', ''),
        'tmin': bl_tmin,
        'tmax': bl_tmax,
        'tmin_win': max(0.0, bl_tmin - cst.EPOCH_SEC),
        'tmax_win': min(bl_raw.times[-1], bl_tmax),
        'start_timestamp': bl_start_ts,
        'duration': bl_dur,
        'rec_idx': bl_r_idx,
        'pm_df': bl_pm,
    }

    bl_stats_tmin = bl_tmin + cst.BASELINE_START_OFFSET
    bl_stats_dur = max(0.0, bl_dur - (cst.BASELINE_START_OFFSET + cst.BASELINE_END_OFFSET))
    bl_stats_start_ts = bl_start_ts + cst.BASELINE_START_OFFSET
    bl_stats_tmax = bl_stats_tmin + bl_stats_dur
    bl_stats_info = {
        'label': bl_info['label'],
        'value': bl_info['value'],
        'marker_id': bl_info['marker_id'],
        'tmin': bl_stats_tmin,
        'tmax': bl_stats_tmax,
        'tmin_win': max(0.0, bl_stats_tmin - cst.EPOCH_SEC),
        'tmax_win': min(bl_raw.times[-1], bl_stats_tmax),
        'start_timestamp': bl_stats_start_ts,
        'duration': bl_stats_dur,
        'rec_idx': bl_r_idx,
        'pm_df': bl_pm,
    }

    tasks_infos = []
    for r_idx, marker in sel_tasks_tuples:
        cur_raw = records_data[r_idx]['cleaned_raw']
        cur_pm = records_data[r_idx]['pm_df_valid']
        tmin = float(marker['latency'])
        dur = float(marker['duration'])
        start_ts = float(marker['timestamp'])
        tmax = tmin + dur
        t_info = {
            'label': marker.get('type', ''),
            'value': marker.get('marker_value', ''),
            'marker_id': marker.get('marker_id', ''),
            'tmin': tmin,
            'tmax': tmax,
            'tmin_win': max(0.0, tmin - cst.EPOCH_SEC),
            'tmax_win': min(cur_raw.times[-1], tmax),
            'start_timestamp': start_ts,
            'duration': dur,
            'rec_idx': r_idx,
            'pm_df': cur_pm,
        }
        tasks_infos.append(t_info)

    all_infos = [bl_info] + tasks_infos

    for info in all_infos:
        pm_df = info['pm_df']
        pm_counter_arr = pm_df['EEG.Counter'].to_numpy()
        pm_timestamp_arr = pm_df['Timestamp'].to_numpy()
        candidates_idx = pm_df.index[pm_df['Timestamp'] >= float(info['start_timestamp'])]
        row0 = int(candidates_idx[0]) if len(candidates_idx) > 0 else (len(pm_df) - 1)
        info['pm_row_ctx'] = {
            'row0': row0,
            'counter': pm_counter_arr,
            'timestamp': pm_timestamp_arr,
        }

    primary_record_name = os.path.basename(records_data[0]['folder'])
    save_path = os.path.join("RESULTS", primary_record_name)

    # SEPARATE_RECORD_PIPELINES=False is no longer supported: the current
    # pipeline always epochs the whole record and splits baseline and tasks
    # only at the end. The constant stays as a configuration guard.
    if not getattr(cst, 'SEPARATE_RECORD_PIPELINES', True):
        raise ValueError(
            "SEPARATE_RECORD_PIPELINES=False is no longer supported: the current pipeline "
            "always epochs the whole record and splits baseline/tasks only at the end."
        )

    analysis_res_path = os.path.join(save_path, 'ANALYSIS_RES')
    task_record_path = os.path.join(save_path, 'TASK_RECORD')
    baseline_ref_path = os.path.join(save_path, 'baseline_reference')
    paths_to_clean = [analysis_res_path, os.path.join(save_path, 'FULL_RECORD'), task_record_path, baseline_ref_path]
    for i in range(1, len(records_data) + 1):
        paths_to_clean.append(os.path.join(save_path, f'FULL_RECORD_{i}'))

    for path_to_clean in paths_to_clean:
        if os.path.exists(path_to_clean):
            import shutil
            shutil.rmtree(path_to_clean)
            print(f"Cleanup: removed old RESULTS in {path_to_clean}")

    bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
    ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}


    def save_baseline_outputs(base_path, name_task, bl_bp, bl_bp_s_full, bl_bp_s_ref,
                              bl_ratio, bl_ratio_s_full, bl_ratio_s_ref, bl_vars, bl_vars_s):
        """Export baseline bandpower, ratio, and variation data structures in JSON and CSV formats.

        The band-power and ratio statistics are saved twice: ``*_stats_ref``
        is the reference used for the variations, computed without the
        seconds discarded by ``BASELINE_START_OFFSET`` and
        ``BASELINE_END_OFFSET``; ``*_stats_full`` covers the whole baseline
        and is only descriptive.
        """
        for name, data, subfolder in [
            ("baseline_bp", bl_bp, f"{name_task}/bp"),
            ("baseline_bp_stats_ref", bl_bp_s_ref, f"{name_task}/bp"),
            ("baseline_bp_stats_full", bl_bp_s_full, f"{name_task}/bp"),
            ("baseline_ratio", bl_ratio, f"{name_task}/ratio"),
            ("baseline_ratio_stats_ref", bl_ratio_s_ref, f"{name_task}/ratio"),
            ("baseline_ratio_stats_full", bl_ratio_s_full, f"{name_task}/ratio"),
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

    def epoch_starts(epochs_list):
        """Start time of every epoch as an array, NaN where it is missing."""
        return np.array(
            [e.get('start_timestamp_rel', e.get('tmin', np.nan)) for e in epochs_list],
            dtype=float,
        )

    def get_interpolated_epoch(epochs_list, t_target, starts=None):
        """Retrieve or linearly interpolate an epoch at a target relative timestamp.

        ``starts`` is the output of ``epoch_starts(epochs_list)``: callers that
        look up many timestamps in the same list pass it to avoid rebuilding
        it at every call.
        """
        if not epochs_list:
            return None
        if starts is None:
            starts = epoch_starts(epochs_list)
        # idx_a: the latest epoch starting at or before the target;
        # idx_b: the earliest epoch starting at or after it. On ties the
        # first epoch in list order wins (argmax/argmin return the first).
        before = starts <= t_target + 1e-6
        after = starts >= t_target - 1e-6
        idx_a = int(np.argmax(np.where(before, starts, -np.inf))) if before.any() else None
        idx_b = int(np.argmin(np.where(after, starts, np.inf))) if after.any() else None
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
        starts = epoch_starts(epochs_list)
        for epoch in epochs_list:
            w_start = epoch.get('start_timestamp_rel', epoch.get('tmin'))
            w_end = epoch.get('tmax', w_start + getattr(cst, 'EPOCH_SEC', 4.0))
            if 'start_timestamp_rel' in epoch:
                w_end = w_start + (w_end - epoch.get('tmin', w_start))
            # Only the epochs that lie entirely inside the segment. An epoch
            # that starts before tmin would be re-sampled at tmin, so all of
            # them became copies of the same epoch; one that ends after tmax
            # would carry signal from after the segment.
            if w_start >= tmin - 1e-5 and w_end <= tmax + 1e-5:
                clamped_start = max(w_start, tmin)
                clamped_end = min(w_end, tmax)

                interpolated = get_interpolated_epoch(epochs_list, clamped_start, starts)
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

    import threading
    import sys
    import traceback

    # Exceptions raised inside a thread do not reach the caller. Without this
    # registry the process would exit with code 0 even when it produced
    # nothing, and the caller would read OK.
    thread_errors = []

    def _guarded(target):
        """Wrap the body of a thread and record its exception instead of losing it."""
        def runner():
            """Run ``target`` and store any exception in ``thread_errors``."""
            try:
                target()
            except BaseException as exc:
                thread_errors.append((
                    threading.current_thread().name,
                    exc,
                    traceback.format_exc(),
                ))
        return runner

    def _run_full_record():
        """Process every recording as one continuous FULL_RECORD (with its own settings)."""
        with temporary_processing_settings(**getattr(cst, "FULL_RECORD_SETTINGS", {})):
            print("\n==== Processing FULL_RECORD ====")
            if len(records_data) == 1:
                full_dirs = [(os.path.join(save_path, 'FULL_RECORD'), 0, records_data[0])]
            else:
                full_dirs = [
                    (os.path.join(save_path, f'FULL_RECORD_{i + 1}'), i, records_data[i])
                    for i in range(len(records_data))
                ]

            BL_BP_STATS_FULL = None
            BL_RATIO_STATS_FULL = None

            do_rej_full = cst.FULL_RECORD_SETTINGS.get("DO_REJECT", True)
            use_log_full = cst.FULL_RECORD_SETTINGS.get("USE_LOG_FOR_VARIATION", True)

            for full_record_path, r_idx, rec_data in full_dirs:
                cur_cleaned_raw = rec_data['cleaned_raw']
                cur_raw_path = rec_data['raw_path_csv']
                cur_pm_df = rec_data['pm_df_valid']
                cur_start_ts = rec_data['session_start_ts']

                full_info = {
                    'label': 'Full_Record',
                    'value': 'Full_Record',
                    'marker_id': 'Full_Record',
                    'tmin': cst.EPOCH_SEC,
                    'tmax': cur_cleaned_raw.times[-1],
                    'tmin_win': 0.0,
                    'tmax_win': cur_cleaned_raw.times[-1],
                    'start_timestamp': cur_start_ts + cst.EPOCH_SEC,
                    'duration': cur_cleaned_raw.times[-1],
                    'pm_df': cur_pm_df,
                    'pm_row_ctx': {
                        'row0': 0,
                        'counter': cur_pm_df['EEG.Counter'].to_numpy(),
                        'timestamp': cur_pm_df['Timestamp'].to_numpy(),
                    }
                }

                _progress("FULL_RECORD", f"record {r_idx + 1}: epoching the signal"
                                         f"{' with autoreject' if do_rej_full else ''}, it may take a few minutes")
                full_epochs = processing.mne_processing.MNEProcessing.epoch_data(
                    cur_cleaned_raw, cur_raw_path, full_info, do_reject=do_rej_full
                )
                _progress("FULL_RECORD", f"record {r_idx + 1}: {len(full_epochs)} epochs, "
                                         f"computing bands and ratios")

                rec_valid_infos = [info for info in all_infos if info.get('rec_idx', 0) == r_idx]

                full_bp, full_bp_stats, full_ratio, full_ratio_stats = features.calculate_task_data(
                    full_epochs, full_info
                )

                if r_idx == 0:
                    bl_stats_bp = split_epochs_list(full_bp, bl_stats_info)
                    bl_stats_ratio = split_epochs_list(full_ratio, bl_stats_info)
                    BL_BP_STATS_FULL = calculate_bp_stats_from_epochs(bl_stats_bp)
                    BL_RATIO_STATS_FULL = calculate_ratio_stats_from_epochs(bl_stats_ratio)

                full_vars, full_vars_stats = features.calculate_task_variations_from_baseline(
                    BL_BP_STATS_FULL,
                    BL_RATIO_STATS_FULL,
                    full_bp, full_ratio,
                    get_log_variation=use_log_full
                )

                metric_obj = metrics.StdMetrics(BL_BP_STATS_FULL, BL_RATIO_STATS_FULL)
                full_metrics = metric_obj.calculate_raw_metrics(full_vars)
                metrics.attach_pm_to_metrics(full_metrics, cur_pm_df, valid_infos=rec_valid_infos)

                all_task_metrics_full = {"full": full_metrics}
                all_task_metrics_full, global_range = metrics.apply_global_processing_pipeline(
                    all_task_metrics=all_task_metrics_full,
                    bands_by_metric=bands_by_metric,
                    ratios_by_metric=ratios_by_metric,
                    baseline_metrics=None,
                    valid_infos=rec_valid_infos,
                )
                full_metrics_processed = all_task_metrics_full["full"]

                if r_idx == 0:
                    baseline_reference_norm = metrics.normalize_baseline_reference(
                        baseline_bp_stats=BL_BP_STATS_FULL,
                        baseline_ratio_stats=BL_RATIO_STATS_FULL,
                        baseline_pm_stats={},
                        global_ranges=global_range,
                        bands_by_metric=bands_by_metric,
                        ratios_by_metric=ratios_by_metric,
                    )
                    save_baseline_reference(full_record_path, baseline_reference_norm)
                    save_baseline_reference(save_path, baseline_reference_norm)

                metrics.save_task_results(
                    full_record_path, "full_record",
                    full_bp, full_bp_stats,
                    full_ratio, full_ratio_stats,
                    full_vars, full_vars_stats,
                    full_metrics_processed
                )
                metrics.save_processed_global(full_record_path, "full_record", full_metrics_processed)
                metrics.save_norm_global(full_record_path, "full_record", full_metrics_processed)
                _progress("FULL_RECORD", f"record {r_idx + 1}: saved in "
                                         f"{os.path.basename(full_record_path)}")
                print(f"  FULL_RECORD saved: {os.path.basename(full_record_path)}")

    def _run_task_record():
        """Process the recordings and split them into the TASK_RECORD segments (baseline and tasks)."""
        with temporary_processing_settings(**getattr(cst, "TASK_RECORD_SETTINGS", {})):
            print("\n==== Processing TASK_RECORD ====")
            records_task_epochs = []
            BL_BP_STATS_TASK = None
            BL_RATIO_STATS_TASK = None

            do_rej_task = cst.TASK_RECORD_SETTINGS.get("DO_REJECT", False)
            use_log_task = cst.TASK_RECORD_SETTINGS.get("USE_LOG_FOR_VARIATION", False)

            for r_idx, rec_data in enumerate(records_data):
                cur_cleaned_raw = rec_data['cleaned_raw']
                cur_raw_path = rec_data['raw_path_csv']
                cur_start_ts = rec_data['session_start_ts']
                cur_pm_df = rec_data['pm_df_valid']

                task_full_info = {
                    'label': 'Task_Record_Full_Source',
                    'value': 'Task_Record_Full_Source',
                    'marker_id': 'Task_Record_Full_Source',
                    'tmin': cst.EPOCH_SEC,
                    'tmax': cur_cleaned_raw.times[-1],
                    'tmin_win': 0.0,
                    'tmax_win': cur_cleaned_raw.times[-1],
                    'start_timestamp': cur_start_ts + cst.EPOCH_SEC,
                    'duration': cur_cleaned_raw.times[-1],
                    'pm_df': cur_pm_df,
                    'pm_row_ctx': {
                        'row0': 0,
                        'counter': cur_pm_df['EEG.Counter'].to_numpy(),
                        'timestamp': cur_pm_df['Timestamp'].to_numpy(),
                    }
                }

                _progress("TASK_RECORD", f"record {r_idx + 1}: epoching the signal"
                                         f"{' with autoreject' if do_rej_task else ''}, it may take a few minutes")
                task_full_epochs = processing.mne_processing.MNEProcessing.epoch_data(
                    cur_cleaned_raw, cur_raw_path, task_full_info, do_reject=do_rej_task
                )
                _progress("TASK_RECORD", f"record {r_idx + 1}: {len(task_full_epochs)} epochs, "
                                         f"computing bands and ratios")

                rec_valid_infos = [info for info in all_infos if info.get('rec_idx', 0) == r_idx]
                bl_after_proc = getattr(cst, "BL_MEDIAN_AFTER_PROCESSING", False)

                if bl_after_proc:
                    task_full_bp = features.calculate_bp_only(task_full_epochs, task_full_info)
                    task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_ratios_and_stats(
                        task_full_bp, task_full_info
                    )
                    if getattr(cst, "SMOOTH_DATA", False):
                        task_full_bp, task_full_ratio = metrics.smooth_raw_features(
                            bp_list=task_full_bp,
                            ratio_list=task_full_ratio,
                            valid_infos=rec_valid_infos
                        )
                else:
                    task_full_bp, task_full_bp_stats, task_full_ratio, task_full_ratio_stats = features.calculate_task_data(
                        task_full_epochs, task_full_info
                    )

                if r_idx == 0:
                    bl_stats_bp = split_epochs_list(task_full_bp, bl_stats_info)
                    bl_stats_ratio = split_epochs_list(task_full_ratio, bl_stats_info)
                    BL_BP_STATS_TASK = calculate_bp_stats_from_epochs(bl_stats_bp)
                    BL_RATIO_STATS_TASK = calculate_ratio_stats_from_epochs(bl_stats_ratio)

                records_task_epochs.append({
                    'bp': task_full_bp,
                    'ratio': task_full_ratio,
                    'pm_df': cur_pm_df,
                    'valid_infos': rec_valid_infos,
                })

            for r_idx, rec_epoch_data in enumerate(records_task_epochs):
                task_full_bp = rec_epoch_data['bp']
                task_full_ratio = rec_epoch_data['ratio']
                cur_pm_df = rec_epoch_data['pm_df']
                rec_valid_infos = rec_epoch_data['valid_infos']

                task_full_vars, task_full_vars_stats = features.calculate_task_variations_from_baseline(
                    BL_BP_STATS_TASK,
                    BL_RATIO_STATS_TASK,
                    task_full_bp, task_full_ratio,
                    get_log_variation=use_log_task
                )

                metric_obj = metrics.StdMetrics(BL_BP_STATS_TASK, BL_RATIO_STATS_TASK)
                task_full_metrics = metric_obj.calculate_raw_metrics(task_full_vars, apply_smoothing=not bl_after_proc)
                metrics.attach_pm_to_metrics(
                    task_full_metrics, cur_pm_df,
                    valid_infos=rec_valid_infos
                )

                all_task_metrics_full_source = {"full": task_full_metrics}
                all_task_metrics_full_source, global_range = metrics.apply_global_processing_pipeline(
                    all_task_metrics=all_task_metrics_full_source,
                    bands_by_metric=bands_by_metric,
                    ratios_by_metric=ratios_by_metric,
                    baseline_metrics=None,
                    valid_infos=rec_valid_infos,
                )
                rec_epoch_data['vars'] = task_full_vars
                rec_epoch_data['metrics_processed'] = all_task_metrics_full_source["full"]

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

            from collections import Counter
            canonical_names_all = [
                canonical_segment_name(info['label'], "Baseline" in info['label'])
                for info in all_infos
            ]
            canonical_counts = Counter(canonical_names_all)

            canonical_base_indices = {}
            next_index = 0
            for cname in canonical_names_all:
                if cname not in canonical_base_indices:
                    canonical_base_indices[cname] = next_index
                    next_index += 1

            canonical_seen = Counter()
            segment_names = []
            for cname in canonical_names_all:
                base_idx = canonical_base_indices[cname]
                if canonical_counts[cname] > 1:
                    canonical_seen[cname] += 1
                    segment_names.append(f"{base_idx}_{cname}_{canonical_seen[cname]}")
                else:
                    segment_names.append(f"{base_idx}_{cname}")

            segment_outputs = {}

            for info, name_seg in zip(all_infos, segment_names):
                label = info['label']
                is_baseline = "Baseline" in label
                r_idx = info.get('rec_idx', 0)
                rec_epoch_data = records_task_epochs[r_idx]

                seg_bp = split_epochs_list(rec_epoch_data['bp'], info)
                seg_ratio = split_epochs_list(rec_epoch_data['ratio'], info)
                seg_vars = split_epochs_list(rec_epoch_data['vars'], info)

                seg_metrics = {}
                for metric_key, epochs_list in rec_epoch_data['metrics_processed'].items():
                    seg_metrics[metric_key] = split_epochs_list(epochs_list, info)

                segment_outputs[name_seg] = {
                    'is_baseline': is_baseline,
                    'bp': seg_bp,
                    'ratio': seg_ratio,
                    'vars': seg_vars,
                    'metrics': seg_metrics,
                }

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
                        bucket['bp'], seg_bp_stats, BL_BP_STATS_TASK,
                        bucket['ratio'], seg_ratio_stats, BL_RATIO_STATS_TASK,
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
                _progress("TASK_RECORD", f"segment saved: {name_seg}")
                print(f"  TASK_RECORD split and saved: {name_seg}")

    def _run_eeg_processing():
        """Run FULL_RECORD and then TASK_RECORD, one after the other."""
        # FULL_RECORD and TASK_RECORD run one after the other, not in parallel.
        # Each applies its own settings by modifying the shared CONSTANTS
        # module (temporary_processing_settings): in parallel the second would
        # overwrite the settings of the first.
        t_full = threading.Thread(target=_guarded(_run_full_record), name="Thread-FULL_RECORD")
        t_task = threading.Thread(target=_guarded(_run_task_record), name="Thread-TASK_RECORD")
        t_full.start()
        t_full.join()
        t_task.start()
        t_task.join()

    # Outcome of the inference, returned to the caller (ANALYSIS_MULTI reports
    # a recording as PARTIAL when the inference did not complete).
    inference_status = {"ok": False, "error": ""}

    def _run_inference_worker():
        """Run the TSception inference on the recording, without failing the analysis on error."""
        try:
            from network.inference import run_inference_on_record
            ckpt_dir = checkpoint_dir
            if not ckpt_dir:
                ckpt_dir = os.path.join("network", "weights", "final_weights")
                if not os.path.isdir(ckpt_dir):
                    ckpt_dir = os.path.join("network", "weights")
            if os.path.isdir(ckpt_dir):
                print("\n[INFERENCE THREAD] Starting the TSception inference in the background...")
                try:
                    import torch
                    device_name = "GPU" if torch.cuda.is_available() else "CPU"
                except ImportError:
                    device_name = "CPU"
                _progress("INFERENCE", f"TSception inference started on {device_name}")
                t_inference = time.perf_counter()
                completed = run_inference_on_record(
                    record_dir=records_data[0]['folder'],
                    checkpoint_dir=ckpt_dir,
                    preloaded_models=preloaded_models,
                    non_interactive=True
                )
                inference_sec = time.perf_counter() - t_inference
                if completed:
                    inference_status["ok"] = True
                    print("[INFERENCE THREAD] TSception inference completed.")
                    _progress("INFERENCE", f"TSception inference completed in {inference_sec:.0f} s")
                else:
                    inference_status["error"] = "inference aborted (see the log)"
                    print("[INFERENCE THREAD] TSception inference aborted.")
                    _progress("INFERENCE", "TSception inference aborted")
            else:
                inference_status["error"] = f"checkpoint folder not found: {ckpt_dir}"
                print(f"[INFERENCE THREAD] Checkpoint folder not found: {ckpt_dir}")
                _progress("INFERENCE", f"skipped, checkpoint folder not found: {ckpt_dir}")
        except Exception as exc:
            # The inference stays non-blocking: an error here must not fail the
            # analysis. The full traceback is shown, though, not only the message.
            inference_status["error"] = f"{type(exc).__name__}: {exc}"
            _progress("INFERENCE", f"failed: {type(exc).__name__}: {exc}")
            print(f"[INFERENCE THREAD] Error during the inference: {exc}", file=sys.stderr)
            traceback.print_exc()

    thread_eeg = threading.Thread(target=_guarded(_run_eeg_processing), name="Thread-EEG")
    thread_inf = threading.Thread(target=_guarded(_run_inference_worker), name="Thread-INFERENCE")

    _progress("START", "processing starts: FULL_RECORD and then TASK_RECORD, "
                       "with the inference in parallel")
    thread_eeg.start()
    thread_inf.start()

    # Wait for both flows to finish
    thread_eeg.join()
    thread_inf.join()

    # A failed thread must not pass for a successful run: the error is printed
    # in full and then re-raised, so the process exits with a non-zero code
    # and the caller sees FAIL instead of OK.
    if thread_errors:
        for failed_name, _failed_exc, failed_trace in thread_errors:
            print(f"\n[ERROR] Thread {failed_name} ended with an exception:", file=sys.stderr)
            print(failed_trace, file=sys.stderr)
        first_name, first_exc, _first_trace = thread_errors[0]
        raise RuntimeError(
            f"Processing aborted: {len(thread_errors)} thread(s) ended with an error. "
            f"First error in thread {first_name}: {type(first_exc).__name__}: {first_exc}"
        ) from first_exc

    # Final merge of the inferences into the output files
    try:
        metrics.attach_inferences_to_results(save_path)
    except Exception as exc:
        warning(f"could not attach the inferences to the results: the files in "
                f"ANALYSIS_RES stay without the inference columns: {exc}")
        traceback.print_exc()

    _progress("END", "processing completed")
    print_settings_summary()
    return inference_status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EEG analysis pipeline")
    parser.add_argument(
        "--raw-path",
        dest="raw_path",
        default=None,
        help="Absolute path to .pm.bp.csv or .pm.bp.fe.csv file to process"
    )
    parser.add_argument(
        "--checkpoint-dir",
        dest="checkpoint_dir",
        default=None,
        help="Folder with the TSception weights (default: network/weights/final_weights)"
    )
    args = parser.parse_args()
    main(raw_path_csv=args.raw_path, checkpoint_dir=args.checkpoint_dir)
