"""inference.py — EEG inference on EDF / CSV files from Emotiv MN8.

Supported architectures: TSception.

Operational workflow:
1) Select raw EEG and corresponding *_intervalMarker.csv in recording directory.
2) Extract valid task intervals from marker timestamps.
3) Filter and standardize concatenated EEG signal.
4) Execute PyTorch model inference per task.
5) Export full record predictions to RESULTS/<record>/FULL_RECORD/INFERENCE
   and segmented task predictions to RESULTS/<record>/TASK_RECORD/INFERENCE.
"""

# Standard dependencies
import os
import sys
import glob
import argparse
import warnings
import re
import builtins
import traceback
from datetime import datetime, timezone

import scipy.signal
warnings.filterwarnings("ignore")

# GUI dialogs
import tkinter as tk
from tkinter import filedialog, messagebox

# Numerics
import numpy as np
from scipy.signal import resample_poly, welch

# PyTorch
import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

# Pandas
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import modules.CONSTANTS as cst


# Configuration constants
FS_ORIGINAL    = cst.SAMPLING_FREQ_HZ
WINDOW_SEC     = 4.0
STEP_SEC       = cst.STEP_SEC
WINDOW_SAMPLES = int(WINDOW_SEC * FS_ORIGINAL)   # 512
STEP_SAMPLES   = int(STEP_SEC   * FS_ORIGINAL)
INPUT_SIZE     = (1, 2, WINDOW_SAMPLES)

def update_constants(win_sec):
    """Update window duration and dependent sample-count constants."""
    global WINDOW_SEC, WINDOW_SAMPLES, STEP_SAMPLES, INPUT_SIZE
    WINDOW_SEC     = float(win_sec)
    WINDOW_SAMPLES = int(WINDOW_SEC * FS_ORIGINAL)
    STEP_SAMPLES   = int(STEP_SEC   * FS_ORIGINAL)
    INPUT_SIZE     = (1, 2, WINDOW_SAMPLES)
    print(f"[CONFIG] Finestra impostata a {WINDOW_SEC}s ({WINDOW_SAMPLES} campioni)")

STEW_LABELS_2 = {0: 'LowMWL', 1: 'HighMWL'}
STEW_LABELS_3 = {0: 'Relaxed', 1: 'NormalWL', 2: 'HighWL'}
STEW_LABELS_4 = {0: 'Relaxed', 1: 'NormalWL', 2: 'ModerateWL', 3: 'HighWL'}
SAM40_LABELS = {0: 'Relax',   1: 'Stress'}
MSD_LABELS = {0: 'Relax', 1: 'Stress'}

# Recording channels per device
MN8_CHANNELS          = ['T7', 'T8']

def get_label_map(dataset, num_classes):
    """Return dictionary mapping numeric class indices to qualitative labels."""
    if dataset == 'sam40':
        return SAM40_LABELS
    if dataset == 'stew':
        if num_classes == 2:
            return STEW_LABELS_2
        elif num_classes == 4:
            return STEW_LABELS_4
        return STEW_LABELS_3
    if dataset == 'msd':
        return MSD_LABELS
    return {i: f"Class_{i}" for i in range(num_classes)}

BANDS = cst.BANDS

CUDA = torch.cuda.is_available()

_ORIGINAL_PRINT = builtins.print


def configure_output():
    """Configure minimal console output filter for batch mode."""
    def _filtered_print(*args, **kwargs):
        msg = " ".join(str(a) for a in args)
        if "[SAVE]" in msg or "[ABORT]" in msg:
            _ORIGINAL_PRINT(*args, **kwargs)

    builtins.print = _filtered_print


def _processed_prob_class_1(values: np.ndarray, timestamps_sec: np.ndarray | None = None, valid_intervals: list | None = None) -> np.ndarray:
    """Normalize class 1 probability to [0, 1] using min-max scaling across valid segment pool."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if not np.any(valid_mask):
        return out

    if valid_intervals is not None and timestamps_sec is not None:
        ts = np.asarray(timestamps_sec, dtype=np.float64)
        in_pool = np.zeros(len(arr), dtype=bool)
        for interval in valid_intervals:
            s_start = float(interval.get('start_sec', interval.get('tmin', 0.0)))
            s_end = float(interval.get('end_sec', interval.get('tmax', 0.0)))
            w_start = ts
            w_end = ts + WINDOW_SEC
            in_pool |= (w_end > s_start + 1e-5) & (w_start < s_end - 1e-5)

        pool_mask = valid_mask & in_pool
        if np.any(pool_mask):
            vmin = float(np.nanmin(arr[pool_mask]))
            vmax = float(np.nanmax(arr[pool_mask]))
        else:
            vmin = float(np.nanmin(arr[valid_mask]))
            vmax = float(np.nanmax(arr[valid_mask]))
    else:
        vmin = float(np.nanmin(arr[valid_mask]))
        vmax = float(np.nanmax(arr[valid_mask]))

    if abs(vmax - vmin) < 1e-12:
        out[valid_mask] = 0.5
    else:
        out[valid_mask] = np.clip((arr[valid_mask] - vmin) / (vmax - vmin), 0.0, 1.0)
    return out

# Models

from network.networks import TSception

# Model Factory

def standardize_raw_data(data: np.ndarray) -> np.ndarray:
    """Standardize multi-channel signal per-channel to zero mean and unit variance."""
    data = data.copy().astype(np.float32)
    for ch in range(data.shape[0]):
        mu = np.mean(data[ch])
        sd = np.std(data[ch])
        if sd < 1e-8:
            sd = 1.0
        data[ch] = (data[ch] - mu) / sd
    return data

def get_model(model_name: str, num_classes: int,
              input_size: tuple, hp: dict) -> nn.Module:
    """Instantiate neural network model architecture."""
    if model_name in ('TSception', 'tsception'):
        return TSception(num_classes, input_size, FS_ORIGINAL,
                         hp.get('num_T', 15), hp.get('num_S', 6),
                         hp.get('hidden', 32), hp.get('dropout', 0.5))
    raise ValueError(f'Modello non riconosciuto: {model_name} '
                     f'(supportati: TSception)')

# Preprocessing

def filter_signal(data: np.ndarray, fs: float = FS_ORIGINAL) -> np.ndarray:
    """Apply bandpass (2-45 Hz), notch filters (50 & 60 Hz), and DC removal."""
    nyquist = fs / 2
    # 1. Bandpass 2-45 Hz (Butterworth ordine 3 come da richiesta)
    b_bp, a_bp = scipy.signal.butter(3, [2 / nyquist, 45 / nyquist], btype='band')

    # 2. Notch 50 Hz e 60 Hz (Butterworth ordine 2 bandstop)
    b_notch50, a_notch50 = scipy.signal.butter(2, [49 / nyquist, 51 / nyquist], btype='bandstop')
    b_notch60, a_notch60 = scipy.signal.butter(2, [59 / nyquist, 61 / nyquist], btype='bandstop')

    # Rimozione DC offset (sottrazione della media per ciascun canale)
    data_no_dc = data.copy().astype(np.float64)
    for ch in range(data_no_dc.shape[0]):
        data_no_dc[ch] = data_no_dc[ch] - np.mean(data_no_dc[ch])

    filtered = np.zeros_like(data_no_dc)
    for ch in range(data_no_dc.shape[0]):
        # Notch 50
        temp = scipy.signal.filtfilt(b_notch50, a_notch50, data_no_dc[ch])
        # Notch 60
        temp = scipy.signal.filtfilt(b_notch60, a_notch60, temp)
        # Bandpass
        filtered[ch] = scipy.signal.filtfilt(b_bp, a_bp, temp)

    return filtered.astype(np.float32)


def sliding_window(data: np.ndarray, pad_last: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Slice multi-channel array into standardized overlapping windows."""
    windows, start = [], 0
    while start + WINDOW_SAMPLES <= data.shape[1]:
        win = data[:, start:start + WINDOW_SAMPLES].copy().astype(np.float32)
        w_mean = np.mean(win, axis=-1, keepdims=True)
        w_std  = np.std(win,  axis=-1, keepdims=True)
        w_std[w_std < 1e-8] = 1.0
        win = (win - w_mean) / w_std
        windows.append(win)
        start += STEP_SAMPLES

    is_partial = []
    for _ in windows:
        is_partial.append(False)

    # Optional trailing partial window
    if pad_last and start < data.shape[1]:
        partial = data[:, start:]
        n_pad   = WINDOW_SAMPLES - partial.shape[1]

        mode   = 'reflect' if partial.shape[1] > 1 else 'edge'
        padded = np.pad(partial, ((0, 0), (0, n_pad)), mode=mode).astype(np.float32)

        w_mean = np.mean(padded, axis=-1, keepdims=True)
        w_std  = np.std(padded,  axis=-1, keepdims=True)
        w_std[w_std < 1e-8] = 1.0
        padded = (padded - w_mean) / w_std

        windows.append(padded)
        is_partial.append(True)

    if not windows:
        n_c = data.shape[0] if data.ndim > 1 else 2
        empty_w    = np.empty((0, 1, n_c, WINDOW_SAMPLES), dtype=np.float32)
        empty_mask = np.empty((0,), dtype=bool)
        return empty_w, empty_mask

    arr  = np.array(windows, dtype=np.float32)[:, np.newaxis, :, :]
    mask = np.array(is_partial, dtype=bool)
    return arr, mask


def extract_features(windows: np.ndarray, fs: int = FS_ORIGINAL) -> np.ndarray:
    """Extract bandpower, Hjorth parameters, and hemispheric asymmetry features."""
    N, _, n_chan, T = windows.shape
    n_bands = len(BANDS)
    n_features = (n_chan * (n_bands + 2)) + n_bands
    feats = np.zeros((N, n_features), dtype=np.float32)
    nperseg = min(T, fs)

    for i in range(N):
        ch_powers = []
        for ch in range(n_chan):
            sig = windows[i, 0, ch, :]
            freqs, psd = welch(sig, fs=fs, nperseg=nperseg)
            total_power = np.sum(psd[(freqs >= 4) & (freqs <= 45)])
            if total_power == 0:
                total_power = 1.0

            band_powers = []
            for lo, hi in BANDS.values():
                mask = (freqs >= lo) & (freqs < hi)
                rel_power = np.sum(psd[mask]) / total_power
                band_powers.append(rel_power)
            ch_powers.append(band_powers)

            dy  = np.diff(sig)
            ddy = np.diff(dy)
            var_y   = np.var(sig) or 1.0
            var_dy  = np.var(dy)  or 1.0
            var_ddy = np.var(ddy) or 1.0
            mobility   = np.sqrt(var_dy / var_y)
            complexity = np.sqrt(var_ddy / var_dy) / mobility

            base_idx = ch * (n_bands + 2)
            feats[i, base_idx:base_idx + n_bands] = np.log1p(band_powers)
            feats[i, base_idx + n_bands]     = mobility
            feats[i, base_idx + n_bands + 1] = complexity

        offset = n_chan * (n_bands + 2)
        for b in range(n_bands):
            feats[i, offset + b] = (np.log1p(ch_powers[0][b]) -
                                    np.log1p(ch_powers[1][b]))
    return feats

# EDF / CSV Loading

def _resample_if_needed(data: np.ndarray, fs_in: float) -> np.ndarray:
    """Resample multi-channel signal to FS_ORIGINAL if input frequency differs."""
    if abs(fs_in - FS_ORIGINAL) < 1:
        return data
    print(f"  [INFO] Ricampionamento {fs_in:.1f} Hz → {FS_ORIGINAL} Hz …")
    from math import gcd
    g = gcd(int(fs_in), FS_ORIGINAL)
    up   = FS_ORIGINAL // g
    down = int(fs_in)  // g
    resampled = np.zeros(
        (data.shape[0], int(data.shape[1] * up / down)), dtype=np.float32)
    for ch in range(data.shape[0]):
        resampled[ch] = resample_poly(data[ch], up, down).astype(np.float32)
    return resampled


def load_edf(path: str):
    """Load Emotiv EDF file for MN8 (T7, T8)."""
    try:
        import mne
    except ImportError:
        sys.exit("Errore: 'mne' non installato. Esegui:  pip install mne")

    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    fs  = raw.info['sfreq']
    ch_names_lower = [c.lower() for c in raw.ch_names]

    def _find(token):
        return next((i for i, n in enumerate(ch_names_lower) if token in n), None)

    t7_idx  = _find('t7')
    t8_idx  = _find('t8')

    if t7_idx is None or t8_idx is None:
        print(f"  [WARN] Canali T7/T8 non trovati. "
              f"Canali disponibili: {raw.ch_names}")
        print("  [INFO] Uso i primi due canali.")
        t7_idx, t8_idx = 0, 1

    data = raw.get_data(picks=[t7_idx, t8_idx]).astype(np.float32)
    data = _resample_if_needed(data, fs)
    print(f"  [EDF] {os.path.basename(path)} | device: MN8 | "
              f"canali: [{raw.ch_names[t7_idx]}, {raw.ch_names[t8_idx]}] | "
              f"campioni: {data.shape[1]} ({data.shape[1]/FS_ORIGINAL:.1f}s)")
    return data, list(MN8_CHANNELS), 'mn8'


def load_csv(path: str):
    """Load Emotiv CSV file for MN8 (T7, T8)."""
    import pandas as pd

    df = pd.read_csv(path, header=1)
    cols_lower = {c.lower(): c for c in df.columns}

    def _find_col(token):
        return cols_lower.get(f'eeg.{token}') or next((cols_lower[k] for k in cols_lower if token in k), None)

    t7_col  = _find_col('t7')
    t8_col  = _find_col('t8')

    if t7_col and t8_col:
        data = df[[t7_col, t8_col]].to_numpy(dtype=np.float32).T
        ch_names_out = list(MN8_CHANNELS)
        device = 'mn8'
        print(f"  [CSV] device: MN8 | Colonne usate: [{t7_col}, {t8_col}]")
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            sys.exit("Errore: CSV non contiene almeno 2 colonne numeriche.")
        print(f"  [WARN] Colonne T7/T8 non trovate. "
              f"Uso: [{numeric_cols[0]}, {numeric_cols[1]}]")
        data = df[numeric_cols[:2]].to_numpy(dtype=np.float32).T
        ch_names_out = list(MN8_CHANNELS)
        device = 'mn8'

    fs_in = FS_ORIGINAL
    time_col = next((cols_lower[k] for k in cols_lower
                     if k in ('timestamp', 'time', 'times', 't')), None)
    if time_col is not None:
        times = df[time_col].to_numpy(dtype=np.float64)
        diffs = np.diff(times)
        med_dt = np.median(diffs)
        if med_dt > 0:
            fs_in = 1.0 / med_dt
            print(f"  [CSV] Frequenza stimata dalla colonna '{time_col}': "
                  f"{fs_in:.2f} Hz")

    data = _resample_if_needed(data, fs_in)
    print(f"  [CSV] {os.path.basename(path)} | campioni: {data.shape[1]} "
          f"({data.shape[1]/FS_ORIGINAL:.1f}s)")
    return data, ch_names_out, device


def load_signal(path: str):
    """Dispatch file loading based on file extension (.edf, .csv, .tsv)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.edf':
        return load_edf(path)
    elif ext in ('.csv', '.tsv'):
        return load_csv(path)
    else:
        sys.exit(f"Formato non supportato: {ext}  (usare .edf o .csv)")


def find_interval_marker_file(eeg_path: str) -> str:
    """Locate matching *_intervalMarker.csv file within the same directory."""
    base_dir = os.path.dirname(eeg_path)
    marker_files = sorted(glob.glob(os.path.join(base_dir, "*_intervalMarker.csv")))
    if not marker_files:
        return ""

    eeg_base = os.path.splitext(os.path.basename(eeg_path))[0].lower()
    for marker in marker_files:
        marker_name = os.path.basename(marker).lower()
        if eeg_base in marker_name:
            return marker

    if len(marker_files) > 1:
        print("  [WARN] Trovati più file _intervalMarker.csv. Uso il primo in ordine alfabetico.")
    return marker_files[0]


def _edf_start_unix(path: str):
    """Extract start timestamp in UNIX seconds from EDF header if present."""
    try:
        import mne
        raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
        meas_date = raw.info.get('meas_date')
        if meas_date is None:
            return None
        if isinstance(meas_date, tuple):
            sec, usec = meas_date
            return float(sec) + (float(usec) / 1_000_000.0)
        if isinstance(meas_date, datetime):
            if meas_date.tzinfo is None:
                meas_date = meas_date.replace(tzinfo=timezone.utc)
            return meas_date.timestamp()
        return None
    except Exception:
        return None


def _recording_start_unix_from_marker(marker_path: str):
    """Estimate recording UNIX start timestamp from marker timestamp and latency."""
    try:
        df = pd.read_csv(marker_path)
        if 'timestamp' not in df.columns or 'latency' not in df.columns:
            return None
        ts = np.asarray(pd.to_numeric(df['timestamp'], errors='coerce'), dtype=np.float64)
        lat = np.asarray(pd.to_numeric(df['latency'], errors='coerce'), dtype=np.float64)
        valid = np.isfinite(ts) & np.isfinite(lat)
        if not np.any(valid):
            return None
        return float(np.nanmedian(ts[valid] - lat[valid]))
    except Exception:
        return None


def load_valid_intervals(marker_path: str, eeg_path: str, total_samples: int, fs: int = FS_ORIGINAL):
    """Load valid non-overlapping task intervals from interval marker CSV."""
    if not os.path.exists(marker_path):
        return []

    df = pd.read_csv(marker_path)
    required = {'latency', 'duration'}
    if not required.issubset(set(df.columns)):
        print(f"  [WARN] Marker senza colonne richieste {required}: {marker_path}")
        return []

    lat = np.asarray(pd.to_numeric(df['latency'], errors='coerce'), dtype=np.float64)
    dur = np.asarray(pd.to_numeric(df['duration'], errors='coerce'), dtype=np.float64)

    starts = lat.copy()
    ext = os.path.splitext(eeg_path)[1].lower()

    if ext == '.edf' and 'timestamp' in df.columns:
        rec_start_unix = _edf_start_unix(eeg_path)
        ts = np.asarray(pd.to_numeric(df['timestamp'], errors='coerce'), dtype=np.float64)
        valid = np.isfinite(ts) & np.isfinite(lat)
        if rec_start_unix is not None and np.any(valid):
            ts_lat = ts - rec_start_unix
            delta = ts_lat - lat
            delta_med = np.nanmedian(delta[valid])
            if np.isfinite(delta_med) and abs(abs(delta_med) - 3600.0) <= 180.0:
                print(f"  [INFO] Riallineamento marker EDF applicato (offset ~{delta_med:.1f}s)")
                ts_lat = ts_lat - delta_med
            starts = np.where(np.isfinite(ts_lat), ts_lat, starts)

    total_sec = total_samples / float(fs)
    task_col = None
    for candidate in ("type", "task", "label", "name"):
        if candidate in df.columns:
            task_col = candidate
            break

    tasks = []
    for row_idx, (s, d) in enumerate(zip(starts, dur)):
        if not (np.isfinite(s) and np.isfinite(d)):
            continue
        if d <= 0:
            continue
        start_sec = max(0.0, float(s))
        end_sec = min(total_sec, float(s + d))
        if end_sec <= start_sec:
            continue
        raw_label = f"task{len(tasks) + 1}"
        if task_col is not None:
            val = str(df.iloc[row_idx][task_col]).strip()
            if val and val.lower() != 'nan':
                raw_label = val
        tasks.append({
            'task_index': len(tasks) + 1,
            'task_label': raw_label,
            'start_sec': start_sec,
            'end_sec': end_sec,
            'marker_timestamp': float(df.iloc[row_idx]['timestamp']) if 'timestamp' in df.columns else np.nan,
            'marker_latency': float(df.iloc[row_idx]['latency']) if 'latency' in df.columns else np.nan,
            'marker_duration': float(df.iloc[row_idx]['duration']) if 'duration' in df.columns else np.nan,
        })

    sorted_tasks = sorted(tasks, key=lambda t: t['start_sec'])
    for i in range(1, len(sorted_tasks)):
        prev = sorted_tasks[i - 1]
        cur = sorted_tasks[i]
        if cur['start_sec'] < prev['end_sec']:
            raise ValueError(
                "Marker sovrapposti rilevati: "
                f"task '{prev['task_label']}' ({prev['start_sec']:.3f}-{prev['end_sec']:.3f}s) "
                f"e task '{cur['task_label']}' ({cur['start_sec']:.3f}-{cur['end_sec']:.3f}s)."
            )

    print(f"  [INFO] Task validi dal marker: {len(tasks)}")
    return tasks


def extract_interval_segment(data: np.ndarray, start_sec: float, end_sec: float, fs: int = FS_ORIGINAL) -> np.ndarray:
    """Extract temporal segment slice [start_sec, end_sec] from signal array."""
    n_samples = data.shape[1]
    i0 = max(0, int(round(start_sec * fs)))
    i1 = min(n_samples, int(round(end_sec * fs)))
    if i1 <= i0:
        return np.empty((data.shape[0], 0), dtype=np.float32)
    return data[:, i0:i1].astype(np.float32)


def get_dataset_windows(dataset: str, device: str, data_full: np.ndarray,
                         ch_names_full: list, windows_global: np.ndarray,
                         mask_global: np.ndarray, cache: dict):
    """Obtain sliding windows matching channel requirements of target dataset and device."""
    return windows_global, mask_global


# Checkpoint Loading

def _dataset_from_path(ckpt_path: str) -> str:
    """Infer dataset identifier (sam40 / stew / msd) from checkpoint filepath."""
    p = ckpt_path.lower()
    if 'sam40' in p:
        return 'sam40'
    if 'stew' in p:
        return 'stew'
    if 'msd' in p:
        return 'msd'
    return 'unknown'


def _model_from_path(ckpt_path: str) -> str:
    """Infer model architecture name from checkpoint filepath."""
    p = ckpt_path.lower()
    if 'tsception' in p:
        return 'TSception'
    return 'unknown'


def get_num_channels(device: str, dataset: str) -> int:
    """Return expected channel count for MN8 device (2 channels: T7, T8)."""
    return len(MN8_CHANNELS)


def select_channels_for_dataset(data_full: np.ndarray, ch_names_full: list,
                                 device: str, dataset: str):
    """Return data and channels for MN8 (T7, T8)."""
    return data_full, ch_names_full


def load_pytorch_checkpoint(ckpt_path: str, device: str = 'mn8'):
    """Load PyTorch checkpoint file and instantiate configured model architecture."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model_name  = ckpt.get('model_name',  _model_from_path(ckpt_path))
    hp          = ckpt.get('hp',          {})
    dataset     = _dataset_from_path(ckpt_path)

    state_dict = ckpt['state_dict']
    num_classes = 2 if dataset == 'sam40' else 3
    for k in reversed(list(state_dict.keys())):
        if 'weight' in k and state_dict[k].ndim == 2:
            num_classes = state_dict[k].shape[0]
            break

    n_channels = get_num_channels(device, dataset)
    input_size = (1, n_channels, WINDOW_SAMPLES)

    model = get_model(model_name, num_classes, input_size, hp)
    model.load_state_dict(state_dict)
    model.eval()
    if CUDA:
        model = model.cuda()

    meta = {
        'model_name':  model_name,
        'dataset':     dataset,
        'num_classes': num_classes,
        'hp':          hp,
        'fold':        ckpt.get('fold', '?'),
        'accuracy':    ckpt.get('accuracy', None),
        'macro_f1':    ckpt.get('macro_f1', None),
        'train_mean':  ckpt.get('train_mean', 0.0),
        'train_std':   ckpt.get('train_std', 1.0),
    }
    return model, meta

# Inference and Continuous Probability

def infer_pytorch(model: nn.Module, windows: np.ndarray, return_probs: bool = False) -> np.ndarray:
    """
    Esegue l'inferenza su tutti i windows.
    Se return_probs=True, restituisce le probabilità continue estratte
    applicando Softmax ai logit grezzi della rete.
    """
    model.eval()
    all_outputs = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(windows[i:i + batch_size]).float()
            if CUDA:
                xb = xb.cuda()
            out = model(xb) # out contiene i logit crudi

            if return_probs:
                # Applica Softmax per estrarre le probabilità continue (da 0.0 a 1.0)
                probs = torch.softmax(out, dim=1).cpu().numpy()
                all_outputs.append(probs)
            else:
                pred = torch.argmax(out, dim=1).cpu().numpy()
                all_outputs.append(pred)

    return np.concatenate(all_outputs)


def majority_vote(preds: np.ndarray) -> int:
    """Return class label with maximum vote count across predictions."""
    counts = np.bincount(preds)
    return int(np.argmax(counts))


def print_result(meta: dict, preds: np.ndarray):
    """Print formatted inference prediction summary and vote distribution."""
    num_classes = meta['num_classes']
    label_map = get_label_map(meta['dataset'], num_classes)

    counts = np.bincount(preds, minlength=num_classes)
    total  = len(preds)
    vote   = majority_vote(preds)
    label  = label_map.get(vote, str(vote))

    border = "─" * 60
    print(f"\n{border}")
    print(f"  Modello  : {meta['model_name']}")
    print(f"  Dataset  : {meta['dataset'].upper()}  "
          f"({num_classes} classi)")
    if meta['accuracy'] is not None:
        acc_str = f"{meta['accuracy']:.3f}" if meta['accuracy'] is not None else "N/A"
        f1_str = f"{meta['macro_f1']:.3f}" if meta['macro_f1'] is not None else "N/A"
        print(f"  Acc training: {acc_str}   F1: {f1_str}")
    print(f"  Finestre processate: {total}")
    print(f"  Distribuzione voti:")
    for cls_idx, cls_name in label_map.items():
        bar = "█" * int(30 * counts[cls_idx] / max(total, 1))
        print(f"    [{cls_idx}] {cls_name:<10} : {counts[cls_idx]:4d}  {bar}")
    print(f"\n  ► Predizione finale (majority vote): "
          f"[{vote}] {label.upper()}")
    print(border)

# Checkpoint Discovery

def _extract_ds_model(text: str):
    """Extract dataset and model tokens from string representation."""
    t = text.lower()
    dataset = 'sam40' if 'sam40' in t else ('stew' if 'stew' in t else ('msd' if 'msd' in t else None))
    model = None
    if 'tsception' in t:
        model = 'TSception'
    return dataset, model


def deduce_params_from_path(path: str):
    """Infer dataset and model name from directory hierarchy."""
    basename = os.path.splitext(os.path.basename(path))[0]
    ds, mod = _extract_ds_model(basename)

    if not ds or not mod:
        parent_name = os.path.basename(os.path.normpath(path))
        ds2, mod2 = _extract_ds_model(parent_name)
        ds  = ds  or ds2
        mod = mod or mod2

    if not ds or not mod:
        grandparent_name = os.path.basename(os.path.dirname(os.path.normpath(path)))
        ds3, mod3 = _extract_ds_model(grandparent_name)
        ds  = ds  or ds3
        mod = mod or mod3

    return ds, mod


def ask_missing_params(dataset, model):
    """Prompt user for missing dataset or model architecture parameters."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    if not dataset:
        print("\n[?] Dataset non rilevato automaticamente.")
        print("Scegli dataset:")
        print("  1: SAM40")
        print("  2: STEW")
        print("  3: MSD")
        ds_idx = input("Scelta (1/2/3): ")
        dataset = {'1': 'sam40', '2': 'stew', '3': 'msd'}.get(ds_idx, 'sam40')

    if not model:
        print("\n[?] Modello non rilevato automaticamente.")
        model = 'TSception'

    root.destroy()
    return dataset, model


def collect_checkpoints(ckpt_dir: str):
    """Discover valid PyTorch checkpoint files (.pt) within directory."""
    pt_all = sorted(glob.glob(os.path.join(ckpt_dir, '**', '*.pt'), recursive=True))
    pt_all = [p for p in pt_all if _model_from_path(p) == 'TSception']

    print(f"  [INFO] Checkpoint validi trovati: {len(pt_all)} .pt")
    return pt_all, []

# GUI Dialogs

def _make_root() -> tk.Tk:
    """Initialize topmost hidden Tkinter root window."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    root.lift()
    root.focus_force()
    return root

def ask_record_dir() -> str:
    """Open folder dialog to select subject recording directory."""
    root = _make_root()
    records_dir = os.path.join(os.getcwd(), 'RECORDS')
    path = filedialog.askdirectory(
        parent=root,
        title="Seleziona la cartella della registrazione (es. Sub39)",
        initialdir=records_dir if os.path.isdir(records_dir) else os.getcwd()
    )
    root.destroy()
    return path

def ask_checkpoint_dir() -> str:
    """Open folder dialog to select model checkpoints directory."""
    root = _make_root()
    weights_dir = os.path.join(os.getcwd(), 'network', 'weights')
    path = filedialog.askdirectory(
        parent=root,
        title="Seleziona la cartella dei checkpoint (checkpoints/)",
        initialdir=weights_dir if os.path.isdir(weights_dir) else os.getcwd()
    )
    root.destroy()
    return path

# CSV Export and Main Pipeline

def save_inference_csv(results, eeg_path, valid_intervals=None, full_record_subfolder="FULL_RECORD", custom_results_dir=None):
    """Export global and per-task prediction CSV files under RESULTS directory."""
    if not results:
        return

    if custom_results_dir is not None:
        base_results_dir = custom_results_dir
    else:
        session_dir = os.path.dirname(eeg_path)
        norm_path = os.path.normpath(session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]

        base_results_dir = None
        for i, part in enumerate(parts):
            if part.lower() == 'records':
                parts[i] = 'RESULTS'
                mapped_tail = os.path.join(*parts) if parts else ''
                if has_root:
                    mapped_tail = os.sep + mapped_tail if mapped_tail else os.sep
                base_results_dir = f"{drive}{mapped_tail}" if drive else mapped_tail
                break

        if base_results_dir is None:
            record_name = os.path.basename(session_dir)
            base_results_dir = os.path.join(os.getcwd(), "RESULTS", record_name)

    if valid_intervals is None:
        session_dir = os.path.dirname(eeg_path)
        marker_candidates = glob.glob(os.path.join(session_dir, "*_intervalMarker.csv"))
        if marker_candidates and os.path.exists(marker_candidates[0]):
            try:
                raw_tasks = load_valid_intervals(marker_candidates[0], eeg_path, total_samples=10**9, fs=FS_ORIGINAL)
                bl_tasks = [t for t in raw_tasks if "baseline" in str(t.get('task_label', '')).lower()]
                if bl_tasks:
                    closed_candidates = [t for t in bl_tasks if "closed" in str(t.get('task_label', '')).lower()]
                    sel_bl = closed_candidates[0] if closed_candidates else bl_tasks[0]
                else:
                    sel_bl = None
                non_bl = [t for t in raw_tasks if "baseline" not in str(t.get('task_label', '')).lower()]
                valid_intervals = ([sel_bl] if sel_bl is not None else []) + non_bl
            except Exception:
                valid_intervals = None

    from collections import Counter
    task_counts = Counter()
    for entry in results:
        task_idx = entry.get('task_index', 'na')
        is_glob = False
        try:
            if int(task_idx) == 0:
                is_glob = True
        except (ValueError, TypeError):
            pass
        if not is_glob:
            t_lbl_raw = str(entry.get('task_label', f'task{task_idx}')).strip()
            t_lbl = re.sub(r'[^A-Za-z0-9_-]+', '_', t_lbl_raw).strip('_') or 'task'
            task_counts[(entry['dataset'], entry['model_name'], t_lbl)] += 1

    task_occurrences = Counter()
    for entry in results:
        dataset = entry['dataset']
        model   = entry['model_name']
        num_classes = entry['num_classes']
        task_idx = entry.get('task_index', 'na')
        task_label_raw = str(entry.get('task_label', f'task{task_idx}')).strip()
        task_label = re.sub(r'[^A-Za-z0-9_-]+', '_', task_label_raw).strip('_') or 'task'

        is_global = False
        try:
            if int(task_idx) == 0:
                is_global = True
        except (ValueError, TypeError):
            pass

        if is_global:
            out_dir = os.path.join(base_results_dir, full_record_subfolder, "INFERENCE")
        else:
            out_dir = os.path.join(base_results_dir, "TASK_RECORD", "INFERENCE")

        os.makedirs(out_dir, exist_ok=True)
        key = (dataset, model, task_label)
        if not is_global and task_counts[key] > 1:
            task_occurrences[key] += 1
            filename = f"inference_results_{dataset}_{model}_{task_label}{task_occurrences[key]}.csv"
        else:
            filename = f"inference_results_{dataset}_{model}_{task_label}.csv"
        out_path = os.path.join(out_dir, filename)

        preds = entry['preds']
        probs = entry['probs']  # Probabilità continue estratte
        label_map = get_label_map(dataset, num_classes)
        pred_labels = [label_map.get(int(p), str(p)) for p in preds]

        starts_clipped = entry.get('starts_clipped')
        ends_clipped = entry.get('ends_clipped')
        marker_ts = entry.get('marker_timestamp', np.nan)
        marker_lat = entry.get('marker_latency', np.nan)

        if starts_clipped is not None and ends_clipped is not None:
            start_ts = starts_clipped
            end_ts = ends_clipped
            if not np.isnan(marker_ts) and not np.isnan(marker_lat):
                timestamp_rel = marker_lat + starts_clipped
                timestamp_unix = marker_ts + starts_clipped
            else:
                timestamp_rel = np.asarray(entry.get('timestamp_sec_global'), dtype=np.float64)
                rec_start_unix = float(entry.get('recording_start_unix', np.nan))
                if np.isfinite(rec_start_unix):
                    timestamp_unix = rec_start_unix + timestamp_rel
                else:
                    timestamp_unix = np.full(len(preds), np.nan, dtype=np.float64)
        else:
            local_ts = np.arange(len(preds), dtype=np.float64) * STEP_SEC
            timestamp_rel = np.asarray(entry.get('timestamp_sec_global', local_ts), dtype=np.float64)
            task_duration = entry['task_end_sec'] - entry['task_start_sec']
            start_ts = local_ts
            end_ts = np.minimum(local_ts + WINDOW_SEC, task_duration)
            rec_start_unix = float(entry.get('recording_start_unix', np.nan))
            if np.isfinite(rec_start_unix):
                timestamp_unix = rec_start_unix + timestamp_rel
            else:
                timestamp_unix = np.full(len(preds), np.nan, dtype=np.float64)

        df = pd.DataFrame({
            'window_idx': np.arange(len(preds)),
            'timestamp': timestamp_unix,
            'timestamp_rel': timestamp_rel,
            'start': start_ts,
            'end': end_ts,
            'PREDICTION': preds,
            'LABEL': pred_labels,
        })

        # Append continuous class probability columns
        for c in range(num_classes):
            df[f'PROB_CLASS_{c}'] = probs[:, c]

        if is_global and num_classes > 1:
            df['PROB_CLASS_1_PROCESSED'] = _processed_prob_class_1(
                df['PROB_CLASS_1'],
                timestamps_sec=df['timestamp_rel'].to_numpy(dtype=np.float64),
                valid_intervals=valid_intervals,
            )

        df_out = df.copy()
        for col in ['timestamp', 'timestamp_rel', 'start', 'end']:
            df_out[col] = df_out[col].map(
                lambda x: '' if (x is None or not np.isfinite(x)) else f"{float(x):.5f}"
            )
        df_out.to_csv(out_path, index=False)
        print(f"  [SAVE] Risultati salvati in: {os.path.relpath(out_path, os.getcwd())}")


def preload_checkpoints(ckpt_dir: str, device: str = 'mn8') -> dict:
    """Preload and cache all PyTorch models found in checkpoint directory."""
    pt_files, _ = collect_checkpoints(ckpt_dir)
    loaded = {}
    for p in pt_files:
        try:
            m, meta = load_pytorch_checkpoint(p, device)
            loaded[p] = (m, meta)
        except Exception as e:
            print(f"  [WARN] Impossibile precaricare {p}: {e}")
    return loaded


def run_inference_on_record(record_dir: str, checkpoint_dir: str, preloaded_models: dict = None, non_interactive: bool = True) -> bool:
    """Execute in-process inference pipeline on a single recording directory."""
    class _Args:
        def __init__(self):
            self.window = 4.0
            self.record_dir = record_dir
            self.checkpoint_dir = checkpoint_dir
            self.dataset = None
            self.model = None
            self.non_interactive = non_interactive

    return main(args=_Args(), preloaded_models=preloaded_models)


def main(args=None, preloaded_models=None):
    """Coordinate neural inference execution across full record and task intervals."""
    _ORIGINAL_PRINT("[DEBUG] === INIZIO main() ===")
    if args is None:
        parser = argparse.ArgumentParser(description="EEG inference — Emotiv MN8")
        parser.add_argument("--window", type=float, default=4.0, help="Window duration in seconds")
        parser.add_argument("--record-dir", type=str, default=None, help="Recording folder path")
        parser.add_argument("--checkpoint-dir", type=str, default=None, help="Checkpoint folder path")
        parser.add_argument("--dataset", type=str, default=None, choices=["sam40", "stew", "msd"], help="Target dataset override")
        parser.add_argument("--model", type=str, default=None, choices=["TSception"], help="Target model architecture override")
        parser.add_argument("--non-interactive", action="store_true", help="Disable interactive GUI prompts")
        args, unknown = parser.parse_known_args()

    configure_output()

    if args.window != 4.0:
        update_constants(args.window)

    print("=" * 70)
    print("  Inferenza EEG — Emotiv MN8  |  SAM40 + STEW + MSD")
    print("=" * 70)

    from modules.processing.data_loader import DataManager

    record_dir = args.record_dir if args.record_dir else ask_record_dir()
    if not record_dir:
        print("[ABORT] Nessuna cartella selezionata.")
        return False

    subject_folders, subject_meta = DataManager.get_subject_recording_folders(record_dir)
    primary_dir = subject_folders[0]
    is_multi = len(subject_folders) > 1

    print(f"\n[SESSION] Soggetto: {subject_meta['subject_id']} (Trovate {len(subject_folders)} cartelle):")
    for fld in subject_folders:
        print(f"  -> {fld}")

    norm_path = os.path.normpath(primary_dir)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]

    base_results_dir = None
    for i, part in enumerate(parts):
        if part.lower() == 'records':
            parts[i] = 'RESULTS'
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = os.sep + mapped_tail if mapped_tail else os.sep
            base_results_dir = f"{drive}{mapped_tail}" if drive else mapped_tail
            break

    if base_results_dir is None:
        record_name = os.path.basename(primary_dir)
        base_results_dir = os.path.join(os.getcwd(), "RESULTS", record_name)

    if is_multi and os.path.isdir(os.path.join(base_results_dir, "FULL_RECORD")):
        import shutil
        shutil.rmtree(os.path.join(base_results_dir, "FULL_RECORD"))
        print(f"  [CLEANUP] Rimossa cartella FULL_RECORD obsoleta per registrazione multi-part.")

    records_info = []
    records_markers = []
    for r_idx, fld in enumerate(subject_folders):
        eeg_candidates = [
            os.path.join(fld, f) for f in sorted(os.listdir(fld))
            if f.startswith("Sub") and f.endswith(".csv") and not f.endswith("_intervalMarker.csv") and not f.endswith("NOHEAD.csv")
        ]
        if not eeg_candidates:
            print(f"[ABORT] Nessun file EEG valido trovato in: {fld}")
            return False
        cur_eeg = eeg_candidates[0]
        cur_marker = find_interval_marker_file(cur_eeg)
        if not cur_marker:
            if not args.non_interactive:
                root = _make_root()
                messagebox.showerror(
                    "Marker non trovato",
                    f"Nessun file *_intervalMarker.csv trovato in {fld}.",
                    parent=root)
                root.destroy()
            print(f"[ABORT] File _intervalMarker.csv non trovato in: {fld}")
            return False

        cur_markers = DataManager.load_markers(cur_marker)
        s_ts = float(cur_markers[0]['timestamp']) - float(cur_markers[0]['latency']) if cur_markers else 0.0
        cur_valid = []
        for m in cur_markers:
            ok, reason = DataManager.is_marker_valid(m, session_start_ts=s_ts, record_dir=fld)
            if ok:
                cur_valid.append(m)
            else:
                print(f"  [DISCARD] {os.path.basename(fld)} marker '{m.get('type')}': {reason}")

        records_info.append({
            'r_idx': r_idx,
            'folder': fld,
            'eeg_path': cur_eeg,
            'marker_path': cur_marker,
            'session_start_ts': s_ts,
            'valid_markers': cur_valid
        })
        records_markers.append((r_idx, fld, cur_valid))

    try:
        sel_bl_tuple, sel_tasks_tuples = DataManager.filter_and_select_subject_markers(records_markers)
    except Exception as exc:
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror("Marker non validi", str(exc), parent=root)
            root.destroy()
        print(f"[ABORT] Errore nella selezione dei marker: {exc}")
        return False

    print("\n[STEP 2] Selezione cartella checkpoint …")
    ckpt_dir = args.checkpoint_dir if args.checkpoint_dir else ask_checkpoint_dir()
    if not ckpt_dir:
        print("[ABORT] Nessuna cartella selezionata.")
        return False
    print(f"  Cartella: {ckpt_dir}")

    ds, mod = deduce_params_from_path(ckpt_dir)
    if args.dataset:
        ds = args.dataset
    if args.model:
        mod = args.model
    if not all([ds, mod]):
        if args.non_interactive:
            ds  = ds  or 'sam40'
            mod = mod or 'TSception'
            print(f"[INFO] Parametri non deducibili completamente: uso default automatici ds={ds}, model={mod}")
        else:
            ds, mod = ask_missing_params(ds, mod)

    print(f"\n[CONFIG] Dataset: {ds.upper()} | Modello: {mod} | Finestra: {WINDOW_SEC}s")

    pt_files, _ = collect_checkpoints(ckpt_dir)
    if not pt_files:
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Nessun checkpoint",
                f"Nessun file .pt trovato in:\n{ckpt_dir}",
                parent=root)
            root.destroy()
        return False
    print(f"  Trovati: {len(pt_files)} .pt")

    from collections import defaultdict
    pt_groups = defaultdict(list)
    for p in pt_files:
        pt_groups[(_dataset_from_path(p), _model_from_path(p))].append(p)

    all_subject_tasks_sam40 = []
    all_subject_tasks_stew  = []
    all_subject_tasks_msd   = []

    def build_entry(ensemble_meta, ds_name, ensemble_preds, task_probs, task_info, starts_clipped, ends_clipped, rec_start_unix):
        """Construct unified inference result record for export and reporting."""
        num_classes = ensemble_meta['num_classes']
        label_map = get_label_map(ds_name, num_classes)
        vote = majority_vote(ensemble_preds)
        starts_arr = np.array(starts_clipped, dtype=np.float64)
        ends_arr = np.array(ends_clipped, dtype=np.float64)
        global_ts = task_info['start_sec'] + starts_arr
        return {
            **ensemble_meta,
            'vote': vote,
            'label': label_map.get(vote, str(vote)),
            'preds': ensemble_preds,
            'probs': task_probs,
            'task_index': task_info['task_index'],
            'task_label': task_info['task_label'],
            'task_start_sec': task_info['start_sec'],
            'task_end_sec': task_info['end_sec'],
            'starts_clipped': starts_arr,
            'ends_clipped': ends_arr,
            'timestamp_sec_local': starts_arr,
            'timestamp_sec_global': global_ts,
            'recording_start_unix': rec_start_unix,
            'marker_timestamp': task_info.get('marker_timestamp', np.nan),
            'marker_latency': task_info.get('marker_latency', np.nan),
            'marker_duration': task_info.get('marker_duration', np.nan),
        }

    for rec_info in records_info:
        r_idx = rec_info['r_idx']
        fld = rec_info['folder']
        eeg_path = rec_info['eeg_path']
        marker_path = rec_info['marker_path']
        subfolder = f"FULL_RECORD_{r_idx + 1}" if is_multi else "FULL_RECORD"

        print("\n" + "=" * 70)
        print(f"  Elaborazione Registrazione {r_idx + 1}/{len(records_info)}: {os.path.basename(fld)} -> {subfolder}")
        print("=" * 70)

        try:
            data, ch_names, device = load_signal(eeg_path)
        except Exception as e:
            traceback.print_exc(file=sys.__stdout__)
            return False

        rec_start_unix = _edf_start_unix(eeg_path)
        if rec_start_unix is None:
            rec_start_unix = _recording_start_unix_from_marker(marker_path)

        try:
            data_pre = filter_signal(data)
            data_pre = standardize_raw_data(data_pre)
        except Exception as e:
            traceback.print_exc(file=sys.__stdout__)
            return False

        windows_global, mask_global = sliding_window(data_pre, pad_last=False)
        if len(windows_global) > 0:
            windows_global = windows_global[1:]
            mask_global = mask_global[1:]

        if len(windows_global) == 0:
            print(f"  [WARN] Nessuna finestra disponibile per {fld}. Skippato.")
            continue

        global_probs_groups = {}
        last_metas = {}
        preprocess_cache = {}

        for (cur_ds, cur_mod), paths in pt_groups.items():
            windows_ds, mask_ds = get_dataset_windows(
                cur_ds, device, data, ch_names, windows_global, mask_global, preprocess_cache)
            if len(windows_ds) == 0:
                continue

            all_fold_probs = []
            last_meta = {}
            for fold_idx, ckpt_path in enumerate(paths):
                try:
                    if preloaded_models and ckpt_path in preloaded_models:
                        model, meta = preloaded_models[ckpt_path]
                    else:
                        model, meta = load_pytorch_checkpoint(ckpt_path, device)
                    probs = infer_pytorch(model, windows_ds, return_probs=True)
                    all_fold_probs.append(probs)
                    last_meta = meta
                except Exception as exc:
                    print(f"    [ERROR] Caricamento fold {ckpt_path}: {exc}")

            if all_fold_probs:
                avg_probs = np.mean(all_fold_probs, axis=0)
                global_probs_groups[(cur_ds, cur_mod)] = avg_probs
                last_metas[(cur_ds, cur_mod)] = last_meta

        # Valid intervals in this recording for min-max scaling of PROB_CLASS_1_PROCESSED
        valid_intervals_for_rec = []
        if sel_bl_tuple[0] == r_idx:
            bl_m = sel_bl_tuple[1]
            valid_intervals_for_rec.append({
                'task_label': bl_m.get('type', 'Baseline_Closed'),
                'start_sec': float(bl_m['latency']),
                'end_sec': float(bl_m['latency']) + float(bl_m['duration']),
            })
        for t_idx, m in sel_tasks_tuples:
            if t_idx == r_idx:
                valid_intervals_for_rec.append({
                    'task_label': m.get('type', ''),
                    'start_sec': float(m['latency']),
                    'end_sec': float(m['latency']) + float(m['duration']),
                })

        # Build and save global full_record entry
        subject_token = f"sub{subject_meta['subject_id']}"
        full_task = {
            'task_index': 0,
            'task_label': subject_token,
            'start_sec': cst.EPOCH_SEC,
            'end_sec': (len(windows_global) * STEP_SEC) + cst.EPOCH_SEC,
            'marker_timestamp': (rec_start_unix + cst.EPOCH_SEC) if (rec_start_unix is not None and np.isfinite(rec_start_unix)) else np.nan,
            'marker_latency': cst.EPOCH_SEC,
            'marker_duration': len(windows_global) * STEP_SEC,
        }
        full_starts = [i * STEP_SEC for i in range(len(windows_global))]
        full_ends = [min((i * STEP_SEC) + WINDOW_SEC, full_task['marker_duration']) for i in range(len(windows_global))]

        glob_sam40, glob_stew, glob_msd = [], [], []
        for (cur_ds, cur_mod), avg_probs in global_probs_groups.items():
            ensemble_preds = np.argmax(avg_probs, axis=1)
            ensemble_meta = last_metas[(cur_ds, cur_mod)].copy()
            entry = build_entry(ensemble_meta, cur_ds, ensemble_preds, avg_probs, full_task, full_starts, full_ends, rec_start_unix)
            if cur_ds == 'sam40':
                glob_sam40.append(entry)
            elif cur_ds == 'stew':
                glob_stew.append(entry)
            elif cur_ds == 'msd':
                glob_msd.append(entry)

        save_inference_csv(glob_sam40, eeg_path, valid_intervals=valid_intervals_for_rec, full_record_subfolder=subfolder, custom_results_dir=base_results_dir)
        save_inference_csv(glob_stew,  eeg_path, valid_intervals=valid_intervals_for_rec, full_record_subfolder=subfolder, custom_results_dir=base_results_dir)
        save_inference_csv(glob_msd,   eeg_path, valid_intervals=valid_intervals_for_rec, full_record_subfolder=subfolder, custom_results_dir=base_results_dir)

        # Clamping tasks belonging to this recording
        tasks_in_rec = []
        if sel_bl_tuple[0] == r_idx:
            tasks_in_rec.append(sel_bl_tuple[1])
        for t_idx, m in sel_tasks_tuples:
            if t_idx == r_idx:
                tasks_in_rec.append(m)

        tasks_in_rec = sorted(tasks_in_rec, key=lambda m: float(m.get('latency', 0.0)))
        total_sec = data.shape[1] / float(FS_ORIGINAL)

        for m in tasks_in_rec:
            task_start = max(0.0, float(m.get('latency', 0.0)))
            task_dur = float(m.get('duration', 0.0))
            task_end = min(total_sec, task_start + task_dur)
            t_label = str(m.get('type', 'task')).strip()

            selected_indices = []
            starts_clipped = []
            ends_clipped = []

            for i in range(len(windows_global)):
                w_start = (i + 1) * STEP_SEC
                w_end = w_start + WINDOW_SEC

                if w_end > task_start and w_start < task_end:
                    selected_indices.append(i)
                    local_start = max(w_start, task_start) - task_start
                    local_end = min(w_end, task_end) - task_start
                    starts_clipped.append(local_start)
                    ends_clipped.append(local_end)

            if not selected_indices:
                print(f"  [WARN] Nessuna finestra si sovrappone al task {t_label}. Skippato.")
                continue

            for (cur_ds, cur_mod), avg_probs in global_probs_groups.items():
                task_probs_list = []
                for i in selected_indices:
                    w_start = (i + 1) * STEP_SEC
                    t_target = max(w_start, task_start)
                    idx_a = int(np.floor(t_target / STEP_SEC)) - 1
                    idx_b = int(np.ceil(t_target / STEP_SEC)) - 1
                    idx_a = min(max(0, idx_a), len(avg_probs) - 1)
                    idx_b = min(max(0, idx_b), len(avg_probs) - 1)
                    if idx_a == idx_b:
                        prob = avg_probs[idx_a]
                    else:
                        t_a = (idx_a + 1) * STEP_SEC
                        t_b = (idx_b + 1) * STEP_SEC
                        weight_b = (t_target - t_a) / (t_b - t_a)
                        weight_a = 1.0 - weight_b
                        prob = weight_a * avg_probs[idx_a] + weight_b * avg_probs[idx_b]
                    task_probs_list.append(prob)

                task_probs = np.array(task_probs_list)
                ensemble_preds = np.argmax(task_probs, axis=1)
                ensemble_meta = last_metas[(cur_ds, cur_mod)].copy()

                task_dict = {
                    'task_index': len(all_subject_tasks_sam40) + 1,
                    'task_label': t_label,
                    'start_sec': task_start,
                    'end_sec': task_end,
                    'marker_timestamp': float(m.get('timestamp', np.nan)),
                    'marker_latency': float(m.get('latency', np.nan)),
                    'marker_duration': task_dur,
                }

                entry = build_entry(ensemble_meta, cur_ds, ensemble_preds, task_probs, task_dict, starts_clipped, ends_clipped, rec_start_unix)
                if cur_ds == 'sam40':
                    all_subject_tasks_sam40.append(entry)
                elif cur_ds == 'stew':
                    all_subject_tasks_stew.append(entry)
                elif cur_ds == 'msd':
                    all_subject_tasks_msd.append(entry)

    # Save aggregated task results to TASK_RECORD/INFERENCE
    primary_eeg = records_info[0]['eeg_path']
    save_inference_csv(all_subject_tasks_sam40, primary_eeg, custom_results_dir=base_results_dir)
    save_inference_csv(all_subject_tasks_stew,  primary_eeg, custom_results_dir=base_results_dir)
    save_inference_csv(all_subject_tasks_msd,   primary_eeg, custom_results_dir=base_results_dir)

    def print_summary(results, dataset_name):
        """Print aggregate prediction summary and majority vote distribution across models."""
        if not results:
            return
        print(f"\n  [{dataset_name.upper()}]")
        task_ids = sorted(set(r.get('task_index') for r in results))
        for task_id in task_ids:
            task_rows = [r for r in results if r.get('task_index') == task_id]
            if not task_rows:
                continue
            task_label = task_rows[0].get('task_label', f'task{task_id}')
            all_preds = np.concatenate([r['preds'] for r in task_rows])
            ensemble_vote = majority_vote(all_preds)

            first_entry = task_rows[0]
            label_map = get_label_map(dataset_name, first_entry['num_classes'])

            ensemble_label = label_map.get(ensemble_vote, str(ensemble_vote))
            print(f"\n    Task {task_id} ({task_label}):")
            for r in task_rows:
                print(f"      {r['model_name']:<14}  → {r['label']}")
            print(f"      ★ Combinazione ({len(task_rows)} modelli): "
                  f"[{ensemble_vote}] {ensemble_label.upper()}")

    print("\n" + "═" * 70)
    print("  RIEPILOGO FINALE DEI TASK")
    print("═" * 70)
    print_summary(all_subject_tasks_sam40, 'sam40')
    print_summary(all_subject_tasks_stew,  'stew')
    print_summary(all_subject_tasks_msd,   'msd')
    print("═" * 70)

    return True

if __name__ == '__main__':
    try:
        main()
    except SystemExit as e:
        raise
    except Exception as e:
        traceback.print_exc(file=sys.__stdout__)
        sys.exit(1)
