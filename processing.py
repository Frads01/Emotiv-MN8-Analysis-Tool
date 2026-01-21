# https://emotiv.gitbook.io/emotivpro-v3/notes-on-the-data/dc-offset

import json
import mne
from mne.baseline import rescale
from matplotlib import pyplot as plt
from asrpy import ASR
import pandas
from scipy.signal import butter, filtfilt
from torchaudio.functional import lfilter

import CONSTANTS
import CONSTANTS as cst
from tkinter import Tk, filedialog
from datetime import datetime
from bp_indexes_and_metrics import PSD


# region Preprocessing

def epoch_data(r):
    event_len = cst.EPOCH_SEC
    event_overlap = cst.OVERLAP_SEC
    events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)
    
    epochs = mne.Epochs(
        r, tmin=0, tmax=event_len,
        events=events,
        baseline=None,
        preload=True
    )
    # epochs.drop_bad(reject=dict(eeg=cst.REJECT_VOLT_V))
    return epochs


def filter(raw):
    
    cleaned_raw = raw.copy()

    # Filtering
    cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ)
    cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ])
 
    return cleaned_raw

def remove_dc(raw):
    data = raw.get_data()
    mean = data.mean(axis=1, keepdims=True)
    cleaned_raw = mne.io.RawArray(data - mean, raw.info)

    return cleaned_raw

# endregion

# region Helper Functions (Load, Setup, Plotting)

# Raw file loading
def load_raw(filepath):
    raw = mne.io.read_raw_edf(filepath, preload=True, encoding="latin1")
    raw = setup_montage(raw)
    print(raw.info)
    return raw


# Markers file loading
def load_markers(filepath):
    markers = pandas.read_csv(filepath,header=0).to_dict(orient='records')
    return markers


# Setup (electrodes and montage)
def setup_montage(raw):
    raw.pick(['T7', 'T8'])
    raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
    raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
    return raw


# Split Records based on Markers (Open/Closed-eye Baseline + Tasks)
def split_record(raw, markers):
    infos = []
    segments = []
    
    for idx, marker in enumerate(markers):
        if idx == 0 or idx == 1:
            baseline_start_offset = cst.BASELINE_START_OFFSET
            baseline_end_offset = cst.BASELINE_END_OFFSET
        else:
            baseline_start_offset = baseline_end_offset = 0

        tmin = float(marker['latency']) + baseline_start_offset
        duration = float(marker['duration']) - (baseline_start_offset + baseline_end_offset)
        start_timestamp = float(marker['timestamp'])
        tmax = tmin + duration

        # Get marker info
        marker_type = marker.get('type', '')
        marker_value = marker.get('marker_value', '')
        marker_id = marker.get('marker_id', '')
        
        # Ensure times are within recording bounds
        tmin_crop = max(0, tmin-cst.EPOCH_SEC)
        tmax_crop = min(raw.times[-1], tmax)
        
        if tmin >= tmax:
            print(f"Skipping marker {marker_type}: invalid time range")
            continue
        
        # Crop the raw data for this segment and remove DC offset
        raw_seg = raw.copy().crop(tmin=tmin_crop, tmax=tmax_crop)
        raw_seg = remove_dc(raw_seg)
        raw_seg.info['description'] = marker_type

        infos.append({
            'label': marker_type,
            'value': marker_value,
            'marker_id': marker_id,
            'tmin': tmin,
            'tmax': tmax,
            'tmin_crop': tmin_crop,
            'tmax_crop': tmax_crop,
            'start_timestamp': start_timestamp,
            'duration': duration
        })

        segments.append(raw_seg)
        
        print(f"Extracted segment '{marker_type}' (value={marker_value}): {tmin:.2f}s - {tmax:.2f}s ({tmax-tmin:.2f}s duration)")
    
    return infos, segments

# endregion

if __name__ == "__main__":
    pass