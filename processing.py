# https://emotiv.gitbook.io/emotivpro-v3/notes-on-the-data/dc-offset

import json
import mne
from mne.baseline import rescale
from matplotlib import pyplot as plt
from asrpy import ASR
import pandas

import constants
import constants as cst
from tkinter import Tk, filedialog
from datetime import datetime

# region Preprocessing

def filter_data(r):
    r.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ)
    r.notch_filter(freqs=[cst.NOTCH_FREQ_HZ])
    return r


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


def remove_dc(task_raw, baseline_open=None):
    r_data = task_raw.get_data()
    
    baseline = baseline_open if baseline_open is not None else baseline_closed
    
    if baseline is not None:
        bl_data = baseline.get_data()
        bl_mean = bl_data.mean(axis=1, keepdims=True)
        return mne.io.RawArray(r_data - bl_mean, task_raw.info)
    else:
        r_mean = r_data.mean(axis=1, keepdims=True)
        return mne.io.RawArray(r_data - r_mean, task_raw.info)


def process(tasks_segments, baseline_norm=True):
    raws = []
    epochs = []
    
    baseline_open = tasks_segments[0]
    
    for t in tasks_segments:
        t = remove_dc(t, baseline_open) if baseline_norm else remove_dc(t)
        t = filter_data(t)  # Filtering
        e = epoch_data(t)   # Epoching
        
        raws.append(t)
        epochs.append(e)
        
    return epochs, raws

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
    
    for marker in markers:
        # Get timing from CSV columns (latency and duration are in seconds)
        tmin = float(marker['latency'])
        tmin_init = tmin - constants.EPOCH_SEC
        duration = float(marker['duration'])
        tmax = tmin + duration
        
        # Get marker info
        marker_type = marker.get('type', '')
        marker_value = marker.get('marker_value', '')
        marker_id = marker.get('marker_id', '')
        
        # Ensure times are within recording bounds
        tmin = max(0, tmin_init)
        tmax = min(raw.times[-1], tmax)
        
        if tmin >= tmax:
            print(f"Skipping marker {marker_type}: invalid time range")
            continue
        
        # Crop the raw data for this segment
        raw_seg = raw.copy().crop(tmin=tmin_init, tmax=tmax)
        raw_seg.info['description'] = marker_type

        infos.append({
            'label': marker_type,
            'value': marker_value,
            'marker_id': marker_id,
            'tmin_init': tmin_init,
            'tmin': tmin,
            'tmax': tmax
        })

        segments.append(raw_seg)
        
        print(f"Extracted segment '{marker_type}' (value={marker_value}): {tmin:.2f}s - {tmax:.2f}s ({tmax-tmin:.2f}s duration)")
    
    return infos, segments


# Signal and PSD plotting
def plot(plot_title, r, psd_g=None, psd_e=None):
    r.plot(
        duration=10.0,
        n_channels=2,
        scalings={'eeg': 50e-6},
        title=plot_title,
        show=True,
    )

    if psd_g is not None:
        psd_g.plot(
            average=True,
            picks="eeg",
            exclude="bads",
            amplitude=False,
        )

    if psd_e is not None:
        psd_e.plot(
            average=True,
            picks="eeg",
            exclude="bads",
            amplitude=False,
        )

# endregion

# region Main Function

if __name__ == "__main__":
    root = Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)
      
    print("Select raw EDF file:")
    raw_path = filedialog.askopenfilename(title="Select EDF", filetypes=[("EDF files", "*.edf")])
    if not raw_path:
        raise ValueError("Raw file is required")
    
    print("Select markers CSV file:")
    markers_path = filedialog.askopenfilename(title="Select Markers File", filetypes=[("CSV files", "*.csv")])
    if not markers_path:
        raise ValueError("Markers file is required")
    
    raw = load_raw(raw_path)
    markers = load_markers(markers_path)
    infos, segments = split_record(raw, markers)
    if len(segments) <= 2:
        raise ValueError("Not enough segments")
    
    baseline_open = segments[0]
    baseline_closed = segments[1]

    epochs, raws = process(segments)
    
    psd_global = raw.compute_psd(method='welch', picks="eeg")

# endregion