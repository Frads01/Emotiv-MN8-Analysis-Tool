# https://emotiv.gitbook.io/emotivpro-v3/notes-on-the-data/dc-offset

import mne
import pandas
from scipy.stats import zscore

import CONSTANTS as cst
from repos.waveletdenoise.wavelet_denoise_py import wavelet_denoise


# region Preprocessing

def z_score_epochs(epochs):
    data = epochs.get_data()
    data_z = zscore(data, axis=-1)
    return mne.EpochsArray(
        data_z,
        epochs.info,
        events=epochs.events,
        tmin=epochs.tmin,
        verbose=False)


def epoch_data(r):
    event_len = cst.EPOCH_SEC
    event_overlap = cst.OVERLAP_SEC

    events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

    epochs = mne.Epochs(
        r, tmin=0, tmax=event_len,
        events=events,
        baseline=None,
        preload=True,
        reject=dict(eeg=cst.REJECT_VOLT_V)
    )

    return epochs


def filter(raw):
    cleaned_raw = raw.copy()

    # Filtering
    cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ)
    cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ])

    data = cleaned_raw.get_data()
    cleaned_raw = wavelet_denoise(data, srate=cst.SAMPLING_FREQ_HZ, method="original", wavelet_type="db4")
    cleaned_raw = mne.io.RawArray(cleaned_raw, raw.info)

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
    raw.pick(['T7', 'T8'])
    raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
    raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
    # print(raw.info)
    return raw


# Markers file loading
def load_markers(filepath):
    markers = pandas.read_csv(filepath, header=0).to_dict(orient='records')
    return markers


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
        tmin_crop = max(0, tmin - cst.EPOCH_SEC)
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

        print(
            f"Extracted segment '{marker_type}' (value={marker_value}): {tmin:.2f}s - {tmax:.2f}s ({tmax - tmin:.2f}s duration)")

    return infos, segments


# endregion

if __name__ == "__main__":
    pass
