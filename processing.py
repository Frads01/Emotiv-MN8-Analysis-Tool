# https://emotiv.gitbook.io/emotivpro-v3/notes-on-the-data/dc-offset

import mne
import numpy as np
import pandas
import pandas as pd
import pywt
from scipy.fft import fft
from scipy.signal import lfilter

import CONSTANTS as cst


class EmotivProcessing:
    def __init__(self, raw: mne.io.Raw):
        self.raw = raw
        self.sfreq = raw.info['sfreq']
        self.data = raw.get_data()

    def apply_slew_limit(self, limit_uv=30):
        # Slew rate limitation
        diff = np.diff(self.data, axis=-1)
        clipped_diff = np.clip(diff, -limit_uv, limit_uv)
        self.data[:, 1:] = self.data[:, :-1] + clipped_diff

    def apply_high_pass(self):
        # 2nd order IIR filter with specific coefficients
        b = [0.96588528974407006, -1.9317705794881401, 0.96588528974407006]
        a = [1.0, -1.9306064272196681, 0.93293473175661223]
        self.data = lfilter(b, a, self.data, axis=-1)

    def apply_rereference(self, method='mean'):
        # Re-referencing options: 'mean', 'median', 'iqm'
        if method == 'mean':
            ref = np.mean(self.data, axis=0)
        elif method == 'median':
            ref = np.median(self.data, axis=0)
        elif method == 'iqm':
            q1 = np.percentile(self.data, 25, axis=0)
            q3 = np.percentile(self.data, 75, axis=0)
            mask = (self.data >= q1) & (self.data <= q3)
            ref = np.array([np.mean(self.data[mask[:, i], i]) for i in range(self.data.shape[1])])
        else:
            return

        self.data -= ref

    def get_hanning_window(self, n=256):
        # Custom implementation as specified
        return np.array([0.5 * (1 - np.cos((2.0 * np.pi * (i + 1)) / (n + 1))) for i in range(n)])

    def calculate_band_power(self, n_fft=cst.EPOCH_SAMPLES, step=cst.STEP_SAMPLES, bands=cst.BANDS):
        if bands is None:
            bands = {'alpha': (8, 13)}

        n_channels, n_samples = self.data.shape
        hanning_window = self.get_hanning_window(n_fft) * 2

        results = []

        # Sliding window (Epoching)
        for start in range(0, n_samples - n_fft, step):
            end = start + n_fft
            epoch = self.data[:, start:end]

            # DC removal
            epoch_norm = (epoch.T - np.mean(epoch, axis=1)).T

            # Apply window
            epoch_fft_input = epoch_norm * hanning_window

            # FFT and Normalization
            fourier_transform = fft(epoch_fft_input, axis=1) / n_fft
            fourier_transform_norm = (2 * fourier_transform) / n_fft
            psd = np.abs(fourier_transform_norm) ** 2

            # Band Power extraction
            freqs = np.fft.fftfreq(n_fft, 1 / self.sfreq)
            epoch_results = {'timestamp': start / self.sfreq}

            for name, (fmin, fmax) in bands.items():
                idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]
                if len(idx) > 0:
                    # Power in dB: 10 * log10(mean power)
                    bp = np.mean(psd[:, idx], axis=1)
                    # bp_db = 10 * np.log10(bp + 1e-12)
                    for ch_idx, ch_name in enumerate(self.raw.ch_names):
                        epoch_results[f"{ch_name}_{name}_dB"] = bp[ch_idx]

            results.append(epoch_results)

        return pd.DataFrame(results)


# region Preprocessing


def dwt_soft_thresholding(data, wavelet='db4', level=4):
    # VisuShrink method
    denoised_data = np.zeros_like(data)

    for ch in range(data.shape[0]):
        signal = data[ch, :]

        # Decomposizione del segnale nei coefficienti di approssimazione e dettaglio
        coeffs = pywt.wavedec(signal, wavelet, level=level)

        # Stima del rumore (sigma) tramite Median Absolute Deviation (MAD) sul dettaglio di livello 1
        detail_level_1 = coeffs[-1]
        mad = np.median(np.abs(detail_level_1 - np.median(detail_level_1)))
        sigma = mad / 0.6745

        # Calcolo della Universal Threshold: T = sigma * sqrt(2 * log(N))
        n_samples = len(signal)
        threshold = sigma * np.sqrt(2 * np.log(n_samples))

        # Applicazione del Soft Thresholding esclusivamente ai coefficienti di dettaglio
        denoised_coeffs = [coeffs[0]]  # Preserva l'approssimazione (basse frequenze)
        for detail_coeff in coeffs[1:]:
            denoised_coeffs.append(pywt.threshold(detail_coeff, value=threshold, mode='soft'))

        # Ricostruzione del segnale
        reconstructed_signal = pywt.waverec(denoised_coeffs, wavelet)

        # Tronca eventuali campioni in eccesso dovuti a padding matematico durante la ricostruzione
        denoised_data[ch, :] = reconstructed_signal[:n_samples]

    return denoised_data


def epoch_data(r):
    event_len = cst.EPOCH_SEC
    event_overlap = cst.OVERLAP_SEC

    events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

    epochs = mne.Epochs(
        r, tmin=0, tmax=event_len,
        events=events,
        baseline=None,
        preload=True,
        reject=dict(eeg=cst.REJECT_VOLT_V),
        verbose=True,
    )

    # print(epochs.drop_log)
    return epochs


def filter(raw):
    cleaned_raw = raw.copy()

    # Filtering
    cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ)
    cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ])

    data = cleaned_raw.get_data()
    cleaned_raw_data = dwt_soft_thresholding(data, wavelet="db4", level=2)
    cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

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
    raw = mne.io.read_raw_edf(filepath, preload=True, encoding="latin1", infer_types=True)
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
        # Get marker info
        marker_type = marker.get('type', '')
        marker_value = marker.get('marker_value', '')
        marker_id = marker.get('marker_id', '')

        if (idx == 0 or idx == 1) and "Baseline" in marker_type:
            baseline_start_offset = cst.BASELINE_START_OFFSET
            baseline_end_offset = cst.BASELINE_END_OFFSET
        else:
            baseline_start_offset = baseline_end_offset = 0

        tmin = float(marker['latency']) + baseline_start_offset
        duration = float(marker['duration']) - (baseline_start_offset + baseline_end_offset)
        start_timestamp = float(marker['timestamp']) + baseline_start_offset
        tmax = tmin + duration

        # Ensure times are within recording bounds
        tmin_crop = max(0, tmin)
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
