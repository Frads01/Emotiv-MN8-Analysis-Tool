"""Utility script for loading Emotiv EDF files and exporting filtered arrays to NumPy .npy format."""

from pathlib import Path

import mne
import pyedflib
import numpy as np
from scipy import signal


def edf_to_npy_pyedflib(edf_file_path):
    """Load EDF file, pick T7 and T8 channels, and return signal data with sampling frequency."""
    raw = mne.io.read_raw_edf(edf_file_path, preload=True, verbose=False)
    raw.pick_channels(['T7', 'T8'])
    data = raw.get_data()
    ch_names = raw.ch_names
    sfreq = raw.info['sfreq']
    return data, ch_names, sfreq


def process(raw_data):
    """Apply dual notch (50/60 Hz) and bandpass (1-45 Hz) filters to multi-channel data."""
    NOTCH_FREQ = [50, 60]  # Hz
    BP_FREQ = [1, 45]  # Hz
    ORIGINAL_FS = 128  # Hz

    # Notch filter 50 Hz
    nyquist = ORIGINAL_FS / 2
    low_50 = (NOTCH_FREQ[0] - 1) / nyquist
    high_50 = (NOTCH_FREQ[0] + 1) / nyquist
    b_notch_50, a_notch_50 = signal.butter(2, [low_50, high_50], btype='bandstop')

    # Notch filter 60 Hz
    low_60 = (NOTCH_FREQ[1] - 1) / nyquist
    high_60 = (NOTCH_FREQ[1] + 1) / nyquist
    b_notch_60, a_notch_60 = signal.butter(2, [low_60, high_60], btype='bandstop')

    # Bandpass Filter (1-45 Hz)
    low_bp = BP_FREQ[0] / nyquist
    high_bp = BP_FREQ[1] / nyquist
    b_bp, a_bp = signal.butter(3, [low_bp, high_bp], btype='band')

    filtered_data = np.zeros_like(raw_data)

    for ch in range(raw_data.shape[0]):
        temp = signal.filtfilt(b_notch_50, a_notch_50, raw_data[ch, :])
        temp = signal.filtfilt(b_notch_60, a_notch_60, temp)
        filtered_data[ch, :] = signal.filtfilt(b_bp, a_bp, temp)

    return filtered_data


# Esempio di utilizzo:
edf_path = r'C:\Users\franc\Desktop\Tesi\Codice\python\analysis\RECORDS\AIO-stroop2_260113_175653\rec_MN8_413186_2026.01.13T17.53.18+01.00.edf'
data, ch_names, sfreq = edf_to_npy_pyedflib(Path(edf_path).as_posix())
print(data, ch_names, sfreq)

data = process(data)

# Salva come file .npy
np.save('data.npy', data)