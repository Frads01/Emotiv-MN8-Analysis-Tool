import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.fftpack import fft

def band_powers(eeg):
    b = [0.9658852897440701, -1.9317705794881401, 0.9658852897440701]
    a = [1.0, -1.930606427219668, 0.9329347317566122]
    eeg_filt = lfilter(b, a, eeg, axis=0)

    eeg_norm = eeg_filt - np.mean(eeg_filt, axis=0)

    hanning_window = np.hanning(eeg_norm.shape[0]) * 2
    eeg_windowed = eeg_norm * hanning_window[:, None]
    fourier_transform = fft(eeg_windowed, axis=0) / eeg_windowed.shape[0]
    eeg_fft_square = np.abs(fourier_transform)**2
    band = np.arange(16, 25)
    band_power = np.sum(eeg_fft_square[band, :], axis=0) / len(band)
    band_power_norm_single = band_power / hanning_window.shape[0]

    return band_power_norm_single

if __name__ == '__main__':
    # Parametri di esempio / lettura dati
    csv_path = r'C:\Users\franc\Desktop\stroop_251104_160318\stroop_MN8_413186_2025.11.04T16.01.41+01.00.md.pm.bp.csv'
    _df = pd.read_csv(csv_path, header=1)

    required_cols = ['EEG.T7', 'EEG.T8']
    missing = [c for c in required_cols if c not in _df.columns]
    if missing:
        raise KeyError(f"Colonne mancanti nel file {csv_path}: {missing}")

    data = _df[required_cols].copy()
    data = data.fillna(0).astype(float)
    _eeg_raw = data.to_numpy()

    n_samples_required = 256
    n_channels = _eeg_raw.shape[1]
    results = []

    for i, start in enumerate(range(0, _eeg_raw.shape[0], n_samples_required)):
        block = _eeg_raw[start:start + n_samples_required, :]
        if block.shape[0] < n_samples_required:
            pad = np.zeros((n_samples_required - block.shape[0], n_channels), dtype=_eeg_raw.dtype)
            block = np.vstack([block, pad])
        band_power_norm = band_powers(block)
        row = {'block_index': i, 'start_sample': start, 'end_sample': start + n_samples_required - 1}
        for ch_idx in range(n_channels):
            row[f'channel_{ch_idx}_power'] = band_power_norm[ch_idx]
        results.append(row)

    results_df = pd.DataFrame(results)
    print(results_df)