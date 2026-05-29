from . import *
from scipy.signal import savgol_filter
import pywt
import numpy as np
import mne

class MNEProcessing:
    def dwt_soft_thresholding(data, wavelet='db4', level=5):
        denoised_data = np.zeros_like(data)

        # Mappa: numero livello Dk → (mode, scala_soglia)
        # coeffs PyWavelets: [A5, D5, D4, D3, D2, D1] → indice = level - k + 1
        # scala 1.0 = soglia piena; scala < 1.0 = soglia ridotta
        THRESHOLD_CONFIG = {
            1: ('soft', 1.0),    # D1 → 32–64 Hz, EMG puro, soglia piena
            2: ('soft', 0.5),    # D2 → 16–32 Hz, betaH, soglia ridotta
            3: ('soft', 0.25),   # D3 → 8–16 Hz,  betaL + alpha, soglia ridotta
            # D4 (k=4) → theta, NON toccare
            5: ('hard', 0.1),    # D5 → 2–4 Hz, solo outlier di movimento
            # A5 (k=0) → NON toccare
        }

        for ch in range(data.shape[0]):
            signal = data[ch, :]
            coeffs = pywt.wavedec(signal, wavelet, level=level)

            # Stima sigma da D1 (coeffs[-1])
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            n_samples = len(signal)
            universal_threshold = sigma * np.sqrt(2 * np.log(n_samples))

            denoised_coeffs = list(coeffs)

            for k, (mode, scale) in THRESHOLD_CONFIG.items():
                coeff_idx = level - k + 1  # indice corretto in coeffs
                t = universal_threshold * scale
                denoised_coeffs[coeff_idx] = pywt.threshold(
                    coeffs[coeff_idx],
                    value=t,
                    mode=mode
                )

            reconstructed = pywt.waverec(denoised_coeffs, wavelet)
            denoised_data[ch, :] = reconstructed[:n_samples]

        return denoised_data

    @staticmethod
    def epoch_data(r):
        event_len = cst.EPOCH_SEC
        event_overlap = cst.OVERLAP_SEC

        events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

        epochs = mne.Epochs(
            r, tmin=0, tmax=event_len,
            events=events,
            baseline=None,
            preload=True,
            reject=dict(eeg=cst.REJECT_VOLT_V) if cst.DO_REJECT else None,
            verbose=True,
        )

        # print(epochs.drop_log)
        return epochs

    @staticmethod
    def filter(raw):
        cleaned_raw = raw.copy()

        # Filtering
        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=-1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=-1)

        cleaned_raw_data = cleaned_raw.get_data()
        #cleaned_raw_data = MNEProcessing.dwt_soft_thresholding(cleaned_raw_data)
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw