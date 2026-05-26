from . import *
from scipy.signal import savgol_filter
import pywt
import numpy as np
import mne

class MNEProcessing:
    @staticmethod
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
        try:
            import mne.cuda
            mne.cuda.init_cuda(verbose=False)
            n_jobs = 'cuda'
        except Exception:
            n_jobs = 1

        # Filtering
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=n_jobs)
        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=n_jobs)

        cleaned_raw_data = cleaned_raw.get_data()

        # cleaned_raw_data = MNEProcessing.dwt_soft_thresholding(cleaned_raw_data, wavelet="db4", level=2)
        
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw