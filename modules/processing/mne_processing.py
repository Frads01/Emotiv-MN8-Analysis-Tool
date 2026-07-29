from . import *
from scipy.signal import savgol_filter
import pywt
import numpy as np
import mne
from autoreject import AutoReject

import mne
import numpy as np
import pywt
from scipy.signal import welch
from autoreject import AutoReject


class MNEProcessing:

    @staticmethod
    def epoch_data(r, raw_path_csv=None, info=None):
        event_len = cst.EPOCH_SEC
        event_overlap = cst.OVERLAP_SEC

        events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

        epochs = mne.Epochs(
            r, tmin=0, tmax=event_len,
            events=events,
            baseline=None,
            preload=True,
            reject=dict(eeg=cst.REJECT_VOLT_V) if cst.DO_REJECT else None,
            flat=dict(eeg=1e-6),
            verbose=True,
        )

        # if raw_path_csv is not None and info is not None and getattr(cst, 'DO_REJECT', False):
        #    epochs = MNEProcessing.filter_epochs_by_quality(epochs, raw_path_csv, info)

        return epochs

    @staticmethod
    def filter(raw):
        cleaned_raw = raw.copy()

        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=-1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=-1)

        cleaned_raw_data = cleaned_raw.get_data()
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        # limit_v = 30 * 1e-6
        # data = cleaned_raw.get_data()
        # diff = np.diff(data, axis=-1)
        # clipped_diff = np.clip(diff, -limit_v, limit_v)
        # data[:, 1:] = data[:, :-1] + clipped_diff
        # cleaned_raw = mne.io.RawArray(data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw