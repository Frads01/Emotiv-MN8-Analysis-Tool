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
    """MNE-based signal conditioning, filtering, and epoching utilities."""

    @staticmethod
    def epoch_data(r, raw_path_csv=None, info=None, do_reject=None):
        """Segments raw continuous EEG into fixed-duration overlapping epochs."""
        event_len = cst.EPOCH_SEC
        event_overlap = cst.OVERLAP_SEC

        events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

        should_reject = do_reject if do_reject is not None else cst.DO_REJECT
        epochs = mne.Epochs(
            r, tmin=0, tmax=event_len,
            events=events,
            baseline=None,
            preload=True,
            reject=dict(eeg=cst.REJECT_VOLT_V) if should_reject else None,
            verbose=True,
        )

        return epochs

    @staticmethod
    def filter(raw):
        """Applies notch and bandpass filters to raw EEG signals."""
        cleaned_raw = raw.copy()

        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=-1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=-1)

        cleaned_raw_data = cleaned_raw.get_data()
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        """Subtracts per-channel mean to remove DC offset."""
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw