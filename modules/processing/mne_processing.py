"""MNE-based preprocessing and epoching helpers."""

import numpy as np
import mne

from .. import CONSTANTS as cst


class MNEProcessing:
    """Filtering, DC removal, and fixed-length epoching using MNE."""

    @staticmethod
    def epoch_data(r, raw_path_csv=None, info=None):
        """Create fixed-length MNE epochs from a raw segment."""
        event_len = cst.EPOCH_SEC
        event_overlap = cst.OVERLAP_SEC

        events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

        epochs = mne.Epochs(
            r, tmin=0, tmax=event_len,
            events=events,
            baseline=None,
            preload=True,
            reject=None,
            flat=dict(eeg=1e-6),
            verbose=True,
        )

        return epochs

    @staticmethod
    def filter(raw):
        """Apply notch/band-pass filtering and slew-rate limiting."""
        cleaned_raw = raw.copy()

        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=-1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=-1)

        cleaned_raw_data = cleaned_raw.get_data()
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        limit_v = 30 * 1e-6
        data = cleaned_raw.get_data()
        diff = np.diff(data, axis=-1)
        clipped_diff = np.clip(diff, -limit_v, limit_v)
        data[:, 1:] = data[:, :-1] + clipped_diff
        cleaned_raw = mne.io.RawArray(data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        """Remove per-channel DC offset from an MNE Raw object."""
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw
