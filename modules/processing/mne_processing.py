"""MNE-based filtering, DC removal and epoching of the raw EEG."""

from .. import CONSTANTS as cst
import mne



class MNEProcessing:
    """MNE-based signal conditioning, filtering, and epoching utilities."""

    @staticmethod
    def epoch_data(r, raw_path_csv=None, info=None, do_reject=None):
        """Segment continuous EEG into fixed-length, overlapping epochs.

        Epoch length and overlap come from ``cst.EPOCH_SEC`` and
        ``cst.OVERLAP_SEC``. ``raw_path_csv`` and ``info`` are accepted for
        call-site compatibility and are not used.

        Args:
            r: MNE ``Raw`` object.
            do_reject: if True, drop epochs whose peak-to-peak amplitude exceeds
                ``cst.REJECT_VOLT_V``; if None, use ``cst.DO_REJECT``.

        Returns:
            mne.Epochs: the preloaded epochs.
        """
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
        """Cleans raw EEG signals in a fixed order: DC removal, notch, bandpass."""
        cleaned_raw = MNEProcessing.remove_dc(raw)

        # n_jobs=1 on purpose: with two channels the filter takes a fraction of
        # a second, while starting a pool of workers takes several seconds.
        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=1)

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