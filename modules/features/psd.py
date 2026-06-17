"""Standalone PSD helpers retained for plotting/debug workflows."""

class PSD:
    """Compute PSD objects directly from MNE Raw recordings."""

    @staticmethod
    def calculate_welch_psd(raw):
        """Compute power spectral density using Welch's method."""
        return raw.compute_psd(method='welch',
                               fmin=4.0,
                               fmax=45.0,
                               n_fft=256,
                               n_overlap=64,
                               n_per_seg=128,
                               window='hann',
                               verbose=False,
                               picks="eeg")

    @staticmethod
    def calculate_multitaper_psd(raw):
        """Compute power spectral density using the multitaper method."""
        return raw.compute_psd(method='multitaper',
                               fmin=4.0,
                               fmax=45.0,
                               n_fft=256,
                               n_overlap=64,
                               n_per_seg=128,
                               window='hann',
                               verbose=False,
                               picks="eeg")
