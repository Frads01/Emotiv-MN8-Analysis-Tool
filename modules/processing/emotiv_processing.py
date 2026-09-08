from . import *

class EmotivProcessing:
    """Emulates Emotiv proprietary signal processing pipeline."""

    def __init__(self, raw: mne.io.Raw):
        self.raw = raw
        self.sfreq = raw.info['sfreq']
        try:
            import cupy as cp
            self.use_cupy = cp.is_available()
            self.cp = cp
        except ImportError:
            self.use_cupy = False
        
        data_cpu = raw.get_data()
        self.data = self.cp.array(data_cpu) if self.use_cupy else data_cpu

    def apply_slew_limit(self, limit_uv=30):
        """Applies slew rate limiting to clamp large transient artifacts."""
        limit_v = limit_uv * 1e-6
        if self.use_cupy:
            diff = self.cp.diff(self.data, axis=-1)
            clipped_diff = self.cp.clip(diff, -limit_v, limit_v)
        else:
            diff = np.diff(self.data, axis=-1)
            clipped_diff = np.clip(diff, -limit_v, limit_v)
        self.data[:, 1:] = self.data[:, :-1] + clipped_diff

    def apply_high_pass(self):
        """Applies Emotiv 2nd-order IIR highpass filter."""
        b = [0.96588528974407006, -1.9317705794881401, 0.96588528974407006]
        a = [1.0, -1.9306064272196681, 0.93293473175661223]
        if self.use_cupy:
            from cupyx.scipy.signal import lfilter as cp_lfilter
            self.data = cp_lfilter(b, a, self.data, axis=-1)
        else:
            self.data = lfilter(b, a, self.data, axis=-1)

    def apply_rereference(self, method='mean'):
        """Applies spatial re-referencing (mean, median, or interquartile mean)."""
        if self.use_cupy:
            np_module = self.cp
        else:
            np_module = np

        if method == 'mean':
            ref = np_module.mean(self.data, axis=0)
        elif method == 'median':
            ref = np_module.median(self.data, axis=0)
        elif method == 'iqm':
            q1 = np_module.percentile(self.data, 25, axis=0)
            q3 = np_module.percentile(self.data, 75, axis=0)
            mask = (self.data >= q1) & (self.data <= q3)
            ref = np_module.array([np_module.mean(self.data[mask[:, i], i]) for i in range(self.data.shape[1])])
        else:
            return

        self.data -= ref

    def get_hanning_window(self, n=256):
        """Generates Hanning tapering window."""
        return np.array([0.5 * (1 - np.cos((2.0 * np.pi * (i + 1)) / (n + 1))) for i in range(n)])

    def calculate_band_power(self, n_fft=cst.EPOCH_SAMPLES, step=cst.STEP_SAMPLES, bands=cst.BANDS):
        if bands is None:
            bands = {'alpha': (8, 13)}

        n_channels, n_samples = self.data.shape
        hanning_window = self.get_hanning_window(n_fft) * 2

        results = []
        if self.use_cupy:
            hanning_window = self.cp.array(hanning_window)

        # Sliding window extraction
        for start in range(0, n_samples - n_fft, step):
            end = start + n_fft
            epoch = self.data[:, start:end]

            # DC removal
            if self.use_cupy:
                epoch_norm = (epoch.T - self.cp.mean(epoch, axis=1)).T
                epoch_fft_input = epoch_norm * hanning_window
                fourier_transform = self.cp.fft.fft(epoch_fft_input, axis=1) / n_fft
                fourier_transform_norm = (2 * fourier_transform) / n_fft
                psd = self.cp.abs(fourier_transform_norm) ** 2
                freqs = self.cp.fft.fftfreq(n_fft, 1 / self.sfreq)
            else:
                epoch_norm = (epoch.T - np.mean(epoch, axis=1)).T
                epoch_fft_input = epoch_norm * hanning_window
                fourier_transform = fft(epoch_fft_input, axis=1) / n_fft
                fourier_transform_norm = (2 * fourier_transform) / n_fft
                psd = np.abs(fourier_transform_norm) ** 2
                freqs = np.fft.fftfreq(n_fft, 1 / self.sfreq)

            epoch_results = {'timestamp': start / self.sfreq}

            for name, (fmin, fmax) in bands.items():
                if self.use_cupy:
                    idx = self.cp.where((freqs >= fmin) & (freqs <= fmax))[0]
                    if len(idx) > 0:
                        bp = self.cp.mean(psd[:, idx], axis=1).get()
                        for ch_idx, ch_name in enumerate(self.raw.ch_names):
                            epoch_results[f"{ch_name}_{name}_dB"] = float(bp[ch_idx])
                else:
                    idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]
                    if len(idx) > 0:
                        bp = np.mean(psd[:, idx], axis=1)
                        for ch_idx, ch_name in enumerate(self.raw.ch_names):
                            epoch_results[f"{ch_name}_{name}_dB"] = bp[ch_idx]

            results.append(epoch_results)

        return pd.DataFrame(results)

    @staticmethod
    def process(raw: mne.io.Raw) -> mne.io.Raw:
        processor = EmotivProcessing(raw)
        processor.apply_slew_limit()
        processor.apply_high_pass()
        processor.apply_rereference(method='mean')
        data_to_return = processor.data.get() if processor.use_cupy else processor.data
        return mne.io.RawArray(data_to_return, raw.info)