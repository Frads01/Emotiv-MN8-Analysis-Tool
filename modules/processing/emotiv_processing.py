from . import *

class EmotivProcessing:
    def __init__(self, raw: mne.io.Raw):
        self.raw = raw
        self.sfreq = raw.info['sfreq']
        self.data = raw.get_data()

    def apply_slew_limit(self, limit_uv=30):
        # Slew rate limitation (convert limit_uv to Volts to match MNE data)
        limit_v = limit_uv * 1e-6
        diff = np.diff(self.data, axis=-1)
        clipped_diff = np.clip(diff, -limit_v, limit_v)
        self.data[:, 1:] = self.data[:, :-1] + clipped_diff

    def apply_high_pass(self):
        # Filtro IIR 2nd order
        b = [0.96588528974407006, -1.9317705794881401, 0.96588528974407006]
        a = [1.0, -1.9306064272196681, 0.93293473175661223]
        self.data = lfilter(b, a, self.data, axis=-1)

    def apply_rereference(self, method='mean'):
        # Metodi di re-referencing
        if method == 'mean':
            ref = np.mean(self.data, axis=0)
        elif method == 'median':
            ref = np.median(self.data, axis=0)
        elif method == 'iqm':
            q1 = np.percentile(self.data, 25, axis=0)
            q3 = np.percentile(self.data, 75, axis=0)
            mask = (self.data >= q1) & (self.data <= q3)
            ref = np.array([np.mean(self.data[mask[:, i], i]) for i in range(self.data.shape[1])])
        else:
            return

        self.data -= ref

    def get_hanning_window(self, n=256):
        # Finestra di Hanning
        return np.array([0.5 * (1 - np.cos((2.0 * np.pi * (i + 1)) / (n + 1))) for i in range(n)])

    def calculate_band_power(self, n_fft=cst.EPOCH_SAMPLES, step=cst.STEP_SAMPLES, bands=cst.BANDS):
        if bands is None:
            bands = {'alpha': (8, 13)}

        n_channels, n_samples = self.data.shape
        hanning_window = self.get_hanning_window(n_fft) * 2

        results = []

        # Sliding window extraction
        for start in range(0, n_samples - n_fft, step):
            end = start + n_fft
            epoch = self.data[:, start:end]

            # DC removal
            epoch_norm = (epoch.T - np.mean(epoch, axis=1)).T

            # Apply window
            epoch_fft_input = epoch_norm * hanning_window

            # FFT and Normalization
            fourier_transform = fft(epoch_fft_input, axis=1) / n_fft
            fourier_transform_norm = (2 * fourier_transform) / n_fft
            psd = np.abs(fourier_transform_norm) ** 2

            # Band Power extraction
            freqs = np.fft.fftfreq(n_fft, 1 / self.sfreq)
            epoch_results = {'timestamp': start / self.sfreq}

            for name, (fmin, fmax) in bands.items():
                idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]
                if len(idx) > 0:
                    # Calcolo Power (dB)
                    bp = np.mean(psd[:, idx], axis=1)
                    # bp_db = 10 * np.log10(bp + 1e-12)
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
        return mne.io.RawArray(processor.data, raw.info)