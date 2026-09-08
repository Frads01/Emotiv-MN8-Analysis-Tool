from . import *

class Bandpower:
    """Calculates absolute or relative bandpowers using multitaper or Welch PSD."""

    @staticmethod
    def _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=False, log=False):
        """
        Computes frequency band power for a single 2D epoch.

        Args:
            data_2d: np.ndarray, shape (n_channels, n_times)
            sfreq: Sampling frequency in Hz
            relative: Return relative band power if True
            log: Return natural logarithm of power if True

        Returns:
            dict: { band_name: { channel_name: power_value } }
        """

        if cst.PSD_ALGORITHM == "multitaper":
            psds, freqs = psd_array_multitaper(
                data_2d, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                bandwidth=1.0,
                adaptive=False,
                normalization="full",
                verbose=False,
                n_jobs=-1
            )
        elif cst.PSD_ALGORITHM == "welch":
            psds, freqs = psd_array_welch(
                data_2d, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                n_per_seg=int(sfreq),
                n_fft=int(sfreq),
                n_overlap=int(0.5 * sfreq),
                window="hann",
                verbose=False,
                n_jobs=-1
            )
        else:
            raise ValueError("Invalid PSD algorithm")

        band_names = list(cst.BANDS.keys())
        total_power = simpson(psds, x=freqs, axis=-1)

        n_ch = data_2d.shape[0]
        ch_list = cst.CHANS_INSIGHT if n_ch == 5 else cst.CHANS_MN8

        result = {}
        for b_name in band_names:
            fmin, fmax = cst.BANDS[b_name]
            idx = (freqs >= fmin) & (freqs <= fmax)
            bp = simpson(psds[:, idx], x=freqs[idx], axis=-1) * 1e12  # V² -> µV²

            if relative:
                vals = bp / (total_power * 1e12)
            elif log:
                vals = np.log(bp + 1e-30)
            else:
                vals = bp

            result[b_name] = {
                ch: float(vals[i]) for i, ch in enumerate(ch_list)
            }

        return result

    @staticmethod
    def get_bandpowers(bp_dict, band_name):
        """Extracts channel-to-power dict for a single band from precomputed bandpower dict."""
        return bp_dict[band_name]

    @staticmethod
    def calculate_task_bandpowers(data_2d, sfreq,
                                  get_relative=cst.GET_RELATIVE_POWER,
                                  get_log=cst.GET_LOG_POWER):
        """Computes power across all configured frequency bands for an epoch."""
        bp_dict_abs = Bandpower._compute_pow_freq_bands_for_epoch(data_2d, sfreq)

        sample_band = list(cst.BANDS.keys())[0]
        ch_keys = list(bp_dict_abs[sample_band].keys())

        result = {ch: {} for ch in ch_keys}
        if 'T7' in ch_keys and 'T8' in ch_keys:
            result['avg'] = {}
        if 'AF3' in ch_keys and 'AF4' in ch_keys:
            result['avg_af'] = {}
        if len(ch_keys) > 2:
            result['avg_all'] = {}

        for b in cst.BANDS:
            for ch in ch_keys:
                result[ch][b] = bp_dict_abs[b][ch]
            if 'T7' in ch_keys and 'T8' in ch_keys:
                result['avg'][b] = (bp_dict_abs[b]['T7'] + bp_dict_abs[b]['T8']) / 2.0
            if 'AF3' in ch_keys and 'AF4' in ch_keys:
                result['avg_af'][b] = (bp_dict_abs[b]['AF3'] + bp_dict_abs[b]['AF4']) / 2.0
            if len(ch_keys) > 2:
                result['avg_all'][b] = float(np.mean([bp_dict_abs[b][ch] for ch in ch_keys]))

        if get_log:
            bp_dict_log = Bandpower._compute_pow_freq_bands_for_epoch(data_2d, sfreq, log=True)
            for b in cst.BANDS:
                for ch in ch_keys:
                    result[ch][b + '_log'] = bp_dict_log[b][ch]
                if 'T7' in ch_keys and 'T8' in ch_keys:
                    result['avg'][b + '_log'] = (bp_dict_log[b]['T7'] + bp_dict_log[b]['T8']) / 2.0
                if 'AF3' in ch_keys and 'AF4' in ch_keys:
                    result['avg_af'][b + '_log'] = (bp_dict_log[b]['AF3'] + bp_dict_log[b]['AF4']) / 2.0
                if len(ch_keys) > 2:
                    result['avg_all'][b + '_log'] = float(np.mean([bp_dict_log[b][ch] for ch in ch_keys]))

        if get_relative:
            bp_dict_rel = Bandpower._compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=True)
            for b in cst.BANDS:
                for ch in ch_keys:
                    result[ch][b] = bp_dict_rel[b][ch]
                if 'T7' in ch_keys and 'T8' in ch_keys:
                    result['avg'][b] = (bp_dict_rel[b]['T7'] + bp_dict_rel[b]['T8']) / 2.0
                if 'AF3' in ch_keys and 'AF4' in ch_keys:
                    result['avg_af'][b] = (bp_dict_rel[b]['AF3'] + bp_dict_rel[b]['AF4']) / 2.0
                if len(ch_keys) > 2:
                    result['avg_all'][b] = float(np.mean([bp_dict_rel[b][ch] for ch in ch_keys]))

        return result
