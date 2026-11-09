"""Band power computation from multitaper or Welch PSDs."""

from mne.time_frequency import psd_array_multitaper
from scipy.integrate import simpson
from scipy.signal import welch
import numpy as np

from .. import CONSTANTS as cst

class Bandpower:
    """Calculates absolute or relative bandpowers using multitaper or Welch PSD."""

    @staticmethod
    def compute_psd(data, sfreq):
        """PSD along the last axis, with the method set in ``cst.PSD_ALGORITHM``.

        Accepts one epoch ``(n_channels, n_times)`` or a block of epochs
        ``(n_epochs, n_channels, n_times)``: computing all the epochs in one
        call avoids the fixed per-epoch cost.

        Returns:
            tuple: ``(freqs, psds)``, where ``psds`` has the same shape as
            ``data`` except the last axis, restricted to ``cst.FREQ_RANGE``.
        """
        if cst.PSD_ALGORITHM == "multitaper":
            psds, freqs = psd_array_multitaper(
                data, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                bandwidth=1.0,
                adaptive=False,
                normalization="full",
                verbose=False,
                # 1 instead of -1: with 2 channels the process pool costs more than the computation.
                n_jobs=1
            )
        elif cst.PSD_ALGORITHM == "welch":
            # scipy instead of mne.psd_array_welch: mne does not support per-segment linear detrend
            freqs, psds = welch(
                data, fs=sfreq,
                nperseg=cst.WELCH_NPERSEG,
                noverlap=cst.WELCH_NOVERLAP,
                window=cst.WELCH_WINDOW,
                detrend=cst.WELCH_DETREND,
                scaling=cst.WELCH_SCALING,
                axis=-1,
            )
            keep = (freqs >= cst.FREQ_RANGE[0]) & (freqs <= cst.FREQ_RANGE[1])  # same as mne's fmin/fmax
            freqs, psds = freqs[keep], psds[..., keep]
        else:
            raise ValueError("Invalid PSD algorithm")
        return freqs, psds

    @staticmethod
    def _band_values_from_psd(freqs, psds, relative=False, log=False):
        """Band power from a PSD ``(n_channels, n_freqs)``: ``{band: {channel: value}}``."""
        total_power = simpson(psds, x=freqs, axis=-1)

        result = {}
        for b_name, (fmin, fmax) in cst.BANDS.items():
            # Closed interval [fmin, fmax]: Simpson integrates the area between the first and the
            # last selected bin, so the edge bin must be included or the strip from the last bin
            # to fmax would belong to no band. Adjacent bands share only the edge point, not area.
            idx = (freqs >= fmin) & (freqs <= fmax)
            bp = simpson(psds[:, idx], x=freqs[idx], axis=-1) * 1e12  # V² -> µV²

            if relative:
                vals = bp / (total_power * 1e12)
            elif log:
                vals = np.log(bp + 1e-30)
            else:
                vals = bp

            result[b_name] = {
                ch: float(vals[i]) for i, ch in enumerate(cst.CHANS_MN8)
            }
        return result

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
        freqs, psds = Bandpower.compute_psd(data_2d, sfreq)
        return Bandpower._band_values_from_psd(freqs, psds, relative=relative, log=log)

    @staticmethod
    def calculate_task_bandpowers(data_2d, sfreq, get_relative=None, get_log=None, psd=None):
        """Compute the power in every configured frequency band for one epoch.

        When ``get_relative`` and ``get_log`` are ``None`` they read
        ``cst.GET_RELATIVE_POWER`` and ``cst.GET_LOG_POWER`` at call time.
        ``psd`` is an already computed ``(freqs, psds)`` pair for this epoch:
        if given, it is not recomputed.

        Returns:
            dict: ``{channel: {band: power}}``, plus an ``'avg'`` entry (mean of
            T7 and T8) when both channels exist. Log powers use the ``_log``
            suffix; relative powers, if enabled, overwrite the absolute ones.
        """
        if get_relative is None:
            get_relative = cst.GET_RELATIVE_POWER
        if get_log is None:
            get_log = cst.GET_LOG_POWER

        # One PSD per epoch: absolute, log and relative powers are all derived from it.
        freqs, psds = psd if psd is not None else Bandpower.compute_psd(data_2d, sfreq)
        bp_dict_abs = Bandpower._band_values_from_psd(freqs, psds)

        sample_band = list(cst.BANDS.keys())[0]
        ch_keys = list(bp_dict_abs[sample_band].keys())
        has_avg = 'T7' in ch_keys and 'T8' in ch_keys

        result = {ch: {} for ch in ch_keys}
        if has_avg:
            result['avg'] = {}

        def _store(bp_dict, suffix=""):
            for b in cst.BANDS:
                for ch in ch_keys:
                    result[ch][b + suffix] = bp_dict[b][ch]
                if has_avg:
                    result['avg'][b + suffix] = (bp_dict[b]['T7'] + bp_dict[b]['T8']) / 2.0

        _store(bp_dict_abs)
        if get_log:
            _store(Bandpower._band_values_from_psd(freqs, psds, log=True), "_log")
        if get_relative:
            _store(Bandpower._band_values_from_psd(freqs, psds, relative=True))

        return result
