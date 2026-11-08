from mne.time_frequency import psd_array_multitaper
from scipy.integrate import simpson
from scipy.signal import welch
import numpy as np

from .. import CONSTANTS as cst

class Bandpower:
    """Calculates absolute or relative bandpowers using multitaper or Welch PSD."""

    @staticmethod
    def compute_psd(data, sfreq):
        """PSD lungo l'ultimo asse con il metodo di ``cst.PSD_ALGORITHM``.

        Accetta un'epoca ``(n_channels, n_times)`` oppure un blocco di epoche
        ``(n_epochs, n_channels, n_times)``: calcolare tutte le epoche in una
        chiamata evita il costo fisso per epoca.

        Returns:
            tuple: ``(freqs, psds)`` con ``psds`` della stessa forma di ``data``
            tranne l'ultimo asse, ristretto a ``cst.FREQ_RANGE``.
        """
        if cst.PSD_ALGORITHM == "multitaper":
            psds, freqs = psd_array_multitaper(
                data, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                bandwidth=1.0,
                adaptive=False,
                normalization="full",
                verbose=False,
                # 1 invece di -1: con 2 canali il pool di processi costa piu` del calcolo.
                n_jobs=1
            )
        elif cst.PSD_ALGORITHM == "welch":
            # scipy invece di mne.psd_array_welch: mne non supporta il detrend lineare per blocco
            freqs, psds = welch(
                data, fs=sfreq,
                nperseg=cst.WELCH_NPERSEG,
                noverlap=cst.WELCH_NOVERLAP,
                window=cst.WELCH_WINDOW,
                detrend=cst.WELCH_DETREND,
                scaling=cst.WELCH_SCALING,
                axis=-1,
            )
            keep = (freqs >= cst.FREQ_RANGE[0]) & (freqs <= cst.FREQ_RANGE[1])  # come fmin/fmax di mne
            freqs, psds = freqs[keep], psds[..., keep]
        else:
            raise ValueError("Invalid PSD algorithm")
        return freqs, psds

    @staticmethod
    def _band_values_from_psd(freqs, psds, relative=False, log=False):
        """Potenza per banda da una PSD ``(n_channels, n_freqs)``: ``{banda: {canale: valore}}``."""
        total_power = simpson(psds, x=freqs, axis=-1)

        result = {}
        for b_name, (fmin, fmax) in cst.BANDS.items():
            idx = (freqs >= fmin) & (freqs < fmax)  # estremo superiore escluso: niente bin condivisi tra bande adiacenti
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
        """Computes power across all configured frequency bands for an epoch.

        ``get_relative`` e ``get_log`` a ``None`` leggono ``cst.GET_RELATIVE_POWER`` e
        ``cst.GET_LOG_POWER`` al momento della chiamata (prima venivano fissati
        all'import del modulo). ``psd`` = ``(freqs, psds)`` gia` calcolata per
        questa epoca: se passata non viene ricalcolata.
        """
        if get_relative is None:
            get_relative = cst.GET_RELATIVE_POWER
        if get_log is None:
            get_log = cst.GET_LOG_POWER

        # Una sola PSD per epoca: assoluta, log e relativa derivano tutte da questa.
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
