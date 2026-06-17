"""Bandpower extraction for fixed EEG epochs."""

import numpy as np
from mne.time_frequency import psd_array_multitaper, psd_array_welch
from scipy.integrate import simpson

from .. import CONSTANTS as cst

class Bandpower:
    """
    Calcola bandpower assoluta o relativa usando mne_features.

    Il metodo principale è `calculate_task_bp`, che chiama
    `_compute_pow_freq_bands_for_epoch` una sola volta per epoca e
    restituisce tutte le bande in un unico dizionario.
    Il dizionario risultante può essere riutilizzato da `Indexes`
    senza ricalcolare la PSD.
    """

    @staticmethod
    def _compute_pow_freq_bands_for_epoch(data_2d, sfreq, log=False):
        """
        Calcola la potenza per banda con mne_features per una singola epoca.

        La PSD viene calcolata con Multitaper o Welch in base a
        `cst.PSD_ALGORITHM`, poi integrata sulle bande definite in `cst.BANDS`.

        Args:
            data_2d  : np.ndarray, shape (n_channels, n_times)
            sfreq    : float, frequenza di campionamento
            log      : bool, se True restituisce log-potenza

        Returns:
            dict  { band_name: { 'T7': float, 'T8': float } }
        """

        if cst.EPOCH_SEC < 3.0 or cst.PSD_ALGORITHM == "multitaper":
            psds, freqs = psd_array_multitaper(
                data_2d, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                bandwidth=3,
                adaptive=True,
                normalization="full",
                verbose=False,
                n_jobs=-1
            )
        elif cst.PSD_ALGORITHM == "welch":
            psds, freqs = psd_array_welch(
                data_2d, sfreq=sfreq,
                fmin=cst.FREQ_RANGE[0], fmax=cst.FREQ_RANGE[1],
                n_per_seg=int(2.0 * sfreq),
                n_fft=int(2.0 * sfreq),
                n_overlap=int(1.0 * sfreq),
                verbose=False,
                n_jobs=-1
            )
        else:
            raise ValueError("Invalid PSD algorithm")

        band_names = list(cst.BANDS.keys())

        result = {}
        for b_name in band_names:
            fmin, fmax = cst.BANDS[b_name]
            idx = (freqs >= fmin) & (freqs <= fmax)
            bp = simpson(psds[:, idx], x=freqs[idx], axis=-1) * 1e12  # V² → µV²

            if log:
                vals = np.log(bp + 1e-30)
            else:
                vals = bp

            result[b_name] = {
                'T7': float(vals[cst.CHANS_ENUM['T7']]),
                'T8': float(vals[cst.CHANS_ENUM['T8']]),
            }

        return result

    # ------------------------------------------------------------------
    # Metodi principali
    # ------------------------------------------------------------------

    @staticmethod
    def get_bandpowers(bp_dict, band_name):
        """
        Estrae (t7_power, t8_power) per una singola banda dal dizionario
        pre-calcolato da `calculate_task_bp`.

        Args:
            bp_dict   : dict { band_name: { 'T7': float, 'T8': float } }
                        — già calcolato da `calculate_task_bp`
            band_name : str, chiave di cst.BANDS

        Returns:
            Tuple (t7_power, t8_power)
        """
        return bp_dict[band_name]['T7'], bp_dict[band_name]['T8']

    @staticmethod
    def calculate_task_bandpowers(data_2d, sfreq):
        """
        Calcola la potenza assoluta e la log-potenza per tutte le bande di
        cst.BANDS. Questo e' il solo percorso usato da `main_clean`.

        Args:
            data_2d    : np.ndarray, shape (n_channels, n_times)
            sfreq      : float, frequenza di campionamento
            get_relative: bool, se True calcola sia assoluta che relativa,
                              se False calcola solo assoluta

        Returns:
            dict { 'T7': { band: float }, 'T8': { band: float }, 'avg': {...} }
            oppure
            include anche le chiavi `<band>_log`.
        """
        # Calcola sempre la potenza assoluta
        bp_dict_abs = Bandpower._compute_pow_freq_bands_for_epoch(data_2d, sfreq)

        result = {
            'T7': {b: bp_dict_abs[b]['T7'] for b in cst.BANDS},
            'T8': {b: bp_dict_abs[b]['T8'] for b in cst.BANDS},
            'avg': {b: (bp_dict_abs[b]['T7'] + bp_dict_abs[b]['T8'])/2 for b in cst.BANDS}
        }

        bp_dict_log = Bandpower._compute_pow_freq_bands_for_epoch(data_2d, sfreq, log=True)
        for b in cst.BANDS:
            result['T7'][b + '_log'] = bp_dict_log[b]['T7']
            result['T8'][b + '_log'] = bp_dict_log[b]['T8']
            result['avg'][b + '_log'] = (bp_dict_log[b]['T7'] + bp_dict_log[b]['T8']) / 2

        return result
