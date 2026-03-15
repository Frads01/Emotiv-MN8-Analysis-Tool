from . import *

def _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=False):
    """
    Calcola la potenza per banda con mne_features per una singola epoca.

    `freq_bands` viene passato come dict { name: (fmin, fmax) } — il formato
    più stabile tra versioni di mne_features, che evita ambiguità nel parsing
    dell'array flat che causava il ValueError sul reshape.

    Args:
        data_2d  : np.ndarray, shape (n_channels, n_times)
        sfreq    : float, frequenza di campionamento
        relative : bool, se True restituisce potenza relativa

    Returns:
        dict  { band_name: { 'T7': float, 'T8': float } }
    """
    band_names = list(cst.BANDS.keys())
    n_bands    = len(band_names)
    n_channels = data_2d.shape[0]

    # Dict è il formato ufficialmente stabile per freq_bands in mne_features.
    # Con un array flat [fmin0,fmax0,fmin1,fmax1,...] alcune versioni
    # interpretano ogni valore come limite di bin separato → shape errata.
    freq_bands_dict = {b: cst.BANDS[b] for b in band_names}

    psd_params = {'welch_n_fft': data_2d.shape[-1], 'welch_n_overlap': 0}
    raw_out = compute_pow_freq_bands(
        sfreq=sfreq,
        data=data_2d,
        freq_bands=freq_bands_dict,
        normalize=relative,
        ratios=None,
        psd_method='welch',
        log=False,
        psd_params=psd_params,
    )
    # Output garantito: (n_channels * n_bands,), ordine ch0_b0…ch0_bN, ch1_b0…ch1_bN
    if raw_out.size != n_channels * n_bands:
        raise ValueError(
            f"mne_features ha restituito {raw_out.size} valori, "
            f"attesi {n_channels} × {n_bands} = {n_channels * n_bands}. "
            f"Verifica che BANDS non contenga bande duplicate o sovrapposte "
            f"che mne_features potrebbe collassare."
        )

    powers = raw_out.reshape(n_channels, n_bands)

    # Scala a µV² solo per potenza assoluta
    if not relative:
        powers = powers * 1e12

    return {
        b_name: {
            'T7': float(powers[cst.CHANS_ENUM['T7'], b_idx]),
            'T8': float(powers[cst.CHANS_ENUM['T8'], b_idx]),
        }
        for b_idx, b_name in enumerate(band_names)
    }

class Bandpower:
    """
    Calcola bandpower assoluta o relativa usando mne_features.

    Il metodo principale è `calculate_task_bp`, che chiama
    `_compute_pow_freq_bands_for_epoch` una sola volta per epoca e
    restituisce tutte le bande in un unico dizionario.
    Il dizionario risultante può essere riutilizzato da `Indexes`
    senza ricalcolare la PSD.
    """

    # ------------------------------------------------------------------
    # Metodi statici di supporto (fallback con PSD pre-calcolata)
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_chan_bandpower(psd, freqs, band, channel, total_power=None):
        """
        Fallback con integrazione Simpson — usato solo quando si dispone già
        di una PSD pre-calcolata (es. da `calculate_welch_psd`).

        Preferire `calculate_task_bp` che usa mne_features internamente
        e calcola tutte le bande in una sola chiamata.
        """
        idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            abs_power = simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            abs_power = simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        else:
            return None

        if getattr(cst, 'USE_RELATIVE_POWER', False):
            if total_power is None:
                raise ValueError("total_power must be provided for relative power calculation")
            if total_power == 0 or np.isnan(total_power):
                return np.nan
            return abs_power / total_power
        else:
            return abs_power * 1e12

    @staticmethod
    def calculate_total_power(psd, freqs, channel, freq_range=cst.FREQ_RANGE):
        """Calcola la potenza totale su un range di frequenze (metodo Simpson)."""
        idx = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            return simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            return simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        return None

    # ------------------------------------------------------------------
    # Metodi principali
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_bandpowers(bp_dict, band_name):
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
    def calculate_task_bp(data_2d, sfreq, is_relative=cst.USE_RELATIVE_POWER):
        """
        Calcola la potenza per TUTTE le bande di cst.BANDS in una sola
        chiamata a mne_features.

        Args:
            data_2d    : np.ndarray, shape (n_channels, n_times)
            sfreq      : float, frequenza di campionamento
            is_relative: bool, se True calcola sia assoluta che relativa,
                              se False calcola solo assoluta

        Returns:
            dict { 'T7': { band: float }, 'T8': { band: float } }
            oppure
            dict { 'T7': { band: float, band+'_rel': float }, 'T8': { band: float, band+'_rel': float } }
            quando is_relative=True
        """
        # Calcola sempre la potenza assoluta
        bp_dict_abs = _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=False)

        result = {
            'T7': {b: bp_dict_abs[b]['T7'] for b in cst.BANDS},
            'T8': {b: bp_dict_abs[b]['T8'] for b in cst.BANDS},
        }

        # Se richiesto, calcola anche la potenza relativa
        if is_relative:
            bp_dict_rel = _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=True)
            for ch in ['T7', 'T8']:
                for b in cst.BANDS:
                    result[ch][b + '_rel'] = bp_dict_rel[b][ch]

        return result