from . import *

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
    def _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=False, log=False):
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
        n_bands = len(band_names)
        n_channels = data_2d.shape[0]

        # Dict è il formato ufficialmente stabile per freq_bands in mne_features.
        # Con un array flat [fmin0,fmax0,fmin1,fmax1,...] alcune versioni
        # interpretano ogni valore come limite di bin separato → shape errata.
        freq_bands_dict = {b: cst.BANDS[b] for b in band_names}

        psd_params = {
            'welch_n_fft': 256,
            'welch_n_overlap': 64,
            'welch_n_per_seg': 128,
        }

        raw_out = compute_pow_freq_bands(
            sfreq=sfreq,
            data=data_2d,
            freq_bands=freq_bands_dict,
            normalize=relative,
            ratios=None,
            psd_method='welch',
            log=log,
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
    def calculate_task_bandpowers(data_2d, sfreq,
                                  get_relative=cst.GET_RELATIVE_POWER,
                                  get_log=cst.GET_LOG_POWER):
        """
        Calcola la potenza per TUTTE le bande di cst.BANDS in una sola
        chiamata a mne_features.

        Args:
            data_2d    : np.ndarray, shape (n_channels, n_times)
            sfreq      : float, frequenza di campionamento
            get_relative: bool, se True calcola sia assoluta che relativa,
                              se False calcola solo assoluta

        Returns:
            dict { 'T7': { band: float }, 'T8': { band: float } }
            oppure
            dict { 'T7': { band: float, band+'_rel': float }, 'T8': { band: float, band+'_rel': float } }
            quando is_relative=True
        """
        # Calcola sempre la potenza assoluta
        bp_dict_abs = Bandpower()._compute_pow_freq_bands_for_epoch(data_2d, sfreq)

        result = {
            'T7': {b: bp_dict_abs[b]['T7'] for b in cst.BANDS},
            'T8': {b: bp_dict_abs[b]['T8'] for b in cst.BANDS},
            'avg': {b: (bp_dict_abs[b]['T7'] + bp_dict_abs[b]['T8'])/2 for b in cst.BANDS}
        }

        if get_log:
            bp_dict_rel = Bandpower()._compute_pow_freq_bands_for_epoch(data_2d, sfreq, log=True)
            for b in cst.BANDS:
                result['T7'][b + '_log'] = bp_dict_rel[b]['T7']
                result['T8'][b + '_log'] = bp_dict_rel[b]['T8']
                result['avg'][b + '_log'] = 10 * np.log10((result['T7'][b]+result['T8'][b]) / 2)

        # Se richiesto, calcola anche la potenza relativa
        if get_relative:
            bp_dict_rel = Bandpower()._compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=True)
            for b in cst.BANDS:
                result['T7'][b + '_rel'] = bp_dict_rel[b]['T7']
                result['T8'][b + '_rel'] = bp_dict_rel[b]['T8']
                result['avg'][b + '_rel'] = (bp_dict_rel[b]['T7'] + bp_dict_rel[b]['T8']) / 2

        return result