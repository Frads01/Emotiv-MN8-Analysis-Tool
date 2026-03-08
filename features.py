import numpy as np
from mne_features.univariate import compute_pow_freq_bands
from scipy.integrate import simpson
import CONSTANTS as cst


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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

    if not relative:
        powers = powers * 1e12  # Scala a µV², coerente con la versione originale

    return {
        b_name: {
            'T7': float(powers[cst.CHANS_ENUM['T7'], b_idx]),
            'T8': float(powers[cst.CHANS_ENUM['T8'], b_idx]),
        }
        for b_idx, b_name in enumerate(band_names)
    }


# ---------------------------------------------------------------------------
# PSD  (interfaccia invariata)
# ---------------------------------------------------------------------------

class PSD:
    @staticmethod
    def calculate_welch_psd(raw):
        """Compute Power Spectral Density using Welch method."""
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    @staticmethod
    def calculate_multitaper_psd(raw):
        """Compute Power Spectral Density using Multitaper method."""
        return raw.compute_psd(method='multitaper', verbose=False, picks="eeg")

    @staticmethod
    def calculate_spectral_entropy(psd_array):
        """
        Calcola l'Entropia Spettrale Normalizzata [0, 1] dalla PSD di Welch.

        Args:
            psd_array: Array 1D o 2D contenente le potenze spettrali
        Returns:
            float: Spectral Entropy normalizzata (0 = segnale prevedibile, 1 = rumore bianco)
        """
        psd_sum = np.sum(psd_array, axis=-1, keepdims=True)
        psd_norm = psd_array / np.clip(psd_sum, a_min=1e-12, a_max=None)

        se = -np.sum(
            psd_norm * np.log2(np.clip(psd_norm, a_min=1e-12, a_max=None)),
            axis=-1
        )

        n_bins = psd_array.shape[-1]
        se_normalized = se / np.log2(n_bins)
        return float(se_normalized)


# ---------------------------------------------------------------------------
# Bandpower  (interfaccia invariata, calcolo via mne_features)
# ---------------------------------------------------------------------------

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
            is_relative: bool, se True restituisce potenza relativa

        Returns:
            dict { 'T7': { band: float }, 'T8': { band: float } }
            — formato identico alla versione originale, compatibile con
              tutto il codice esterno (main, metrics, plotter).
        """
        bp_dict = _compute_pow_freq_bands_for_epoch(data_2d, sfreq, relative=is_relative)
        return {
            'T7': {b: bp_dict[b]['T7'] for b in cst.BANDS},
            'T8': {b: bp_dict[b]['T8'] for b in cst.BANDS},
        }


# ---------------------------------------------------------------------------
# Indexes  (interfaccia invariata, ora riceve data_2d + sfreq)
# ---------------------------------------------------------------------------

class Indexes:
    """
    Calcola indici cognitivi dalla potenza per banda.

    Tutti i metodi ricevono `bp_dict` — il dizionario
    { band_name: { 'T7': float, 'T8': float } } già prodotto da
    `Bandpower.calculate_task_bp` — in modo da non ricalcolare mai
    la PSD più di una volta per epoca.
    """

    @staticmethod
    def _get_band(bp_dict, band_name):
        """Estrae (t7, t8) per una banda dal dizionario pre-calcolato."""
        return Bandpower.calculate_bandpowers(bp_dict, band_name)

    def calculate_beta_theta_ratio(self, bp_dict):
        """Beta/Theta Ratio (BTR) — associato all'attenzione."""
        t7_theta, t8_theta = self._get_band(bp_dict, 'theta')
        t7_beta,  t8_beta  = self._get_band(bp_dict, 'beta')

        btr_t7 = t7_beta / t7_theta
        btr_t8 = t8_beta / t8_theta

        if cst.USE_BAND_AVG:
            btr_avg = float(np.mean([t7_beta, t8_beta])) / float(np.mean([t7_theta, t8_theta]))
        else:
            btr_avg = (btr_t7 + btr_t8) / 2

        return {'T7': btr_t7, 'T8': btr_t8, 'avg': btr_avg}

    def calculate_task_load_index(self, bp_dict):
        """Task Load Index (TLI = Theta/Alpha) — carico cognitivo."""
        t7_theta, t8_theta = self._get_band(bp_dict, 'theta')
        t7_alpha, t8_alpha = self._get_band(bp_dict, 'alpha')

        tli_t7 = t7_theta / t7_alpha
        tli_t8 = t8_theta / t8_alpha

        if cst.USE_BAND_AVG:
            tli_avg = float(np.mean([t7_theta, t8_theta])) / float(np.mean([t7_alpha, t8_alpha]))
        else:
            tli_avg = (tli_t7 + tli_t8) / 2

        return {'T7': tli_t7, 'T8': tli_t8, 'avg': tli_avg}

    def calculate_engagement_index(self, bp_dict):
        """Engagement Index (EI = BetaH / (Alpha + Theta)) — focus."""
        t7_theta, t8_theta = self._get_band(bp_dict, 'theta')
        t7_alpha, t8_alpha = self._get_band(bp_dict, 'alpha')
        t7_betaH, t8_betaH = self._get_band(bp_dict, 'betaH')

        ei_t7 = t7_betaH / (t7_alpha + t7_theta)
        ei_t8 = t8_betaH / (t8_alpha + t8_theta)

        if cst.USE_BAND_AVG:
            ei_avg = (
                float(np.mean([t7_betaH, t8_betaH]))
                / (float(np.mean([t7_alpha, t8_alpha])) + float(np.mean([t7_theta, t8_theta])))
            )
        else:
            ei_avg = (ei_t7 + ei_t8) / 2

        return {'T7': ei_t7, 'T8': ei_t8, 'avg': ei_avg}

    def calculate_beta_alpha_ratio(self, bp_dict):
        """Beta/Alpha Ratio (BAR = BetaH/Alpha) — rilassamento."""
        t7_alpha,  t8_alpha  = self._get_band(bp_dict, 'alpha')
        t7_betaH,  t8_betaH  = self._get_band(bp_dict, 'betaH')

        bar_t7 = t7_betaH / t7_alpha
        bar_t8 = t8_betaH / t8_alpha

        if cst.USE_BAND_AVG:
            bar_avg = float(np.mean([t7_betaH, t8_betaH])) / float(np.mean([t7_alpha, t8_alpha]))
        else:
            bar_avg = (bar_t7 + bar_t8) / 2

        return {'T7': bar_t7, 'T8': bar_t8, 'avg': bar_avg}

    def calculate_alpha_asymmetry(self, bp_dict):
        """Alpha Asymmetry (AA = log(AlphaT8) − log(AlphaT7))."""
        t7_alpha, t8_alpha = self._get_band(bp_dict, 'alpha')
        aa = float(np.log(t8_alpha) - np.log(t7_alpha))
        return {'T7': None, 'T8': None, 'avg': aa}

    def calculate_task_ratios(self, bp_dict):
        """
        Calcola tutti i ratio definiti in cst.RATIOS dal dizionario
        di bandpower pre-calcolato.

        Args:
            bp_dict : dict { band_name: { 'T7': float, 'T8': float } }
                      Prodotto da `Bandpower.calculate_task_bp`.
        """
        mapping = {
            'btr': self.calculate_beta_theta_ratio,
            'tli': self.calculate_task_load_index,
            'ei':  self.calculate_engagement_index,
            'bar': self.calculate_beta_alpha_ratio,
            'aa':  self.calculate_alpha_asymmetry,
        }
        return {
            r: mapping[r](bp_dict)
            for r in cst.RATIOS.keys()
            if r in mapping
        }


# ---------------------------------------------------------------------------
# Variations  (invariata)
# ---------------------------------------------------------------------------

class Variations:
    """Calcola variazioni rispetto alla baseline (ERD/ERS)."""

    @staticmethod
    def calculate_variation(baseline_mean, current_value, baseline_std=None,
                            is_std=cst.USE_STD_FOR_VARIATION, is_log=cst.IS_LOG):
        """
        Calcola la variazione per un singolo valore di canale.

        Args:
            baseline_mean  : float, media/mediana dalla baseline
            current_value  : float, valore dell'epoca corrente
            baseline_std   : float, deviazione standard dalla baseline
            is_std         : bool, usa normalizzazione per std se True
            is_log         : bool (non usato, mantenuto per compatibilità)

        Returns:
            float: valore di variazione
        """
        if is_std and baseline_std is not None:
            variation = (current_value - baseline_mean) / baseline_std
        else:
            variation = ((current_value - baseline_mean) / baseline_mean) * 100

        return float(variation)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_stats(data):
    clean_data = [x for x in data if x is not None and not np.isnan(x)]
    if not clean_data:
        return {
            'mean': np.nan, 'median': np.nan,
            'std': np.nan, 'min': np.nan, 'max': np.nan
        }
    return {
        'mean':   float(np.mean(clean_data)),
        'median': float(np.median(clean_data)),
        'std':    float(np.std(clean_data)),
        'min':    float(np.min(clean_data)),
        'max':    float(np.max(clean_data)),
    }


def _interpolate_missing_epochs(data_list, data_type):
    """
    Interpola i valori mancanti nelle epoche scartate.

    Args:
        data_list : list[dict]
        data_type : 'bandpower' | 'ratios' | 'spectral_entropy'

    Returns:
        list[dict] completa con epoche interpolate
    """
    import pandas as pd

    if not data_list:
        return data_list

    indices = [e['epoch_idx'] for e in data_list]
    min_idx, max_idx = min(indices), max(indices)

    if len(indices) == max_idx - min_idx + 1:
        return data_list

    data_dict = {e['epoch_idx']: e for e in data_list}
    complete_data = []

    for current_idx in range(min_idx, max_idx + 1):
        if current_idx in data_dict:
            complete_data.append(data_dict[current_idx])
        else:
            if data_type == 'bandpower':
                bands_present = list(data_list[0]['bandpower']['T7'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'bandpower': {
                        'T7': {b: np.nan for b in bands_present},
                        'T8': {b: np.nan for b in bands_present},
                    }
                }
            elif data_type == 'ratios':
                ratios_present = list(data_list[0]['ratios'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'ratios': {
                        r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan}
                        for r in ratios_present
                    }
                }
            elif data_type == 'spectral_entropy':
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'spectral_entropy': {'T7': np.nan, 'T8': np.nan},
                }

            complete_data.append(nan_entry)

    # Interpola metadati temporali
    timestamps     = pd.Series([e['start_timestamp']     for e in complete_data]).interpolate('linear')
    timestamps_rel = pd.Series([e['start_timestamp_rel'] for e in complete_data]).interpolate('linear')
    tmin_vals      = pd.Series([e['tmin']                for e in complete_data]).interpolate('linear')
    tmax_vals      = pd.Series([e['tmax']                for e in complete_data]).interpolate('linear')

    for i, e in enumerate(complete_data):
        e['start_timestamp']     = round(float(timestamps.iloc[i]),     6)
        e['start_timestamp_rel'] = round(float(timestamps_rel.iloc[i]), 6)
        e['tmin']                = round(float(tmin_vals.iloc[i]),      2)
        e['tmax']                = round(float(tmax_vals.iloc[i]),      2)

    # Interpola valori specifici
    if data_type == 'bandpower':
        bands_present = list(data_list[0]['bandpower']['T7'].keys())
        for ch in ['T7', 'T8']:
            for band in bands_present:
                vals = [e['bandpower'][ch][band] for e in complete_data]
                vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['bandpower'][ch][band] = (
                            float(vals_interp.iloc[i])
                            if not pd.isna(vals_interp.iloc[i])
                            else np.nan
                        )

    elif data_type == 'ratios':
        ratios_present = list(complete_data[0]['ratios'].keys())
        for r in ratios_present:
            for ch in ['T7', 'T8', 'avg']:
                if complete_data[0]['ratios'][r][ch] is None:
                    continue
                vals = [e['ratios'][r][ch] for e in complete_data]
                vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['ratios'][r][ch] = (
                            float(vals_interp.iloc[i])
                            if not pd.isna(vals_interp.iloc[i])
                            else np.nan
                        )

    elif data_type == 'spectral_entropy':
        for ch in ['T7', 'T8']:
            vals = [e['spectral_entropy'][ch] for e in complete_data]
            vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
            for i, e in enumerate(complete_data):
                if pd.isna(vals[i]):
                    e['spectral_entropy'][ch] = (
                        float(vals_interp.iloc[i])
                        if not pd.isna(vals_interp.iloc[i])
                        else np.nan
                    )

    return complete_data


# ---------------------------------------------------------------------------
# calculate_task_data  (interfaccia invariata)
# ---------------------------------------------------------------------------

def calculate_task_data(epochs, info):
    """
    Calcola bandpower, ratio ed entropia spettrale per tutte le epoche.

    Returns:
        bp, bp_stats, ratio, ratio_stats, entropy, entropy_stats
    """
    bp, ratio, entropy = [], [], []

    events = epochs.events
    sfreq  = epochs.info['sfreq']

    idx_calc = Indexes()

    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq

        meta = {
            'epoch_idx':           int(epochs.selection[i]),
            'start_timestamp':     round(float(info['start_timestamp']) + event_time_sec, 6),
            'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 6),
            'tmin':                round(event_time_sec - cst.EPOCH_SEC, 2),
            'tmax':                round(event_time_sec, 2),
        }

        # epoch ha shape (1, n_channels, n_times) → squeeze a (n_channels, n_times)
        data_2d = epoch.squeeze(0) if epoch.ndim == 3 else epoch

        # ---- PSD Welch via MNE (usata solo per Spectral Entropy) ----
        spec = PSD().calculate_welch_psd(epochs[i])
        psd_data, _ = spec.get_data(return_freqs=True)

        # ---- Bandpower: UNA sola chiamata a mne_features per tutta l'epoca ----
        # _bp_internal = { band: { 'T7': float, 'T8': float } }  — formato interno
        # Condiviso con Indexes: la PSD non viene ricalcolata per ogni ratio/banda
        _bp_internal = _compute_pow_freq_bands_for_epoch(data_2d, sfreq,
                                                         relative=cst.USE_RELATIVE_POWER)

        # Formato output pubblico: { 'T7': { band: val }, 'T8': { band: val } }
        # Identico alla versione originale → main, metrics, plotter invariati
        bp.append({
            **meta,
            'bandpower': {
                'T7': {b: _bp_internal[b]['T7'] for b in cst.BANDS},
                'T8': {b: _bp_internal[b]['T8'] for b in cst.BANDS},
            }
        })

        # ---- Ratios: Indexes legge da _bp_internal → zero ricalcoli PSD ----
        ratio.append({**meta, 'ratios': idx_calc.calculate_task_ratios(_bp_internal)})

        t7_idx = cst.CHANS_ENUM['T7']
        t8_idx = cst.CHANS_ENUM['T8']

        if psd_data.ndim == 2:
            se_t7 = PSD.calculate_spectral_entropy(psd_data[t7_idx, :])
            se_t8 = PSD.calculate_spectral_entropy(psd_data[t8_idx, :])
        elif psd_data.ndim == 3:
            se_t7 = PSD.calculate_spectral_entropy(psd_data[:, t7_idx, :].mean(axis=0))
            se_t8 = PSD.calculate_spectral_entropy(psd_data[:, t8_idx, :].mean(axis=0))

        entropy.append({**meta, 'spectral_entropy': {'T7': se_t7, 'T8': se_t8}})

    # Interpolazione epoche mancanti
    if cst.INTERPOLATE_MISSING_EPOCHS:
        bp      = _interpolate_missing_epochs(bp,      'bandpower')
        ratio   = _interpolate_missing_epochs(ratio,   'ratios')
        entropy = _interpolate_missing_epochs(entropy, 'spectral_entropy')

    # ---- Statistiche BP ----
    bp_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

    # ---- Statistiche Ratio ----
    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
            ratio_stats[ch][r] = _get_stats(vals) if vals else None

    # ---- Statistiche Entropia ----
    entropy_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        vals = [e['spectral_entropy'][ch] for e in entropy]
        entropy_stats[ch] = _get_stats(vals)

    return bp, bp_stats, ratio, ratio_stats, entropy, entropy_stats


# ---------------------------------------------------------------------------
# calculate_task_variations_from_baseline  (invariata)
# ---------------------------------------------------------------------------

def calculate_task_variations_from_baseline(baseline_bp_stats,
                                            baseline_ratio_stats,
                                            baseline_entropy_stats,
                                            task_bp,
                                            task_ratio,
                                            task_entropy):
    task_variations = []

    for epoch_bp, epoch_ratio, epoch_entropy in zip(task_bp, task_ratio, task_entropy):
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp']      = {'T7': {}, 'T8': {}}
        epoch_var['ratio']   = {'T7': {}, 'T8': {}, 'avg': {}}
        epoch_var['entropy'] = {'T7': None, 'T8': None}

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    baseline_mean=baseline_bp_stats[ch][band]['median'],
                    current_value=epoch_bp['bandpower'][ch][band],
                    baseline_std=baseline_bp_stats[ch][band]['std'],
                    is_std=cst.USE_STD_FOR_VARIATION,
                )

        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                if not (r == 'aa' and ch in ('T7', 'T8')):
                    epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                        baseline_mean=baseline_ratio_stats[ch][r]['mean'],
                        current_value=epoch_ratio['ratios'][r][ch],
                        baseline_std=baseline_ratio_stats[ch][r]['std'],
                        is_std=cst.USE_STD_FOR_VARIATION,
                    )

        for ch in ['T7', 'T8']:
            epoch_var['entropy'][ch] = Variations().calculate_variation(
                baseline_mean=baseline_entropy_stats[ch]['median'],
                current_value=epoch_entropy['spectral_entropy'][ch],
                baseline_std=baseline_entropy_stats[ch]['std'],
                is_std=cst.USE_STD_FOR_VARIATION,
            )

        task_variations.append(epoch_var)

    # Statistiche variazioni
    task_variations_stats = {
        'bp':      {'T7': {}, 'T8': {}},
        'ratio':   {'T7': {}, 'T8': {}, 'avg': {}},
        'entropy': {'T7': {}, 'T8': {}},
    }

    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            if band in task_variations[0]['bp'][ch]:
                vals = [e['bp'][ch][band] for e in task_variations]
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            if r in task_variations[0]['ratio'][ch]:
                vals = [e['ratio'][ch][r] for e in task_variations]
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)

    for ch in ['T7', 'T8']:
        vals = [e['entropy'][ch] for e in task_variations]
        task_variations_stats['entropy'][ch] = _get_stats(vals)

    return task_variations, task_variations_stats