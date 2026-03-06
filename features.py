import numpy as np
from scipy.integrate import simpson
import CONSTANTS as cst


class PSD:
    @staticmethod
    def calculate_welch_psd(raw):
        """Compute Power Spectral Density using Welch method."""
        # print("\n---- Computing PSD with Welch's Method... ----")
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    @staticmethod
    def calculate_multitaper_psd(raw):
        """Compute Power Spectral Density using Multitaper method."""
        # print("\n---- Computing PSD with Multitaper Method... ----")
        return raw.compute_psd(method='multitaper', verbose=False, picks="eeg")

    @staticmethod
    def calculate_spectral_entropy(psd_array):
        """
        Calcola l'Entropia Spettrale Normalizzata [0, 1] dalla PSD di Welch.

        Args:
            psd_array: Array 1D o 2D contenente le potenze spettrali (es. per il canale T7 o T8)
        Returns:
            Valore di Spectral Entropy (0 = segnale prevedibile/picco unico, 1 = rumore bianco/massima complessità)
        """
        # 1. Normalizza la PSD in una distribuzione di probabilità (P)
        # np.clip previene la divisione per zero se l'array è nullo
        psd_sum = np.sum(psd_array, axis=-1, keepdims=True)
        psd_norm = psd_array / np.clip(psd_sum, a_min=1e-12, a_max=None)

        # 2. Applica l'Entropia di Shannon: H = - sum(P * log2(P))
        # np.clip dentro il logaritmo previene log2(0)
        se = -np.sum(psd_norm * np.log2(np.clip(psd_norm, a_min=1e-12, a_max=None)), axis=-1)

        # 3. Normalizzazione [0, 1] dividendo per il log2 del numero di bin di frequenza
        n_bins = psd_array.shape[-1]
        se_normalized = se / np.log2(n_bins)

        return float(se_normalized)


class Bandpower:
    """Computes absolute and is_relative bandpower for specific frequency bands and channels."""

    @staticmethod
    def calculate_chan_bandpower(psd, freqs, band, channel, total_power=None):
        """Calculate absolute or relative bandpower for a single channel using Simpson's rule.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            band: Tuple (fmin, fmax) defining the frequency band
            channel: Channel name ('T7' or 'T8')
            is_relative: If True, returns is_relative power (percentage of total power)
            total_power: Pre-calculated total power (used when is_relative=True)

        Returns:
            Absolute or is_relative bandpower for the specified channel and band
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
                raise ValueError("total_power must be provided for is_relative power calculation")

            # Calcolo potenza relativa lineare
            if total_power == 0 or np.isnan(total_power):
                return np.nan
            power_out = abs_power / total_power
        else:
            # Potenza assoluta
            power_out = abs_power * 1e12

        return power_out

    @staticmethod
    def calculate_total_power(psd, freqs, channel, freq_range=cst.FREQ_RANGE):
        """Calculate total power across a frequency range for normalization.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            channel: Channel name ('T7' or 'T8')
            freq_range: Tuple (fmin, fmax) for total power calculation (default: 4-45 Hz)

        Returns:
            Total power for the specified channel
        """
        idx = np.where((freqs >= freq_range[0]) & (freqs <= freq_range[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            return simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            return simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        return None

    def calculate_bandpowers(self, psd, freqs, band, relative=cst.USE_RELATIVE_POWER):
        """Calculate bandpower for T7 and T8 channels.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            band: Tuple (fmin, fmax) defining the frequency band
            relative: If True, returns is_relative power (percentage of total power)

        Returns:
            Tuple (t7_power, t8_power) - absolute or is_relative power for both channels
        """
        if relative:
            # Calculate total power for each channel
            t7_total = self.calculate_total_power(psd, freqs, 'T7')
            t8_total = self.calculate_total_power(psd, freqs, 'T8')

            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7', total_power=t7_total)
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8', total_power=t8_total)
        else:
            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')

        return t7_power, t8_power

    def calculate_task_bp(self, psd, freqs, is_relative=cst.USE_RELATIVE_POWER):
        """Returns power for all bands defined in BANDS constant.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            is_relative: If True, returns relative power (percentage of total power)

        Returns:
            Dictionary with power values for T7 and T8 channels across all bands
        """
        res = {'T7': {}, 'T8': {}}
        for b_name in cst.BANDS.keys():
            t7, t8 = self.calculate_bandpowers(psd, freqs, cst.BANDS[b_name], relative=is_relative)
            res['T7'][b_name], res['T8'][b_name] = t7, t8
        return res


class Indexes:
    """Computes cognitive indexes from EEG power spectral density."""

    def calculate_beta_theta_ratio(self, psds, freqs):
        """Calculate Beta/Theta Ratio (BTR) - associated with attention."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        btr_t7 = t7_beta / t7_theta
        btr_t8 = t8_beta / t8_theta

        if cst.USE_BAND_AVG:
            avg_theta = float(np.mean([t7_theta, t8_theta]))
            avg_beta = float(np.mean([t7_beta, t8_beta]))
            btr_avg = avg_beta / avg_theta
        else:
            btr_avg = (btr_t7 + btr_t8) / 2

        return {
            'T7': btr_t7,
            'T8': btr_t8,
            'avg': btr_avg
        }

    def calculate_task_load_index(self, psds, freqs):
        """Calculate Task Load Index (TLI = Theta/Alpha) - associated with cognitive load."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        tli_t7 = t7_theta / t7_alpha
        tli_t8 = t8_theta / t8_alpha

        if cst.USE_BAND_AVG:
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            tli_avg = theta_avg / alpha_avg
        else:
            tli_avg = (tli_t7 + tli_t8) / 2

        return {
            'T7': tli_t7,
            'T8': tli_t8,
            'avg': tli_avg
        }

    def calculate_engagement_index(self, psds, freqs):
        """Calculate Engagement Index (EI = BetaH/(Alpha+Theta)) - associated with focus."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        ei_t7 = t7_beta / (t7_alpha + t7_theta)
        ei_t8 = t8_beta / (t8_alpha + t8_theta)

        if cst.USE_BAND_AVG:
            beta_avg = float(np.mean([t7_beta, t8_beta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            ei_avg = beta_avg / (alpha_avg + theta_avg)
        else:
            ei_avg = (ei_t7 + ei_t8) / 2

        return {
            'T7': ei_t7,
            'T8': ei_t8,
            'avg': ei_avg
        }

    def calculate_beta_alpha_ratio(self, psds, freqs):
        """Calculate Beta/Alpha Ratio (BAR = BetaH/Alpha) - associated with relaxation."""
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_betaH, t8_betaH = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        bar_t7 = t7_betaH / t7_alpha
        bar_t8 = t8_betaH / t8_alpha

        if cst.USE_BAND_AVG:
            betaH_avg = float(np.mean([t7_betaH, t8_betaH]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            bar_avg = betaH_avg / alpha_avg
        else:
            bar_avg = (bar_t7 + bar_t8) / 2

        return {
            'T7': bar_t7,
            'T8': bar_t8,
            'avg': bar_avg
        }

    def calculate_alpha_asymmetry(self, psds, freqs):
        """Calculate Alpha Asymmetry (AA = log(AlphaT8) - log(AlphaT7))"""
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        aa = np.log(t8_alpha) - np.log(t7_alpha)

        return {
            'T7': None,
            'T8': None,
            'avg': float(aa)
        }

    def calculate_task_ratios(self, psd, freqs):
        """Calculates all ratios defined in the RATIOS constant."""
        mapping = {
            'btr': self.calculate_beta_theta_ratio,
            'tli': self.calculate_task_load_index,
            'ei': self.calculate_engagement_index,
            'bar': self.calculate_beta_alpha_ratio,
            'aa': self.calculate_alpha_asymmetry
        }
        return {r: mapping[r](psd, freqs) for r in cst.RATIOS.keys() if r in mapping}


class Variations:
    """Computes Event-Related Desynchronization/Synchronization."""

    @staticmethod
    def calculate_variation(baseline_mean, current_value, baseline_std=None, is_std=cst.USE_STD_FOR_VARIATION, is_log=cst.IS_LOG):
        """
        Calculate variation for a single channel value.

        Args:
            baseline_mean: Mean/median value from baseline
            current_value: Current epoch value
            baseline_std: Standard deviation from baseline (optional)
            is_std: Whether to use standard deviation normalization

        Returns:
            float: Calculated variation value
        """

        if is_std and baseline_std is not None:
            variation = (current_value - baseline_mean) / baseline_std
        else:
            variation = ((current_value - baseline_mean) / baseline_mean) * 100

        return float(variation)


# ----


def _get_stats(data):
    # Filtro preventivo per eliminare None e NaN prima del calcolo
    clean_data = [x for x in data if x is not None and not np.isnan(x)]

    # Se l'array è vuoto dopo il filtraggio, restituisce NaN di default
    if not clean_data:
        return {
            'mean': np.nan, 'median': np.nan,
            'std': np.nan, 'min': np.nan, 'max': np.nan
        }

    return {
        'mean': float(np.mean(clean_data)), 'median': float(np.median(clean_data)),
        'std': float(np.std(clean_data)), 'min': float(np.min(clean_data)), 'max': float(np.max(clean_data))
    }


def _interpolate_missing_epochs(data_list, data_type):
    """
    Interpola i valori mancanti nelle epoche scartate.

    Args:
        data_list: Lista di dict contenente i dati (bp/ratio/entropy)
        data_type: 'bandpower', 'ratios' o 'spectral_entropy'

    Returns:
        Lista completa con epoche interpolate
    """
    import pandas as pd

    if not data_list:
        return data_list

    # Estrai gli indici presenti
    indices = [e['epoch_idx'] for e in data_list]
    min_idx, max_idx = min(indices), max(indices)

    # Nessun gap
    if len(indices) == max_idx - min_idx + 1:
        return data_list

    # Crea dizionario per accesso rapido
    data_dict = {e['epoch_idx']: e for e in data_list}
    complete_data = []

    # Riempi tutti gli indici mancanti
    for current_idx in range(min_idx, max_idx + 1):
        if current_idx in data_dict:
            complete_data.append(data_dict[current_idx])
        else:
            # Crea entry vuota con NaN per epoca mancante
            if data_type == 'bandpower':
                # Usa le bande presenti nei dati reali
                bands_present = list(data_list[0]['bandpower']['T7'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'bandpower': {
                        'T7': {b: np.nan for b in bands_present},
                        'T8': {b: np.nan for b in bands_present}
                    }
                }
            elif data_type == 'ratios':
                # Usa i ratio presenti nei dati reali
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
                    'spectral_entropy': {'T7': np.nan, 'T8': np.nan}
                }

            complete_data.append(nan_entry)

    # Interpola i timestamp (metadati)
    timestamps = pd.Series([e['start_timestamp'] for e in complete_data]).interpolate(method='linear')
    timestamps_rel = pd.Series([e['start_timestamp_rel'] for e in complete_data]).interpolate(method='linear')
    tmin_vals = pd.Series([e['tmin'] for e in complete_data]).interpolate(method='linear')
    tmax_vals = pd.Series([e['tmax'] for e in complete_data]).interpolate(method='linear')

    for i, e in enumerate(complete_data):
        e['start_timestamp'] = round(float(timestamps.iloc[i]), 6)
        e['start_timestamp_rel'] = round(float(timestamps_rel.iloc[i]), 6)
        e['tmin'] = round(float(tmin_vals.iloc[i]), 2)
        e['tmax'] = round(float(tmax_vals.iloc[i]), 2)

    # Interpola i dati specifici
    if data_type == 'bandpower':
        bands_present = list(data_list[0]['bandpower']['T7'].keys())
        for ch in ['T7', 'T8']:
            for band in bands_present:
                vals = [e['bandpower'][ch][band] for e in complete_data]

                # Forza il dtype a float e rimuove il limite di interpolazione
                vals_series = pd.Series(vals, dtype=float)
                vals_interp = vals_series.interpolate(method='linear')

                # Sovrascrivi TUTTI i valori NaN
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['bandpower'][ch][band] = float(vals_interp.iloc[i]) if not pd.isna(
                            vals_interp.iloc[i]) else np.nan

    elif data_type == 'ratios':
        ratios_present = list(complete_data[0]['ratios'].keys())
        for r in ratios_present:
            for ch in ['T7', 'T8', 'avg']:
                if complete_data[0]['ratios'][r][ch] is None:
                    continue
                vals = [e['ratios'][r][ch] for e in complete_data]

                vals_series = pd.Series(vals, dtype=float)
                vals_interp = vals_series.interpolate(method='linear')

                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['ratios'][r][ch] = float(vals_interp.iloc[i]) if not pd.isna(
                            vals_interp.iloc[i]) else np.nan

    elif data_type == 'spectral_entropy':
        for ch in ['T7', 'T8']:
            vals = [e['spectral_entropy'][ch] for e in complete_data]

            vals_series = pd.Series(vals, dtype=float)
            vals_interp = vals_series.interpolate(method='linear')

            for i, e in enumerate(complete_data):
                if pd.isna(vals[i]):
                    e['spectral_entropy'][ch] = float(vals_interp.iloc[i]) if not pd.isna(
                        vals_interp.iloc[i]) else np.nan

    return complete_data


def calculate_task_data(epochs, info):
    """Returns task_bp, task_bp_stats, task_ratio, task_ratio_stats, task_entropy, task_entropy_stats."""
    bp, ratio, entropy = [], [], []

    events = epochs.events
    sfreq = epochs.info['sfreq']

    # region BP, Ratios and Entropy
    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq

        # Epoch metadata
        meta = {
            'epoch_idx': int(epochs.selection[i]),
            'start_timestamp': round(float(info['start_timestamp']) + event_time_sec, 6),
            'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 6),
            'tmin': round(event_time_sec - cst.EPOCH_SEC, 2),
            'tmax': round(event_time_sec, 2),
        }

        spec = PSD().calculate_welch_psd(epochs[i])
        data, freqs = spec.get_data(return_freqs=True)

        bp.append({**meta, 'bandpower': Bandpower().calculate_task_bp(data, freqs)})
        ratio.append({**meta, 'ratios': Indexes().calculate_task_ratios(data, freqs)})

        # Calculate Spectral Entropy for T7 and T8
        t7_idx = cst.CHANS_ENUM['T7']
        t8_idx = cst.CHANS_ENUM['T8']

        if data.ndim == 2:
            se_t7 = PSD.calculate_spectral_entropy(data[t7_idx, :])
            se_t8 = PSD.calculate_spectral_entropy(data[t8_idx, :])
        elif data.ndim == 3:
            se_t7 = PSD.calculate_spectral_entropy(data[:, t7_idx, :].mean(axis=0))
            se_t8 = PSD.calculate_spectral_entropy(data[:, t8_idx, :].mean(axis=0))

        entropy.append({**meta, 'spectral_entropy': {'T7': se_t7, 'T8': se_t8}})
    # endregion

    # Interpola epoche mancanti se richiesto
    if cst.INTERPOLATE_MISSING_EPOCHS:
        bp = _interpolate_missing_epochs(bp, 'bandpower')
        ratio = _interpolate_missing_epochs(ratio, 'ratios')
        entropy = _interpolate_missing_epochs(entropy, 'spectral_entropy')

    # BP Stats
    bp_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

    # Ratio Stats
    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
            if vals:
                ratio_stats[ch][r] = _get_stats(vals)
            else:
                ratio_stats[ch][r] = None

    # Entropy Stats
    entropy_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        vals = [e['spectral_entropy'][ch] for e in entropy]
        entropy_stats[ch] = _get_stats(vals)

    return bp, bp_stats, ratio, ratio_stats, entropy, entropy_stats


def calculate_task_variations_from_baseline(baseline_bp_stats,
                                            baseline_ratio_stats,
                                            baseline_entropy_stats,
                                            task_bp,
                                            task_ratio,
                                            task_entropy):
    task_variations = []

    # Iterate over all lists simultaneously
    for epoch_bp, epoch_ratio, epoch_entropy in zip(task_bp, task_ratio, task_entropy):
        # Initialize epoch metadata from bp epoch
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp'] = {'T7': {}, 'T8': {}}
        epoch_var['ratio'] = {'T7': {}, 'T8': {}, 'avg': {}}
        epoch_var['entropy'] = {'T7': None, 'T8': None}

        # Calculate BP variations
        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                current_val = epoch_bp['bandpower'][ch][band]
                baseline_val = baseline_bp_stats[ch][band]['median']
                baseline_std = baseline_bp_stats[ch][band]['std']

                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    baseline_mean=baseline_val,
                    current_value=current_val,
                    baseline_std=baseline_std,
                    is_std=cst.USE_STD_FOR_VARIATION,
                )

        # Calculate Ratio variations
        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                if not (r == 'aa' and (ch == 'T7' or ch == 'T8')):
                    current_val = epoch_ratio['ratios'][r][ch]
                    baseline_val = baseline_ratio_stats[ch][r]['mean']
                    baseline_std = baseline_ratio_stats[ch][r]['std']

                    epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                        baseline_mean=baseline_val,
                        current_value=current_val,
                        baseline_std=baseline_std,
                        is_std=cst.USE_STD_FOR_VARIATION,
                    )

        # Calculate Entropy variations
        for ch in ['T7', 'T8']:
            current_val = epoch_entropy['spectral_entropy'][ch]
            baseline_val = baseline_entropy_stats[ch]['median']
            baseline_std = baseline_entropy_stats[ch]['std']

            epoch_var['entropy'][ch] = Variations().calculate_variation(
                baseline_mean=baseline_val,
                current_value=current_val,
                baseline_std=baseline_std,
                is_std=cst.USE_STD_FOR_VARIATION,
            )

        task_variations.append(epoch_var)

    # Calculate stats for variations
    task_variations_stats = {
        'bp': {'T7': {}, 'T8': {}},
        'ratio': {'T7': {}, 'T8': {}, 'avg': {}},
        'entropy': {'T7': {}, 'T8': {}}
    }

    # BP Stats
    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            if band in task_variations[0]['bp'][ch]:
                vals = [e['bp'][ch][band] for e in task_variations]
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

    # Ratio Stats
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            if r in task_variations[0]['ratio'][ch]:
                vals = [e['ratio'][ch][r] for e in task_variations]
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)

    # Entropy Stats
    for ch in ['T7', 'T8']:
        vals = [e['entropy'][ch] for e in task_variations]
        task_variations_stats['entropy'][ch] = _get_stats(vals)

    return task_variations, task_variations_stats
