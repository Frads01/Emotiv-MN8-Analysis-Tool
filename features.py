import numpy as np
from scipy.integrate import simpson
import mne_features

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


class Bandpower:
    """Computes absolute and relative bandpower for specific frequency bands and channels."""

    @staticmethod
    def calculate_chan_bandpower(psd, freqs, band, channel, relative=cst.USE_RELATIVE_POWER, total_power=cst.TOTAL_POWER_RANGE):
        """Calculate absolute or relative bandpower for a single channel using Simpson's rule.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            band: Tuple (fmin, fmax) defining the frequency band
            channel: Channel name ('T7' or 'T8')
            relative: If True, returns relative power (percentage of total power)
            total_power: Pre-calculated total power (used when relative=True)

        Returns:
            Absolute or relative bandpower for the specified channel and band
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

        if relative:
            if total_power is None:
                raise ValueError("total_power must be provided when calculating relative power")
            return (abs_power / total_power) * 100

        return abs_power

    @staticmethod
    def calculate_total_power(psd, freqs, channel, freq_range=(0.5, 40)):
        """Calculate total power across a frequency range for normalization.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            channel: Channel name ('T7' or 'T8')
            freq_range: Tuple (fmin, fmax) for total power calculation (default: 0.5-40 Hz)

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
            relative: If True, returns relative power (percentage of total power)

        Returns:
            Tuple (t7_power, t8_power) - absolute or relative power for both channels
        """
        if relative:
            # Calculate total power for each channel
            t7_total = self.calculate_total_power(psd, freqs, 'T7')
            t8_total = self.calculate_total_power(psd, freqs, 'T8')

            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7', relative=True, total_power=t7_total)
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8', relative=True, total_power=t8_total)
        else:
            t7_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
            t8_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')

        return t7_power, t8_power

    def calculate_task_bp(self, psd, freqs, relative=cst.USE_RELATIVE_POWER):
        """Returns power for all bands defined in BANDS constant.

        Args:
            psd: Power spectral density array
            freqs: Frequency array
            relative: If True, returns relative power (percentage of total power)

        Returns:
            Dictionary with power values for T7 and T8 channels across all bands
        """
        res = {'T7': {}, 'T8': {}}
        for b_name in cst.BANDS.keys():
            t7, t8 = self.calculate_bandpowers(psd, freqs, cst.BANDS[b_name], relative=relative)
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

        if cst.AVG_BY_CHAN:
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

        if cst.AVG_BY_CHAN:
            tli_avg = (tli_t7 + tli_t8) / 2
        else:
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            tli_avg = theta_avg / alpha_avg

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

        if cst.AVG_BY_CHAN:
            ei_avg = (ei_t7 + ei_t8) / 2
        else:
            beta_avg = float(np.mean([t7_beta, t8_beta]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            theta_avg = float(np.mean([t7_theta, t8_theta]))
            ei_avg = beta_avg / (alpha_avg + theta_avg)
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

        if cst.AVG_BY_CHAN:
            bar_avg = (bar_t7 + bar_t8) / 2
        else:
            betaH_avg = float(np.mean([t7_betaH, t8_betaH]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            bar_avg = betaH_avg / alpha_avg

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

    def calculate_variation(self, baseline_m_bp, epoch_bp, baseline_s_bp=None, is_std=False):
        baseline_m = np.array(baseline_m_bp)
        baseline_s = np.array(baseline_s_bp) if baseline_s_bp else None
        epoch = np.array(epoch_bp)

        if baseline_s is not None and is_std:
            values = (epoch - baseline_m) / baseline_s
        else:
            values = ((epoch - baseline_m) / baseline_m) * 100

        return {
            'T7': float(values[0]),
            'T8': float(values[1]),
            'avg': float(np.mean(values))
        }


# ----


def _get_stats(data):
    return {
        'mean': float(np.mean(data)), 'median': float(np.median(data)),
        'std': float(np.std(data)), 'min': float(np.min(data)), 'max': float(np.max(data))
    }


def calculate_task_data(epochs, info):
    """Returns task_bp, task_bp_stats, task_ratio, task_ratio_stats."""
    bp, ratio = [], []

    events = epochs.events
    sfreq = epochs.info['sfreq']

    # region BP and Ratios
    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq

        # Epoch metadata
        meta = {
            'epoch_idx': int(epochs.selection[i]),
            'start_timestamp': info['start_timestamp'] + event_time_sec,
            'start_timestamp_rel': info['tmin'] + event_time_sec,
            'tmin': event_time_sec - cst.EPOCH_SEC,
            'tmax': event_time_sec,
        }

        spec = PSD().calculate_welch_psd(epochs[i])
        data, freqs = spec.get_data(return_freqs=True)

        bp.append({**meta, 'bandpower': Bandpower().calculate_task_bp(data, freqs, relative=cst.USE_RELATIVE_POWER)})
        ratio.append({**meta, 'ratios': Indexes().calculate_task_ratios(data, freqs)})
    # endregion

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

    return bp, bp_stats, ratio, ratio_stats


def calculate_task_variations_from_baseline(baseline_bp_stats, baseline_ratio_stats, task_bp, task_ratio):
    task_variations = []

    # Iterate over both lists simultaneously
    for epoch_bp, epoch_ratio in zip(task_bp, task_ratio):
        # Initialize epoch metadata from bp epoch
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp'] = {'T7': {}, 'T8': {}}
        epoch_var['ratio'] = {'T7': {}, 'T8': {}, 'avg': {}}

        # Calculate BP variations
        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                current_val = epoch_bp['bandpower'][ch][band]
                baseline_val = baseline_bp_stats[ch][band]['median']
                baseline_std = baseline_bp_stats[ch][band]['std']

                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    [baseline_val, baseline_val],
                    [current_val, current_val],
                )[ch]

        # Calculate Ratio variations
        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                if not (r == 'aa' and (ch == 'T7' or ch == 'T8')):
                    current_val = epoch_ratio['ratios'][r][ch]
                    baseline_val = baseline_ratio_stats[ch][r]['mean']
                    baseline_std = baseline_ratio_stats[ch][r]['std']

                    epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                        [baseline_val, baseline_val],
                        [current_val, current_val],
                    )[ch]

        task_variations.append(epoch_var)

    task_variations_stats = {
        'bp': {'T7': {}, 'T8': {}},
        'ratio': {'T7': {}, 'T8': {}, 'avg': {}}
    }

    # BP Stats
    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            # Safety check: ensure band exists
            if band in task_variations[0]['bp'][ch]:
                vals = [e['bp'][ch][band] for e in task_variations]
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

    # Ratio Stats
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            # Check if the ratio 'r' exists for channel 'ch' in the first epoch
            # This prevents looking for Alpha Asymmetry in T7/T8 if it's only in 'avg'
            if r in task_variations[0]['ratio'][ch]:
                vals = [e['ratio'][ch][r] for e in task_variations]
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)

    return task_variations, task_variations_stats
