import numpy as np
from scipy.integrate import simpson
import CONSTANTS as cst


class PSD:
    def calculate_welch_psd(self, raw):
        """Compute Power Spectral Density using Welch method."""
        # print("\n---- Computing PSD with Welch's Method... ----")
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    def calculate_multitaper_psd(self, raw):
        """Compute Power Spectral Density using Multitaper method."""
        # print("\n---- Computing PSD with Multitaper Method... ----")
        return raw.compute_psd(method='multitaper', verbose=False, picks="eeg")


class Bandpower:
    """Computes absolute bandpower for specific frequency bands and channels."""

    def calculate_chan_bandpower(self, psd, freqs, band, channel):
        """Calculate absolute bandpower for a single channel using Simpson's rule."""
        idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            return simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            return simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)
        return None


    def calculate_bandpowers(self, psd, freqs, band):
        """Calculate bandpower for T7 and T8 channels."""
        t7_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
        t8_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')

        return t7_abs_power, t8_abs_power


    def calculate_task_bp(self, psd, freqs):
        """Returns power for all bands defined in BANDS constant."""
        res = {'T7': {}, 'T8': {}}
        for b_name in cst.BANDS.keys():
            t7, t8 = self.calculate_bandpowers(psd, freqs, cst.BANDS[b_name])
            res['T7'][b_name], res['T8'][b_name] = t7, t8
        return res


class Indexes:
    """Computes cognitive indexes from EEG power spectral density."""

    def _to_db(self, val):
        """Helper per conversione sicura in dB"""
        return 10 * np.log10(max(float(val), 1e-12)) if cst.DB_OUT else val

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
            'T7': self._to_db(btr_t7),
            'T8': self._to_db(btr_t8),
            'avg': self._to_db(btr_avg)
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
            'T7': self._to_db(tli_t7),
            'T8': self._to_db(tli_t8),
            'avg': self._to_db(tli_avg)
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
            'T7': self._to_db(ei_t7),
            'T8': self._to_db(ei_t8),
            'avg': self._to_db(ei_avg)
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
            'T7': self._to_db(bar_t7),
            'T8': self._to_db(bar_t8),
            'avg': self._to_db(bar_avg)
        }

    def calculate_alpha_asymmetry(self, psds, freqs):
        """Calculate Alpha Asymmetry (AA = log(AlphaT8) - log(AlphaT7))"""
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        aa = np.log(t7_alpha) - np.log(t8_alpha)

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

    def calculate_variation(self, baseline_bp, epoch_bp):

        baseline = np.array(baseline_bp)
        epoch = np.array(epoch_bp)

        if not cst.IS_LOG:
            values = ((epoch - baseline) / baseline) * 100
        else:
            values = 10 * np.log10(epoch / baseline)

        if cst.ZERO_NEGATIVE_VALUES:
            values = np.maximum(values, 0)

        return {
            'T7': float(values[0]),
            'T8': float(values[1]),
            'avg': float(np.mean(values))
        }


# ----


def calculate_task_data(epochs, info):
    """Returns task_bp, task_bp_stats, task_ratio, task_ratio_stats."""
    bp, ratio = [], []

    # region BP and Ratios
    for i, epoch in enumerate(epochs):
        # Epoch metadata
        meta = {
            'epoch_idx': i,
            'start_timestamp': info['start_timestamp'] + i * cst.STEP_SEC,
            'start_timestamp_rel': info['tmin'] + i * cst.STEP_SEC,
            'tmin': cst.STEP_SEC * i - cst.EPOCH_SEC,
            'tmax': cst.STEP_SEC * i,
        }

        spec = PSD().calculate_welch_psd(epochs[i])
        data, freqs = spec.get_data(return_freqs=True)

        bp.append({**meta, 'bandpower': Bandpower().calculate_task_bp(data, freqs)})
        ratio.append({**meta, 'ratios': Indexes().calculate_task_ratios(data, freqs)})
    # endregion

    # region Stats
    def get_stats(data):
        return {
            'mean': float(np.mean(data)), 'median': float(np.median(data)),
            'std': float(np.std(data)), 'min': float(np.min(data)), 'max': float(np.max(data))
        }

    # BP Stats
    bp_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = get_stats([e['bandpower'][ch][b] for e in bp])

    # Ratio Stats
    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
            if vals:
                ratio_stats[ch][r] = get_stats(vals)
            else:
                ratio_stats[ch][r] = None
    # endregion

    return bp, bp_stats, ratio, ratio_stats


def calculate_task_variations_from_baseline(baseline_stats, task_data, info):
    """Calculates percentage variations between baseline and task means."""
    task_variations = []

    for epoch in task_data:
        # Copy epoch metadata (index, timestamp) excluding 'bandpower'
        epoch_var = {k: v for k, v in epoch.items() if k != 'bandpower'}
        epoch_var['variations'] = {'T7': {}, 'T8': {}}

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                current_val = epoch['bandpower'][ch][band]
                baseline_val = baseline_stats[ch][band]['median']

                epoch_var['variations'][ch][band] = Variations().calculate_variation(
                    [baseline_val, baseline_val],
                    [current_val, current_val]
                )[ch]

        task_variations.append(epoch_var)

    def get_stats(data):
        return {
            'mean': float(np.mean(data)), 'median': float(np.median(data)),
            'std': float(np.std(data)), 'min': float(np.min(data)), 'max': float(np.max(data))
        }

    task_variations_stats = {'T7': {}, 'T8': {}}

    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            vals = [e['variations'][ch][band] for e in task_variations]
            task_variations_stats[ch][band] = get_stats(vals)

    return task_variations, task_variations_stats