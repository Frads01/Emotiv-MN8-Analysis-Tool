import numpy as np
from scipy.integrate import simpson


import CONSTANTS as cst


class PSD:
    def calculate_welch_psd(self, raw):
        """Compute Power Spectral Density using Welch method."""
        # print("\n---- Computing PSD with Welch's Method... ----")
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    def calculate_multitaper_psd(self, epochs):
        """Compute Power Spectral Density using Multitaper method."""
        # print("\n---- Computing PSD with Multitaper Method... ----")
        return epochs.compute_psd(method='multitaper', verbose=False, picks="eeg")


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
        """Calculate results for T7 and T8 channels."""
        t7_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
        t8_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')
        return t7_abs_power, t8_abs_power


class Indexes:
    """Computes cognitive indexes from EEG power spectral density."""

    def calculate_theta_beta_ratio(self, psds, freqs):
        """Calculate Theta/Beta Ratio (TBR) - associated with attention"""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        tbr_t7 = t7_theta / t7_beta
        tbr_t8 = t8_theta / t8_beta

        if cst.AVG_BY_CHAN:
            avg_theta = float(np.mean([t7_theta, t8_theta]))
            avg_beta = float(np.mean([t7_beta, t8_beta]))
            tbr_avg = avg_theta / avg_beta
        else:
            tbr_avg = (tbr_t7 + tbr_t8) / 2

        return {
            'T7': tbr_t7,
            'T8': tbr_t8,
            'avg': tbr_avg
        }

    def calculate_task_load_index(self, psds, freqs):
        """Calculate Task Load Index (TLI = Theta/Alpha) - associated with cognitive load"""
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
            # tli_avg = (t7_theta + t8_theta) / (t7_alpha + t8_alpha)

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

    def calculate_alpha_beta_ratio(self, psds, freqs):
        """Calculate Alpha/Beta Ratio (ABR = Alpha/BetaH) - associated with relaxation."""
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_betaH, t8_betaH = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        abr_t7 = t7_alpha / t7_betaH
        abr_t8 = t8_alpha / t8_betaH

        if cst.AVG_BY_CHAN:
            abr_avg = (abr_t7 + abr_t8) / 2
        else:
            betaH_avg = float(np.mean([t7_betaH, t8_betaH]))
            alpha_avg = float(np.mean([t7_alpha, t8_alpha]))
            abr_avg = alpha_avg / betaH_avg

        return {
            'T7': abr_t7,
            'T8': abr_t8,
            'avg': abr_avg
        }

    def calculate_alpha_asymmetry(self, psds, freqs):
        """Calculate Alpha Asymmetry (AA = log(AlphaT8) - log(AlphaT7)) - associated with emotional state."""
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        aa = np.log(t8_alpha) - np.log(t7_alpha)
        return aa


class ERDS:
    """Computes Event-Related Desynchronization/Synchronization"""

    def calculate_erds(self, baseline_bp, epoch_bp):

        baseline = np.array(baseline_bp)
        epoch = np.array(epoch_bp)

        if not cst.IS_LOG:
            erd_ers_values = ((epoch - baseline) / baseline) * 100
        else:
            erd_ers_values = 10 * np.log10(epoch / baseline)

        if cst.ZERO_NEGATIVE_VALUES:
            erd_ers_values = np.maximum(erd_ers_values, 0)

        return {
            'T7': float(erd_ers_values[0]),
            'T8': float(erd_ers_values[1]),
            'avg': float(np.mean(erd_ers_values))
        }