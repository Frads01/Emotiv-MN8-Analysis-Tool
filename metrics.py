"""
EEG Metrics Calculation Module

Computes bandpowers and cognitive ratios (TBR, BAR, TLI, EI) from EEG data.
References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://emotiv.gitbook.io/emotivpro-v3
"""

import json
import os

import numpy as np
from scipy.integrate import simpson

import constants as cst
from preprocessing import load_file, process


class Bandpower:
    """Computes absolute bandpower for specific frequency bands and channels."""

    def calculate_chan_bandpower(self, psd, freqs, band, channel):
        """Calculate absolute bandpower for a single channel using Simpson's rule."""
        idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
        chan_idx = cst.CHANS_ENUM[channel]
        freq_res = freqs[1] - freqs[0]

        if psd.ndim == 2:
            absolute_power = simpson(psd[chan_idx, idx], dx=freq_res)
        elif psd.ndim == 3:
            absolute_power = simpson(psd[:, chan_idx, idx].mean(axis=0), dx=freq_res)

        return absolute_power

    def calculate_bandpowers(self, psd, freqs, band):
        """Calculate bandpowers for T7 and T8 channels."""
        t7_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
        t8_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')
        return t7_abs_power, t8_abs_power


class Metrics:
    """Computes cognitive metrics from EEG power spectral density."""

    def calculate_theta_beta_ratio(self, psds, freqs):
        """Calculate Theta/Beta Ratio (TBR) - associated with attention/ADHD."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        return {
            'T7': t7_theta / t7_beta,
            'T8': t8_theta / t8_beta
        }

    def calculate_beta_alpha_ratio(self, psds, freqs):
        """Calculate Beta/Alpha Ratio (BAR) - associated with arousal."""
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        return {
            'T7': t7_beta / t7_alpha,
            'T8': t8_beta / t8_alpha
        }

    def calculate_task_load_index(self, psds, freqs):
        """Calculate Task Load Index (TLI = Theta/Alpha) - associated with cognitive load."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        return {
            'T7': t7_theta / t7_alpha,
            'T8': t8_theta / t8_alpha
        }

    def calculate_engagement_index(self, psds, freqs):
        """Calculate Engagement Index (EI = Beta/(Alpha+Theta)) - associated with focus."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        return {
            'T7': t7_beta / (t7_alpha + t7_theta),
            'T8': t8_beta / (t8_alpha + t8_theta)
        }


metrics = Metrics()


def calculate_welch_spectrum(raw):
    """Compute Power Spectral Density using Welch's method."""
    print("\n---- Computing PSD with Welch... ----")
    return raw.compute_psd(method='welch', verbose=True, picks="eeg")


def calculate_multitaper_spectrum(epochs):
    """Compute Power Spectral Density using Multitaper method."""
    print("\n---- Computing PSD with Multitaper... ----")
    return epochs.compute_psd(method='multitaper', verbose=True, picks="eeg")


def calculate_overall_ratios(raw_spect, epoch_spect):
    """Calculate cognitive ratios for both raw and epoched data."""
    raw_psd, raw_freqs = raw_spect.get_data(return_freqs=True)
    epochs_psd, epochs_freqs = epoch_spect.get_data(return_freqs=True)

    raw_tbr = metrics.calculate_theta_beta_ratio(raw_psd, raw_freqs)
    raw_bar = metrics.calculate_beta_alpha_ratio(raw_psd, raw_freqs)
    raw_tli = metrics.calculate_task_load_index(raw_psd, raw_freqs)
    raw_ei = metrics.calculate_engagement_index(raw_psd, raw_freqs)

    raw_ratios = {
        "T7": {"tbr": raw_tbr['T7'], "bar": raw_bar['T7'], "tli": raw_tli['T7'], "ei": raw_ei['T7']},
        "T8": {"tbr": raw_tbr['T8'], "bar": raw_bar['T8'], "tli": raw_tli['T8'], "ei": raw_ei['T8']},
    }

    epochs_tbr = metrics.calculate_theta_beta_ratio(epochs_psd, epochs_freqs)
    epochs_bar = metrics.calculate_beta_alpha_ratio(epochs_psd, epochs_freqs)
    epochs_tli = metrics.calculate_task_load_index(epochs_psd, epochs_freqs)
    epochs_ei = metrics.calculate_engagement_index(epochs_psd, epochs_freqs)

    epochs_ratios = {
        "T7": {"tbr": epochs_tbr['T7'], "bar": epochs_bar['T7'], "tli": epochs_tli['T7'], "ei": epochs_ei['T7']},
        "T8": {"tbr": epochs_tbr['T8'], "bar": epochs_bar['T8'], "tli": epochs_tli['T8'], "ei": epochs_ei['T8']},
    }

    return raw_ratios, epochs_ratios


def calculate_epoch_stats(epochs):
    """
    Calculate bandpowers and ratios for each epoch.
    
    Scaling formula (from EmotivPro V3 documentation):
        AVERAGE = (MAX + MIN) / 2.0
        RANGE = MAX - MIN
        scaled = 1.0 / (1 + exp(-5.0 * (raw - AVERAGE) / RANGE))
    """
    epochs_stats_list = []
    channels = ['T7', 'T8', 'avg']
    ratio_keys = ['tbr', 'bar', 'tli', 'ei']

    # Track global min/max per channel and ratio type for scaling
    global_min = {ch: {r: float('inf') for r in ratio_keys} for ch in channels}
    global_max = {ch: {r: float('-inf') for r in ratio_keys} for ch in channels}

    for i, epoch in enumerate(epochs):
        print(f"Processing epoch {i}, shape: {epoch.shape}...")

        single_epoch_stats = {
            'epoch_idx': i,
            'start_timestamp': cst.STEP_SEC * i,
            'end_timestamp': cst.STEP_SEC * i + cst.EPOCH_SEC,
            'bandpowers': {
                'T7': {band: 0.0 for band in cst.BANDS.keys()},
                'T8': {band: 0.0 for band in cst.BANDS.keys()},
            },
            'ratios': {
                'T7': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
                'T8': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
                'avg': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0}
            },
            'ratios_scaled': {
                'T7': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
                'T8': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
                'avg': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0}
            }
        }

        single_epoch = epochs[i]
        spectrum = calculate_welch_spectrum(single_epoch)
        single_epoch_psd, single_epoch_freqs = spectrum.get_data(return_freqs=True)

        # Calculate bandpowers for all frequency bands
        for band in cst.BANDS.keys():
            t7_bp, t8_bp = Bandpower().calculate_bandpowers(
                single_epoch_psd, single_epoch_freqs, cst.BANDS[band]
            )
            single_epoch_stats['bandpowers']['T7'][band] = t7_bp
            single_epoch_stats['bandpowers']['T8'][band] = t8_bp

        # Calculate cognitive ratios
        tbrs = metrics.calculate_theta_beta_ratio(single_epoch_psd, single_epoch_freqs)
        bars = metrics.calculate_beta_alpha_ratio(single_epoch_psd, single_epoch_freqs)
        tlis = metrics.calculate_task_load_index(single_epoch_psd, single_epoch_freqs)
        eis = metrics.calculate_engagement_index(single_epoch_psd, single_epoch_freqs)

        # Store per-channel ratios
        for ch in ['T7', 'T8']:
            single_epoch_stats['ratios'][ch]['tbr'] = tbrs[ch]
            single_epoch_stats['ratios'][ch]['bar'] = bars[ch]
            single_epoch_stats['ratios'][ch]['tli'] = tlis[ch]
            single_epoch_stats['ratios'][ch]['ei'] = eis[ch]

        # Calculate channel average
        single_epoch_stats['ratios']['avg']['tbr'] = (tbrs['T7'] + tbrs['T8']) / 2.0
        single_epoch_stats['ratios']['avg']['bar'] = (bars['T7'] + bars['T8']) / 2.0
        single_epoch_stats['ratios']['avg']['tli'] = (tlis['T7'] + tlis['T8']) / 2.0
        single_epoch_stats['ratios']['avg']['ei'] = (eis['T7'] + eis['T8']) / 2.0

        # Update global min/max for normalization
        for ch in channels:
            for r in ratio_keys:
                val = single_epoch_stats['ratios'][ch][r]
                global_min[ch][r] = min(global_min[ch][r], val)
                global_max[ch][r] = max(global_max[ch][r], val)

        epochs_stats_list.append(single_epoch_stats)

    # Apply EmotivPro V3 scaling normalization
    for epoch_stats in epochs_stats_list:
        for ch in channels:
            for r in ratio_keys:
                original_val = epoch_stats['ratios'][ch][r]
                min_val = global_min[ch][r]
                max_val = global_max[ch][r]
                
                # (SIMPLE 0-1 SCALING)
                # if max_val - min_val > 0:
                #     epoch_stats['ratios_scaled'][ch][r] = (original_val - min_val) / (max_val - min_val)
 
                # (EMOTIVPRO V3 FORMULA)
                avg = (max_val + min_val) / 2.0
                range_val = max_val - min_val
                scaled = 1.0 / (1 + np.exp(-5.0 * (original_val - avg) / range_val))
                epoch_stats['ratios_scaled'][ch][r] = scaled

    return epochs_stats_list


def save_res_to_json(overall_ratios, epoch_stats):
    """Export computed ratios and epoch statistics to JSON files."""
    output_dir = os.path.join(os.getcwd(), 'RESULTS')
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, 'overall_ratios.json'), 'w') as f:
        json.dump(overall_ratios, f, indent=4)
    with open(os.path.join(output_dir, 'epoch_stats.json'), 'w') as f:
        json.dump(epoch_stats, f, indent=4)


def main():
    """Main entry point: load, process, compute metrics, and export results."""
    raw_dirty = load_file(cst.STROOP_PATH)
    epochs_cleaned, raw_cleaned = process(raw_dirty)

    raw_spect = calculate_welch_spectrum(raw_cleaned)
    epoch_spect = calculate_multitaper_spectrum(epochs_cleaned)

    overall_ratios = calculate_overall_ratios(raw_spect, epoch_spect)
    epoch_stats = calculate_epoch_stats(epochs_cleaned)

    save_res_to_json(overall_ratios, epoch_stats)


if __name__ == "__main__":
    main()