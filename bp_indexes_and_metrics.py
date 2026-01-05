"""
EEG Indexes Calculation Module

Computes bandpowers and ratios
(Theta-Beta, Beta-Alpha, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://emotiv.gitbook.io/emotivpro-v3
"""

import json
import os

import mne
import numpy as np
from mne.io import RawArray
from scipy.integrate import simpson

import constants as cst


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
        """Calculate bandpowers for T7 and T8 channels."""
        t7_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
        t8_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')
        return t7_abs_power, t8_abs_power


class Indexes:
    """Computes cognitive indexes from EEG power spectral density."""

    def calculate_theta_beta_ratio(self, psds, freqs):
        """Calculate Theta/Beta Ratio (TBR) - associated with attention"""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        return {
            'T7': t7_theta / t7_beta,
            'T8': t8_theta / t8_beta
        }

    def calculate_beta_alpha_ratio(self, psds, freqs):
        """Calculate Beta/Alpha Ratio (BAR) - associated with arousal"""
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['betaH'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        return {
            'T7': t7_beta / t7_alpha,
            'T8': t8_beta / t8_alpha
        }

    def calculate_task_load_index(self, psds, freqs):
        """Calculate Task Load Index (TLI = Theta/Alpha) - associated with cognitive load"""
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


class Metrics:
    def __init__(self):
        self.indexes = {

        }


indexes = Indexes()
metrics = Metrics()


# ---------------------------------------------------------------------------


# region Spectrum
def calculate_welch_spectrum(raw):
    """Compute Power Spectral Density using Welch method."""
    print("\n---- Computing PSD with Welch's Method... ----")
    return raw.compute_psd(method='welch', verbose=True, picks="eeg")


def calculate_multitaper_spectrum(epochs):
    """Compute Power Spectral Density using Multitaper method."""
    print("\n---- Computing PSD with Multitaper Method... ----")
    return epochs.compute_psd(method='multitaper', verbose=True, picks="eeg")
# endregion

def calculate_raw_bp_and_ratios(raw_spect):
    """Calculate bandpowers and cognitive ratios for raw data."""
    raw_psd, raw_freqs = raw_spect.get_data(return_freqs=True)

    # Calculate bandpowers for all frequency bands
    raw_bandpowers = {'T7': {}, 'T8': {}}
    for band in cst.BANDS.keys():
        t7_bp, t8_bp = Bandpower().calculate_bandpowers(raw_psd, raw_freqs, cst.BANDS[band])
        raw_bandpowers['T7'][band] = t7_bp
        raw_bandpowers['T8'][band] = t8_bp

    # Calculate ratios
    raw_tbr = indexes.calculate_theta_beta_ratio(raw_psd, raw_freqs)
    raw_bar = indexes.calculate_beta_alpha_ratio(raw_psd, raw_freqs)
    raw_tli = indexes.calculate_task_load_index(raw_psd, raw_freqs)
    raw_ei = indexes.calculate_engagement_index(raw_psd, raw_freqs)

    raw_ratios = {
        "T7": {"tbr": raw_tbr['T7'], "bar": raw_bar['T7'], "tli": raw_tli['T7'], "ei": raw_ei['T7']},
        "T8": {"tbr": raw_tbr['T8'], "bar": raw_bar['T8'], "tli": raw_tli['T8'], "ei": raw_ei['T8']},
    }

    return raw_bandpowers, raw_ratios


def calculate_epoch_bp_and_ratios(epochs):
    epochs_bp_and_ratios_list = []
    channels = ['T7', 'T8', 'avg']
    ratio_keys = ['tbr', 'bar', 'tli', 'ei']

    # Track global min/max per channel and ratio type for scaling
    global_min = {ch: {r: float('inf') for r in ratio_keys} for ch in channels}
    global_max = {ch: {r: float('-inf') for r in ratio_keys} for ch in channels}

    for i, epoch in enumerate(epochs):
        print(f"Processing epoch {i}, shape: {epoch.shape}...")
        
        epoch_info = {
            'epoch_idx': i,
            'start_timestamp': cst.STEP_SEC * i,
            'end_timestamp': cst.STEP_SEC * i + cst.EPOCH_SEC,
        }
        
        epoch_bandpowers = {
            'T7': {band: 0.0 for band in cst.BANDS.keys()},
            'T8': {band: 0.0 for band in cst.BANDS.keys()},
        }
        
        epoch_ratios = {
            'T7': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
            'T8': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
            'avg': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0}
        }
   
        epoch_ratios_norm = {
            'T7': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
            'T8': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0},
            'avg': {'tbr': 0.0, 'bar': 0.0, 'tli': 0.0, 'ei': 0.0}
        }

        single_epoch = epochs[i]
        spectrum = calculate_welch_spectrum(single_epoch)
        single_epoch_psd, single_epoch_freqs = spectrum.get_data(return_freqs=True)

        # Calculate bandpowers for all frequency bands
        for band in cst.BANDS.keys():
            t7_bp, t8_bp = Bandpower().calculate_bandpowers(
                single_epoch_psd, single_epoch_freqs, cst.BANDS[band]
            )
            epoch_bandpowers['T7'][band] = t7_bp
            epoch_bandpowers['T8'][band] = t8_bp

        # Calculate cognitive ratios
        tbrs = indexes.calculate_theta_beta_ratio(single_epoch_psd, single_epoch_freqs)
        bars = indexes.calculate_beta_alpha_ratio(single_epoch_psd, single_epoch_freqs)
        tlis = indexes.calculate_task_load_index(single_epoch_psd, single_epoch_freqs)
        eis = indexes.calculate_engagement_index(single_epoch_psd, single_epoch_freqs)

        # Store per-channel ratios
        for ch in ['T7', 'T8']:
            epoch_ratios[ch]['tbr'] = tbrs[ch]
            epoch_ratios[ch]['bar'] = bars[ch]
            epoch_ratios[ch]['tli'] = tlis[ch]
            epoch_ratios[ch]['ei'] = eis[ch]

        # Calculate channel average
        epoch_ratios['avg']['tbr'] = (tbrs['T7'] + tbrs['T8']) / 2.0
        epoch_ratios['avg']['bar'] = (bars['T7'] + bars['T8']) / 2.0
        epoch_ratios['avg']['tli'] = (tlis['T7'] + tlis['T8']) / 2.0
        epoch_ratios['avg']['ei'] = (eis['T7'] + eis['T8']) / 2.0

        # Update global min/max for normalization
        for ch in channels:
            for r in ratio_keys:
                val = epoch_ratios[ch][r]
                global_min[ch][r] = min(global_min[ch][r], val)
                global_max[ch][r] = max(global_max[ch][r], val)

        epochs_bp_and_ratios_list.append({
            **epoch_info,
            'bandpowers': epoch_bandpowers,
            'ratios': epoch_ratios,
            'ratios_scaled': epoch_ratios_norm
        })

    normalization(channels,
                  epochs_bp_and_ratios_list,
                  global_max, global_min,
                  ratio_keys)

    return epochs_bp_and_ratios_list


def normalization(channels, epochs_stats_list, global_max, global_min, ratio_keys):
    # Apply EmotivPro V3 scaling normalization
    for epoch_stats in epochs_stats_list:
        for ch in channels:
            for r in ratio_keys:
                original_val = epoch_stats['ratios'][ch][r]
                min_val = global_min[ch][r]
                max_val = global_max[ch][r]

                # (SIMPLE 0-1 SCALING)
                # if max_val - min_val > 0:
                #     epoch_bp_and_ratios['ratios_scaled'][ch][r] = (original_val - min_val) / (max_val - min_val)

                # (EMOTIVPRO V3 FORMULA)
                """
                Scaling formula (from EmotivPro V3 documentation):
                    AVERAGE = (MAX + MIN) / 2.0
                    RANGE = MAX - MIN
                    scaled = 1.0 / (1 + exp(-5.0 * (raw - AVERAGE) / RANGE))
                """
                avg = (max_val + min_val) / 2.0
                range_val = max_val - min_val
                scaled = 1.0 / (1 + np.exp(-5.0 * (original_val - avg) / range_val))
                epoch_stats['ratios_scaled'][ch][r] = scaled


def calculate_baseline_bp_and_ratios(baseline_struct, from_mean=False):
    info = baseline_struct['info']
    raw = baseline_struct['raw']
    epochs = baseline_struct['epochs']

    seg_id = info.get('marker_id', 'baseline')
    if seg_id == 1:
        seg_id = '_baseline_open'
    elif seg_id == 2:
        seg_id = '_baseline_closed'

    if not from_mean:
        raw_spect = calculate_welch_spectrum(raw)
        raw_bandpowers, raw_ratios = calculate_raw_bp_and_ratios(raw_spect)
        save_res_to_json(seg_id, info, raw_bandpowers=raw_bandpowers, raw_ratios=raw_ratios)
        return raw_bandpowers, raw_ratios
    else:
        epochs_bp_and_ratios = calculate_epoch_bp_and_ratios(epochs)
        save_res_to_json(seg_id, info, epoch_bp_and_ratios=epochs_bp_and_ratios)
        return epochs_bp_and_ratios


def save_res_to_json(seg_id, seg_infos, raw_bandpowers=None, raw_ratios=None, epoch_bp_and_ratios=None):
    """Export computed bandpowers, ratios and epoch statistics to JSON files."""
    output_dir = os.path.join(os.getcwd(), 'RESULTS')
    os.makedirs(output_dir, exist_ok=True)

    # Segments infos
    with open(os.path.join(output_dir, f'marker{seg_id}_infos.json'), 'w') as f:
        json.dump(seg_infos, f, indent=4)

    if raw_bandpowers is not None and raw_ratios is not None:
        # Raw data (bandpowers + ratios)
        raw_data = {
            'bandpowers': raw_bandpowers,
            'ratios': raw_ratios
        }

        with open(os.path.join(output_dir, f'marker{seg_id}_raw.json'), 'w') as f:
            json.dump(raw_data, f, indent=4)

    if epoch_bp_and_ratios is not None:
        # Epoch data
        with open(os.path.join(output_dir, f'marker{seg_id}_epochs.json'), 'w') as f:
            json.dump(epoch_bp_and_ratios, f, indent=4)


if __name__ == "__main__":
    pass