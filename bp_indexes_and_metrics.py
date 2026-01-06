"""
EEG Indexes Calculation Module

Computes bandpowers and ratios
(Theta-Beta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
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
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        return {
            'T7': t7_theta / t7_beta,
            'T8': t8_theta / t8_beta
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
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        return {
            'T7': t7_beta / (t7_alpha + t7_theta),
            'T8': t8_beta / (t8_alpha + t8_theta)
        }


class Metrics:
    def __init__(self):
        pass
    
    def calculate_bandpower_stats_on_epochs(self, epochs_bp_and_ratios):
        """Calculate mean, std dev and median of bandpowers across epochs."""
        bandpower_stats = {
            'T7': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0} for band in cst.BANDS.keys()},
            'T8': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0} for band in cst.BANDS.keys()},
        }

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                bandpowers = [epoch['bandpowers'][ch][band] for epoch in epochs_bp_and_ratios]
                bandpower_stats[ch][band]['mean'] = np.mean(bandpowers)
                bandpower_stats[ch][band]['std'] = np.std(bandpowers)
                bandpower_stats[ch][band]['median'] = np.median(bandpowers)

        return bandpower_stats
    
    def calculate_ratio_stats_on_epochs(self, epochs_bp_and_ratios):
        """Calculate mean, std dev and median of cognitive ratios across epochs."""
        ratio_stats = {
            'T7': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0}},
            'T8': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0}},
            'avg': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                    'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0},
                    'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0}},
        }

        for ch in ['T7', 'T8', 'avg']:
            for ratio in ['tbr', 'tli', 'ei']:
                ratios = [epoch['ratios'][ch][ratio] for epoch in epochs_bp_and_ratios]
                ratio_stats[ch][ratio]['mean'] = np.mean(ratios)
                ratio_stats[ch][ratio]['std'] = np.std(ratios)
                ratio_stats[ch][ratio]['median'] = np.median(ratios)

        return ratio_stats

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
    raw_tli = indexes.calculate_task_load_index(raw_psd, raw_freqs)
    raw_ei = indexes.calculate_engagement_index(raw_psd, raw_freqs)

    raw_ratios = {
        "T7": {"tbr": raw_tbr['T7'], "tli": raw_tli['T7'], "ei": raw_ei['T7']},
        "T8": {"tbr": raw_tbr['T8'], "tli": raw_tli['T8'], "ei": raw_ei['T8']},
    }

    return raw_bandpowers, raw_ratios


def calculate_epoch_bp_and_ratios(epochs):
    epochs_bp_and_ratios_list = []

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
            'T7': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
            'T8': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
            'avg': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0}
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
        tlis = indexes.calculate_task_load_index(single_epoch_psd, single_epoch_freqs)
        eis = indexes.calculate_engagement_index(single_epoch_psd, single_epoch_freqs)

        # Store per-channel ratios
        for ch in ['T7', 'T8']:
            epoch_ratios[ch]['tbr'] = tbrs[ch]
            epoch_ratios[ch]['tli'] = tlis[ch]
            epoch_ratios[ch]['ei'] = eis[ch]

        # Calculate channel average
        epoch_ratios['avg']['tbr'] = (tbrs['T7'] + tbrs['T8']) / 2.0
        epoch_ratios['avg']['tli'] = (tlis['T7'] + tlis['T8']) / 2.0
        epoch_ratios['avg']['ei'] = (eis['T7'] + eis['T8']) / 2.0

        epochs_bp_and_ratios_list.append({
            **epoch_info,
            'bandpowers': epoch_bandpowers,
            'ratios': epoch_ratios
        })

    return epochs_bp_and_ratios_list


def calculate_baseline_bp_and_ratios(baseline_struct, from_mean=False):
    info = baseline_struct['info']
    raw = baseline_struct['raw']
    epochs = baseline_struct['epochs']
    
    if not from_mean:
        raw_spect = calculate_welch_spectrum(raw)
        raw_bandpowers, raw_ratios = calculate_raw_bp_and_ratios(raw_spect)
        save_res_to_json(info, raw_bandpowers=raw_bandpowers, raw_ratios=raw_ratios)
        return raw_bandpowers, raw_ratios
    else:
        epochs_bp_and_ratios = calculate_epoch_bp_and_ratios(epochs)
        save_res_to_json(info, epoch_bp_and_ratios=epochs_bp_and_ratios)
        return epochs_bp_and_ratios


def save_res_to_json(seg_infos, raw_bandpowers=None, raw_ratios=None, epoch_bp_and_ratios=None):
    """Export computed bandpowers, ratios and epoch statistics to JSON files."""
    output_dir = os.path.join(os.getcwd(), 'RESULTS')
    os.makedirs(output_dir, exist_ok=True)
    
    seg_id = seg_infos.get('marker_id', 'segment')
    if seg_id == 1:
        seg_id = 'baseline_open'
    elif seg_id == 2:
        seg_id = 'baseline_closed'
    else:
        seg_id = f'marker{seg_id}'

    # Segments infos
    with open(os.path.join(output_dir, f'{seg_id}_infos.json'), 'w') as f:
        json.dump(seg_infos, f, indent=4)

    if raw_bandpowers is not None and raw_ratios is not None:
        # Raw data (bandpowers + ratios)
        raw_data = {
            'bandpowers': raw_bandpowers,
            'ratios': raw_ratios
        }

        with open(os.path.join(output_dir, f'{seg_id}_raw.json'), 'w') as f:
            json.dump(raw_data, f, indent=4)

    if epoch_bp_and_ratios is not None:
        # Epoch data
        with open(os.path.join(output_dir, f'{seg_id}_epochs.json'), 'w') as f:
            json.dump(epoch_bp_and_ratios, f, indent=4)


if __name__ == "__main__":
    pass
