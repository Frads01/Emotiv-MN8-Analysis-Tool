"""
EEG Indexes Calculation Module

Computes bandpowers and ratios
(Theta-Beta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
"""

import json
import csv
import os
import copy

import mne
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mne.io import RawArray
from scipy.integrate import simpson
from scipy.signal import medfilt, savgol_filter

import constants as cst
from processing import epoch_data


# -CLASSES-------------------------------------------------------------------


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
        avg_theta = (t7_theta + t8_theta)/2.0
        avg_beta = (t7_beta + t8_beta)/2.0
        return {
            'T7': t7_theta / t7_beta,
            'T8': t8_theta / t8_beta,
            'avg': avg_theta / avg_beta
        }

    def calculate_task_load_index(self, psds, freqs):
        """Calculate Task Load Index (TLI = Theta/Alpha) - associated with cognitive load"""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        avg_theta = (t7_theta + t8_theta)/2.0
        avg_alpha = (t7_alpha + t8_alpha)/2.0
        return {
            'T7': t7_theta / t7_alpha,
            'T8': t8_theta / t8_alpha,
            'avg': avg_theta / avg_alpha
        }

    def calculate_engagement_index(self, psds, freqs):
        """Calculate Engagement Index (EI = Beta/(Alpha+Theta)) - associated with focus."""
        t7_theta, t8_theta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['theta'])
        t7_alpha, t8_alpha = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['alpha'])
        t7_beta, t8_beta = Bandpower().calculate_bandpowers(psds, freqs, cst.BANDS['beta'])
        avg_theta = (t7_theta + t8_theta)/2.0
        avg_alpha = (t7_alpha + t8_alpha)/2.0
        avg_beta = (t7_beta + t8_beta)/2.0
        return {
            'T7': t7_beta / (t7_alpha + t7_theta),
            'T8': t8_beta / (t8_alpha + t8_theta),
            'avg': avg_beta / (avg_alpha + avg_theta)
        }


class Metrics:
    def __init__(self):
        pass

    def calculate_bandpower_stats_on_epochs(self, epochs_bp_and_ratios):
        """Calculate mean, std dev, median, min and max of bandpowers across epochs."""
        bandpower_stats = {
            'T7': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()},
            'T8': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()},
            'avg': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()}
        }

        for ch in ['T7', 'T8', 'avg']:
            for band in cst.BANDS.keys():
                bandpowers = [epoch['bandpowers'][ch][band] for epoch in epochs_bp_and_ratios]
                bandpower_stats[ch][band]['mean'] = np.mean(bandpowers)
                bandpower_stats[ch][band]['std'] = np.std(bandpowers)
                bandpower_stats[ch][band]['median'] = np.median(bandpowers)
                bandpower_stats[ch][band]['min'] = np.min(bandpowers)
                bandpower_stats[ch][band]['max'] = np.max(bandpowers)

        return bandpower_stats

    def calculate_ratio_stats_on_epochs(self, epochs_bp_and_ratios):
        """Calculate mean, std dev, median, min and max of cognitive ratios across epochs."""
        ratio_stats = {
            'T7': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
            'T8': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
            'avg': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                    'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                    'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
        }

        for ch in ['T7', 'T8', 'avg']:
            for ratio in ['tbr', 'tli', 'ei']:
                ratios = [epoch['ratios'][ch][ratio] for epoch in epochs_bp_and_ratios]
                ratio_stats[ch][ratio]['mean'] = np.mean(ratios)
                ratio_stats[ch][ratio]['std'] = np.std(ratios)
                ratio_stats[ch][ratio]['median'] = np.median(ratios)
                ratio_stats[ch][ratio]['min'] = np.min(ratios)
                ratio_stats[ch][ratio]['max'] = np.max(ratios)

        return ratio_stats

    def calculate_variation_from_baseline(self, baseline_open_stats, epochs_bp_and_ratios):
        variations = []

        bp_means = {
            'T7_theta': baseline_open_stats['bandpower']['T7']['theta']['mean'],    #t7
            'T7_alpha': baseline_open_stats['bandpower']['T7']['alpha']['mean'],
            'T7_beta': baseline_open_stats['bandpower']['T7']['beta']['mean'],
            'T7_gamma': baseline_open_stats['bandpower']['T7']['gamma']['mean'],
            'T8_theta': baseline_open_stats['bandpower']['T8']['theta']['mean'],    #t8
            'T8_alpha': baseline_open_stats['bandpower']['T8']['alpha']['mean'],
            'T8_beta': baseline_open_stats['bandpower']['T8']['beta']['mean'],
            'T8_gamma': baseline_open_stats['bandpower']['T8']['gamma']['mean'],
        }
        ratio_means = {
            'T7_tbr': baseline_open_stats['ratio']['T7']['tbr']['mean'],            #t7
            'T7_tli': baseline_open_stats['ratio']['T7']['tli']['mean'],
            'T7_ei': baseline_open_stats['ratio']['T7']['ei']['mean'],
            'T8_tbr': baseline_open_stats['ratio']['T8']['tbr']['mean'],            #t8
            'T8_tli': baseline_open_stats['ratio']['T8']['tli']['mean'],
            'T8_ei': baseline_open_stats['ratio']['T8']['ei']['mean'],
            'avg_tbr': baseline_open_stats['ratio']['avg']['tbr']['mean'],          #avg
            'avg_tli': baseline_open_stats['ratio']['avg']['tli']['mean'],
            'avg_ei': baseline_open_stats['ratio']['avg']['ei']['mean'],
        }

        # Bandpower variation from baseline
        for e in epochs_bp_and_ratios:

            bp_vars = {
                'T7': {band: 0.0 for band in cst.BANDS.keys()},
                'T8': {band: 0.0 for band in cst.BANDS.keys()},
            }

            ratio_vars = {
                'T7': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
                'T8': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
                'avg': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0}
            }

            for ch in ['T7', 'T8']:
                for band in cst.BANDS.keys():
                    var = (e['bandpowers'][ch][band] - bp_means[f'{ch}_{band}'])*100/bp_means[f'{ch}_{band}']
                    bp_vars[ch][band] = var

            for ch in ['T7', 'T8', 'avg']:
                for ratio in ['tbr', 'tli', 'ei']:
                    var = (e['ratios'][ch][ratio] - ratio_means[f'{ch}_{ratio}'])*100/ratio_means[f'{ch}_{ratio}']
                    ratio_vars[ch][ratio] = var

            variations.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],
                'bandpower_vars': bp_vars,
                'ratio_vars': ratio_vars,
            })

        # Smooth variations
        variations_smoothed = copy.deepcopy(variations)

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                values = [epoch['bandpower_vars'][ch][band] for epoch in variations_smoothed]
                series = pd.Series(values)
                smoothed = self.smooth_series(series)
                for i, epoch in enumerate(variations_smoothed):
                    epoch['bandpower_vars'][ch][band] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        for ch in ['T7', 'T8', 'avg']:
            for ratio in ['tbr', 'tli', 'ei']:
                values = [epoch['ratio_vars'][ch][ratio] for epoch in variations_smoothed]
                series = pd.Series(values)
                smoothed = self.smooth_series(series)
                for i, epoch in enumerate(variations_smoothed):
                    epoch['ratio_vars'][ch][ratio] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else values[i]

        return variations, variations_smoothed

    def calculate_cognitive_load(self, baseline_open_stats, epochs_bp_and_ratios):
        # using Theta, Alpha and Task Load Index

        cognitive_load_data = []

        bp_means = {
            'T7_theta': baseline_open_stats['bandpower']['T7']['theta']['mean'],    #t7
            'T7_alpha': baseline_open_stats['bandpower']['T7']['alpha']['mean'],

            'T8_theta': baseline_open_stats['bandpower']['T8']['theta']['mean'],    #t8
            'T8_alpha': baseline_open_stats['bandpower']['T8']['alpha']['mean'],

            'avg_theta': baseline_open_stats['bandpower']['avg']['theta']['mean'],  #cluster
            'avg_alpha': baseline_open_stats['bandpower']['avg']['alpha']['mean'],
        }

        for e in epochs_bp_and_ratios:

            bp_vars = {
                'T7': {'theta': 0.0, 'alpha': 0.0},
                'T8': {'theta': 0.0, 'alpha': 0.0},
                'avg': {'theta': 0.0, 'alpha': 0.0}
            }

            tlis = {
                'T7': e['ratios']['T7']['tli'],
                'T8': e['ratios']['T8']['tli'],
                'avg': e['ratios']['avg']['tli'],
            }

            for ch in ['T7', 'T8', 'avg']:
                for band in ['theta', 'alpha']:
                    var = (e['bandpowers'][ch][band]-bp_means[f'{ch}_{band}'])*100/bp_means[f'{ch}_{band}']
                    bp_vars[ch][band] = var

            cognitive_load_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],

                'bandpower_vars': bp_vars,
                'tlis': tlis
            })
            
        cognitive_load_smoothed = copy.deepcopy(cognitive_load_data)
        
        # Smooth variations and ratios
        for ch in ['T7', 'T8', 'avg']:
            for band in ['theta', 'alpha']:
                values = [epoch['bandpower_vars'][ch][band] for epoch in cognitive_load_smoothed]
                series = pd.Series(values)
                smoothed = self.smooth_series(series)
                for i, epoch in enumerate(cognitive_load_smoothed):
                    epoch['bandpower_vars'][ch][band] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        for ch in ['T7', 'T8', 'avg']:
            values = [epoch['tlis'][ch] for epoch in cognitive_load_smoothed]
            series = pd.Series(values)
            smoothed = self.smooth_series(series)
            for i, epoch in enumerate(cognitive_load_smoothed):
                epoch['tlis'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        return cognitive_load_data, cognitive_load_smoothed

    def calculate_stress(self, baseline_open_stats, epochs_bp_and_ratios):
        # using Theta, Beta and Theta/Beta ratio

        stress_data = []

        bp_means = {
            'T7_beta': baseline_open_stats['bandpower']['T7']['beta']['mean'],
            'T7_theta': baseline_open_stats['bandpower']['T7']['theta']['mean'],

            'T8_beta': baseline_open_stats['bandpower']['T8']['beta']['mean'],
            'T8_theta': baseline_open_stats['bandpower']['T8']['theta']['mean'],

            'avg_beta': baseline_open_stats['bandpower']['avg']['beta']['mean'],
            'avg_theta': baseline_open_stats['bandpower']['avg']['theta']['mean'],
        }

        for e in epochs_bp_and_ratios:
            bp_vars = {
                'T7': {'beta': 0.0, 'theta': 0.0},
                'T8': {'beta': 0.0, 'theta': 0.0},
                'avg': {'beta': 0.0, 'theta': 0.0}
            }

            tbrs = {
                'T7': e['ratios']['T7']['tbr'],
                'T8': e['ratios']['T8']['tbr'],
                'avg': e['ratios']['avg']['tbr'],
            }

            for ch in ['T7', 'T8', 'avg']:
                for band in ['beta', 'theta']:
                    var = (e['bandpowers'][ch][band]-bp_means[f'{ch}_{band}'])*100/bp_means[f'{ch}_{band}']
                    bp_vars[ch][band] = var

            stress_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],

                'bandpower_vars': bp_vars,
                'tbrs': tbrs
            })

        stress_smoothed = copy.deepcopy(stress_data)

        for ch in ['T7', 'T8', 'avg']:
            for band in ['beta', 'theta']:
                values = [epoch['bandpower_vars'][ch][band] for epoch in stress_smoothed]
                series = pd.Series(values)
                smoothed = self.smooth_series(series)
                for i, epoch in enumerate(stress_smoothed):
                    epoch['bandpower_vars'][ch][band] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        for ch in ['T7', 'T8', 'avg']:
            values = [epoch['tbrs'][ch] for epoch in stress_smoothed]
            series = pd.Series(values)
            smoothed = self.smooth_series(series)
            for i, epoch in enumerate(stress_smoothed):
                epoch['tbrs'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        return stress_data, stress_smoothed

        pass

    def calculate_attention(self, baseline_open_stats, epochs_bp_and_ratios):
        # using Beta, Alpha and Engagement Index
        
        attention_data = []
        
        bp_means = {
            'T7_beta': baseline_open_stats['bandpower']['T7']['beta']['mean'],    #t7
            'T7_alpha': baseline_open_stats['bandpower']['T7']['alpha']['mean'],
            
            'T8_beta': baseline_open_stats['bandpower']['T8']['beta']['mean'],    #t8
            'T8_alpha': baseline_open_stats['bandpower']['T8']['alpha']['mean'],
            
            'avg_beta': baseline_open_stats['bandpower']['avg']['beta']['mean'],  #cluster
            'avg_alpha': baseline_open_stats['bandpower']['avg']['alpha']['mean'],
        }
        
        for e in epochs_bp_and_ratios:

            bp_vars = {
                'T7': {'beta': 0.0, 'alpha': 0.0},
                'T8': {'beta': 0.0, 'alpha': 0.0},
                'avg': {'beta': 0.0, 'alpha': 0.0}
            }

            eis = {
                'T7': e['ratios']['T7']['ei'],
                'T8': e['ratios']['T8']['ei'],
                'avg': e['ratios']['avg']['ei'],
            }

            for ch in ['T7', 'T8', 'avg']:
                for band in ['beta', 'alpha']:
                    var = (e['bandpowers'][ch][band]-bp_means[f'{ch}_{band}'])*100/bp_means[f'{ch}_{band}']
                    bp_vars[ch][band] = var

            attention_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],

                'bandpower_vars': bp_vars,
                'eis': eis
            })
            
        attention_smoothed = copy.deepcopy(attention_data)
        # Smooth variations and ratios
        for ch in ['T7', 'T8', 'avg']:
            for band in ['beta', 'alpha']:
                values = [epoch['bandpower_vars'][ch][band] for epoch in attention_smoothed]
                series = pd.Series(values)
                smoothed = self.smooth_series(series)
                for i, epoch in enumerate(attention_smoothed):
                    epoch['bandpower_vars'][ch][band] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0
                    
        for ch in ['T7', 'T8', 'avg']:
            values = [epoch['eis'][ch] for epoch in attention_smoothed]
            series = pd.Series(values)
            smoothed = self.smooth_series(series)
            for i, epoch in enumerate(attention_smoothed):
                epoch['eis'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0
        return attention_data, attention_smoothed


    def smooth_series(self, data_series, window_size=cst.SMOOTH_WINDOW_LEN, smooth_mode=cst.SMOOTH_MODE):
        match smooth_mode:
            case "sma":    # Simple Moving Average
                smoothed = data_series.rolling(window=window_size, center=True).mean()
                return smoothed
            case "ema":
                smoothed = data_series.ewm(span=window_size, adjust=False).mean()
                return smoothed
            case "median":  # Median
                smoothed = medfilt(data_series.values, window_size)
                return pd.Series(smoothed, index=data_series.index)
            case "sg":      # Savitzky-Golay
                smoothed = savgol_filter(data_series.values, window_size, 3)
                return pd.Series(smoothed, index=data_series. index)
            case _:
                raise ValueError(f"Invalid smoothing mode: {smooth_mode}")

# ---------------------------------------------------------------------------


indexes = Indexes()
metrics = Metrics()


# region Spectrum
def calculate_welch_psd(raw):
    """Compute Power Spectral Density using Welch method."""
    # print("\n---- Computing PSD with Welch's Method... ----")
    return raw.compute_psd(method='welch', verbose=False, picks="eeg")


def calculate_multitaper_psd(epochs):
    """Compute Power Spectral Density using Multitaper method."""
    # print("\n---- Computing PSD with Multitaper Method... ----")
    return epochs.compute_psd(method='multitaper', verbose=False, picks="eeg")
# endregion


def calculate_epoch_bp_and_ratios(epochs, info):
    epochs_bps_and_ratios = []

    seg_spectrum = calculate_multitaper_psd(epochs)

    for i, epoch in enumerate(epochs):
        # print(f"Processing epoch {i}, shape: {epoch.shape}...")
        
        epoch_info = {
            'epoch_idx': i,
            'start_timestamp': info['start_timestamp'] + i * cst.STEP_SEC,
            'tmin': cst.STEP_SEC * i - cst.EPOCH_SEC,
            'tmax': cst.STEP_SEC * i,
        }
        
        epoch_bandpowers = {
            'T7': {band: 0.0 for band in cst.BANDS.keys()},
            'T8': {band: 0.0 for band in cst.BANDS.keys()},
            'avg': {band: 0.0 for band in cst.BANDS.keys()}
        }
        
        epoch_ratios = {
            'T7': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
            'T8': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0},
            'avg': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0}
        }

        single_epoch = epochs[i]
        spectrum = calculate_welch_psd(single_epoch)
        single_epoch_psd, single_epoch_freqs = spectrum.get_data(return_freqs=True)

        # Calculate bandpowers for all frequency bands
        for band in cst.BANDS.keys():
            t7_bp, t8_bp = Bandpower().calculate_bandpowers(
                single_epoch_psd, single_epoch_freqs, cst.BANDS[band]
            )
            epoch_bandpowers['T7'][band] = t7_bp
            epoch_bandpowers['T8'][band] = t8_bp
            epoch_bandpowers['avg'][band] = (epoch_bandpowers['T7'][band] + epoch_bandpowers['T8'][band])/2.0

        # Calculate cognitive ratios
        tbrs = indexes.calculate_theta_beta_ratio(single_epoch_psd, single_epoch_freqs)
        tlis = indexes.calculate_task_load_index(single_epoch_psd, single_epoch_freqs)
        eis = indexes.calculate_engagement_index(single_epoch_psd, single_epoch_freqs)

        # Store per-channel ratios (T7, T8, cluster avg)
        for ch in ['T7', 'T8', 'avg']:
            epoch_ratios[ch]['tbr'] = tbrs[ch]
            epoch_ratios[ch]['tli'] = tlis[ch]
            epoch_ratios[ch]['ei'] = eis[ch]

        epochs_bps_and_ratios.append({
            **epoch_info,
            'bandpowers': epoch_bandpowers,
            'ratios': epoch_ratios
        })

    bandpower_stats = metrics.calculate_bandpower_stats_on_epochs(epochs_bps_and_ratios)
    ratio_stats = metrics.calculate_ratio_stats_on_epochs(epochs_bps_and_ratios)
    epoch_stats = {'bandpower': bandpower_stats, 'ratio': ratio_stats}

    return epochs_bps_and_ratios, epoch_stats


def calculate_baseline_bp_and_ratios(baseline_struct):
    info = baseline_struct['info']
    epochs = baseline_struct['epochs']
    bp_and_ratios, stats = calculate_epoch_bp_and_ratios(epochs, info)
    return bp_and_ratios, stats


def calculate_metrics(baseline_open_stats, epochs_data):
    # baseline_variations = metrics.calculate_variation_from_baseline(baseline_open_stats, epochs_data)

    cognitive_load_data, cognitive_load_smoothed = metrics.calculate_cognitive_load(baseline_open_stats, epochs_data)
    attention_data, attention_smoothed = metrics.calculate_attention(baseline_open_stats, epochs_data)
    stress_data, stress_smoothed = metrics.calculate_stress(baseline_open_stats, epochs_data)

    return [cognitive_load_data, stress_data, attention_data] if not cst.IS_SMOOTH_PLOT \
        else [cognitive_load_smoothed, stress_smoothed, attention_smoothed]


def save_to_json(seg_infos, bp_stats, ratio_stats,
                 epoch_bp_and_ratios=None,
                 cognitive_load_data=None,
                 stress_data=None,
                 attention_data=None,
                 ):

    """Export computed bandpowers, ratios and epoch statistics to JSON files."""
    seg_id = seg_infos.get('marker_id', 'segment')

    if seg_id == 1 or seg_id == 2:
        output_dir = os.path.join(os.getcwd(), 'RESULTS/json/baseline')
        seg_id = 'baseline_open' if seg_id == 1 else 'baseline_closed'
    elif seg_id == 3:
        output_dir = os.path.join(os.getcwd(), 'RESULTS/json/stroop')
        seg_id = 'stroop'
    # elif seg_id == 4:
    #     output_dir = os.path.join(os.getcwd(), 'RESULTS/csv/nextmind')
    #     seg_id = 'nextmind'

    os.makedirs(output_dir, exist_ok=True)

    try:
        # Segments infos
        with open(os.path.join(output_dir, f'{seg_id}_infos.json'), 'w') as f:
            json.dump({
                'segment_info': seg_infos,
                'bp_stats': bp_stats,
                'ratio_stats': ratio_stats
            }, f, indent=4)

        with open(os.path.join(output_dir, f'{seg_id}.json'), 'w') as f:
            json.dump(epoch_bp_and_ratios, f, indent=4)

        if cognitive_load_data is not None:
            with open(os.path.join(output_dir, f'{seg_id}_cognitive_load.json'), 'w') as f:
                json.dump(cognitive_load_data, f, indent=4)

        if attention_data is not None:
            with open(os.path.join(output_dir, f'{seg_id}_attention.json'), 'w') as f:
                json.dump(attention_data, f, indent=4)

        if stress_data is not None:
            with open(os.path.join(output_dir, f'{seg_id}_stress.json'), 'w') as f:
                json.dump(stress_data, f, indent=4)

    except Exception as e:
        print(f"Error: {e}")


def save_to_csv(seg_infos, bp_stats, ratio_stats,

                epoch_bp_and_ratios=None,
                cognitive_load_data = None,
                stress_data = None,
                attention_data = None
                ):

    def flatten_dict(d, parent_key='', sep='_'):
        """Flatten a nested dictionary structure."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def write_flattened(data, flatten_dict, output_dir, fname):
        if data is not None:
            flattened_list = [flatten_dict(item) for item in data]
            if flattened_list:
                with open(os.path.join(output_dir, fname), 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=flattened_list[0].keys())
                    writer.writeheader()
                    writer.writerows(flattened_list)

    """Export computed bandpowers, ratios and epoch statistics to CSV files."""
    seg_id = seg_infos.get('marker_id', 'segment')

    if seg_id == 1 or seg_id == 2:
        output_dir = os.path.join(os.getcwd(), 'RESULTS/csv/baseline')
        seg_id = 'baseline_open' if seg_id == 1 else 'baseline_closed'
    elif seg_id == 3:
        output_dir = os.path.join(os.getcwd(), 'RESULTS/csv/stroop')
        seg_id = 'stroop'
    # elif seg_id == 4:
    #     output_dir = os.path.join(os.getcwd(), 'RESULTS/csv/nextmind')
    #     seg_id = 'nextmind'

    os.makedirs(output_dir, exist_ok=True)

    try:
        # Segments infos
        combined_data = {
            **seg_infos,
            **bp_stats,
            **ratio_stats
        }
        flattened = flatten_dict(combined_data)

        with open(os.path.join(output_dir, f'{seg_id}_infos.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flattened.keys())
            writer.writeheader()
            writer.writerow(flattened)

        # Epoch bandpowers and ratios

        write_flattened(epoch_bp_and_ratios, flatten_dict, output_dir, f'{seg_id}.csv')

        # write_flattened(variations, flatten_dict, output_dir, f'{seg_id}_variations.csv')
        # write_flattened(variations_smoothed, flatten_dict, output_dir, f'{seg_id}_var_smooth.csv')

        write_flattened(cognitive_load_data, flatten_dict, output_dir, f'{seg_id}_cognitive_load.csv')
        write_flattened(attention_data, flatten_dict, output_dir, f'{seg_id}_attention.csv')
        write_flattened(stress_data, flatten_dict, output_dir, f'{seg_id}_stress.csv')

    except Exception as e:
        print(f"Error: {e}")





if __name__ == "__main__":
    pass
