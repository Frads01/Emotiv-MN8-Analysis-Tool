"""
EEG Indexes Calculation Module

Computes results and ratios
(Theta-Beta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://www.academia.edu/79480233/Electroencephalogram_EEG_stress_analysis_on_alpha_beta_ratio_and_theta_beta_ratio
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
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

import CONSTANTS as cst
from plotter import Plotter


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
        """Calculate results for T7 and T8 channels."""
        t7_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T7')
        t8_abs_power = self.calculate_chan_bandpower(psd, freqs, band, 'T8')
        return t7_abs_power, t8_abs_power


class ERDS:
    """Computes Event-Related Desynchronization/Synchronization"""

    def calculate_erd_ers(self, baseline_bp, epoch_bp):

        baseline = np.array(baseline_bp)
        epoch = np.array(epoch_bp)

        erd_ers_values = ((epoch - baseline) / baseline) * 100

        if cst.ZERO_NEGATIVE_VALUES:
            erd_ers_values = np.maximum(erd_ers_values, 0)

        return {
            'T7': float(erd_ers_values[0]),
            'T8': float(erd_ers_values[1]),
            'avg': float(np.mean(erd_ers_values))
        }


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


class Metrics:
    def __init__(self):
        self.erds = ERDS()
        self.bandpower = Bandpower()
        self.psd = PSD()

        self.normalizer_zo = lambda data : (data - np.min(data)) / (np.max(data) - np.min(data))
        self.standardizer = lambda data : (data - np.mean(data)) / np.std(data)

    def calculate_bandpower_stats(self, epochs, bp_and_ratios, id):
        """Calculate mean, std dev, median, min and max of results across epochs."""

        spect = self.psd.calculate_welch_psd(epochs)

        plotter.plot_psd(spect, id)

        psd, freqs = spect.get_data(return_freqs=True)

        bandpower_global = {'T7': {}, 'T8': {}}
        for band in cst.BANDS.keys():
            t7_bp, t8_bp = self.bandpower.calculate_bandpowers(psd, freqs, cst.BANDS[band])
            bandpower_global['T7'][band] = t7_bp
            bandpower_global['T8'][band] = t8_bp

        bandpower_stats = {
            'T7': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()},
            'T8': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()},
            # 'avg': {band: {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0} for band in cst.BANDS.keys()}
        }

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                bandpowers = [epoch['bandpower'][ch][band] for epoch in bp_and_ratios]
                bandpower_stats[ch][band]['mean'] = np.mean(bandpowers)
                bandpower_stats[ch][band]['std'] = np.std(bandpowers)
                bandpower_stats[ch][band]['median'] = np.median(bandpowers)
                bandpower_stats[ch][band]['min'] = np.min(bandpowers)
                bandpower_stats[ch][band]['max'] = np.max(bandpowers)

        return {
            'global': bandpower_global,
            'stats': bandpower_stats
        }

    def calculate_ratio_stats(self, data, bp_and_ratios, id):
        """Calculate mean, std dev, median, min and max of cognitive ratios across epochs."""

        ratio_global = {'T7': {}, 'T8': {}}
        for ch in ['T7', 'T8']:
            ratio_global[ch]['tli'] = data['global'][ch]['theta'] / data['global'][ch]['alpha']
            ratio_global[ch]['tbr'] = data['global'][ch]['beta'] / data['global'][ch]['alpha']
            ratio_global[ch]['ei'] = data['global'][ch]['beta'] / (data['global'][ch]['alpha'] + data['global'][ch]['theta'])
            ratio_global[ch]['abr'] = data['global'][ch]['alpha'] / data['global'][ch]['betaH']

        ratio_stats = {
            'T7': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'abr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
            'T8': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                   'abr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
            'avg': {'tbr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                    'tli': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                    'ei': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0},
                    'abr': {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'min': 0.0, 'max': 0.0}},
        }

        for ch in ['T7', 'T8', 'avg']:
            for ratio in ['tbr', 'tli', 'ei', 'abr']:
                ratios = [epoch['ratios'][ch][ratio] for epoch in bp_and_ratios]
                ratio_stats[ch][ratio]['mean'] = np.mean(ratios)
                ratio_stats[ch][ratio]['std'] = np.std(ratios)
                ratio_stats[ch][ratio]['median'] = np.median(ratios)
                ratio_stats[ch][ratio]['min'] = np.min(ratios)
                ratio_stats[ch][ratio]['max'] = np.max(ratios)

        return {
            'global': ratio_global,
            'stats': ratio_stats
        }

    def smooth_data(self, data_series, window_size=cst.SMOOTH_WINDOW_LEN, smooth_mode=cst.SMOOTH_MODE):
            match smooth_mode:
                case "sma":  # Simple Moving Average
                    smoothed = data_series.rolling(window=window_size, center=True).mean()
                    return smoothed

                case "ema":  # Exponential Moving Average
                    smoothed = data_series.ewm(span=window_size, adjust=False).mean()
                    return smoothed

                case "median":  # Median
                    smoothed = medfilt(data_series.values, window_size)
                    return pd.Series(smoothed, index=data_series.index)

                case "sg":  # Savitzky-Golay
                    smoothed = savgol_filter(data_series.values, window_size, 3)
                    return pd.Series(smoothed, index=data_series.index)

                case "lowess":  # LOWESS
                    smoothed = lowess(data_series.values, np.arange(len(data_series)),
                                      frac=window_size / len(data_series), return_sorted=False)
                    return pd.Series(smoothed, index=data_series.index)

                case _:
                    raise ValueError(f"Invalid smoothing mode: {smooth_mode}")

    def calculate_cognitive_load(self, baseline_global, task_bp_and_ratios, task_epochs):
        cognitive_load_data = []

        baseline_theta = (baseline_global['T7']['theta']['median'], baseline_global['T8']['theta']['median'])
        baseline_alpha = (baseline_global['T7']['alpha']['median'], baseline_global['T8']['alpha']['median'])

        for i, e in enumerate(task_bp_and_ratios):
            task_epoch_single = task_epochs[i]

            epoch_theta = [
                task_bp_and_ratios[i]['bandpower']['T7']['theta'],
                task_bp_and_ratios[i]['bandpower']['T8']['theta']
            ]
            epoch_alpha = [
                task_bp_and_ratios[i]['bandpower']['T7']['alpha'],
                task_bp_and_ratios[i]['bandpower']['T8']['alpha']
            ]

            # Calculate ERD/ERS for Theta and Alpha
            erd_ers_theta = self.erds.calculate_erd_ers(baseline_theta, epoch_theta)
            erd_ers_alpha = self.erds.calculate_erd_ers(baseline_alpha, epoch_alpha)

            erds = {
                'theta': erd_ers_theta,
                'alpha': erd_ers_alpha
            }

            tlis = {
                'T7': e['ratios']['T7']['tli'],
                'T8': e['ratios']['T8']['tli'],
                'avg': e['ratios']['avg']['tli'],
            }

            cognitive_load_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'start_timestamp_rel': e['start_timestamp_rel'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],
                'erd_ers': erds,
                'tlis': tlis
            })

        plotter.plot_erds(
            [e['erd_ers'] for e in cognitive_load_data],
            baseline_global, task_bp_and_ratios, ["theta", "alpha"]
        )

        if cst.IS_SMOOTH_PLOT:
            # Smooth variations and ratios
            for ch in ['T7', 'T8', 'avg']:
                for band in ['theta', 'alpha']:
                    values = [epoch['erd_ers'][band][ch] for epoch in cognitive_load_data]
                    series = pd.Series(values)
                    smoothed = self.smooth_data(series)
                    for i, epoch in enumerate(cognitive_load_data):
                        epoch['erd_ers'][band][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

            for ch in ['T7', 'T8', 'avg']:
                values = [epoch['tlis'][ch] for epoch in cognitive_load_data]
                series = pd.Series(values)
                smoothed = self.smooth_data(series)
                for i, epoch in enumerate(cognitive_load_data):
                    epoch['tlis'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        cognitive_load_values = self.get_combination("cognload", cognitive_load_data)

        return cognitive_load_data

    def calculate_stress(self, baseline_global, epochs_bp_and_ratios, task_epochs):
        stress_data = []

        baseline_theta = (baseline_global['T7']['alpha']['median'], baseline_global['T8']['alpha']['median'])
        baseline_beta = (baseline_global['T7']['betaH']['median'], baseline_global['T8']['betaH']['median'])

        for i, e in enumerate(epochs_bp_and_ratios):
            # Get single task epoch
            task_epoch_single = task_epochs[i]

            epoch_beta = [
                epochs_bp_and_ratios[i]['bandpower']['T7']['betaH'],
                epochs_bp_and_ratios[i]['bandpower']['T8']['betaH']
            ]

            epoch_alpha = [
                epochs_bp_and_ratios[i]['bandpower']['T7']['alpha'],
                epochs_bp_and_ratios[i]['bandpower']['T8']['alpha']
            ]

            # Calculate ERD/ERS for Beta and Theta
            erd_ers_betaH = self.erds.calculate_erd_ers(baseline_beta, epoch_beta)
            erd_ers_alpha = self.erds.calculate_erd_ers(baseline_theta, epoch_alpha)

            erds = {
                'betaH': erd_ers_betaH,
                'alpha': erd_ers_alpha
            }

            # Theta/Beta Ratio from existing data
            abrs = {
                'T7': e['ratios']['T7']['abr'],
                'T8': e['ratios']['T8']['abr'],
                'avg': e['ratios']['avg']['abr'],
            }

            stress_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'start_timestamp_rel': e['start_timestamp_rel'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],
                'erd_ers': erds,
                'abrs': abrs
            })

        plotter.plot_erds(
            [e['erd_ers'] for e in stress_data],
            baseline_global, epochs_bp_and_ratios, ["betaH", "alpha"]
        )

        if cst.IS_SMOOTH_PLOT:
            for ch in ['T7', 'T8', 'avg']:
                for band in ['betaH', 'alpha']:
                    values = [epoch['erd_ers'][band][ch] for epoch in stress_data]
                    series = pd.Series(values)
                    smoothed = self.smooth_data(series)
                    for i, epoch in enumerate(stress_data):
                        epoch['erd_ers'][band][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

            for ch in ['T7', 'T8', 'avg']:
                values = [epoch['abrs'][ch] for epoch in stress_data]
                series = pd.Series(values)
                smoothed = self.smooth_data(series)
                for i, epoch in enumerate(stress_data):
                    epoch['abrs'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        stress_values = self.get_combination("stress", stress_data)

        return stress_data

    def calculate_attention(self, baseline_global, epochs_bp_and_ratios, task_epochs):
        attention_data = []

        baseline_beta = (baseline_global['T7']['betaH']['median'], baseline_global['T8']['betaH']['median'])
        baseline_theta = (baseline_global['T7']['theta']['median'], baseline_global['T8']['theta']['median'])

        for i, e in enumerate(epochs_bp_and_ratios):
            # Get single task epoch
            task_epoch_single = task_epochs[i]

            epoch_betaH = [
                epochs_bp_and_ratios[i]['bandpower']['T7']['betaH'],
                epochs_bp_and_ratios[i]['bandpower']['T8']['betaH']
            ]

            epoch_theta = [
                epochs_bp_and_ratios[i]['bandpower']['T7']['theta'],
                epochs_bp_and_ratios[i]['bandpower']['T8']['theta']
            ]

            # Calculate ERD/ERS for Beta and Alpha
            erd_ers_betaH = self.erds.calculate_erd_ers(baseline_beta, epoch_betaH)
            erd_ers_theta = self.erds.calculate_erd_ers(baseline_theta, epoch_theta)

            erds = {
                'betaH': erd_ers_betaH,
                'theta': erd_ers_theta
            }

            tbrs = {
                'T7': e['ratios']['T7']['tbr'],
                'T8': e['ratios']['T8']['tbr'],
                'avg': e['ratios']['avg']['tbr'],
            }


            attention_data.append({
                'epoch_idx': e['epoch_idx'],
                'start_timestamp': e['start_timestamp'],
                'start_timestamp_rel': e['start_timestamp_rel'],
                'tmin': e['tmin'],
                'tmax': e['tmax'],
                'erd_ers': erds,
                'tbrs': tbrs,
            })

        plotter.plot_erds(
            [e['erd_ers'] for e in attention_data],
            baseline_global, epochs_bp_and_ratios, ["betaH", "theta"])
            
        if cst.IS_SMOOTH_PLOT:
            for ch in ['T7', 'T8', 'avg']:
                for band in ['betaH', 'theta']:
                    values = [epoch['erd_ers'][band][ch] for epoch in attention_data]
                    series = pd.Series(values)
                    smoothed = self.smooth_data(series)
                    for i, epoch in enumerate(attention_data):
                        epoch['erd_ers'][band][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

            for ch in ['T7', 'T8', 'avg']:
                values = [epoch['tbrs'][ch] for epoch in attention_data]
                series = pd.Series(values)
                smoothed = self.smooth_data(series)
                for i, epoch in enumerate(attention_data):
                    epoch['tbrs'][ch] = float(smoothed.iloc[i]) if not pd.isna(smoothed.iloc[i]) else 0

        attention_values = self.get_combination("att", attention_data)

        return attention_data
    
    def get_combination(self, type, data):
        times = [e['start_timestamp_rel'] for e in data]

        match type:
            # Theta, TLI
            # https://www.sciencedirect.com/science/article/abs/pii/S0149763412001704?via%3Dihub
            # https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2022.861967/full
            case "cognload":
                theta_t7_ds = [e['erd_ers']['theta']['T7'] for e in data]
                theta_t8_ds = [e['erd_ers']['theta']['T8'] for e in data]
                tli_avg = [e['tlis']['avg'] for e in data]

                tli_std = self.standardizer(tli_avg)

                 #plotter.plot_cognitive_load(times, [theta_t7_ds, theta_t8_ds], tli_std, type)

                pass

            # BetaH, ABR
            # https://pubmed.ncbi.nlm.nih.gov/24379166/
            # https://d1wqtxts1xzle7.cloudfront.net/86181083/13221-libre.pdf
            case "stress":
                betaH_t7_ds = [e['erd_ers']['betaH']['T7'] for e in data]
                betaH_t8_ds = [e['erd_ers']['betaH']['T8'] for e in data]
                abr_avg = [e['abrs']['avg'] for e in data]

                bar_avg = 1 / np.array(abr_avg)
                bar_norm = self.normalizer_zo(bar_avg)

                pass

            # Beta, TBR
            # https://www.sciencedirect.com/science/article/pii/S0278262611002399
            # https://ieeexplore.ieee.org/abstract/document/7318658
            case "att":
                beta_t7_ds = [e['erd_ers']['betaH']['T7'] for e in data]
                beta_t8_ds = [e['erd_ers']['betaH']['T8'] for e in data]
                eis_avg = [e['tbrs']['avg'] for e in data]

                pass

            case _:
                raise ValueError(f"Invalid metric type: {type}")




class PSD:
    def calculate_welch_psd(self, raw):
        """Compute Power Spectral Density using Welch method."""
        # print("\n---- Computing PSD with Welch's Method... ----")
        return raw.compute_psd(method='welch', verbose=False, picks="eeg")

    def calculate_multitaper_psd(self, epochs):
        """Compute Power Spectral Density using Multitaper method."""
        # print("\n---- Computing PSD with Multitaper Method... ----")
        return epochs.compute_psd(method='multitaper', verbose=False, picks="eeg")


# ---------------------------------------------------------------------------


indexes = Indexes()
metrics = Metrics()
psd = PSD()
plotter = Plotter()


def calculate_epoch_bp_and_ratios(epochs, info):
    task_bps_and_ratios = []

    for i, epoch in enumerate(epochs):
        # print(f"Processing epoch {i}, shape: {epoch.shape}...")

        epoch_info = {
            'epoch_idx': i,
            'start_timestamp': info['start_timestamp'] + i * cst.STEP_SEC,
            'start_timestamp_rel': info['tmin'] + i * cst.STEP_SEC,
            'tmin': cst.STEP_SEC * i - cst.EPOCH_SEC,
            'tmax': cst.STEP_SEC * i,
        }

        epoch_bandpowers = {
            'T7': {band: 0.0 for band in cst.BANDS.keys()},
            'T8': {band: 0.0 for band in cst.BANDS.keys()},
            # 'avg': {band: 0.0 for band in cst.BANDS.keys()}
        }

        epoch_ratios = {
            'T7': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0, 'abr': 0.0},
            'T8': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0, 'abr': 0.0},
            'avg': {'tbr': 0.0, 'tli': 0.0, 'ei': 0.0, 'abr': 0.0}
        }

        single_epoch = epochs[i]
        spectrum = psd.calculate_welch_psd(single_epoch)
        single_epoch_psd, single_epoch_freqs = spectrum.get_data(return_freqs=True)

        # Calculate results for all frequency bands
        for band in cst.BANDS.keys():
            t7_bp, t8_bp = Bandpower().calculate_bandpowers(
                single_epoch_psd, single_epoch_freqs, cst.BANDS[band]
            )
            epoch_bandpowers['T7'][band] = t7_bp
            epoch_bandpowers['T8'][band] = t8_bp
            # epoch_bandpowers['avg'][band] = (epoch_bandpowers['T7'][band] + epoch_bandpowers['T8'][band])/2.0

        # Calculate cognitive ratios
        tbrs = indexes.calculate_theta_beta_ratio(single_epoch_psd, single_epoch_freqs)
        tlis = indexes.calculate_task_load_index(single_epoch_psd, single_epoch_freqs)
        eis = indexes.calculate_engagement_index(single_epoch_psd, single_epoch_freqs)
        abrs = indexes.calculate_alpha_beta_ratio(single_epoch_psd, single_epoch_freqs)

        # Store per-channel ratios (T7, T8, cluster avg)
        for ch in ['T7', 'T8', 'avg']:
            epoch_ratios[ch]['tbr'] = tbrs[ch]
            epoch_ratios[ch]['tli'] = tlis[ch]
            epoch_ratios[ch]['ei'] = eis[ch]
            epoch_ratios[ch]['abr'] = abrs[ch]

        task_bps_and_ratios.append({
            **epoch_info,
            'bandpower': epoch_bandpowers,
            'ratios': epoch_ratios
        })

    bandpower_stats = metrics.calculate_bandpower_stats(epochs, task_bps_and_ratios, info["marker_id"])
    ratio_stats = metrics.calculate_ratio_stats(bandpower_stats, task_bps_and_ratios, info["marker_id"])
    task_stats = {'bandpower': bandpower_stats, 'ratio': ratio_stats}

    plotter.plot_bandpowers(task_bps_and_ratios, info["marker_id"], info=info)
    plotter.plot_ratios(task_bps_and_ratios, info["marker_id"], info=info)

    return task_bps_and_ratios, task_stats


def calculate_baseline_bp_and_ratios(baseline_struct):
    info = baseline_struct['info']
    epochs = baseline_struct['epochs']
    bp_and_ratios, stats = calculate_epoch_bp_and_ratios(epochs, info)
    return bp_and_ratios, stats


def calculate_metrics(baseline_open_data, epochs_bp_and_ratios, epochs):
    baseline_global = baseline_open_data['bandpower']['stats']

    print("- Cognitive Load... ", end="")
    cognitive_load_data = metrics.calculate_cognitive_load(baseline_global, epochs_bp_and_ratios, epochs)
    print("DONE\n- Attention... ", end="")
    attention_data = metrics.calculate_attention(baseline_global, epochs_bp_and_ratios, epochs)
    print("DONE\n- Stress... ", end="")
    stress_data = metrics.calculate_stress(baseline_global, epochs_bp_and_ratios, epochs)
    print("DONE\n", end="")

    return [cognitive_load_data, stress_data, attention_data]


def save_to_json(fname, seg_infos, bp_stats, ratio_stats,
                 epoch_bp_and_ratios=None,
                 cognitive_load_data=None,
                 stress_data=None,
                 attention_data=None,
                 ):

    """Export computed results, ratios and epoch statistics to JSON files."""
    seg_id = seg_infos.get('marker_id', 'segment')

    if seg_id == 1 or seg_id == 2:
        output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/json/baseline')
        seg_id = 'baseline_open' if seg_id == 1 else 'baseline_closed'
    elif seg_id == 3:
        output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/json/stroop')
        seg_id = 'stroop'
    # elif seg_id == 4:
    #     output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/json/nextmind')
    #     seg_id = 'nextmind'

    os.makedirs(output_dir, exist_ok=True)

    try:
        # Segments infos
        with open(os.path.join(output_dir, f'{seg_id}_infos.json'), 'w') as f:
            json.dump({
                'segment_info': seg_infos,
                'bp': bp_stats,
                'ratio': ratio_stats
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


def save_to_csv(fname, seg_infos, bp_stats, ratio_stats,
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

    """Export computed results, ratios and epoch statistics to CSV files."""
    seg_id = seg_infos.get('marker_id', 'segment')

    if seg_id == 1 or seg_id == 2:
        output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/csv/baseline')
        seg_id = 'baseline_open' if seg_id == 1 else 'baseline_closed'
    elif seg_id == 3:
        output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/csv/stroop')
        seg_id = 'stroop'
    # elif seg_id == 4:
    #     output_dir = os.path.join(os.getcwd(), f'RESULTS/{fname}/csv/nextmind')
    #     seg_id = 'nextmind'

    os.makedirs(output_dir, exist_ok=True)

    try:
        # Segments infos
        combined_data = {
            **seg_infos,
            'bp': bp_stats,
            'ratio': ratio_stats
        }
        flattened = flatten_dict(combined_data)

        with open(os.path.join(output_dir, f'{seg_id}_infos.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flattened.keys())
            writer.writeheader()
            writer.writerow(flattened)

        # Epoch results and ratios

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
