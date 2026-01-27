"""
EEG Indexes Calculation Module

Computes results and ratios
(Theta-Beta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://www.academia.edu/79480233/Electroencephalogram_EEG_stress_analysis_on_alpha_beta_ratio_and_theta_beta_ratio
"""

import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import medfilt, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

import CONSTANTS as cst
from features import PSD, Bandpower, Indexes, Variations
from plotter import Plotter


# -CLASSES-------------------------------------------------------------------


class Metrics:
    def __init__(self):
        self.erds = Variations()
        self.bandpower = Bandpower()
        self.psd = PSD()

        self.normalizer_zo = lambda data: (data - np.min(data)) / (np.max(data) - np.min(data))
        self.standardizer = lambda data: (data - np.mean(data)) / np.std(data)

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

    def get_combination(self, type, data):
        times = [e['start_timestamp_rel'] for e in data]

        match type:
            case "cognload":
                theta_t7_ds = [e['erd_ers']['theta']['T7'] for e in data]
                theta_t8_ds = [e['erd_ers']['theta']['T8'] for e in data]
                tli_avg = [e['tlis']['avg'] for e in data]

                tli_std = self.standardizer(tli_avg)

                plotter.plot_combination(times,[theta_t7_ds, theta_t8_ds], [tli_std], type)

                return


            case "stress":
                betaH_t7_ds = [e['erd_ers']['betaH']['T7'] for e in data]
                betaH_t8_ds = [e['erd_ers']['betaH']['T8'] for e in data]
                abr_avg = [e['abrs']['avg'] for e in data]

                abr_norm = self.standardizer(abr_avg)
                bar_norm = 1 / np.array(abr_norm)

                # bar_avg = 1 / np.array(abr_avg)
                # bar_norm = self.normalizer_zo(bar_avg)

                plotter.plot_combination(times,[betaH_t7_ds, betaH_t8_ds], [abr_norm, bar_norm], type)

                return


            case "att":
                beta_t7_ds = [e['erd_ers']['betaH']['T7'] for e in data]
                beta_t8_ds = [e['erd_ers']['betaH']['T8'] for e in data]
                tbr_avg = [e['tbrs']['avg'] for e in data]

                tbr_norm = self.standardizer(tbr_avg)
                btr_norm = 1 / np.array(tbr_norm)

                # tbr_avg[tbr_avg == 0] = 10e-6
                # brt_avg = 1 / np.array(tbr_avg)
                # brt_norm = self.normalizer_zo(brt_avg)

                plotter.plot_combination(times,[beta_t7_ds, beta_t8_ds], [tbr_norm, btr_norm], type)

                return


            case _:
                raise ValueError(f"Invalid metric type: {type}")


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
            erd_ers_theta = self.erds.calculate_variation(baseline_theta, epoch_theta)
            erd_ers_alpha = self.erds.calculate_variation(baseline_alpha, epoch_alpha)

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

        if cst.SMOOTH_DATA:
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

        plotter.plot_erds(
            [e['erd_ers'] for e in cognitive_load_data],
            baseline_global, task_bp_and_ratios, ["theta", "alpha"]
        )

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
            erd_ers_betaH = self.erds.calculate_variation(baseline_beta, epoch_beta)
            erd_ers_alpha = self.erds.calculate_variation(baseline_theta, epoch_alpha)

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

        if cst.SMOOTH_DATA:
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

        plotter.plot_erds(
            [e['erd_ers'] for e in stress_data],
            baseline_global, epochs_bp_and_ratios, ["betaH", "alpha"]
        )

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
            erd_ers_betaH = self.erds.calculate_variation(baseline_beta, epoch_betaH)
            erd_ers_theta = self.erds.calculate_variation(baseline_theta, epoch_theta)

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

        if cst.SMOOTH_DATA:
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

        plotter.plot_erds(
            [e['erd_ers'] for e in attention_data],
            baseline_global, epochs_bp_and_ratios, ["betaH", "theta"]
        )

        return attention_data


# ---------------------------------------------------------------------------


metrics = Metrics()
psd = PSD()
plotter = Plotter()


def calculate_metrics(baseline_open_data, task_bp, task_ratio, epochs):
    baseline_global = baseline_open_data

    #     # print("- Cognitive Load... ", end="")
    #     # cognitive_load_data = metrics.calculate_cognitive_load(baseline_global, epochs_bp_and_ratios, epochs)
    #     # print("DONE\n- Attention... ", end="")
    #     # attention_data = metrics.calculate_attention(baseline_global, epochs_bp_and_ratios, epochs)
    #     # print("DONE\n- Stress... ", end="")
    #     # stress_data = metrics.calculate_stress(baseline_global, epochs_bp_and_ratios, epochs)
    #     # print("DONE\n", end="")
    #     #
    #     # return [cognitive_load_data, stress_data, attention_data]

    return None


def save_data_to_file(fname, folder, var_name, data, ext='csv'):
    """Salvataggio generale: il nome file corrisponde al nome variabile."""
    path = os.path.join(os.getcwd(), f'RESULTS/{fname}/{ext}/{folder}')
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        pd.json_normalize(data).to_csv(full_path, index=False)


if __name__ == "__main__":
    pass
