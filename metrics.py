"""
EEG Indexes Calculation Module

Computes results and ratios
(Beta-Theta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://www.academia.edu/79480233/Electroencephalogram_EEG_stress_analysis_on_beta_alpha_ratio_and_beta_theta_ratio
"""

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import medfilt, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

import CONSTANTS as cst
from features import PSD


# -CLASSES-------------------------------------------------------------------


class EmotivScaler:
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.min_std = 1.0

    def update_and_scale(self, raw_value):
        """
        Accetta un nuovo valore raw, aggiorna le statistiche interne
        e restituisce il valore scalato (0-1).
        """
        self.count += 1

        # Welford's Algorithm - Dynamic mean and variance
        delta = raw_value - self.mean
        self.mean += delta / self.count
        delta2 = raw_value - self.mean
        self.M2 += delta * delta2

        if self.count < 2:
            std_dev = self.min_std
        else:
            variance = self.M2 / (self.count - 1)
            std_dev = math.sqrt(variance)
            if std_dev < 1e-6: std_dev = self.min_std

        # 2. Standardization - Z-Score
        z_score = (raw_value - self.mean) / std_dev

        # 3. Scaling Logistico (Sigmoide)
        scaled_value = 1 / (1 + math.exp(-z_score))

        return scaled_value


class Metrics:
    def __init__(self):
        self.normalizer_zo = lambda data: (data - np.min(data)) / (np.max(data) - np.min(data))
        self.standardizer = lambda data: (data - np.mean(data)) / np.std(data)

    def smooth_data(self, data_series, window_size=cst.SMOOTH_WIN_LEN, smooth_mode=cst.SMOOTH_MODE):
        """Apply smoothing to the data series."""
        if len(data_series) < window_size:
            return data_series  # Not enough data to smooth

        match smooth_mode:
            case "sma":  # Simple Moving Average
                return data_series.rolling(window=window_size, center=True).mean()
            case "ema":  # Exponential Moving Average
                return data_series.ewm(span=window_size, adjust=False).mean()
            case "median":  # Median Filter
                if window_size % 2 == 0: window_size += 1  # median richiede finestra dispari
                smoothed = medfilt(data_series.values, window_size)
                return pd.Series(smoothed, index=data_series.index)
            case "sg":  # Savitzky-Golay
                if window_size % 2 == 0: window_size += 1  # SG richiede finestra dispari
                smoothed = savgol_filter(data_series.values, window_size, 3)
                return pd.Series(smoothed, index=data_series.index)
            case "lowess":  # LOWESS
                smoothed = lowess(data_series.values, np.arange(len(data_series)),
                                  frac=window_size / len(data_series), return_sorted=False)
                return pd.Series(smoothed, index=data_series.index)
            case _:
                return data_series

    def calculate_metrics(self, task_vars, task_ratios, baseline_ratio_stats):
        """
        Calcola le metriche finali, includendo le variazioni per bande e ratio.
        Richiede baseline_ratio_stats per la standardizzazione.
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved = config['bands']
            ratios_involved = config['ratios']
            metric_epoch_data = []

            # --- 1. Raw Data & Variations Collection ---
            self.extract_vars_and_raw_ratios(
                bands_involved,
                metric_epoch_data,
                ratios_involved,
                task_ratios,
                task_vars)

            # --- 2. Smooth Variations ---
            self.smooth_variations(
                bands_involved,
                metric_epoch_data,
                ratios_involved)

            # --- 3. Final Output Construction ---
            final_metric_list = []
            for i, data in enumerate(metric_epoch_data):
                entry = {
                    **data['info'],
                    'variations': data['variations'],
                    'ratios': data['ratios']
                }
                final_metric_list.append(entry)

            results[metric_key] = final_metric_list

        return results

    def smooth_variations(self, bands_involved: list[str] | str, metric_epoch_data: list[Any], ratios_involved: list[str] | str):
        if cst.SMOOTH_DATA and len(metric_epoch_data) > 0:
            # Helper funct for smoothing
            def apply_smoothing(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_epoch_data]

                        if all(v is None for v in raw_vals): continue

                        smoothed = self.smooth_data(pd.Series(raw_vals))

                        for idx, val in enumerate(smoothed):
                            final = float(val) if not pd.isna(val) else raw_vals[idx]
                            assign_path_func(metric_epoch_data[idx], key, ch, final)

            # 3.1 Smooth BP Variations
            apply_smoothing(
                lambda e, k, c: e['variations']['bp'][k][c],
                lambda e, k, c, v: e['variations']['bp'][k].update({c: v}),
                bands_involved, ['T7', 'T8']
            )

            # 3.2 Smooth Ratio Variations
            apply_smoothing(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ['T7', 'T8', 'avg']
            )

    def extract_vars_and_raw_ratios(self, bands_involved: list[str] | str, metric_epoch_data: list[Any],
                                    ratios_involved: list[str] | str, task_ratios, task_vars):

        # Helper to clamp values only if config requires it
        def _apply_limit(val):
            if cst.ZERO_NEGATIVE_VALUES and val is not None:
                return np.maximum(val, 0)
            return val

        for epoch_vars, epoch_raw_ratios in zip(task_vars, task_ratios):

            # A. Extract BP Variations
            bp_vars_extracted = {}
            for band in bands_involved:
                bp_vars_extracted[band] = {
                    'T7': _apply_limit(epoch_vars['bp']['T7'].get(band)),
                    'T8': _apply_limit(epoch_vars['bp']['T8'].get(band))
                }

            # B. Extract Ratio Variations
            ratio_vars_extracted = {}
            for ratio in ratios_involved:
                ratio_vars_extracted[ratio] = {
                    'T7': _apply_limit(epoch_vars['ratio']['T7'].get(ratio)),
                    'T8': _apply_limit(epoch_vars['ratio']['T8'].get(ratio)),
                    'avg': _apply_limit(epoch_vars['ratio']['avg'].get(ratio))
                }

            raw_ratios_extracted = {}
            for ratio in ratios_involved:
                if ratio in epoch_raw_ratios['ratios']:
                    raw_ratios_extracted[ratio] = epoch_raw_ratios['ratios'][ratio].copy()
                else:
                    raw_ratios_extracted[ratio] = {'T7': None, 'T8': None, 'avg': None}

            metric_epoch_data.append({
                'info': {
                    'epoch_idx': epoch_vars['epoch_idx'],
                    'start_timestamp': epoch_vars['start_timestamp'],
                    'start_timestamp_rel': epoch_vars['start_timestamp_rel'],
                    'tmin': epoch_vars['tmin'],
                    'tmax': epoch_vars['tmax'],
                },
                'variations': {
                    'bp': bp_vars_extracted,
                    'ratio': ratio_vars_extracted
                },
                'ratios': raw_ratios_extracted
            })

# ---------------------------------------------------------------------------


metrics = Metrics()
psd = PSD()


def save_data_to_file(fname, folder, var_name, data, ext='csv'):
    """General save: filename corresponds to variable name."""
    path = os.path.join(os.getcwd(), f'{fname}/ANALYSIS_RES/{folder}')
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        pd.json_normalize(data).to_csv(full_path, index=False)


if __name__ == "__main__":
    pass
