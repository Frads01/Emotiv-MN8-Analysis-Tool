"""
EEG Indexes Calculation Module

Computes results and ratios
(Beta-Theta, Task Load Index, Engangement Index) from EEG data.

References:
- https://raphaelvallat.com/bandpower.html
- https://yasa-sleep.org/generated/yasa.bandpower.html
- https://www.academia.edu/79480233/Electroencephalogram_EEG_stress_analysis_on_beta_alpha_ratio_and_beta_theta_ratio
"""

import numpy as np
import pandas as pd
import json
import os
from scipy.signal import medfilt, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

import CONSTANTS as cst
from features import PSD, Variations


# -CLASSES-------------------------------------------------------------------


class Metrics:
    def __init__(self):
        self.normalizer_zo = lambda data: (data - np.min(data)) / (np.max(data) - np.min(data))
        self.standardizer = lambda data: (data - np.mean(data)) / np.std(data)

    def smooth_data(self, data_series, window_size=cst.SMOOTH_WIN_LEN, smooth_mode=cst.SMOOTH_MODE):
        """Apply smoothing to the data series."""
        if len(data_series) < window_size:
            return data_series # Not enough data to smooth

        match smooth_mode:
            case "sma":  # Simple Moving Average
                return data_series.rolling(window=window_size, center=True).mean()
            case "ema":  # Exponential Moving Average
                return data_series.ewm(span=window_size, adjust=False).mean()
            case "median":  # Median Filter
                smoothed = medfilt(data_series.values, window_size)
                return pd.Series(smoothed, index=data_series.index)
            case "sg":  # Savitzky-Golay
                if window_size % 2 == 0: window_size += 1 # SG richiede finestra dispari
                smoothed = savgol_filter(data_series.values, window_size, 3)
                return pd.Series(smoothed, index=data_series.index)
            case "lowess":  # LOWESS
                smoothed = lowess(data_series.values, np.arange(len(data_series)),
                                  frac=window_size / len(data_series), return_sorted=False)
                return pd.Series(smoothed, index=data_series.index)
            case _:
                return data_series

    def calculate_metrics(self, bl_bp_stats, bl_rat_stats, task_bp, task_ratios):
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            metric_label_upper = config['label'].upper().replace(" ", "_")
            bands_involved = config['bands']
            ratios_involved = config['ratios']

            metric_epoch_data = []

            # --- 1. Raw Data Collection ---
            for i in range(len(task_bp)):
                epoch_bp = task_bp[i]
                epoch_ratios = task_ratios[i]

                # Variations
                epoch_variations = {}
                for band in bands_involved:
                    baseline_vals = [
                        bl_bp_stats['T7'][band]['median'],
                        bl_bp_stats['T8'][band]['median']
                    ]
                    current_vals = [
                        epoch_bp['bandpower']['T7'][band],
                        epoch_bp['bandpower']['T8'][band]
                    ]

                    # Calculate variation using function in features.py
                    vars_res = Variations().calculate_variation(baseline_vals, current_vals)

                    # Assign results per channel
                    epoch_variations[band] = {
                        'T7': vars_res['T7'],
                        'T8': vars_res['T8']
                    }

                # B. Ratios
                epoch_sel_ratios = {}
                for r_key in ratios_involved:
                    # Check if the ratio exists in epoch_ratios
                    if r_key in epoch_ratios['ratios']:
                        epoch_sel_ratios[r_key] = epoch_ratios['ratios'][r_key].copy()
                    else:
                        # Fallback or empty if missing
                        epoch_sel_ratios[r_key] = {'T7': None, 'T8': None, 'avg': None}

                metric_epoch_data.append({
                    'info': {
                        'epoch_idx': epoch_bp['epoch_idx'],
                        'start_timestamp': epoch_bp['start_timestamp'],
                        'start_timestamp_rel': epoch_bp['start_timestamp_rel'],
                        'tmin': epoch_bp['tmin'],
                        'tmax': epoch_bp['tmax'],
                    },
                    'variations': epoch_variations,
                    'ratios': epoch_sel_ratios
                })

            # --- 2. Final Metric Calculation (Standardize -> Clip -> Smooth) ---
            primary_ratio_key = ratios_involved[0]
            raw_ratios_values = [e['ratios'][primary_ratio_key]['avg'] for e in metric_epoch_data]

            # Standardize
            if len(raw_ratios_values) > 1 and np.std(raw_ratios_values) != 0:
                mean_bl = bl_rat_stats["avg"][primary_ratio_key]["mean"]
                std_bl = bl_rat_stats["avg"][primary_ratio_key]["std"]
                standardized_values = (np.array(raw_ratios_values) - mean_bl) / std_bl
            else:
                standardized_values = np.zeros(len(raw_ratios_values))

            # Clip (0, 2)
            clipped_values = np.clip(standardized_values, 0, 2)

            # Smooth Metric
            if cst.SMOOTH_DATA and len(clipped_values) > 0:
                smoothed_metric = self.smooth_data(pd.Series(clipped_values))
                final_metric_values = []
                for idx, val in enumerate(smoothed_metric):
                     final_val = float(val) if not pd.isna(val) else clipped_values[idx]
                     final_metric_values.append(final_val)
                final_metric_values = np.array(final_metric_values)
            else:
                final_metric_values = clipped_values

            # --- 3. Smooth Variations and Ratios (Detailed Data) ---
            if cst.SMOOTH_DATA and len(metric_epoch_data) > 0:
                # A. Smooth Variations (Bands)
                for band in bands_involved:
                    for ch in ['T7', 'T8']:
                        # Extract series
                        raw_vals = [e['variations'][band][ch] for e in metric_epoch_data]
                        smoothed_vals = self.smooth_data(pd.Series(raw_vals))

                        # Reinsert smoothed values
                        for idx, val in enumerate(smoothed_vals):
                            # Handle post-smoothing NaN (e.g., SMA edges)
                            final_val = float(val) if not pd.isna(val) else raw_vals[idx]
                            metric_epoch_data[idx]['variations'][band][ch] = final_val

                # B. Smooth Ratios
                for r_key in ratios_involved:
                    for ch in ['T7', 'T8', 'avg']:
                        raw_vals = [e['ratios'][r_key][ch] for e in metric_epoch_data]
                        
                        # Skip smoothing if all values are None or if we don't have enough data
                        if all(v is None for v in raw_vals):
                            continue
                            
                        smoothed_vals = self.smooth_data(pd.Series(raw_vals))

                        for idx, val in enumerate(smoothed_vals):
                            final_val = float(val) if not pd.isna(val) else raw_vals[idx]
                            metric_epoch_data[idx]['ratios'][r_key][ch] = final_val

            # --- 4. Final Output Construction ---
            final_metric_list = []
            for i, data in enumerate(metric_epoch_data):
                entry = {
                    **data['info'],
                    metric_label_upper: float(final_metric_values[i]),
                    'variations': data['variations'],
                    'ratios': data['ratios']
                }
                final_metric_list.append(entry)

            results[metric_key] = final_metric_list

        return results


# ---------------------------------------------------------------------------


metrics = Metrics()
psd = PSD()


def save_data_to_file(fname, folder, var_name, data, ext='csv'):
    """General save: filename corresponds to variable name."""
    path = os.path.join(os.getcwd(), f'{fname}/RESULTS/{ext}/{folder}')
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        pd.json_normalize(data).to_csv(full_path, index=False)


if __name__ == "__main__":
    pass
