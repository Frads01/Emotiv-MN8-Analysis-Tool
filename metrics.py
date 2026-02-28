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
from typing import Optional, Union
import numpy as np
import pandas
import pandas as pd
from scipy.signal import medfilt, savgol_filter
from sklearn.preprocessing import Normalizer, MinMaxScaler, StandardScaler, RobustScaler
from statsmodels.nonparametric.smoothers_lowess import lowess
import CONSTANTS as cst


# -CLASSES-------------------------------------------------------------------


class EmotivScaler:
    """
    Scaler online che usa Welford's Algorithm + formula Emotiv corretta.
    """

    def __init__(self, n_std: float = 2.5):
        """
        Args:
            n_std: Numero di deviazioni standard per definire min/max
        """
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.n_std = n_std
        self.min_std = 1e-6  # Evita divisione per zero

    def update_and_scale(self, raw_value: float) -> float:
        """
        Aggiorna le statistiche e scala il valore usando la formula Emotiv.

        Returns:
            Valore scalato [0, 1] secondo le specifiche Emotiv
        """
        # 1. Welford's Algorithm
        self.count += 1
        delta = raw_value - self.mean
        self.mean += delta / self.count
        delta2 = raw_value - self.mean
        self.M2 += delta * delta2

        # 2. Calcola std (con protezione)
        if self.count < 2:
            std_dev = self.min_std
        else:
            variance = self.M2 / (self.count - 1)
            std_dev = math.sqrt(variance)
            if std_dev < self.min_std:
                std_dev = self.min_std

        # 3. Calcola min/max dinamici (come fa Emotiv)
        min_value = self.mean - self.n_std * std_dev
        max_value = self.mean + self.n_std * std_dev

        # 4. Parametri per la sigmoid
        average = (max_value + min_value) / 2.0  # = self.mean
        range_val = max_value - min_value

        # 5. Sigmoid con fattore 5.0 (specifiche Emotiv)
        z = -5.0 * (raw_value - average) / range_val
        scaled_value = 1.0 / (1.0 + math.exp(z))

        return scaled_value

    @property
    def min_value(self) -> Optional[float]:
        """Min value corrente"""
        if self.count < 2:
            return None
        std_dev = math.sqrt(self.M2 / (self.count - 1))
        return self.mean - self.n_std * std_dev

    @property
    def max_value(self) -> Optional[float]:
        """Max value corrente"""
        if self.count < 2:
            return None
        std_dev = math.sqrt(self.M2 / (self.count - 1))
        return self.mean + self.n_std * std_dev

    def __repr__(self):
        return (f"EmotivScaler(min={self.min_value}, max={self.max_value}, "
                f"average={self.average}, range={self.range})")


class Metrics:
    def __init__(self, bl_bp_stats, bl_ratio_stats):
        self.baseline_bandpower_data = bl_bp_stats
        self.baseline_ratio_data = bl_ratio_stats

        self.normalizer = Normalizer()
        self.standardizer = StandardScaler()
        self.minMaxScaler = MinMaxScaler(feature_range=(0, 1))
        self.robustScaler = RobustScaler()
        self.emotivScaler = EmotivScaler()

    def calculate_metrics(self, task_vars, task_ratios, emotiv_pm):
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
            self.extract_variations(
                bands_involved,
                metric_epoch_data,  # Extracted
                ratios_involved,
                task_ratios,
                task_vars)

            # --- 1.5. Interpolazione Dati Mancanti ---
            self._fill_and_interpolate_missing_epochs(
                bands_involved,
                metric_epoch_data,
                ratios_involved)

            # --- 2. Smooth Variations ---
            self.smooth_variations(
                bands_involved,
                metric_epoch_data,
                ratios_involved)

            # --- 3. Global Normalize ---
            self.normalize_variations(
                bands_involved,
                metric_epoch_data,
                ratios_involved)

            # --- 4. Final Output Construction ---
            final_metric_list = []
            for i, data in enumerate(metric_epoch_data):
                entry = {
                    **data['info'],
                    'variations': data['variations'],
                    'variations_normalized': data.get('variations_normalized', {}),
                    'ratios': data['ratios']
                }
                final_metric_list.append(entry)

            results[metric_key] = final_metric_list

        return results

    ### Main Methods ###

    def extract_variations(self, bands_involved, metric_epoch_data,
                           ratios_involved, task_ratios, task_vars):

        for epoch_vars, epoch_raw_ratios in zip(task_vars, task_ratios):

            # A. Extract BP Variations
            bp_vars_extracted = {}
            for band in bands_involved:
                bp_vars_extracted[band] = {
                    'T7': self._clip_data(epoch_vars['bp']['T7'].get(band)),
                    'T8': self._clip_data(epoch_vars['bp']['T8'].get(band))
                }

            # B. Extract Ratio Variations
            ratio_vars_extracted = {}
            for ratio in ratios_involved:
                ratio_vars_extracted[ratio] = {
                    'T7': self._clip_data(epoch_vars['ratio']['T7'].get(ratio)),
                    'T8': self._clip_data(epoch_vars['ratio']['T8'].get(ratio)),
                    'avg': self._clip_data(epoch_vars['ratio']['avg'].get(ratio))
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

    def _fill_and_interpolate_missing_epochs(self, bands_involved, metric_epoch_data, ratios_involved):
        if not metric_epoch_data:
            return

        indices = [e['info']['epoch_idx'] for e in metric_epoch_data]
        min_idx, max_idx = min(indices), max(indices)

        # Nessun gap presente
        if len(indices) == max_idx - min_idx + 1:
            return

        data_dict = {e['info']['epoch_idx']: e for e in metric_epoch_data}
        complete_data = []

        # Inserimento NaN per epoche mancanti
        for current_idx in range(min_idx, max_idx + 1):
            if current_idx in data_dict:
                complete_data.append(data_dict[current_idx])
            else:
                complete_data.append({
                    'info': {
                        'epoch_idx': current_idx,
                        'start_timestamp': np.nan,
                        'start_timestamp_rel': np.nan,
                        'tmin': np.nan,
                        'tmax': np.nan,
                    },
                    'variations': {
                        'bp': {b: {'T7': np.nan, 'T8': np.nan} for b in bands_involved},
                        'ratio': {r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan} for r in ratios_involved}
                    },
                    'ratios': {r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan} for r in ratios_involved}
                })

        # Aggiornamento lista inplace
        metric_epoch_data.clear()
        metric_epoch_data.extend(complete_data)

        # Interpolazione lineare dei metadati temporali (senza limite)
        info_df = pd.DataFrame([e['info'] for e in metric_epoch_data])
        info_df = info_df.interpolate(method='linear')
        for i, row in info_df.iterrows():
            metric_epoch_data[i]['info'].update({
                'start_timestamp': row['start_timestamp'],
                'start_timestamp_rel': row['start_timestamp_rel'],
                'tmin': row['tmin'],
                'tmax': row['tmax']
            })

        # Interpolazione delle metriche EEG
        def apply_interpolation(extract_path_func, assign_path_func, keys, channels):
            for key in keys:
                for ch in channels:
                    raw_vals = [extract_path_func(e, key, ch) for e in metric_epoch_data]
                    if all(pd.isna(v) for v in raw_vals): continue

                    series = pd.Series(raw_vals)
                    interpolated = series.interpolate(method='linear', limit=2)

                    for idx, val in enumerate(interpolated):
                        assign_path_func(metric_epoch_data[idx], key, ch, float(val) if not pd.isna(val) else np.nan)

        apply_interpolation(
            lambda e, k, c: e['variations']['bp'][k][c],
            lambda e, k, c, v: e['variations']['bp'][k].update({c: v}),
            bands_involved, ['T7', 'T8']
        )

        apply_interpolation(
            lambda e, k, c: e['variations']['ratio'][k][c],
            lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
            ratios_involved, ['T7', 'T8', 'avg']
        )

        apply_interpolation(
            lambda e, k, c: e['ratios'][k][c],
            lambda e, k, c, v: e['ratios'][k].update({c: v}),
            ratios_involved, ['T7', 'T8', 'avg']
        )

    def smooth_variations(self, bands_involved, metric_epoch_data, ratios_involved):
        if cst.SMOOTH_DATA and len(metric_epoch_data) > 0:
            def apply_smoothing(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_epoch_data]

                        if all(v is None for v in raw_vals) or all(pd.isna(v) for v in raw_vals): continue

                        smoothed = self._smooth_data(pd.Series(raw_vals))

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

    def normalize_variations(self, bands_involved, metric_epoch_data, ratios_involved):
        if cst.NORMALIZE_DATA and len(metric_epoch_data) > 0:
            def apply_normalization(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_epoch_data]

                        if all(v is None for v in raw_vals) or all(pd.isna(v) for v in raw_vals): continue

                        normalized = self._normalize_data(raw_vals)

                        for idx, val in enumerate(normalized):
                            final = float(val) if not pd.isna(val) else raw_vals[idx]
                            assign_path_func(metric_epoch_data[idx], key, ch, final)

            # 3.1 Smooth BP Variations
            apply_normalization(
                lambda e, k, c: e['variations']['bp'][k][c],
                lambda e, k, c, v: e['variations']['bp'][k].update({c: v}),
                bands_involved, ['T7', 'T8']
            )

            # 3.2 Smooth Ratio Variations
            apply_normalization(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ['T7', 'T8', 'avg']
            )

        return

    ### Helper Methods ###

    def _clip_data(self, val, minim=None, maxim=None):
        if cst.CLIP_DATA and val is not None and pd.isna(val).empty:
            if cst.CLIP_MIN_TO_ZERO:
                val = max(val, 0)
            elif minim is not None:
                val = max(val, minim)

            if maxim is not None:
                val = min(val, maxim)

        return val

    def _smooth_data(self, data_series, window_size=cst.SMOOTH_WIN_LEN, smooth_mode=cst.SMOOTH_MODE):
        """Apply smoothing to the data series."""
        if len(data_series) < window_size:
            return data_series  # Not enough data to smooth

        # Maschera dei NaN originali
        nan_mask = data_series.isna()

        # Interpolazione temporanea per il calcolo dei filtri Scipy/Statsmodels
        if nan_mask.any():
            # bfill e ffill gestiscono eventuali NaN ai bordi della serie
            data_to_smooth = data_series.interpolate(method='linear').bfill().ffill()
            if data_to_smooth.isna().all():
                return data_series
        else:
            data_to_smooth = data_series

        if smooth_mode == "median" or smooth_mode == "median":
            # SG e median richiedono finestra dispari
            if window_size % 2 == 0: window_size += 1

        match smooth_mode:
            case "sma":  # Simple Moving Average
                smoothed = data_to_smooth.rolling(window=window_size, center=True).mean()
            case "ema":  # Exponential Moving Average
                smoothed = data_to_smooth.ewm(span=window_size, adjust=False).mean()
            case "median":  # Median Filter
                smoothed_arr = medfilt(data_to_smooth.values, window_size)
                smoothed = pd.Series(smoothed_arr, index=data_to_smooth.index)
            case "sg":  # Savitzky-Golay
                smoothed_arr = savgol_filter(data_to_smooth.values, window_size, 3)
                smoothed = pd.Series(smoothed_arr, index=data_to_smooth.index)
            case "lowess":  # LOWESS
                smoothed_arr = lowess(data_to_smooth.values, np.arange(len(data_to_smooth)),
                                      frac=window_size / len(data_to_smooth), return_sorted=False)
                smoothed = pd.Series(smoothed_arr, index=data_to_smooth.index)
            case _:
                return data_series

        # Ripristino dei NaN nei segmenti originariamente vuoti
        smoothed.loc[nan_mask] = np.nan
        return smoothed

    def _normalize_data(self, data_series):
        # Crea un NUOVO scaler per ogni normalizzazione
        scaler = EmotivScaler(n_std=2.5)

        # Converti in Series se è una lista
        if not isinstance(data_series, pd.Series):
            data_series = pd.Series(data_series)

        # Array per memorizzare i valori scalati
        scaled_values = np.zeros(len(data_series))

        # Processa ogni valore sequenzialmente
        for i, raw_value in enumerate(data_series):
            # Salta valori NaN
            if pd.isna(raw_value):
                scaled_values[i] = np.nan
                continue

            scaled_values[i] = scaler.update_and_scale(raw_value)

        # Mantieni l'indice originale se presente
        return pd.Series(
            scaled_values,
            index=data_series.index,
            name=getattr(data_series, 'name', None)
        )


# ---------------------------------------------------------------------------


def load_emotiv_pm(path):
    emotiv_rec = pandas.read_csv(path, header=1)
    pm_columns = [col for col in emotiv_rec.columns if "PM." in col or "Timestamp" in col]
    pms = emotiv_rec[pm_columns].to_dict(orient='records')
    return pms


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
