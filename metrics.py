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
from typing import Optional, Union, Any
import numpy as np
import pandas
import pandas as pd
from scipy.signal import medfilt, savgol_filter
from sklearn.preprocessing import Normalizer, MinMaxScaler, StandardScaler, RobustScaler
from statsmodels.nonparametric.smoothers_lowess import lowess
import CONSTANTS as cst
from CONSTANTS import SAVGOL_DEGREE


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
                f"average={self.mean}, range={self.max_value - self.min_value if self.max_value else 0})")


class Metrics:
    def __init__(self, bl_bp_stats, bl_ratio_stats, bl_entropy_stats):
        self.baseline_bandpower_data = bl_bp_stats
        self.baseline_ratio_data = bl_ratio_stats
        self.baseline_entropy_data = bl_entropy_stats

        self.normalizer = Normalizer()
        self.standardizer = StandardScaler()
        self.minMaxScaler = MinMaxScaler(feature_range=(0, 1))
        self.robustScaler = RobustScaler()
        self.emotivScaler = EmotivScaler()

    def calculate_metrics(self, task_vars, task_bp, task_ratios, task_entropy, emotiv_pm=None):
        """
        Calcola le metriche finali, includendo le variazioni per bande e ratio.
        Richiede baseline_ratio_stats per la standardizzazione.
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved = config['bands']
            ratios_involved = config['ratios']
            metric_data = []

            # --- 1. Raw Data & Variations Collection ---
            self.extract_variations(
                metric_data,
                bands_involved,
                ratios_involved,
                task_vars)

            # --- 2. Smooth Variations ---
            self.smooth_variations(
                metric_data,
                bands_involved,
                ratios_involved)

            # --- 3. Global Normalize ---
            self.normalize_variations(
                metric_data,
                bands_involved,
                ratios_involved)

            # --- 4. Plot Intermediate Results ---
            self.plot_single_data(metric_data, metric_key, bands_involved, ratios_involved)

            # --- 5. Final Output Construction ---
            final_metric_list = []
            for i, data in enumerate(metric_data):
                entry = {
                    **data['info'],
                    'variations': data['variations'],
                }
                final_metric_list.append(entry)

            results[metric_key] = final_metric_list

        return results

    def plot_single_data(self, metric_data: list[Any], metric_key: str,
                         bands_involved: list[str] | str, ratios_involved: list[str] | str,
                         fill_rejected: bool = True):
        from plotter import BasePlotter
        plotter = BasePlotter()

        # Ricostruisci i dati nel formato atteso dal plotter
        processed_bp = []
        processed_ratios = []
        processed_entropy = []

        for epoch in metric_data:
            # 1. Variazioni Bandpower
            bp_entry = {
                **epoch['info'],
                'bandpower': {
                    'T7': {},
                    'T8': {}
                }
            }

            for band in bands_involved:
                if band in epoch['variations']['bp']:
                    bp_entry['bandpower']['T7'][band] = epoch['variations']['bp'][band]['T7']
                    bp_entry['bandpower']['T8'][band] = epoch['variations']['bp'][band]['T8']

            processed_bp.append(bp_entry)

            # 2. Variazioni Ratio
            ratio_entry = {
                **epoch['info'],
                'ratios': {}
            }

            for ratio in ratios_involved:
                if ratio in epoch['variations']['ratio']:
                    ratio_entry['ratios'][ratio] = epoch['variations']['ratio'][ratio]

            processed_ratios.append(ratio_entry)

            # 3. Variazioni Entropia
            entropy_entry = {
                **epoch['info'],
                'spectral_entropy': {
                    'T7': epoch['variations']['entropy']['T7'],
                    'T8': epoch['variations']['entropy']['T8']
                }
            }

            processed_entropy.append(entropy_entry)

        # Plot delle variazioni usando un unico metodo
        plotter.plot_variations(
            bp_results=processed_bp if processed_bp else None,
            ratio_results=processed_ratios if processed_ratios else None,
            entropy_results=processed_entropy if processed_entropy else None,
            task_name=f"{metric_key}_processed",
            bands_filter=bands_involved,
            ratios_filter=ratios_involved
        )

    ### Main Methods ###

    def extract_variations(self, metric_data, bands_involved,
                           ratios_involved, task_vars):

        for epoch_vars in task_vars:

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

            # C. Extract Entropy Variations
            entropy_vars_extracted = {
                'T7': self._clip_data(epoch_vars['entropy'].get('T7')),
                'T8': self._clip_data(epoch_vars['entropy'].get('T8'))
            }

            metric_data.append({
                'info': {
                    'epoch_idx': epoch_vars['epoch_idx'],
                    'start_timestamp': epoch_vars['start_timestamp'],
                    'start_timestamp_rel': epoch_vars['start_timestamp_rel'],
                    'tmin': epoch_vars['tmin'],
                    'tmax': epoch_vars['tmax'],
                },
                'variations': {
                    'bp': bp_vars_extracted,
                    'ratio': ratio_vars_extracted,
                    'entropy': entropy_vars_extracted
                }
            })

    def smooth_variations(self, metric_data, bands_involved, ratios_involved):
        if cst.SMOOTH_DATA and len(metric_data) > 0:
            def apply_smoothing(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_data]

                        if all(v is None for v in raw_vals) or all(pd.isna(v) for v in raw_vals):
                            continue

                        smoothed = self._smooth_data(pd.Series(raw_vals))

                        for idx, val in enumerate(smoothed):
                            final = float(val) if not pd.isna(val) else np.nan
                            assign_path_func(metric_data[idx], key, ch, final)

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

            # 3.3 Smooth Entropy Variations
            apply_smoothing(
                lambda e, k, c: e['variations']['entropy'][c],
                lambda e, k, c, v: e['variations']['entropy'].update({c: v}),
                ['entropy'], ['T7', 'T8']
            )

    def normalize_variations(self, metric_data, bands_involved, ratios_involved):
        if cst.NORMALIZE_DATA and len(metric_data) > 0:
            def apply_normalization(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_data]

                        if all(v is None for v in raw_vals) or all(pd.isna(v) for v in raw_vals):
                            continue

                        normalized = self._normalize_data(raw_vals)

                        for idx, val in enumerate(normalized):
                            final = float(val) if not pd.isna(val) else np.nan
                            assign_path_func(metric_data[idx], key, ch, final)

            # 4.1 Normalize BP Variations
            apply_normalization(
                lambda e, k, c: e['variations']['bp'][k][c],
                lambda e, k, c, v: e['variations']['bp'][k].update({c: v}),
                bands_involved, ['T7', 'T8']
            )

            # 4.2 Normalize Ratio Variations
            apply_normalization(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ['T7', 'T8', 'avg']
            )

            # 4.3 Normalize Entropy Variations
            apply_normalization(
                lambda e, k, c: e['variations']['entropy'][c],
                lambda e, k, c, v: e['variations']['entropy'].update({c: v}),
                ['entropy'], ['T7', 'T8']
            )

    ### Helper Methods ###


    def _clip_data(self, val, minim=None, maxim=None):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return val

        if cst.CLIP_DATA:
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

        if smooth_mode == "median" or smooth_mode == "savgol":
            # SG e median richiedono finestra dispari
            if window_size % 2 == 0:
                window_size += 1

        match smooth_mode:
            case "sma":  # Simple Moving Average
                smoothed = data_to_smooth.rolling(window=window_size, center=True).mean()
            case "ema":  # Exponential Moving Average
                smoothed = data_to_smooth.ewm(span=window_size, adjust=False).mean()
            case "median":  # Median Filter
                smoothed_arr = medfilt(data_to_smooth.values, window_size)
                smoothed = pd.Series(smoothed_arr, index=data_to_smooth.index)
            case "savgol":  # Savitzky-Golay
                smoothed_arr = savgol_filter(data_to_smooth.values, window_size, getattr(cst, "SAVGOL_DEGREE", 2))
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

    def _normalize_data(self, data_series, norm_mode=cst.NORM_MODE):
        """
        Applica normalizzazione alla serie di dati.

        Args:
            data_series: Serie di dati da normalizzare (pd.Series o lista)
            norm_mode: Modalità di normalizzazione ("standard", "minMax", "robust", "emotiv")

        Returns:
            pd.Series normalizzata con stesso indice e NaN preservati
        """
        # Converti in Series se è una lista
        if not isinstance(data_series, pd.Series):
            data_series = pd.Series(data_series)

        # Maschera dei NaN originali
        nan_mask = data_series.isna()

        # Array per memorizzare i valori scalati
        scaled_values = np.zeros(len(data_series))

        # Identifica i valori validi (non-NaN)
        valid_mask = ~nan_mask
        valid_data = data_series[valid_mask].values

        # Se non ci sono dati validi, ritorna la serie originale
        if len(valid_data) == 0:
            return data_series

        match norm_mode:
            case "standard":  # StandardScaler
                valid_data_2d = valid_data.reshape(-1, 1)
                self.standardizer.fit(valid_data_2d)
                scaled_valid = self.standardizer.transform(valid_data_2d).flatten()

            case "minMax":  # MinMaxScaler [0, 1]
                valid_data_2d = valid_data.reshape(-1, 1)
                self.minMaxScaler.fit(valid_data_2d)
                scaled_valid = self.minMaxScaler.transform(valid_data_2d).flatten()

            case "robust":  # RobustScaler
                valid_data_2d = valid_data.reshape(-1, 1)
                self.robustScaler.fit(valid_data_2d)
                scaled_valid = self.robustScaler.transform(valid_data_2d).flatten()

            case "emotiv":  # EmotivScaler (online algorithm)
                scaler = EmotivScaler(n_std=2.5)
                scaled_valid = np.array([scaler.update_and_scale(val) for val in valid_data])

            case _:  # Default: nessuna normalizzazione
                scaled_valid = valid_data

        # Assegna i valori scalati mantenendo i NaN originali
        scaled_values[valid_mask] = scaled_valid
        scaled_values[~valid_mask] = np.nan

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