"""Cognitive metric extraction and smoothing utilities."""

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import lfilter, lfilter_zi, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

from .. import CONSTANTS as cst


class StdMetrics:
    """Extract configured cognitive metric inputs from baseline-normalized data."""

    def __init__(self, bl_bp_stats, bl_ratio_stats):
        """
        Inizializza l'oggetto StdMetrics con le statistiche della baseline.
        
        Args:
            bl_bp_stats (dict): Statistiche della potenza di banda (BP) in baseline.
            bl_ratio_stats (dict): Statistiche dei ratio in baseline.
        """
        self.baseline_bandpower_stats = bl_bp_stats
        self.baseline_ratio_stats = bl_ratio_stats

    def calculate_raw_metrics(self, task_vars):
        """
        Estrae le variazioni raw necessarie per ogni metrica configurata.

        Lo smoothing globale e la normalizzazione vengono applicati in
        `modules.metrics.utils.apply_global_processing_pipeline`.
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved = config['bands']
            ratios_involved = config['ratios']
            metric_data = []

            # 1) Estrazione raw variations
            self.extract_variations(metric_data, bands_involved, ratios_involved, task_vars)

            # 3) Output raw-only
            raw_list = []
            for data in metric_data:
                info = data['info']
                raw_entry = {
                    **info,
                    'variations': {
                        'bp': {
                            band: {ch: data['variations']['bp'][band].get(ch) for ch in ['T7', 'T8', 'avg']}
                            for band in bands_involved
                        },
                        'ratio': {
                            ratio: {ch: data['variations']['ratio'][ratio].get(ch) for ch in ['T7', 'T8', 'avg']}
                            for ratio in ratios_involved
                        },
                    }
                }
                raw_list.append(raw_entry)

            results[metric_key] = raw_list

        return results


    ### Main Methods ###


    def extract_variations(self, metric_data, bands_involved,
                           ratios_involved, task_vars):
        """
        Estrae le variazioni rilevanti per una metrica cognitiva dai dati del task.
        
        Args:
            metric_data (list): Lista in cui appendere i dati estratti.
            bands_involved (list): Bande richieste dalla metrica.
            ratios_involved (list): Ratio richiesti dalla metrica.
            task_vars (list): Variazioni calcolate per tutte le bande/ratio.
        """

        for epoch_vars in task_vars:

            # A. Extract BP Variations + livello discreto z-baseline
            bp_vars_extracted = {}
            for band in bands_involved:
                t7_val = epoch_vars['bp']['T7'].get(band)
                t8_val = epoch_vars['bp']['T8'].get(band)
                avg_val = epoch_vars['bp']['avg'].get(band)
                bp_vars_extracted[band] = {
                    'T7':       t7_val,
                    'T8':       t8_val,
                    'avg':      avg_val,
                }

            # B. Extract Ratio Variations + livello discreto z-baseline
            ratio_vars_extracted = {}
            for ratio in ratios_involved:
                t7_val  = epoch_vars['ratio']['T7'].get(ratio)
                t8_val  = epoch_vars['ratio']['T8'].get(ratio)
                avg_val = epoch_vars['ratio']['avg'].get(ratio)
                ratio_vars_extracted[ratio] = {
                    'T7':        t7_val,
                    'T8':        t8_val,
                    'avg':       avg_val,
                }

            metric_data.append({
                'info': {
                    'epoch_idx':           epoch_vars['epoch_idx'],
                    'start_timestamp':     epoch_vars['start_timestamp'],
                    'start_timestamp_rel': epoch_vars['start_timestamp_rel'],
                    **({'tmin': epoch_vars['tmin']} if 'tmin' in epoch_vars else {}),
                    **({'tmax': epoch_vars['tmax']} if 'tmax' in epoch_vars else {}),
                    **({'csv_counter':   epoch_vars['csv_counter']}   if 'csv_counter'   in epoch_vars else {}),
                    **({'csv_timestamp': epoch_vars['csv_timestamp']} if 'csv_timestamp' in epoch_vars else {}),
                },
                'variations': {
                    'bp':    bp_vars_extracted,
                    'ratio': ratio_vars_extracted
                }
            })

    def smooth_variations(self, metric_data, bands_involved, ratios_involved):
        """
        Applica lo smoothing (SMA, EMA, Median, SavGol o Lowess) alle variazioni.
        Il metodo di smoothing è configurato in CONSTANTS.py.

        Args:
            metric_data (list): Dati della metrica per epoca.
            bands_involved (list): Bande da filtrare.
            ratios_involved (list): Ratio da filtrare.
        """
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
                bands_involved, ['T7', 'T8', 'avg']
            )

            # 3.2 Smooth Ratio Variations
            apply_smoothing(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ['T7', 'T8', 'avg']
            )

    ### Helper Methods ###

    @staticmethod
    def _smooth_data(data_series, window_size=cst.FILTER_WINLEN_EPOCH, smooth_mode=cst.FILTER_TYPE):
        """
        Applica smoothing su Pandas Series, gestendo i NaN tramite interpolazione
        temporanea prima dell'applicazione dei filtri o dell'SSA.
        
        Args:
            data_series (pd.Series): Serie di dati da filtrare.
            window_size (int): Lunghezza della finestra di smoothing (in epoche).
            smooth_mode (str): Algoritmo da utilizzare ('sma', 'ema', 'median', 'savgol', 'lowess').
            
        Returns:
            pd.Series: Serie temporale filtrata.
        """
        smooth_type = getattr(cst, "SMOOTH_TYPE", "filter").lower()

        smoothed = None

        if smooth_type == "filter":
            if len(data_series) < window_size:
                return data_series  # Not enough data to smooth
        elif smooth_type == "ssa":
            if len(data_series) < 2:
                return data_series

        # Maschera dei NaN originali
        nan_mask = data_series.isna()

        # Interpolazione pre-filtro
        if nan_mask.any():
            data_to_smooth = data_series.interpolate(method='linear').fillna(0.0)
            if data_to_smooth.isna().all():
                return data_series
        else:
            data_to_smooth = data_series

        if smooth_type == "ssa":
            try:
                y = data_to_smooth.values
                N = len(y)
                ssa_components = getattr(cst, "SSA_DEGREE", 1)
                L = max(2, min(N // 6, 8))
                if N >= L:
                    K = N - L + 1
                    X = np.column_stack([y[i:i+L] for i in range(K)])
                    U, s, Vt = np.linalg.svd(X, full_matrices=False)
                    recon = np.zeros((L, K))
                    for i in range(min(ssa_components, len(s))):
                        recon += s[i] * np.outer(U[:, i], Vt[i, :])
                    X0 = recon
                    g = np.zeros(N)
                    count = np.zeros(N)
                    for i in range(L):
                        for j in range(K):
                            g[i + j] += X0[i, j]
                            count[i + j] += 1
                    smoothed_arr = g / count
                else:
                    smoothed_arr = y
                smoothed = pd.Series(smoothed_arr, index=data_series.index)
            except Exception as e:
                print(f"[Smoothing SSA Error] {e}")
                smoothed = data_series.copy()
        else:
            if smooth_mode == "median" or smooth_mode == "savgol":
                # SG e median richiedono finestra dispari
                if window_size % 2 == 0:
                    window_size += 1

            match smooth_mode:
                case "sma":
                    # uniform_filter1d con mode='nearest' gestisce i bordi in modo analogo a min_periods=1
                    smoothed = uniform_filter1d(data_to_smooth, size=window_size, mode='nearest')

                case "ema":
                    alpha = 2 / (window_size + 1)
                    b, a = [alpha], [1, -(1 - alpha)]
                    # lfilter_zi inizializza il filtro replicando il comportamento di adjust=False
                    zi = lfilter_zi(b, a) * data_to_smooth[0]
                    smoothed, _ = lfilter(b, a, data_to_smooth, zi=zi)

                case "ewma":
                    alpha = getattr(cst, "EWMA_ALPHA", 0.3)
                    b, a = [alpha], [1, -(1 - alpha)]
                    zi = lfilter_zi(b, a) * data_to_smooth[0]
                    smoothed, _ = lfilter(b, a, data_to_smooth, zi=zi)

                case "median":
                    smoothed = median_filter(data_to_smooth, size=window_size, mode='reflect')

                case "savgol":
                    smoothed = savgol_filter(data_to_smooth, window_size, getattr(cst, "SAVGOL_DEGREE", 2),
                                             mode='constant', cval=0.0)

                case "lowess":
                    smoothed = lowess(data_to_smooth, np.arange(len(data_to_smooth)),
                                      frac=window_size / len(data_to_smooth), return_sorted=False)

                case _:
                    smoothed = data_to_smooth

            # Converte l'output di numpy in Series per consentire l'uso di .loc
            if isinstance(smoothed, np.ndarray):
                smoothed = pd.Series(smoothed, index=data_series.index)

        # Ripristino dei NaN nei segmenti originariamente vuoti
        smoothed.loc[nan_mask] = np.nan
        return smoothed
