from . import *
from ..plotter import BasePlotter


class StdMetrics:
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
        Calcola le metriche cognitive finali per un task.
        In questa fase produce SOLO variazioni raw (eventualmente smoothate).
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved = config['bands']
            ratios_involved = config['ratios']
            metric_data = []

            # 1) Estrazione raw variations
            self.extract_variations(metric_data, bands_involved, ratios_involved, task_vars)

            # 2) Smooth se abilitato
            self.smooth_variations(metric_data, bands_involved, ratios_involved)

            # 3) Output raw-only
            raw_list = []
            for data in metric_data:
                info = data['info']
                bp_chans = list(data['variations']['bp'][bands_involved[0]].keys()) if bands_involved else []
                ratio_chans = list(data['variations']['ratio'][ratios_involved[0]].keys()) if ratios_involved else []
                raw_entry = {
                    **info,
                    'variations': {
                        'bp': {
                            band: {
                                ch: data['variations']['bp'][band][ch]
                                for ch in data['variations']['bp'][band]
                                if data['variations']['bp'][band].get(ch) is not None
                            }
                            for band in bands_involved
                        },
                        'ratio': {
                            ratio: {
                                ch: data['variations']['ratio'][ratio][ch]
                                for ch in data['variations']['ratio'][ratio]
                                if data['variations']['ratio'][ratio].get(ch) is not None
                            }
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
        """
        for epoch_vars in task_vars:
            bp_chans = list(epoch_vars['bp'].keys())
            ratio_chans = list(epoch_vars['ratio'].keys())

            bp_vars_extracted = {}
            for band in bands_involved:
                bp_vars_extracted[band] = {
                    ch: epoch_vars['bp'][ch].get(band)
                    for ch in bp_chans
                    if epoch_vars['bp'][ch].get(band) is not None
                }

            ratio_vars_extracted = {}
            for ratio in ratios_involved:
                ratio_vars_extracted[ratio] = {
                    ch: epoch_vars['ratio'][ch].get(ratio)
                    for ch in ratio_chans
                    if epoch_vars['ratio'][ch].get(ratio) is not None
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
        Applica lo smoothing alle variazioni sui canali presenti nei dati.
        """
        if cst.SMOOTH_DATA and len(metric_data) > 0:
            bp_chans = list(metric_data[0]['variations']['bp'][bands_involved[0]].keys()) if bands_involved else []
            ratio_chans = list(metric_data[0]['variations']['ratio'][ratios_involved[0]].keys()) if ratios_involved else []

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
                bands_involved, bp_chans
            )

            # 3.2 Smooth Ratio Variations
            apply_smoothing(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ratio_chans
            )

    ### Helper Methods ###

    @staticmethod
    def _smooth_data(data_series, window_size=None, smooth_mode=None):
        """
        Applica smoothing su Pandas Series.
        """

        if window_size is None:
            window_size = getattr(cst, "FILTER_WINLEN_EPOCH", 1)
        if smooth_mode is None:
            smooth_mode = getattr(cst, "FILTER_TYPE", "median")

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
            if smooth_mode == "savgol":
                # Savitzky-Golay richiede una finestra dispari.
                # Il filtro mediano di scipy.ndimage accetta anche finestre pari:
                # lo lasciamo invariato per rispettare la durata richiesta in secondi.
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
                    series_s = pd.Series(data_series, dtype=float)
                    smoothed = series_s.rolling(window=window_size, center=True, min_periods=1).median()

                case "savgol":
                    smoothed = savgol_filter(data_to_smooth, window_size, getattr(cst, "SAVGOL_DEGREE", 2),
                                             mode='constant', cval=0.0)

                case "lowess":
                    smoothed = lowess(data_to_smooth, np.arange(len(data_to_smooth)),
                                      frac=window_size / len(data_to_smooth), return_sorted=False)

                case "hampel":
                    n_sigmas = getattr(cst, "HAMPEL_SIGMAS", 3.0)
                    series_s = pd.Series(data_to_smooth)
                    rolling_median = series_s.rolling(window=window_size, center=True, min_periods=1).median()
                    rolling_mad = (series_s - rolling_median).abs().rolling(window=window_size, center=True, min_periods=1).median()
                    threshold = n_sigmas * 1.4826 * rolling_mad
                    difference = (series_s - rolling_median).abs()
                    outliers = (difference > threshold) & (rolling_mad > 1e-12)
                    smoothed_s = series_s.copy()
                    smoothed_s[outliers] = rolling_median[outliers]
                    smoothed = smoothed_s.to_numpy()

                case _:
                    smoothed = data_to_smooth

            # Converte l'output di numpy in Series per consentire l'uso di .loc
            if isinstance(smoothed, np.ndarray):
                smoothed = pd.Series(smoothed, index=data_series.index)
        # Ripristino dei NaN nei segmenti originariamente vuoti
        smoothed.loc[nan_mask] = np.nan
        return smoothed
