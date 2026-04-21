from . import *
from .emotiv_scaler import EmotivScaler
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

        self.emotivScaler = EmotivScaler()

    def calculate_raw_metrics(self, task_vars):
        """
        Calcola le metriche cognitive finali per un task.
        In questa fase produce SOLO variazioni raw (eventualmente smoothate).
        Robust scaling e normalizzazione [0,1] vengono applicate globalmente dopo.
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved = config['bands']
            ratios_involved = config['ratios']
            metric_data = []

            # 1) Estrazione raw variations
            self.extract_variations(metric_data, bands_involved, ratios_involved, task_vars)

            # 2) Smoothing
            self.smooth_variations(metric_data, bands_involved, ratios_involved)

            # 3) Clipping
            self.clip_variations(metric_data, bands_involved, ratios_involved)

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
                    'epoch_idx': epoch_vars['epoch_idx'],
                    'start_timestamp': epoch_vars['start_timestamp'],
                    'start_timestamp_rel': epoch_vars['start_timestamp_rel'],
                    'tmin': epoch_vars['tmin'],
                    'tmax': epoch_vars['tmax'],
                    **({'csv_counter': epoch_vars['csv_counter']} if 'csv_counter' in epoch_vars else {}),
                    **({'csv_timestamp': epoch_vars['csv_timestamp']} if 'csv_timestamp' in epoch_vars else {}),
                },
                'variations': {
                    'bp': bp_vars_extracted,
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

    def clip_variations(self, metric_data, bands_involved, ratios_involved):
        if cst.CLIP_DATA and len(metric_data) > 0 and not cst.GET_LOG_POWER:
            def apply_clipping(extract_path_func, assign_path_func, keys, channels):
                for key in keys:
                    for ch in channels:
                        raw_vals = [extract_path_func(e, key, ch) for e in metric_data]

                        if all(v is None for v in raw_vals) or all(pd.isna(v) for v in raw_vals):
                            continue

                        clipped = self._clip_data(pd.Series(raw_vals))

                        for idx, val in enumerate(clipped):
                            final = float(val) if not pd.isna(val) else np.nan
                            assign_path_func(metric_data[idx], key, ch, final)

            # 3.1 Smooth BP Variations
            apply_clipping(
                lambda e, k, c: e['variations']['bp'][k][c],
                lambda e, k, c, v: e['variations']['bp'][k].update({c: v}),
                bands_involved, ['T7', 'T8', 'avg']
            )

            # 3.2 Smooth Ratio Variations
            apply_clipping(
                lambda e, k, c: e['variations']['ratio'][k][c],
                lambda e, k, c, v: e['variations']['ratio'][k].update({c: v}),
                ratios_involved, ['T7', 'T8', 'avg']
            )


    ### Helper Methods ###

    @staticmethod
    def _smooth_data(data_series, window_size=cst.SMOOTH_WIN_LEN_EPOCS, smooth_mode=cst.SMOOTH_MODE):
        """
        Metodo interno per l'applicazione dei filtri di smoothing su una serie temporale (Pandas Series).
        Gestisce i valori mancanti (NaN) tramite interpolazione temporanea per evitare
        artefatti nei filtri di Scipy/Statsmodels, ripristinandoli alla fine.
        
        Args:
            data_series (pd.Series): Serie di dati da filtrare.
            window_size (int): Lunghezza della finestra di smoothing (in epoche).
            smooth_mode (str): Algoritmo da utilizzare ('sma', 'ema', 'median', 'savgol', 'lowess').
            
        Returns:
            pd.Series: Serie temporale filtrata.
        """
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
                smoothed = data_to_smooth.rolling(window=window_size, center=True, min_periods=1).mean()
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


    @staticmethod
    def _clip_data(data_series, min=0, max=100):
        """Clipping dei dati tra min e max."""

        if getattr(cst, "USE_STD_FOR_VARIATION", False):
            min = -cst.STD_LIM
            max = +cst.STD_LIM

        return data_series.clip(lower=min, upper=max)
