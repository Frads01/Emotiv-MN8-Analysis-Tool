from . import *
from .emotiv_scaler import EmotivScaler
from ..plotter import BasePlotter


class StdMetrics:
    def __init__(self, bl_bp_stats, bl_ratio_stats):
        self.baseline_bandpower_data = bl_bp_stats
        self.baseline_ratio_data = bl_ratio_stats

        self.emotivScaler = EmotivScaler()  # usato per compare_with_emotiv_metric

    def calculate_metrics(self, task_vars, task_vars_stats, task_bp, task_ratios, emotiv_pm=None):
        """
        Calcola le metriche finali producendo DUE strutture dati distinte per metrica:

        1. `<key>`      → variazioni robust-scaled sulla baseline:
                          x_robust = clip((x - bl_median) / bl_iqr, -3, 3)
                          Valore 0.0 = mediana baseline, ±0.5 = quartili baseline.
                          Unità: multipli di IQR_baseline (robusto, asimmetria-safe).

        2. `<key>_norm` → variazioni robust-scaled poi mappate su [0, 1]:
                          x_01 = (x_robust + 3) / 6
                          Valore 0.5 = mediana baseline.
                          Confrontabile con Emotiv PM scaled e output reti.

        Returns
        -------
        dict con chiavi '<metric_key>' (robust) e '<metric_key>_norm' ([0,1])
        """
        results = {}

        for metric_key, config in cst.METRICS_CONFIG.items():
            bands_involved  = config['bands']
            ratios_involved = config['ratios']
            metric_data     = []

            # --- 1. Raccolta variazioni % change grezze ---
            self.extract_variations(metric_data, bands_involved,
                                    ratios_involved, task_vars)

            # --- 2. Smoothing (su valori % change) ---
            self.smooth_variations(metric_data, bands_involved, ratios_involved)

            # --- 3. Scaling: robust (IS_ROBUST_SCALING=True) o % change grezzo (False)
            if getattr(cst, 'IS_ROBUST_SCALING', False):
                self.robust_scale_variations(metric_data, bands_involved, ratios_involved, task_vars_stats)

            # --- 4. Normalizzazione [0,1] per-task
            self.normalize_to_01(metric_data, bands_involved, ratios_involved,
                                 task_vars_stats, use_robust=getattr(cst, 'IS_ROBUST_SCALING', False))

            # --- 5. Plot ---
            self.plot_single_data(metric_data, metric_key,
                                  bands_involved, ratios_involved)

            # --- 6. Costruzione output separati ---
            scaled_list = []
            norm_list   = []

            for data in metric_data:
                info = data['info']

                # Output 1: robust-scaled (unità IQR_baseline)
                _key = '_robust' if getattr(cst, 'IS_ROBUST_SCALING', False) else ''
                scaled_entry = {**info, 'variations': {
                    'bp': {
                        band: {ch: data['variations']['bp'][band].get(f'{ch}{_key}' if _key else ch)
                               for ch in ['T7', 'T8']}
                        for band in bands_involved
                    },
                    'ratio': {
                        ratio: {ch: data['variations']['ratio'][ratio].get(f'{ch}{_key}' if _key else ch)
                                for ch in ['T7', 'T8', 'avg']}
                        for ratio in ratios_involved
                    },
                }}
                scaled_list.append(scaled_entry)

                # Output 2: normalizzato [0,1]
                norm_entry = {**info, 'variations': {
                    'bp': {
                        band: {ch: data['variations']['bp'][band].get(f'{ch}_norm')
                               for ch in ['T7', 'T8']}
                        for band in bands_involved
                    },
                    'ratio': {
                        ratio: {ch: data['variations']['ratio'][ratio].get(f'{ch}_norm')
                                for ch in ['T7', 'T8', 'avg']}
                        for ratio in ratios_involved
                    },
                }}
                norm_list.append(norm_entry)

            results[metric_key]           = scaled_list  # robust-scaled
            results[f"{metric_key}_norm"] = norm_list    # [0, 1]

        return results

    def plot_single_data(self, metric_data: list[Any], metric_key: str,
                         bands_involved: list[str] | str, ratios_involved: list[str] | str,
                         fill_rejected: bool = True):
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

        # Plot delle variazioni usando un unico metodo
        plotter.plot_variations(
            bp_results=processed_bp if processed_bp else None,
            ratio_results=processed_ratios if processed_ratios else None,
            task_name=f"{metric_key}_processed",
            bands_filter=bands_involved,
            ratios_filter=ratios_involved
        )

    ### Main Methods ###

    def extract_variations(self, metric_data, bands_involved,
                           ratios_involved, task_vars):

        for epoch_vars in task_vars:

            # A. Extract BP Variations + livello discreto z-baseline
            bp_vars_extracted = {}
            for band in bands_involved:
                t7_val = epoch_vars['bp']['T7'].get(band)
                t8_val = epoch_vars['bp']['T8'].get(band)
                bp_vars_extracted[band] = {
                    'T7':       t7_val,
                    'T8':       t8_val,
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
                },
                'variations': {
                    'bp': bp_vars_extracted,
                    'ratio': ratio_vars_extracted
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


    def robust_scale_variations(self, metric_data, bands_involved, ratios_involved, task_vars_stats):
        """
        Normalizzazione delle variazioni % change usando le stats delle variazioni stesse.

        Formula:
            x_norm = (x - median_var) / iqr_var

        Dove median_var e iqr_var sono calcolati sulle variazioni % change del task
        (task_vars_stats), non sui valori raw della baseline. Questo è corretto perché
        x è già una variazione % change e le sue stats devono essere omogenee.

        Clipping (CLIP_OUTLIERS in CONSTANTS.py):
          Se True: clip a ±ROBUST_CLIP_IQR dopo la normalizzazione.
          Se False (default): valori preservati interamente.
        """
        do_clip  = getattr(cst, 'CLIP_OUTLIERS', False)
        clip_val = getattr(cst, 'ROBUST_CLIP_IQR', 3.0)

        def _scale(val, var_stats):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return np.nan
            median = var_stats.get('median', np.nan)
            iqr    = var_stats.get('iqr',    np.nan)
            if np.isnan(median) or np.isnan(iqr) or iqr < 1e-9:
                return np.nan
            robust = (val - median) / iqr
            if do_clip:
                robust = float(np.clip(robust, -clip_val, clip_val))
            return float(robust)

        for epoch in metric_data:
            # BP
            for band in bands_involved:
                bp = epoch['variations']['bp'].get(band, {})
                for ch in ['T7', 'T8']:
                    stats = task_vars_stats.get('bp', {}).get(ch, {}).get(band, {})
                    bp[f'{ch}_robust'] = _scale(bp.get(ch), stats)

            # Ratio
            for ratio in ratios_involved:
                rt = epoch['variations']['ratio'].get(ratio, {})
                for ch in ['T7', 'T8']:
                    stats = task_vars_stats.get('ratio', {}).get(ch, {}).get(ratio, {})
                    rt[f'{ch}_robust'] = _scale(rt.get(ch), stats)
                # avg: usa stats avg direttamente
                stats_avg = task_vars_stats.get('ratio', {}).get('avg', {}).get(ratio, {})
                rt['avg_robust'] = _scale(rt.get('avg'), stats_avg)

    def normalize_to_01(self, metric_data, bands_involved, ratios_involved, task_vars_stats=None, use_robust=False):
        """
        Mappa i valori robust-scaled su [0, 1].

        Se CLIP_OUTLIERS=True (range fisso ±ROBUST_CLIP_IQR):
            x_01 = (x_robust + clip_val) / (2 * clip_val)
            Proprietà: 0.5 = mediana baseline, 0.25/0.75 = fences di Tukey (con clip_val=3).
            Range garantito [0, 1] per costruzione.

        Se CLIP_OUTLIERS=False (range adattivo sull'intera sessione):
            x_01 = (x_robust - min_session) / (max_session - min_session)
            Proprietà: preserva la forma reale della distribuzione senza perdita.
            0.5 NON corrisponde necessariamente alla mediana baseline.
            Range [0, 1] garantito solo per i dati della sessione corrente.

        Legge le chiavi '_robust' prodotte da robust_scale_variations.
        Scrive le chiavi '_norm' senza sovrascrivere.
        """
        do_clip  = getattr(cst, 'CLIP_OUTLIERS', False)
        clip_val = getattr(cst, 'ROBUST_CLIP_IQR', 3.0)

        if do_clip and use_robust:
            # Range fisso → mappa lineare diretta
            def _to_01(v):
                if v is None or np.isnan(v): return np.nan
                return float((v + clip_val) / (2 * clip_val))

            for epoch in metric_data:
                for band in bands_involved:
                    bp = epoch['variations']['bp'].get(band, {})
                    for ch in ['T7', 'T8']:
                        bp[f'{ch}_norm'] = _to_01(bp.get(f'{ch}_robust', np.nan))
                for ratio in ratios_involved:
                    rt = epoch['variations']['ratio'].get(ratio, {})
                    for ch in ['T7', 'T8', 'avg']:
                        rt[f'{ch}_norm'] = _to_01(rt.get(f'{ch}_robust', np.nan))
        else:
            # Range adattivo: calcola min/max sull'intera sessione per metrica
            _src = '_robust' if use_robust else ''

            def _collect(key_type, key, ch):
                src_key = f'{ch}{_src}' if _src else ch
                return [e['variations'][key_type].get(key, {}).get(src_key, np.nan)
                        for e in metric_data]

            def _minmax_scale(vals):
                arr = np.array(vals, dtype=float)
                valid = arr[~np.isnan(arr)]
                if len(valid) < 2: return arr
                vmin, vmax = valid.min(), valid.max()
                if vmax - vmin < 1e-12: return np.full_like(arr, 0.5)
                scaled = (arr - vmin) / (vmax - vmin)
                return scaled

            for band in bands_involved:
                for ch in ['T7', 'T8']:
                    scaled = _minmax_scale(_collect('bp', band, ch))
                    for i, epoch in enumerate(metric_data):
                        v = scaled[i]
                        epoch['variations']['bp'].get(band, {})[f'{ch}_norm'] =                             float(v) if not np.isnan(v) else np.nan

            for ratio in ratios_involved:
                for ch in ['T7', 'T8', 'avg']:
                    scaled = _minmax_scale(_collect('ratio', ratio, ch))
                    for i, epoch in enumerate(metric_data):
                        v = scaled[i]
                        epoch['variations']['ratio'].get(ratio, {})[f'{ch}_norm'] =                             float(v) if not np.isnan(v) else np.nan


    ### Helper Methods ###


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