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
from statsmodels.nonparametric.smoothers_lowess import lowess
import CONSTANTS as cst
from CONSTANTS import SAVGOL_DEGREE


# -CLASSES-------------------------------------------------------------------


class EmotivScaler:
    """
    Riproduce la normalizzazione Emotiv (Performance Metrics scaled).

    Supporta due modalità:
    - Online  : `update_and_scale(raw)` — Welford campione per campione,
                output stabile dopo il warmup.
    - Post-hoc: `scale_series(raw_array)` — consuma l'intera serie per
                far convergere MIN/MAX, poi riscala tutto con i parametri
                finali (più stabili, raccomandato per analisi offline).

    Formula Emotiv (sigmoide logistica):
        AVERAGE = mean(RAW sulla sessione)
        RANGE   = MAX - MIN  =  2 * n_std * std
        scaled  = 1 / (1 + exp(-5.0 * (raw - AVERAGE) / RANGE))

    MIN → ~0.05,  MAX → ~0.95  per costruzione della sigmoide.

    Parametri
    ----------
    n_std    : float
        Numero di deviazioni standard per definire MIN e MAX.
        Emotiv usa internamente valori tra 2.0 e 3.0.
        Default 2.5 → range ≈ 5σ, comportamento quasi lineare nel centro.
    warmup_n : int
        Numero di campioni iniziali da accumulare prima di restituire
        output online validi. Durante il warmup `update_and_scale`
        restituisce 0.5 (valore neutro) e al termine del warmup
        inizializza Welford sull'intera finestra.
        Default 30 (~15 s a 2 Hz, il rate dei PM Emotiv).
    """

    _SIGMOID_K  = -5.0   # Coefficiente Emotiv (pendenza sigmoide)
    _MIN_STD    = 1e-6   # Guardia divisione per zero

    def __init__(self, n_std: float = 2.5, warmup_n: int = 30):
        self.n_std    = n_std
        self.warmup_n = warmup_n

        # Stato Welford
        self.count = 0
        self.mean  = 0.0
        self.M2    = 0.0

        # Cache: ricalcolata una sola volta per update
        self._std_dev: float = self._MIN_STD

        # Warmup buffer: accumula i primi campioni offline
        self._warmup_buf: list[float] = []
        self._warmed_up: bool = False

    # ------------------------------------------------------------------
    # Welford core
    # ------------------------------------------------------------------

    def _welford_update(self, value: float) -> None:
        """Aggiorna media e varianza online (Welford)."""
        self.count += 1
        delta        = value - self.mean
        self.mean   += delta / self.count
        delta2       = value - self.mean
        self.M2     += delta * delta2

        if self.count < 2:
            self._std_dev = self._MIN_STD
        else:
            variance      = self.M2 / (self.count - 1)
            self._std_dev = max(math.sqrt(variance), self._MIN_STD)

    def _init_from_buffer(self) -> None:
        """Inizializza Welford dal buffer di warmup."""
        for v in self._warmup_buf:
            self._welford_update(v)
        self._warmed_up = True

    # ------------------------------------------------------------------
    # Formula Emotiv
    # ------------------------------------------------------------------

    def _sigmoid_scale(self, raw: float,
                       mean: float, std: float) -> float:
        """
        Applica la sigmoide Emotiv.

        RANGE = 2 * n_std * std
        z     = -5.0 * (raw - mean) / RANGE
        out   = 1 / (1 + exp(z))
        """
        range_val = 2.0 * self.n_std * std
        if range_val < self._MIN_STD:
            return 0.5  # segnale piatto → valore neutro

        z = self._SIGMOID_K * (raw - mean) / range_val
        # Clamp per evitare overflow su exp con valori estremi
        z = max(-500.0, min(500.0, z))
        return 1.0 / (1.0 + math.exp(z))

    # ------------------------------------------------------------------
    # Modalità online
    # ------------------------------------------------------------------

    def update_and_scale(self, raw_value: float) -> float:
        """
        Aggiorna le statistiche e scala il valore (modalità online).

        Durante il warmup accumula i campioni senza emettere output
        significativo (restituisce 0.5). Al termine del warmup inizializza
        Welford sull'intera finestra e poi procede campione per campione.

        Returns
        -------
        float
            Valore scalato [0, 1].
            0.5 durante il periodo di warmup (output non affidabile).
        """
        # -- Fase warmup --
        if not self._warmed_up:
            self._warmup_buf.append(raw_value)
            if len(self._warmup_buf) >= self.warmup_n:
                self._init_from_buffer()
            return 0.5  # segnale neutro durante warmup

        # -- Fase regime: prima aggiorna, poi scala --
        self._welford_update(raw_value)
        return self._sigmoid_scale(raw_value, self.mean, self._std_dev)

    # ------------------------------------------------------------------
    # Modalità post-hoc (consigliata per analisi offline)
    # ------------------------------------------------------------------

    def scale_series(self, raw_array) -> np.ndarray:
        """
        Scala un'intera serie usando i parametri FINALI di Welford.

        Algoritmo:
        1. Consuma tutta la serie → media e std convergono sui dati reali.
        2. Riscala ogni campione con mean/std finali (invarianti).

        Vantaggio rispetto alla modalità online: i parametri non derivano
        da una stima parziale — l'intera sessione contribuisce alla
        normalizzazione, come avviene quando si esporta da EmotivPRO
        al termine della registrazione.

        Parameters
        ----------
        raw_array : array-like
            Serie di valori RAW (es. PM.Attention.Raw della sessione).

        Returns
        -------
        np.ndarray, shape (N,)
            Valori scalati [0, 1].
        """
        raw = np.asarray(raw_array, dtype=float)
        if raw.size == 0:
            return raw.copy()

        # -- Step 1: stima parametri su tutta la serie --
        scaler_tmp = EmotivScaler(n_std=self.n_std, warmup_n=0)
        scaler_tmp._warmed_up = True  # salta il warmup
        for v in raw:
            scaler_tmp._welford_update(float(v))

        final_mean = scaler_tmp.mean
        final_std  = scaler_tmp._std_dev

        # -- Aggiorna anche lo stato interno (utile se usato in pipeline) --
        self.count     = scaler_tmp.count
        self.mean      = final_mean
        self.M2        = scaler_tmp.M2
        self._std_dev  = final_std
        self._warmed_up = True

        # -- Step 2: riscala con parametri finali --
        return np.array([
            self._sigmoid_scale(float(v), final_mean, final_std)
            for v in raw
        ])

    # ------------------------------------------------------------------
    # Properties (usano la cache _std_dev — nessun ricalcolo)
    # ------------------------------------------------------------------

    @property
    def std_dev(self) -> Optional[float]:
        return self._std_dev if self.count >= 2 else None

    @property
    def min_value(self) -> Optional[float]:
        if self.count < 2: return None
        return self.mean - self.n_std * self._std_dev

    @property
    def max_value(self) -> Optional[float]:
        if self.count < 2: return None
        return self.mean + self.n_std * self._std_dev

    @property
    def is_stable(self) -> bool:
        """True quando il warmup è completato e i parametri sono affidabili."""
        return self._warmed_up and self.count >= self.warmup_n

    def __repr__(self) -> str:
        if not self.is_stable:
            return (f"EmotivScaler(warmup={len(self._warmup_buf)}"
                    f"/{self.warmup_n}, not stable yet)")
        return (f"EmotivScaler("
                f"mean={self.mean:.4f}, "
                f"std={self._std_dev:.4f}, "
                f"min={self.min_value:.4f}, "
                f"max={self.max_value:.4f}, "
                f"n={self.count})")


class Metrics:
    def __init__(self, bl_bp_stats, bl_ratio_stats):
        self.baseline_bandpower_data = bl_bp_stats
        self.baseline_ratio_data = bl_ratio_stats

        self.emotivScaler = EmotivScaler()  # usato per compare_with_emotiv_metric

    def calculate_metrics(self, task_vars, task_bp, task_ratios, emotiv_pm=None):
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

            # --- 3. Robust scaling sulla baseline → scrive chiavi '_robust'
            #        x_robust = clip((x - bl_median) / bl_iqr, -3, 3)
            self.robust_scale_variations(metric_data, bands_involved, ratios_involved)

            # --- 4. Normalizzazione [0,1] → scrive chiavi '_norm'
            #        x_01 = (x_robust + 3) / 6
            self.normalize_to_01(metric_data, bands_involved, ratios_involved)

            # --- 5. Plot ---
            self.plot_single_data(metric_data, metric_key,
                                  bands_involved, ratios_involved)

            # --- 6. Costruzione output separati ---
            scaled_list = []
            norm_list   = []

            for data in metric_data:
                info = data['info']

                # Output 1: robust-scaled (unità IQR_baseline)
                scaled_entry = {**info, 'variations': {
                    'bp': {
                        band: {ch: data['variations']['bp'][band].get(f'{ch}_robust')
                               for ch in ['T7', 'T8']}
                        for band in bands_involved
                    },
                    'ratio': {
                        ratio: {ch: data['variations']['ratio'][ratio].get(f'{ch}_robust')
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
        from plotter_new import BasePlotter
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


    def robust_scale_variations(self, metric_data, bands_involved, ratios_involved):
        """
        Robust scaling sulla baseline:
            x_robust = (x - bl_median) / bl_iqr
            [opzionale] x_robust = clip(x_robust, -clip_val, +clip_val)

        Parametri di scaling letti da BL_BP_STATS / BL_RATIO_STATS (già in self).
        Scrive chiavi '<ch>_robust' senza sovrascrivere i valori % change smoothed.

        Scelta IQR (vs MAD):
          Il rapporto MAD/IQR empirico su questi dati è ~0.47–0.51, sotto il valore
          gaussiano atteso 0.6745 → distribuzione con coda destra pesante.
          IQR è più stabile in presenza di asimmetria: copre il 50% centrale
          per costruzione, indipendentemente dalla forma della coda.

        Clipping (CLIP_OUTLIERS in CONSTANTS.py):
          Se True: clip a ±ROBUST_CLIP_IQR unità IQR (default 3.0).
            Preserva ~99% dei dati non-outlier; i picchi estremi vengono
            compressi al limite del range di clip.
          Se False (default): valori preservati interamente.
            Necessario se normalize_to_01 deve riflettere l'intera distribuzione
            senza perdita di informazione sui picchi.
        """
        bl_bp    = self.baseline_bandpower_data
        bl_ratio = self.baseline_ratio_data
        do_clip  = getattr(cst, 'CLIP_OUTLIERS', False)
        clip_val = getattr(cst, 'ROBUST_CLIP_IQR', 3.0)

        def _scale(val, bl_stats):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return np.nan
            median = bl_stats.get('median', np.nan)
            q25    = bl_stats.get('q25',    np.nan)
            q75    = bl_stats.get('q75',    np.nan)
            if any(np.isnan(v) for v in [median, q25, q75]):
                return np.nan
            bl_iqr = q75 - q25
            if bl_iqr < 1e-9:
                return 0.0
            robust = (val - median) / bl_iqr
            if do_clip:
                robust = float(np.clip(robust, -clip_val, clip_val))
            return float(robust)

        for epoch in metric_data:
            # BP
            for band in bands_involved:
                bp = epoch['variations']['bp'].get(band, {})
                for ch in ['T7', 'T8']:
                    stats = bl_bp.get(ch, {}).get(band, {})
                    bp[f'{ch}_robust'] = _scale(bp.get(ch), stats)

            # Ratio
            for ratio in ratios_involved:
                rt = epoch['variations']['ratio'].get(ratio, {})
                for ch in ['T7', 'T8']:
                    stats = bl_ratio.get(ch, {}).get(ratio, {})
                    rt[f'{ch}_robust'] = _scale(rt.get(ch), stats)
                # avg: media dei due canali robust (già scalati)
                t7r = rt.get('T7_robust', np.nan)
                t8r = rt.get('T8_robust', np.nan)
                if not np.isnan(t7r) and not np.isnan(t8r):
                    rt['avg_robust'] = float(np.clip((t7r + t8r) / 2, -clip_val, clip_val)) if do_clip else float((t7r + t8r) / 2)
                elif not np.isnan(t7r):
                    rt['avg_robust'] = t7r
                elif not np.isnan(t8r):
                    rt['avg_robust'] = t8r
                else:
                    rt['avg_robust'] = np.nan

    def normalize_to_01(self, metric_data, bands_involved, ratios_involved):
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

        if do_clip:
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
            def _collect(key_type, key, ch):
                return [e['variations'][key_type].get(key, {}).get(f'{ch}_robust', np.nan)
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

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_emotiv_pm(path):
    """Carica il file Performance Metrics di Emotiv (.pm.bp.csv)."""
    emotiv_rec = pandas.read_csv(path, header=1)
    pm_columns = [col for col in emotiv_rec.columns if "PM." in col or "Timestamp" in col]
    pms = emotiv_rec[pm_columns].to_dict(orient='records')
    return pms


def save_data_to_file(save_path, subfolder, var_name, data, ext='csv'):
    """
    Salva un singolo file (JSON o CSV) nella struttura di cartelle.

        <save_path>/ANALYSIS_RES/<subfolder>/<var_name>.<ext>

    Parametri
    ----------
    save_path  : directory base del soggetto (es. percorso cartella sessione)
    subfolder  : percorso relativo sotto ANALYSIS_RES (es. "stroop/bp")
    var_name   : nome file senza estensione
    data       : dict, list of dicts, o DataFrame
    ext        : 'json' | 'csv'
    """
    path = os.path.join(os.getcwd(), save_path, 'ANALYSIS_RES', subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        pd.json_normalize(data).to_csv(full_path, index=False)


def save_task_results(save_path, name_task,
                      t_bp, t_bp_stats,
                      t_ratio, t_ratio_stats,
                      t_vars, t_vars_s,
                      t_metrics):
    """
    Salva tutti i risultati di un task nella struttura a cartelle:

        ANALYSIS_RES/<name_task>/
            bp/
                <name_task>_bp.json / .csv
                <name_task>_bp_stats.json / .csv
            ratio/
                <name_task>_ratio.json / .csv
                <name_task>_ratio_stats.json / .csv
            variations/
                <name_task>_variations.json / .csv
                <name_task>_variations_stats.json / .csv
            load/
                <name_task>_load.json / .csv          ← robust-scaled (IQR)
                <name_task>_load_norm.json / .csv     ← normalizzato [0,1]
            stress/
                <name_task>_stress.json / .csv
                <name_task>_stress_norm.json / .csv
            att/
                <name_task>_att.json / .csv
                <name_task>_att_norm.json / .csv

    Parametri
    ----------
    save_path  : directory base del soggetto
    name_task  : slug del task (es. 'stroop', 'sart')
    t_metrics  : dict prodotto da Metrics.calculate_metrics()
                 chiavi '<key>' (robust-scaled) e '<key>_norm' ([0,1])
    """
    # --- Bandpower ---
    for var_name, data in [
        (f"{name_task}_bp",       t_bp),
        (f"{name_task}_bp_stats", t_bp_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/bp",    var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/bp",    var_name, data, "csv")

    # --- Ratio ---
    for var_name, data in [
        (f"{name_task}_ratio",       t_ratio),
        (f"{name_task}_ratio_stats", t_ratio_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "csv")

    # --- Variations ---
    for var_name, data in [
        (f"{name_task}_variations",       t_vars),
        (f"{name_task}_variations_stats", t_vars_s),
    ]:
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "csv")

    # --- Metriche cognitive (per metrica: robust + norm) ---
    for idx, metric_key in enumerate(cst.METRICS_CONFIG.keys()):
        metric_name = None

        match metric_key:
            case "load":
                metric_name = "cognitive_load"
            case "stress":
                metric_name = "stress"
            case "att":
                metric_name = "attention"
            case _:
                raise ValueError("Invalid metric")

        folder = f"{name_task}/{idx+1}_{metric_name}"

        scaled_data = t_metrics.get(metric_key)
        if scaled_data is not None:
            save_data_to_file(save_path, folder,
                              f"{idx+1}_{name_task}_{metric_name}", scaled_data, "json")
            save_data_to_file(save_path, folder,
                              f"{idx+1}_{name_task}_{metric_name}", scaled_data, "csv")

        norm_data = t_metrics.get(f"{metric_key}_norm")
        if norm_data is not None:
            save_data_to_file(save_path, folder,
                              f"{idx+1}_{name_task}_{metric_name}_norm", norm_data, "json")
            save_data_to_file(save_path, folder,
                              f"{idx+1}_{name_task}_{metric_name}_norm", norm_data, "csv")


if __name__ == "__main__":
    pass