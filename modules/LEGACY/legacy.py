import numpy as np
import pandas as pd
import math
import os
import json
import modules.CONSTANTS as cst
from typing import Optional

class EmotivScaler:
    """
    Riproduce la normalizzazione Emotiv (Performance StdMetrics scaled).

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

    # ------------------------------------------------------------------
    # Nuovi metodi per integrazione con global_normalize_01
    # ------------------------------------------------------------------

    def fit(self, values) -> "EmotivScaler":
        """
        Stima media e std sull'intera sequenza di valori (offline).
        Azzera lo stato interno e ricalcola da zero — utile per fittare
        su un pool globale (task + baseline) prima di trasformare.

        Returns self per concatenazione: scaler.fit(vals).transform(v)
        """
        self.count      = 0
        self.mean       = 0.0
        self.M2         = 0.0
        self._std_dev   = self._MIN_STD
        self._warmed_up = True   # salta warmup — i dati ci sono già tutti
        self._warmup_buf = []

        for v in values:
            self._welford_update(float(v))
        return self

    def transform(self, v: float) -> float:
        """Scala un singolo valore con i parametri già fittati."""
        return self._sigmoid_scale(v, self.mean, self._std_dev)

    def transform_series(self, arr) -> np.ndarray:
        """Scala un array con i parametri già fittati."""
        a = np.asarray(arr, dtype=float)
        return np.array([
            self._sigmoid_scale(float(v), self.mean, self._std_dev)
            for v in a
        ])

    @staticmethod
    def sigmoid(raw: float,
                mean: float,
                std: float,
                n_std: float = 2.5,
                k: float = -5.0) -> float:
        """
        Sigmoide Emotiv con parametri espliciti — usabile senza istanza.

        Utile in _to01() dove mean e std arrivano da global_range
        (che li salva come coppia al posto di min/max).

        Parameters
        ----------
        raw   : valore da scalare
        mean  : media stimata (da Welford sul pool globale)
        std   : deviazione standard stimata
        n_std : ampiezza del range in σ (default 2.5, come EmotivScaler)
        k     : pendenza sigmoide (default -5.0, valore Emotiv)
        """
        _MIN_STD  = 1e-6
        range_val = 2.0 * n_std * max(std, _MIN_STD)
        z = k * (raw - mean) / range_val
        z = max(-500.0, min(500.0, z))
        return 1.0 / (1.0 + math.exp(z))

    @property
    def stats(self) -> tuple[float, float] | None:
        """
        Restituisce (mean, std) se lo scaler è fittato, altrimenti None.
        Conveniente per salvare i parametri in global_range.
        """
        if self.count < 2:
            return None
        return (self.mean, self._std_dev)


def global_clipping(
    all_task_metrics: dict,
    bands_by_metric: dict,
    ratios_by_metric: dict,
) -> dict:
    """
    Applica il clipping globale ai valori raw di tutte le metriche (EEG e PM)
    di tutti i task, prima della normalizzazione 0-1.
    Il clipping avviene tra limiti FISSI (0-100 o +/- STD_LIM).
    """
    if not cst.CLIP_DATA or cst.GET_LOG_POWER:
        return all_task_metrics

    min_val, max_val = 0.0, 100.0
    if getattr(cst, "USE_STD_FOR_VARIATION", False):
        std_lim = float(getattr(cst, "STD_LIM", 3.0))
        min_val = -std_lim
        max_val = +std_lim

    def _valid(v):
        return v is not None and not np.isnan(v)

    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})
                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        if _valid(bp.get(ch)): bp[ch] = float(np.clip(bp[ch], min_val, max_val))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        if _valid(rt.get(ch)): rt[ch] = float(np.clip(rt[ch], min_val, max_val))
                # PM
                pm_pack = epoch.get("pm", {})
                if isinstance(pm_pack, dict):
                    for pm_name, pm_vals in pm_pack.items():
                        src_val = pm_vals.get("_scaled_src")
                        if _valid(src_val): pm_vals["_scaled_src"] = float(np.clip(src_val, min_val, max_val))

    return all_task_metrics
