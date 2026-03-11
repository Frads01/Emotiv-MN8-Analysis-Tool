"""
Configurazione costanti per l'analisi EEG.

Questo modulo contiene tutte le costanti e i parametri di configurazione
utilizzati nell'analisi dei dati EEG, inclusi parametri di campionamento,
filtraggio, normalizzazione, bande di frequenza e metriche cognitive.
"""

import numpy as np


# =============================================================================
# PARAMETRI DI ACQUISIZIONE E CAMPIONAMENTO
# =============================================================================

SAMPLING_FREQ_HZ = 128.0  # Frequenza di campionamento MN8 (Hz)

# Canali EEG disponibili
CHANS_ENUM = {
    'T7': 0,
    'T8': 1
}


# =============================================================================
# PARAMETRI DI EPOCHING
# =============================================================================

# Durata e sovrapposizione delle epoche
EPOCH_SEC = 2.0           # Lunghezza epoca (secondi)
STEP_SEC = 1.0            # Scorrimento epoca (secondi)
OVERLAP_SEC = EPOCH_SEC - STEP_SEC  # Sovrapposizione epoca (secondi)

# Epoche in campioni
EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

# Soglia di reiezione artefatti
REJECT_VOLT_V = 100e-6    # Soglia reiezione epoca (Volt)


# =============================================================================
# PARAMETRI BASELINE
# =============================================================================

BASELINE_START_OFFSET = 5  # Offset inizio baseline (secondi)
BASELINE_END_OFFSET = 5    # Offset fine baseline (secondi)
BASELINE_TYPE = "open"   # Tipo baseline: "closed" o "open"


# =============================================================================
# BANDE DI FREQUENZA
# =============================================================================

# Definizione delle bande di frequenza EEG (Hz)
BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
    # 'gamma': (25, 45),
}

# Range di frequenze per l'analisi
FREQ_RANGE = (4, 25)  # Range per calcolo potenza totale (Hz)


# =============================================================================
# RATIOS E METRICHE COGNITIVE
# =============================================================================

# Definizione dei rapporti tra bande
RATIOS = {
    'tli': ('theta', 'alpha'),           # Theta/Alpha Index
    'btr': ('beta', 'theta'),            # Beta/Theta Ratio
    'ei': ('alpha', 'beta', 'theta'),    # Engagement Index
    'bar': ('betaH', 'alpha'),           # Beta High/Alpha Ratio
    'aa': ('alpha',)                     # Alpha Asymmetry
}

# Configurazione metriche cognitive
METRICS_CONFIG = {
    "load": {
        "bands": ["theta"],
        "ratios": ["tli"],
        "label": "Cognitive Load"
    },
    "att": {
        "bands": ["betaL"],
        "ratios": ["ei"],
        "label": "Attention"
    },
    "stress": {
        "bands": ["betaH", "alpha"],
        "ratios": ["bar"],
        "label": "Stress"
    }
}


# =============================================================================
# PARAMETRI DI FILTRAGGIO
# =============================================================================

# Filtri passa-banda
BUTTER_ORDER = 2
HIGHPASS_FREQ_HZ = 4.0     # Frequenza taglio filtro passa-alto (Hz)
LOWPASS_FREQ_HZ = 45.0     # Frequenza taglio filtro passa-basso (Hz)
NOTCH_FREQ_HZ = 50.0, 60.0 # Frequenze notch filter (Hz)

# Coefficienti filtro EMOTIV (passa-alto)
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}


# =============================================================================
# PARAMETRI DI NORMALIZZAZIONE E PREPROCESSING
# =============================================================================

# Interpolazione epoche mancanti
INTERPOLATE_MISSING_EPOCHS = True  # Interpola valori per epoche scartate

# Uso standardizzazione per variazione
#   True: usa std
#   False: usa percentuale
USE_STD_FOR_VARIATION = False

# Clipping outlier nel robust scaling
#   True:  clip a ±ROBUST_CLIP_IQR unità di IQR dopo lo scaling
#   False: nessun clip (valori estremi preservati)
CLIP_OUTLIERS     = False
ROBUST_CLIP_IQR   = 3.0   # multipli di IQR per il clip (usato solo se CLIP_OUTLIERS=True)

# Calcolo bandpower
#   True: potenza assoluta + relativa
#   False: potenza assoluta
USE_RELATIVE_POWER = True

# Calcolo ratios
#   True: ratio = ratio delle medie di banda per canale
#   False: ratio = media dei ratios per canale
USE_BAND_AVG = True

# Calcolo variazioni
#   True: Normalizzazione logaritmica
#   False: Normalizzazione lineare
IS_LOG = False


# =============================================================================
# PARAMETRI DI SMOOTHING
# =============================================================================

SMOOTH_DATA = True                               # Abilita smoothing dei dati
SMOOTH_WIN_SECS = 5                              # Finestra smoothing (secondi)
SMOOTH_WIN_LEN = int(SMOOTH_WIN_SECS / STEP_SEC) # Finestra smoothing (epoche)
SMOOTH_MODE = "median"                           # Modalità: "sma", "ema", "median", "savgol", "lowess"
SAVGOL_DEGREE = 2


# =============================================================================
# METRICHE EMOTIV
# =============================================================================

PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# =============================================================================
# OPZIONI DI VISUALIZZAZIONE
# =============================================================================

# Opzioni grafici generali
INTERPOLATE_GRAPHS = True
SHOW_LEVELS = False

# Plot dati grezzi e PSD
PLOT_RAW = False
PLOT_PSD = False

# Plot features spettrali
PLOT_BANDPOWERS = False
PLOT_RATIO = False
PLOT_VARIATIONS = False

# Plot analisi statistiche
PLOT_CORRELATION = False

# =============================================================================
# ANALISI STATISTICA E SOGLIE ADATTIVE
# =============================================================================

# Soglia di significatività per i test statistici (Wilcoxon, Shapiro, ecc.)
STAT_ALPHA = 0.05

# ---------------------------------------------------------------------------
# SOGLIE DI DISCRETIZZAZIONE PER I GRAFICI
# ---------------------------------------------------------------------------
# Definisce i cut-off per i livelli cognitivi sui grafici delle variazioni.
# Espressi in unità IQR_baseline (dopo robust scaling) oppure Z-score
# (dopo robust scaling con IQR baseline).
#
# Il numero di valori determina il numero di zone (livelli = len + 1):
#   2 soglie → 3 livelli: low | neutral | high
#   4 soglie → 5 livelli: very_low | low | neutral | high | very_high  ← default
#
# Con robust scaling [0,1] le soglie corrispondono a:
#   (valore + 3) / 6  → es. -1.5 IQR = 0.25, +1.5 IQR = 0.75
#
# Esempi:
#   3 livelli: LEVEL_THRESHOLDS = (-0.5, 0.5)
#   4 livelli: LEVEL_THRESHOLDS = (-1.5, 0.0, 1.5)    ← asimmetrico
#   5 livelli: LEVEL_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5)  ← default
LEVEL_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5)

# Label corrispondenti (len = len(LEVEL_THRESHOLDS) + 1)
# Per 5 livelli:
LEVEL_LABELS = ('very_low', 'low', 'neutral', 'high', 'very_high')
# Per 3 livelli usare: LEVEL_LABELS = ('low', 'neutral', 'high')
# Per 4 livelli usare: LEVEL_LABELS = ('very_low', 'neutral', 'high', 'very_high')

# Metodo calcolo soglie adattive
#   'quartile' → Q1/Q3 empirici ± 1.5·IQR  (Tukey fences sui percentili reali)
#                RACCOMANDATO per distribuzioni asimmetriche
#   'sigma'    → mean ± 0.5σ / ± 1.5σ  (sconsigliato: σ distorta dagli outlier)
ADAPTIVE_THRESHOLD_METHOD = 'quartile'

# Path JSON prodotto da stat_analysis.py (opzione 3).
# None = fallback automatico a soglie su IQR baseline (sempre disponibile).
# Dopo aver eseguito stat_analysis.py op.1 poi op.3, impostare il path:
# es. ADAPTIVE_THRESHOLDS_PATH = "ANALYSIS_CORR/adaptive_thresholds_quartile.json"
ADAPTIVE_THRESHOLDS_PATH = "ANALYSIS_CORR/adaptive_thresholds_quartile.json"