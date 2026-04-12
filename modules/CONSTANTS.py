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
        "idx":    1,
        "folder": "1_cognitive_load",
        "fname":  "cognitive_load",
        "bands":  ["theta"],
        "ratios": ["tli"],
        "label":  "Cognitive Load"
    },
    "att": {
        "idx":    2,
        "folder": "2_attention",
        "fname":  "attention",
        "bands":  ["betaL", "betaH"],
        "ratios": ["ei"],
        "label":  "Attention"
    },
    "stress": {
        "idx":    3,
        "folder": "3_stress",
        "fname":  "stress",
        "bands":  ["betaH", "alpha"],
        "ratios": ["bar"],
        "label":  "Stress"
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

# Calcolo bandpower (potenza relativa)
#   True: potenza assoluta + relativa
#   False: potenza assoluta
GET_RELATIVE_POWER = False

# Calcolo bandpower (logaritmica)
#   True: potenza assoluta lineare + logaritmica
#   False: potenza assoluta lineare
GET_LOG_POWER = False

# Uso standardizzazione per variazione
#   True: usa std
#   False: usa percentuale
USE_STD_FOR_VARIATION = False

# Calcolo variazioni
#   True: Normalizzazione logaritmica
#   False: Normalizzazione lineare
USE_LOG_FOR_VARIATION = True

# Calcolo ratios
#   True: ratio = ratio delle medie di banda per canale
#   False: ratio = media dei ratios per canale
USE_BAND_AVG = True

# Se False: il file principale delle metriche contiene % change grezze
#           e _norm/_norm_global sono minmax calcolate su quelle.
# Se True: il file principale contiene robust-scaled (x - median_var) / iqr_var
#           e _norm/_norm_global sono minmax calcolate su quelle.
IS_ROBUST_SCALING = False

# Clipping outlier nel robust scaling
#   True:  clip a ±ROBUST_CLIP_IQR unità di IQR dopo lo scaling
#   False: nessun clip (valori estremi preservati)
CLIP_OUTLIERS     = True
ROBUST_CLIP_IQR   = 3.0   # multipli di IQR per il clip (usato solo se CLIP_OUTLIERS=True)


# =============================================================================
# PARAMETRI DI SMOOTHING
# =============================================================================

SMOOTH_DATA = True                               # Abilita smoothing dei dati
SMOOTH_WIN_SECS = 10                              # Finestra smoothing (secondi)
SMOOTH_WIN_LEN = int(SMOOTH_WIN_SECS / STEP_SEC) # Finestra smoothing (epoche)
SMOOTH_MODE = "sma"                           # Modalità: "sma", "ema", "median", "savgol", "lowess"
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