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
EPOCH_SEC = 1.0           # Lunghezza epoca (secondi)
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
FREQ_RANGE = (4, 45)  # Range per calcolo potenza totale (Hz)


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
        "ratios": ["ei", "btr"],
        "label": "Attention"
    },
    "stress": {
        "bands": ["betaH", "alpha"],
        "ratios": ["bar", "aa"],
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

# Normalizzazione dati
NORMALIZE_DATA = True       # Abilita normalizzazione
NORM_MODE = "robust"        # Modalità: "standard", "minMax", "robust", "emotiv"

# Uso standardizzazione per variazione
#   True: usa std
#   False: usa percentuale
USE_STD_FOR_VARIATION = False

# Calcolo bandpower
#   True: potenza relativa (utile per analisi tra più soggetti)
#   False: potenza assoluta (utile per analisi su un solo soggetto con più task)
USE_RELATIVE_POWER = False  # COMMENTED: rimosso calcolo logaritmico

# Calcolo ratios
#   True: ratio = ratio delle medie di banda per canale
#   False: ratio = media dei ratios per canale
USE_BAND_AVG = True

# Calcolo variazioni
#   True: Normalizzazione logaritmica
#   False: Normalizzazione lineare (e quindi ratio come divisione)
IS_LOG = False  # COMMENTED: rimosso calcolo logaritmico


# =============================================================================
# PARAMETRI DI SMOOTHING
# =============================================================================

SMOOTH_DATA = True                               # Abilita smoothing dei dati
SMOOTH_WIN_SECS = 5                              # Finestra smoothing (secondi)
SMOOTH_WIN_LEN = int(SMOOTH_WIN_SECS / STEP_SEC) # Finestra smoothing (epoche)
SMOOTH_MODE = "median"                           # Modalità: "sma", "ema", "median", "savgol", "lowess"
SAVGOL_DEGREE = 2

# =============================================================================
# PARAMETRI DI CLIPPING
# =============================================================================

CLIP_DATA = False          # Abilita clipping serie temporali
CLIP_MIN_TO_ZERO = False   # Clippa valori minimi a zero


# =============================================================================
# METRICHE EMOTIV
# =============================================================================

PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# =============================================================================
# OPZIONI DI VISUALIZZAZIONE
# =============================================================================

# Opzioni grafici generali
INTERPOLATE_GRAPHS = False
SHOW_LEVELS = False

# Plot dati grezzi e PSD
PLOT_RAW = False
PLOT_PSD = False

# Plot features spettrali
PLOT_BANDPOWERS = False
PLOT_RATIO = False
PLOT_ENTROPY = False
PLOT_VARIATIONS = True

# Plot analisi statistiche
PLOT_CORRELATION = False

