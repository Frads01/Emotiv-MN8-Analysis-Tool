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
CHANS_MN8 = ['T7', 'T8']
CHANS_INSIGHT = ['AF3', 'T7', 'Pz', 'T8', 'AF4']

CHANS_ENUM_MN8 = {'T7': 0, 'T8': 1}
CHANS_ENUM_INSIGHT = {'AF3': 0, 'T7': 1, 'Pz': 2, 'T8': 3, 'AF4': 4}

CHANS_ENUM = CHANS_ENUM_MN8  # Default fallback



# =============================================================================
# PARAMETRI DI EPOCHING
# =============================================================================

# --- Bande pre-calcolate da Emotiv ---
USE_EMOTIV_BANDS = False  # True: usa POW.* dal .pm.bp.csv invece di PSD calcolata con MT/Welch
EMOTIV_PROCESSING = False  # True: usa la pipeline di processing di emotiv
EMOTIV_BANDS_SFREQ_HZ = 8.0  # Frequenza campionamento POW Emotiv (Hz)

# Durata e sovrapposizione delle epoche
EPOCH_SEC = 4.0           # Lunghezza epoca (secondi)
STEP_SEC = 4.0 if not USE_EMOTIV_BANDS else 1/EMOTIV_BANDS_SFREQ_HZ         # Scorrimento epoca (secondi)
OVERLAP_SEC = EPOCH_SEC - STEP_SEC  # Sovrapposizione epoca (secondi)
PSD_ALGORITHM = "multitaper" # "multitaper" or "welch"

# Epoche in campioni
EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

# Soglia di reiezione artefatti
DO_REJECT = False
REJECT_VOLT_V = 350e-6    # Soglia Picco-Picco reiezione epoca (Volt)
EQ_REJECT_THRESH = 75.0   # Soglia EQ.OVERALL per reiezione epoca (%)

# =============================================================================
# PARAMETRI BASELINE (3 mins)
# =============================================================================

BASELINE_START_OFFSET = 45  # Offset inizio baseline (secondi)
BASELINE_END_OFFSET = 15    # Offset fine baseline (secondi)
BASELINE_TYPE = "closed"   # Legacy: la baseline valida è sempre closed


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

# Intestazioni delle colonne di bandpower calcolate da Emotiv
pbt7_heads = ['POW.T7.Theta', 'POW.T7.Alpha', 'POW.T7.BetaL', 'POW.T7.BetaH']
pbt8_heads = ['POW.T8.Theta', 'POW.T8.Alpha', 'POW.T8.BetaL', 'POW.T8.BetaH']



# =============================================================================
# RATIOS E METRICHE COGNITIVE
# =============================================================================

# Definizione dei rapporti tra bande
RATIOS = {
    'tli': ('theta', 'alpha'),           # Theta/Alpha Index
    'btr': ('beta', 'theta'),           # Beta High/Theta Ratio
    'ei': ('alpha', 'beta', 'theta'),   # Engagement Index
    'bar': ('beta', 'alpha')            # Beta High/Alpha Ratio
}

ALPHA_WEIGHTS = {
    'tli': 1,
    'ei':  1,
    'bar': 1
}

# Configurazione metriche cognitive
METRICS_CONFIG = {
    "load": {
        "idx":    1,
        "folder": "1_cognitive_load",
        "fname":  "cognitive_load",
        "bands":  ["theta", "alpha"],
        "ratios": ["tli"],
        "label":  "Cognitive Load"
    },
    "att": {
        "idx":    2,
        "folder": "2_attention",
        "fname":  "attention",
        "bands":  ["betaL", "betaH"],
        "ratios": ["ei", "btr"],
        "label":  "Attention"
    },
    "stress": {
        "idx":    3,
        "folder": "3_stress",
        "fname":  "stress",
        "bands":  ["betaH", "alpha"] if USE_EMOTIV_BANDS else ["betaH", "alpha", "beta"],
        "ratios": ["bar"],
        "label":  "Stress"
    }
}


# =============================================================================
# PARAMETRI DI FILTRAGGIO
# =============================================================================

# Filtri passa-banda
BUTTER_ORDER = 2
HIGHPASS_FREQ_HZ = 2.0     # Frequenza taglio filtro passa-alto (Hz)
LOWPASS_FREQ_HZ = 35.0     # Frequenza taglio filtro passa-basso (Hz)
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

# Calcola sempre FULL_RECORD e TASK_RECORD come due pipeline esplicite.
SEPARATE_RECORD_PIPELINES = True

# Profili di calcolo per le due viste principali.
FULL_RECORD_SETTINGS = {
    "EPOCH_SEC": 4.0,
    "STEP_SEC": 4.0,
    "DO_REJECT": True,
    "INTERPOLATE_MISSING_EPOCHS": False,
    "SMOOTH_DATA": False,
    # "SMOOTH_TYPE": "filter",
    # "FILTER_WINLEN_SEC": 10,
    "USE_LOG_FOR_VARIATION": True,
    "USE_STD_FOR_VARIATION": False,
    "WINSORIZE": False,
    "WINSOR_ON_BANDS": False,
}

TASK_RECORD_SETTINGS = {
    "EPOCH_SEC": 4.0,
    "STEP_SEC": 1.0,
    "DO_REJECT": False,
    "INTERPOLATE_MISSING_EPOCHS": False,
    "SMOOTH_DATA": True,
    "SMOOTH_TYPE": "hampel",
    "FILTER_WINLEN_SEC": 7,
    "FILTER_TYPE": "median",
    "USE_LOG_FOR_VARIATION": False,
    "USE_STD_FOR_VARIATION": False,
    "WINSORIZE": True,
    "WINSOR_ON_BANDS": True,
}

USE_BAND_AVG = False
"""
Aggregazione ratios
 - True: ratio = ratio delle medie di banda per canale
 - False: ratio = media dei ratios per canale
"""

# ---------------------------------------------------------------
# Calcolo bandpower (potenza relativa)
#   True: potenza relativa
#   False: potenza assoluta
GET_RELATIVE_POWER = False

# Calcolo bandpower (logaritmica)
#   True: potenza assoluta lineare + logaritmica
#   False: potenza assoluta lineare
GET_LOG_POWER = True

# ---------------------------------------------------------------
# Usa deviazione standard per calcolo variazioni
#   True: usa variazione calcolata tramite Z-score rispetto alla baseline
#   False: usa variazione percentuale rispetto alla baseline
USE_STD_FOR_VARIATION = False
STD_LIM = 2.5

# Usa variazione/normalizzazione logaritmica
#   True: Normalizzazione logaritmica
#   False: Normalizzazione lineare (percentuale rispetto alla baseline)
USE_LOG_FOR_VARIATION = True

# Statistiche baseline usate globalmente nel dominio variazioni:
# - STD mode  -> center=mean,   scale=std
# - %/LOG mode -> center=median, scale=iqr
BASELINE_CENTER_STAT = 'median'
BASELINE_SCALE_STAT = 'iqr'

# ---------------------------------------------------------------
# Soglie Adattive
#   kmeans: Calcola soglie usando k-means (3 clusters -> 2 split points per 4 livelli)
#   tertile: Calcola soglie usando tertili (T33, T66, T100 per 4 livelli incluso baseline)
THRESH_MODE = "tertile"

# ---------------------------------------------------------------
# Normalizzazione 0 - 100
#   minmax: Min Max
#   center: Centrata sullo zero/mediana (= 0.5)
#   exp: Logistica (simil-Emotiv)
NORM_TYPE = "minmax"
NORM_RANGE = None

# Inclusione baseline nel pool globale della normalizzazione:
#   True  -> task + baseline
#   False -> solo task
INCLUDE_BASELINE = True

# ---------------------------------------------------------------

# Clipping a 0.0 delle sole serie mostrate dal Metrics Plotter.
# Applicato in modo uniforme sia alle bande sia ai rapporti.
CLIP_PLOTTED_DATA = False

# Winsorizzazione delle variazioni (limiti percentili globali)
WINSORIZE       = True
WINSOR_ON_BANDS = False  # True: winsorizzazione prima dei rapporti e dopo il calcolo di bande.
                        # False: winsorizzazione sui rapporti
WINSOR_LOWER_Q  = 0.05  # Percentile inferiore (es. 0.05 = 5%)
WINSOR_UPPER_Q  = 0.95  # Percentile superiore (es. 0.95 = 95%)


# =============================================================================
# PARAMETRI DI SMOOTHING
# =============================================================================

SMOOTH_DATA = False                               # Abilita smoothing dei dati
SMOOTH_TYPE = "filter"                             # SSA / Filter

# SSA Params
SSA_DEGREE = 2

# Filter Params
FILTER_WINLEN_SEC = 10                         # Finestra smoothing (secondi)
FILTER_WINLEN_EPOCH = int(FILTER_WINLEN_SEC / STEP_SEC)   # Finestra smoothing (epoche)
FILTER_TYPE = "median"                           # Modalità: "sma", "ewma", "ema", "median", "savgol", "lowess", "hampel"
SAVGOL_DEGREE = 2
HAMPEL_SIGMAS = 3.0


# =============================================================================
# METRICHE EMOTIV
# =============================================================================

# PM.Stress viene accettato dal loader come fallback di PM.CognitiveStress se presente.
PM_CHANNELS = ['PM.CognitiveStress', 'PM.Stress', 'PM.Attention', 'PM.Relaxation', 'PM.Engagement', 'PM.Focus']


# =============================================================================
# OPZIONI DI VISUALIZZAZIONE
# =============================================================================

# Opzioni grafici generali
INTERPOLATE_GRAPHS = True

# Modalità comune di rappresentazione dell'asse Y per bande e rapporti:
#   "threshold": Scaling semantico (soglie equidistanti Low/Normal/Moderate/High)
#   "continue":  Scala lineare standard (continua)
#   "discrete":  Grafico a gradini basato sui livelli discreti
Y_PLOT_RANGE = "continue"

# Plot dati grezzi e PSD
PLOT_RAW = False
PLOT_PSD = False

# Plot features spettrali
PLOT_BANDPOWERS = False
PLOT_RATIO = False
PLOT_VARIATIONS = False

# Plot analisi statistiche
PLOT_CORRELATION = False

# Compatibilita: il Metrics Plotter non costruisce piu tooltip o pannelli di
# validazione, indipendentemente da questi valori.
PLOT_TOOLTIPS = False
PLOT_VALIDATION = False
