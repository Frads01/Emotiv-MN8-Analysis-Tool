"""
Configurazione essenziale del flusso EEG attivo in `main_clean`.

Questo branch mantiene un solo percorso di analisi:
- preprocessing MNE su T7/T8;
- epoche da 4 s senza overlap;
- baseline closed con trim iniziale/finale;
- PSD multitaper e bandpower assoluto;
- winsorizzazione globale sulle bande prima dei ratio;
- variazione logaritmica rispetto alla baseline;
- normalizzazione globale min-max con baseline inclusa;
- split dei risultati a fine pipeline in TASK_RECORD.
"""


# =============================================================================
# ACQUISIZIONE, EPOCHING E BASELINE
# =============================================================================

SAMPLING_FREQ_HZ = 128.0

CHANS_ENUM = {
    'T7': 0,
    'T8': 1,
}

EPOCH_SEC = 4.0
STEP_SEC = 4.0
OVERLAP_SEC = 0.0

EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

BASELINE_START_OFFSET = 45
BASELINE_END_OFFSET = 15
BASELINE_TYPE = "closed"


# =============================================================================
# BANDE, RATIO E METRICHE
# =============================================================================

BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
}

FREQ_RANGE = (4, 25)
PSD_ALGORITHM = "multitaper"

RATIOS = {
    'tli': ('theta', 'alpha'),
    'btr': ('beta', 'theta'),
    'ei': ('alpha', 'beta', 'theta'),
    'bar': ('beta', 'alpha'),
}

ALPHA_WEIGHTS = {
    'tli': 1,
    'ei': 1,
    'bar': 1,
}

USE_BAND_AVG = False

METRICS_CONFIG = {
    "load": {
        "idx": 1,
        "folder": "1_cognitive_load",
        "fname": "cognitive_load",
        "bands": ["theta", "alpha"],
        "ratios": ["tli"],
        "label": "Cognitive Load",
    },
    "att": {
        "idx": 2,
        "folder": "2_attention",
        "fname": "attention",
        "bands": ["betaL", "betaH"],
        "ratios": ["ei", "btr"],
        "label": "Attention",
    },
    "stress": {
        "idx": 3,
        "folder": "3_stress",
        "fname": "stress",
        "bands": ["betaH", "alpha", "beta"],
        "ratios": ["bar"],
        "label": "Stress",
    },
}


# =============================================================================
# PREPROCESSING E POST-PROCESSING
# =============================================================================

HIGHPASS_FREQ_HZ = 2.0
LOWPASS_FREQ_HZ = 35.0
NOTCH_FREQ_HZ = 50.0, 60.0

BASELINE_CENTER_STAT = 'median'
BASELINE_SCALE_STAT = 'iqr'

WINSOR_LOWER_Q = 0.05
WINSOR_UPPER_Q = 0.95

NORM_TYPE = "minmax"


# =============================================================================
# PLOTTER
# =============================================================================

THRESH_MODE = "tertile"
CLIP_TARGETS = ["ratio"]

Y_PLOT_RANGE_RATIOS = "threshold"
Y_PLOT_RANGE_BANDS = "continue"
PLOT_TOOLTIPS = True
