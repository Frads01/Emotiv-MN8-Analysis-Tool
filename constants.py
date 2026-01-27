import numpy as np


# --- GLOBAL PARAMS ---
TASKS = {
    0: 'Open Eyes Baseline',
    1: 'Closed Eyes Baseline',
    2: 'Stroop',
    3: 'NextMind'
}

SAMPLING_FREQ_HZ = 128.0            # Frequenza di campionamento MN8

EPOCH_SEC = 2.0                                         # Lunghezza epoca in secondi
STEP_SEC = 1.0                                            # Slide epoca in secondi
OVERLAP_SEC = EPOCH_SEC - STEP_SEC                      # Overlap epoca in secondi

EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

BASELINE_START_OFFSET = 3
BASELINE_END_OFFSET = 1

BUTTER_ORDER = 2
HIGHPASS_FREQ_HZ = 4.0              # Frequenza di taglio filtro passa-alto
LOWPASS_FREQ_HZ = 40.0              # Frequenza di taglio filtro passa-basso
NOTCH_FREQ_HZ = 50.0                # Frequenza di taglio filtro notch

REJECT_VOLT_V = 100e-6              # Soglia di rejection epoche

CHANS_ENUM = { 'T7': 0, 'T8': 1 }

SMOOTH_DATA = False
SMOOTH_WINDOW_LEN = 5               # N epoche su cui effettuare lo smoothing (pref numeri dispari)
SMOOTH_MODE = "median"                  # ("sma", "ema", "median", "sg", "lowess")

AVG_BY_CHAN = False                 # Bool per calcolare combinazione ratios
                                    # TRUE -> ratio = media delle ratio per canale
                                    # FALSE -> ratio = ratio delle medie delle bande per canale

# Azzera valori negativi per Variations
ZERO_NEGATIVE_VALUES = True

# Normalizzazione logaritmica
IS_LOG = False

# Bools per stampare grafici
INTERPOLATE_GRAPHS = True
PRINT_PSD = False
PRINT_BANDPOWERS = False
PRINT_RATIO = False
PRINT_ERDS = False

PRINT_COGNLOAD = True
PRINT_ATTENTION = True
PRINT_STRESS = True


# --- BANDS ---
BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
    'gamma': (25, 45),
}

# --- RATIOS ---
RATIOS = {
    'tli': ('theta', 'alpha'),
    'tbr': ('theta', 'beta'),
    'ei': ('alpha', 'betaH', 'theta'),
    'abr': ('alpha', 'betaH'),
}


# --- EMOTIV METRICS ---
PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# --- METRICS NAMES ---
METRICS_CONFIG = {
    "cognload": {
        "bands": ["theta", "alpha"],
        "ratios": ["tli"],
        "label": "Cognitive Load"
    },
    "att": {
        "bands": ["betaH", "theta"],
        "ratios": ["tbr"],
        "label": "Attention"
    },
    "stress": {
        "bands": ["betaH", "alpha"],
        "ratios": ["abr"],
        "label": "Stress"
    }
}

# --- EMOTIV HP FILTER COEFFS ---
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}