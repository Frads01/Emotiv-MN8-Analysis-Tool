import numpy as np


# --- GLOBAL PARAMS ---
TASKS = {
    0: 'Open Eyes Baseline',
    1: 'Closed Eyes Baseline',
    2: 'Stroop',
    3: 'NextMind'
}

SAMPLING_FREQ_HZ = 128.0            # MN8 Sampling frequency

EPOCH_SEC = 1.0                                         # Epoch length in seconds
STEP_SEC = 1.0                                            # Epoch slide in seconds
OVERLAP_SEC = EPOCH_SEC - STEP_SEC                      # Epoch overlap in seconds

EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

BASELINE_START_OFFSET = 3
BASELINE_END_OFFSET = 1

BUTTER_ORDER = 2
HIGHPASS_FREQ_HZ = 4.0              # High-pass filter cutoff frequency
LOWPASS_FREQ_HZ = 40.0              # Low-pass filter cutoff frequency
NOTCH_FREQ_HZ = 50.0                # Notch filter cutoff frequency

REJECT_VOLT_V = 100e-6              # Epoch rejection threshold

CHANS_ENUM = { 'T7': 0, 'T8': 1 }

SMOOTH_DATA = True
SMOOTH_WIN_SECS = 5
SMOOTH_WIN_LEN = int(SMOOTH_WIN_SECS / STEP_SEC)             # Number of epochs for smoothing (preferably odd)
SMOOTH_MODE = "median"                  # ("sma", "ema", "median", "sg", "lowess")

AVG_BY_CHAN = False                 # Whether to calculate ratios combination
                                    # TRUE -> ratio = mean of ratios per channel
                                    # FALSE -> ratio = ratio of band means per channel

# Set negative values to zero for Variations
ZERO_NEGATIVE_VALUES = True

# Std input data
ZSCORE_EPOCHS = False
DB_OUT = True

# Logarithmic normalization
IS_LOG = False

# Booleans for plotting
INTERPOLATE_GRAPHS = True
PRINT_PSD = False
PRINT_BANDPOWERS = False
PRINT_RATIO = False
PRINT_ERDS = False

SHOW_FINAL_COMB = True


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
    'btr': ('beta', 'theta'),
    'ei': ('alpha', 'beta', 'theta'),
    'bar': ('betaH', 'alpha'),
    'aa': ('alpha')
}


# --- EMOTIV METRICS ---
PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# --- METRICS NAMES ---
METRICS_CONFIG = {
    "cognload": {
        "bands": ["theta"],
        "ratios": ["tli"],
        "label": "Cognitive Load"
    },
    "att": {
        "bands": ["betaH"],
        "ratios": ["btr", "ei"],
        "label": "Attention"
    },
    "stress": {
        "bands": ["betaH"],
        "ratios": ["bar", "aa"],
        "label": "Stress"
    }
}

# --- EMOTIV HP FILTER COEFFS ---
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}