"""EEG analysis configuration and processing constants."""

import numpy as np


# =============================================================================
# ACQUISITION AND SAMPLING PARAMETERS
# =============================================================================

SAMPLING_FREQ_HZ = 128.0

# Available EEG channels
CHANS_MN8 = ['T7', 'T8']

CHANS_ENUM_MN8 = {'T7': 0, 'T8': 1}

CHANS_ENUM = CHANS_ENUM_MN8


# =============================================================================
# EPOCHING PARAMETERS
# =============================================================================

USE_EMOTIV_BANDS = True
EMOTIV_PROCESSING = False
EMOTIV_BANDS_SFREQ_HZ = 8.0

EPOCH_SEC = 4.0
STEP_SEC = 4.0 if not USE_EMOTIV_BANDS else 1/EMOTIV_BANDS_SFREQ_HZ
OVERLAP_SEC = EPOCH_SEC - STEP_SEC
PSD_ALGORITHM = "multitaper"

EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

DO_REJECT = False
REJECT_VOLT_V = 300e-6
EQ_REJECT_THRESH = 50.0

# =============================================================================
# BASELINE PARAMETERS
# =============================================================================

# RANGE: [0s, 180s]
BASELINE_START_OFFSET = 5
BASELINE_END_OFFSET = 5
BASELINE_TYPE = "closed"


# =============================================================================
# BANDE DI FREQUENZA
# =============================================================================

# Definizione delle bande di frequenza EEG (Hz)
BANDS = {
    'theta': (4, 7),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
    # 'gamma': (25, 45),
}

# Range for total power calculation (Hz)
FREQ_RANGE = (4, 25)

# Precomputed Emotiv bandpower column headers
pbt7_heads = ['POW.T7.Theta', 'POW.T7.Alpha', 'POW.T7.BetaL', 'POW.T7.BetaH']
pbt8_heads = ['POW.T8.Theta', 'POW.T8.Alpha', 'POW.T8.BetaL', 'POW.T8.BetaH']


# =============================================================================
# RATIOS AND COGNITIVE METRICS
# =============================================================================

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
# FILTERING PARAMETERS
# =============================================================================

BUTTER_ORDER = 2
HIGHPASS_FREQ_HZ = 2.0
LOWPASS_FREQ_HZ = 35.0
NOTCH_FREQ_HZ = 50.0, 60.0

FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}


# =============================================================================
# NORMALIZATION AND PREPROCESSING PARAMETERS
# =============================================================================

INTERPOLATE_MISSING_EPOCHS = True

# Separate processing profiles for continuous vs task-segmented data
SEPARATE_RECORD_PIPELINES = True

FULL_RECORD_SETTINGS = {
    "EPOCH_SEC": 4.0,
    "STEP_SEC": 0.5,
    "DO_REJECT": True,
    "INTERPOLATE_MISSING_EPOCHS": False,
    "REJECT_VOLT_V": 250e-6,
    "SMOOTH_DATA": True,
    "SMOOTH_TYPE": "filter",
    "FILTER_WINLEN_SEC": 5,
    "FILTER_TYPE": "median",
    "USE_LOG_FOR_VARIATION": True,
    "WINSORIZE": False,
    "BL_MEDIAN_AFTER_PROCESSING": False,
}

TASK_RECORD_SETTINGS = {
    "EPOCH_SEC": 4.0,
    "STEP_SEC": 0.5,
    "DO_REJECT": False,
    "INTERPOLATE_MISSING_EPOCHS": False,
    "REJECT_VOLT_V": 250e-6,
    "SMOOTH_DATA": True,
    "SMOOTH_TYPE": "filter",
    "FILTER_WINLEN_SEC": 5,
    "FILTER_TYPE": "median",
    "USE_LOG_FOR_VARIATION": False,
    "WINSORIZE": False,
    "WINSOR_LOWER_Q": 0.00,
    "WINSOR_UPPER_Q": 0.90,
    "WINSOR_ON_BANDS": False,
    "BL_MEDIAN_AFTER_PROCESSING": False,
}

USE_BAND_AVG = False

GET_RELATIVE_POWER = False
GET_LOG_POWER = True

USE_STD_FOR_VARIATION = False
STD_LIM = 2.5

USE_LOG_FOR_VARIATION = True

BASELINE_CENTER_STAT = 'median'
BASELINE_SCALE_STAT = 'iqr'

BL_MEDIAN_AFTER_PROCESSING = True

NORM_TYPE = "minmax"
NORM_RANGE = None

INCLUDE_BASELINE = True

INTERPOLATE_GRAPHS = True

THRESH_MODE = "tertile"
PLOT_NORM = "percentile"
MAD_SOURCE = "baseline"

Y_PLOT_RANGE = "threshold"
CLIP_PLOTTED_DATA = False

WINSORIZE       = True
WINSOR_ON_BANDS = True
WINSOR_LOWER_Q  = 0.10
WINSOR_UPPER_Q  = 0.90


# =============================================================================
# SMOOTHING PARAMETERS
# =============================================================================

SMOOTH_DATA = True
SMOOTH_TYPE = "filter"

SSA_DEGREE = 2

FILTER_WINLEN_SEC = 5
FILTER_WINLEN_EPOCH = int(FILTER_WINLEN_SEC / STEP_SEC)
FILTER_TYPE = "median"
SAVGOL_DEGREE = 2
HAMPEL_SIGMAS = 3.0


# =============================================================================
# EMOTIV PERFORMANCE METRICS
# =============================================================================

PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# =============================================================================
# VISUALIZATION OPTIONS
# =============================================================================

PLOT_RAW = False
PLOT_PSD = False

PLOT_BANDPOWERS = False
PLOT_RATIO = False
PLOT_VARIATIONS = False

PLOT_CORRELATION = False

PLOT_TOOLTIPS = False
PLOT_VALIDATION = False

EVALUATION_MODE = "cosine" # ['spearman', 'euclidean', 'cosine', 'dwt']


# =============================================================================
# VALIDATION AND COHERENCE CONSTANTS
# =============================================================================

IGNORE_RECORDINGS = []

BP_METRICS_RAW = [
    'theta.T7', 'theta.T8',
    'alpha.T7', 'alpha.T8',
    'betaL.T7', 'betaL.T8',
    'betaH.T7', 'betaH.T8',
]

RATIO_METRICS_RAW = [
    'tli.avg', 'ei.avg', 'bar.avg',
]

BP_STATS_MEDIAN_COL = {
    'theta.T7': 'theta.T7.median',
    'theta.T8': 'theta.T8.median',
    'alpha.T7': 'alpha.T7.median',
    'alpha.T8': 'alpha.T8.median',
    'betaL.T7': 'betaL.T7.median',
    'betaL.T8': 'betaL.T8.median',
    'betaH.T7': 'betaH.T7.median',
    'betaH.T8': 'betaH.T8.median',
}

RATIO_STATS_MEDIAN_COL = {
    'tli.avg': 'tli.avg.median',
    'ei.avg':  'ei.avg.median',
    'bar.avg': 'bar.avg.median',
}

VALIDATION_TASKS = ['stroop', 'sart', 'arithmetic']

METRIC_EMOTIV_REF = {
    'stress': 'pm.stress',
    'att':    'pm.attention',
}

METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

RATIO_METRIC_CFG = {
    'tli': {'file_glob': '1_*cognitive_load*_norm.csv', 'column': 'ratio.tli.avg', 'label': 'TLI (Cognitive Load)', 'color': '#4C72B0'},
    'ei':  {'file_glob': '2_*attention*_norm.csv',      'column': 'ratio.ei.avg',  'label': 'EI (Attention)',         'color': '#DD8452'},
    'bar': {'file_glob': '3_*stress*_norm.csv',         'column': 'ratio.bar.avg', 'label': 'BAR (Stress)',           'color': '#55A868'},
}

PLOT_NEXTMIND_AS_SINGLE_PLOT = False

TASK_SHORT_LABELS = {
    'baseline':        'BL Closed',
    'baseline_closed': 'BL Closed',
    'stroop':          'Stroop',
    'sart':            'SART',
    'arithmetic':      'Arithm',
    'nextmind_calibration': 'NextMind Cal',
    'vise_challenge':       'Vise',
    'nextmind':        'NextMind',
}

ALL_TASKS_ORDERED = ['baseline', 'arithmetic', 'sart', 'stroop', 'nextmind']

TASK_MAPPING = {
    'arithmetic': {
        'inf_suffix': 'Arithmetic',
        'c_load_prefix': '1_arithmetic_cognitive_load',
        'att_prefix': '2_arithmetic_attention',
        'str_prefix': '3_arithmetic_stress'
    },
    'sart': {
        'inf_suffix': 'SART',
        'c_load_prefix': '1_sart_cognitive_load',
        'att_prefix': '2_sart_attention',
        'str_prefix': '3_sart_stress'
    },
    'stroop': {
        'inf_suffix': 'Stroop',
        'c_load_prefix': '1_stroop_cognitive_load',
        'att_prefix': '2_stroop_attention',
        'str_prefix': '3_stroop_stress'
    }
}

