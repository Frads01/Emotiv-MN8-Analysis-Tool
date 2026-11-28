"""EEG analysis configuration and processing constants."""

import numpy as np


# =============================================================================
# ACQUISITION AND SAMPLING PARAMETERS
# =============================================================================

# Sampling frequency of the EEG signal (Hz).
# Values: float > 0 (e.g. 128.0, 256.0)
SAMPLING_FREQ_HZ = 128.0

# EEG channels available on the acquisition device.
# Values: list[str] (e.g. ['T7', 'T8'] for Emotiv MN8)
CHANS_MN8 = ['T7', 'T8']

# Mapping of the channels to integer indexes (0-based).
# Values: dict[str, int]
CHANS_ENUM_MN8 = {'T7': 0, 'T8': 1}

# The active channel mapping.
# Values: dict[str, int]
CHANS_ENUM = CHANS_ENUM_MN8


# =============================================================================
# EPOCHING PARAMETERS
# =============================================================================

# Use the band powers precomputed by the Emotiv software instead of the raw PSD.
# Values: bool (True, False)
USE_EMOTIV_BANDS = False

# Enables the processing pipeline specific to Emotiv recordings.
# Values: bool (True, False)
# NOT READ by the code. It is kept because the upper-case constants are saved
# in analysis_settings.json and ANALYSIS_MULTI compares them to decide whether
# a record must be reprocessed: removing it would change that file.
EMOTIV_PROCESSING = False

# Sampling frequency of the Emotiv precomputed band powers (Hz).
# Values: float > 0 (typically 8.0)
EMOTIV_BANDS_SFREQ_HZ = 8.0

# Duration of each analysis epoch/window, in seconds.
# Values: float > 0 (e.g. 1.0, 2.0, 4.0)
EPOCH_SEC = 4.0

# Step (stride) of the sliding window, in seconds.
# Values: float > 0, typically <= EPOCH_SEC (e.g. 0.5, 1.0, 2.0, 4.0)
STEP_SEC = 0.5 if not USE_EMOTIV_BANDS else 1/EMOTIV_BANDS_SFREQ_HZ

# Overlap between consecutive windows (seconds).
# Values: float >= 0 (computed as EPOCH_SEC - STEP_SEC)
OVERLAP_SEC = EPOCH_SEC - STEP_SEC

# Power spectral density (PSD) estimation algorithm.
# Values: "multitaper" | "welch"
PSD_ALGORITHM = "welch"

# Welch parameters (used if PSD_ALGORITHM == "welch"): 1 s segments, 50% overlap,
# Hann window, linear detrend per segment, spectral density (scipy.signal.welch).
WELCH_NPERSEG = 128
WELCH_NOVERLAP = 64
WELCH_WINDOW = "hann"
WELCH_DETREND = "linear"
WELCH_SCALING = "density"

# Number of samples per epoch.
# Values: int > 0 (computed as int(SAMPLING_FREQ_HZ * EPOCH_SEC))
EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)

# Number of samples between the starts of consecutive epochs.
# Values: int > 0 (computed as int(SAMPLING_FREQ_HZ * STEP_SEC))
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)

# Number of samples shared by consecutive epochs.
# Values: int >= 0 (computed as int(SAMPLING_FREQ_HZ * OVERLAP_SEC))
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

# Enables the automatic rejection of epochs with voltage artifacts.
# Values: bool (True, False)
DO_REJECT = True

# Peak-to-peak amplitude threshold for artifact rejection (volts).
# Values: float > 0 (e.g. 250e-6 = 250 µV, 300e-6 = 300 µV)
REJECT_VOLT_V = 175e-6

# Minimum Emotiv EEG quality (%), used by PLOTTER to mark the samples to discard:
# a sample is discarded when EQ.OVERALL is below it (a sample at the threshold is
# kept; the channels EQ.T7 / EQ.T8 do not count). The analysis pipeline does not use it.
# Values: float in [0.0, 100.0] (e.g. 50.0)
EQ_REJECT_THRESH = 50.0

# =============================================================================
# BASELINE PARAMETERS
# =============================================================================

# RANGE: [0s, 180s]
# Seconds to discard at the start of the baseline recording.
# Values: int | float >= 0 (e.g. 0, 5, 10)
BASELINE_START_OFFSET = 55

# Seconds to discard at the end of the baseline recording.
# Values: int | float >= 0 (e.g. 0, 5, 10)
BASELINE_END_OFFSET = 5

# Baseline condition used for normalization and variations.
# Values: "closed" (eyes closed) | "open" (eyes open)
BASELINE_TYPE = "closed"


# =============================================================================
# FREQUENCY BANDS
# =============================================================================

# EEG frequency bands (Hz).
# Values: dict[str, tuple[float, float]], with (fmin, fmax) tuples in [0.5, 50.0]
BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
    # 'gamma': (25, 45),
}

# Overall frequency range (fmin, fmax) for the total power and the filtering (Hz).
# Values: tuple[float, float] (e.g. (4, 25))
FREQ_RANGE = (4, 25)



# =============================================================================
# RATIOS AND COGNITIVE METRICS
# =============================================================================

# Ratios between EEG bands:
#   - 'tli': Theta/Alpha Index (Theta / Alpha)
#   - 'btr': Beta/Theta Ratio (Beta / Theta)
#   - 'ei':  Engagement Index (Beta / (Theta + Alpha))
#   - 'bar': Beta/Alpha Ratio (Beta / Alpha)
# Values: dict[str, tuple[str, ...]] with band names matching the keys of BANDS
RATIOS = {
    'tli': ('theta', 'alpha'),           # Theta/Alpha Index
    'btr': ('beta', 'theta'),           # Beta High/Theta Ratio
    'ei': ('alpha', 'beta', 'theta'),   # Engagement Index
    'bar': ('beta', 'alpha')            # Beta High/Alpha Ratio
}

# Multiplicative weights applied to the alpha band when computing the ratios.
# Values: dict[str, float | int], with values >= 0 (default 1 or 1.0)
ALPHA_WEIGHTS = {
    'tli': 1,
    'ei':  1,
    'bar': 1
}

# Pipeline and output configuration of the cognitive dimensions.
# Values: dict[str, dict] containing:
#   - "idx": int (progressive order)
#   - "folder": str (output folder name)
#   - "fname": str (prefix of the saved files)
#   - "bands": list[str] (names of the associated bands)
#   - "ratios": list[str] (names of the associated ratios)
#   - "label": str (display label)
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

# Order of the Butterworth IIR filter.
# Values: int >= 1 (typically 2, 4 or 5)
BUTTER_ORDER = 2

# Cut-off frequency of the high-pass filter (Hz).
# Values: float > 0 (e.g. 0.5, 1.0, 2.0)
HIGHPASS_FREQ_HZ = 2.0

# Cut-off frequency of the low-pass filter (Hz).
# Values: float > HIGHPASS_FREQ_HZ (e.g. 30.0, 35.0, 45.0)
LOWPASS_FREQ_HZ = 35.0

# Frequencies of the power-line notch (band-stop) filter (Hz).
# Values: float | tuple[float, ...] (e.g. 50.0, 60.0 or (50.0, 60.0))
NOTCH_FREQ_HZ = 50.0, 60.0

# Precomputed IIR filter coefficients (numerator "b", denominator "a").
# Values: dict[str, np.ndarray]
# NOT READ by the code. It is kept because the upper-case constants are saved
# in analysis_settings.json and ANALYSIS_MULTI compares them to decide whether
# a record must be reprocessed: removing it would change that file.
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}


# =============================================================================
# NORMALIZATION AND PREPROCESSING PARAMETERS
# =============================================================================

# Interpolate the epochs that are missing or dropped by artifact rejection.
# Values: bool (True, False)
INTERPOLATE_MISSING_EPOCHS = True

# How the missing epochs are filled when INTERPOLATE_MISSING_EPOCHS is True.
# The epochs after the last valid one take its value with both methods.
# Values: "pchip" | "linear"
#   - "pchip": monotone cubic curve through the epochs around the gap, never beyond their values
#   - "linear": straight line between the epochs around the gap
MISSING_EPOCHS_INTERPOLATION = "pchip"

# If True, dedicated parameters are applied to the whole session (FULL_RECORD)
# and to the single tasks (TASK_RECORD).
# Values: bool (True, False)
SEPARATE_RECORD_PIPELINES = True

# If True, the ratios use the band powers averaged over the channels before the division.
# Values: bool (True, False)
USE_BAND_AVG = False

# Compute the relative power (band power divided by the total power in FREQ_RANGE).
# Values: bool (True, False)
GET_RELATIVE_POWER = False

# Apply the natural log transform to the band powers (ln(x)).
# Values: bool (True, False)
GET_LOG_POWER = False

# Standardize the variations by the standard deviation of the baseline.
# Values: bool (True, False)
USE_STD_FOR_VARIATION = False

# Number of standard deviations used to flag or clip outliers.
# Values: float > 0 (e.g. 2.0, 2.5, 3.0)
# NOT READ by the code. It is kept because the upper-case constants are saved
# in analysis_settings.json and ANALYSIS_MULTI compares them to decide whether
# a record must be reprocessed: removing it would change that file.
STD_LIM = 2.5

# Log variation: 10*log10(task / baseline), in decibels.
# Values: bool (True, False)
USE_LOG_FOR_VARIATION = False

# Central-tendency statistic of the baseline used for the variations.
# Values: 'median' | 'mean'
BASELINE_CENTER_STAT = 'median'

# Dispersion statistic of the baseline used for the variations / standardization.
# Values: 'iqr' | 'std' | 'mad' | 'mad_scaled'
BASELINE_SCALE_STAT = 'iqr'

# Subtract the baseline median from the variations after processing, to center them at 0.
# Values: bool (True, False)
BL_MEDIAN_AFTER_PROCESSING = False

# Global normalization of the metrics into [0, 1].
# Values: "minmax" | "center" | "exp"
#   - "minmax": classic linear min-max scaling clipped to [0, 1]
#   - "center": scaling centered at 0.5 using max(|vmin|, |vmax|)
#   - "exp": non-linear sigmoid scaling
NORM_TYPE = "minmax"

# Fixed (min, max) range for the normalization; if None it is computed from the data.
# Values: tuple[float, float] | None
NORM_RANGE = None

# Include the baseline data in the global normalization range and in the plots.
# Values: bool (True, False)
INCLUDE_BASELINE = True

# Draw the plot curves with continuous interpolation.
# Values: bool (True, False)
INTERPOLATE_GRAPHS = True

# Percentile limits of the thresholds in the metric plots: values beyond these
# limits are clipped to the limit itself.
# Values: float in [0, 100], with DOWNLIM < UPLIM
UPLIM = 97.5
DOWNLIM = 2.5

# Number of evenly spaced thresholds between DOWNLIM and UPLIM, both included.
# Values: 3 | 4
#   - 3: Low, Medium, High
#   - 4: Low, Normal, Moderate, High
N_THRESH = 4

# Tasks used to compute the limits and thresholds. The baseline always depends on INCLUDE_BASELINE.
# Values: "all" | "cognitive"
#   - "all": every task (cognitive and NextMind)
#   - "cognitive": only the tasks in VALIDATION_TASKS
THRESH_TASKS = "cognitive"

# Y-axis mode of the metric plots. The axis always stays in the unit of the metric.
# Values: "threshold" | "continue" | "discrete"
#   - "threshold": curves clipped to the percentile limits, thresholds labeled on the axis
#   - "continue": curves not clipped, no thresholds
#   - "discrete": like "threshold", with every value snapped to the nearest threshold
Y_PLOT_RANGE = "threshold"

# Baseline clipping: cut the values below the baseline, which is 0 in the variation plots.
# With "threshold" and "discrete" the first threshold coincides with the baseline.
# Values: bool (True, False)
BASELINE_PLOT_CLIP = False


# =============================================================================
# SMOOTHING PARAMETERS
# =============================================================================

# Enables the temporal smoothing of the metric curves.
# Values: bool (True, False)
SMOOTH_DATA = True

# Smoothing algorithm.
# Values: "filter" | "ssa"
#   - "filter": moving temporal filters (set by FILTER_TYPE)
#   - "ssa": Singular Spectrum Analysis (decomposition to extract the trend)
SMOOTH_TYPE = "filter"

# Number of leading singular components kept in the SSA reconstruction.
# Values: int >= 1 (typically 1, 2, 3)
SSA_DEGREE = 2

# Length of the smoothing window, in seconds.
# Values: int | float > 0 (e.g. 3, 5, 10)
FILTER_WINLEN_SEC = 5

# Length of the smoothing window, in epochs.
# Values: int >= 1 (computed as int(FILTER_WINLEN_SEC / STEP_SEC))
FILTER_WINLEN_EPOCH = int(FILTER_WINLEN_SEC / STEP_SEC)

# Moving filter applied when SMOOTH_TYPE == "filter".
# Values: "median" | "sma" | "ema" | "ewma" | "savgol" | "lowess" | "hampel"
#   - "median": moving median (robust to isolated spikes)
#   - "sma": simple moving average (uniform filter)
#   - "ema": exponential moving average
#   - "ewma": exponentially weighted moving average
#   - "savgol": Savitzky-Golay polynomial filter
#   - "lowess": Locally Weighted Scatterplot Smoothing
#   - "hampel": Hampel filter (outliers replaced using local median and MAD)
FILTER_TYPE = "median"

# Polynomial degree of the Savitzky-Golay filter.
# Values: int >= 1 (typically 2 or 3; must be smaller than the filter window)
SAVGOL_DEGREE = 2

# Number of standard deviations / MADs for the Hampel filter threshold.
# Values: float > 0 (typically 2.5, 3.0)
HAMPEL_SIGMAS = 3.0


# =============================================================================
# DEFAULT SETTINGS
# =============================================================================

# Processing parameters for the whole continuous recording (FULL_RECORD).
# Values: dict with the epoching, filtering, rejection and normalization parameters
FULL_RECORD_SETTINGS = {
    "EPOCH_SEC": EPOCH_SEC,
    "STEP_SEC": STEP_SEC,
    "DO_REJECT": DO_REJECT,
    "REJECT_VOLT_V": REJECT_VOLT_V,
    "SMOOTH_DATA": SMOOTH_DATA,
    "SMOOTH_TYPE": SMOOTH_TYPE,
    "FILTER_WINLEN_SEC": FILTER_WINLEN_SEC,
    "FILTER_TYPE": FILTER_TYPE,

    "INTERPOLATE_MISSING_EPOCHS": False,
    "USE_LOG_FOR_VARIATION": True,
    "BL_MEDIAN_AFTER_PROCESSING": False,
}

# Processing parameters for the task-segmented recordings (TASK_RECORD).
# Values: dict with the epoching, filtering, rejection and normalization parameters
TASK_RECORD_SETTINGS = {
    "EPOCH_SEC": EPOCH_SEC,
    "STEP_SEC": STEP_SEC,
    "DO_REJECT": DO_REJECT,
    "REJECT_VOLT_V": REJECT_VOLT_V,
    "SMOOTH_DATA": SMOOTH_DATA,
    "SMOOTH_TYPE": SMOOTH_TYPE,
    "FILTER_WINLEN_SEC": FILTER_WINLEN_SEC,
    "FILTER_TYPE": FILTER_TYPE,

    "INTERPOLATE_MISSING_EPOCHS": True,
    "USE_LOG_FOR_VARIATION": False,
    "BL_MEDIAN_AFTER_PROCESSING": False,
}


# =============================================================================
# EMOTIV PERFORMANCE METRICS
# =============================================================================

# Emotiv performance-metric (PM) channels to process.
# Values: list[str] (e.g. ['PM.CognitiveStress', 'PM.Attention'])
# NOT READ by the code. It is kept because the upper-case constants are saved
# in analysis_settings.json and ANALYSIS_MULTI compares them to decide whether
# a record must be reprocessed: removing it would change that file.
PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# =============================================================================
# VISUALIZATION OPTIONS
# =============================================================================


# Show interactive tooltips with details when hovering the plots.
# Values: bool (True, False)
PLOT_TOOLTIPS = False


# Similarity/distance measure used to evaluate and rank the candidates against the target.
# Values: "cosine" | "spearman" | "euclidean" | "dtw" (or "dwt")
#   - "cosine": cosine similarity
#   - "spearman": Spearman rank correlation (spearman_rho)
#   - "euclidean": standard Euclidean distance
#   - "dtw" / "dwt": Dynamic Time Warping distance
EVALUATION_MODE = "cosine" # ['spearman', 'euclidean', 'cosine', 'dwt']


# =============================================================================
# VALIDATION AND COHERENCE CONSTANTS
# =============================================================================

# >>> full
# Subjects left out of the per-session groups of variation_summary.xlsx
# ('Calibration <n>', 'Vise Task <n>').
# They still count everywhere else: session lists, per-subject evaluation and
# cosine similarity, cognitive tasks
# and the NextMind transitions.
# Values: list[str], subject codes (e.g. ['Sub149']) or full folder names
IGNORE_RECORDINGS = ["Sub149", "Sub153"]
# <<< full

# Column names of the band powers in the *_bp.csv files.
# Canonical form: band.<band>.<channel>, with the channel in the last position.
# Values: list[str]
BP_METRICS_RAW = [
    'band.theta.T7', 'band.theta.T8',
    'band.alpha.T7', 'band.alpha.T8',
    'band.betaL.T7', 'band.betaL.T8',
    'band.betaH.T7', 'band.betaH.T8',
]

# Column names of the averaged cognitive ratios in the *_ratio.csv files.
# Canonical form: ratio.<index>.<channel>.
# Values: list[str]
RATIO_METRICS_RAW = [
    'ratio.tli.avg', 'ratio.ei.avg', 'ratio.bar.avg',
]

# Mapping from band metric to the median column of the baseline statistics.
# Values: dict[str, str]
BP_STATS_MEDIAN_COL = {
    m: f'{m}.median' for m in BP_METRICS_RAW
}

# Mapping from ratio metric to the median column of the baseline statistics.
# Values: dict[str, str]
RATIO_STATS_MEDIAN_COL = {
    m: f'{m}.median' for m in RATIO_METRICS_RAW
}

# Cognitive tasks considered by the validation analysis.
# Values: list[str] (e.g. ['stroop', 'sart', 'arithmetic'])
VALIDATION_TASKS = ['stroop', 'sart', 'arithmetic']

# Emotiv reference metric of each cognitive dimension ('pm.stress', 'pm.attention').
# Values: dict[str, str]
METRIC_EMOTIV_REF = {
    'stress': 'pm.stress',
    'att':    'pm.attention',
}

# External datasets/models used as validation references ('sam40', 'stew').
# Values: dict[str, str]
METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

# Plot settings and file patterns of the normalized ratio files.
# Values: dict[str, dict] containing file_glob, column, label, color
RATIO_METRIC_CFG = {
    'tli': {'file_glob': '1_*cognitive_load*_norm.csv', 'column': 'ratio.tli.avg', 'label': 'TLI (Cognitive Load)', 'color': '#4C72B0'},
    'ei':  {'file_glob': '2_*attention*_norm.csv',      'column': 'ratio.ei.avg',  'label': 'EI (Attention)',         'color': '#DD8452'},
    'bar': {'file_glob': '3_*stress*_norm.csv',         'column': 'ratio.bar.avg', 'label': 'BAR (Stress)',           'color': '#55A868'},
}

# If True, the phases of the NextMind task are plotted in a single aggregated subplot.
# Values: bool (True, False)
PLOT_NEXTMIND_AS_SINGLE_PLOT = False

# PLOTTER tabs of the NextMind tasks (ignored when PLOT_NEXTMIND_AS_SINGLE_PLOT is True):
# if True, every calibration / Vise Challenge gets its own tab, otherwise all the
# calibrations share one tab and all the challenges share another one.
# Values: bool (True, False)
PLOT_NEXTMIND_SPLIT_CALIBRATION = False
PLOT_NEXTMIND_SPLIT_VISE = False

# PLOTTER: if True, only the first Vise Challenge (vise1) is shown, the later
# ones (vise2, ...) are hidden; changeable from the OPZIONI tab.
# Values: bool (True, False)
PLOT_HIDE_LATER_VISE = True

# PLOTTER: if True, the selected metrics (CL, CS, ATT) share one plot per task, main
# channel only (T7/T8 hidden), each scaled on its own thresholds so that the
# N_THRESH threshold levels coincide. Also switchable from the PLOTTER window.
# Values: bool (True, False)
PLOT_METRICS_COMBINED = True

# PLOTTER display defaults (all changeable from the OPZIONI tab of the window):
# the dashed line of the baseline median (variation 0) in the metric plots,
# the max confidence table next to the calibration plots, and the factor that
# scales every text of a plot (1.0 = normal; larger texts also in the saved PDF).
# Values: bool, bool, float > 0 (e.g. 1.0, 1.2, 1.5, 2.0)
PLOT_SHOW_BASELINE = False
PLOT_SHOW_CALIBRATION_BOX = True
PLOT_FONT_SCALE = 1.25

# PLOTTER curve colors by meaning (also changeable from the OPZIONI tab): cognitive
# load (CL, and the STEW workload), stress (CS, PM stress, MSD), attention (AT, PM
# attention). Default: the colors of the thesis plots (blue, orange, green).
# Values: str, matplotlib colors (e.g. "#0072B2")
PLOT_COLOR_CL = "#0072B2"
PLOT_COLOR_CS = "#FF8000"
PLOT_COLOR_AT = "#00CC00"

# Text size factors of the curve export ("Esporta curve (PDF)" of PLOTTER), the
# style of the thesis plots: the single plots (cognitive tasks, vise1) and the
# calibrations side by side. The export uses the colors above, not the window ones.
# Values: float > 0
EXPORT_FONT_SCALE = 2.4
EXPORT_FONT_SCALE_CALIBRATION = 1.8

# Mapping from internal task identifier to the short label used in the plots.
# Values: dict[str, str]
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

# Canonical execution/display order of the tasks.
# Values: list[str]
ALL_TASKS_ORDERED = ['baseline', 'arithmetic', 'sart', 'stroop', 'nextmind']

# Mapping of the tasks to the inference file suffixes and the metric file prefixes.
# Values: dict[str, dict[str, str]]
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

