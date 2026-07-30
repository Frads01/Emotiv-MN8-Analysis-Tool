# Crafting of Cognitive Metrics

This module is responsible for calculating cognitive metrics based on EEG band powers and their ratios. The process extracts variations from baseline, applies smoothing, and outputs the final metrics.

## Key Concepts and Workflow

1. **Extraction of Raw Variations**: For each epoch of a given task, the code extracts the band power and ratio variations compared to the baseline.
2. **Smoothing**: To reduce noise and artifact effects, the extracted variations are smoothed using configurable algorithms.
3. **Normalization/Scaling** (Applied post-raw extraction): Depending on the configuration, robust scaling and [0, 1] normalization may be applied globally to make the metrics comparable.

## Configuration Flags & Constants

The behavior of the metric calculations is heavily influenced by flags defined in `CONSTANTS.py`. Here are the most important ones:

### General Processing Flags
* `INTERPOLATE_MISSING_EPOCHS`: Interpolates values for discarded epochs.
* `GET_RELATIVE_POWER`: Determines whether to compute both absolute and relative band power (True) or just absolute (False).
* `GET_LOG_POWER`: Determines whether to compute absolute linear and logarithmic power (True) or just linear (False).
* `USE_STD_FOR_VARIATION`: If True, variation is calculated using standardization. If False, percentage change is used.
* `USE_LOG_FOR_VARIATION`: If True, logarithmic normalization is used for variation. If False, linear normalization is used.
* `USE_BAND_AVG`: If True, ratio is calculated as the ratio of band averages per channel. If False, ratio is the average of ratios per channel.

### Scaling and Outliers
* `IS_ROBUST_SCALING`: If True, uses robust scaling `(x - median_var) / iqr_var`. If False, uses raw percentage changes.
* `CLIP_OUTLIERS`: If True, clips outliers to `±ROBUST_CLIP_IQR` units of IQR after scaling.
* `ROBUST_CLIP_IQR`: The multiplier of IQR for clipping outliers (default is 3.0).

### Smoothing Configuration
* `SMOOTH_DATA`: Enables (True) or disables (False) smoothing of the data.
* `SMOOTH_WIN_SECS`: The length of the smoothing window in seconds.
* `SMOOTH_WIN_LEN`: The length of the smoothing window in epochs (calculated as `SMOOTH_WIN_SECS / STEP_SEC`).
* `SMOOTH_MODE`: The algorithm used for smoothing. Options are:
  * `"sma"`: Simple Moving Average
  * `"ema"`: Exponential Moving Average
  * `"median"`: Median Filter
  * `"savgol"`: Savitzky-Golay Filter
  * `"lowess"`: Locally Weighted Scatterplot Smoothing
  * `"hampel"`: Hampel MAD Filter (removes local outlier spikes exceeding HAMPEL_SIGMAS)
* `SAVGOL_DEGREE`: The degree of the polynomial for the Savitzky-Golay filter (default is 2).
* `HAMPEL_SIGMAS`: The threshold in MAD sigmas for the Hampel filter (default is 3.0).

### Cognitive Metrics Configuration
Defined in the `METRICS_CONFIG` dictionary in `CONSTANTS.py`:
* **Cognitive Load**: Uses the `theta` and `alpha` bands and the `tli` (Theta/Alpha Index) ratio.
* **Attention**: Uses the `betaL` band and the `ei` (Engagement Index: alpha, beta, theta) ratio.
* **Stress**: Uses the `betaH` and `alpha` bands, and the `bar` (Beta High/Alpha Ratio).