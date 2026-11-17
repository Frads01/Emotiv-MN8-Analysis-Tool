# Processing pipeline (`MAIN.py`)

How one recording becomes features and cognitive metrics. `MAIN.py` is normally started by `ANALYSIS_SINGLE.py` or `ANALYSIS_MULTI.py`, but it can also be run on its own:

```bash
python MAIN.py --raw-path "C:\full\path\to\RECORDS\Sub76__...\recording.pm.bp.csv"
```

---

## 1. Input

For each recording folder (see [`RECORDS/README.md`](../RECORDS/README.md)):

- the Emotiv export `*.pm.bp.csv` (EEG channels T7/T8 and the Emotiv Performance Metrics), or an `.edf`;
- the `*_intervalMarker.csv` with the start (`timestamp`, `latency`) and `duration` of every task.

**Split sessions.** Some subjects have their session spread over two folders (for example Sub123 = 123 + 124). The mapping is in `RECORDS/notes.csv` and is resolved by `DataManager.get_subject_recording_folders()`: all the folders of the subject are processed together and the results go into the folder of the primary recording.

**Marker selection** (`DataManager.is_marker_valid` and `filter_and_select_subject_markers`):

- markers with non-finite or negative values, or more than 5 hours from the session start, are discarded;
- Vise Challenge markers are discarded if `nextmind_results.csv` reports an aborted run;
- baseline: the closed-eyes baseline of the primary recording;
- Stroop, SART, Arithmetic: exactly one each, the last valid one;
- NextMind calibration: every valid occurrence;
- Vise Challenge: the last two valid occurrences.

## 2. Signal conditioning

`MNEProcessing` (in `modules/processing`):

1. notch filter at `NOTCH_FREQ_HZ` (50 and 60 Hz);
2. band-pass filter `HIGHPASS_FREQ_HZ`–`LOWPASS_FREQ_HZ` (2–35 Hz);
3. DC offset removal (per-channel mean);
4. epoching into windows of `EPOCH_SEC` (4 s) every `STEP_SEC` (0.25 s); with `DO_REJECT` the epochs whose peak-to-peak amplitude exceeds `REJECT_VOLT_V` (200 µV) are dropped.

The whole recording is epoched once, and two flows run in sequence on it, each with its own settings (`FULL_RECORD_SETTINGS`, `TASK_RECORD_SETTINGS`):

| Flow | What it produces | Differences |
| :--- | :--- | :--- |
| **FULL_RECORD** | continuous curves of the whole session, used by the validation | no interpolation of dropped epochs, log (dB) variations |
| **TASK_RECORD** | the same features split by task (baseline, Stroop, SART, ...) | dropped epochs interpolated (PCHIP, `MISSING_EPOCHS_INTERPOLATION`), percentage variations, baseline median subtracted after processing |

The TSception inference (see [NETWORK.md](NETWORK.md)) runs in parallel, on its own thread.

## 3. Features (`modules/features`)

**Band powers.** The PSD of each epoch is computed with Welch (1 s Hann segments, 50% overlap, linear detrend) or multitaper (`PSD_ALGORITHM`). The power of each band in `BANDS` is the integral of the PSD (Simpson's rule), in µV²; the upper edge of a band is excluded so that adjacent bands share no bin.

| Band | Range (Hz) |
| :--- | :--- |
| theta | 4–7 |
| alpha | 8–12 |
| betaL | 12–16 |
| betaH | 16–25 |
| beta | 12–25 |

**Cognitive ratios** (`Indexes`), per channel and for the `avg` of T7/T8:

| Ratio | Formula | Construct |
| :--- | :--- | :--- |
| `tli` (Task Load Index) | theta / alpha | cognitive load |
| `bar` (Beta/Alpha Ratio) | betaH / alpha | stress |
| `ei` (Engagement Index) | betaH / (alpha + theta) | attention |
| `btr` (Beta/Theta Ratio) | betaH / theta | attention |

**Statistics.** For every band and ratio, the ten statistics of `STAT_KEYS` (mean, median, std, MAD, scaled MAD, quartiles, IQR, min, max) are computed over the epochs of each task.

**Baseline variations** (`Variations.calculate_variation`). Each value is compared with the baseline center (`BASELINE_CENTER_STAT`, median) and scale (`BASELINE_SCALE_STAT`, IQR):

| Setting | Formula |
| :--- | :--- |
| `USE_STD_FOR_VARIATION` | (x − center) / scale |
| `USE_LOG_FOR_VARIATION` | 10 · log10(x / center), in dB |
| neither (default) | x / center · 100 − 100, in % (ERD/ERS) |

## 4. Cognitive metrics (`modules/metrics`)

`StdMetrics` groups the variations into the three dimensions of `METRICS_CONFIG`:

| Metric | Folder | Bands | Ratios |
| :--- | :--- | :--- | :--- |
| Cognitive load | `1_cognitive_load` | theta, alpha | tli |
| Attention | `2_attention` | betaL, betaH | ei, btr |
| Stress | `3_stress` | betaH, alpha, beta | bar |

Then:

1. **Smoothing** (`SMOOTH_DATA`): a moving median of `FILTER_WINLEN_SEC` (5 s) by default; other filters and SSA are available (`SMOOTH_TYPE`, `FILTER_TYPE`). In TASK_RECORD each task is smoothed on its own, padded with the neighboring samples so that the task edges are not distorted.
2. **Global normalization** (`global_normalization`): every band/ratio is mapped to [0, 1] with the min/max of all the tasks of the subject (`NORM_TYPE`, `minmax` by default). The normalized values are saved in the `*_norm` files.
3. **Baseline reference** (`normalize_baseline_reference`): where the baseline falls in that [0, 1] range, saved in `baseline_reference/baseline_reference_norm.csv` and drawn as a reference line in the plots.
4. **External references**: the Emotiv indexes (`pm.stress`, `pm.attention`) and the TSception predictions (`tsc.stew`, `tsc.msd`) are interpolated on the epoch timestamps and stored in three versions: `raw`, `smoothed` (same smoothing as the EEG) and `scaled` (min-max over the valid tasks).

## 5. Output layout

```
RESULTS/<recording>/
├── analysis_settings.json       # constants used, checkpoints, run status (used by ANALYSIS_MULTI's cache)
├── baseline_reference/
├── FULL_RECORD/                 # FULL_RECORD_1, _2 for split sessions
│   ├── 1_cognitive_load/        # <idx>_<subject>_cognitive_load(.csv|.json) and *_norm
│   ├── 2_attention/
│   ├── 3_stress/
│   ├── variations/
│   ├── baseline_reference/
│   └── INFERENCE/               # TSception predictions of the whole session
└── TASK_RECORD/
    ├── ANALYSIS_RES/<task>/     # bp/, ratio/, variations/, 1_cognitive_load/, 2_attention/, 3_stress/
    └── INFERENCE/               # TSception predictions per task
```

Column names follow one canonical form, with the channel last: `band.<band>.<channel>`, `ratio.<index>.<channel>` and, for statistics, `band.<band>.<channel>.<statistic>` (e.g. `band.theta.T7.median`, `ratio.tli.avg`).

---

## 6. Configuration reference (`modules/CONSTANTS.py`)

Every constant is documented in the file itself; these are the ones you are most likely to change.

| Group | Constant | Default | Meaning |
| :--- | :--- | :--- | :--- |
| Acquisition | `SAMPLING_FREQ_HZ` | 128.0 | EEG sampling rate (Hz) |
| | `CHANS_MN8` | `['T7', 'T8']` | channels used |
| Epoching | `EPOCH_SEC` / `STEP_SEC` | 4.0 / 0.25 | window length and step (s) |
| | `PSD_ALGORITHM` | `"welch"` | `"welch"` or `"multitaper"` |
| | `DO_REJECT` / `REJECT_VOLT_V` | True / 200e-6 | peak-to-peak epoch rejection |
| | `INTERPOLATE_MISSING_EPOCHS` / `MISSING_EPOCHS_INTERPOLATION` | True / `"pchip"` | fill the dropped epochs (TASK_RECORD); `"pchip"` (monotone curve, no invented peaks) or `"linear"` |
| | `EQ_REJECT_THRESH` | 50.0 | EEG quality (`EQ.OVERALL`, %) at or below which intervals are marked as dirty in the plots (also when T7 or T8 is 0) |
| Filtering | `HIGHPASS_FREQ_HZ` / `LOWPASS_FREQ_HZ` | 2.0 / 35.0 | band-pass edges (Hz) |
| | `NOTCH_FREQ_HZ` | 50.0, 60.0 | power-line notch (Hz) |
| Bands | `BANDS`, `FREQ_RANGE`, `RATIOS` | see above | band edges, total power range, ratio definitions |
| Variations | `BASELINE_CENTER_STAT` / `BASELINE_SCALE_STAT` | median / iqr | baseline statistics |
| | `USE_STD_FOR_VARIATION`, `USE_LOG_FOR_VARIATION` | False / False | variation formula (overridden per flow) |
| | `GET_RELATIVE_POWER`, `GET_LOG_POWER` | False / False | relative or log band power |
| Smoothing | `SMOOTH_DATA`, `SMOOTH_TYPE`, `FILTER_TYPE`, `FILTER_WINLEN_SEC` | True, filter, median, 5 | temporal smoothing |
| Normalization | `NORM_TYPE`, `INCLUDE_BASELINE` | minmax, True | [0, 1] mapping and whether the baseline enters the range |
| Plots | `Y_PLOT_RANGE`, `N_THRESH`, `UPLIM`/`DOWNLIM` | threshold, 4, 97.5/2.5 | Y axis of the metric plots |
| Validation | `EVALUATION_MODE` | `"cosine"` | primary similarity measure (see [VALIDATION.md](VALIDATION.md)) |
| | `IGNORE_RECORDINGS` | `["Sub149", "Sub153"]` | subjects left out of the per-session groups and of the sound sheets of `variation_summary.xlsx` (see [VALIDATION.md](VALIDATION.md)) |

`FULL_RECORD_SETTINGS` and `TASK_RECORD_SETTINGS` override some of these values for the two flows. Changing any upper-case constant makes `ANALYSIS_MULTI.py` reprocess the recordings, because their values are stored in `analysis_settings.json` and compared at the next run.
