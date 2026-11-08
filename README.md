# Python EEG Analysis Tool for Emotiv Devices

A pipeline for preprocessing, feature extraction, neural inference, and statistical validation of EEG data collected from Emotiv MN8 (2 channels: T7, T8) and Emotiv Insight (5 channels: AF3, T7, Pz, T8, AF4).

---

## Quick start

```bash
git clone https://github.com/Frads01/python_eeg_analysis.git
cd python_eeg_analysis
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Then put your recordings in `RECORDS/` (see [Input data layout](#input-data-layout)) and run:

```bash
python ANALYSIS_SINGLE.py
```

> **Always run the scripts from the project root.** Paths such as `RECORDS/`, `RESULTS/` and `network/weights/` are resolved relative to the current folder.

Requirements: **Python 3.13** (tested with 3.13.9 on Windows 11). The scripts with a GUI (`PLOTTER.py`, `VALIDATION.py` mode 1, folder dialogs) need `tkinter`, which ships with the official Python installer for Windows.

---

## Overview

The toolkit provides an end-to-end workflow for cognitive state assessment (cognitive load, attention, and stress):

1. **Preprocessing & Feature Extraction (`MAIN.py`)**:
   - Ingests Emotiv raw data (`.csv` or `.edf`) and synchronization markers (`*_intervalMarker.csv`).
   - Applies signal conditioning (DC offset removal, notch filtering, bandpass filtering).
   - Segments signals by task and splits them into epochs.
   - Computes power spectral density (PSD) using Multitaper or Welch algorithms.
   - Computes absolute/relative frequency band powers (theta, alpha, beta low, beta high, beta) and cognitive ratios (e.g., Task Load Index, Beta/Theta Ratio, Engagement Index).
   - Normalizes task features against baseline periods using ERD/ERS percentage changes, logarithmic decibel ratios, or z-scores.

2. **Deep Neural Network Inference (`network/inference.py`)**:
   - Uses TSception convolutional networks trained on public benchmark datasets:
     - **MSD**: mental stress detection.
     - **STEW**: cognitive workload assessment.
   - Pre-trained LOSO weights are included in `network/weights/final_weights/`.
   - Automatically adapts input tensors to the device configuration (MN8 2-channel vs Insight multi-channel).

3. **Statistical Validation & Biomarker Discovery (`VALIDATION.py`)**:
   - Visual curve comparison of EEG metrics, Emotiv Performance Metrics (PM), and neural predictions.
   - Per-subject coherence evaluation: ADF stationarity test with automatic stationarization, Spearman correlation with Moving Block Bootstrap 95% CI, Ljung-Box autocorrelation checks, RMSE, cosine similarity, FastDTW.
   - Global meta-analysis (Fisher z) and ranking of the best EEG biomarker per cognitive target.
   - Summary reports: trends, questionnaires, NextMind settings, outlier subjects, single-subject summary.

4. **Orchestration & Visualization**:
   - **`ANALYSIS_SINGLE.py`**: full pipeline for one selected recording.
   - **`ANALYSIS_MULTI.py` / `ANALYSIS_MULTI+STATS.py`**: batch processing of all recordings, with caching, error isolation and (in `+STATS`) phase timing and statistics.
   - **`PLOTTER.py`**: interactive tabbed GUI to explore metrics across recording tasks.

---

## Repository Structure

```
├── MAIN.py                  # Preprocessing and feature extraction pipeline
├── ANALYSIS_SINGLE.py       # Full pipeline for a single recording
├── ANALYSIS_MULTI.py        # Batch pipeline across all subject records
├── ANALYSIS_MULTI+STATS.py  # Batch pipeline with warning capture and phase profiling
├── PLOTTER.py               # Interactive multi-tab GUI for metric plotting
├── VALIDATION.py            # Statistical validation, ranking and summary reports
├── requirements.txt
│
├── DOCS/
│   ├── VALIDATION.md        # Details of the validation methods and outputs
│   └── CORTEX_API.md        # Notes on the Emotiv Cortex API
│
├── modules/
│   ├── CONSTANTS.py         # Central configuration: sampling rate, filters, bands, ratios
│   ├── analysis_cli.py      # Shared helpers for the ANALYSIS_* runners
│   ├── logging_utils.py     # Console logging helpers
│   ├── features/            # Spectral analysis, band powers, cognitive ratios, variations
│   ├── metrics/             # Metric aggregation and Emotiv PM alignment
│   ├── processing/          # Data loading, MNE filtering, epoching, validation of inputs
│   ├── plotter/             # Plotting helpers and Tkinter GUI components
│   └── validation/          # Statistical evaluation and report generation
│
├── network/
│   ├── inference.py         # Neural inference on EEG recordings (TSception, PyTorch)
│   ├── networks.py          # Network architectures
│   ├── weights/
│   │   ├── final_weights/   # Pre-trained LOSO checkpoints: TSception-MSD, TSception-STEW
│   │   └── loso_results_tsception_{msd,stew}.csv   # Per-fold LOSO results
│   └── datasets/            # Official scripts to rebuild the training sets (raw data not included)
│       ├── MSD_DS/edf2npy.py
│       └── STEW_DS/dataset_gen.py
│
├── RECORDS/                 # Subject recordings (not included) + emotiv_plot_visualizer.py
└── RESULTS/                 # Created at run time: features, predictions, plots, validation tables
```

---

## Input Data Layout

Recordings go inside `RECORDS/`, one folder per recording, named `Sub<ID>*` (e.g., `RECORDS/Sub76__035507_26lug16/`).

Each folder contains:
- **EEG raw file**: `.pm.bp.csv` (Emotiv CSV export) or `.edf`.
- **Interval markers**: `*_intervalMarker.csv` with task labels and timestamps (`baseline_closed`, `arithmetic`, `sart`, `stroop`).
- **Optional task logs**: `game_info.csv`, `arithmetic_results.csv`, `sart_results.csv`, `stroop_results.csv`.

To inspect a raw Emotiv CSV in the browser: `python RECORDS/emotiv_plot_visualizer.py`.

---

## Configuration (`modules/CONSTANTS.py`)

Key parameters can be adjusted in [`modules/CONSTANTS.py`](modules/CONSTANTS.py):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `SAMPLING_FREQ_HZ` | `128.0` | EEG sampling frequency in Hertz. |
| `CHANS_MN8` | `['T7', 'T8']` | Channel configuration for Emotiv MN8. |
| `CHANS_INSIGHT` | `['AF3', 'T7', 'Pz', 'T8', 'AF4']` | Channel configuration for Emotiv Insight. |
| `EPOCH_SEC` / `STEP_SEC` | `4.0` / `4.0` | Epoch window length and step in seconds. |
| `PSD_ALGORITHM` | `"multitaper"` | Spectral estimation method (`"multitaper"` or `"welch"`). |
| `HIGHPASS_FREQ_HZ` | `4.0` | Highpass filter cutoff in Hz. |
| `LOWPASS_FREQ_HZ` | `45.0` | Lowpass filter cutoff in Hz. |
| `NOTCH_FREQ_HZ` | `50.0` | Notch filter frequency for power-line rejection. |
| `BANDS` | `theta, alpha, betaL, betaH, beta` | Frequency band boundaries. |
| `USE_LOG_FOR_VARIATION` | `False` | Computes variations in decibels (10·log10(P / P_base)). |
| `USE_STD_FOR_VARIATION` | `True` | Standardizes variations against the baseline standard deviation (z-score). |

---

## Usage

### Single subject

Runs `MAIN.py` → `network/inference.py` → validation on one recording:

```bash
python ANALYSIS_SINGLE.py
```

A dialog asks for the recording folder in `RECORDS/` and the weights folder (e.g., `network/weights/final_weights/TSception-MSD`).

### All subjects

```bash
python ANALYSIS_MULTI.py [--force] [--checkpoint-dir network/weights/final_weights/TSception-MSD]
python ANALYSIS_MULTI+STATS.py [--force]
```

Already processed recordings are reused from `RESULTS/`; `--force` recomputes everything.

### Preprocessing only

```bash
python MAIN.py --raw-path "C:\full\path\to\RECORDS\Sub76__...\recording.pm.bp.csv"
```

### Neural inference only

```bash
python network/inference.py --record-dir RECORDS/Sub76__035507_26lug16 --checkpoint-dir network/weights/final_weights/TSception-MSD --dataset msd
```

Other options: `--window <seconds>` (default 4.0), `--non-interactive`. Use `--dataset stew` with the `TSception-STEW` weights.

### Validation and reports

```bash
python VALIDATION.py                 # interactive menu
python VALIDATION.py --mode 4 --non-interactive
python VALIDATION.py --mode 10 --subject Sub146
```

| Mode | Operation |
| :--- | :--- |
| 1 | Show comparison curves (GUI; `--show-norm` / `--raw`) |
| 2 | Per-subject evaluation |
| 3 | Global evaluation |
| 4 | Per-subject + global evaluation (2 + 3) |
| 5 | Summary of changes/trends |
| 6 | Summary plots |
| 7 | Questionnaire data |
| 8 | NextMind settings |
| 9 | Extreme/outlier subjects |
| 10 | Single-subject summary (`--subject`, `--no-plots`) |

See [`DOCS/VALIDATION.md`](DOCS/VALIDATION.md) for the methods and output files.

### Interactive plotter

```bash
python PLOTTER.py [--y-range threshold|continue|discrete]
```

### Rebuilding the training datasets (optional)

Not needed to run the pipeline. See [`network/datasets/README.md`](network/datasets/README.md).

---

## Outputs

Everything is written to `RESULTS/`:
- `RESULTS/<Subject>/FULL_RECORD/`: whole-session features, variations, and neural predictions.
- `RESULTS/<Subject>/TASK_RECORD/`: task-segmented features, baseline-normalized variations, and plots.
- `RESULTS/validation/`: per-subject and global evaluation tables (e.g., `best_by_subject.xlsx`, `global_ranking.xlsx`, `GLOBAL_BEST.xlsx`) and summary reports.

---

## Creating the shareable zip

```bash
python tools/make_release.py
```

Builds `python_eeg_analysis_<version>.zip` in `dist/` from the last commit, leaving out tests, dev tools, generated plots and the files listed in `.gitattributes` (`export-ignore`). Uncommitted changes are **not** included.

---

## License

MIT License
