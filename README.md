# Python EEG Analysis Tool for Emotiv Devices

A high-performance pipeline for preprocessing, feature extraction, neural inference, and statistical validation of EEG data collected from Emotiv MN8 (2 channels: T7, T8) and Emotiv Insight (5 channels: AF3, T7, Pz, T8, AF4).

---

## Overview

The toolkit provides an end-to-end workflow designed for cognitive state assessment (cognitive load, attention, and stress):

1. **Preprocessing & Feature Extraction (`MAIN.py`)**:
   - Ingests Emotiv raw data (`.csv` or `.edf`) and synchronization markers (`*_intervalMarker.csv`).
   - Applies signal conditioning (DC offset removal, notch filtering, bandpass filtering).
   - Segments signals by task and segments them into overlapping epochs.
   - Computes power spectral density (PSD) using Multitaper or Welch algorithms.
   - Computes absolute/relative frequency band powers (theta, alpha, beta low, beta high, beta) and cognitive ratios (e.g., Task Load Index, Beta/Theta Ratio, Engagement Index).
   - Normalizes task features against baseline periods using ERD/ERS percentage changes, logarithmic decibel ratios, or z-scores.

2. **Deep Neural Network Inference (`network/inference.py`)**:
   - Uses deep convolutional networks (TSception) trained on public benchmark datasets:
     - **SAM40 / MSD**: Mental stress detection.
     - **STEW**: Cognitive workload assessment.
   - Automatically adapts input tensors based on device configuration (MN8 2-channel vs Insight multi-channel).

3. **Statistical Validation & Biomarker Discovery (`VALIDATION.py`)**:
   - **Mode 1 (Interactive Visual Curve Inspection)**: Tkinter-based GUI to overlay and compare EEG metric trajectories, Emotiv Performance Metrics (PM), and neural inference predictions.
   - **Mode 2 (Per-Subject Coherence Evaluation)**: Rigorous stationarity analysis via Augmented Dickey-Fuller (ADF) tests, automatic stationarization (linear detrend or first differencing), Spearman rank correlation (\(\rho\)), 95% confidence intervals via Moving Block Bootstrap (Künsch, 1989), autocorrelation checks (Ljung-Box), Euclidean distance (RMSE), Cosine similarity, and Fast Dynamic Time Warping (FastDTW).
   - **Mode 3 (Global Meta-Analysis & Ranking)**: Multi-subject aggregation using Fisher z-transformations, cross-subject confidence interval consistency evaluation, and deterministic best-performing EEG biomarker ranking per cognitive target.

4. **Multi-Session Orchestration & Visualization**:
   - **`ANALYSIS_SINGLE.py`**: Executes the full pipeline for a selected subject recording.
   - **`ANALYSIS_MULTI.py` / `ANALYSIS_MULTI+STATS.py`**: Batch processing engine with worker pools, exception isolation, and timing profilers.
   - **`PLOTTER.py`**: Interactive tabbed GUI for exploratory data analysis across recording tasks.

---

## Repository Structure

```
├── MAIN.py                 # Core preprocessing and feature extraction pipeline
├── ANALYSIS_SINGLE.py      # End-to-end pipeline runner for a single recording
├── ANALYSIS_MULTI.py       # Batch processing runner across all subject records
├── ANALYSIS_MULTI+STATS.py # Batch runner with warning capture and phase profiling
├── PLOTTER.py              # Interactive multi-tab GUI for metric plotting
├── VALIDATION.py           # Statistical validation, ADF test, bootstrap CI, ranking
│
├── modules/
│   ├── CONSTANTS.py        # Central configuration: sampling rates, filters, bands, ratios
│   ├── features/           # Spectral analysis, bandpower calculation, cognitive ratios
│   ├── metrics/            # Standard metric aggregation and Emotiv PM alignment
│   ├── processing/         # Data managers, MNE filtering, epoching, and wavelet utilities
│   └── plotter/            # Base plotting helpers, Tkinter components, and UI styling
│
├── network/
│   ├── inference.py        # Neural inference on EEG recordings (TSception PyTorch models)
│   ├── networks.py         # PyTorch neural network architectures (TSception, Attention)
│   ├── csv_fixer.py        # Post-processing evaluation utility for cross-validation JSONs
│   ├── edf2npy.py          # EDF to NumPy array converter
│   └── weights/            # Pre-trained PyTorch model checkpoints (.pt)
│
├── RECORDS/                # Raw subject recording directories
└── RESULTS/                # Generated feature CSVs, inference outputs, plots, validation tables
```

---

## Input Data Layout

Recordings must be organized inside the `RECORDS/` folder under subject directories matching the naming pattern `Sub<ID>*` (e.g., `RECORDS/Sub76__035507_26lug16/`):

Each subject directory should contain:
- **EEG Raw File**: Either `.pm.bp.csv` (Emotiv CSV format) or `.edf`.
- **Interval Markers**: `*_intervalMarker.csv` containing task labels and timestamps (`baseline_closed`, `arithmetic`, `sart`, `stroop`).
- **Optional Context Logs**: Task metadata files such as `game_info.csv`, `arithmetic_results.csv`, `sart_results.csv`, `stroop_results.csv`.

---

## Configuration (`modules/CONSTANTS.py`)

Key parameters can be adjusted in [`modules/CONSTANTS.py`](modules/CONSTANTS.py):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `SAMPLING_FREQ_HZ` | `128.0` | EEG sampling frequency in Hertz. |
| `CHANS_MN8` | `['T7', 'T8']` | Channel configuration for Emotiv MN8. |
| `CHANS_INSIGHT` | `['AF3', 'T7', 'Pz', 'T8', 'AF4']` | Channel configuration for Emotiv Insight. |
| `EPOCH_SEC` / `STEP_SEC` | `4.0` / `4.0` | Epoch window length and step stride in seconds. |
| `PSD_ALGORITHM` | `"multitaper"` | Spectral estimation method (`"multitaper"` or `"welch"`). |
| `HIGHPASS_FREQ_HZ` | `4.0` | Highpass filter cutoff frequency in Hz. |
| `LOWPASS_FREQ_HZ` | `45.0` | Lowpass filter cutoff frequency in Hz. |
| `NOTCH_FREQ_HZ` | `50.0` | Notch filter frequency for power-line rejection (50 Hz / 60 Hz). |
| `BANDS` | `theta, alpha, betaL, betaH, beta` | Frequency band boundaries. |
| `USE_LOG_FOR_VARIATION` | `False` | Computes variations in decibels (\(10 \log_{10}(P / P_{base})\)). |
| `USE_STD_FOR_VARIATION` | `True` | Standardizes variations against baseline standard deviation (z-score). |

---

## Usage

### 1. Installation

```bash
git clone https://github.com/Frads01/python_eeg_analysis.git
cd python_eeg_analysis
pip install -r requirements.txt
```

*Requirements include: `numpy`, `scipy`, `pandas`, `mne`, `mne-features`, `torch`, `scikit-learn`, `fastdtw`, `statsmodels`, `openpyxl`, `matplotlib`.*

### 2. Single Subject Analysis

To run the complete pipeline (`MAIN.py` \(\rightarrow\) `inference.py` \(\rightarrow\) `VALIDATION.py`) on a single subject folder:

```bash
python ANALYSIS_SINGLE.py
```
*A graphical dialog prompts for the target subject folder in `RECORDS/` and the model weights directory.*

### 3. Batch Multi-Subject Pipeline

To process all subject folders located in `RECORDS/`:

```bash
python ANALYSIS_MULTI.py
```

For batch processing with execution profiling and warnings capture:

```bash
python ANALYSIS_MULTI+STATS.py
```

### 4. Manual Preprocessing & Feature Extraction

To run preprocessing on a single Emotiv CSV:

```bash
python MAIN.py --raw-path RECORDS/Sub76/recording.pm.bp.csv
```

### 5. Neural Network Inference Standalone

```bash
python network/inference.py --record-dir RECORDS/Sub76/ --checkpoint-dir network/weights/
```

### 6. Interactive Statistical Validation & Curves

```bash
python VALIDATION.py
```
*Provides a terminal menu or CLI flags:*
- **Mode 1**: Interactive GUI for visual inspection.
- **Mode 2**: Coherence and distance evaluation per subject.
- **Mode 3**: Multi-subject meta-analysis and global ranking.

### 7. Interactive Visual Plotter

```bash
python PLOTTER.py
```

---

## Validation Outputs

Outputs are saved in the `RESULTS/` directory:
- `RESULTS/<Subject>/FULL_RECORD/`: Continuous session features, variations, and neural predictions.
- `RESULTS/<Subject>/TASK_RECORD/`: Task-segmented features, baseline-normalized variations, and plots.
- `RESULTS/validation/best_by_subject.xlsx`: Top-performing biomarkers per subject.
- `RESULTS/validation/coherence_evaluation_results_debug_full.csv`: Full statistical metrics.
- `RESULTS/validation/global_ranking.xlsx`: Aggregated ranking table across all subjects.
- `RESULTS/validation/GLOBAL_BEST.xlsx`: Winner biomarker for each cognitive target.

---

## License

MIT License
