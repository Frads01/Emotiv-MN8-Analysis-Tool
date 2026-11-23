# Python EEG Analysis Tool for Emotiv Devices

A pipeline for preprocessing, feature extraction, neural inference, and statistical validation of EEG data collected with the Emotiv MN8 earbuds (2 channels: T7, T8).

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

## Documentation

The technical documentation is in [`DOCS/`](DOCS/README.md): [pipeline and configuration](DOCS/PIPELINE.md), [neural network inference](DOCS/NETWORK.md) and [statistical validation](DOCS/VALIDATION.md).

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

3. **Statistical Validation & Biomarker Discovery (`VALIDATION.py`)**:
   - Visual curve comparison of EEG metrics, Emotiv Performance Metrics (PM), and neural predictions.
   - Per-subject evaluation of 19 candidate–target pairs: cosine similarity (primary), Spearman's rho, normalized Euclidean distance and FastDTW, with within-subject ranks.
   - Global evaluation: winning biomarker B* per target by mean rank, Friedman omnibus test with Kendall's W, Wilcoxon signed-rank post-hoc tests with Holm correction.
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
├── DOCS/                    # Technical documentation (start from DOCS/README.md)
│   ├── PIPELINE.md          # Processing pipeline, output layout, configuration reference
│   ├── NETWORK.md           # TSception models, weights and inference
│   └── VALIDATION.md        # Validation methods and output files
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
│   ├── tsception-*.ipynb    # Training notebooks of the two models (see DOCS/NETWORK.md)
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
| `EPOCH_SEC` / `STEP_SEC` | `4.0` / `0.25` | Epoch window length and step in seconds. |
| `PSD_ALGORITHM` | `"welch"` | Spectral estimation method (`"welch"` or `"multitaper"`). |
| `HIGHPASS_FREQ_HZ` | `2.0` | High-pass filter cutoff in Hz. |
| `LOWPASS_FREQ_HZ` | `35.0` | Low-pass filter cutoff in Hz. |
| `NOTCH_FREQ_HZ` | `50.0, 60.0` | Notch filter frequencies for power-line rejection. |
| `BANDS` | `theta, alpha, betaL, betaH, beta` | Frequency band boundaries. |
| `USE_LOG_FOR_VARIATION` | `False` | Computes variations in decibels (10·log10(P / P_base)); `True` for FULL_RECORD. |
| `USE_STD_FOR_VARIATION` | `False` | Standardizes variations against the baseline scale (z-score); otherwise percentage change. |

The full reference, including the per-flow overrides, is in [`DOCS/PIPELINE.md`](DOCS/PIPELINE.md#6-configuration-reference-modulesconstantspy).

---

## Usage

### Single subject

Runs `MAIN.py` (analysis and neural inference) → validation on one recording:

```bash
python ANALYSIS_SINGLE.py
```

A dialog asks for the recording folder in `RECORDS/` and the weights folder (e.g., `network/weights/final_weights/TSception-MSD`).

### All subjects

```bash
python ANALYSIS_MULTI.py [--force] [--checkpoint-dir network/weights/final_weights/TSception-MSD] [--workers 4]
python ANALYSIS_MULTI+STATS.py [--force]
```

`ANALYSIS_MULTI+STATS.py` runs the batch analysis and then the whole validation, so one run gives every group result (all the `VALIDATION.py` options except 1, the interactive window, and 10, the single-subject summary); `python VALIDATION.py --mode 11 --non-interactive` runs only the validation part.

The recordings are processed in parallel, each in its own process: at most `MAX_WORKERS` (4) at a time, or the value of `--workers`. Lower it if the RAM runs out.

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
python VALIDATION.py --mode 10 --subject Sub146 Sub147   # or --subject all
```

| Mode | Operation |
| :--- | :--- |
| 1 | Show comparison curves (GUI; `--show-norm` / `--raw`) |
| 2 | Per-subject evaluation |
| 3 | Global evaluation |
| 4 | Per-subject + global evaluation (2 + 3) |
| 5 | Summary of changes/trends (`variation_summary.xlsx`, `trends.xlsx`) |
| 6 | Summary plots |
| 7 | Questionnaire data |
| 8 | NextMind settings |
| 9 | Subject summary (`RESULTS/subject_summary.xlsx`) |
| 10 | Single-subject summary of one or more subjects (`--subject Sub146 Sub147` or `all`, `--no-plots`) |
| 11 | Full validation: every option except 1 and 10 |
| 12 | Trends workbook (`RESULTS/trends.xlsx`; mode 5 writes it too) |

See [`DOCS/VALIDATION.md`](DOCS/VALIDATION.md) for the methods and output files.

### Interactive plotter

```bash
python PLOTTER.py [--y-range threshold|continue|discrete] [--subjects Sub113 Sub116 ...]
```

Closing the plot window goes back to the recording selection menu; enter `0` there to quit.

`--y-range` sets the starting Y-axis mode of the metric plots; it can also be changed from the window ("Scala asse Y" menu at the top), without restarting.

Several subjects can be opened in the same window: list them with `--subjects` (folder name, `Sub113` or `113`), or, without the option, enter several numbers at the terminal prompt (`1,4,7`, `2-5` or `all`). The prompt also takes subject numbers: `Sub145`, `Sub145-150`, or bare `145` / `145-150` when the number is larger than the list (smaller bare numbers are list positions). Each subject gets its own tab; changing task or metric in one subject changes it in all of them, so the same plot can be compared by switching subject tab.

Signal quality from the raw Emotiv export (`*.pm.bp.csv`): every task has a "QUALITÀ SEGNALE" sub-tab with EQ (top) and CQ (bottom) over the task window, on the same time axis as the metric plots, and the "QUALITÀ SESSIONE" tab shows the whole session with the tasks shaded. Overall values are 0-100, per-channel T7/T8 values (0-4) are multiplied by 25; red bands mark the samples to discard, where `EQ.OVERALL` is below `EQ_REJECT_THRESH` (`modules/CONSTANTS.py`); the metric curves are drawn whole, at full opacity, also inside those intervals.

Plots are drawn when their tab is first opened. The "Salva in PDF" button saves the plot currently shown as a PDF in `RESULTS/plots/<Subject>/`.

The window has two tabs, GRAFICI (the plots) and OPZIONI (every option, grouped). In every plot the legend sits above the plot area, one row per kind of data (curves, reference lines, task events); the "Salva in PDF" button stays at the top and saves the plot shown in GRAFICI, next to the "Tabella max confidence (calibrazione)" check, which shows or hides the max confidence table below the calibration plots (`PLOT_SHOW_CALIBRATION_BOX`). Options (startup defaults in `modules/CONSTANTS.py`):

- Curve: "Unisci CL, CS, ATT in un grafico" (`PLOT_METRICS_COMBINED`) replaces the tab of each metric with one plot of all of them, main channel only (T7/T8 hidden), each metric scaled on its own thresholds so the `N_THRESH` levels (Low, Normal, Moderate, High) are the same Y values for all the curves; "Mostra la mediana della baseline" (`PLOT_SHOW_BASELINE`) shows or hides the dashed line at variation 0, the baseline median (one per metric, in its color, in the combined plot); Baseline Clipping; PM/TSC Scaled; the Y-axis mode.
- Schede NextMind: the calibrations and the Vise Challenges in one tab each, or one tab per calibration and/or per challenge (`PLOT_NEXTMIND_SPLIT_CALIBRATION`, `PLOT_NEXTMIND_SPLIT_VISE`), or everything in a single "NEXTMIND" plot; "Nascondi vise2", on by default, shows only the first Vise Challenge (`PLOT_HIDE_LATER_VISE`).
- Testo: the size of every text of the plots, 80% to 200% (`PLOT_FONT_SCALE`); the saved PDF keeps it.
- Colori delle curve: one color for cognitive load (CL and STEW), one for stress (CS, PM stress, MSD), one for attention (AT, PM attention), also used by the box plots of RIASSUNTO VARIAZIONI (`PLOT_COLOR_CL`, `PLOT_COLOR_CS`, `PLOT_COLOR_AT`; default `#0072B2`, `#FF8000`, `#00CC00`, the colors of the thesis plots).

At startup the three metrics share one plot, the baseline median line is hidden and the text is at 125%.

"Esporta curve (PDF)" (next to "Salva in PDF") writes a fixed set of plots of every open subject in `RESULTS/<subject>/plots/curves/`, in the style of the thesis plots whatever the window options: the `PLOT_COLOR_*` colors, text at `EXPORT_FONT_SCALE` (2.4, single plots) and `EXPORT_FONT_SCALE_CALIBRATION` (1.8, calibrations side by side), no title. These plots are in Italian. Above a single plot the legend spans its whole width, one row per kind of data, or one column per kind when the rows do not fit (vise1, in a narrower and taller figure); the legend names each metric by its meaning and biomarker (`Carico cognitivo (Task Load Index)`, `Stress (...)`, `Attenzione (...)`), the channels `T7` / `T8`; no baseline median line. The max confidence table goes below the calibration plots, one calibration per column, in a frame as wide as the plots. The same files without opening the window (`--subjects all` for every recording):

```bash
python PLOTTER.py --export-curves --subjects Sub146 Sub147
```

| File | Content |
| :--- | :--- |
| `1_<task>_<metric>.pdf` | SART, Stroop, Arithmetic: one plot per metric (cognitive load, stress, attention), with the T7 / T8 channels (9 files) |
| `2_<task>_all_metrics.pdf` | the three metrics of each cognitive task in one plot, main channel only (3 files) |
| `3_calibration.pdf`, `3_calibration_max_confidence.pdf` | every calibration side by side, the three metrics, without / with the max confidence table |
| `4_vise1_<metric>.pdf` | vise1, one plot per metric, with T7 / T8 (3 files) |
| `5_vise1_all_metrics.pdf` | the three metrics of vise1 in one plot |


Every calibration plot has a box below the plots with the max confidence reached in each trial (T1, T2, ..., the same numbers as on the shaded trials of the plot) and its mean over the session. The "RIASSUNTO VARIAZIONI" tab shows, for the subject, box plots of CL, CS and AT over the windows of every task (cognitive tasks; nextmind tasks: each calibration and vise1; the actions of vise1), their time course, and the deviation from the group mean. The behavioral metrics (reaction times, counts, time to max confidence, action durations, selection intervals) are not plotted: they are in the tables of `variations_<n>.xlsx` and `variation_summary.xlsx`.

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

Builds `python_eeg_analysis_<version>.zip` in `tools/` from the last commit, leaving out the development tools listed in `.gitattributes` (`export-ignore`). Uncommitted changes are **not** included.

---

## License

MIT License
