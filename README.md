# Python EEG Analysis Tool for Emotiv MN8/Insight

Tool for the analysis of EEG data from Emotiv MN8/Insight devices.  
Provides pipelines for preprocessing, feature extraction, neural inference, and validation — covering both interactive and batch workflows for research and cognitive metric evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Main Constants & Configuration](#main-constants--configuration)
- [Main Functions & Entrypoints](#main-functions--entrypoints)
- [Repository Structure & Modules](#repository-structure--modules)
- [How to Run](#how-to-run)
- [License](#license)

---

## Overview

This project implements a full pipeline for EEG analysis focusing on cognitive states (such as cognitive load, attention, and stress) estimation.  
It takes Emotiv MN8/Insight `.pm.bp.csv` files and associated marker files, preprocesses the signals, extracts bandpower features and ratios, and applies neural network models for advanced metric inference and validation.

> **Note:**  
> The deep neural network inference provided here is trained using two datasets:
> - **SAM40**: For stress detection  
> - **STEW**: For cognitive load estimation

---

## Main Constants & Configuration

The analysis behavior and data processing are driven by configuration constants defined in `modules/CONSTANTS.py`. Notable constants include:

- **SAMPLING_FREQ_HZ**: EEG sampling frequency (e.g., 128 Hz).
- **CHANS_ENUM**: Channel enumeration (typically T7, T8).
- **EPOCH_SEC / STEP_SEC**: Epoch window length and step overlap for analysis.
- **BANDS**: Frequency bands definitions (theta, alpha, betaL, betaH, beta).
- **RATIOS & METRICS_CONFIG**: Cognitive ratios (theta/alpha, betaH/theta, etc.) and metrics such as Cognitive Load, Attention, Stress.
- **Filtering Parameters**: Bandpass and notch filter configurations.
- **Normalization & Smoothing**: Controls for normalization method, adaptive thresholds, smoothing window and statistical processing.

*Full details can be found by inspecting the [`CONSTANTS.py`](https://github.com/Frads01/python_eeg_analysis/blob/main/modules/CONSTANTS.py) file.*

---

## Main Functions & Entrypoints

**Batch pipeline and core scripts:**
- **ALL_IN_ONE.py**  
  Batch script to run the full pipeline (preprocessing, neural network inference, and validation) for all subject folders in `RECORDS/`.
- **RECORD_FULL_ANALYSIS.py**  
  Runs the analysis pipeline for a single subject/session folder.
- **MAIN.py**  
  Main entrypoint for data preprocessing — loads raw EEG, applies filters, splits by task, extracts features, and prepares results.
  - Entrypoint: `main(raw_path_csv=None)`
- **PLOTTER.py**  
  User interface and plotting tool for visual exploration of extracted metrics.
  - Entrypoint: `main(y_range=None, show_levels=None)`
- **network/inference.py**  
  Neural network inference on processed signals; can be run with various checkpoint models.

**Neural Dataset Utilities:**
- Major data preparation and preprocessing scripts under `network/DeepAttNet/`, such as:
  - `dataset_gen.py`, `mixed_gen_25secs.py`, `organize_sam40.py` — for dataset construction, trial selection, and signal windowing.

---

## Repository Structure & Modules

- Main scripts:**  
  `ALL_IN_ONE.py`, `MAIN.py`, `RECORD_FULL_ANALYSIS.py`, `PLOTTER.py`, `VALIDATION.py`:  
  Pipeline control, preprocessing, plotting, and validation workflows.

- **modules/**
  - `CONSTANTS.py`: Configuration constants and analysis parameters.
  - Subfolders:  
    - `features/`, `metrics/`, `processing/`, `plotter/`: Signal processing, feature computation, and plotting utilities.
    - `LEGACY/`: **Deprecated code and scripts.**  
      The `LEGACY` folder contains old or discontinued analysis and validation scripts (e.g., `VALIDATION_MULTI.py`).  
      **These scripts are not used in the current workflow and should be ignored by users.**

- **network/**
  - `inference.py`: Inference routines for neural networks trained on SAM40 and STEW datasets (see above).
  - `DeepAttNet/`: Contains dataset processing, organization, and network code.

---

## How to Run

### Requirements

- Python 3.8+
- See `requirements.txt` for dependencies (NumPy, pandas, mne, tkinter, etc.)
- Optionally: Trained neural network weights for inference tasks

### Quickstart

1. **Clone and install dependencies**
   ```bash
   git clone https://github.com/Frads01/python_eeg_analysis.git
   cd python_eeg_analysis
   pip install -r requirements.txt
   ```

2. **Prepare your data:**  
   Place your Emotiv `.pm.bp.csv` files and marker files in a folder under `RECORDS/` (e.g., `RECORDS/SubXX`).

3. **(Option 1) Full batch analysis for all subjects:**
   ```bash
   python ALL_IN_ONE.py
   ```
   - Follows a GUI for selecting checkpoints; auto-runs all pipeline steps.

4. **(Option 2) Process a single subject/folder:**
   ```bash
   python RECORD_FULL_ANALYSIS.py
   ```

5. **(Option 3) Run preprocessing/debug step manually:**
   ```bash
   python MAIN.py --raw-path PATH_TO_PM_BP.CSV
   ```

6. **Explore metrics visually:**
   ```bash
   python PLOTTER.py
   ```

7. **Neural network inference (standalone):**
   ```bash
   python network/inference.py --eeg-path PATH_TO_PREPROCESSED_NPY --checkpoint-dir PATH_TO_WEIGHTS
   ```

### Notes

- Many scripts use graphical dialogs (Tkinter) for folder/file selection if arguments are omitted.
- Advanced users may customize parameters in `modules/CONSTANTS.py` for specific experimental needs.
- Outputs (plots, CSVs, summaries) are saved under the `RESULTS/` directory.
- For deep learning workflow (preprocessing EEG to NPY, dataset gen, etc.), refer to relevant scripts in `network/DeepAttNet/`.

---

## License

MIT

---

*For detailed questions or contributions, please open an issue or PR on [GitHub](https://github.com/Frads01/python_eeg_analysis).*


