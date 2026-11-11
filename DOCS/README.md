# Documentation

Technical documentation of the project. Start from the main [`README.md`](../README.md) for installation and the quick start.

| Document | Content |
| :--- | :--- |
| [PIPELINE.md](PIPELINE.md) | `MAIN.py`: how a recording becomes features and cognitive metrics (filtering, epoching, band powers, ratios, baseline variations, smoothing, normalization) and the layout of `RESULTS/`. Includes the reference of the configuration flags in `modules/CONSTANTS.py`. |
| [NETWORK.md](NETWORK.md) | `network/inference.py`: the TSception models trained on MSD and STEW, the pre-trained weights, the inference outputs and how to rebuild the training datasets. |
| [VALIDATION.md](VALIDATION.md) | `VALIDATION.py`: the statistical comparison between EEG biomarkers and their references (Emotiv PM, TSception), the ten menu options and every Excel file they produce. |
| [EVALUATION.md](EVALUATION.md) | `EVALUATION.py`: NextMind use vs SUS, behavior and EEG metrics (worst/average/best case, corrected correlations, sound, ITR, SUS sub-scales, groups, calibration learning curve, predictors, EEG trends). |

Folder-specific notes live next to the data they describe:

- [`RECORDS/README.md`](../RECORDS/README.md): how to organize the subject recordings and questionnaires.
- [`RESULTS/README.md`](../RESULTS/README.md): what each output subfolder contains.
- [`network/datasets/README.md`](../network/datasets/README.md): where to put the official MSD and STEW datasets.

## Code documentation

Every module, class and public function has a docstring (Google style). The package `__init__.py` files describe what each package does:

- `modules/processing`: reading the recordings, split sessions, filtering and epoching.
- `modules/features`: band powers, cognitive ratios, statistics and baseline variations.
- `modules/metrics`: cognitive metrics, global normalization, Emotiv PM and TSception alignment, export.
- `modules/plotter`: plots and Tkinter windows used by `PLOTTER.py` and `VALIDATION.py`.
- `modules/validation`: the ten options of `VALIDATION.py`.
- `modules/evaluation`: the analyses of `EVALUATION.py`.

Diagnostic messages go through `modules/logging_utils.py` (`[WARNING]`, `[ERROR]`, `[INFO]` on stderr). Set the environment variable `PAT_DEBUG=1` to also see the `[DEBUG]` messages.
