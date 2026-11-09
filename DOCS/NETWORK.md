# Neural network inference (`network/`)

The project uses two TSception networks as references for the EEG metrics:

| Model | Training dataset | Construct | Classes | Used as target |
| :--- | :--- | :--- | :--- | :--- |
| TSception-MSD | MSD (mental stress detection, EDF) | stress | Relax / Stress | `tsc.msd` |
| TSception-STEW | STEW (simultaneous task EEG workload) | cognitive workload | LowMWL / HighMWL | `tsc.stew` |

```
network/
├── inference.py           # inference on a recording (also importable: run_inference_on_record)
├── networks.py            # TSception architecture
├── weights/
│   ├── final_weights/
│   │   ├── TSception-MSD/     # 20 LOSO folds
│   │   └── TSception-STEW/    # 45 LOSO folds
│   └── loso_results_tsception_{msd,stew}.csv
├── tsception-msd.ipynb    # training notebook of TSception-MSD (not in the release zip)
├── tsception-stew.ipynb   # training notebook of TSception-STEW (not in the release zip)
└── datasets/              # official scripts to rebuild the training sets (see its README)
```

## Model and weights

TSception (Ding et al., *IEEE Transactions on Affective Computing*, 2022) combines multi-scale temporal convolutions (kernels of 0.5, 0.25 and 0.125 s) with spatial convolutions across channels. Both models take the two MN8 channels (T7, T8), 4-second windows at 128 Hz, and use the hyper-parameters `num_T=15`, `num_S=6`, `hidden=32`, `dropout=0.5`.

The models were trained with leave-one-subject-out (LOSO) cross-validation: each `.pt` file in `final_weights` is the model of one fold, and its name carries the fold accuracy and F1 (e.g. `..._fold10_acc0.851_f10.849.pt`). Each checkpoint stores `state_dict`, the hyper-parameters (`hp`), `fold`, `accuracy` and `f1`.

LOSO results of the selected configuration (from `loso_results_tsception_*.csv`):

| Model | Folds | Window accuracy | Window balanced acc. | Window F1 | Recording accuracy | Recording F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MSD | 20 | 0.719 | 0.584 | 0.560 | 0.730 | 0.613 |
| STEW | 45 | 0.704 | 0.704 | 0.704 | 0.778 | 0.778 |

The CSV files also contain the other hyper-parameter combinations that were tried and the per-fold scores.

## Inference pipeline

`inference.py` runs automatically inside `MAIN.py` (on a parallel thread) and can be launched on its own:

```bash
python network/inference.py --record-dir RECORDS/Sub76__035507_26lug16 --checkpoint-dir network/weights/final_weights/TSception-MSD --dataset msd
```

Options: `--window <s>` (default 4.0), `--dataset sam40|stew|msd`, `--model TSception`, `--non-interactive`. Without arguments, dialogs ask for the recording and checkpoint folders.

Steps:

1. **Loading.** T7/T8 are read from the Emotiv CSV or EDF and resampled to 128 Hz if needed. All the folders of a split session are processed.
2. **Markers.** The valid task intervals are selected with the same rules as the pipeline ([PIPELINE.md](PIPELINE.md), section 1).
3. **Preprocessing.** DC removal, notch at 50 and 60 Hz (order-2 Butterworth band-stop), band-pass 2–45 Hz (order-3 Butterworth), then per-channel z-score. This is the same preprocessing used to build the training sets.
4. **Windowing.** Windows of 4 s every `STEP_SEC` (0.25 s), each standardized on its own.
5. **Prediction.** Every fold model predicts every window; the softmax probabilities of the folds are averaged (ensemble).
6. **Export.** One CSV per dataset and task:
   - `RESULTS/<recording>/FULL_RECORD/INFERENCE/inference_results_<dataset>_TSception_<task>.csv` for the whole session;
   - `RESULTS/<recording>/TASK_RECORD/INFERENCE/...` for each task.

   Columns: `window_idx`, `timestamp` (Unix), `timestamp_rel`, `start`, `end`, `PREDICTION`, `LABEL` and the class probabilities (`PROB_CLASS_1` is the positive class: Stress or HighMWL).

The predictions are then merged into the metric files by `metrics.attach_inferences_to_results` as the `tsc.<dataset>.raw/.smoothed/.scaled` columns. The inference step must equal the analysis `STEP_SEC`, otherwise the merge stops with an error asking to re-run the inference.

## Rebuilding the training datasets

Not needed to run the pipeline. The raw datasets are not included; the official conversion scripts and the folders where the raw files go are described in [`network/datasets/README.md`](../network/datasets/README.md):

- `network/datasets/MSD_DS/edf2npy.py`: MSD EDF files → `NPY/<category>/SXX.npy`;
- `network/datasets/STEW_DS/dataset_gen.py`: STEW text files → `STEW_Bi_Full`, `STEW_Tri_Full`, `STEW_Full`.

## Retraining the models

The two notebooks `network/tsception-msd.ipynb` and `network/tsception-stew.ipynb` train the models from those NPY files. They have the same structure (configuration, model, utilities, data loading, one fold, LOSO, run), and each section is explained in the notebook itself.

- They were run on Kaggle (GPU, 12-hour sessions); an interrupted run resumes fold by fold. Locally, open them from the `network/` folder: the outputs go to `network/models/`, which git ignores.
- The hyper-parameter grid has 7 configurations, each with a full LOSO run; the final weights use `num_T=15`, `num_S=6`, `hidden=32`, `dropout=0.5` (marked in the notebook). Balanced class weights are used by default (`REC_WEIGHTING = False`).
- `QUICK_TEST = True` runs 2 folds of 2 epochs with the final-weights configuration only, to check that everything works before a full run.
- The resulting `.pt` files have the same names and contents as those in `final_weights`, and load directly in `network/inference.py`. To use new weights, copy the fold files into `network/weights/final_weights/TSception-<DATASET>/` and the results CSV into `network/weights/`.
- Training also needs `scikit-learn`, which is not in `requirements.txt` because the pipeline does not use it.

The notebooks are not part of the shareable release.
