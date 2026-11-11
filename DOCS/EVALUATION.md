# NextMind evaluation (`EVALUATION.py`)

Compares how the subjects used NextMind (Vise Challenge duration, calibration) with usability (SUS), behavior and the EEG cognitive metrics (CL, CS, AT: the winning biomarkers of `global.xlsx`).

```bash
python EVALUATION.py                                  # all analyses, Vise session 1
python EVALUATION.py --vise mean                      # mean of the Vise sessions instead
python EVALUATION.py --average multivariate           # average case on several NextMind variables
python EVALUATION.py --extra Sub147 Sub146 Sub123     # subjects profiled next to the cases
python EVALUATION.py --subjects 113 116 117 ...       # restrict the cohort
python EVALUATION.py --only cases comparison correlations
```

It only reads files the pipeline already writes. `RESULTS/subject_extremes_summary.xlsx` (VALIDATION option 9) is regenerated when missing. Run time: a few seconds.

## Outputs (`RESULTS/evaluation/`)

| File | Content |
| :--- | :--- |
| `evaluation.xlsx` | one sheet per analysis (below); p < 0.05 in yellow, corrected p < 0.05 in green |
| `subject_table.csv` | every subject-level variable used |
| `eeg_task_stats.csv` | level, variability and trend of CL/CS/AT per subject, task and metric |
| `summary.txt` | the cases, the strongest correlations of each family, the sound test |

## Sheets

| Sheet | What it does |
| :--- | :--- |
| `cases` | Worst (longest Vise), best (shortest) and average subject, plus the `--extra` subjects. Average = closest to the mean Vise duration (`--average duration`) or to the mean of several NextMind variables, z-scored (`multivariate`). All the candidates are listed with both distances. |
| `comparison` | The cases side by side with cohort mean/median/std, the differences worst−average, best−average, worst−best, and each value's percentile in the cohort. |
| `correlations` | Spearman families: A = SUS vs all, B = Vise duration vs all, C/D = SUS usable / learnable vs NextMind, E = single SUS items. Each family is corrected on its own with Holm and FDR; `rho w/o outliers` repeats the test without subjects with \|z\| ≥ 2. The ITRs are left out (they are computed from duration and success). |
| `sound` | Vise 1 vs Vise 2 (Wilcoxon), per pair of background sounds. The order of the sounds is fixed, so duration/errors also include practice; the CL/CS/AT rows are the ones that answer "does the sound change the metrics". |
| `itr` | Wolpaw ITR (bit/min). Vise: N = 4 targets (`--vise-targets`), accuracy = correct / all selections. Last calibration: N = 3 positions, time = mean interval between trial onsets. |
| `sus` | Lewis & Sauro sub-scales: usable (items 1, 2, 3, 5, 6, 7, 8, 9) and learnable (items 4, 10), and their comparison by number of calibrations. |
| `groups` | Vise tertiles (Kruskal-Wallis) and BCI-efficient vs inefficient (calibration success < 50 % of all trials, `--inefficiency`; Mann-Whitney). Not corrected. |
| `calibration` | maxConfidence and success along the 12 trials (trial 0 excluded: ~0.99 in almost every session), by block of trials, first vs later calibrations, target position, first vs last calibration. |
| `predictors` | Demographics and NextMind settings vs performance and SUS, one corrected family. |
| `eeg` | Per task (Stroop, SART, Arithmetic, first/last calibration, Vise 1/2): cohort median level, variability (std), slope (Δ%/min) and its Wilcoxon test against 0; cohort curves in 10 bins of normalized time; the selected cases with percentiles, shape correlation with the cohort curve (leave-one-out), z-score profiles and reactivity (Vise 1 minus the cognitive tests). |
| `eeg_vs_outcomes` | Within-task std and slope of CL/CS/AT (last calibration, Vise 1) vs Vise duration, calibration success and SUS, one corrected family. |
| `subjects` | The full subject table. |

## Reading the corrected p-values

Testing one variable against many others is many tests: with 20 tests at p < 0.05 about one is "significant" by chance even when nothing is there. Holm controls the chance of even one false positive in the family (strict); FDR controls the share of false positives among the significant results (lighter, usual for exploratory work). A result with p < 0.05 that does not survive the correction is a trend to confirm, not a finding.

## Extending

- Settings are the fields of `EvaluationConfig` in `modules/evaluation/analyses.py`; most are command-line options.
- A new analysis is a function returning `[(title, DataFrame), ...]`, called in `run_evaluation` (`modules/evaluation/__init__.py`) and added to `ANALYSES`.
- New subject-level variables go in `load_cohort` (`modules/evaluation/data.py`) and in the variable lists at the top of `analyses.py` (`NEXTMIND_VARS`, `EEG_VARS`, `COG_VARS`, `DEMO_VARS`), which define what enters each family.
