# Test suite of `python_analysis_tool`

## Purpose

This suite pins down the current behavior of the pure functions of the pipeline. "Pinning down" means recording what they do today, not judging whether it is right. It is a safety net for refactoring: if a change alters a result, a test fails and shows where.

It is not a scientific validation suite. It does not check that the biomarkers are the right ones, nor that the numbers in `RESULTS/` are correct.

The tests are development tools: they are excluded from the shareable zip (see `.gitattributes`).

## How to run it

From the repository root, with the project `.venv` active:

```bash
pytest
```

No test reads `RECORDS/`, none writes to `RESULTS/`, none opens windows. The whole suite runs in a few seconds.

## What it covers

| File | Module under test | What it checks |
|---|---|---|
| `test_features_utils.py` | `modules/features/utils.py`, `features/variations.py` | descriptive statistics, whether an epoch falls inside a marker, the three variation formulas (percentage, dB, z-score) |
| `test_bandpowers_refactor.py` | `modules/features/bandpowers.py` | the current `Bandpower` gives bit-for-bit the same values as the previous implementation (one PSD per epoch, batched multitaper) |
| `test_metrics_utils.py` | `modules/metrics/utils.py` | renaming of the output columns, interpolation on Unix timestamps, [0, 1] normalization, filtering of the Emotiv PM fields |
| `test_global_pipeline_no_smoothing.py` | `modules/metrics/utils.py` | `apply_global_processing_pipeline` does not smooth the metrics a second time |
| `test_real_columns.py` | `modules/metrics/utils.py` | the 741 column names taken from real files go through the renaming and stay canonical and idempotent |
| `test_main_settings_isolation.py` | `MAIN.py` | FULL_RECORD and TASK_RECORD run in sequence, so their settings do not overwrite each other |
| `test_metric_thresholds.py` | `modules/plotter/metrics_plotter.py` | the percentile thresholds of the metric plots |
| `test_plotter_utils.py` | `modules/plotter/utils.py` | Y-axis label, extension of the last step, clipping at zero |
| `test_validation_utils.py` | `modules/validation/utils.py` | the four similarity measures (cosine, Spearman, Euclidean, DTW), number formatting, alignment of the network inferences, merging of the `*_norm.csv` files |
| `test_duplicate_equivalence.py` | several modules | that logic once duplicated across modules behaves identically |

## The file `test_duplicate_equivalence.py`

It has a different purpose from the others. A code audit found the same logic written twice in different modules. Before merging the copies it had to be shown that they really do the same thing, otherwise merging them would change the results.

Pairs covered:

- `is_epoch_in_valid_infos` in `features/utils.py` and `metrics/utils.py`
- `get_metric_components` in `plotter/metrics_plotter.py` and `plotter/data_loader.py`
- `_resolve_results_session_dir` in `ComparisonPlotter` and `DataLoader`
- `_task_result_candidates` and `_normalize_task_name` in `ComparisonPlotter` and `DataLoader`
- `_confidence_color`, `_result_kind`, `_numeric_time` in `ComparisonPlotter` and `MetricPlotter`
- `_autofit_forms_sheet` in `validation/questionnaire_summary.py` and `validation/utils.py`

Most pairs now share a single implementation (`plotter/results_paths.py`, `validation/xlsx_style.py`): the tests still pass, because they compare that implementation with itself, and they keep checking the edge cases. The exception is `_normalize_task_name`: the two versions differ on purpose, and `test_both_normalize_task_name_diverge_and_must_NOT_be_merged` fails if someone merges them without deciding which rule is right (see the docstring of `plotter/results_paths.py`).

## Tests that record a questionable behavior

Some tests deliberately document behavior that looks like a defect. They have the critical part of the name in upper case or a docstring that explains why. They must not be "fixed" without an explicit decision: they are there to make the suite fail if a refactoring changes them by mistake. For example:

- `test_to01_center_looks_at_the_absolute_value_not_the_amplitude`: the `center` mode checks the degenerate case on `max(|p1|, |p2|)` instead of the width `p2 - p1`, unlike `minmax` and `exp`.

## The Tk shim in `conftest.py`

Importing `modules.metrics` pulls in `modules.plotter`, which imports `matplotlib.backends.backend_tkagg`, which needs the compiled Tk library. On a machine without a graphical interface the suite would not start.

`conftest.py` installs minimal stubs **only if Tk is really missing**. On a normal desktop installation the stubs are not activated and the tests run on the real code. The function `tk_shim_active()` tells which mode is in use.

Once the `metrics → plotter → backend_tkagg` chain is broken, that part of `conftest.py` can be deleted.
