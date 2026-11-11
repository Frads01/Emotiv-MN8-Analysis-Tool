# RESULTS

Output folder: it is empty in the release and is filled automatically when
the scripts run. You never need to put anything here by hand, and you can
delete its content at any time to recompute everything from scratch.

| Path | Written by | Content |
| :--- | :--- | :--- |
| `<Subject>/FULL_RECORD/` | `MAIN.py`, `network/inference.py` | Whole-session features, variations and neural predictions |
| `<Subject>/TASK_RECORD/` | `MAIN.py` | Task-segmented features, baseline-normalized variations, plots |
| `validation/` | `VALIDATION.py` (modes 2-6, 9) | Per-subject and global evaluation tables (`best_by_subject.xlsx`, `global_ranking.xlsx`, `GLOBAL_BEST.xlsx`, ...) and summaries |
| `forms/` | `VALIDATION.py` (mode 7) | Questionnaire summary (`forms_summary.xlsx`) and PDF plots, from the CSV files in `RECORDS/forms/` |
| `SINGLE_SUMMARY/` | `VALIDATION.py` (mode 10) | Single-subject summary and plots |
| `plots/` | `VALIDATION.py` (modes 6-7), `ANALYSIS_MULTI+STATS.py` | Group-level summary plots (PDF) |
| `evaluation/` | `EVALUATION.py` | NextMind evaluation workbook (`evaluation.xlsx`), subject table, EEG task statistics and `summary.txt` |

`ANALYSIS_MULTI.py` reuses the subject folders already present here; run it
with `--force` to recompute them.
