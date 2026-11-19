# RESULTS

Output folder: it is empty in the release and is filled automatically when
the scripts run. You never need to put anything here by hand, and you can
delete its content at any time to recompute everything from scratch.

| Path | Written by | Content |
| :--- | :--- | :--- |
| `<Subject>/FULL_RECORD/` | `MAIN.py`, `network/inference.py` | Whole-session features, variations and neural predictions |
| `<Subject>/TASK_RECORD/` | `MAIN.py` | Task-segmented features, baseline-normalized variations, plots |
| `<Subject>/variations_<n>.xlsx` | `VALIDATION.py` (mode 5) | Variations of the subject in every task (`<n>` = subject number) |
| `<Subject>/single_summary.xlsx`, `plots/`, `extremes_position.txt` | `VALIDATION.py` (mode 10) | Single-subject summary and its box plots |
| `validation/` | `VALIDATION.py` (modes 2-6, 9) | Per-subject and global evaluation tables (`best_by_subject.xlsx`, `global_ranking.xlsx`, `GLOBAL_BEST.xlsx`, ...) and summaries |
| `forms_summary.xlsx` | `VALIDATION.py` (mode 7) | Questionnaire summary, from the CSV files in `RECORDS/forms/` |
| `plots/` | `VALIDATION.py` (modes 6-7), `ANALYSIS_MULTI+STATS.py`, `PLOTTER.py` | Group-level summary plots (PDF); `plots/forms/` holds the questionnaire plots (mode 7), `plots/<Subject>/` the plots saved from `PLOTTER.py` |

`ANALYSIS_MULTI.py` reuses the subject folders already present here; run it
with `--force` to recompute them.
