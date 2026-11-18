"""
modules.validation
==================
Modular statistical validation, cross-modal comparison, and evaluation suite.

Exposed operations:
- Option 1: run_plot_curve_comparison (from .curve_comparison)
- Option 2: run_subject_evaluation (from .subject_evaluation)
- Option 3: run_global_evaluation (from .global_evaluation)
- Option 4: run_subject_evaluation + run_global_evaluation
- Option 5: run_variation_evaluation (from .variation_evaluation)
- Option 6: run_summary_plots / export_all_summary_plots (from .summary_plots)
- Option 7: run_questionnaire_summary (from .questionnaire_summary)
- Option 8: run_nextmind_settings_summary (from .nextmind_settings)
- Option 9: run_subject_summary (from .subject_summary)
- Option 10: run_single_subject_summary (from .single_summary)
- Option 11: run_full_validation (from .full_run): options 2, 3, 5 (+12), 6 (headless), 7, 8
  and 9
- Option 12: run_trends_summary (``trends.xlsx``; Option 5 writes it too)
"""

# Imported first: it sets the font of all the figures before any is created.
from .. import plot_style  # noqa: F401

from .utils import (
    BASE_DIR,
    RESULTS_DIR,
    VALIDATION_DIR,
    IGNORE_RECORDINGS,
    BP_METRICS_RAW,
    RATIO_METRICS_RAW,
    BP_STATS_MEDIAN_COL,
    RATIO_STATS_MEDIAN_COL,
    TASKS,
    METRIC_EMOTIV_REF,
    METRIC_NETWORK_REF,
    RATIO_METRIC_CFG,
    TASK_SHORT_LABELS,
    ALL_TASKS_ORDERED,
    TASK_MAPPING,
    EVALUATION_MODE,
    TARGET_CANDIDATES,
    _select_folder,
    _get_recordings_root,
    _find,
    _find_subject_records_dir,
    _find_analysis_res,
    _normalize_token,
    _format_numeric_value,
    _resolve_results_root_dir,
    _align_metrics,
    _merge_norm_dataframes,
    _calc_cosine,
    _calc_spearman,
    _calc_euclidean,
    _calc_dtw,
    _find_column,
    _autofit_columns,
    _autofit_forms_sheet,
)
from .curve_comparison import run_plot_curve_comparison, InteractiveCurveComparisonApp
from .subject_evaluation import run_subject_evaluation
from .global_evaluation import run_global_evaluation
from .variation_evaluation import (
    run_variation_evaluation,
    _build_subject_workbook,
    build_global_report
)
from .summary_plots import run_summary_plots, export_all_summary_plots, export_subject_variation_plots
from .questionnaire_summary import run_questionnaire_summary
from .nextmind_settings import run_nextmind_settings_summary
from .subject_summary import run_subject_summary, build_cohort_dataframe
from .trends_summary import run_trends_summary
from .single_summary import (
    run_single_subject_summary,
    list_available_subjects,
    resolve_subject,
    SINGLE_SUMMARY_DIRNAME,
)

# Backward-compatible aliases
run_coherence_evaluation = run_subject_evaluation
run_global_metric_ranking = run_global_evaluation
run_nextmind_settings = run_nextmind_settings_summary
run_single_summary = run_single_subject_summary

__all__ = [
    "ALL_TASKS_ORDERED",
    "BASE_DIR",
    "BP_METRICS_RAW",
    "BP_STATS_MEDIAN_COL",
    "EVALUATION_MODE",
    "IGNORE_RECORDINGS",
    "InteractiveCurveComparisonApp",
    "METRIC_EMOTIV_REF",
    "METRIC_NETWORK_REF",
    "RATIO_METRICS_RAW",
    "RATIO_METRIC_CFG",
    "RATIO_STATS_MEDIAN_COL",
    "RESULTS_DIR",
    "SINGLE_SUMMARY_DIRNAME",
    "TARGET_CANDIDATES",
    "TASKS",
    "TASK_MAPPING",
    "TASK_SHORT_LABELS",
    "VALIDATION_DIR",
    "_align_metrics",
    "_autofit_columns",
    "_autofit_forms_sheet",
    "_build_subject_workbook",
    "_calc_cosine",
    "_calc_dtw",
    "_calc_euclidean",
    "_calc_spearman",
    "_find",
    "_find_analysis_res",
    "_find_column",
    "_find_subject_records_dir",
    "_format_numeric_value",
    "_get_recordings_root",
    "_merge_norm_dataframes",
    "_normalize_token",
    "_resolve_results_root_dir",
    "_select_folder",
    "build_cohort_dataframe",
    "build_global_report",
    "export_all_summary_plots",
    "export_subject_variation_plots",
    "list_available_subjects",
    "resolve_subject",
    "run_global_evaluation",
    "run_nextmind_settings_summary",
    "run_plot_curve_comparison",
    "run_questionnaire_summary",
    "run_single_subject_summary",
    "run_subject_evaluation",
    "run_subject_summary",
    "run_summary_plots",
    "run_trends_summary",
    "run_variation_evaluation",
]
