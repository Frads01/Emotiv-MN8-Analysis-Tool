"""
modules.validation
==================
Statistical validation, cross-modal comparison and evaluation suite of
``VALIDATION.py``.

Exposed operations:
- run_plot_curve_comparison (from .curve_comparison): comparison curves
- run_subject_evaluation (from .subject_evaluation): per-subject evaluation
- run_global_evaluation (from .global_evaluation): global evaluation
- run_questionnaire_summary (from .questionnaire_summary): questionnaire data
- run_nextmind_settings_summary (from .nextmind_settings): NextMind settings
- run_performance_summary (from .performance_summary): performance data
"""


# Imported first: it sets the font of all the figures before any is created.
from .. import plot_style  # noqa: F401

from .utils import (
    BASE_DIR,
    RESULTS_DIR,
    VALIDATION_DIR,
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
from .questionnaire_summary import run_questionnaire_summary
from .nextmind_settings import run_nextmind_settings_summary
from .performance_summary import run_performance_summary

# Backward-compatible aliases
run_coherence_evaluation = run_subject_evaluation
run_global_metric_ranking = run_global_evaluation
run_nextmind_settings = run_nextmind_settings_summary

__all__ = [
    "ALL_TASKS_ORDERED",
    "BASE_DIR",
    "BP_METRICS_RAW",
    "BP_STATS_MEDIAN_COL",
    "EVALUATION_MODE",
    "InteractiveCurveComparisonApp",
    "METRIC_EMOTIV_REF",
    "METRIC_NETWORK_REF",
    "RATIO_METRICS_RAW",
    "RATIO_METRIC_CFG",
    "RATIO_STATS_MEDIAN_COL",
    "RESULTS_DIR",
    "TARGET_CANDIDATES",
    "TASKS",
    "TASK_MAPPING",
    "TASK_SHORT_LABELS",
    "VALIDATION_DIR",
    "_align_metrics",
    "_autofit_columns",
    "_autofit_forms_sheet",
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
    "run_global_evaluation",
    "run_nextmind_settings_summary",
    "run_performance_summary",
    "run_plot_curve_comparison",
    "run_questionnaire_summary",
    "run_subject_evaluation",
]

# >>> full
# The summary workbooks and plots of the full version: variations and trends
# (options 5 and 12), group summary plots (option 6), subject summary
# (option 9) and single-subject summary (option 10).
from .utils import IGNORE_RECORDINGS
from .variation_evaluation import (
    run_variation_evaluation,
    _build_subject_workbook,
    build_global_report
)
from .summary_plots import run_summary_plots, export_all_summary_plots, export_subject_variation_plots
from .subject_summary import run_subject_summary, build_cohort_dataframe
from .trends_summary import run_trends_summary
from .single_summary import (
    run_single_subject_summary,
    list_available_subjects,
    resolve_subject,
)

run_single_summary = run_single_subject_summary

__all__ += [
    "IGNORE_RECORDINGS",
    "_build_subject_workbook",
    "build_cohort_dataframe",
    "build_global_report",
    "export_all_summary_plots",
    "export_subject_variation_plots",
    "list_available_subjects",
    "resolve_subject",
    "run_single_subject_summary",
    "run_subject_summary",
    "run_summary_plots",
    "run_trends_summary",
    "run_variation_evaluation",
]
# <<< full
