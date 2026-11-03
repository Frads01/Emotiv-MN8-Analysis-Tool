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
- Option 9: run_subject_extremes_summary (from .subject_extremes)
- Option 10: run_single_subject_summary (from .single_summary)
"""

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from .. import CONSTANTS as cst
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
from .subject_extremes import run_subject_extremes_summary, build_cohort_dataframe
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
run_subject_extremes = run_subject_extremes_summary
run_single_summary = run_single_subject_summary

__all__ = [
    "run_plot_curve_comparison",
    "run_subject_evaluation",
    "run_global_evaluation",
    "run_variation_evaluation",
    "run_summary_plots",
    "export_all_summary_plots",
    "run_questionnaire_summary",
    "run_nextmind_settings_summary",
    "run_nextmind_settings",
    "run_subject_extremes_summary",
    "run_subject_extremes",
    "build_cohort_dataframe",
    "run_single_subject_summary",
    "run_single_summary",
    "export_subject_variation_plots",
    "list_available_subjects",
    "resolve_subject",
    "SINGLE_SUMMARY_DIRNAME",
    "run_coherence_evaluation",
    "run_global_metric_ranking",
    "_find_subject_records_dir",
    "_build_subject_workbook",
    "build_global_report",
    "_select_folder",
    "_get_recordings_root",
    "_resolve_results_root_dir",
    "BASE_DIR",
    "RESULTS_DIR",
    "VALIDATION_DIR",
    "IGNORE_RECORDINGS",
    "TASKS",
    "TARGET_CANDIDATES",
    "EVALUATION_MODE",
]
