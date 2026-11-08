"""
modules.metrics
===============
Building the final metrics from the EEG features.

It does three things:

1. **Computation** - :class:`StdMetrics` combines the band and index variations
   into the three cognitive dimensions (load, stress, attention), applying the
   configured smoothing.
2. **Attaching external references** - ``attach_pm_to_metrics`` aligns the
   Emotiv PM indexes to the EEG epochs; ``attach_tsc_to_metrics`` and
   ``attach_inferences_to_results`` do the same with the predictions of the
   TSception networks trained on STEW, MSD and SAM40.
3. **Export** - ``save_task_results``, ``save_processed_global`` and
   ``save_norm_global`` write the CSV and JSON files in ``RESULTS/``, renaming
   the columns to the canonical form ``band.<band>.<channel>`` and
   ``ratio.<index>.<channel>``.

In between sit the global processing steps, i.e. those that look at all the
tasks together instead of one at a time: ``global_winsorization``,
``global_normalization`` and their orchestrator
``apply_global_processing_pipeline``.

This file only exposes the public interface of the package. It does not import
libraries on behalf of the submodules: each one declares its own dependencies.
"""

from .std_metrics import StdMetrics
from .utils import (
    CHANNELS_AND_CLUSTERS,
    STAT_SUFFIXES,
    apply_global_processing_pipeline,
    attach_inferences_to_results,
    attach_pm_to_metrics,
    attach_tsc_to_metrics,
    filter_metric_pm_fields_for_norm,
    filter_metric_pm_fields_for_raw,
    global_normalization,
    global_winsorization,
    is_epoch_in_valid_infos,
    load_emotiv_pm,
    normalize_baseline_reference,
    save_data_to_file,
    save_norm_global,
    save_processed_global,
    save_task_results,
    smooth_raw_features,
)

__all__ = [
    "StdMetrics",
    "CHANNELS_AND_CLUSTERS",
    "STAT_SUFFIXES",
    "apply_global_processing_pipeline",
    "attach_inferences_to_results",
    "attach_pm_to_metrics",
    "attach_tsc_to_metrics",
    "filter_metric_pm_fields_for_norm",
    "filter_metric_pm_fields_for_raw",
    "global_normalization",
    "global_winsorization",
    "is_epoch_in_valid_infos",
    "load_emotiv_pm",
    "normalize_baseline_reference",
    "save_data_to_file",
    "save_norm_global",
    "save_processed_global",
    "save_task_results",
    "smooth_raw_features",
]
