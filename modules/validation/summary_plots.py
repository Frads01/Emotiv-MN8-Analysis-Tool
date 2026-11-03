"""
summary_plots.py
================
Delegator module for Option 6: group-level summary plots and dashboard UI.
Invokes the interactive multi-tab plotter or headless PDF exporter from modules.plotter.summary_plotter.
"""

from modules.plotter.summary_plotter import (
    run_summary_plots,
    export_all_summary_plots,
    export_subject_variation_plots,
    SummaryPlotter,
    SummaryPlotsApp,
    SubjectVariationsTab
)

__all__ = [
    "run_summary_plots",
    "export_all_summary_plots",
    "export_subject_variation_plots",
    "SummaryPlotter",
    "SummaryPlotsApp",
    "SubjectVariationsTab",
]
