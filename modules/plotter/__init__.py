"""
modules.plotter
===============
Plots and interactive windows, used by ``PLOTTER.py`` and by the options of
``VALIDATION.py``.

- :class:`DataLoader` - finds and loads the files of a subject from
  ``RESULTS/``, resolving the mapping between ``RECORDS`` and ``RESULTS``
  folders and the sessions split over two folders.
- :class:`MetricPlotter` - plots per metric and per task: time course,
  components, comparison with the Emotiv indexes.
- :class:`ComparisonPlotter` - overlay of EEG curves, Emotiv indexes and
  network predictions on the same time axis.

This file only exposes the public interface of the package. It does not import
libraries on behalf of the submodules: each one declares its own dependencies.

Note: importing this package loads Matplotlib with the Tk backend. The
computation modules must not depend on it, otherwise the pipeline would not run
on a machine without a graphical interface.
"""

# Imported first: it sets the font of all the figures before any is created.
from .. import plot_style  # noqa: F401

from .metrics_plotter import MetricPlotter
from .data_loader import DataLoader
from .comparison_plotter import ComparisonPlotter
from .utils import (
    add_plot_tooltips,
    close_tk_window,
    clip_data_series,
    plot_smooth_line,
    save_metrics_plot,
)

__all__ = [
    "ComparisonPlotter",
    "DataLoader",
    "MetricPlotter",
    "add_plot_tooltips",
    "close_tk_window",
    "clip_data_series",
    "plot_smooth_line",
    "save_metrics_plot",
]

# >>> full
# Box plots of CL, CS and AT per task (group: one value per subject; one
# subject: its windows): SummaryPlotter draws them, SummaryPlotsApp and
# SubjectVariationsTab are the Tkinter windows that show them,
# run_summary_plots starts them.
from .summary_plotter import (
    SubjectVariationsTab,
    SummaryPlotsApp,
    SummaryPlotter,
    run_summary_plots,
)

__all__ += ["SubjectVariationsTab", "SummaryPlotsApp", "SummaryPlotter", "run_summary_plots"]
# <<< full
