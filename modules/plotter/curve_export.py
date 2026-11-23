"""Export of the PLOTTER curves of one subject as PDF files.

Run from ``PLOTTER.py``: the "Esporta curve (PDF)" button of the window, or
``python PLOTTER.py --export-curves --subjects ...`` without opening it.

The plots are the ones of ``PLOTTER.py``, drawn in the style of the thesis
plots: no title, Italian texts, text size ``EXPORT_FONT_SCALE`` (single plots)
and ``EXPORT_FONT_SCALE_CALIBRATION`` (calibrations side by side), the
colors ``PLOT_COLOR_*``, the legend naming each metric by its meaning and
biomarker (``Carico cognitivo (Task Load Index)``, ``Stress (...)``,
``Attenzione (...)``), one row per kind of data (one column per kind when the
rows would be wider than the plot; above a single plot it spans its whole
width), and no baseline median line. Files, in
``RESULTS/<subject>/plots/curves/``:

- ``1_<task>_<metric>.pdf``: every cognitive task (SART, Stroop, Arithmetic)
  and metric, with the T7 / T8 channels (9 files);
- ``2_<task>_all_metrics.pdf``: the three metrics of every cognitive task, main
  channel only (3 files);
- ``2b_<task>_metrics_stacked.pdf``: the three metrics of every cognitive task
  as stacked subplots with T7 / T8 channels sharing the time axis (3 files);
- ``3_calibration.pdf`` / ``3_calibration_max_confidence.pdf``: every
  calibration of the subject side by side, the three metrics, without and with
  the max confidence table;
- ``3_calibration_vertical.pdf`` / ``3_calibration_vertical_max_confidence.pdf``:
  calibrations stacked vertically, without and with the max confidence table;
- ``4_vise1_<metric>.pdf``: vise1, one file per metric, with T7 / T8;
- ``5_vise1_all_metrics.pdf``: the three metrics of vise1, main channel only.

"""

import contextlib
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt

from .. import CONSTANTS as cst
from ..logging_utils import warning
from .data_loader import DataLoader
from .metrics_plotter import MetricPlotter

#: Cognitive tasks of the export, in order: (keyword of the task name, file name part).
COGNITIVE_TASKS = (("sart", "sart"), ("stroop", "stroop"), ("arithmetic", "arithmetic"))

#: Figure sizes in inches of the thesis plots: cognitive tasks, vise1 (its
#: legend has a column per kind of data, so a narrower and taller figure).
SINGLE_FIGSIZE = (16, 5.38)
VISE_FIGSIZE = (13.71, 6.28)

#: File name part of each meaning.
ROLE_FILES = {"cl": "cognitive_load", "cs": "stress", "at": "attention"}


def _task_index(name):
    """Trailing session number of a task name (``..._vise_2`` -> 2; 1 without number)."""
    m = re.search(r"_(\d+)$", str(name))
    return int(m.group(1)) if m else 1


def export_subject_curves(results_dir, records_dir=None, output_dir=None, verbose=True,
                          colors=None, font_scale=None):
    """Save the PLOTTER curves of one subject (see the module docstring).

    Args:
        results_dir: the subject folder in ``RESULTS``.
        records_dir: the subject folder in ``RECORDS`` (found from the name if None).
        output_dir: destination; default ``<results_dir>/plots/curves``.
        verbose: print every file written.
        colors: ``{"cl", "cs", "at": color}``; default the ``PLOT_COLOR_*`` constants.
        font_scale: text size factor of every plot; default ``EXPORT_FONT_SCALE`` and
            ``EXPORT_FONT_SCALE_CALIBRATION``.

    Returns:
        list[Path]: the PDF files written.
    """
    results_dir = Path(results_dir)
    if records_dir is None:
        from modules.validation.variation_evaluation import _find_subject_records_dir
        records_dir = _find_subject_records_dir(results_dir.name, results_dir.parent)
    if records_dir is None:
        warning(f"{results_dir.name}: RECORDS folder not found, curves not exported.")
        return []
    output_dir = Path(output_dir) if output_dir is not None else results_dir / "plots" / "curves"
    output_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        tasks, records_base, selected_metrics, metric_labels = DataLoader.load_all(str(records_dir))
    plotter = MetricPlotter(save_dir=str(output_dir), all_tasks_data=tasks, selected_metrics=selected_metrics,
                            metric_labels=metric_labels, records_base=records_base, results_base=str(results_dir))
    plotter.auto_save = False
    plotter.export_labels = True
    plotter.show_baseline = False
    if colors:
        plotter.set_role_colors(colors["cl"], colors["cs"], colors["at"])
    single_scale = float(font_scale if font_scale is not None else getattr(cst, "EXPORT_FONT_SCALE", 2.4))
    calibration_scale = float(font_scale if font_scale is not None
                              else getattr(cst, "EXPORT_FONT_SCALE_CALIBRATION", 1.8))
    plotter.font_scale = single_scale
    plotter.single_figsize = SINGLE_FIGSIZE
    shown = {}
    plotter._display_figure = lambda fig, parent_frame: shown.__setitem__("fig", fig)

    saved = []

    def _save(fname, draw):
        """Draw one plot and write it as ``fname``."""
        shown.pop("fig", None)
        try:
            draw()
            fig = shown.get("fig")
            if fig is None:
                return
            path = output_dir / fname
            fig.savefig(path, format="pdf", bbox_inches="tight")
            plt.close(fig)
            saved.append(path)
            if verbose:
                print(f"  -> Saved {path.name}")
        except Exception as e:
            warning(f"{results_dir.name}: {fname} not exported: {e}")

    names = list(tasks)
    roles = {m: ROLE_FILES.get(plotter._metric_role(m), MetricPlotter._safe_name(m)) for m in selected_metrics}

    # 1-2. Cognitive tasks: one plot per metric, then the three metrics together
    for keyword, part in COGNITIVE_TASKS:
        task = next((n for n in names if keyword in str(n).lower()), None)
        if task is None:
            warning(f"{results_dir.name}: no {keyword} task.")
            continue
        for metric in selected_metrics:
            _save(f"1_{part}_{roles[metric]}.pdf",
                  lambda t=task, m=metric: plotter.plot_single_metric(t, tasks[t], m))
        _save(f"2_{part}_all_metrics.pdf", lambda t=task: plotter.plot_single_combined(t, tasks[t]))
        _save(f"2b_{part}_metrics_stacked.pdf", lambda t=task: plotter.plot_single_task_metrics_stacked(t, tasks[t]))

    # 3. Calibrations side by side and vertical, without and with the max confidence table
    cals = sorted((n for n in names if MetricPlotter._is_calibration(n)), key=_task_index)
    if cals:
        trials = [(n, tasks[n], "C") for n in cals]
        for fname, with_box in (("3_calibration.pdf", False), ("3_calibration_max_confidence.pdf", True)):
            plotter.show_calibration_box = with_box
            plotter.font_scale = calibration_scale
            _save(fname, lambda: plotter.plot_multi_trial_combined("Calibrazione", trials))
        for fname, with_box in (("3_calibration_vertical.pdf", False), ("3_calibration_vertical_max_confidence.pdf", True)):
            plotter.show_calibration_box = with_box
            plotter.font_scale = calibration_scale
            _save(fname, lambda: plotter.plot_multi_trial_combined("Calibrazione", trials, vertical=True))
        plotter.font_scale = single_scale
    else:
        warning(f"{results_dir.name}: no calibration.")

    # 4-5. vise1: one plot per metric, then the three metrics together
    vises = sorted((n for n in names if "vise" in str(n).lower()), key=_task_index)
    vise1 = next((n for n in vises if _task_index(n) == 1), vises[0] if vises else None)
    if vise1 is not None:
        plotter.single_figsize = VISE_FIGSIZE
        for metric in selected_metrics:
            _save(f"4_vise1_{roles[metric]}.pdf", lambda m=metric: plotter.plot_single_metric(vise1, tasks[vise1], m))
        _save("5_vise1_all_metrics.pdf", lambda: plotter.plot_single_combined(vise1, tasks[vise1]))
    else:
        warning(f"{results_dir.name}: no Vise Challenge.")

    if verbose:
        print(f"[OK] {len(saved)} curve plots of {results_dir.name} saved to: {output_dir}")
    return saved
