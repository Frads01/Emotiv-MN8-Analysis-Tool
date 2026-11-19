"""GUI application for visualizing computed EEG metrics and band variations across tasks.

Several subjects can be opened in the same window, one tab each. Switching
task or metric in one subject switches it in all of them, so the same plot of
different subjects can be compared by switching subject tab.

Plots are drawn only when their tab is shown for the first time and are not
written to disk; the "Salva in PDF" button saves the plot currently shown.
"""

import argparse
import os
import tkinter as tk
from tkinter import ttk

import modules.CONSTANTS as cst
from modules.plotter import DataLoader, MetricPlotter, SubjectVariationsTab
from modules.logging_utils import debug, warning


class Subject:
    """Data and plotter of one opened recording."""

    def __init__(self, records_base):
        all_tasks_data, records_base, selected_metrics, metric_labels = DataLoader.load_all(records_base)
        self.name = os.path.basename(records_base)
        self.records_base = records_base
        self.all_tasks_data = all_tasks_data
        self.selected_metrics = selected_metrics
        self.metric_labels = metric_labels
        self.results_base = DataLoader._resolve_results_session_dir(records_base)
        # RESULTS/plots/<subject>/, next to the group-level summary PDFs
        self.plots_dir = os.path.join(os.path.dirname(self.results_base), "plots", self.name)
        self.plotter = MetricPlotter(
            save_dir=self.plots_dir,
            all_tasks_data=all_tasks_data,
            selected_metrics=selected_metrics,
            metric_labels=metric_labels,
            records_base=records_base,
            results_base=self.results_base,
        )
        self.plotter.auto_save = False  # saved only with the "Salva in PDF" button

    def grouped_tasks(self, single_nextmind, split_calibration=False, split_vise=False):
        """Group the tasks into the main tabs: ``{tab name: [(task, data, prefix)]}``.

        With ``single_nextmind`` every NextMind task goes in one "NEXTMIND" tab.
        Otherwise the calibrations share the "NEXTMIND CALIBRATION" tab and the
        Vise trials the "VISE CHALLENGE" tab, unless ``split_calibration`` /
        ``split_vise`` give each of them its own numbered tab
        ("NEXTMIND CALIBRATION 1", "VISE CHALLENGE 2", ...). A split task has
        no prefix, so it is drawn like any other single task.
        """
        grouped = {}
        nextmind_tuples = []
        counts = {}
        for task_name, task_data in self.all_tasks_data.items():
            t_lower = str(task_name).lower()
            if "calibration" in t_lower or "calibrazione" in t_lower:
                group, prefix, split = "NEXTMIND CALIBRATION", "C", split_calibration
            elif "vise" in t_lower:
                group, prefix, split = "VISE CHALLENGE", "V", split_vise
            else:
                group, prefix, split = self.plotter._task_label(task_name, task_data).upper(), "", False
            if prefix and single_nextmind:
                nextmind_tuples.append((task_name, task_data, prefix))
            elif split:
                counts[group] = counts.get(group, 0) + 1
                grouped[f"{group} {counts[group]}"] = [(task_name, task_data, "")]
            else:
                grouped.setdefault(group, []).append((task_name, task_data, prefix))
        if single_nextmind and nextmind_tuples:
            grouped["NEXTMIND"] = nextmind_tuples
        return grouped


def load_subjects(paths):
    """Load every selected recording, skipping (with a warning) the ones that fail."""
    subjects = []
    for i, path in enumerate(paths, start=1):
        print(f"\n[{i}/{len(paths)}] Loading {os.path.basename(path)}")
        try:
            subjects.append(Subject(path))
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc} - recording skipped")
    return subjects


def main(y_range=None, subject_names=None):
    """Ask for recordings and show their plots, until 0 is entered at the menu.

    Closing the plot window goes back to the selection menu. The recordings
    given with ``subject_names`` are opened first, without asking.
    """
    if y_range:
        cst.Y_PLOT_RANGE = y_range

    print("--- SELECTED METRICS PLOTTER ---")
    while True:
        try:
            if subject_names:
                paths = DataLoader.resolve_records(subject_names)
            else:
                paths = DataLoader.select_records_cli()  # entering 0 exits the program
        except ValueError as exc:
            print(f"Error: {exc}")
            if not subject_names:
                return  # RECORDS/ missing or empty: the menu cannot be shown
            paths = []
        subject_names = None  # only the first round uses the command-line names

        subjects = load_subjects(paths)
        if not subjects:
            print("Error: no recording could be loaded.")
            continue
        show_window(subjects)
        print("\nWindow closed, back to the recording selection.")


def show_window(subjects):
    """Open the plot window of ``subjects`` and return when it is closed."""
    names = ", ".join(s.name for s in subjects)
    root = tk.Tk()

    def _set_title():
        root.title(f"EEG Analysis: {names} (Mode: {cst.Y_PLOT_RANGE})")

    _set_title()
    root.geometry("1400x900")

    top_frame = tk.Frame(root)
    top_frame.pack(fill="x", padx=10, pady=(10, 0))
    nextmind_frame = tk.Frame(root)  # second row: layout of the NextMind tabs
    nextmind_frame.pack(fill="x", padx=10)

    plot_nextmind_single_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_AS_SINGLE_PLOT", False))
    split_calibration_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_SPLIT_CALIBRATION", False))
    split_vise_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_SPLIT_VISE", False))
    clip_baseline_var = tk.BooleanVar(value=getattr(cst, "BASELINE_PLOT_CLIP", False))
    show_scaled_var = tk.BooleanVar(value=False)
    combined_var = tk.BooleanVar(value=getattr(cst, "PLOT_METRICS_COMBINED", False))

    content = [None]        # frame holding the notebooks, recreated by rebuild_tabs
    top_notebook = [None]   # subject notebook, or the task notebook with one subject
    pending = {}            # tab frame path -> function drawing it, until first shown
    child_notebook = {}     # tab frame path -> notebook inside that tab
    notebook_level = {}     # notebook path -> "group" or "metric"
    active = {"subject": 0, "group": None, "metric": None}
    is_syncing = [False]

    def _selected_text(nb):
        try:
            return nb.tab(nb.select(), "text")
        except tk.TclError:
            return None

    def _sync_level(level):
        """Select the active tab of ``level`` in every notebook of that level that has it."""
        text = active[level]
        if text is None:
            return
        is_syncing[0] = True
        try:
            for path, lvl in notebook_level.items():
                if lvl != level:
                    continue
                nb = root.nametowidget(path)
                for tab_id in nb.tabs():
                    if nb.tab(tab_id, "text") == text:
                        if nb.select() != tab_id:
                            nb.select(tab_id)
                        break
        except tk.TclError as e:
            debug(f"could not synchronize the tabs: {e}")
        finally:
            is_syncing[0] = False

    def _render_visible():
        """Draw the tabs on the visible path (subject > task > metric) not drawn yet."""
        nb = top_notebook[0]
        while nb is not None:
            sel = nb.select()
            if not sel:
                break
            draw = pending.pop(sel, None)
            if draw is not None:
                frame = root.nametowidget(sel)
                root.config(cursor="watch")
                root.update_idletasks()
                try:
                    draw(frame)
                except Exception as e:
                    warning(f"could not draw the tab '{nb.tab(sel, 'text')}': {e}")
                    ttk.Label(frame, text=f"Errore nel disegno del grafico: {e}").pack(pady=20)
                finally:
                    root.config(cursor="")
            nb = child_notebook.get(sel)

    def _on_tab_changed(event):
        if is_syncing[0]:
            return
        nb = event.widget
        level = notebook_level.get(str(nb))
        if level is not None:
            active[level] = _selected_text(nb)
            _sync_level(level)
        elif nb is top_notebook[0] and len(subjects) > 1:
            try:
                active["subject"] = nb.index(nb.select())
            except tk.TclError:
                pass
        _render_visible()

    def _new_notebook(parent, level=None):
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True, padx=5, pady=5)
        nb.bind("<<NotebookTabChanged>>", _on_tab_changed)
        if level is not None:
            notebook_level[str(nb)] = level
        return nb

    def _add_lazy_tab(nb, text, draw):
        frame = tk.Frame(nb)
        nb.add(frame, text=text)
        pending[str(frame)] = draw
        return frame

    def _build_group(group_nb, subject, group_name, trial_tuples, single_nextmind):
        """Add one task tab with a sub-tab per metric, plus PM METRICS and INFERENCES."""
        plotter = subject.plotter
        main_tab = tk.Frame(group_nb)
        group_nb.add(main_tab, text=group_name)
        metric_nb = _new_notebook(main_tab, level="metric")
        child_notebook[str(main_tab)] = metric_nb

        unified = group_name == "NEXTMIND" and single_nextmind
        multi = (len(trial_tuples) > 1 or bool(trial_tuples[0][2])) and not unified
        t_name, t_data, _ = trial_tuples[0]

        def metric_draw(metric):
            if unified:
                return lambda f: plotter.plot_unified_nextmind_metric(group_name, trial_tuples, metric, parent_frame=f)
            if multi:
                return lambda f: plotter.plot_multi_trial_metric(group_name, trial_tuples, metric, parent_frame=f)
            return lambda f: plotter.plot_single_metric(t_name, t_data, metric, parent_frame=f)

        if unified:
            pm_draw = lambda f: plotter.plot_unified_nextmind_pm(group_name, trial_tuples, parent_frame=f)
            inf_draw = lambda f: plotter.plot_unified_nextmind_inferences(group_name, trial_tuples, parent_frame=f)
        elif multi:
            pm_draw = lambda f: plotter.plot_multi_trial_pm(group_name, trial_tuples, parent_frame=f)
            inf_draw = lambda f: plotter.plot_multi_trial_inferences(group_name, trial_tuples, parent_frame=f)
        else:
            pm_draw = lambda f: plotter.plot_single_pm(t_name, t_data, parent_frame=f)
            inf_draw = lambda f: plotter.plot_single_inferences(t_name, t_data, parent_frame=f)

        if combined_var.get():
            # One tab with every metric (main channel only), instead of one tab per metric
            if unified:
                combined_draw = lambda f: plotter.plot_unified_nextmind_combined(group_name, trial_tuples, parent_frame=f)
            elif multi:
                combined_draw = lambda f: plotter.plot_multi_trial_combined(group_name, trial_tuples, parent_frame=f)
            else:
                combined_draw = lambda f: plotter.plot_single_combined(t_name, t_data, parent_frame=f)
            tabs = [(plotter.combined_title(), combined_draw)]
        else:
            tabs = [(subject.metric_labels.get(m, m).upper(), metric_draw(m)) for m in subject.selected_metrics]
        quality_draw = lambda f: plotter.plot_signal_quality(group_name, trial_tuples, unified=unified, parent_frame=f)
        tabs += [("PM METRICS", pm_draw), ("INFERENCES", inf_draw), ("QUALITÀ SEGNALE", quality_draw)]
        for text, draw in tabs:
            _add_lazy_tab(metric_nb, text, draw)

    def _build_subject(parent, subject, single_nextmind):
        """Build the task notebook of one subject, returning it."""
        group_nb = _new_notebook(parent, level="group")
        groups = subject.grouped_tasks(single_nextmind, split_calibration_var.get(), split_vise_var.get())
        for group_name, trial_tuples in groups.items():
            _build_group(group_nb, subject, group_name, trial_tuples, single_nextmind)

        def draw_variations(frame, subject=subject):
            SubjectVariationsTab(
                parent_frame=frame,
                results_base=subject.results_base,
                records_base=subject.records_base,
                selected_metrics=subject.selected_metrics,
                metric_labels=subject.metric_labels,
            )

        _add_lazy_tab(group_nb, "RIASSUNTO VARIAZIONI", draw_variations)
        session_quality_draw = lambda f: subject.plotter.plot_session_quality(subject.name, parent_frame=f)
        _add_lazy_tab(group_nb, "QUALITÀ SESSIONE", session_quality_draw)
        return group_nb

    def rebuild_tabs():
        """Recreate the notebooks (drawing only the visible tab), keeping the selection."""
        if content[0] is not None:
            content[0].destroy()
        pending.clear()
        child_notebook.clear()
        notebook_level.clear()

        single_nextmind = plot_nextmind_single_var.get()
        cst.BASELINE_PLOT_CLIP = clip_baseline_var.get()
        for subject in subjects:
            subject.plotter.clip_plotted_data = clip_baseline_var.get()
            subject.plotter.show_scaled = show_scaled_var.get()

        content[0] = tk.Frame(root)
        content[0].pack(fill="both", expand=True, padx=5, pady=5)

        is_syncing[0] = True
        try:
            if len(subjects) == 1:
                top_notebook[0] = _build_subject(content[0], subjects[0], single_nextmind)
            else:
                subject_nb = ttk.Notebook(content[0])
                subject_nb.pack(fill="both", expand=True, padx=5, pady=5)
                subject_nb.bind("<<NotebookTabChanged>>", _on_tab_changed)
                top_notebook[0] = subject_nb
                for subject in subjects:
                    frame = tk.Frame(subject_nb)
                    subject_nb.add(frame, text=subject.name)
                    child_notebook[str(frame)] = _build_subject(frame, subject, single_nextmind)
                subject_nb.select(min(active["subject"], len(subjects) - 1))
        finally:
            is_syncing[0] = False

        _sync_level("group")
        _sync_level("metric")
        _render_visible()

    def _shown_frame():
        """Innermost tab frame on the visible path (subject > task > metric)."""
        nb, frame = top_notebook[0], None
        while nb is not None and nb.select():
            frame = root.nametowidget(nb.select())
            nb = child_notebook.get(str(frame))
        return frame

    def save_shown_pdf():
        """Save as PDF the plot shown in the window."""
        frame = _shown_frame()
        try:
            path = MetricPlotter.save_shown_figure(frame) if frame is not None else None
        except Exception as e:
            warning(f"could not save the plot: {e}")
            save_status.config(text=f"Errore nel salvataggio: {e}")
            return
        if path is None:
            save_status.config(text="Questa scheda non ha un grafico da salvare")
            return
        print(f"Plot saved: {path}")
        save_status.config(text=f"Salvato: {os.path.basename(path)}")

    split_checks = []

    def _on_nextmind_layout_changed():
        """Rebuild the tabs; the split options do nothing while NextMind is compacted."""
        state = "disabled" if plot_nextmind_single_var.get() else "normal"
        for check in split_checks:
            check.config(state=state)
        rebuild_tabs()

    ttk.Label(nextmind_frame, text="Schede NextMind:").pack(side="left", padx=(5, 4), pady=2)
    ttk.Checkbutton(
        nextmind_frame,
        text="Compatta NextMind (Calibrazione + Vise) in unico plot",
        variable=plot_nextmind_single_var,
        command=_on_nextmind_layout_changed,
    ).pack(side="left", padx=5, pady=2)

    for text, var in (("Scheda per ogni calibrazione", split_calibration_var),
                      ("Scheda per ogni Vise Challenge", split_vise_var)):
        check = ttk.Checkbutton(nextmind_frame, text=text, variable=var, command=_on_nextmind_layout_changed)
        check.pack(side="left", padx=15, pady=2)
        split_checks.append(check)
    if plot_nextmind_single_var.get():
        for check in split_checks:
            check.config(state="disabled")

    ttk.Checkbutton(
        top_frame,
        text="Baseline Clipping",
        variable=clip_baseline_var,
        command=rebuild_tabs,
    ).pack(side="left", padx=15, pady=2)

    ttk.Checkbutton(
        top_frame,
        text="Mostra PM/TSC Scaled",
        variable=show_scaled_var,
        command=rebuild_tabs,
    ).pack(side="left", padx=15, pady=2)

    ttk.Checkbutton(
        top_frame,
        text="Unisci CL, CS, ATT in un grafico",
        variable=combined_var,
        command=rebuild_tabs,
    ).pack(side="left", padx=15, pady=2)

    # Y-axis mode of the metric plots (cst.Y_PLOT_RANGE), changeable without restarting
    y_modes = {
        "threshold": "threshold: curve tagliate ai limiti, soglie sull'asse",
        "continue": "continue: nessun taglio, nessuna soglia",
        "discrete": "discrete: ogni valore sulla soglia più vicina",
    }
    ttk.Label(top_frame, text="Scala asse Y:").pack(side="left", padx=(15, 4), pady=2)
    y_mode_var = tk.StringVar(value=y_modes.get(cst.Y_PLOT_RANGE, y_modes["threshold"]))
    combo_y_mode = ttk.Combobox(top_frame, state="readonly", width=48,
                                values=list(y_modes.values()), textvariable=y_mode_var)

    def _on_y_mode_changed(event=None):
        """Apply the selected Y-axis mode and redraw every tab."""
        cst.Y_PLOT_RANGE = next(k for k, v in y_modes.items() if v == y_mode_var.get())
        _set_title()
        rebuild_tabs()

    combo_y_mode.bind("<<ComboboxSelected>>", _on_y_mode_changed)
    combo_y_mode.pack(side="left", padx=4, pady=2)

    ttk.Button(top_frame, text="Salva in PDF", command=save_shown_pdf).pack(side="right", padx=5, pady=2)
    save_status = ttk.Label(nextmind_frame, text="")  # result of the last "Salva in PDF"
    save_status.pack(side="right", padx=5, pady=2)

    rebuild_tabs()
    print(f"\nUI generated successfully ({len(subjects)} subject(s)). "
          f"Close the window to go back to the recording selection.")

    def _on_close():
        """Handle window close event and terminate Tkinter main loop."""
        try:
            root.quit()
        except Exception as e:
            debug(f"could not leave the Tk event loop: {e}")

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()
    try:
        root.destroy()
    except Exception as e:
        debug(f"could not destroy the window: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot selected EEG metrics from TASK_RECORD")
    parser.add_argument(
        "--y-range",
        choices=["threshold", "continue", "discrete"],
        default=cst.Y_PLOT_RANGE,
        help="Common Y-axis scaling mode across bands and ratios",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        metavar="NAME",
        help="Recordings to open (folder name in RECORDS/, Sub101 or 101); asked on the terminal if omitted",
    )
    args = parser.parse_args()
    main(y_range=args.y_range, subject_names=args.subjects)
