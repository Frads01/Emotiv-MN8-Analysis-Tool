"""GUI application for visualizing computed EEG metrics and band variations across tasks.

Several subjects can be opened in the same window, one tab each. Switching
task or metric in one subject switches it in all of them, so the same plot of
different subjects can be compared by switching subject tab.

Plots are drawn only when their tab is shown for the first time and are not
written to disk; the "Salva in PDF" button saves the plot currently shown, the
"Esporta curve (PDF)" button writes the fixed set of curve plots of every open
subject (see ``modules.plotter.curve_export``). ``--export-curves`` writes the
same set without opening the window.
"""

import argparse
import os
import re
import tkinter as tk
from tkinter import colorchooser, ttk

import modules.CONSTANTS as cst
from modules.plotter import DataLoader, MetricPlotter
from modules.plotter.curve_export import export_subject_curves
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

    def grouped_tasks(self, single_nextmind, split_calibration=False, split_vise=False, hide_later_vise=False):
        """Group the tasks into the main tabs: ``{tab name: [(task, data, prefix)]}``.

        With ``single_nextmind`` every NextMind task goes in one "NEXTMIND" tab.
        Otherwise the calibrations share the "NEXTMIND CALIBRATION" tab and the
        Vise trials the "VISE CHALLENGE" tab, unless ``split_calibration`` /
        ``split_vise`` give each of them its own numbered tab
        ("NEXTMIND CALIBRATION 1", "VISE CHALLENGE 2", ...). A split task has
        no prefix, so it is drawn like any other single task. With
        ``hide_later_vise`` only the first Vise Challenge is kept (no vise2, ...).
        """
        grouped = {}
        nextmind_tuples = []
        counts = {}
        for task_name, task_data in self.all_tasks_data.items():
            t_lower = str(task_name).lower()
            if "calibration" in t_lower or "calibrazione" in t_lower:
                group, prefix, split = "NEXTMIND CALIBRATION", "C", split_calibration
            elif "vise" in t_lower:
                index = re.search(r"_(\d+)$", t_lower)
                if hide_later_vise and index and int(index.group(1)) != 1:
                    continue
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


def export_curves_cli(subject_names=None):
    """Write the curve PDFs of the chosen recordings, without opening the window.

    ``subject_names`` as for ``--subjects`` (``all`` = every recording that has
    a RESULTS folder); asked on the terminal if empty.
    """
    try:
        if subject_names and [n.lower() for n in subject_names] in (["all"], ["tutti"]):
            records_dir, entries, _ = DataLoader._list_records()
            paths = [os.path.join(records_dir, e) for e in entries]
        elif subject_names:
            paths = DataLoader.resolve_records(subject_names)
        else:
            paths = DataLoader.select_records_cli()
    except ValueError as exc:
        print(f"Error: {exc}")
        return
    for i, path in enumerate(paths, start=1):
        results_base = DataLoader._resolve_results_session_dir(path)
        if not results_base or not os.path.isdir(results_base):
            print(f"[{i}/{len(paths)}] {os.path.basename(path)}: no RESULTS folder, skipped")
            continue
        print(f"\n[{i}/{len(paths)}] Curves of {os.path.basename(path)}")
        export_subject_curves(results_base, records_dir=path)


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

    # Always visible: save the plot shown. Below, the plots and the options in two tabs.
    top_frame = tk.Frame(root)
    top_frame.pack(fill="x", padx=10, pady=(8, 0))
    main_nb = ttk.Notebook(root)
    main_nb.pack(fill="both", expand=True, padx=5, pady=5)
    plots_tab = tk.Frame(main_nb)
    main_nb.add(plots_tab, text="GRAFICI")
    options_tab = ttk.Frame(main_nb)
    main_nb.add(options_tab, text="OPZIONI")

    plot_nextmind_single_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_AS_SINGLE_PLOT", False))
    split_calibration_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_SPLIT_CALIBRATION", False))
    split_vise_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_SPLIT_VISE", False))
    hide_vise_var = tk.BooleanVar(value=getattr(cst, "PLOT_HIDE_LATER_VISE", True))
    clip_baseline_var = tk.BooleanVar(value=getattr(cst, "BASELINE_PLOT_CLIP", False))
    show_scaled_var = tk.BooleanVar(value=False)
    combined_var = tk.BooleanVar(value=getattr(cst, "PLOT_METRICS_COMBINED", False))
    show_baseline_var = tk.BooleanVar(value=getattr(cst, "PLOT_SHOW_BASELINE", True))
    calib_box_var = tk.BooleanVar(value=getattr(cst, "PLOT_SHOW_CALIBRATION_BOX", True))
    font_scales = ["80%", "100%", "120%", "125%", "150%", "175%", "200%"]
    font_scale_var = tk.StringVar(value=f"{round(float(getattr(cst, 'PLOT_FONT_SCALE', 1.0)) * 100)}%")
    color_vars = {key: tk.StringVar(value=getattr(cst, name, default)) for key, name, default in (
        ("cl", "PLOT_COLOR_CL", "#0072B2"), ("cs", "PLOT_COLOR_CS", "#FF8000"), ("at", "PLOT_COLOR_AT", "#00CC00"))}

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
        groups = subject.grouped_tasks(single_nextmind, split_calibration_var.get(), split_vise_var.get(),
                                       hide_vise_var.get())
        for group_name, trial_tuples in groups.items():
            _build_group(group_nb, subject, group_name, trial_tuples, single_nextmind)

        # >>> full
        # Box plots of the windows, time courses and deviation from the group mean.
        from modules.plotter import SubjectVariationsTab

        def draw_variations(frame, subject=subject):
            SubjectVariationsTab(
                parent_frame=frame,
                results_base=subject.results_base,
                records_base=subject.records_base,
                selected_metrics=subject.selected_metrics,
                metric_labels=subject.metric_labels,
                colors=subject.plotter.role_colors(),
            )

        _add_lazy_tab(group_nb, "RIASSUNTO VARIAZIONI", draw_variations)
        # <<< full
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
            subject.plotter.show_baseline = show_baseline_var.get()
            subject.plotter.show_calibration_box = calib_box_var.get()
            subject.plotter.font_scale = float(font_scale_var.get().rstrip("%")) / 100.0
            subject.plotter.set_role_colors(*(color_vars[k].get() for k in ("cl", "cs", "at")))

        content[0] = tk.Frame(plots_tab)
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

    def export_curves():
        """Write the curve PDFs of every open subject, in the thesis style (``EXPORT_FONT_SCALE``, ``PLOT_COLOR_*``)."""
        root.config(cursor="watch")
        root.update_idletasks()
        try:
            written = []
            for subject in subjects:
                save_status.config(text=f"Esportazione curve di {subject.name}...")
                root.update_idletasks()
                written += export_subject_curves(subject.results_base, records_dir=subject.records_base)
            where = (os.path.join(subjects[0].results_base, "plots", "curves") if len(subjects) == 1
                     else "RESULTS/<soggetto>/plots/curves")
            save_status.config(text=f"Esportate {len(written)} curve in {where}")
        except Exception as e:
            warning(f"could not export the curves: {e}")
            save_status.config(text=f"Errore nell'esportazione: {e}")
        finally:
            root.config(cursor="")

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

    # ---------------- options tab: every option, grouped; each one redraws the plots
    def _section(title, row, col):
        frame = ttk.LabelFrame(options_tab, text=title)
        frame.grid(row=row, column=col, sticky="nsew", padx=10, pady=8)
        return frame

    def _check(parent, text, var, command=rebuild_tabs):
        check = ttk.Checkbutton(parent, text=text, variable=var, command=command)
        check.pack(anchor="w", padx=8, pady=3)
        return check

    options_tab.columnconfigure(0, weight=1)
    options_tab.columnconfigure(1, weight=1)

    curves = _section("Curve", 0, 0)
    _check(curves, "Unisci CL, CS, ATT in un grafico", combined_var)
    _check(curves, "Mostra la mediana della baseline (linea tratteggiata a 0)", show_baseline_var)
    _check(curves, "Baseline Clipping", clip_baseline_var)
    _check(curves, "Mostra PM/TSC Scaled", show_scaled_var)

    # Y-axis mode of the metric plots (cst.Y_PLOT_RANGE), changeable without restarting
    y_modes = {
        "threshold": "threshold: curve tagliate ai limiti, soglie sull'asse",
        "continue": "continue: nessun taglio, nessuna soglia",
        "discrete": "discrete: ogni valore sulla soglia più vicina",
    }
    ttk.Label(curves, text="Scala asse Y:").pack(anchor="w", padx=8, pady=(8, 2))
    y_mode_var = tk.StringVar(value=y_modes.get(cst.Y_PLOT_RANGE, y_modes["threshold"]))
    combo_y_mode = ttk.Combobox(curves, state="readonly", width=48,
                                values=list(y_modes.values()), textvariable=y_mode_var)

    def _on_y_mode_changed(event=None):
        """Apply the selected Y-axis mode and redraw every tab."""
        cst.Y_PLOT_RANGE = next(k for k, v in y_modes.items() if v == y_mode_var.get())
        _set_title()
        rebuild_tabs()

    combo_y_mode.bind("<<ComboboxSelected>>", _on_y_mode_changed)
    combo_y_mode.pack(anchor="w", padx=8, pady=(0, 8))

    split_checks = []

    def _on_nextmind_layout_changed():
        """Rebuild the tabs; the split options do nothing while NextMind is compacted."""
        state = "disabled" if plot_nextmind_single_var.get() else "normal"
        for check in split_checks:
            check.config(state=state)
        rebuild_tabs()

    nextmind = _section("Schede NextMind", 0, 1)
    _check(nextmind, "Compatta NextMind (Calibrazione + Vise) in unico plot", plot_nextmind_single_var,
           _on_nextmind_layout_changed)
    for text, var in (("Scheda per ogni calibrazione", split_calibration_var),
                      ("Scheda per ogni Vise Challenge", split_vise_var)):
        split_checks.append(_check(nextmind, text, var, _on_nextmind_layout_changed))
    _check(nextmind, "Nascondi vise2 (mostra solo la prima Vise Challenge)", hide_vise_var)
    if plot_nextmind_single_var.get():
        for check in split_checks:
            check.config(state="disabled")

    text_box = _section("Testo", 1, 0)
    ttk.Label(text_box, text="Dimensione del testo dei grafici (anche nel PDF salvato):").pack(
        anchor="w", padx=8, pady=(4, 2))
    combo_font = ttk.Combobox(text_box, state="readonly", width=8, values=font_scales,
                              textvariable=font_scale_var)
    combo_font.bind("<<ComboboxSelected>>", lambda e: rebuild_tabs())
    combo_font.pack(anchor="w", padx=8, pady=(0, 8))

    colors_box = _section("Colori delle curve", 1, 1)
    for key, text in (("cl", "Carico cognitivo (CL, STEW)"), ("cs", "Stress (CS, PM stress, MSD)"),
                      ("at", "Attenzione (AT, PM attention)")):
        row = ttk.Frame(colors_box)
        row.pack(anchor="w", padx=8, pady=3)
        swatch = tk.Label(row, width=3, bg=color_vars[key].get(), relief="solid", borderwidth=1)
        swatch.pack(side="left", padx=(0, 8))

        def _pick(key=key, swatch=swatch, text=text):
            """Ask a color for ``key`` and redraw the plots with it."""
            _rgb, chosen = colorchooser.askcolor(color=color_vars[key].get(), title=f"Colore: {text}",
                                                 parent=root)
            if chosen:
                color_vars[key].set(chosen)
                swatch.config(bg=chosen)
                rebuild_tabs()

        ttk.Button(row, text="Cambia", command=_pick).pack(side="left", padx=(0, 8))
        ttk.Label(row, text=text).pack(side="left")

    # ---------------- top bar: save the plot shown in the GRAFICI tab
    ttk.Button(top_frame, text="Esporta curve (PDF)", command=export_curves).pack(side="right", padx=5, pady=2)
    ttk.Button(top_frame, text="Salva in PDF", command=save_shown_pdf).pack(side="right", padx=5, pady=2)
    save_status = ttk.Label(top_frame, text="")  # result of the last "Salva in PDF"
    save_status.pack(side="right", padx=5, pady=2)
    ttk.Checkbutton(top_frame, text="Tabella max confidence (calibrazione)", variable=calib_box_var,
                    command=rebuild_tabs).pack(side="left", padx=5, pady=2)
    ttk.Label(top_frame, text="Le altre opzioni sono nella scheda OPZIONI.").pack(side="left", padx=5, pady=2)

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
        help="Recordings to open (folder name in RECORDS/, Sub101 or 101; 'all' with --export-curves); "
             "asked on the terminal if omitted",
    )
    parser.add_argument(
        "--export-curves",
        action="store_true",
        help="Write the curve PDFs of the recordings in RESULTS/<subject>/plots/curves without opening the window",
    )
    args = parser.parse_args()
    if args.export_curves:
        if args.y_range:
            cst.Y_PLOT_RANGE = args.y_range
        export_curves_cli(args.subjects)
    else:
        main(y_range=args.y_range, subject_names=args.subjects)
