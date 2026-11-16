"""GUI application for visualizing computed EEG metrics and band variations across tasks."""

import argparse
import os
import tkinter as tk
from tkinter import ttk

import modules.CONSTANTS as cst
from modules.plotter import DataLoader, MetricPlotter, SubjectVariationsTab
from modules.logging_utils import debug, warning


def main(y_range=None):
    """Launch interactive Tkinter notebook displaying per-task and summary metric plots."""
    if y_range:
        cst.Y_PLOT_RANGE = y_range

    print("--- SELECTED METRICS PLOTTER ---")
    try:
        all_tasks_data, records_base, selected_metrics, metric_labels = DataLoader.load_all()
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    results_base = DataLoader._resolve_results_session_dir(records_base)
    plots_dir = os.path.join(results_base, "TASK_RECORD", "PLOTS", "metrics")
    plotter = MetricPlotter(
        save_dir=plots_dir,
        all_tasks_data=all_tasks_data,
        selected_metrics=selected_metrics,
        metric_labels=metric_labels,
        records_base=records_base,
        results_base=results_base,
    )

    recording_name = os.path.basename(records_base)
    root = tk.Tk()
    root.title(f"EEG Analysis: {recording_name} (Mode: {cst.Y_PLOT_RANGE})")
    root.geometry("1400x900")

    top_frame = tk.Frame(root)
    top_frame.pack(fill="x", padx=10, pady=(10, 0))

    plot_nextmind_single_var = tk.BooleanVar(value=getattr(cst, "PLOT_NEXTMIND_AS_SINGLE_PLOT", False))
    clip_baseline_var = tk.BooleanVar(value=getattr(cst, "BASELINE_PLOT_CLIP", False))
    show_scaled_var = tk.BooleanVar(value=False)

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)

    active_metric_index = [0]
    all_metric_notebooks = []
    is_syncing = [False]

    def _sync_all_tabs(event=None):
        """Synchronize active sub-tab index across all task metric notebooks."""
        if is_syncing[0]:
            return
        is_syncing[0] = True
        try:
            m_idx = active_metric_index[0]
            for mn in all_metric_notebooks:
                try:
                    if len(mn.tabs()) > m_idx and mn.index(mn.select()) != m_idx:
                        mn.select(m_idx)
                except Exception as e:
                    debug(f"could not synchronize the tabs: {e}")
        finally:
            is_syncing[0] = False

    def _on_metric_tab_changed(event):
        """Handle sub-tab change event to synchronize across notebook widgets."""
        if is_syncing[0]:
            return
        nb = event.widget
        try:
            active_metric_index[0] = nb.index(nb.select())
        except Exception as e:
            debug(f"could not read the active tab: {e}")
        _sync_all_tabs()

    notebook.bind("<<NotebookTabChanged>>", _sync_all_tabs)

    def rebuild_tabs():
        """Construct notebook hierarchy and render per-task matplotlib canvases."""
        current_main_tab_idx = 0
        try:
            current_main_tab_idx = notebook.index(notebook.select())
        except Exception as e:
            debug(f"could not read the active main tab: {e}")

        for tab_id in notebook.tabs():
            notebook.forget(tab_id)
        all_metric_notebooks.clear()

        single_nextmind = plot_nextmind_single_var.get()
        plotter.clip_plotted_data = clip_baseline_var.get()
        plotter.show_scaled = show_scaled_var.get()
        cst.BASELINE_PLOT_CLIP = clip_baseline_var.get()
        grouped_tasks = {}
        nextmind_tuples = []

        for task_name, task_data in all_tasks_data.items():
            t_lower = str(task_name).lower()
            if "calibration" in t_lower or "calibrazione" in t_lower:
                if single_nextmind:
                    nextmind_tuples.append((task_name, task_data, "C"))
                else:
                    group = "NEXTMIND CALIBRATION"
                    prefix = "C"
                    if group not in grouped_tasks:
                        grouped_tasks[group] = []
                    grouped_tasks[group].append((task_name, task_data, prefix))
            elif "vise" in t_lower:
                if single_nextmind:
                    nextmind_tuples.append((task_name, task_data, "V"))
                else:
                    group = "VISE CHALLENGE"
                    prefix = "V"
                    if group not in grouped_tasks:
                        grouped_tasks[group] = []
                    grouped_tasks[group].append((task_name, task_data, prefix))
            else:
                group = plotter._task_label(task_name, task_data).upper()
                prefix = ""
                if group not in grouped_tasks:
                    grouped_tasks[group] = []
                grouped_tasks[group].append((task_name, task_data, prefix))

        if single_nextmind and nextmind_tuples:
            grouped_tasks["NEXTMIND"] = nextmind_tuples

        for group_name, trial_tuples in grouped_tasks.items():
            main_tab = tk.Frame(notebook)
            notebook.add(main_tab, text=group_name)

            metric_notebook = ttk.Notebook(main_tab)
            metric_notebook.pack(fill="both", expand=True, padx=5, pady=5)
            metric_notebook.bind("<<NotebookTabChanged>>", _on_metric_tab_changed)
            all_metric_notebooks.append(metric_notebook)

            is_unified_nextmind = (group_name == "NEXTMIND" and single_nextmind)
            is_multi_trial = (len(trial_tuples) > 1 or bool(trial_tuples[0][2])) and not is_unified_nextmind

            for metric in selected_metrics:
                metric_tab = tk.Frame(metric_notebook)
                formatted_metric = metric_labels.get(metric, metric).upper()
                metric_notebook.add(metric_tab, text=formatted_metric)

                if is_unified_nextmind:
                    plotter.plot_unified_nextmind_metric(group_name, trial_tuples, metric, parent_frame=metric_tab)
                elif is_multi_trial:
                    plotter.plot_multi_trial_metric(group_name, trial_tuples, metric, parent_frame=metric_tab)
                else:
                    t_name, t_data, _ = trial_tuples[0]
                    plotter.plot_single_metric(t_name, t_data, metric, parent_frame=metric_tab)

            # PM Metrics tab (Cognitive Stress & Attention)
            pm_tab = tk.Frame(metric_notebook)
            metric_notebook.add(pm_tab, text="PM METRICS")
            if is_unified_nextmind:
                plotter.plot_unified_nextmind_pm(group_name, trial_tuples, parent_frame=pm_tab)
            elif is_multi_trial:
                plotter.plot_multi_trial_pm(group_name, trial_tuples, parent_frame=pm_tab)
            else:
                t_name, t_data, _ = trial_tuples[0]
                plotter.plot_single_pm(t_name, t_data, parent_frame=pm_tab)

            # Inferences tab (MSD & STEW)
            inf_tab = tk.Frame(metric_notebook)
            metric_notebook.add(inf_tab, text="INFERENCES")
            if is_unified_nextmind:
                plotter.plot_unified_nextmind_inferences(group_name, trial_tuples, parent_frame=inf_tab)
            elif is_multi_trial:
                plotter.plot_multi_trial_inferences(group_name, trial_tuples, parent_frame=inf_tab)
            else:
                t_name, t_data, _ = trial_tuples[0]
                plotter.plot_single_inferences(t_name, t_data, parent_frame=inf_tab)

        # Subject variations summary tab
        try:
            var_main_tab = tk.Frame(notebook)
            notebook.add(var_main_tab, text="RIASSUNTO VARIAZIONI")
            SubjectVariationsTab(
                parent_frame=var_main_tab,
                results_base=results_base,
                records_base=records_base,
                selected_metrics=selected_metrics,
                metric_labels=metric_labels,
            )
        except Exception as e:
            warning(f"Could not initialize RIASSUNTO VARIAZIONI tab: {e}")

        try:
            if len(notebook.tabs()) > current_main_tab_idx:
                notebook.select(current_main_tab_idx)
        except Exception as e:
            debug(f"could not restore the selected tab: {e}")
        _sync_all_tabs()

    chk_nextmind = ttk.Checkbutton(
        top_frame,
        text="Compatta NextMind (Calibrazione + Vise) in unico plot",
        variable=plot_nextmind_single_var,
        command=rebuild_tabs,
    )
    chk_nextmind.pack(side="left", padx=5, pady=2)

    chk_clip = ttk.Checkbutton(
        top_frame,
        text="Baseline Clipping",
        variable=clip_baseline_var,
        command=rebuild_tabs,
    )
    chk_clip.pack(side="left", padx=15, pady=2)

    chk_scaled = ttk.Checkbutton(
        top_frame,
        text="Mostra PM/TSC Scaled",
        variable=show_scaled_var,
        command=rebuild_tabs,
    )
    chk_scaled.pack(side="left", padx=15, pady=2)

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
        mode = next(k for k, v in y_modes.items() if v == y_mode_var.get())
        cst.Y_PLOT_RANGE = mode
        root.title(f"EEG Analysis: {recording_name} (Mode: {mode})")
        rebuild_tabs()

    combo_y_mode.bind("<<ComboboxSelected>>", _on_y_mode_changed)
    combo_y_mode.pack(side="left", padx=4, pady=2)

    rebuild_tabs()

    print(f"\nUI generated successfully. Plots saved in: {plots_dir}")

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
    args = parser.parse_args()
    main(y_range=args.y_range)
