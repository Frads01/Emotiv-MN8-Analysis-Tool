import argparse
import os
import tkinter as tk
from tkinter import ttk

import modules.CONSTANTS as cst
from modules.plotter import DataLoader, MetricPlotter


def main(y_range=None):
    """Apre una scheda per ogni task della TASK_RECORD e una summary finale."""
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
    )

    recording_name = os.path.basename(records_base)
    root = tk.Tk()
    root.title(f"EEG Analysis: {recording_name} (Mode: {cst.Y_PLOT_RANGE})")
    root.geometry("1400x900")

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)

    active_metric_index = [0]
    all_metric_notebooks = []
    is_syncing = [False]

    def _sync_all_tabs(event=None):
        if is_syncing[0]:
            return
        is_syncing[0] = True
        try:
            m_idx = active_metric_index[0]
            for mn in all_metric_notebooks:
                try:
                    if len(mn.tabs()) > m_idx and mn.index(mn.select()) != m_idx:
                        mn.select(m_idx)
                except Exception:
                    pass
        finally:
            is_syncing[0] = False

    def _on_metric_tab_changed(event):
        if is_syncing[0]:
            return
        nb = event.widget
        try:
            active_metric_index[0] = nb.index(nb.select())
        except Exception:
            pass
        _sync_all_tabs()

    notebook.bind("<<NotebookTabChanged>>", _sync_all_tabs)

    # Raggruppamento dei task in gruppi principali e trial (C1, C2... / V1, V2...)
    grouped_tasks = {}
    for task_name, task_data in all_tasks_data.items():
        t_lower = str(task_name).lower()
        if "calibration" in t_lower:
            group = "NEXTMIND CALIBRATION"
            prefix = "C"
        elif "vise" in t_lower:
            group = "VISE CHALLENGE"
            prefix = "V"
        else:
            group = plotter._task_label(task_name, task_data).upper()
            prefix = ""

        if group not in grouped_tasks:
            grouped_tasks[group] = []
        grouped_tasks[group].append((task_name, task_data, prefix))

    for group_name, trial_tuples in grouped_tasks.items():
        main_tab = tk.Frame(notebook)
        notebook.add(main_tab, text=group_name)

        metric_notebook = ttk.Notebook(main_tab)
        metric_notebook.pack(fill="both", expand=True, padx=5, pady=5)
        metric_notebook.bind("<<NotebookTabChanged>>", _on_metric_tab_changed)
        all_metric_notebooks.append(metric_notebook)

        is_multi_trial = (len(trial_tuples) > 1 or bool(trial_tuples[0][2]))

        for metric in selected_metrics:
            metric_tab = tk.Frame(metric_notebook)
            formatted_metric = metric_labels.get(metric, metric).upper()
            metric_notebook.add(metric_tab, text=formatted_metric)

            if is_multi_trial:
                plotter.plot_multi_trial_metric(group_name, trial_tuples, metric, parent_frame=metric_tab)
            else:
                t_name, t_data, _ = trial_tuples[0]
                plotter.plot_single_metric(t_name, t_data, metric, parent_frame=metric_tab)


    print(f"\nUI generated successfully. Plots saved in: {plots_dir}")

    def _on_close():
        try:
            root.quit()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()
    try:
        root.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot selected EEG metrics from TASK_RECORD")
    parser.add_argument(
        "--y-range",
        choices=["threshold", "continue", "discrete"],
        default=cst.Y_PLOT_RANGE,
        help="Modalita asse Y comune a bande e rapporti",
    )
    args = parser.parse_args()
    main(y_range=args.y_range)
