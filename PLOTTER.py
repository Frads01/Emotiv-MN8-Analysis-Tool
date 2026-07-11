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
        all_tasks_data, records_base, selected_metrics = DataLoader.load_all()
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    results_base = DataLoader._resolve_results_session_dir(records_base)
    plots_dir = os.path.join(results_base, "TASK_RECORD", "PLOTS", "metrics")
    plotter = MetricPlotter(
        save_dir=plots_dir,
        all_tasks_data=all_tasks_data,
        selected_metrics=selected_metrics,
    )

    recording_name = os.path.basename(records_base)
    root = tk.Tk()
    root.title(f"EEG Analysis: {recording_name} (Mode: {cst.Y_PLOT_RANGE})")
    root.geometry("1400x900")

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)

    def tab_label(task_name):
        return plotter._task_label(task_name).upper()

    for task_name, task_data in all_tasks_data.items():
        task_tab = tk.Frame(notebook)
        notebook.add(task_tab, text=tab_label(task_name))
        
        # Sottoschede per ciascuna metrica ed overview
        sub_notebook = ttk.Notebook(task_tab)
        sub_notebook.pack(fill="both", expand=True, padx=5, pady=5)
        
        overview_tab = tk.Frame(sub_notebook)
        sub_notebook.add(overview_tab, text="OVERVIEW")
        plotter.plot_task(task_name, task_data, parent_frame=overview_tab)
        
        for metric in selected_metrics:
            metric_tab = tk.Frame(sub_notebook)
            sub_notebook.add(metric_tab, text=metric.upper())
            plotter.plot_single_metric(task_name, task_data, metric, parent_frame=metric_tab)

    if any(not plotter._is_baseline(name) for name in all_tasks_data):
        summary_tab = tk.Frame(notebook)
        notebook.add(summary_tab, text="SUMMARY")
        
        # Sottoschede per ciascun task ed overview dentro SUMMARY
        summary_notebook = ttk.Notebook(summary_tab)
        summary_notebook.pack(fill="both", expand=True, padx=5, pady=5)
        
        overview_tab = tk.Frame(summary_notebook)
        summary_notebook.add(overview_tab, text="OVERVIEW")
        plotter.plot_summary_dashboard(parent_frame=overview_tab)
        
        baseline_name = next(
            (name for name in all_tasks_data if plotter._is_baseline(name)),
            None,
        )
        baseline_data = all_tasks_data.get(baseline_name) if baseline_name else None
        
        for task_name, task_data in all_tasks_data.items():
            if plotter._is_baseline(task_name):
                continue
            task_summary_tab = tk.Frame(summary_notebook)
            summary_notebook.add(task_summary_tab, text=tab_label(task_name))
            plotter.plot_single_summary_task(
                task_name=task_name,
                task_data=task_data,
                baseline_data=baseline_data,
                baseline_name=baseline_name,
                parent_frame=task_summary_tab,
            )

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
