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

    for task_name, task_data in all_tasks_data.items():
        task_tab = tk.Frame(notebook)
        notebook.add(task_tab, text=task_name.replace("_", " ").upper())
        plotter.plot_task(task_name, task_data, parent_frame=task_tab)

    if any(not plotter._is_baseline(name) for name in all_tasks_data):
        summary_tab = tk.Frame(notebook)
        notebook.add(summary_tab, text="SUMMARY")
        plotter.plot_summary_dashboard(parent_frame=summary_tab)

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
