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

    # Stilizzazione visiva delle targhette delle schede (Notebook Tabs)
    style = ttk.Style()
    style.theme_use("default")
    style.configure(
        "TNotebook.Tab",
        font=("Segoe UI", 11, "bold"),
        padding=[14, 7],
        background="#DCE4EC",
        foreground="#2C3E50",
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", "#2980B9"), ("active", "#3498DB")],
        foreground=[("selected", "white"), ("active", "white")],
    )

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)

    # Stato globale per la persistenza simultanea della metrica e della sequenza dei trial
    active_metric_index = [0]
    active_trial_index = [0]
    all_trial_notebooks = []
    all_metric_notebooks = []
    is_syncing = [False]

    def _sync_all_tabs(event=None):
        if is_syncing[0]:
            return
        is_syncing[0] = True
        try:
            t_idx = active_trial_index[0]
            m_idx = active_metric_index[0]

            # Sincronizza l'indice della sequenza del trial (es. C1->V1, C2->V2, C3->V3)
            for tn in all_trial_notebooks:
                try:
                    if len(tn.tabs()) > t_idx and tn.index(tn.select()) != t_idx:
                        tn.select(t_idx)
                except Exception:
                    pass

            # Sincronizza l'indice della metrica selezionata (es. STRESS su tutti i task)
            for mn in all_metric_notebooks:
                try:
                    if len(mn.tabs()) > m_idx and mn.index(mn.select()) != m_idx:
                        mn.select(m_idx)
                except Exception:
                    pass
        finally:
            is_syncing[0] = False

    def _on_trial_tab_changed(event):
        if is_syncing[0]:
            return
        nb = event.widget
        try:
            active_trial_index[0] = nb.index(nb.select())
        except Exception:
            pass
        _sync_all_tabs()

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

        if len(trial_tuples) > 1 or trial_tuples[0][2]:
            # Gruppo con più trial (es. NEXTMIND CALIBRATION -> C1, C2... oppure VISE CHALLENGE -> V1, V2...)
            trial_notebook = ttk.Notebook(main_tab)
            trial_notebook.pack(fill="both", expand=True, padx=5, pady=5)
            trial_notebook.bind("<<NotebookTabChanged>>", _on_trial_tab_changed)
            all_trial_notebooks.append(trial_notebook)

            for idx, (t_name, t_data, prefix) in enumerate(trial_tuples, start=1):
                sub_label = f"{prefix}{idx}" if prefix else f"T{idx}"
                trial_tab = tk.Frame(trial_notebook)
                trial_notebook.add(trial_tab, text=sub_label)

                # Schede per ciascuna metrica dentro il trial (senza OVERVIEW)
                metric_notebook = ttk.Notebook(trial_tab)
                metric_notebook.pack(fill="both", expand=True, padx=5, pady=5)
                metric_notebook.bind("<<NotebookTabChanged>>", _on_metric_tab_changed)
                all_metric_notebooks.append(metric_notebook)

                for metric in selected_metrics:
                    metric_tab = tk.Frame(metric_notebook)
                    formatted_metric = metric_labels.get(metric, metric).upper()
                    metric_notebook.add(metric_tab, text=formatted_metric)
                    plotter.plot_single_metric(t_name, t_data, metric, parent_frame=metric_tab)
        else:
            # Task singolo (es. BASELINE, ATTENTION GAME)
            t_name, t_data, _ = trial_tuples[0]
            metric_notebook = ttk.Notebook(main_tab)
            metric_notebook.pack(fill="both", expand=True, padx=5, pady=5)
            metric_notebook.bind("<<NotebookTabChanged>>", _on_metric_tab_changed)
            all_metric_notebooks.append(metric_notebook)

            for metric in selected_metrics:
                metric_tab = tk.Frame(metric_notebook)
                formatted_metric = metric_labels.get(metric, metric).upper()
                metric_notebook.add(metric_tab, text=formatted_metric)
                plotter.plot_single_metric(t_name, t_data, metric, parent_frame=metric_tab)

    # Scheda SUMMARY finale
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
