import os
import tkinter as tk
from tkinter import ttk
import modules.CONSTANTS as cst
from modules.plotter import MetricPlotter, DataLoader

def main(y_range=None, show_levels=None):
    if y_range:
        cst.Y_PLOT_RANGE = y_range
    if show_levels is None:
        show_levels = (cst.Y_PLOT_RANGE == "discrete")

    print(f"--- EEG METRICS PLOTTER (Mode: {cst.Y_PLOT_RANGE}) ---")

    try:
        # Caricamento dati per TUTTI i task
        all_tasks_data, base_dir = DataLoader.load_all()
    except ValueError as e:
        print(f"Error: {e}")
        return

    # Inizializzazione UI Principale
    recording_name = os.path.basename(base_dir)
    root = tk.Tk()
    root.title(f"EEG Analysis: {recording_name} (Mode: {cst.Y_PLOT_RANGE})")
    root.geometry("1400x900")

    # Notebook Principale (Livello Task)
    main_notebook = ttk.Notebook(root)
    main_notebook.pack(fill='both', expand=True, padx=10, pady=10)

    # Risoluzione cartella PLOTS in RESULTS
    results_base = DataLoader._resolve_results_session_dir(base_dir)
    plots_dir = os.path.join(results_base, 'PLOTS')
    os.makedirs(plots_dir, exist_ok=True)

    # Inizializzazione Plotter
    metric_plotter = MetricPlotter(save_dir=os.path.join(plots_dir, 'metric_plots'), base_dir=base_dir, all_tasks_data=all_tasks_data)

    # Ordine preferito per i task
    task_order = ['arithmetic', 'stroop', 'sart']
    
    for task_name in task_order:
        if task_name not in all_tasks_data:
            continue
            
        task_info = all_tasks_data[task_name]
        metrics_map = task_info['metrics_map']
        df_test_res = task_info['df_test_res']
        df_net_mwl = task_info['df_net_mwl']
        df_net_str = task_info['df_net_str']

        # Creazione Scheda Task
        task_tab = tk.Frame(main_notebook)
        main_notebook.add(task_tab, text=task_name.upper())

        # Notebook Interno (Livello Metriche)
        metrics_notebook = ttk.Notebook(task_tab)
        metrics_notebook.pack(fill='both', expand=True, padx=5, pady=5)

        task_data_dict = {}

        # Sottoschede per singole metriche
        # Mappatura display name -> metric_key
        metric_types = [
            ("Cognitive Load", 'load'),
            ("Attention", 'att'),
            ("Stress", 'stress')
        ]

        for display_name, m_key in metric_types:
            df_metric = metrics_map.get(m_key)
            if df_metric is None:
                continue

            # Registrazione dati per il summary
            net_df = df_net_mwl if m_key == 'load' else (df_net_str if m_key == 'stress' else None)
            task_data_dict[m_key] = {
                'algo_df': df_metric,
                'net_df':  net_df
            }

            # Creazione Sottoscheda Metrica
            sub_tab = tk.Frame(metrics_notebook)
            metrics_notebook.add(sub_tab, text=display_name)

            # Esecuzione Plot della metrica corrente nel frame della tab
            metric_plotter.plot_metrics(
                df_metric, 
                metric_type=m_key,
                net_df=net_df,
                test_res=df_test_res,
                task_name=task_name,
                y_range=y_range,
                parent_frame=sub_tab
            )

        # Sottoscheda Summary
        if task_data_dict and getattr(cst, "PLOT_VALIDATION", True):
            summary_tab = tk.Frame(metrics_notebook)
            metrics_notebook.add(summary_tab, text="SUMMARY")
            
            metric_plotter.plot_summary_dashboard(
                task_data_dict, 
                task_name=task_name,
                test_res=df_test_res,
                y_range=y_range,
                parent_frame=summary_tab
            )

    print("\nUI and plots generated successfully.")
    def _on_close():
        """Handler chiusura finestra: evita di sollevare SystemExit dentro il
        contesto Tcl/Tk (causa l'errore visto). Pianifica la terminazione del
        mainloop in modo sicuro usando after(0, ...)."""
        try:
            # Pianifica la terminazione del mainloop in idle per evitare errori
            try:
                root.after(0, lambda: root.quit())
            except Exception:
                # Fallback: prova a distruggere direttamente
                try:
                    root.destroy()
                except Exception:
                    pass
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()
    # Assicura che la root venga distrutta dopo l'uscita dal mainloop
    try:
        root.destroy()
    except Exception:
        pass

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot EEG metrics")
    parser.add_argument(
        "--y-range",
        choices=["threshold", "01", "discrete"],
        default=cst.Y_PLOT_RANGE,
        help="Modalità rappresentazione asse Y: threshold, 01, discrete",
    )
    parser.add_argument(
        "--show-levels",
        action="store_true",
        help="Mostra overlay livelli discreti",
    )
    args = parser.parse_args()
    main(y_range=args.y_range, show_levels=args.show_levels)
    import sys
    sys.exit(0)
