import os
from modules.plotter import MetricPlotter, DataLoader

def main():
    print("--- DATA LOADING ---")

    (df_raw, metrics_map, df_test_res, df_mwl,
     df_str, prob_map_mwl, prob_map_str, task_name, base_dir) = DataLoader.load_all()

    if df_raw is None:
        return
    if not metrics_map:
        print("No metrics loaded. Exiting...")
        return

    # Determina la directory di salvataggio per i plot
    if base_dir:
        plots_dir = os.path.join(base_dir, 'PLOTS')
        print(f"Plots will be saved in: {plots_dir}")
    else:
        plots_dir = 'PLOTS'
        print(f"Using default plots directory: {plots_dir}")

    metric_plotter = MetricPlotter(save_dir=os.path.join(plots_dir, 'metric_plots'), base_dir=base_dir)
    task_data_dict = {}

    # Itera solo sulle chiavi base (load, stress, att) — esclude _norm e _norm_global
    BASE_METRICS = ('load', 'stress', 'att')

    for key in BASE_METRICS:
        df = metrics_map.get(key)
        if df is None or df.empty:
            print(f"[SKIP] {key.upper()}: nessun dato disponibile")
            continue

        print(f"Plotting {key.upper()}...")

        dan_df, dan_prob_map, task_assigned = None, None, None

        if key == 'load':
            task_assigned = 'arithmetic'
            if df_mwl is not None:
                dan_df, dan_prob_map = df_mwl, prob_map_mwl
        elif key == 'stress':
            task_assigned = 'stroop'
            if df_str is not None:
                dan_df, dan_prob_map = df_str, prob_map_str
        elif key == 'att':
            task_assigned = 'sart'

        if task_assigned:
            task_data_dict[task_assigned] = {
                'algo_df':    df,
                'network_df': dan_df,
                'prob_map':   dan_prob_map,
            }

        metric_plotter.plot_metrics(
            df, df_raw, metric_type=key,
            task_name=task_name,
            deepattnet_df=dan_df, prob_map=dan_prob_map,
            test_res=df_test_res,
        )

    if task_data_dict:
        print("Plotting Summary Dashboard...")
        metric_plotter.plot_summary_dashboard(task_data_dict, df_raw, test_res=df_test_res)

if __name__ == "__main__":
    main()