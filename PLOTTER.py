import os
import json
import pandas as pd
from modules.plotter import MetricPlotter, DataLoader
import modules.CONSTANTS as cst


def _detect_metric_label_schema(df):
    cols = set(df.columns)
    return any(c.startswith('ratio.') or c.startswith('band.') for c in cols)

def main(show_levels=None):
    if show_levels is None:
        show_levels = cst.SHOW_DISCRETE_PLOT

    print("--- DATA LOADING ---")

    (df_raw, metrics_map, df_test_res, df_mwl,
     df_str, prob_map_mwl, prob_map_str, task_name, base_dir) = DataLoader.load_all()

    if df_raw is None:
        return
    if not metrics_map:
        print("No metrics loaded. Exiting...")
        return

    # Salva i plot nella cartella results/<registrazione>/PLOTS
    save_base_dir = None
    if base_dir:
        save_base_dir = DataLoader._resolve_results_session_dir(base_dir) or base_dir
        plots_dir = os.path.join(save_base_dir, 'PLOTS')
        print(f"Plots will be saved in: {plots_dir}")
    else:
        plots_dir = 'PLOTS'
        print(f"Using default plots directory: {plots_dir}")

    # Mantiene PLOTS: la pulizia viene fatta solo nella cartella del task corrente.
    os.makedirs(plots_dir, exist_ok=True)

    metric_plotter = MetricPlotter(save_dir=os.path.join(plots_dir, 'metric_plots'), base_dir=base_dir)
    thresholds_path = os.path.join(save_base_dir, 'ANALYSIS_RES', 'global_ratio_thresholds.json') if save_base_dir else None
    if thresholds_path and os.path.isfile(thresholds_path):
        try:
            with open(thresholds_path, 'r', encoding='utf-8') as f:
                thresholds_data = json.load(f)
            metric_plotter.set_global_ratio_thresholds(
                (
                    thresholds_data.get('low_medium'),
                    thresholds_data.get('medium_high'),
                )
            )
            print(f"Global ratio thresholds loaded: {thresholds_path}")
        except Exception as e:
            print(f"[WARNING] Could not load global ratio thresholds: {e}")
    else:
        global_ratio_values = []
        for df_metric in metrics_map.values():
            if df_metric is None or df_metric.empty:
                continue
            for col in df_metric.columns:
                if col.startswith('ratio.') and col.endswith('.avg'):
                    global_ratio_values.append(pd.to_numeric(df_metric[col], errors='coerce'))

        if global_ratio_values:
            metric_plotter.set_global_ratio_thresholds(pd.concat(global_ratio_values, ignore_index=True))
            print("Global ratio thresholds computed from loaded metrics (fallback).")
        else:
            print("[WARNING] No ratio.avg values available to compute fallback thresholds.")

    task_data_dict = {}
    selected_task = (task_name or '').strip().lower()

    # Itera sulle chiavi base (load, stress, att) già caricate da file *_norm.csv
    BASE_METRICS = ('load', 'stress', 'att')

    for key in BASE_METRICS:
        df = metrics_map.get(key)
        if df is None or df.empty:
            print(f"[SKIP] {key.upper()}: nessun dato disponibile")
            continue

        has_new_labels = _detect_metric_label_schema(df)
        if has_new_labels:
            print(f"[INFO] {key.upper()}: schema label nuovo rilevato (ratio./band.).")
        else:
            print(f"[WARN] {key.upper()}: nessuna colonna metrica ratio./band. rilevata.")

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
            task_name=selected_task or task_assigned,
            deepattnet_df=dan_df, prob_map=dan_prob_map,
            test_res=df_test_res,
            show_levels=show_levels,
        )

    if task_data_dict:
        print("Plotting Summary Dashboard...")
        metric_plotter.plot_summary_dashboard(
            task_data_dict, df_raw, test_res=df_test_res, show_levels=show_levels
        )

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot EEG metrics")
    parser.add_argument(
        "--show-levels",
        action=argparse.BooleanOptionalAction,
        default=cst.SHOW_DISCRETE_PLOT,
        help="Plot discrete Low/Medium/High overlays",
    )
    args = parser.parse_args()
    main(show_levels=args.show_levels)
