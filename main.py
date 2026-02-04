from tkinter import Tk, filedialog

import slugify

import plotter
from features import *
from metrics import *
from processing import *

baseplotter = plotter.BasePlotter()
metricplotter = plotter.MetricPlotter()


def load_files():
    root = Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)

    print("Select raw_full EDF file: ", end="")
    raw_path_edf = filedialog.askopenfilename(title="Select Raw EDF", filetypes=[("EDF files", "*.edf")])
    if not raw_path_edf:
        raise ValueError("Raw file is required")
    print(f"{raw_path_edf}")

    print("Select markers CSV file: ", end="")
    markers_path = filedialog.askopenfilename(title="Select Markers CSV", filetypes=[("CSV files", "*.csv")])
    if not markers_path:
        raise ValueError("Markers file is required")
    print(f"{markers_path}")
    return raw_path_edf, markers_path


def main():
    # 1. Loading and Initial Preprocessing
    raw_path_edf, markers_path = load_files()
    task_raw = load_raw(raw_path_edf)
    markers = load_markers(markers_path)

    fname = raw_path_edf.split("/")[-2]
    save_path = "/".join(raw_path_edf.split("/")[:-1])

    # Filter and montage setup (includes EEG + Performance Metrics)
    cleaned_raw = filter(task_raw)
    infos_list, cleaned_raws_list = split_record(cleaned_raw, markers)

    if len(cleaned_raws_list) <= 2:
        raise ValueError("Insufficient segments. Required: Open Baseline, Closed Baseline, Tasks.")

    # 2. Segment Processing (Baselines and Tasks)
    cleaned_epochs_list = [epoch_data(seg) for seg in cleaned_raws_list]

    if cst.ZSCORE_EPOCHS:
        cleaned_epochs_list = [z_score_epochs(eps) for eps in cleaned_epochs_list]

    # Baseline processing
    baseline_open = {
        'info': infos_list[0],
        'epochs': cleaned_epochs_list[0]
    }

    baseline_closed = {
        'info': infos_list[1],
        'epochs': cleaned_epochs_list[1]
    }

    blo_bp, blo_bp_s, blo_ratio, blo_ratio_s = calculate_task_data(baseline_open['epochs'], baseline_open['info'])
    blc_bp, blc_bp_s, blc_ratio, blc_ratio_s = calculate_task_data(baseline_closed['epochs'], baseline_closed['info'])

    # Calculate metrics for baselines (using open eyes baseline as reference for variations, as in tasks)
    blo_vars, blo_vars_s = calculate_task_variations_from_baseline(blo_bp_s, blo_ratio_s, blo_bp, blo_ratio,
                                                                   baseline_open['info'])
    blo_metrics = Metrics().calculate_metrics(blo_vars, blo_ratio, blo_ratio_s)

    blc_vars, blc_vars_s = calculate_task_variations_from_baseline(blc_bp_s, blc_ratio_s, blc_bp, blc_ratio,
                                                                   baseline_closed['info'])
    blc_metrics = Metrics().calculate_metrics(blc_vars, blc_ratio, blc_ratio_s)

    for name, data in [("baseline_open_bp", blo_bp), ("baseline_open_bp_stats", blo_bp_s),
                       ("baseline_open_ratio", blo_ratio), ("baseline_open_ratio_stats", blo_ratio_s),
                       ("baseline_open_variations", blo_vars), ("baseline_open_variations_stats", blo_vars_s),
                       ("1_baseline_open_cognitive_load", blo_metrics["load"]),
                       ("2_baseline_open_stress", blo_metrics["stress"]),
                       ("3_baseline_open_attention", blo_metrics["att"])]:
        save_data_to_file(save_path, "baseline_open", name, data, "json")
        save_data_to_file(save_path, "baseline_open", name, data, "csv")

    for name, data in [("baseline_closed_bp", blc_bp), ("baseline_closed_bp_stats", blc_bp_s),
                       ("baseline_closed_ratio", blc_ratio), ("baseline_closed_ratio_stats", blc_ratio_s),
                       ("baseline_closed_variations", blc_vars), ("baseline_closed_variations_stats", blc_vars_s),
                       ("1_baseline_closed_cognitive_load", blc_metrics["load"]),
                       ("2_baseline_closed_stress", blc_metrics["stress"]),
                       ("3_baseline_closed_attention", blc_metrics["att"])]:
        save_data_to_file(save_path, "baseline_closed", name, data, "json")
        save_data_to_file(save_path, "baseline_closed", name, data, "csv")

    # 3. Task Loop
    for idx, (info, epochs) in enumerate(zip(infos_list[2:], cleaned_epochs_list[2:])):
        name_task = f"{slugify.slugify(info['label'])}"
        print(f"\n---- Processing {info['label']} ----")

        # USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002
        t_bp, t_bp_stats, t_ratio, t_ratio_stats = calculate_task_data(epochs, info)
        t_vars, t_vars_s = calculate_task_variations_from_baseline(blo_bp_s, blo_ratio_s, t_bp, t_ratio, info)
        t_metrics = Metrics().calculate_metrics(t_vars, t_ratio, t_ratio_stats)

        baseplotter.plot_bandpowers(t_bp, f"{name_task} Bandpowers")

        baseplotter.plot_ratios(t_ratio, f"{name_task} Ratios")

        # baseplotter.plot_variations()

        results_map = {
            f"{name_task}_bp": t_bp,
            f"{name_task}_bp_stats": t_bp_stats,
            f"{name_task}_ratio": t_ratio,
            f"{name_task}_ratio_stats": t_ratio_stats,

            f"{name_task}_variations": t_vars,
            f"{name_task}_variations_stats": t_vars_s,

            f"1_{name_task}_cognitive_load": t_metrics["load"],
            f"2_{name_task}_stress": t_metrics["stress"],
            f"3_{name_task}_attention": t_metrics["att"]
        }

        for name, data in results_map.items():
            save_data_to_file(save_path, name_task, name, data, "json")
            save_data_to_file(save_path, name_task, name, data, "csv")

        print(f"Export completed for: {name_task}")


if __name__ == "__main__":
    main()
