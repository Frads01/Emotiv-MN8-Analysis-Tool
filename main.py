from processing import *
from metrics import *
from features import *
import slugify

def load_files():
    root = Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)

    print("Select raw_full EDF file: ", end="")
    raw_path = filedialog.askopenfilename(title="Select EDF", filetypes=[("EDF files", "*.edf")])
    if not raw_path:
        raise ValueError("Raw file is required")
    print(f"{raw_path}")

    print("Select markers CSV file: ", end="")
    markers_path = filedialog.askopenfilename(title="Select Markers", filetypes=[("CSV files", "*.csv")])
    if not markers_path:
        raise ValueError("Markers file is required")
    print(f"{markers_path}")
    return raw_path, markers_path


def main():
    # 1. Caricamento e Preprocessing iniziale
    raw_path, markers_path = load_files()
    task_raw = load_raw(raw_path)
    markers = load_markers(markers_path)
    fname = raw_path.split("/")[-1].split(".")[0]

    # Filtro e setup montaggio (include ora EEG + Performance Metrics)
    cleaned_raw = filter(task_raw)
    infos_list, cleaned_raws_list = split_record(cleaned_raw, markers)

    if len(cleaned_raws_list) <= 2:
        raise ValueError("Segmenti insufficienti. Richiesti: Open Baseline, Closed Baseline, Tasks.")

    # 2. Elaborazione Segmenti (Baselines e Tasks)
    cleaned_epochs_list = [epoch_data(seg) for seg in cleaned_raws_list]

    # Elaborazione delle Baselines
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

    for name, data in [("baseline_open_bp", blo_bp), ("baseline_open_bp_bp_stats", blo_bp_s),
                       ("baseline_open_ratio", blo_ratio), ("baseline_open_ratio_stats", blo_ratio_s)]:
        save_data_to_file(fname, "baseline_open", name, data, "json")
        save_data_to_file(fname, "baseline_open", name, data, "csv")

    for name, data in [("baseline_closed_bp", blc_bp), ("baseline_closed_bp_stats", blc_bp_s),
                       ("baseline_closed_ratio", blc_ratio), ("baseline_closed_ratio_stats", blc_ratio_s)]:
        save_data_to_file(fname, "baseline_closed", name, data, "json")
        save_data_to_file(fname, "baseline_closed", name, data, "csv")

    # 3. Ciclo sui Task
    for idx, (info, epochs) in enumerate(zip(infos_list[2:], cleaned_epochs_list[2:])):
        name_task = f"{slugify.slugify(cst.TASKS[idx + 2])}"
        print(f"\n---- Processing {cst.TASKS[idx + 2]} ----")

        t_bp, t_bp_stats, t_ratio, t_ratio_stats = calculate_task_data(epochs, info)
        t_vars, t_vars_s = calculate_task_variations_from_baseline(blo_bp_s, t_bp, info)
        t_metrics = calculate_metrics(blo_bp_s, t_bp, t_ratio, epochs)

        results_map = {
            f"{name_task}_bp": t_bp,
            f"{name_task}_bp_stats": t_bp_stats,
            f"{name_task}_ratio": t_ratio,
            f"{name_task}_ratio_stats": t_ratio_stats,

            f"{name_task}_variations": t_vars,
            f"{name_task}_variations_stats": t_vars_s,

            # f"{name_task}_cognitive_load": metrics_data[0],
            # f"{name_task}_stress": metrics_data[1],
            # f"{name_task}_attention": metrics_data[2]
        }

        folder = info['label']
        for name, data in results_map.items():
            save_data_to_file(fname, name_task, name, data, "json")
            save_data_to_file(fname, name_task, name, data, "csv")

        print(f"Export completato per: {name_task}")


if __name__ == "__main__":
    main()
