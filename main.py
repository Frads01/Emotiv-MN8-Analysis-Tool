from tensorflow.python.distribute.multi_worker_util import task_count

from processing import *
from bp_indexes_and_metrics import *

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
    raw_path, markers_path = load_files()
    task_raw = load_raw(raw_path)
    markers = load_markers(markers_path)

    fname = raw_path.split("/")[-1].split(".")[0]
    
    cleaned_raw = filter(task_raw)

    infos_list, cleaned_raws_list = split_record(cleaned_raw, markers)
    if len(cleaned_raws_list) <= 2:
        raise ValueError("Not enough segments. Required format: "
                         "OPEN-EYES Baseline, CLOSED-EYES Baseline, ..Tasks")

    cleaned_epochs_list = []

    for task_raw in cleaned_raws_list:
        task_epochs = epoch_data(task_raw)
        cleaned_epochs_list.append(task_epochs)

    baseline_open_data = {
        'info': infos_list[0],
        'raw': cleaned_raws_list[0],
        'epochs': cleaned_epochs_list[0]
    }

    baseline_closed_data = {
        'info': infos_list[1],
        'raw': cleaned_raws_list[1],
        'epochs': cleaned_epochs_list[1]
    }

    print(f"\n---- Computing {cst.STEP[baseline_open_data['info']['marker_id']]} bandpowers and ratios... ----")
    bl_open_bp_ratios, bl_open_stats = calculate_baseline_bp_and_ratios(baseline_open_data)

    save_to_json(fname, baseline_open_data['info'],
                 epoch_bp_and_ratios=bl_open_bp_ratios,
                 bp_stats=bl_open_stats['bandpower'],
                 ratio_stats=bl_open_stats['ratio'])

    save_to_csv(fname, baseline_open_data['info'],
                 epoch_bp_and_ratios=bl_open_bp_ratios,
                 bp_stats=bl_open_stats['bandpower'],
                 ratio_stats=bl_open_stats['ratio'])

    print(f"\n---- Computing {cst.STEP[baseline_closed_data['info']['marker_id']]} bandpowers and ratios... ----")
    bl_closed_bp_ratios, bl_closed_stats = calculate_baseline_bp_and_ratios(baseline_closed_data)

    save_to_json(fname, baseline_closed_data['info'],
                 epoch_bp_and_ratios=bl_closed_bp_ratios,
                 bp_stats=bl_closed_stats['bandpower'],
                 ratio_stats=bl_closed_stats['ratio'])

    save_to_csv(fname, baseline_closed_data['info'],
                 epoch_bp_and_ratios=bl_closed_bp_ratios,
                 bp_stats=bl_closed_stats['bandpower'],
                 ratio_stats=bl_closed_stats['ratio'])

    for task_info, task_raw, task_epochs in zip(infos_list[2:], cleaned_raws_list[2:], cleaned_epochs_list[2:]):
        print(f"\n---- Processing {cst.STEP[task_info['marker_id']]} ----")
        print(f"Computing epoch bandpowers and ratios...")
        task_bp_and_ratios, task_stats = calculate_epoch_bp_and_ratios(task_epochs, task_info)

        print(f"Computing metrics...")
        metrics_data = calculate_metrics(bl_open_stats, task_bp_and_ratios, task_epochs)

        save_to_json(fname, task_info,
                     epoch_bp_and_ratios=task_bp_and_ratios,
                     bp_stats=task_stats['bandpower'],
                     ratio_stats=task_stats['ratio'],
                     cognitive_load_data=metrics_data[0],
                     stress_data=metrics_data[1],
                     attention_data=metrics_data[2])

        save_to_csv(fname, task_info,
                    epoch_bp_and_ratios=task_bp_and_ratios,
                    bp_stats=task_stats['bandpower'],
                    ratio_stats=task_stats['ratio'],
                    cognitive_load_data=metrics_data[0],
                    stress_data=metrics_data[1],
                    attention_data=metrics_data[2])


if __name__ == "__main__":
    main()
