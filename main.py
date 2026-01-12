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
    raw = load_raw(raw_path)
    markers = load_markers(markers_path)
    
    cleaned_raw = process(raw)

    infos_list, cleaned_raws_list = split_record(cleaned_raw, markers)
    if len(cleaned_raws_list) <= 2:
        raise ValueError("Not enough segments. Required format: "
                         "OPEN-EYES Baseline, CLOSED-EYES Baseline, ..Tasks")

    cleaned_epochs_list = []

    for raw in cleaned_raws_list:
        epochs = epoch_data(raw)
        cleaned_epochs_list.append(epochs)

    baseline_open_struct = {
        'info': infos_list[0],
        'raw': cleaned_raws_list[0],
        'epochs': cleaned_epochs_list[0]
    }

    baseline_closed_struct = {
        'info': infos_list[1],
        'raw': cleaned_raws_list[1],
        'epochs': cleaned_epochs_list[1]
    }

    print(f"\n---- Computing open-eyes baseline (id: {baseline_open_struct['info']['marker_id']}) bandpowers and ratios... ----")
    bl_open_bp_ratios, bl_open_stats = calculate_baseline_bp_and_ratios(baseline_open_struct)

    save_to_json(baseline_open_struct['info'],
                 epoch_bp_and_ratios=bl_open_bp_ratios,
                 bp_stats=bl_open_stats['bandpower'],
                 ratio_stats=bl_open_stats['ratio'])

    save_to_csv(baseline_open_struct['info'],
                 epoch_bp_and_ratios=bl_open_bp_ratios,
                 bp_stats=bl_open_stats['bandpower'],
                 ratio_stats=bl_open_stats['ratio'])

    print(f"\n---- Computing closed-eyes baseline (id: {baseline_closed_struct['info']['marker_id']}) bandpowers and ratios... ----")
    bl_closed_bp_ratios, bl_closed_stats = calculate_baseline_bp_and_ratios(baseline_closed_struct)

    save_to_json(baseline_closed_struct['info'],
                 epoch_bp_and_ratios=bl_closed_bp_ratios,
                 bp_stats=bl_closed_stats['bandpower'],
                 ratio_stats=bl_closed_stats['ratio'])

    save_to_csv(baseline_closed_struct['info'],
                 epoch_bp_and_ratios=bl_closed_bp_ratios,
                 bp_stats=bl_closed_stats['bandpower'],
                 ratio_stats=bl_closed_stats['ratio'])

    for info, raw, epochs in zip(infos_list[2:], cleaned_raws_list[2:], cleaned_epochs_list[2:]):
        print(f"\n---- Processing segment (id: {info['marker_id']}) ----")
        print(f"Computing epoch bandpowers and ratios...")
        epochs_bp_and_ratios, epochs_stats = calculate_epoch_bp_and_ratios(epochs, info)

        print(f"Computing metrics...")
        metrics_data = calculate_metrics(bl_open_stats, epochs_bp_and_ratios)

        save_to_json(info,
                     epoch_bp_and_ratios=epochs_bp_and_ratios,
                     bp_stats=epochs_stats['bandpower'],
                     ratio_stats=epochs_stats['ratio'],
                     cognitive_load_data=metrics_data[0],
                     stress_data=metrics_data[1],
                     attention_data=metrics_data[2])

        save_to_csv(info,
                    epoch_bp_and_ratios=epochs_bp_and_ratios,
                    bp_stats=epochs_stats['bandpower'],
                    ratio_stats=epochs_stats['ratio'],
                    cognitive_load_data=metrics_data[0],
                    stress_data=metrics_data[1],
                    attention_data=metrics_data[2])


if __name__ == "__main__":
    main()
