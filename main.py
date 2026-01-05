from processing import *
from bp_indexes_and_metrics import *


def main():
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

    raw_full = load_raw(raw_path)
    markers = load_markers(markers_path)

    infos, raw_segments = split_record(raw_full, markers)
    if len(raw_segments) <= 2:
        raise ValueError("Not enough segments. Required format: "
                         "OPEN-EYES Baseline, CLOSED-EYES Baseline, ..Tasks")

    cleaned_epochs_list, cleaned_raws_list = process(raw_segments)

    baseline_open_struct = {
        'info': infos[0],
        'epochs': cleaned_epochs_list[0],
        'raw': cleaned_raws_list[0]
    }

    baseline_closed_struct = {
        'info': infos[1],
        'epochs': cleaned_epochs_list[1],
        'raw': cleaned_raws_list[1]
    }

    baseline_open_bp_and_ratios = calculate_baseline_bp_and_ratios(baseline_open_struct, from_mean=False)
    baseline_closed_bp_and_ratios = calculate_baseline_bp_and_ratios(baseline_closed_struct, from_mean=False)

    for info, epochs, raw_seg in zip(infos[2:], cleaned_epochs_list[2:], cleaned_raws_list[2:]):
        raw_spect = calculate_welch_spectrum(raw_seg)

        raw_bandpowers, raw_ratios = calculate_raw_bp_and_ratios(raw_spect)
        epochs_bp_and_ratios = calculate_epoch_bp_and_ratios(epochs)

        seg_id = info.get('marker_id', 'segment')
        save_res_to_json(seg_id, info, raw_bandpowers, raw_ratios, epochs_bp_and_ratios)


if __name__ == "__main__":
    main()
