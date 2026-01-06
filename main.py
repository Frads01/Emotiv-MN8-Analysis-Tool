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

    baseline_open_bp_and_ratios = calculate_baseline_bp_and_ratios(
        baseline_open_struct, 
        from_mean=False)
    baseline_closed_bp_and_ratios = calculate_baseline_bp_and_ratios(
        baseline_closed_struct, 
        from_mean=False)

    for info, raw, epochs in zip(infos_list[2:], cleaned_raws_list[2:], cleaned_epochs_list[2:]):
        raw_spect = calculate_welch_spectrum(raw)

        raw_bandpowers, raw_ratios = calculate_raw_bp_and_ratios(raw_spect)
        epochs_bp_and_ratios = calculate_epoch_bp_and_ratios(epochs)

        save_res_to_json(info, raw_bandpowers, raw_ratios, epochs_bp_and_ratios)


if __name__ == "__main__":
    main()
