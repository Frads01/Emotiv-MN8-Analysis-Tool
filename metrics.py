import numpy as np
import json
from preprocessing import load_file, setup_montage, preprocess
from constants import STROOP_PATH, BLOPEN_PATH, BLCLOSED_PATH, BANDS

"""
What are the spectral EEG ratio indexes for mental assessment and how are they defined?
How are they used in relation to the specific field of application, i.e., in relation to the subject’s activity?
Is the spatial density of the EEG system used crucial for their computation?
Are some electrodes more appropriate for their computation?
"""

def calculate_raw_bp(raw):
    spectrum = raw.compute_psd(method='welch', verbose=False)
    psds, freqs = spectrum.get_data(return_freqs=True)
    return psds, freqs


def calculate_epoch_bp(epochs):
    spectrum = epochs.compute_psd(method='multitaper', verbose=False)
    psds, freqs = spectrum.get_data(return_freqs=True)
    return psds, freqs


def calculate_epoch_ratios(epoch_bp, epoch_freqs):
    # @TODO: implement ratio indexes
    pass


# region JSON Export
def save_epoch_bp_to_json(powers, freqs, channels, output_path='epoch_bp.json'):
    # Formatting for JSON
    data = {}

    # @TODO: aggiungere timestamps di freqs
    for band_name, (fmin, fmax) in BANDS.items():
        freq_idxs = np.where((freqs >= fmin) & (freqs <= fmax))[0]

        band_power = powers[:, :, freq_idxs].mean(axis=-1)

        for epoch_idx in range(band_power.shape[0]):
            epoch_key = str(epoch_idx)
            if epoch_key not in data:
                data[epoch_key] = {}

            for ch_idx, ch_name in enumerate(channels):
                if ch_name not in data[epoch_key]:
                    data[epoch_key][ch_name] = {}

                power_val = band_power[epoch_idx, ch_idx]
                data[epoch_key][ch_name][band_name] = float(power_val) #V^2/Hz

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Salvato: {output_path}")


def save_raw_bp_to_json(powers, freqs, channels, output_path='raw_bp.json'):
    # Formatting for JSON
    data = {}

    for band_name, (fmin, fmax) in BANDS.items():
        freq_idxs = np.where((freqs >= fmin) & (freqs <= fmax))[0]

        band_power = powers[:, freq_idxs].mean(axis=-1)

        for ch_idx, ch_name in enumerate(channels):
            if ch_name not in data:
                data[ch_name] = {}

            power_val = band_power[ch_idx]
            data[ch_name][band_name] = float(power_val)

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Salvato: {output_path}")
# endregion


# region Main Function
def main():
    raw_dirty = load_file(STROOP_PATH)
    raw_dirty = setup_montage(raw_dirty)
    epochs, raw_cleaned = preprocess(raw_dirty)

    raw_bp, raw_freqs = calculate_raw_bp(raw_cleaned)
    epoch_bp, epoch_freqs = calculate_epoch_bp(epochs)

    epoch_ratios = calculate_epoch_ratios(epoch_bp, epoch_freqs)

    save_raw_bp_to_json(
        powers=raw_bp,
        freqs=raw_freqs,
        channels=epochs.ch_names,
    )

    save_epoch_bp_to_json(
        powers=epoch_bp,
        freqs=epoch_freqs,
        channels=epochs.ch_names
    )


if __name__ == "__main__":
    main()
# endregion