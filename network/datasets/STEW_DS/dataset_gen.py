"""Build the STEW (workload) training sets from the official text files.

Run it from inside ``network/datasets/STEW_DS/``: all the paths are relative
to the current folder. It reads ``STEW Dataset/ratings.txt`` and the
``subXX_lo.txt`` / ``subXX_hi.txt`` files and writes one ``SXX.npy`` per
subject and class into ``STEW_Bi_Full``, ``STEW_Tri_Full`` and ``STEW_Full``.
"""

import os
import numpy as np
import pandas as pd
import scipy

# --- Configuration ---
SOURCE_DIR = './STEW Dataset'  # Folder with the original .txt files
FS = 128  # Sampling frequency
DURATION = 150  # Window duration in seconds
N_SAMPLES = FS * DURATION
EXCLUDED_SUBS = []

LABELS = {
    'LowMWL': None,
    'HighMWL': None
}

# Label mapping
LABELS_BI = {
    'Relaxed': range(1, 4),  # 1-3
    'NormalWL': range(4, 7),  # 4-6
    'HighWL': range(7, 10)  # 7-9
}

LABELS_TRI = {
    'Relaxed': range(1, 4),  # 1-3
    'NormalWL': range(4, 6),  # 4-5
    'ModerateWL': range(6, 8),  # 6-7
    'HighWL': range(8, 10)  # 8-9
}


def create_directory_tree():
    """Create the output folder structure."""
    base_dirs = ['STEW_Bi_Full', 'STEW_Tri_Full', 'STEW_Full']

    # Folders for STEW_Bi
    for cat in LABELS_BI.keys():
        os.makedirs(os.path.join(base_dirs[0], cat), exist_ok=True)

    # Folders for STEW_Tri
    for cat in LABELS_TRI.keys():
        os.makedirs(os.path.join(base_dirs[1], cat), exist_ok=True)

    # Folders for STEW_Full
    for cat in LABELS.keys():
        os.makedirs(os.path.join(base_dirs[2], cat), exist_ok=True)


def process_signal(file_path):
    """Read a STEW recording, keep the T7/T8 columns and filter them.

    Filtering: DC removal, 50/60 Hz notch and 2-45 Hz band-pass, the same as
    the MSD dataset and ``network/inference.py``. The whole recording is kept
    (the central windowing and the z-score are disabled).

    Returns:
        numpy.ndarray | None: float32 array ``(2, n_samples)``, or None if the
        file is shorter than ``N_SAMPLES`` or cannot be read.
    """
    try:
        df = pd.read_csv(file_path, sep=r'\s+', header=None)

        raw_signal = df.iloc[:, [4, 9]].values  # Shape: (Total_Samples, 2)

        nyquist = 128 / 2

        # 1. Band-pass filter (2-45 Hz, order-3 Butterworth)
        b_bp, a_bp = scipy.signal.butter(3, [2 / nyquist, 45 / nyquist], btype='band')

        # 2. Notch at 50 Hz and 60 Hz (order-2 Butterworth band-stop)
        b_notch50, a_notch50 = scipy.signal.butter(2, [49 / nyquist, 51 / nyquist], btype='bandstop')
        b_notch60, a_notch60 = scipy.signal.butter(2, [59 / nyquist, 61 / nyquist], btype='bandstop')

        # Remove the DC offset (subtract the mean of each channel)
        for ch in range(raw_signal.shape[1]):
            raw_signal[:, ch] = raw_signal[:, ch] - np.mean(raw_signal[:, ch])

        filtered_signal = np.zeros_like(raw_signal)
        for ch in range(raw_signal.shape[1]):
            # Notch 50 and 60
            temp = scipy.signal.filtfilt(b_notch50, a_notch50, raw_signal[:, ch])
            temp = scipy.signal.filtfilt(b_notch60, a_notch60, temp)
            # Band-pass
            filtered_signal[:, ch] = scipy.signal.filtfilt(b_bp, a_bp, temp)

        #############################
        signal = filtered_signal
        #############################
        # signal = raw_signal

        total_len = signal.shape[0]

        # Check that the recording is long enough
        if total_len < N_SAMPLES:
            print(f"File {file_path} too short ({total_len}). Skipped.")
            return None

        # Central windowing
        start_idx = (total_len - N_SAMPLES) // 2
        end_idx = start_idx + N_SAMPLES
        # window = signal[start_idx:end_idx, :]  # Shape: (N, 2)
        window = signal

        # Transpose to (channels, samples) -> (2, N)
        window = window.T

        # Per-channel z-score standardization
        # mean = np.mean(window, axis=1, keepdims=True)
        # std = np.std(window, axis=1, keepdims=True)

        # Avoid division by zero
        # std[std == 0] = 1e-8

        ###########################################
        # processed_data = (window - mean) / std
        ###########################################
        processed_data = window

        return processed_data.astype(np.float32)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def get_label(rating, labels_dict):
    """Return the label of a rating, or 'Unknown' if no range contains it."""
    for label, rng in labels_dict.items():
        if rating in rng:
            return label
    return "Unknown"


def save_data(data, sub_id, rating, cond_name):
    """Save the data into the folders matching the rating and the condition."""
    filename = f"S{sub_id:02d}.npy"

    # 1. Save STEW_Bi
    for label, rng in LABELS_BI.items():
        if rating in rng:
            out_path = os.path.join('STEW_Bi_Full', label, filename)
            np.save(out_path, data)
            break

    # 2. Save STEW_Tri
    for label, rng in LABELS_TRI.items():
        if rating in rng:
            out_path = os.path.join('STEW_Tri_Full', label, filename)
            np.save(out_path, data)
            break

    # 3. Save STEW_Full (binary classification)
    # subXX_lo -> LowMWL, subXX_hi -> HighMWL
    bin_label = 'LowMWL' if cond_name == 'lo' else 'HighMWL'
    out_path = os.path.join('STEW_Full', bin_label, filename)
    np.save(out_path, data)


def main():
    """Process every subject listed in ratings.txt and write the combinations log."""
    create_directory_tree()

    ratings_path = os.path.join(SOURCE_DIR, 'ratings.txt')
    if not os.path.exists(ratings_path):
        print("ratings.txt not found.")
        return

    # Read the ratings (no header, columns: sub, lo, hi)
    ratings_df = pd.read_csv(ratings_path, header=None, names=['sub', 'lo', 'hi'])

    combinations_log = []

    for _, row in ratings_df.iterrows():
        sub_id = int(row['sub'])

        # Excluded subjects
        if sub_id in EXCLUDED_SUBS:
            continue

        lo_rating = int(row['lo'])
        hi_rating = int(row['hi'])

        combinations_log.append(
            f"Subject {sub_id:02d} | Ratings (lo: {lo_rating}, hi: {hi_rating}) | "
            f"STEW_Bi: ({get_label(lo_rating, LABELS_BI)}, {get_label(hi_rating, LABELS_BI)}) | "
            f"STEW_Tri: ({get_label(lo_rating, LABELS_TRI)}, {get_label(hi_rating, LABELS_TRI)}) | "
            f"STEW_Full: (LowMWL, HighMWL)"
        )

        # Process the 'lo' and 'hi' conditions
        conditions = [
            ('lo', lo_rating),
            ('hi', hi_rating)
        ]

        for cond_name, rating in conditions:
            # Input file name
            file_name = f"sub{sub_id:02d}_{cond_name}.txt"
            file_path = os.path.join(SOURCE_DIR, file_name)

            if os.path.exists(file_path):
                data = process_signal(file_path)

                if data is not None:
                    # Save and classify
                    save_data(data, sub_id, rating, cond_name)
            else:
                print(f"Missing file: {file_name}")

    with open("subject_combinations_log.txt", "w") as f:
        f.write("\n".join(combinations_log) + "\n")


if __name__ == "__main__":
    main()
