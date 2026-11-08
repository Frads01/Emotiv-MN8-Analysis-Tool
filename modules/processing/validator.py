"""Debug check that epoched data still matches the original EDF signal."""

import numpy as np


def verify_signal_integrity(raw_edf_orig, epoch_data, epoch_idx, start_timestamp, info_seg):
    """
    Verifies that an epoch value matches the original EDF signal after DC offset removal.

    :param raw_edf_orig: Original MNE Raw EDF instance
    :param epoch_data: Processed epoch array
    :param epoch_idx: Index of the epoch to check
    :param start_timestamp: Reference start timestamp
    :param info_seg: Segment metadata (``tmin_win`` / ``tmax_win`` of the window
        used for the DC removal)

    Prints the maximum absolute difference between the two signals.
    """
    # 1. Compute time offset in original EDF
    edf_start_time = raw_edf_orig.info['meas_date'].timestamp()
    target_rel_time = start_timestamp - edf_start_time

    # 2. Crop corresponding segment used for DC removal
    raw_check = raw_edf_orig.copy().crop(tmin=info_seg['tmin_win'], tmax=info_seg['tmax_win'])

    # 3. Apply DC removal
    data_check = raw_check.get_data()
    data_clean = data_check - data_check.mean(axis=1, keepdims=True)

    # 4. Compare sample values
    sample_idx = raw_check.time_as_index(target_rel_time - info_seg['tmin_win'])[0]
    val_orig_clean = data_clean[:, sample_idx]
    val_epoch = epoch_data[:, 0]

    print(f"Diff: {np.abs(val_orig_clean - val_epoch).max()}")