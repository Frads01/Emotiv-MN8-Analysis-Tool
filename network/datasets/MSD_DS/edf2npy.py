"""Convert the official MSD (mental stress) EDF recordings into the NPY training set."""

from pathlib import Path
import re
import shutil

import mne
import pyedflib
import numpy as np
from scipy import signal

# If True, files longer than 5 minutes are cropped to 38400 samples (centered)
CLIP_DATA = False



def edf_to_npy_pyedflib(edf_file_path):
    """Read an MSD EDF file and return its T7/T8 data in microvolts.

    Returns:
        tuple: ``(data, ch_names, sfreq)`` with ``data`` of shape ``(2, n_samples)``.
    """
    raw = mne.io.read_raw_edf(edf_file_path, preload=True, verbose=False)
    raw.pick(['T7', 'T8'])
    data = raw.get_data() * 1e6
    ch_names = raw.ch_names
    sfreq = raw.info['sfreq']
    return data, ch_names, sfreq


def process(raw_data):
    """Filter each channel: DC removal, 50/60 Hz notch and 2-45 Hz band-pass (128 Hz data).

    Same preprocessing as the STEW dataset and as ``network/inference.py``.
    """
    NOTCH_FREQ = [50, 60]  # Hz
    BP_FREQ = [2, 45]  # Hz
    ORIGINAL_FS = 128  # Hz

    nyquist = ORIGINAL_FS / 2
    low_50 = (NOTCH_FREQ[0] - 1) / nyquist
    high_50 = (NOTCH_FREQ[0] + 1) / nyquist
    b_notch_50, a_notch_50 = signal.butter(2, [low_50, high_50], btype='bandstop')

    low_60 = (NOTCH_FREQ[1] - 1) / nyquist
    high_60 = (NOTCH_FREQ[1] + 1) / nyquist
    b_notch_60, a_notch_60 = signal.butter(2, [low_60, high_60], btype='bandstop')

    low_bp = BP_FREQ[0] / nyquist
    high_bp = BP_FREQ[1] / nyquist
    b_bp, a_bp = signal.butter(3, [low_bp, high_bp], btype='band')

    filtered_data = np.zeros_like(raw_data)

    for ch in range(raw_data.shape[0]):
        # Remove the DC offset (subtract the mean)
        ch_data = raw_data[ch, :] - np.mean(raw_data[ch, :])
        # Notch at 50 and 60 Hz
        temp = signal.filtfilt(b_notch_50, a_notch_50, ch_data)
        temp = signal.filtfilt(b_notch_60, a_notch_60, temp)
        # Bandpass Filter (2-45 Hz)
        filtered_data[ch, :] = signal.filtfilt(b_bp, a_bp, temp)

    return filtered_data


def main():
    """Convert every EDF file of ``EDF/<category>/`` into ``NPY/<category>/SXX.npy``.

    The ``NPY`` folder is deleted and rebuilt at every run. A conversion log
    (``conversion.log``) and a dataset description (``dataset_info.md``) are
    written next to the script.
    """
    base_dir = Path(__file__).parent
    output_base_dir = base_dir / "NPY"

    if output_base_dir.exists():
        shutil.rmtree(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        "Complex Mathematical Problem solving (CMPS)",
        "Participants Listening to Relaxing Music",
        "Stroop Colour Word Test(SCWT)",
        "Horrer Video Stimulation",
        "Trier Mental Challenge Test (TMCT)"
    ]

    category_counts = {cat: 0 for cat in categories}
    total_converted = 0

    all_files = []
    for category in categories:
        src_dir = base_dir / "EDF" / category
        edf_files = list(src_dir.glob("**/*.edf"))
        for edf_file in edf_files:
            all_files.append((category, edf_file))

    log_entries = []

    # Process, crop (if CLIP_DATA), save and log
    for category, edf_file in all_files:
        dst_dir = output_base_dir / category
        dst_dir.mkdir(parents=True, exist_ok=True)

        match = re.search(r'\((\d+)\)', edf_file.name)
        if match:
            num = int(match.group(1))
            new_filename = f"S{num:02d}.npy"
        else:
            new_filename = edf_file.with_suffix(".npy").name

        npy_file = dst_dir / new_filename

        try:
            data, ch_names, sfreq = edf_to_npy_pyedflib(edf_file)
            processed_data = process(data)

            L = processed_data.shape[1]
            MAX_LEN = 38400

            # Apply 5-minute cap (38400 samples)
            if CLIP_DATA and L > MAX_LEN:
                cap_start = (L - MAX_LEN) // 2
                cap_end = cap_start + MAX_LEN
                final_data = processed_data[:, cap_start:cap_end]
                length_info = (
                    f"  Original Length: {L} samples, capped to 5 mins ({MAX_LEN} samples, start={cap_start}, end={cap_end})\n"
                    f"  Final Length: {MAX_LEN} samples\n"
                )
            else:
                final_data = processed_data
                length_info = f"  Original Length: {L} samples\n  Final Length: {final_data.shape[1]} samples\n"

            np.save(npy_file, final_data)

            # Increment count of successfully converted files
            category_counts[category] += 1
            total_converted += 1

            log_entry = (
                f"Category: {category}\n"
                f"Converted: {edf_file.name} -> {npy_file.relative_to(output_base_dir)}\n"
                f"{length_info}"
                f"  Channels: {ch_names}\n"
                f"  Sampling Freq: {sfreq} Hz\n"
                f"  Shape: {final_data.shape}\n"
                f"  Min:   {final_data.min():.6f}\n"
                f"  Max:   {final_data.max():.6f}\n"
                f"  Mean:  {final_data.mean():.6f}\n"
                f"  Data Preview (first 5 samples of each channel):\n"
                f"    {final_data[:, :5]}\n"
                f"{'-'*50}\n"
            )
            log_entries.append(log_entry)
        except Exception as e:
            log_entries.append(f"Error processing {edf_file.name}: {e}\n{'-'*50}\n")

    log_file_path = base_dir / "conversion.log"
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.writelines(log_entries)

    # Generate dataset_info.md dynamically
    info_file_path = base_dir / "dataset_info.md"

    cropping_section = ""
    if CLIP_DATA:
        cropping_section = (
            "### 2. Temporal Alignment & Cropping\n"
            "- **Cropping Method**: Center-aligned cap to 5 minutes (38400 samples at 128 Hz).\n"
            "- Recordings longer than 38400 samples are cropped centered (`center ± 19200`).\n"
        )
    else:
        cropping_section = (
            "### 2. Temporal Alignment & Cropping\n"
            "- **Cropping Method**: None (CLIP_DATA = False). Recordings retain their original varying lengths.\n"
        )

    info_content = f"""# Dataset Description

## Overview
- **Name**: An EEG Recordings Dataset for Mental Stress Detection
- **Original format**: EDF (European Data Format)
- **Output format**: NPY (NumPy arrays)
- **CLIP_DATA Setting**: {CLIP_DATA}

## Dataset Structure (NPY)
All files are saved in the `NPY` directory next to the script, structured into three original categories:
```
NPY/
├── Complex Mathematical Problem solving (CMPS)/
│   ├── S01.npy
│   ├── S02.npy
│   └── ...
├── Participants Listening to Relaxing Music/
│   ├── S01.npy
│   ├── S02.npy
│   └── ...
└── Stroop Colour Word Test(SCWT)/
    ├── S01.npy
    ├── S02.npy
    └── ...
```

### Subject Counts (This Run):
- **Complex Mathematical Problem solving (CMPS)**: {category_counts['Complex Mathematical Problem solving (CMPS)']} subjects
- **Participants Listening to Relaxing Music**: {category_counts['Participants Listening to Relaxing Music']} subjects
- **Stroop Colour Word Test(SCWT)**: {category_counts['Stroop Colour Word Test(SCWT)']} subjects
- **Total converted subjects/files**: {total_converted}

---

## Preprocessing Settings

### 1. Scaling & Channels
- **EEG Channels Extracted**: `['T7', 'T8']` (2 channels)
- **Sampling Frequency**: `128.0 Hz`
- **Unit Conversion**: Converted from Volt to microVolt ($\\mu$V) by multiplying all raw values by $10^6$.

{cropping_section}
### 3. Signal Filtering (Aligned with STEW_DS and SAM40_DS)
1. **DC Offset Removal**: Symmetrical subtraction of the mean value channel-wise:
   $$x_{{ch}}(t) = x_{{ch}}(t) - \\mu_{{ch}}$$
2. **Notch 50 Hz Filter**: 2nd order Butterworth bandstop filter `[49 / nyquist, 51 / nyquist]`.
3. **Notch 60 Hz Filter**: 2nd order Butterworth bandstop filter `[59 / nyquist, 61 / nyquist]`.
4. **Bandpass Filter**: 3rd order Butterworth bandpass filter `[2 / nyquist, 45 / nyquist]`.
"""
    with open(info_file_path, "w", encoding="utf-8") as f:
        f.write(info_content)


if __name__ == "__main__":
    main()