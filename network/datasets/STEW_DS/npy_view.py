"""Development helper: inspect a .npy dataset file and plot its PSD."""

from pathlib import Path

import mne
import numpy as np
import argparse
import os
import sys
from scipy import signal
from matplotlib import pyplot as plt


def inspect_npy(file_path):
    """Print shape, dtype and basic statistics of a .npy file (per channel for 2-D arrays)."""
    # Check that the file exists
    if not os.path.exists(file_path):
        print(f"[ERROR] The file '{file_path}' does not exist.")
        return

    try:
        # Loading
        data = np.load(file_path)

        print("-" * 50)
        print(f"FILE: {file_path}")
        print("-" * 50)

        # 1. Structural metadata
        print(f"Shape:              {data.shape}")
        print(f"Data type:          {data.dtype}")
        print(f"Dimensions:         {data.ndim}")
        print(f"Total elements:     {data.size}")

        print("-" * 30)

        # 2. Basic statistics (useful for EEG signals)
        # Skip this step if the data are empty or not numeric
        if data.size > 0 and np.issubdtype(data.dtype, np.number):
            print(f"Min Value:          {np.min(data):.4f}")
            print(f"Max Value:          {np.max(data):.4f}")
            print(f"Mean Value:         {np.mean(data):.4f}")
            print(f"Std Deviation:      {np.std(data):.4f}")

            # Specific check for the (2, 3200) case
            if data.ndim == 2:
                print(f"\nPer-channel info:")
                for i in range(data.shape[0]):
                    if data.shape[0] == 2 or i in [9, 24]:
                        row = data[i]
                        print(f"  Ch {i}: Min={np.min(row):.2f}, Max={np.max(row):.2f}, Mean={np.mean(row):.2f}, Std={np.std(row):.2f}")
                        print(row)

        print("-" * 30)

        # plot_eeg_psd(data)

    except Exception as e:
        print(f"[ERROR] Could not read the file: {e}")


def plot_eeg_psd(eeg_data):
    """
    Compute and plot the power spectral density of channels 10 and 25 of EEG data.

    Parameters:
    -----------
    eeg_data : numpy.ndarray
        Array of shape (n_channels, n_samples) with the EEG data in µV

    Returns:
    --------
    fig : matplotlib.figure.Figure
        The matplotlib figure
    """
    # Default parameters
    channels = [10, 25]
    fs = 128  # Hz
    freq_max = 64  # Hz

    # Select channels 10 and 25
    eeg_data_selected = eeg_data[channels, :]
    channel_labels = [f'Canale {ch}' for ch in channels]

    n_canali, n_samples = eeg_data_selected.shape

    # PSD of each channel with Welch's method
    frequencies, psd_values = signal.welch(
        eeg_data_selected,
        fs=fs,
        nperseg=2048,
        scaling='density'
    )

    # Create the plot
    fig = plt.figure(figsize=(12, 8))

    # Subplot 1: all the channels together
    plt.subplot(2, 1, 1)
    for i in range(n_canali):
        plt.semilogy(frequencies, psd_values[i], label=channel_labels[i], alpha=0.7, linewidth=2)

    plt.xlabel('Frequenza (Hz)')
    plt.ylabel('PSD (µV²/Hz)')
    plt.title('Power Spectral Density - Canali 10 e 25')
    plt.xlim([0, freq_max])
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)

    # Subplot 2: channel mean with the EEG bands
    plt.subplot(2, 1, 2)
    psd_mean = np.mean(psd_values, axis=0)
    psd_std = np.std(psd_values, axis=0)

    plt.semilogy(frequencies, psd_mean, 'b-', linewidth=2, label='Media')
    plt.fill_between(frequencies, psd_mean - psd_std, psd_mean + psd_std,
                     alpha=0.3, label='±1 SD')

    # Typical EEG bands
    plt.axvspan(0.5, 4, alpha=0.2, color='red', label='Delta (0.5-4 Hz)')
    plt.axvspan(4, 8, alpha=0.2, color='orange', label='Theta (4-8 Hz)')
    plt.axvspan(8, 13, alpha=0.2, color='yellow', label='Alpha (8-13 Hz)')
    plt.axvspan(13, 30, alpha=0.2, color='green', label='Beta (13-30 Hz)')

    plt.xlabel('Frequenza (Hz)')
    plt.ylabel('PSD (µV²/Hz)')
    plt.title('Power Spectral Density - Media dei Canali con Bande EEG')
    plt.xlim([0, freq_max])
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    return fig


if __name__ == "__main__":
    # # Command-line arguments
    # parser = argparse.ArgumentParser(description="Inspect the content of a .npy file")
    # parser.add_argument("path", type=str, help="Path of the .npy file to read")
    #
    # args = parser.parse_args()

    winpath = r"C:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\network\datasets\STEW_DS\STEW_Full\HighMWL\S01.npy"
    # winpath2 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Raw_SAM40_NPY\Stroop_sub_1_trial1.npy"
    # winpath3 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Preprocessed_DAT_NPY_60_128\Relax\S001.npy"
    # winpath4 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Raw_SAM40_NPY\Relax_sub_1_trial1.npy"

    inspect_npy(Path(winpath).as_posix())
    # inspect_npy(Path(winpath2).as_posix())
    # print("\n\n\n\n\n\n\n\n\n\n\n\n\n\n")
    # inspect_npy(Path(winpath3).as_posix())
    # inspect_npy(Path(winpath4).as_posix())