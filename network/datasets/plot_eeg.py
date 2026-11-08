import os
import argparse
import numpy as np
import scipy.io
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
SAM40_DIR = os.path.join(os.path.dirname(__file__), 'SAM40_DS', 'Raw_SAM40_MAT')
STEW_DIR = os.path.join(os.path.dirname(__file__), 'STEW_DS', 'STEW Dataset')

# Channels of interest (T7, T8)
# For SAM40 (MAT files, 0-indexed indices 9 and 24 in the 32xN array, corresponding to 10th and 25th channels)
SAM40_CHANNELS = [9, 24] 
# For STEW (TXT files, 0-indexed columns 4 and 9 in the DataFrame)
STEW_CHANNELS = [4, 9]

FS = 128  # Sampling rate in Hz

def resolve_path(arg, default_name, directory, extension):
    """Intelligently resolves a file path or filename within a directory."""
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
        
    if arg:
        if os.path.exists(arg):
            return arg
        full_path = os.path.join(directory, arg)
        if os.path.exists(full_path):
            return full_path
        # Search for partial match in filename
        matches = [f for f in os.listdir(directory) if arg.lower() in f.lower() and f.endswith(extension)]
        if matches:
            return os.path.join(directory, matches[0])
        print(f"Warning: No match found for '{arg}' in {directory}. Using default '{default_name}'.")

    # Fallback to default
    default_path = os.path.join(directory, default_name)
    if os.path.exists(default_path):
        return default_path

    # Last resort fallback: take the first file with the correct extension
    all_files = [f for f in os.listdir(directory) if f.endswith(extension)]
    if all_files:
        return os.path.join(directory, all_files[0])
        
    raise FileNotFoundError(f"No matching '{extension}' files found in {directory}.")

def load_sam40_single_file(filepath):
    """Loads a single SAM40 MAT file and extracts T7 and T8 channels."""
    mat = scipy.io.loadmat(filepath)
    # Search for the numerical EEG array in the MAT structure
    data = None
    for key, val in mat.items():
        if not key.startswith("_") and isinstance(val, np.ndarray) and val.ndim >= 2:
            data = val
            break
    if data is None:
        raise ValueError(f"No valid array found in {filepath}")
    
    # Ensure shape is (channels, samples)
    if data.shape[0] > data.shape[1]:
        data = data.T
        
    # Extract channels 10 and 25 (T7 and T8)
    eeg_data = data[SAM40_CHANNELS, :]
    return eeg_data

def load_sam40_file(filepath):
    """Loads and concatenates all 3 trials for the corresponding SAM40 subject/task."""
    directory = os.path.dirname(filepath)
    filename = os.path.basename(filepath)
    
    if '_trial' in filename:
        base_prefix = filename.split('_trial')[0]
        trial_files = []
        for t in [1, 2, 3]:
            t_file = os.path.join(directory, f"{base_prefix}_trial{t}.mat")
            if os.path.exists(t_file):
                trial_files.append(t_file)
        
        if len(trial_files) > 0:
            print(f"Combining {len(trial_files)} trials for SAM40 prefix '{base_prefix}':")
            data_list = []
            for f in trial_files:
                print(f"  - Loading: {os.path.basename(f)}")
                data_list.append(load_sam40_single_file(f))
            return np.concatenate(data_list, axis=1)
            
    print(f"Loading single SAM40 file: {filename}")
    return load_sam40_single_file(filepath)

def load_stew_file(filepath):
    """Loads a STEW TXT file and extracts T7 and T8 channels."""
    df = pd.read_csv(filepath, sep=r'\s+', header=None)
    # Extract columns 4 and 9 (T7 and T8)
    eeg_data = df.iloc[:, STEW_CHANNELS].values.T
    return eeg_data

def main():
    """Plot example EEG recordings of the training datasets for a visual comparison."""
    parser = argparse.ArgumentParser(description="Plot EEG signals from SAM40 and STEW datasets.")
    parser.add_argument('--sam40', type=str, help="MAT file or substring (e.g. sub_2) to plot from SAM40")
    parser.add_argument('--stew_hi', type=str, help="TXT file or substring (e.g. sub02_hi) to plot from STEW High MWL")
    parser.add_argument('--stew_lo', type=str, help="TXT file or substring (e.g. sub02_lo) to plot from STEW Low MWL")
    args = parser.parse_args()

    try:
        sam40_file = resolve_path(args.sam40, 'Arithmetic_sub_10_trial1.mat', SAM40_DIR, '.mat')
        stew_hi_file = resolve_path(args.stew_hi, 'sub10_hi.txt', STEW_DIR, '.txt')
        stew_lo_file = resolve_path(args.stew_lo, 'sub10_lo.txt', STEW_DIR, '.txt')
    except Exception as e:
        print(f"Error resolving file paths: {e}")
        return

    print("--- Loading EEG Data ---")
    print(f"SAM40 File: {sam40_file}")
    print(f"STEW Hi File: {stew_hi_file}")
    print(f"STEW Lo File: {stew_lo_file}")
    
    try:
        sam40_data = load_sam40_file(sam40_file)
        stew_hi_data = load_stew_file(stew_hi_file)
        stew_lo_data = load_stew_file(stew_lo_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    # Compute time axes (seconds) individually as signal lengths vary
    t_sam40 = np.arange(sam40_data.shape[1]) / FS
    t_stew_hi = np.arange(stew_hi_data.shape[1]) / FS
    t_stew_lo = np.arange(stew_lo_data.shape[1]) / FS

    # Style configuration for premium aesthetics (sleek dark theme)
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    fig.suptitle('EEG Signal Analysis: SAM40 vs STEW (T7 & T8 Channels - Full Duration)', fontsize=16, color='#E0E0E0', weight='bold')

    # Color palettes
    color_t7 = '#00ADB5'  # vibrant cyan
    color_t8 = '#FF2E63'  # vibrant pink

    # Plot 1: SAM40 (Stress/Arithmetic)
    axes[0].plot(t_sam40, sam40_data[0], label='T7 (CH 10)', color=color_t7, alpha=0.9, linewidth=0.8)
    axes[0].plot(t_sam40, sam40_data[1], label='T8 (CH 25)', color=color_t8, alpha=0.9, linewidth=0.8)
    
    sam40_title = os.path.basename(sam40_file)
    if '_trial' in sam40_title:
        sam40_title = sam40_title.split('_trial')[0] + " (Combined Trials 1-3)"
    axes[0].set_title(f'SAM40 - {sam40_title} ({t_sam40[-1]:.1f}s)', fontsize=12, color='#EEEEEE', weight='semibold')
    axes[0].legend(loc='upper right', framealpha=0.3)
    axes[0].grid(True, linestyle='--', alpha=0.3)
    axes[0].set_ylabel('Amplitude (μV)', color='#E0E0E0')
    axes[0].set_xlabel('Time (seconds)', color='#E0E0E0')

    # Plot 2: STEW - High Mental Workload
    axes[1].plot(t_stew_hi, stew_hi_data[0], label='T7 (Col 4)', color=color_t7, alpha=0.9, linewidth=0.8)
    axes[1].plot(t_stew_hi, stew_hi_data[1], label='T8 (Col 9)', color=color_t8, alpha=0.9, linewidth=0.8)
    axes[1].set_title(f'STEW - {os.path.basename(stew_hi_file)} (High Mental Workload - {t_stew_hi[-1]:.1f}s)', fontsize=12, color='#EEEEEE', weight='semibold')
    axes[1].legend(loc='upper right', framealpha=0.3)
    axes[1].grid(True, linestyle='--', alpha=0.3)
    axes[1].set_ylabel('Amplitude (μV)', color='#E0E0E0')
    axes[1].set_xlabel('Time (seconds)', color='#E0E0E0')

    # Plot 3: STEW - Low Mental Workload
    axes[2].plot(t_stew_lo, stew_lo_data[0], label='T7 (Col 4)', color=color_t7, alpha=0.9, linewidth=0.8)
    axes[2].plot(t_stew_lo, stew_lo_data[1], label='T8 (Col 9)', color=color_t8, alpha=0.9, linewidth=0.8)
    axes[2].set_title(f'STEW - {os.path.basename(stew_lo_file)} (Low Mental Workload - {t_stew_lo[-1]:.1f}s)', fontsize=12, color='#EEEEEE', weight='semibold')
    axes[2].legend(loc='upper right', framealpha=0.3)
    axes[2].grid(True, linestyle='--', alpha=0.3)
    axes[2].set_ylabel('Amplitude (μV)', color='#E0E0E0')
    axes[2].set_xlabel('Time (seconds)', color='#E0E0E0')

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save the output visualization
    output_img = os.path.join(os.path.dirname(__file__), 'eeg_signal_comparison.png')
    plt.savefig(output_img, dpi=300)
    print(f"Comparison plot saved successfully to: {output_img}")
    
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()
