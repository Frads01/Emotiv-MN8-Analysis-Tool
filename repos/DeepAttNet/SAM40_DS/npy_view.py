from pathlib import Path

import mne
import numpy as np
import argparse
import os
import sys
from scipy import signal
from matplotlib import pyplot as plt


def inspect_npy(file_path):
    # Verifica esistenza file
    if not os.path.exists(file_path):
        print(f"[ERRORE] Il file '{file_path}' non esiste.")
        return

    try:
        # Caricamento
        data = np.load(file_path)

        print("-" * 50)
        print(f"FILE: {os.path.basename(file_path)}")
        print("-" * 50)

        # 1. Metadati Strutturali
        print(f"Shape (Dimensioni): {data.shape}")
        print(f"Data Type (Tipo):   {data.dtype}")
        print(f"N. Dimensioni:      {data.ndim}")
        print(f"Totale Elementi:    {data.size}")

        print("-" * 30)

        # 2. Statistiche di base (Utile per segnali EEG)
        # Se i dati sono vuoti o non numerici, salta questo step
        if data.size > 0 and np.issubdtype(data.dtype, np.number):
            print(f"Min Value:          {np.min(data):.4f}")
            print(f"Max Value:          {np.max(data):.4f}")
            print(f"Mean Value:         {np.mean(data):.4f}")
            print(f"Std Deviation:      {np.std(data):.4f}")

            # Controllo specifici per il tuo caso (2, 3200)
            if data.ndim == 2:
                print(f"\nInfo per Canale:")
                for i in range(data.shape[0]):
                    if data.shape[0] == 2 or i in [9, 24]:
                        row = data[i]
                        print(f"  Ch {i}: Min={np.min(row):.2f}, Max={np.max(row):.2f}, Mean={np.mean(row):.2f}, Std={np.std(row):.2f}")
                        print(row)

        print("-" * 30)

        # plot_eeg_psd(data)

    except Exception as e:
        print(f"[ERRORE] Impossibile leggere il file: {e}")


def plot_eeg_psd(eeg_data):
    """
    Calcola e plotta il Power Spectral Density dei canali 10 e 25 di dati EEG.

    Parameters:
    -----------
    eeg_data : numpy.ndarray
        Array con shape (n_canali, n_samples) contenente i dati EEG in µV

    Returns:
    --------
    fig : matplotlib.figure.Figure
        Oggetto figura matplotlib
    """
    # Parametri predefiniti
    channels = [10, 25]
    fs = 128  # Hz
    freq_max = 64  # Hz

    # Seleziona i canali 10 e 25
    eeg_data_selected = eeg_data[channels, :]
    channel_labels = [f'Canale {ch}' for ch in channels]

    n_canali, n_samples = eeg_data_selected.shape

    # Calcola il PSD per ogni canale usando il metodo di Welch
    frequencies, psd_values = signal.welch(
        eeg_data_selected,
        fs=fs,
        nperseg=2048,
        scaling='density'
    )

    # Crea il grafico
    fig = plt.figure(figsize=(12, 8))

    # Subplot 1: Tutti i canali insieme
    plt.subplot(2, 1, 1)
    for i in range(n_canali):
        plt.semilogy(frequencies, psd_values[i], label=channel_labels[i], alpha=0.7, linewidth=2)

    plt.xlabel('Frequenza (Hz)')
    plt.ylabel('PSD (µV²/Hz)')
    plt.title('Power Spectral Density - Canali 10 e 25')
    plt.xlim([0, freq_max])
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)

    # Subplot 2: Media dei canali con bande EEG
    plt.subplot(2, 1, 2)
    psd_mean = np.mean(psd_values, axis=0)
    psd_std = np.std(psd_values, axis=0)

    plt.semilogy(frequencies, psd_mean, 'b-', linewidth=2, label='Media')
    plt.fill_between(frequencies, psd_mean - psd_std, psd_mean + psd_std,
                     alpha=0.3, label='±1 SD')

    # Bande EEG tipiche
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
    # # Configurazione argomenti da riga di comando
    # parser = argparse.ArgumentParser(description="Ispeziona il contenuto di un file .npy")
    # parser.add_argument("path", type=str, help="Percorso del file .npy da leggere")
    #
    # args = parser.parse_args()

    winpath = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Preprocessed_DAT_NPY_25_128\Stress\S001.npy"
    winpath2 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Raw_SAM40_NPY\Stroop_sub_1_trial1.npy"
    winpath3 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Preprocessed_DAT_NPY_25_128\Relax\S001.npy"
    winpath4 = r"C:\Users\franc\Desktop\Tesi\Codice\python\analysis\repos\DeepAttNet\SAM40_DS\Raw_SAM40_NPY\Relax_sub_1_trial1.npy"

    inspect_npy(Path(winpath).as_posix())
    inspect_npy(Path(winpath2).as_posix())
    print("\n\n\n\n\n\n\n\n\n\n\n\n\n\n")
    inspect_npy(Path(winpath3).as_posix())
    inspect_npy(Path(winpath4).as_posix())