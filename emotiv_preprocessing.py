import numpy as np
import scipy.signal
import mne
import os
import json

from constants import STROOP_PATH, BANDS, FILTER_COEFFS

# ==========================================
# 1. Configurazione Parametri EmotivPRO
# ==========================================
# Frequenza necessaria per i coefficienti del filtro forniti
PROCESSING_SFREQ = 128
WINDOW_SIZE = 256
STEP_SIZE = 16

OUTPUT_FOLDER_NAME = "emotiv_preprocessing"
TARGET_CHANNELS = ['T7', 'T8']


# ==========================================
# 2. Funzioni Core (Caricamento & Selezione)
# ==========================================

def load_and_prep_data(file_path):
    """
    Carica EDF, seleziona T7/T8, salva SR originale e ricampiona per il filtro.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Il file {file_path} non esiste.")

    print(f"--- Caricamento file: {os.path.basename(file_path)} ---")
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

    # 1. Salvataggio Sampling Rate Originale (per il JSON)
    original_sfreq = raw.info['sfreq']

    # 2. Selezione esclusiva di T7 e T8
    # Nota: I nomi devono corrispondere esattamente.
    # Se nel tuo EDF si chiamano "EEG T7", modifica la lista TARGET_CHANNELS
    try:
        raw.pick_channels(TARGET_CHANNELS)
        print(f"Canali selezionati: {raw.ch_names}")
    except ValueError as e:
        raise ValueError(
            f"Errore nella selezione canali. Assicurati che l'EDF contenga {TARGET_CHANNELS}. Dettaglio: {e}")

    # 3. Resampling a 128Hz (necessario per applicare i coefficienti del filtro forniti)
    if raw.info['sfreq'] != PROCESSING_SFREQ:
        print(f"Resampling interno da {original_sfreq} Hz a {PROCESSING_SFREQ} Hz (per compatibilità filtro)...")
        raw.resample(PROCESSING_SFREQ, npad="auto")

    return raw, original_sfreq


# ==========================================
# 3. Funzioni Matematiche (Logica Emotiv)
# ==========================================

def apply_highpass_filter(data, coeffs=FILTER_COEFFS):
    # Filtro IIR High-pass specifico Emotiv
    return scipy.signal.lfilter(coeffs['b'], coeffs['a'], data)


def epoching_data(raw_mne, window_len=WINDOW_SIZE, step=STEP_SIZE):
    # Sliding window (Epoching)
    sfreq = raw_mne.info['sfreq']
    duration_sec = window_len / sfreq
    overlap_sec = (window_len - step) / sfreq

    epochs = mne.make_fixed_length_epochs(
        raw_mne,
        duration=duration_sec,
        overlap=overlap_sec,
        verbose=False
    )
    return epochs.get_data(copy=True, verbose=False)


def remove_dc_offset(epoch_data):
    # Sottrazione della media per epoca
    return epoch_data - np.mean(epoch_data, axis=2, keepdims=True)


def get_emotiv_hanning_window(N):
    # Formula esatta Emotiv
    i = np.arange(N)
    return 0.5 * (1 - np.cos((2.0 * np.pi * (i + 1)) / (N + 1)))


def calculate_band_powers_and_normalize(epochs_data, bands=BANDS, sfreq=PROCESSING_SFREQ):
    """
    Calcola la potenza per tutte le bande definite in BANDS_DEF.
    """
    n_epochs, n_channels, n_samples = epochs_data.shape

    # 1. Applicazione Hanning
    hanning_win = get_emotiv_hanning_window(n_samples)
    hanning_win_scaled = hanning_win * 2
    windowed_data = epochs_data * hanning_win_scaled

    # 2. FFT (Calcolata una sola volta per efficienza)
    # FFT normalizzata per lunghezza finestra
    fft_vals = np.fft.fft(windowed_data, axis=2) / n_samples

    # 3. Spettro di Potenza (Magnitudine quadra)
    fft_power = np.absolute(fft_vals) ** 2

    # Calcolo Risoluzione in Frequenza
    # Es: 128Hz / 256 samples = 0.5 Hz per bin
    freq_res = sfreq / n_samples

    results = {}

    # 4. Iterazione su ogni banda
    for band_name, (f_min, f_max) in bands.items():
        # Conversione Hz -> Indici Array
        # Esempio Theta (4, 8): 4/0.5 = 8, 8/0.5 = 16. Range [8:16]
        idx_min = int(f_min / freq_res)
        idx_max = int(f_max / freq_res)

        # Estrazione indici specifici
        # Usiamo range(start, stop)
        band_indices = list(range(idx_min, idx_max))

        if len(band_indices) == 0:
            print(f"Warning: Banda {band_name} vuota o troppo stretta per la risoluzione corrente.")
            results[band_name] = np.zeros((n_epochs, n_channels))
            continue

        # Media della potenza sui bin della banda specifica
        band_power_mean = np.mean(fft_power[:, :, band_indices], axis=2)

        # 5. Normalizzazione Finale (diviso window length)
        final_norm_power = band_power_mean / n_samples

        results[band_name] = final_norm_power

    return results


# ==========================================
# 4. Output JSON
# ==========================================

def save_to_json(results_dict, channel_names, source_filename, original_sfreq):
    cwd = os.getcwd()
    output_dir = os.path.join(cwd, OUTPUT_FOLDER_NAME)
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(source_filename))[0]
    output_filename = f"{base_name}_bands_processed.json"
    output_path = os.path.join(output_dir, output_filename)

    # Preparazione dati per JSON (conversione da numpy a list per ogni banda)
    json_bands_data = {}
    for band_name, data_matrix in results_dict.items():
        json_bands_data[band_name] = data_matrix.tolist()

    json_content = {
        "source_file": source_filename,
        "n_epochs": list(results_dict.values())[0].shape[0],  # Prende shape dalla prima banda
        "n_channels": len(channel_names),
        "channel_names": channel_names,
        "processing_info": {
            "sampling_rate": original_sfreq,
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "band_definitions_hz": BANDS,
            "unit": "uV^2/Hz (normalized)"
        },
        # Struttura: "theta": [[ep1_ch1, ep1_ch2], ...], "alpha": ...
        "band_powers": json_bands_data
    }

    print(f"Salvataggio risultati multi-banda in: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_content, f, indent=4)

    return output_path


# ==========================================
# 5. Esecuzione Pipeline
# ==========================================

def run_pipeline(edf_file_path):
    # 1. Loading & Prep (ritorna raw processabile e SR originale)
    raw, original_sfreq = load_and_prep_data(edf_file_path)

    # Estrazione dati e info
    ch_names = raw.ch_names
    data_array = raw.get_data()

    # 2. Filtering
    filtered_data = apply_highpass_filter(data_array)
    raw_filtered = mne.io.RawArray(filtered_data, raw.info, verbose=False)

    # 3. Epoching
    epochs_data = epoching_data(raw_filtered)

    # 4. DC Removal
    epochs_dc = remove_dc_offset(epochs_data)

    # 5. Band Power Calc
    powers = calculate_band_powers_and_normalize(epochs_dc)

    # 6. Saving (passando original_sfreq)
    saved_path = save_to_json(powers, ch_names, edf_file_path, original_sfreq)

    return powers, saved_path


if __name__ == "__main__":
    input_file = STROOP_PATH

    if not os.path.exists(input_file):
        print("--- File non trovato. ---")
        exit()

    # Avvio analisi
    try:
        run_pipeline(input_file)
        print("\n--- Analisi Completata ---")
    except Exception as e:
        print(f"Errore: {e}")