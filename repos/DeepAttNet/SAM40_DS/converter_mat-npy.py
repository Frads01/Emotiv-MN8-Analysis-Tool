import os
import numpy as np
import scipy.io

# --- CONFIGURAZIONE ---
SOURCE_ROOT = "Merged_Preprocessed_DAT_MAT_128"
DEST_ROOT = "Merged_Preprocessed_DAT_NPY_128"

# Costanti di Default (usate se non si riesce a estrarre info dal nome cartella)
DEFAULT_SAMPLING_RATE = 128
WIN_LEN_SEC = 60


def get_sampling_rate_from_folder(folder_name, default_rate):
    """
    Tenta di estrarre il sampling rate dall'ultima parte del nome della cartella
    (es. 'Data_128' -> 128). Se fallisce, usa il default.
    """
    try:
        # Prende l'ultima parte della stringa dopo l'underscore
        last_part = folder_name.split('_')[-1]
        rate = int(last_part)
        print(f"Sampling Rate rilevato dal nome cartella: {rate} Hz")
        return rate
    except ValueError:
        print(f"Impossibile rilevare Sampling Rate dal nome '{folder_name}'. Uso default: {default_rate} Hz")
        return default_rate


def find_mat_data(mat_dict):
    """
    Cerca la variabile contenente i dati nel dizionario del file .mat.
    Ignora le chiavi di header (__header__, etc).
    """
    for key, value in mat_dict.items():
        if key.startswith('__'):
            continue
        if isinstance(value, np.ndarray):
            return key, value
    return None, None


def convert_mat_to_npy(source_dir, dest_dir):
    # 1. Determina il Sampling Rate dinamico
    fs = get_sampling_rate_from_folder(source_dir, DEFAULT_SAMPLING_RATE)

    # 2. Calcola i campioni per finestra
    samples_per_window = fs * WIN_LEN_SEC
    print(f"Configurazione finestra: {WIN_LEN_SEC}s * {fs}Hz = {samples_per_window} campioni.\n")

    processed_count = 0

    for root, dirs, files in os.walk(source_dir):
        rel_path = os.path.relpath(root, source_dir)
        target_folder = os.path.join(dest_dir, rel_path)

        if not os.path.exists(target_folder):
            os.makedirs(target_folder)

        for file in files:
            if file.endswith('.mat'):
                source_file_path = os.path.join(root, file)
                dest_file_path = os.path.join(target_folder, file.replace('.mat', '.npy'))

                try:
                    # Caricamento
                    mat = scipy.io.loadmat(source_file_path)
                    key, data = find_mat_data(mat)

                    if data is None:
                        print(f"SKIP {file}: Nessun array trovato.")
                        continue

                    # Verifica Shape: Deve essere (Canali, Tempo)
                    # Se Tempo < Canali (molto raro in EEG, ma possibile), o se esplicitamente (T, C)
                    # Qui assumiamo euristica: dimensione più lunga è il tempo
                    if data.shape[0] > data.shape[1]:
                        data = data.T

                    n_channels, n_samples_total = data.shape

                    # Windowing / Segmentazione
                    n_segments = n_samples_total // samples_per_window

                    if n_segments == 0:
                        # Se il file è più corto della finestra, salviamo quello che c'è (C, T)
                        print(f"WARNING {file}: Campioni ({n_samples_total}) < Window ({samples_per_window}).")
                        final_array = data.astype(np.float32)
                    else:
                        # Tronca dati in eccesso
                        limit = n_segments * samples_per_window
                        data_truncated = data[:, :limit]

                        # Reshape in (S, C, T) -> Split axis 1 (tempo)
                        segments = np.array(np.split(data_truncated, n_segments, axis=1))

                        # Output float32
                        final_array = segments.astype(np.float32)

                        # Se è un segmento solo, rimuovi la prima dimensione: (1, C, T) -> (C, T)
                        if n_segments == 1:
                            final_array = final_array[0]

                    # Salvataggio
                    np.save(dest_file_path, final_array)
                    processed_count += 1
                    print(f"OK: {file} -> {final_array.shape}")

                except Exception as e:
                    print(f"ERROR {file}: {e}")

    print(f"\nOperazione completata. {processed_count} file convertiti.")


if __name__ == "__main__":
    if os.path.exists(SOURCE_ROOT):
        convert_mat_to_npy(SOURCE_ROOT, DEST_ROOT)
    else:
        print(f"Errore: La cartella sorgente '{SOURCE_ROOT}' non esiste.")