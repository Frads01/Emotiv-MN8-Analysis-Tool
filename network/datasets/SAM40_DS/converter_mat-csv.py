import os
import numpy as np
import scipy.io
import pandas as pd

# --- CONFIGURAZIONE ---
SOURCE_ROOT = "Raw_SAM40_MAT"
DEST_ROOT = "Raw_SAM40_CSV"

DEFAULT_SAMPLING_RATE = 128
WIN_LEN_SEC = 25


def get_sampling_rate_from_folder(folder_name, default_rate):
    """
    Tenta di estrarre il sampling rate dall'ultima parte del nome della cartella.
    """
    try:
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
    """
    for key, value in mat_dict.items():
        if key.startswith('__'):
            continue
        if isinstance(value, np.ndarray):
            return key, value
    return None, None


def convert_mat_to_csv(source_dir, dest_dir):
    fs = get_sampling_rate_from_folder(source_dir, DEFAULT_SAMPLING_RATE)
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

                try:
                    mat = scipy.io.loadmat(source_file_path)
                    key, data = find_mat_data(mat)

                    if data is None:
                        print(f"SKIP {file}: Nessun array trovato.")
                        continue

                    # Assicura shape (Canali, Tempo)
                    if data.shape[0] > data.shape[1]:
                        data = data.T

                    n_channels, n_samples_total = data.shape
                    n_segments = n_samples_total // samples_per_window

                    if n_segments == 0:
                        # Unico segmento (più corto del limite)
                        # Salva come (Tempo, Canali)
                        df = pd.DataFrame(data.T, columns=[f"CH_{c}" for c in range(n_channels)])
                        dest_file = os.path.join(target_folder, file.replace('.mat', '.csv'))
                        df.to_csv(dest_file, index=False)
                        print(f"OK: {file} -> {df.shape} (più corto della finestra)")
                        processed_count += 1
                    else:
                        limit = n_segments * samples_per_window
                        data_truncated = data[:, :limit]
                        segments = np.split(data_truncated, n_segments, axis=1)

                        for i, segment in enumerate(segments):
                            # Salva ciascun segmento separatamente: rows=time, cols=channels
                            df = pd.DataFrame(segment.T, columns=[f"CH_{c}" for c in range(n_channels)])
                            
                            if n_segments == 1:
                                dest_file = os.path.join(target_folder, file.replace('.mat', '.csv'))
                            else:
                                dest_file = os.path.join(target_folder, file.replace('.mat', f"_seg{i}.csv"))
                                
                            df.to_csv(dest_file, index=False)
                            processed_count += 1
                        
                        print(f"OK: {file} -> {n_segments} segmenti generati.")

                except Exception as e:
                    print(f"ERROR {file}: {e}")

    print(f"\nOperazione completata. {processed_count} file CSV generati.")


if __name__ == "__main__":
    if os.path.exists(SOURCE_ROOT):
        convert_mat_to_csv(SOURCE_ROOT, DEST_ROOT)
    else:
        print(f"Errore: La cartella sorgente '{SOURCE_ROOT}' non esiste.")
