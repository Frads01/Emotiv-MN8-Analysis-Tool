import os
import numpy as np
import pandas as pd
import scipy

# --- Configurazione ---
SOURCE_DIR = './STEW Dataset'  # Cartella contenente i file .txt originali
FS = 128  # Frequenza di campionamento
DURATION = 150  # Durata finestra in secondi
N_SAMPLES = FS * DURATION
EXCLUDED_SUBS = []

LABELS = {
    'LowMWL': None,
    'HighMWL': None
}

# Mappatura delle etichette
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
    """Crea la struttura delle cartelle per output."""
    base_dirs = ['STEW_Bi_Full', 'STEW_Tri_Full', 'STEW_Full']

    # Crea cartelle per STEW_Bi
    for cat in LABELS_BI.keys():
        os.makedirs(os.path.join(base_dirs[0], cat), exist_ok=True)

    # Crea cartelle per STEW_Tri
    for cat in LABELS_TRI.keys():
        os.makedirs(os.path.join(base_dirs[1], cat), exist_ok=True)

    # Crea cartelle per STEW_Full
    for cat in LABELS.keys():
        os.makedirs(os.path.join(base_dirs[2], cat), exist_ok=True)


def process_signal(file_path):
    """Legge, FILTRA, finestra e normalizza il segnale."""
    try:
        df = pd.read_csv(file_path, sep=r'\s+', header=None)

        raw_signal = df.iloc[:, [4, 9]].values  # Shape: (Total_Samples, 2)

        nyquist = 128 / 2

        # 1. Bandpass Filter (2-45 Hz, Butterworth ordine 3)
        b_bp, a_bp = scipy.signal.butter(3, [2 / nyquist, 45 / nyquist], btype='band')

        # 2. Notch 50 Hz e 60 Hz (Butterworth ordine 2 bandstop)
        b_notch50, a_notch50 = scipy.signal.butter(2, [49 / nyquist, 51 / nyquist], btype='bandstop')
        b_notch60, a_notch60 = scipy.signal.butter(2, [59 / nyquist, 61 / nyquist], btype='bandstop')

        # Rimuovi DC offset (sottrazione della media per ciascun canale)
        for ch in range(raw_signal.shape[1]):
            raw_signal[:, ch] = raw_signal[:, ch] - np.mean(raw_signal[:, ch])

        filtered_signal = np.zeros_like(raw_signal)
        for ch in range(raw_signal.shape[1]):
            # Notch 50 e 60
            temp = scipy.signal.filtfilt(b_notch50, a_notch50, raw_signal[:, ch])
            temp = scipy.signal.filtfilt(b_notch60, a_notch60, temp)
            # Bandpass
            filtered_signal[:, ch] = scipy.signal.filtfilt(b_bp, a_bp, temp)

        #############################
        signal = filtered_signal
        #############################
        # signal = raw_signal

        total_len = signal.shape[0]

        # Controllo lunghezza sufficiente
        if total_len < N_SAMPLES:
            print(f"File {file_path} troppo corto ({total_len}). Saltato.")
            return None

        # Windowing centrale
        start_idx = (total_len - N_SAMPLES) // 2
        end_idx = start_idx + N_SAMPLES
        # window = signal[start_idx:end_idx, :]  # Shape: (N, 2)
        window = signal

        # Trasposta per avere (canali, campioni) -> (2, N)
        window = window.T

        # Standardizzazione Z-score per canale
        # mean = np.mean(window, axis=1, keepdims=True)
        # std = np.std(window, axis=1, keepdims=True)

        # Evita divisione per zero
        # std[std == 0] = 1e-8

        ###########################################
        # processed_data = (window - mean) / std
        ###########################################
        processed_data = window

        return processed_data.astype(np.float32)

    except Exception as e:
        print(f"Errore processando {file_path}: {e}")
        return None


def get_label(rating, labels_dict):
    """Restituisce l'etichetta associata a un rating, o 'Unknown' se non trovata."""
    for label, rng in labels_dict.items():
        if rating in rng:
            return label
    return "Unknown"


def save_data(data, sub_id, rating, cond_name):
    """Salva i dati nelle cartelle appropriate in base al rating/condizione."""
    filename = f"S{sub_id:02d}.npy"

    # 1. Salvataggio STEW_Bi
    for label, rng in LABELS_BI.items():
        if rating in rng:
            out_path = os.path.join('STEW_Bi_Full', label, filename)
            np.save(out_path, data)
            break

    # 2. Salvataggio STEW_Tri
    for label, rng in LABELS_TRI.items():
        if rating in rng:
            out_path = os.path.join('STEW_Tri_Full', label, filename)
            np.save(out_path, data)
            break

    # 3. Salvataggio STEW_Full (classificazione binaria)
    # subXX_lo -> LowMWL, subXX_hi -> HighMWL
    bin_label = 'LowMWL' if cond_name == 'lo' else 'HighMWL'
    out_path = os.path.join('STEW_Full', bin_label, filename)
    np.save(out_path, data)


def main():
    create_directory_tree()

    ratings_path = os.path.join(SOURCE_DIR, 'ratings.txt')
    if not os.path.exists(ratings_path):
        print("ratings.txt non trovato.")
        return

    # Lettura ratings (no header, colonne: sub, lo, hi)
    ratings_df = pd.read_csv(ratings_path, header=None, names=['sub', 'lo', 'hi'])

    combinations_log = []

    for _, row in ratings_df.iterrows():
        sub_id = int(row['sub'])

        # Gestione esclusioni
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

        # Processa condizioni 'lo' e 'hi'
        conditions = [
            ('lo', lo_rating),
            ('hi', hi_rating)
        ]

        for cond_name, rating in conditions:
            # Costruzione nome file input
            file_name = f"sub{sub_id:02d}_{cond_name}.txt"
            file_path = os.path.join(SOURCE_DIR, file_name)

            if os.path.exists(file_path):
                data = process_signal(file_path)

                if data is not None:
                    # Salvataggio e classificazione
                    save_data(data, sub_id, rating, cond_name)
            else:
                print(f"File mancante: {file_name}")

    with open("subject_combinations_log.txt", "w") as f:
        f.write("\n".join(combinations_log) + "\n")


if __name__ == "__main__":
    main()