import os
import glob
import numpy as np
import pandas as pd

# ================= CONFIGURAZIONE UTENTE =================
# 1. Mappatura Cartelle: "NomeCartellaSorgente": "NomeSottocartellaOutput"
FOLDER_MAP = {
    "Relax": "Relax",
    "Stroop": "Stroop_Stress",
    "Arithmetic": "Arithmetic_Stress",
    "Mirror_Image": "Mirror_Image_Stress"
}

# 2. Configurazione Dati
TARGET_FS = 128
DURATION = 25
SAMPLES_REQUIRED = TARGET_FS * DURATION  # 3200
SELECTED_CHANNELS_INDICES = [10+1, 25+1]  # INDICI dei 2 canali da estrarre (0-based).

INPUT_ROOT = "CSV"
OUTPUT_ROOT = "Preprocessed"


# ================= FINE CONFIGURAZIONE =================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def preprocess_files():
    print(f"--- Inizio Preprocessing ---")
    print(f"Target Shape: (2, {SAMPLES_REQUIRED}) | Type: float32")

    ensure_dir(OUTPUT_ROOT)

    for src_folder, target_folder in FOLDER_MAP.items():
        # Percorsi completi
        src_path = os.path.join(INPUT_ROOT, src_folder)
        dest_path = os.path.join(OUTPUT_ROOT, target_folder)

        ensure_dir(dest_path)

        # Controlla se la cartella sorgente esiste
        if not os.path.exists(src_path):
            print(f"[ERRORE] La cartella sorgente '{src_folder}' non esiste. Saltata.")
            continue

        # Trova tutti i file .csv
        csv_files = sorted(glob.glob(os.path.join(src_path, "*.csv")))

        if not csv_files:
            print(f"[WARNING] Nessun file CSV trovato in '{src_folder}'.")
            continue

        print(f"\nElaborazione: {target_folder} ({len(csv_files)} files trovati)")

        for i, filepath in enumerate(csv_files):
            try:
                # 1. Generazione ID Soggetto (S01, S02, ...)
                subject_id = f"S{str(i + 1).zfill(2)}"
                output_filename = f"{subject_id}.npy"
                output_path = os.path.join(dest_path, output_filename)

                # 2. Lettura CSV
                # header=0 assume che la prima riga contenga i nomi dei canali.
                # Se non c'è header, metti header=None.
                df = pd.read_csv(filepath, header=0)

                # 3. Selezione Canali
                # Seleziona solo le colonne specificate negli indici
                data = df.iloc[:, SELECTED_CHANNELS_INDICES].values

                # 4. Controllo Lunghezza
                # Se i dati sono più lunghi, tronca. Se più corti, avvisa (o potresti fare padding)
                current_samples = data.shape[0]
                if current_samples > SAMPLES_REQUIRED:
                    data = data[:SAMPLES_REQUIRED, :]
                elif current_samples < SAMPLES_REQUIRED:
                    print(
                        f"  [ATTENZIONE] {subject_id}: Campioni insufficienti ({current_samples} < {SAMPLES_REQUIRED})")
                    # Opzionale: gestire padding qui se necessario

                # 5. Trasposizione e Casting
                # Da (Time, Channels) -> (Channels, Time)
                data_transposed = data.T.astype(np.float32)

                # Verifica finale shape
                if data_transposed.shape != (len(SELECTED_CHANNELS_INDICES), SAMPLES_REQUIRED):
                    raise ValueError(f"Shape errata: {data_transposed.shape}")

                # 6. Salvataggio
                np.save(output_path, data_transposed)
                # print(f"  Salvato {output_filename}") # Decommenta per log dettagliato

            except Exception as e:
                print(f"  [ERRORE] File {os.path.basename(filepath)}: {e}")

    print("\n--- Preprocessing Completato ---")
    print(f"I dati sono salvati in: {os.path.join(os.getcwd(), OUTPUT_ROOT)}")


if __name__ == "__main__":
    preprocess_files()