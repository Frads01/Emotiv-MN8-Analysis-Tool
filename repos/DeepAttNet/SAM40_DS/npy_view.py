import numpy as np
import argparse
import os
import sys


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
                print(f"\nInfo per Canale (Prime 5 righe/canali):")
                for i in range(min(5, data.shape[0])):
                    row = data[i]
                    print(f"  Ch {i}: Min={np.min(row):.2f}, Max={np.max(row):.2f}, Mean={np.mean(row):.2f}")

        print("-" * 30)

        # 3. Contenuto Grezzo (Troncato da NumPy di default)
        print("Contenuto Array:")
        # Opzione per visualizzare tutto senza troncamento (usare con cautela su file grandi)
        # np.set_printoptions(threshold=sys.maxsize)
        print(data)

        print("-" * 50)

    except Exception as e:
        print(f"[ERRORE] Impossibile leggere il file: {e}")


if __name__ == "__main__":
    # # Configurazione argomenti da riga di comando
    # parser = argparse.ArgumentParser(description="Ispeziona il contenuto di un file .npy")
    # parser.add_argument("path", type=str, help="Percorso del file .npy da leggere")
    #
    # args = parser.parse_args()

    inspect_npy("TrialSplit_Preprocessed_DAT_NPY_128/Trial_1/Arithmetic_Stress/S01.npy")
    inspect_npy("TrialSplit_Preprocessed_DAT_NPY_125/Trial_1/Arithmetic_Stress/S01.npy")