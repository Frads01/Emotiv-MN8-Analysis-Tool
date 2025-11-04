import pandas as pd

# Carica il CSV
df = pd.read_csv('test_record_folder_MN8_413186_2025.10.07T18.06.21+02.00.md.pm.bp.csv', header=1)  # Sostituisci con il tuo path

# Numero campioni al secondo
hz = 128

# Scarta eventuali colonne stringa o non numeriche se necessario
# record_data = record_data.select_dtypes(include='number')

# Numero di secondi presenti nei dati
num_seconds = len(df) // hz

# Crea un dizionario per salvare la frequenza di nuovi dati per secondo per ciascuna colonna
frequencies = {}

num_seconds = len(df) // hz

results = []

for col in df.columns:
    last_value = None
    freqs = []
    for s in range(num_seconds):
        start = s * hz
        end = (s + 1) * hz
        segment = df[col].iloc[start:end]
        filled = int(segment.notna().sum())
        if filled != last_value:
            freqs.append(filled)
            last_value = filled
    # Salva il risultato come dizionario
    results.append({"COLONNA": col, "FREQS": freqs})

# Salva in CSV
results_df = pd.DataFrame(results)
results_df.to_csv('risultati_frequenze.csv', index=False)
