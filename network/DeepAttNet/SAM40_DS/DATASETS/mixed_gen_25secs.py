"""
Script per riorganizzare i file EEG del dataset SAM40.

Input: Raw_SAM40_NPY/ contenente 480 file (4 task x 3 trial x 40 soggetti)
       Formato nome: TASK_sub_X_trialY.npy

Output: Preprocessed_DAT_NPY_25_128/
        ├── Relax/     (120 file: tutti i file Relax)
        └── Stress/    (120 file: 1 task random tra Mirror_image, Stroop, Arithmetic per soggetto/trial)

        Formato nome output: SXXX.npy dove XXX = X + 40*(Y-1)
"""

import random
import re
from pathlib import Path
from datetime import datetime
import numpy as np
import mne

# Configurazione
INPUT_DIR = Path(__file__).parent / "Raw_SAM40_NPY"
OUTPUT_DIR = Path(__file__).parent / "Cleaned_SAM40_25S_NPY"
LOG_FILE = OUTPUT_DIR / "mapping_log.txt"

# Task disponibili
RELAX_TASK = "Relax"
STRESS_TASKS = ["Mirror_image", "Stroop", "Arithmetic"]

# Parametri dataset
NUM_SUBJECTS = 40
NUM_TRIALS = 3

# Parametri preprocessing
SAMPLING_RATE = 128  # Hz (verificare che sia corretto per il dataset)
CHANNELS_TO_KEEP = [9, 24]  # Indici Python (0-based), corrispondono a 10 e 25 in MATLAB (1-based)
BANDPASS_LOW = 4  # Hz
BANDPASS_HIGH = 45  # Hz
NOTCH_FREQS = [50, 60]  # Hz (frequenze di rete da rimuovere)


def parse_filename(filename):
    """
    Estrae task, soggetto e trial dal nome del file.
    Formato: TASK_sub_X_trialY.npy

    Returns:
        tuple: (task, subject, trial) o None se il parsing fallisce
    """
    # Pattern per catturare: TASK_sub_X_trialY.npy
    pattern = r"^(.+)_sub_(\d+)_trial(\d+)\.npy$"
    match = re.match(pattern, filename)

    if match:
        task = match.group(1)
        subject = int(match.group(2))
        trial = int(match.group(3))
        return task, subject, trial
    return None


def compute_output_index(subject, trial):
    """
    Calcola l'indice di output XXX.
    Formula: XXX = subject + 40*(trial-1)

    Risultato: 1-40 per trial 1, 41-80 per trial 2, 81-120 per trial 3
    """
    return subject + NUM_SUBJECTS * (trial - 1)


def preprocess_eeg(data, fs=SAMPLING_RATE):
    """
    Preprocessa i dati EEG:
    1. Seleziona solo i canali specificati (indici 9 e 24 in Python = 10 e 25 in MATLAB)
    2. Applica filtro passa-banda 4-45Hz
    3. Applica filtro notch a 50Hz e 60Hz
    4. Standardizza i dati (z-score: (x - media) / std)

    Args:
        data: array numpy con shape (n_channels, n_samples)
        fs: frequenza di campionamento in Hz

    Returns:
        array numpy preprocessato con shape (2, n_samples)
    """
    # 1. Seleziona solo i canali desiderati
    selected_data = data[CHANNELS_TO_KEEP, :].astype(np.float64)

    # 2. Filtro passa-banda (4-45 Hz) usando MNE
    filtered_data = mne.filter.filter_data(
        selected_data,
        sfreq=fs,
        l_freq=BANDPASS_LOW,
        h_freq=BANDPASS_HIGH,
        verbose=False
    )

    # 3. Filtro notch a 50Hz e 60Hz usando MNE
    filtered_data = mne.filter.notch_filter(
        filtered_data,
        Fs=fs,
        freqs=NOTCH_FREQS,
        verbose=False
    )

    # 4. Standardizzazione (z-score) per ogni canale
    standardized_data = np.zeros_like(filtered_data)
    for i in range(filtered_data.shape[0]):
        mean = np.mean(filtered_data[i, :])
        std = np.std(filtered_data[i, :])
        if std > 0:
            standardized_data[i, :] = (filtered_data[i, :] - mean) / std
        else:
            standardized_data[i, :] = filtered_data[i, :] - mean

    ############################
    return standardized_data
    # return selected_data
    ############################


def main():
    # Imposta seed per riproducibilità (opzionale, commenta per vera randomicità)
    random.seed(42)

    # Crea cartelle di output
    relax_dir = OUTPUT_DIR / "Relax"
    stress_dir = OUTPUT_DIR / "Stress"

    relax_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    # Dizionari per organizzare i file
    # relax_files[subject][trial] = filename
    # stress_files[subject][trial] = {task: filename}
    relax_files = {}
    stress_files = {}

    # Leggi tutti i file dalla cartella di input
    all_files = list(INPUT_DIR.glob("*.npy"))
    print(f"Trovati {len(all_files)} file in {INPUT_DIR}")

    # Organizza i file per soggetto e trial
    for filepath in all_files:
        filename = filepath.name
        parsed = parse_filename(filename)

        if parsed is None:
            print(f"ATTENZIONE: impossibile parsare il file {filename}")
            continue

        task, subject, trial = parsed

        if task == RELAX_TASK:
            if subject not in relax_files:
                relax_files[subject] = {}
            relax_files[subject][trial] = filename
        elif task in STRESS_TASKS:
            if subject not in stress_files:
                stress_files[subject] = {}
            if trial not in stress_files[subject]:
                stress_files[subject][trial] = {}
            stress_files[subject][trial][task] = filename
        else:
            print(f"ATTENZIONE: task sconosciuto '{task}' nel file {filename}")

    # Log delle corrispondenze
    log_entries = []
    log_entries.append(f"Log generato il: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_entries.append(f"Input directory: {INPUT_DIR}")
    log_entries.append(f"Output directory: {OUTPUT_DIR}")
    log_entries.append("=" * 60)
    log_entries.append("")

    # Processa file Relax
    log_entries.append("=== RELAX ===")
    relax_count = 0

    for trial in range(1, NUM_TRIALS + 1):
        for subject in range(1, NUM_SUBJECTS + 1):
            if subject in relax_files and trial in relax_files[subject]:
                src_filename = relax_files[subject][trial]
                output_idx = compute_output_index(subject, trial)
                dst_filename = f"S{output_idx:03d}.npy"

                # Carica, preprocessa e salva il file
                src_path = INPUT_DIR / src_filename
                dst_path = relax_dir / dst_filename

                data = np.load(src_path)
                processed_data = preprocess_eeg(data)
                np.save(dst_path, processed_data)

                log_entries.append(f"{dst_filename} -> {src_filename}")
                relax_count += 1
            else:
                print(f"ATTENZIONE: manca file Relax per soggetto {subject}, trial {trial}")

    log_entries.append("")
    log_entries.append(f"Totale file Relax copiati: {relax_count}")
    log_entries.append("")

    # Processa file Stress (selezione random tra i 3 task)
    log_entries.append("=== STRESS ===")
    stress_count = 0
    task_distribution = {task: 0 for task in STRESS_TASKS}

    for trial in range(1, NUM_TRIALS + 1):
        for subject in range(1, NUM_SUBJECTS + 1):
            if subject in stress_files and trial in stress_files[subject]:
                available_tasks = stress_files[subject][trial]

                # Scegli randomicamente tra i task disponibili
                chosen_task = random.choice(list(available_tasks.keys()))
                src_filename = available_tasks[chosen_task]

                output_idx = compute_output_index(subject, trial)
                dst_filename = f"S{output_idx:03d}.npy"

                # Carica, preprocessa e salva il file
                src_path = INPUT_DIR / src_filename
                dst_path = stress_dir / dst_filename

                data = np.load(src_path)
                processed_data = preprocess_eeg(data)
                np.save(dst_path, processed_data)

                log_entries.append(f"{dst_filename} -> {src_filename}")
                stress_count += 1
                task_distribution[chosen_task] += 1
            else:
                print(f"ATTENZIONE: mancano file Stress per soggetto {subject}, trial {trial}")

    log_entries.append("")
    log_entries.append(f"Totale file Stress copiati: {stress_count}")
    log_entries.append("")
    log_entries.append("Distribuzione task Stress selezionati:")
    for task, count in task_distribution.items():
        log_entries.append(f"  {task}: {count}")

    # Scrivi il file di log
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_entries))

    print(f"\nOperazione completata!")
    print(f"File Relax copiati: {relax_count}")
    print(f"File Stress copiati: {stress_count}")
    print(f"Distribuzione Stress: {task_distribution}")
    print(f"Log salvato in: {LOG_FILE}")


if __name__ == "__main__":
    main()
