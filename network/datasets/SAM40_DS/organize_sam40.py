"""
reorganize_SAM40.py
====================
Riorganizza il dataset Raw_SAM40 in un dataset a 2 label (Relax / Stress)
con preprocessing EEG (canali T7/T8, filtri notch e passabanda).

CONFIGURAZIONE UTENTE
---------------------
Modifica le variabili nella sezione "PARAMETRI CONFIGURABILI" qui sotto.
"""

# ============================================================
#  PARAMETRI CONFIGURABILI
# ============================================================

INPUT_DIR        = "Raw_SAM40_NPY"          # Cartella con i file raw (npy o mat)
OUTPUT_BASE_DIR  = "SAM40_DS_T7T8"          # Cartella radice di output

SPLIT_TRIALS     = False    # True  → Caso A: trial separati (3 file per soggetto)
                            # False → Caso B: trial uniti in un unico file

USE_60S          = False    # Solo per Caso B (SPLIT_TRIALS=False):
                            #   True  → prendi 20s centrali per trial → 60s totali
                            #   False → concatena i 3 trial interi    → 75s totali

NORMALIZE        = False     # True → normalizzazione z-score
                            #   Caso A: su ogni singolo trial
                            #   Caso B: sul segnale mergato completo

RANDOM_SEED      = 42       # Seed per la scelta randomica del tipo di stress

# ============================================================
#  IMPORT
# ============================================================

import os
import re
import random
import logging
import numpy as np
from datetime import datetime
from scipy.signal import butter, sosfilt, iirnotch, sosfiltfilt, filtfilt
from scipy.io import loadmat

# ============================================================
#  COSTANTI
# ============================================================

SFREQ            = 128          # Hz
TRIAL_DURATION_S = 25           # secondi per trial
TOTAL_SAMPLES    = SFREQ * TRIAL_DURATION_S   # 3200 campioni

# Canali T7/T8 (0-indexed)
CH_NPY = [9, 24]    # per file .npy  (posizioni 9 e 24)
CH_MAT = [CH_NPY[0]+1, CH_NPY[1]+1]   # per file .mat  (posizioni 10 e 25)

STRESS_TASKS     = ["Arithmetic", "Mirror_image", "Stroop"]
N_SUBJECTS       = 40
N_TRIALS         = 3

# Distribuzione bilanciata stress: 13 / 13 / 14
STRESS_DISTRIBUTION = [13, 13, 14]

# ============================================================
#  UTILITY – FILTRI
# ============================================================

def apply_filters(data: np.ndarray, fs: int = SFREQ) -> np.ndarray:
    """
    Applica:
      1. Rimozione DC offset (sottrazione della media per canale)
      2. Notch a 50 Hz (Butterworth ordine 2 bandstop)
      3. Notch a 60 Hz (Butterworth ordine 2 bandstop)
      4. Bandpass 2–45 Hz (Butterworth ordine 3)
    data shape: (n_channels, n_samples)
    """
    nyquist = fs / 2.0
    # 1. Bandpass 2-45 Hz (Butterworth ordine 3)
    b_bp, a_bp = butter(3, [2 / nyquist, 45 / nyquist], btype='band')

    # 2. Notch 50 Hz e 60 Hz (Butterworth ordine 2 bandstop)
    b_notch50, a_notch50 = butter(2, [49 / nyquist, 51 / nyquist], btype='bandstop')
    b_notch60, a_notch60 = butter(2, [59 / nyquist, 61 / nyquist], btype='bandstop')

    out = data.copy().astype(np.float64)
    for ch in range(out.shape[0]):
        # Rimozione DC offset
        ch_data = out[ch] - np.mean(out[ch])
        # Notch 50
        temp = filtfilt(b_notch50, a_notch50, ch_data)
        # Notch 60
        temp = filtfilt(b_notch60, a_notch60, temp)
        # Bandpass
        out[ch] = filtfilt(b_bp, a_bp, temp)
    return out


# ============================================================
#  UTILITY – NORMALIZZAZIONE
# ============================================================

def zscore_normalize(data: np.ndarray) -> np.ndarray:
    """Z-score per canale. data shape: (n_channels, n_samples)"""
    mean = data.mean(axis=1, keepdims=True)
    std  = data.std(axis=1, keepdims=True)
    std[std == 0] = 1e-8
    return (data - mean) / std


# ============================================================
#  UTILITY – CARICAMENTO FILE
# ============================================================

def load_raw_file(filepath: str) -> np.ndarray:
    """
    Carica un file .npy o .mat e restituisce array shape (32, n_samples).
    Per .mat cerca la prima variabile con almeno 2 dimensioni.
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".npy":
        data = np.load(filepath)
    elif ext == ".mat":
        mat  = loadmat(filepath)
        # Cerca la prima variabile numerica non di sistema
        data = None
        for key, val in mat.items():
            if not key.startswith("_") and isinstance(val, np.ndarray) and val.ndim >= 2:
                data = val
                break
        if data is None:
            raise ValueError(f"Nessun array valido trovato in {filepath}")
    else:
        raise ValueError(f"Formato non supportato: {ext}")

    # Assicura shape (canali, campioni)
    if data.shape[0] > data.shape[1]:
        data = data.T
    return data.astype(np.float64)


def extract_channels(data: np.ndarray, filepath: str) -> np.ndarray:
    """Estrae T7 e T8 in base al formato del file."""
    ext = os.path.splitext(filepath)[1].lower()
    ch  = CH_MAT if ext == ".mat" else CH_NPY
    return data[ch, :]


# ============================================================
#  UTILITY – LETTURA DATASET
# ============================================================

def discover_files(input_dir: str):
    """
    Scansiona input_dir e restituisce un dizionario:
      {(task, subject_n, trial_m): filepath}
    Supporta sia .npy che .mat.
    """
    pattern = re.compile(
        r'^(?P<task>[A-Za-z_]+)_sub_(?P<sub>\d+)_trial(?P<trial>\d+)\.(npy|mat)$',
        re.IGNORECASE
    )
    files = {}
    missing = []
    found_ext = None

    for fname in os.listdir(input_dir):
        m = pattern.match(fname)
        if m:
            task  = m.group("task")
            sub   = int(m.group("sub"))
            trial = int(m.group("trial"))
            ext   = os.path.splitext(fname)[1].lower()
            if found_ext is None:
                found_ext = ext
            files[(task, sub, trial)] = os.path.join(input_dir, fname)

    return files, found_ext


# ============================================================
#  UTILITY – ASSEGNAZIONE STRESS BILANCIATA
# ============================================================

def assign_stress_tasks(subjects, seed=RANDOM_SEED):
    """
    Assegna a ciascun soggetto un tipo di stress in modo bilanciato:
    13 → Arithmetic, 13 → Mirror_image, 14 → Stroop (ordine casuale).
    Restituisce dict {sub: stress_task}.
    """
    rng = random.Random(seed)
    pool = []
    for task, count in zip(STRESS_TASKS, STRESS_DISTRIBUTION):
        pool.extend([task] * count)
    rng.shuffle(pool)

    return {sub: pool[i] for i, sub in enumerate(sorted(subjects))}


# ============================================================
#  ELABORAZIONE DI UN SINGOLO TRIAL
# ============================================================

def process_trial(filepath: str) -> np.ndarray:
    """
    Carica, estrae T7/T8, applica filtri.
    Restituisce shape (2, TOTAL_SAMPLES).
    """
    raw  = load_raw_file(filepath)
    data = extract_channels(raw, filepath)
    data = apply_filters(data)
    # Tronca/pad a esattamente TOTAL_SAMPLES
    if data.shape[1] >= TOTAL_SAMPLES:
        data = data[:, :TOTAL_SAMPLES]
    else:
        pad  = np.zeros((2, TOTAL_SAMPLES - data.shape[1]))
        data = np.concatenate([data, pad], axis=1)
    return data


# ============================================================
#  COSTRUZIONE NOME CARTELLA OUTPUT
# ============================================================

def dataset_type_name() -> str:
    if SPLIT_TRIALS:
        return "2label_split"
    elif USE_60S:
        return "2label_merged_60s"
    else:
        return "2label_merged_75s"


# ============================================================
#  GENERAZIONE ALBERO DIRECTORY (per log)
# ============================================================

def dir_tree(root: str, prefix: str = "") -> list:
    lines = []
    try:
        entries = sorted(os.listdir(root))
    except PermissionError:
        return lines
    for i, entry in enumerate(entries):
        connector = "└── " if i == len(entries) - 1 else "├── "
        lines.append(prefix + connector + entry)
        full = os.path.join(root, entry)
        if os.path.isdir(full):
            extension = "    " if i == len(entries) - 1 else "│   "
            lines.extend(dir_tree(full, prefix + extension))
    return lines


# ============================================================
#  MAIN
# ============================================================

def main():
    start_time = datetime.now()

    # ----------------------------------------------------------
    # Setup logging su console + buffer per file di log
    # ----------------------------------------------------------
    log_records = []

    class ListHandler(logging.Handler):
        def emit(self, record):
            log_records.append(self.format(record))

    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt)
    list_handler = ListHandler()
    list_handler.setFormatter(logging.Formatter(fmt))
    logging.getLogger().addHandler(list_handler)

    log = logging.getLogger(__name__)

    # ----------------------------------------------------------
    # Parametri
    # ----------------------------------------------------------
    log.info("=" * 60)
    log.info("REORGANIZE SAM40 – START")
    log.info("=" * 60)
    log.info(f"INPUT_DIR    : {INPUT_DIR}")
    log.info(f"OUTPUT_BASE  : {OUTPUT_BASE_DIR}")
    log.info(f"SPLIT_TRIALS : {SPLIT_TRIALS}")
    log.info(f"USE_60S      : {USE_60S}  (rilevante solo se SPLIT_TRIALS=False)")
    log.info(f"NORMALIZE    : {NORMALIZE}")
    log.info(f"RANDOM_SEED  : {RANDOM_SEED}")
    log.info(f"Sfreq        : {SFREQ} Hz")
    log.info(f"Canali (npy) : {CH_NPY}  →  T7, T8")
    log.info(f"Canali (mat) : {CH_MAT}  →  T7, T8")

    # ----------------------------------------------------------
    # Scopri file
    # ----------------------------------------------------------
    if not os.path.isdir(INPUT_DIR):
        log.error(f"Cartella di input non trovata: {INPUT_DIR}")
        return

    files, found_ext = discover_files(INPUT_DIR)
    log.info(f"File trovati : {len(files)}  (formato rilevato: {found_ext})")

    subjects = sorted({sub for (_, sub, _) in files.keys()})
    log.info(f"Soggetti     : {len(subjects)}  → {subjects}")

    # ----------------------------------------------------------
    # Assegna stress
    # ----------------------------------------------------------
    stress_map = assign_stress_tasks(subjects, seed=RANDOM_SEED)
    log.info("-" * 60)
    log.info("ASSEGNAZIONE STRESS (soggetto → task):")
    for s in sorted(stress_map):
        log.info(f"  sub_{s:02d}  →  {stress_map[s]}")

    # Verifica distribuzione
    from collections import Counter
    dist = Counter(stress_map.values())
    log.info(f"Distribuzione: {dict(dist)}")

    # ----------------------------------------------------------
    # Prepara cartelle output
    # ----------------------------------------------------------
    ds_name   = dataset_type_name()
    ds_root   = os.path.join(OUTPUT_BASE_DIR, ds_name)
    relax_dir = os.path.join(ds_root, "Relax")
    stress_dir= os.path.join(ds_root, "Stress")
    os.makedirs(relax_dir,  exist_ok=True)
    os.makedirs(stress_dir, exist_ok=True)
    log.info("-" * 60)
    log.info(f"Dataset type : {ds_name}")
    log.info(f"Output root  : {ds_root}")

    # ----------------------------------------------------------
    # Campioni centrali per USE_60S
    # ----------------------------------------------------------
    central_start = (TOTAL_SAMPLES - 20 * SFREQ) // 2   # (3200 - 2560) / 2 = 320
    central_end   = central_start + 20 * SFREQ           # 320 + 2560 = 2880

    # ----------------------------------------------------------
    # Elaborazione soggetti
    # ----------------------------------------------------------
    log.info("=" * 60)
    log.info("ELABORAZIONE SOGGETTI")
    log.info("=" * 60)

    errors = []
    files_written = []

    for sub in sorted(subjects):
        stress_task = stress_map[sub]
        log.info(f"--- sub_{sub:02d}  stress={stress_task} ---")

        # Raccolta trial per Relax e Stress
        relax_trials  = []
        stress_trials = []
        ok = True

        for trial in range(1, N_TRIALS + 1):
            key_r = ("Relax",      sub, trial)
            key_s = (stress_task,  sub, trial)

            if key_r not in files:
                log.error(f"  File mancante: Relax sub_{sub} trial{trial}")
                errors.append(f"Missing: Relax_sub_{sub}_trial{trial}")
                ok = False
            else:
                try:
                    relax_trials.append(process_trial(files[key_r]))
                    log.info(f"  Caricato: {os.path.basename(files[key_r])}")
                except Exception as e:
                    log.error(f"  Errore caricamento {files[key_r]}: {e}")
                    errors.append(str(e))
                    ok = False

            if key_s not in files:
                log.error(f"  File mancante: {stress_task} sub_{sub} trial{trial}")
                errors.append(f"Missing: {stress_task}_sub_{sub}_trial{trial}")
                ok = False
            else:
                try:
                    stress_trials.append(process_trial(files[key_s]))
                    log.info(f"  Caricato: {os.path.basename(files[key_s])}")
                except Exception as e:
                    log.error(f"  Errore caricamento {files[key_s]}: {e}")
                    errors.append(str(e))
                    ok = False

        if not ok:
            log.warning(f"  sub_{sub:02d} saltato per errori.")
            continue

        # ── CASO A: trial separati ──────────────────────────────
        if SPLIT_TRIALS:
            sub_relax_dir  = os.path.join(relax_dir,  f"sub_{sub}")
            sub_stress_dir = os.path.join(stress_dir, f"sub_{sub}")
            os.makedirs(sub_relax_dir,  exist_ok=True)
            os.makedirs(sub_stress_dir, exist_ok=True)

            for t_idx, (r_data, s_data) in enumerate(zip(relax_trials, stress_trials), 1):
                if NORMALIZE:
                    r_data = zscore_normalize(r_data)
                    s_data = zscore_normalize(s_data)

                r_out = os.path.join(sub_relax_dir,  f"Relax_sub_{sub}_trial{t_idx}.npy")
                s_out = os.path.join(sub_stress_dir, f"{stress_task}_sub_{sub}_trial{t_idx}.npy")
                np.save(r_out, r_data)
                np.save(s_out, s_data)
                files_written += [r_out, s_out]
                log.info(f"  Salvato: {r_out}  shape={r_data.shape}")
                log.info(f"  Salvato: {s_out}  shape={s_data.shape}")

        # ── CASO B: trial uniti ─────────────────────────────────
        else:
            if USE_60S:
                # 20s centrali da ogni trial → 60s
                r_merged = np.concatenate(
                    [t[:, central_start:central_end] for t in relax_trials], axis=1)
                s_merged = np.concatenate(
                    [t[:, central_start:central_end] for t in stress_trials], axis=1)
            else:
                # Concatena interi → 75s
                r_merged = np.concatenate(relax_trials,  axis=1)
                s_merged = np.concatenate(stress_trials, axis=1)

            if NORMALIZE:
                r_merged = zscore_normalize(r_merged)
                s_merged = zscore_normalize(s_merged)

            r_out = os.path.join(relax_dir,  f"sub_{sub}.npy")
            s_out = os.path.join(stress_dir, f"sub_{sub}.npy")
            np.save(r_out, r_merged)
            np.save(s_out, s_merged)
            files_written += [r_out, s_out]
            log.info(f"  Salvato: {r_out}  shape={r_merged.shape}")
            log.info(f"  Salvato: {s_out}  shape={s_merged.shape}")

    # ----------------------------------------------------------
    # Riepilogo
    # ----------------------------------------------------------
    end_time = datetime.now()
    elapsed  = (end_time - start_time).total_seconds()

    log.info("=" * 60)
    log.info("RIEPILOGO FINALE")
    log.info("=" * 60)
    log.info(f"File scritti : {len(files_written)}")
    log.info(f"Errori       : {len(errors)}")
    for e in errors:
        log.info(f"  !! {e}")
    log.info(f"Tempo totale : {elapsed:.1f}s")

    # ----------------------------------------------------------
    # Albero directory
    # ----------------------------------------------------------
    tree_lines = [ds_root] + dir_tree(ds_root)
    tree_str   = "\n".join(tree_lines)
    log.info("=" * 60)
    log.info("STRUTTURA DIRECTORY OUTPUT:")
    log.info("\n" + tree_str)

    # ----------------------------------------------------------
    # Salva log su file
    # ----------------------------------------------------------
    log_path = os.path.join(ds_root, f"log_{ds_name}_{start_time.strftime('%Y%m%d_%H%M%S')}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("REORGANIZE SAM40 – LOG\n")
        f.write("=" * 60 + "\n\n")

        f.write("PARAMETRI\n")
        f.write("-" * 40 + "\n")
        f.write(f"INPUT_DIR    : {INPUT_DIR}\n")
        f.write(f"OUTPUT_BASE  : {OUTPUT_BASE_DIR}\n")
        f.write(f"DATASET TYPE : {ds_name}\n")
        f.write(f"SPLIT_TRIALS : {SPLIT_TRIALS}\n")
        f.write(f"USE_60S      : {USE_60S}\n")
        f.write(f"NORMALIZE    : {NORMALIZE}\n")
        f.write(f"RANDOM_SEED  : {RANDOM_SEED}\n")
        f.write(f"Sfreq        : {SFREQ} Hz\n")
        f.write(f"Canali (npy) : indici {CH_NPY}  →  T7, T8\n")
        f.write(f"Canali (mat) : indici {CH_MAT}  →  T7, T8\n\n")

        f.write("ASSEGNAZIONE STRESS\n")
        f.write("-" * 40 + "\n")
        for s in sorted(stress_map):
            f.write(f"  sub_{s:02d}  →  {stress_map[s]}\n")
        f.write(f"\nDistribuzione: {dict(dist)}\n\n")

        f.write("FILE SCRITTI\n")
        f.write("-" * 40 + "\n")
        for fp in files_written:
            f.write(f"  {fp}\n")
        f.write(f"\nTotale: {len(files_written)}\n\n")

        if errors:
            f.write("ERRORI\n")
            f.write("-" * 40 + "\n")
            for e in errors:
                f.write(f"  !! {e}\n")
            f.write("\n")

        f.write("STRUTTURA DIRECTORY OUTPUT\n")
        f.write("-" * 40 + "\n")
        f.write(tree_str + "\n\n")

        f.write("LOG COMPLETO\n")
        f.write("-" * 40 + "\n")
        for line in log_records:
            f.write(line + "\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Completato in {elapsed:.1f}s  –  {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    log.info(f"Log salvato in: {log_path}")
    log.info("DONE.")


if __name__ == "__main__":
    main()