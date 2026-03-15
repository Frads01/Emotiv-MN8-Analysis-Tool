import os
import re
import numpy as np
from scipy.signal import butter, filtfilt, resample

# ================= CONFIGURAZIONE UTENTE =================

SOURCE_FOLDER = 'Raw_SAM40_NPY'
OUTPUT_ROOT = 'Filt_SAM40_NPY'

TYPE_MAPPING = {
    'relax': 'Relax',
    'arithmetic': 'Arithmetic_Stress',
    'stroop': 'Stroop_Stress',
    'mirror_image': 'Mirror_Image_Stress'
}

ORIGINAL_FS = 128
TARGET_FS = 128

TRIAL_DURATION_KEEP = 20
SAMPLES_PER_SEGMENT = TARGET_FS * TRIAL_DURATION_KEEP

SELECTED_CHANNELS = [9, 24]

BP_FREQ = [4.0, 45.0]
NOTCH_FREQ = [50.0, 60.0]


# ================= HELPER FUNCTIONS =================

def load_and_orient(filepath):
    data = np.load(filepath)

    if data.shape[0] > data.shape[1]:
        data = data.T

    return data


# ================= PROGETTAZIONE FILTRI =================
print('--- Configurazione Filtri ---')

b_n50, a_n50 = butter(2, [NOTCH_FREQ[0] - 1, NOTCH_FREQ[0] + 1], btype='bandstop', fs=ORIGINAL_FS)
b_n60, a_n60 = butter(2, [NOTCH_FREQ[1] - 1, NOTCH_FREQ[1] + 1], btype='bandstop', fs=ORIGINAL_FS)
b_bp, a_bp = butter(3, BP_FREQ, btype='bandpass', fs=ORIGINAL_FS)

# ================= CATALOGAZIONE FILE =================
print('--- Scansione e Raggruppamento File ---')

if not os.path.exists(SOURCE_FOLDER):
    raise FileNotFoundError(f"La cartella {SOURCE_FOLDER} non esiste.")

files = [f for f in os.listdir(SOURCE_FOLDER) if f.endswith('.npy')]

if not files:
    raise FileNotFoundError(f"Nessun file .npy trovato in {SOURCE_FOLDER}")

file_registry = []

for fname in files:
    pattern = r'(.+?)_sub_(\d+)_trial(\d+)\.npy'
    match = re.search(pattern, fname, re.IGNORECASE)

    if match:
        raw_type = match.group(1).lower()
        sub_id = int(match.group(2))
        trial_num = int(match.group(3))

        if raw_type in TYPE_MAPPING:
            task_key = TYPE_MAPPING[raw_type]
        else:
            task_key = re.sub(r'\b([a-z])', lambda m: m.group(1).upper(), raw_type)

        file_registry.append({
            'task': task_key,
            'subject': sub_id,
            'trial': trial_num,
            'path': os.path.join(SOURCE_FOLDER, fname),
            'filename': fname
        })

unique_subjects = sorted(list(set([r['subject'] for r in file_registry])))

stress_distribution = (['Stroop_Stress'] * 14 +
                       ['Arithmetic_Stress'] * 13 +
                       ['Mirror_Image_Stress'] * 13)
np.random.shuffle(stress_distribution)

stress_assignment = dict(zip(unique_subjects, stress_distribution))

# ================= PROCESSING LOOP =================
processed_count = 0

for folder_name in ['Relax', 'Stress']:
    os.makedirs(os.path.join(OUTPUT_ROOT, folder_name), exist_ok=True)

for curr_sub in unique_subjects:
    subject_str = f"S{curr_sub:02d}"

    tasks_to_process = {
        'Relax': 'Relax',
        'Stress': stress_assignment.get(curr_sub)
    }

    for out_folder, curr_task in tasks_to_process.items():
        if not curr_task:
            continue

        print(f"Processing {curr_task} - {subject_str} ... ", end="")

        save_dir = os.path.join(OUTPUT_ROOT, out_folder)
        task_files = [r for r in file_registry if r['task'] == curr_task]

        segments = [None] * 3
        missing_trial = False

        for tr_idx, tr in enumerate(range(1, 4)):
            match = [r for r in task_files if r['subject'] == curr_sub and r['trial'] == tr]

            if not match:
                print(f"[MISSING Trial {tr}] SKIP.")
                missing_trial = True
                break

            try:
                raw = load_and_orient(match[0]['path'])

                if raw.shape[0] < max(SELECTED_CHANNELS) + 1:
                    raise ValueError(f"Canali insufficienti ({raw.shape[0]})")

                sig = raw[SELECTED_CHANNELS, :]

                # Filtraggio zero-phase
                sig = filtfilt(b_bp, a_bp, sig, axis=1)
                sig = filtfilt(b_n50, a_n50, sig, axis=1)
                sig = filtfilt(b_n60, a_n60, sig, axis=1)

                # Ricampionamento
                num_samples = int(sig.shape[1] * TARGET_FS / ORIGINAL_FS)
                sig_res = resample(sig, num_samples, axis=1)

                n_curr = sig_res.shape[1]
                if n_curr < SAMPLES_PER_SEGMENT:
                    raise ValueError(f"Trial troppo corto ({n_curr} samples) per estrarne {SAMPLES_PER_SEGMENT}")

                # Estrazione finestra centrale
                start_idx = (n_curr - SAMPLES_PER_SEGMENT) // 2
                end_idx = start_idx + SAMPLES_PER_SEGMENT

                segments[tr_idx] = sig_res[:, start_idx:end_idx]

            except Exception as e:
                print(f"\n[ERR {match[0]['filename']}]: {str(e)}")
                missing_trial = True
                break

        if missing_trial:
            continue

        # Concatenazione trial
        full_data = np.concatenate(segments, axis=1)

        expected_samples = SAMPLES_PER_SEGMENT * 3
        if full_data.shape[1] != expected_samples:
            print(f"\n[WARN] Shape anomala: {full_data.shape}")

        # Standardizzazione Z-score sul segnale concatenato e tagliato
        for ch in range(full_data.shape[0]):
            ch_mean = np.mean(full_data[ch, :])
            ch_std = np.std(full_data[ch, :])
            full_data[ch, :] = (full_data[ch, :] - ch_mean) / (ch_std + 1e-6)

        out_path = os.path.join(save_dir, f"{subject_str}.npy")
        np.save(out_path, full_data.astype(np.float64))

        print(f"[OK] -> {os.path.join(out_folder, subject_str + '.npy')}")
        processed_count += 1

print(f"\n--- Completato: {processed_count} iterazioni elaborate correttamente ---")