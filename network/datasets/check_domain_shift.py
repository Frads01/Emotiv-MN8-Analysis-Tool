#!/usr/bin/env python3
"""
check_domain_shift.py
======================
Standalone script to diagnose possible "Domain Shift" by comparing the average statistics
of ALL raw training files from BOTH STEW (.txt) and SAM40 (.mat) directories against
a raw live-acquired signal (Emotiv CSV).

Extracts and filters T7/T8 channels from all files, averages their statistics across 
each dataset, and presents a 3-way comparative summary.
"""

import os
import sys
import glob
import numpy as np
import scipy.signal
import scipy.io
import pandas as pd

# ============================================================
#  CONFIGURAZIONE DEI PERCORSI E PARAMETRI
# ============================================================

# Cartelle contenenti i file RAW di training
DIR_STEW = r"network/datasets/STEW_DS/STEW Dataset"
DIR_SAM40 = r"network/datasets/SAM40_DS/Raw_SAM40_MAT"

# Percorso al file RAW live/acquisito (CSV Emotiv)
FILE_LIVE = r"RECORDS/Sub21__072006_26mag17/Sub21__MN8_413186_2026.05.17T18.59.19+02.00.pm.bp.csv"

# Lunghezza della finestra per il confronto (es. 256 campioni)
WINDOW_SAMPLES = 256
FS = 128.0  # Frequenza di campionamento standard (128 Hz)

# Bande di frequenza di interesse per il confronto spettrale
BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'beta': (12, 25)
}

# ============================================================
#  UTILITY – FILTRAGGIO (ESATTAMENTE COME IN INFERENCE.PY)
# ============================================================

def filter_signal(data: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """
    Applica il filtraggio del segnale EEG: Bandpass (4-45 Hz) e Notch (50 Hz) con ordine 4.
    """
    nyquist = fs / 2.0
    # Bandpass 4-45 Hz (Butterworth ordine 4)
    b_bp, a_bp = scipy.signal.butter(4, [4 / nyquist, 45 / nyquist], btype='band')
    
    # Notch 50 Hz (Butterworth ordine 4 bandstop)
    b_notch, a_notch = scipy.signal.butter(4, [49 / nyquist, 51 / nyquist], btype='bandstop')
    
    filtered = np.zeros_like(data, dtype=np.float64)
    for ch in range(data.shape[0]):
        # Notch 50 Hz
        temp = scipy.signal.filtfilt(b_notch, a_notch, data[ch])
        # Bandpass
        filtered[ch] = scipy.signal.filtfilt(b_bp, a_bp, temp)
        
    return filtered

# ============================================================
#  CARICAMENTO DATI RAW ED ESTRAZIONE T7 / T8
# ============================================================

def load_raw_channels(filepath: str, dataset_type: str) -> np.ndarray:
    """
    Carica un file grezzo (CSV, TXT o MAT) ed estrae esattamente i canali T7 e T8.
    """
    ext = os.path.splitext(filepath)[1].lower()
    
    # 1. Caso STEW TXT
    if dataset_type == 'stew' or ext == '.txt':
        df = pd.read_csv(filepath, sep=r'\s+', header=None)
        if df.shape[1] > 9:
            data = df.iloc[:, [4, 9]].to_numpy(dtype=np.float64).T
        else:
            raise ValueError(f"Il file TXT ha solo {df.shape[1]} colonne, attese almeno 10 per STEW.")
            
    # 2. Caso SAM40 MAT o NPY
    elif dataset_type == 'sam40' or ext in ('.mat', '.npy'):
        if ext == '.mat':
            mat = scipy.io.loadmat(filepath)
            raw_arr = None
            for key, val in mat.items():
                if not key.startswith("_") and isinstance(val, np.ndarray) and val.ndim >= 2:
                    raw_arr = val
                    break
            if raw_arr is None:
                raise ValueError("Nessun array EEG valido trovato nel file .mat")
        else:
            raw_arr = np.load(filepath)
            
        if raw_arr.ndim != 2:
            raw_arr = np.squeeze(raw_arr)
        if raw_arr.shape[0] > raw_arr.shape[1]:
            raw_arr = raw_arr.T
            
        if raw_arr.shape[0] > 24:
            data = raw_arr[[9, 24], :]
        else:
            data = raw_arr[:2, :]
            
    # 3. Caso Live CSV
    elif dataset_type == 'live' or ext in ('.csv', '.tsv'):
        df = pd.read_csv(filepath, header=1) # salta riga metadata
        cols_lower = {c.lower(): c for c in df.columns}
        t7_col = next((cols_lower[k] for k in cols_lower if 't7' in k), None)
        t8_col = next((cols_lower[k] for k in cols_lower if 't8' in k), None)
        
        if t7_col and t8_col:
            data = df[[t7_col, t8_col]].to_numpy(dtype=np.float64).T
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) < 2:
                raise ValueError("Il file CSV non contiene abbastanza colonne numeriche.")
            data = df[numeric_cols[:2]].to_numpy(dtype=np.float64).T
            
    else:
        raise ValueError(f"Formato file non supportato per {filepath}")
        
    return data

# ============================================================
#  METRICHE STATISTICHE E SPETTRALI
# ============================================================

def calculate_metrics(signal_ch: np.ndarray, fs: float) -> dict:
    """Calcola metriche statistiche ed energia spettrale per bande di frequenza."""
    nperseg = min(len(signal_ch), int(fs))
    freqs, psd = scipy.signal.welch(signal_ch, fs=fs, nperseg=nperseg)
    
    band_powers = {}
    for band_name, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs <= high)
        band_powers[band_name] = float(np.sum(psd[mask]))
        
    metrics = {
        "mean": float(np.mean(signal_ch)),
        "std": float(np.std(signal_ch)),
        "min": float(np.min(signal_ch)),
        "max": float(np.max(signal_ch)),
        "energy": float(np.sum(signal_ch ** 2)),
        "band_powers": band_powers
    }
    return metrics

# ============================================================
#  ELABORAZIONE E MEDIA DELL'INTERO DATASET
# ============================================================

def process_dataset_directory(directory: str, dataset_type: str) -> tuple[dict, dict, int]:
    """Elabora tutti i file validi in una directory e ne restituisce le metriche medie per T7 e T8."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"La cartella {directory} non esiste.")
        
    if dataset_type == 'stew':
        files = glob.glob(os.path.join(directory, "sub*.txt"))
    else: # sam40
        files = glob.glob(os.path.join(directory, "*.mat"))
        
    if not files:
        raise ValueError(f"Nessun file raw trovato in {directory} per il dataset {dataset_type}.")
        
    t7_metrics_list = []
    t8_metrics_list = []
    
    processed_count = 0
    for fp in files:
        try:
            raw_data = load_raw_channels(fp, dataset_type)
            filtered = filter_signal(raw_data, FS)
            
            if filtered.shape[1] < WINDOW_SAMPLES:
                continue
                
            win_t7 = filtered[0, :WINDOW_SAMPLES]
            win_t8 = filtered[1, :WINDOW_SAMPLES]
            
            t7_metrics_list.append(calculate_metrics(win_t7, FS))
            t8_metrics_list.append(calculate_metrics(win_t8, FS))
            processed_count += 1
        except Exception:
            # Salta silenziosamente i file corrotti/non coerenti
            continue
            
    if processed_count == 0:
        raise ValueError(f"Nessun file è stato elaborato con successo in {directory}.")
        
    # Calcola la media di ciascuna metrica
    def average_metrics(metrics_list):
        avg = {
            "mean": float(np.mean([m["mean"] for m in metrics_list])),
            "std": float(np.mean([m["std"] for m in metrics_list])),
            "min": float(np.mean([m["min"] for m in metrics_list])),
            "max": float(np.mean([m["max"] for m in metrics_list])),
            "energy": float(np.mean([m["energy"] for m in metrics_list])),
            "band_powers": {}
        }
        for band in BANDS:
            avg["band_powers"][band] = float(np.mean([m["band_powers"][band] for m in metrics_list]))
        return avg

    return average_metrics(t7_metrics_list), average_metrics(t8_metrics_list), processed_count

def print_metrics_comparison_three(ch_name: str, stew_m: dict, sam40_m: dict, live_m: dict, n_stew: int, n_sam: int):
    """Stampa il confronto diretto a 3 vie: Medie di STEW vs Medie di SAM40 vs Live."""
    print(f"\n================================================================================")
    print(f" CONFRONTO CANALE: {ch_name}")
    print(f"================================================================================")
    print(f" Metrica               | STEW (Media su {n_stew:2d} file) | SAM40 (Media su {n_sam:2d} file) | Live Data (MN8)")
    print(f"--------------------------------------------------------------------------------")
    print(f" Media (Mean)          | {stew_m['mean']:20.6f} | {sam40_m['mean']:20.6f} | {live_m['mean']:20.6f}")
    print(f" Dev. Std (Std)        | {stew_m['std']:20.6f} | {sam40_m['std']:20.6f} | {live_m['std']:20.6f}")
    print(f" Minimo (Min)          | {stew_m['min']:20.6f} | {sam40_m['min']:20.6f} | {live_m['min']:20.6f}")
    print(f" Massimo (Max)         | {stew_m['max']:20.6f} | {sam40_m['max']:20.6f} | {live_m['max']:20.6f}")
    print(f" Energia (Energy)      | {stew_m['energy']:20.6f} | {sam40_m['energy']:20.6f} | {live_m['energy']:20.6f}")
    print(f"--------------------------------------------------------------------------------")
    print(f" Potenza Bande Frequenza (PSD Welch media):")
    for band in BANDS:
        p_st = stew_m['band_powers'][band]
        p_sa = sam40_m['band_powers'][band]
        p_lv = live_m['band_powers'][band]
        print(f"   - {band:<17} | {p_st:20.6f} | {p_sa:20.6f} | {p_lv:20.6f}")

# ============================================================
#  MAIN
# ============================================================

def main():
    print("=" * 96)
    print("        EEG DOMAIN SHIFT DIAGNOSTIC TOOL (STEW DATASET vs SAM40 DATASET vs LIVE)")
    print("=" * 96)
    print(f"Cartella STEW Raw: {DIR_STEW}")
    print(f"Cartella SAM40 Raw: {DIR_SAM40}")
    print(f"File Live Raw    : {FILE_LIVE}")
    print("\n[INFO] Caricamento, filtraggio ed elaborazione in corso per tutti i file...")
    
    try:
        # Elabora l'intero dataset STEW
        stew_t7_avg, stew_t8_avg, n_stew = process_dataset_directory(DIR_STEW, 'stew')
        print(f"[SUCCESS] Elaborati {n_stew} file per il dataset STEW.")
        
        # Elabora l'intero dataset SAM40
        sam40_t7_avg, sam40_t8_avg, n_sam = process_dataset_directory(DIR_SAM40, 'sam40')
        print(f"[SUCCESS] Elaborati {n_sam} file per il dataset SAM40.")
        
        # Carica ed elabora il singolo file Live
        live_raw = load_raw_channels(FILE_LIVE, 'live')
        live_filtered = filter_signal(live_raw, FS)
        
        if live_filtered.shape[1] < WINDOW_SAMPLES:
            raise ValueError(f"Il file live ha meno campioni della finestra richiesta ({WINDOW_SAMPLES}).")
            
        live_win_t7 = live_filtered[0, :WINDOW_SAMPLES]
        live_win_t8 = live_filtered[1, :WINDOW_SAMPLES]
        
        metrics_lv_t7 = calculate_metrics(live_win_t7, FS)
        metrics_lv_t8 = calculate_metrics(live_win_t8, FS)
        
        # Stampa i confronti a 3 vie con le medie dei dataset
        print_metrics_comparison_three("T7 (Canale 1)", stew_t7_avg, sam40_t7_avg, metrics_lv_t7, n_stew, n_sam)
        print_metrics_comparison_three("T8 (Canale 2)", stew_t8_avg, sam40_t8_avg, metrics_lv_t8, n_stew, n_sam)
        
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Errore durante l'elaborazione: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
