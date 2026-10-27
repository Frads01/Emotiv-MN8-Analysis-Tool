"""Batch execution runner across all recording directories in RECORDS/."""

import glob
import os
import re
import shutil
import subprocess
import sys
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed
import tkinter as tk
from tkinter import filedialog

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")
MAX_WORKERS = 1 #min(3, os.cpu_count() or 1)



def _list_records(records_dir):
    """Scan and list valid subject recording directories matching 'Sub<ID>'."""
    if not os.path.isdir(records_dir):
        return []

    from modules.processing.data_loader import DataManager
    notes = DataManager.parse_notes()
    rec_map = notes.get('rec_map', {})

    # Filter for directories matching 'Sub' followed by subject ID
    valid_name = re.compile(r"^Sub\d+")

    records = []
    for d in sorted(os.listdir(records_dir)):
        p = os.path.join(records_dir, d)
        if not (os.path.isdir(p) and valid_name.match(d)):
            continue
        m = re.search(r"Sub(\d+)", d, re.IGNORECASE)
        rec_id = m.group(1) if m else d
        rec_info = rec_map.get(str(rec_id))
        if rec_info and not rec_info.get('is_primary', True):
            continue
        records.append(p)

    return records


def _find_first_pm_file(record_dir):
    """Locate first .pm.bp*.csv file in the target recording directory."""
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp*.csv")))
    return matches[0] if matches else None


def _run(cmd):
    """Execute command silently, returning boolean success."""
    return subprocess.run(
        cmd,
        check=False,
        cwd=os.getcwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _run_with_details(cmd, verbose=False):
    """Execute subprocess and return status with trailing output on failure."""
    if verbose:
        process = subprocess.Popen(
            cmd,
            cwd=os.getcwd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        captured_lines = []
        if process.stdout:
            for line in process.stdout:
                print(line, end="", flush=True)
                captured_lines.append(line)
        process.wait()

        ok = process.returncode == 0
        if ok:
            return True, ""

        clean_lines = [line.strip() for line in captured_lines if line.strip()]
        stream_tail = " | ".join(clean_lines[-3:]) if clean_lines else "nessun dettaglio disponibile"
        return False, f"rc={process.returncode}, output: {stream_tail}"
    else:
        completed = subprocess.run(
            cmd,
            check=False,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            errors="replace",
        )
        ok = completed.returncode == 0
        if ok:
            return True, ""

        stderr_lines = [line.strip() for line in completed.stderr.splitlines() if line.strip()]
        stdout_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]

        stream_tail = " | ".join((stderr_lines or stdout_lines)[-3:]) if (stderr_lines or stdout_lines) else "nessun dettaglio disponibile"
        return False, f"rc={completed.returncode}, output: {stream_tail}"


def _clean_results_dir(results_dir):
    """Purge and recreate results directory."""
    if os.path.isdir(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)
    print(f"[INIT] Pulita cartella RESULTS: {results_dir}")


def _ask_checkpoint_dir():
    """Prompt user with file dialog to select model weights directory."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title="Seleziona la cartella con i pesi/checkpoint",
        initialdir=DEFAULT_CHECKPOINT_DIR if os.path.isdir(DEFAULT_CHECKPOINT_DIR) else os.getcwd(),
    )
    root.destroy()
    return selected or None


import MAIN
from network.inference import preload_checkpoints, run_inference_on_record


def run_main(eeg_file):
    """Run preprocessing module on EEG recording file."""
    try:
        MAIN.main(raw_path_csv=eeg_file)
        return True
    except Exception:
        return False


def run_main_with_details(eeg_file, verbose=False):
    """Run preprocessing module returning status flag and exception detail."""
    try:
        MAIN.main(raw_path_csv=eeg_file)
        return True, ""
    except Exception as e:
        return False, str(e)


def run_inference(record_dir, checkpoint_dir, preloaded_models=None):
    """Run neural inference on recording using preloaded model instances."""
    try:
        run_inference_on_record(record_dir, checkpoint_dir, preloaded_models=preloaded_models, non_interactive=True)
        return True
    except Exception:
        return False


def run_inference_with_details(record_dir, checkpoint_dir, preloaded_models=None, verbose=False):
    """Run neural inference returning status flag and exception detail."""
    try:
        run_inference_on_record(record_dir, checkpoint_dir, preloaded_models=preloaded_models, non_interactive=True)
        return True, ""
    except Exception as e:
        return False, str(e)


def run_validation(record_dir):
    """Stub for recording validation phase."""
    return True


def run_validation_with_details(record_dir, verbose=False):
    """Stub for recording validation phase returning status detail."""
    return True, "validation skipped (commented)"


def save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why):
    """Export analysis configuration and session parameters to text file."""
    try:
        import modules.CONSTANTS as cst
        from datetime import datetime

        save_dir = os.path.join(RESULTS_DIR, rec_name)
        os.makedirs(save_dir, exist_ok=True)
        settings_file = os.path.join(save_dir, "analysis_settings.txt")

        lines = []
        lines.append("=" * 80)
        lines.append(" RIEPILOGO SETTINGS E INFORMAZIONI DI ANALISI ".center(80, "="))
        lines.append("=" * 80)

        # Execution and inference metadata
        lines.append(f"\n{'INFORMAZIONI DI INFERENZA E SESSIONE':^80}")
        lines.append("-" * 80)
        lines.append(f"  Soggetto/Registrazione: {rec_name}")
        lines.append(f"  Percorso EEG:           {eeg_file}")
        lines.append(f"  Cartella Checkpoint:    {checkpoint_dir}")
        lines.append(f"  Data Generazione:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Stato Elaborazione:     {status} ({detail})")
        if why:
            lines.append(f"  Dettagli Errore:        {why}")

        # Acquisition parameters
        lines.append(f"\n{'ACQUISIZIONE E CAMPIONAMENTO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Frequenza campionamento: {cst.SAMPLING_FREQ_HZ} Hz")
        lines.append(f"  Canali EEG: {list(cst.CHANS_ENUM.keys())}")

        # Epoching parameters
        lines.append(f"\n{'EPOCHING':^80}")
        lines.append("-" * 80)
        lines.append(f"  Durata epoca: {cst.EPOCH_SEC} s ({cst.EPOCH_SAMPLES} campioni)")
        lines.append(f"  Step epoca: {cst.STEP_SEC} s ({cst.STEP_SAMPLES} campioni)")
        lines.append(f"  Overlap: {cst.OVERLAP_SEC} s ({cst.OVERLAP_SAMPLES} campioni)")
        lines.append(f"  Soglia reiezione: {cst.REJECT_VOLT_V * 1e6:.1f} µV")

        # Baseline configuration
        lines.append(f"\n{'BASELINE':^80}")
        lines.append("-" * 80)
        lines.append(f"  Tipo baseline: {cst.BASELINE_TYPE.upper()}")
        lines.append(f"  Offset inizio: {cst.BASELINE_START_OFFSET} s")
        lines.append(f"  Offset fine: {cst.BASELINE_END_OFFSET} s")

        # Frequency bands
        lines.append(f"\n{'BANDE DI FREQUENZA':^80}")
        lines.append("-" * 80)
        for band, (low, high) in cst.BANDS.items():
            lines.append(f"  {band:10s}: {low:5.1f} - {high:5.1f} Hz")
        lines.append(f"  Range totale: {cst.FREQ_RANGE[0]} - {cst.FREQ_RANGE[1]} Hz")

        # Band ratios
        lines.append(f"\n{'RATIOS':^80}")
        lines.append("-" * 80)
        for ratio_name, bands in cst.RATIOS.items():
            lines.append(f"  {ratio_name.upper():5s}: {' / '.join(bands)}")

        # Filtering parameters
        lines.append(f"\n{'FILTRAGGIO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Passa-alto: {cst.HIGHPASS_FREQ_HZ} Hz")
        lines.append(f"  Passa-basso: {cst.LOWPASS_FREQ_HZ} Hz")
        lines.append(f"  Notch: {', '.join(map(str, cst.NOTCH_FREQ_HZ))} Hz")

        # Preprocessing configuration
        lines.append(f"\n{'PREPROCESSING':^80}")
        lines.append("-" * 80)
        lines.append(f"  Interpolazione epoche mancanti: {'SÌ' if cst.INTERPOLATE_MISSING_EPOCHS else 'NO'}")
        lines.append(f"  Robust scaling (IQR baseline): SÌ")
        lines.append(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
        if cst.SMOOTH_DATA:
            lines.append(f"    → Metodo: {cst.FILTER_TYPE}")
            lines.append(f"    → Finestra: {cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)")

        # Calculation methods
        lines.append(f"\n{'METODI DI CALCOLO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.GET_RELATIVE_POWER else 'NO'}")
        lines.append(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
        lines.append(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
        lines.append(f"  Variazione con LOG : {'SÌ' if cst.USE_LOG_FOR_VARIATION else 'NO'}")
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except ImportError:
            cuda_available = False
        lines.append(f"  Uso GPU (se disponibile): {'SÌ' if cuda_available else 'NO'}")

        # Cognitive metrics
        lines.append(f"\n{'METRICHE COGNITIVE':^80}")
        lines.append("-" * 80)
        for metric, config in cst.METRICS_CONFIG.items():
            lines.append(f"  {config['label']}:")
            lines.append(f"    Bande: {', '.join(config['bands'])}")
            lines.append(f"    Ratios: {', '.join(config['ratios'])}")

        lines.append("\n" + "="*80 + "\n")

        with open(settings_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"\t[WARN] Impossibile salvare settings_summary: {e}")


def main():
    """Execute batch processing pipeline across all subject recordings."""
    print("\n" + "=" * 70)
    print("ALL_IN_ONE - AUTOMATIC BATCH")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False
    device_name = "GPU" if cuda_available else "CPU"
    print(f"Dispositivo di calcolo (se disponibile): {device_name}")
    print("=" * 70)

    _clean_results_dir(RESULTS_DIR)

    records = _list_records(RECORDS_DIR)
    if not records:
        print(f"[ABORT] Nessuna cartella trovata in: {RECORDS_DIR}")
        return

    checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] Nessuna cartella checkpoint selezionata.")
        return
    if not os.path.isdir(checkpoint_dir):
        print(f"[ABORT] Cartella checkpoint non valida: {checkpoint_dir}")
        return

    print(f"Cartelle RECORDS trovate: {len(records)}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"[PRELOAD] Precaricamento modelli PyTorch in memoria...")
    preloaded_models = preload_checkpoints(checkpoint_dir)
    print(f"[PRELOAD] {len(preloaded_models)} checkpoint caricati con successo.")

    def _process_record(idx, total, record_dir, checkpoint_dir, preloaded_models=None, verbose=False):
        """Worker task executing preprocessing, inference, and validation for a single recording."""
        rec_name = os.path.basename(record_dir)
        rec_pbar = tqdm(total=4, desc=f"[{idx}/{total}] {rec_name}", leave=False) if HAS_TQDM else None

        # Phase 1: Verify EEG file
        if rec_pbar:
            rec_pbar.set_postfix_str("Fase 1/4: Verifica File EEG")
        eeg_file = _find_first_pm_file(record_dir)
        if not eeg_file:
            if rec_pbar:
                rec_pbar.close()
            return idx, rec_name, "SKIP", "no_pm_file", ""
        if rec_pbar:
            rec_pbar.update(1)

        # Phase 2: Preprocessing and epoching (MAIN.py)
        if rec_pbar:
            rec_pbar.set_postfix_str("Fase 2/4: Preprocessing (MAIN.py)")
        ok_main, main_detail = run_main_with_details(eeg_file, verbose=verbose)
        if not ok_main:
            save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, "FAIL", "main", f"main: {main_detail}")
            if rec_pbar:
                rec_pbar.close()
            return idx, rec_name, "FAIL", "main", f"main: {main_detail}"
        if rec_pbar:
            rec_pbar.update(1)

        # Phase 3: Neural network inference
        if rec_pbar:
            rec_pbar.set_postfix_str("Fase 3/4: Inferenza (Network)")
        ok_inf, inf_detail = run_inference_with_details(record_dir, checkpoint_dir, preloaded_models=preloaded_models, verbose=verbose)
        if rec_pbar:
            rec_pbar.update(1)

        # Phase 4: Validation and output export
        if rec_pbar:
            rec_pbar.set_postfix_str("Fase 4/4: Validazione & Salvataggio")
        ok_val, val_detail = run_validation_with_details(record_dir, verbose=verbose)

        if ok_inf and ok_val:
            status, detail = "OK", "all"
            why = ""
        elif not ok_inf and not ok_val:
            status, detail = "FAIL", "inference+validation"
            why = f"inference: {inf_detail}; validation: {val_detail}"
        elif not ok_inf:
            status, detail = "PARTIAL", "inference"
            why = f"inference: {inf_detail}"
        else:
            status, detail = "PARTIAL", "validation"
            why = f"validation: {val_detail}"

        save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why)
        if rec_pbar:
            rec_pbar.update(1)
            rec_pbar.close()

        gc.collect()
        return idx, rec_name, status, detail, why

    report = [None] * len(records)
    pbar = tqdm(records, desc="Elaborazione Registrazioni", unit="rec") if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(_process_record, idx, len(records), record_dir, checkpoint_dir, preloaded_models, verbose=False)
            for idx, record_dir in enumerate(records, start=1)
        ]
        for future in as_completed(futures):
            idx, rec_name, status, detail, why = future.result()
            report[idx - 1] = (rec_name, status, detail, why)
            if pbar:
                pbar.set_postfix_str(f"Ultimo: {rec_name} ({status})")
                pbar.update(1)
            elif not HAS_TQDM:
                print(f"[{idx}/{len(records)}] {rec_name} -> {status}")

    if pbar:
        pbar.close()

    # print("\n" + "=" * 70)
    # print("ESECUZIONE AGGREGAZIONE GLOBALE (Mode 4)")
    # print("=" * 70)
    # ok_g, det_g = _run_with_details([
    #     sys.executable, 
    #     "VALIDATION.py", 
    #     "--mode", "4", 
    #     "--base-dir", RECORDS_DIR,
    #     "--non-interactive"
    # ])
    # if not ok_g:
    #     print(f"[FAIL] Aggregazione globale fallita: {det_g}")
    # else:
    #     print("[OK] Aggregazione globale completata con successo.")

    print("\n" + "=" * 70)
    print("REPORT FINALE")
    print("=" * 70)
    counters = {"OK": 0, "PARTIAL": 0, "FAIL": 0, "SKIP": 0}
    for rec_name, status, detail, why in report:
        counters[status] = counters.get(status, 0) + 1
        print(f"- {rec_name}: {status} ({detail})")
        if why:
            print(f"  -> {why}")
    print("-" * 70)
    print(
        f"Totale: {len(report)} | OK: {counters['OK']} | PARTIAL: {counters['PARTIAL']} | "
        f"FAIL: {counters['FAIL']} | SKIP: {counters['SKIP']}"
    )


if __name__ == "__main__":
    main()
