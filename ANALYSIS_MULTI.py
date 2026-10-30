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


def _to_json_compatible(val):
    """Recursively convert objects to JSON-serializable types."""
    import numpy as np
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple, set)):
        return [_to_json_compatible(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_compatible(v) for k, v in val.items()}
    return str(val)


def _get_current_constants():
    """Extract normalized dictionary of uppercase constants from modules.CONSTANTS."""
    import modules.CONSTANTS as cst
    constants = {}
    for attr in dir(cst):
        if attr.isupper() and not attr.startswith('__'):
            val = getattr(cst, attr)
            if callable(val) or type(val).__name__ == 'module':
                continue
            constants[attr] = _to_json_compatible(val)
    return constants


def _get_checkpoint_manifest(checkpoint_dir):
    """Extract metadata (size, mtime) of model checkpoints for caching check."""
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return {}
    manifest = {}
    pt_files = sorted(glob.glob(os.path.join(checkpoint_dir, '**', '*.pt'), recursive=True))
    for fp in pt_files:
        rel = os.path.relpath(fp, checkpoint_dir)
        manifest[rel] = {
            "size": os.path.getsize(fp),
            "mtime": os.path.getmtime(fp),
        }
    return manifest


def save_settings_to_json(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why):
    """Export analysis configuration and session parameters to JSON file."""
    try:
        from datetime import datetime
        import json

        save_dir = os.path.join(RESULTS_DIR, rec_name)
        os.makedirs(save_dir, exist_ok=True)
        settings_file = os.path.join(save_dir, "analysis_settings.json")

        legacy_txt = os.path.join(save_dir, "analysis_settings.txt")
        if os.path.isfile(legacy_txt):
            try:
                os.remove(legacy_txt)
            except OSError:
                pass

        data = {
            "session": {
                "record_name": rec_name,
                "record_dir": os.path.abspath(record_dir) if record_dir else None,
                "eeg_file": os.path.abspath(eeg_file) if eeg_file else None,
                "checkpoint_dir": os.path.abspath(checkpoint_dir) if checkpoint_dir else None,
                "status": status,
                "detail": detail,
                "error": why,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "constants": _get_current_constants(),
            "checkpoints": _get_checkpoint_manifest(checkpoint_dir),
        }

        with open(settings_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"\t[WARN] Impossibile salvare analysis_settings.json: {e}")


save_settings_to_txt = save_settings_to_json


def _is_record_up_to_date(rec_name, checkpoint_dir, current_constants, current_manifest):
    """Verify if subject outputs exist and match current CONSTANTS and checkpoint weights."""
    import json
    from datetime import datetime

    save_dir = os.path.join(RESULTS_DIR, rec_name)
    settings_json = os.path.join(save_dir, "analysis_settings.json")
    settings_txt = os.path.join(save_dir, "analysis_settings.txt")

    # Check key output artifacts
    if not os.path.isdir(save_dir):
        return False
    task_rec = os.path.join(save_dir, "TASK_RECORD")
    if not os.path.isdir(task_rec):
        return False
    if not os.path.isdir(os.path.join(task_rec, "ANALYSIS_RES")):
        return False
    if not os.path.isdir(os.path.join(task_rec, "INFERENCE")):
        return False
    if not any(d.startswith("FULL_RECORD") and os.path.isdir(os.path.join(save_dir, d)) for d in os.listdir(save_dir)):
        return False

    # Migrate legacy txt if json is missing but outputs are intact
    if not os.path.isfile(settings_json) and os.path.isfile(settings_txt):
        try:
            data = {
                "session": {
                    "record_name": rec_name,
                    "record_dir": None,
                    "eeg_file": None,
                    "checkpoint_dir": os.path.abspath(checkpoint_dir) if checkpoint_dir else None,
                    "status": "OK",
                    "detail": "migrated_from_legacy_txt",
                    "error": "",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
                "constants": current_constants,
                "checkpoints": current_manifest,
            }
            with open(settings_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            try:
                os.remove(settings_txt)
            except OSError:
                pass
            return True
        except Exception:
            return False

    if not os.path.isfile(settings_json):
        return False

    try:
        with open(settings_json, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("session", {}).get("status") != "OK":
            return False
        if saved.get("constants") != current_constants:
            return False
        if current_manifest and saved.get("checkpoints") != current_manifest:
            return False
        return True
    except Exception:
        return False


def main(force=False, checkpoint_dir=None):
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

    if force:
        _clean_results_dir(RESULTS_DIR)
    else:
        os.makedirs(RESULTS_DIR, exist_ok=True)

    records = _list_records(RECORDS_DIR)
    if not records:
        print(f"[ABORT] Nessuna cartella trovata in: {RECORDS_DIR}")
        return

    if not checkpoint_dir:
        checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] Nessuna cartella checkpoint selezionata.")
        return
    if not os.path.isdir(checkpoint_dir):
        print(f"[ABORT] Cartella checkpoint non valida: {checkpoint_dir}")
        return

    print(f"Cartelle RECORDS trovate: {len(records)}")
    print(f"Checkpoint dir: {checkpoint_dir}")

    current_constants = _get_current_constants()
    current_manifest = _get_checkpoint_manifest(checkpoint_dir)

    cached_map = {}
    if not force:
        for r in records:
            r_name = os.path.basename(r)
            cached_map[r_name] = _is_record_up_to_date(r_name, checkpoint_dir, current_constants, current_manifest)
    else:
        for r in records:
            cached_map[os.path.basename(r)] = False

    cached_count = sum(1 for v in cached_map.values() if v)
    if cached_count > 0:
        print(f"[CACHE] {cached_count}/{len(records)} registrazioni gia' aggiornate rispetto a CONSTANTS e checkpoint.")

    if cached_count == len(records):
        print("[CACHE] Tutte le registrazioni sono gia' elaborate e coerenti. Nessun ricalcolo necessario.")
        report = [(os.path.basename(r), "OK", "cached", "") for r in records]
        print("\n" + "=" * 70)
        print("REPORT FINALE")
        print("=" * 70)
        for rec_name, status, detail, why in report:
            print(f"- {rec_name}: {status} ({detail})")
        print("-" * 70)
        print(f"Totale: {len(report)} | OK: {len(report)} | PARTIAL: 0 | FAIL: 0 | SKIP: 0")
        return

    print(f"[PRELOAD] Precaricamento modelli PyTorch in memoria...")
    preloaded_models = preload_checkpoints(checkpoint_dir)
    print(f"[PRELOAD] {len(preloaded_models)} checkpoint caricati con successo.")

    def _process_record(idx, total, record_dir, checkpoint_dir, preloaded_models=None, verbose=False):
        """Worker task executing preprocessing, inference, and validation for a single recording."""
        rec_name = os.path.basename(record_dir)
        if cached_map.get(rec_name, False):
            return idx, rec_name, "OK", "cached", ""

        sub_res = os.path.join(RESULTS_DIR, rec_name)
        if os.path.isdir(sub_res):
            shutil.rmtree(sub_res)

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
    import argparse
    parser = argparse.ArgumentParser(description="Multi-subject batch analysis.")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all records.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory containing model checkpoints.")
    args = parser.parse_args()
    main(force=args.force, checkpoint_dir=args.checkpoint_dir)
