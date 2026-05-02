"""Esegue MAIN.py -> network/inference.py -> VALIDATION_SINGLE.py su tutte le cartelle in RECORDS/."""

import glob
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import tkinter as tk
from tkinter import filedialog

RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "Pre-Trained Weights")
MAX_WORKERS = 4


def _list_records(records_dir):
    if not os.path.isdir(records_dir):
        return []

    # Considera solo cartelle che iniziano con "Sub" + numero soggetto.
    # Esempi validi: Sub39, Sub39_TEST, Sub52_...
    valid_name = re.compile(r"^Sub\d+")

    return sorted(
        os.path.join(records_dir, d)
        for d in os.listdir(records_dir)
        if os.path.isdir(os.path.join(records_dir, d)) and valid_name.match(d)
    )


def _find_first_pm_file(record_dir):
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp.csv")))
    return matches[0] if matches else None


def _run(cmd):
    return subprocess.run(
        cmd,
        check=False,
        cwd=os.getcwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _run_with_details(cmd):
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

    if stderr_lines:
        stream_name = "stderr"
        stream_tail = " | ".join(stderr_lines[-3:])
    elif stdout_lines:
        stream_name = "stdout"
        stream_tail = " | ".join(stdout_lines[-3:])
    else:
        stream_name = "output"
        stream_tail = "nessun dettaglio disponibile"

    detail = f"rc={completed.returncode}, {stream_name}: {stream_tail}"
    return False, detail


def _clean_results_dir(results_dir):
    # Pulisce solo la cartella RESULTS senza toccare RECORDS.
    if os.path.isdir(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)
    print(f"[INIT] Pulita cartella RESULTS: {results_dir}")


def _ask_checkpoint_dir():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title="Seleziona la cartella con i pesi/checkpoint",
        initialdir=DEFAULT_CHECKPOINT_DIR if os.path.isdir(DEFAULT_CHECKPOINT_DIR) else os.getcwd(),
    )
    root.destroy()
    return selected or None


def run_main(eeg_file):
    return _run([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_main_with_details(eeg_file):
    return _run_with_details([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_inference(eeg_file, checkpoint_dir):
    return _run([
        sys.executable,
        "network/inference.py",
        "--eeg-path",
        eeg_file,
        "--checkpoint-dir",
        checkpoint_dir,
        "--non-interactive",
    ])


def run_inference_with_details(eeg_file, checkpoint_dir):
    return _run_with_details([
        sys.executable,
        "network/inference.py",
        "--eeg-path",
        eeg_file,
        "--checkpoint-dir",
        checkpoint_dir,
        "--non-interactive",
    ])


def run_validation(record_dir):
    ok1 = _run([
        sys.executable,
        "VALIDATION.py",
        "--mode",
        "1",
        "--base-dir",
        record_dir,
    ])
    if not ok1: return False
    
    return _run([
        sys.executable,
        "VALIDATION.py",
        "--mode",
        "2",
        "--base-dir",
        record_dir,
    ])


def run_validation_with_details(record_dir):
    ok1, det1 = _run_with_details([
        sys.executable,
        "VALIDATION.py",
        "--mode",
        "1",
        "--base-dir",
        record_dir,
        "--non-interactive",
    ])
    if not ok1:
        return False, f"mode1: {det1}"
        
    ok2, det2 = _run_with_details([
        sys.executable,
        "VALIDATION.py",
        "--mode",
        "2",
        "--base-dir",
        record_dir,
        "--non-interactive",
    ])
    if not ok2:
        return False, f"mode2: {det2}"
        
    return True, "mode 1 and 2 OK"


def main():
    print("\n" + "=" * 70)
    print("ALL_IN_ONE - AUTOMATIC BATCH")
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

    def _process_record(idx, total, record_dir, checkpoint_dir):
        rec_name = os.path.basename(record_dir)
        print(f"[START {idx}/{total}] {rec_name}")

        eeg_file = _find_first_pm_file(record_dir)
        if not eeg_file:
            print(f"\t[DONE  {idx}/{total}] {rec_name} -> SKIP (no_pm_file)")
            return idx, rec_name, "SKIP", "no_pm_file", ""

        ok_main, main_detail = run_main_with_details(eeg_file)
        if not ok_main:
            print(f"\t[DONE  {idx}/{total}] {rec_name} -> FAIL (main)")
            print(f"\t  [WHY] main -> {main_detail}")
            return idx, rec_name, "FAIL", "main", f"main: {main_detail}"

        ok_inf, inf_detail = run_inference_with_details(eeg_file, checkpoint_dir)
        ok_val, val_detail = run_validation_with_details(record_dir)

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

        print(f"\t[DONE  {idx}/{total}] {rec_name} -> {status} ({detail})")
        if status in ("PARTIAL", "FAIL"):
            print(f"\t  [WHY] {why}")
        return idx, rec_name, status, detail, why

    report = [None] * len(records)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(_process_record, idx, len(records), record_dir, checkpoint_dir)
            for idx, record_dir in enumerate(records, start=1)
        ]
        for future in as_completed(futures):
            idx, rec_name, status, detail, why = future.result()
            report[idx - 1] = (rec_name, status, detail, why)

    print("\n" + "=" * 70)
    print("ESECUZIONE AGGREGAZIONE GLOBALE (Mode 4)")
    print("=" * 70)
    ok_g, det_g = _run_with_details([
        sys.executable, 
        "VALIDATION.py", 
        "--mode", "4", 
        "--base-dir", RECORDS_DIR,
        "--non-interactive"
    ])
    if not ok_g:
        print(f"[FAIL] Aggregazione globale fallita: {det_g}")
    else:
        print("[OK] Aggregazione globale completata con successo.")
        # Sposta la cartella GLOBAL_VALIDATION prodotta dentro RESULTS
        src_global = os.path.join(os.getcwd(), "GLOBAL_VALIDATION")
        dst_global = os.path.join(RESULTS_DIR, "global_validation")
        if os.path.isdir(src_global):
            if os.path.isdir(dst_global):
                shutil.rmtree(dst_global)
            shutil.move(src_global, dst_global)
            print(f"[INFO] Risultati aggregati salvati in: {dst_global}")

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
