"""Analizza una singola registrazione selezionata tramite interfaccia grafica.

Basato su ALL_IN_ONE.py, adattato per il processamento di una singola cartella.
Esegue: MAIN.py -> network/inference.py -> VALIDATION.py (Mode 1 & 2).
"""

import glob
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog

# Percorsi di default
RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")


def _find_first_pm_file(record_dir):
    """Trova il primo file .pm.bp.csv nella cartella indicata."""
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp*.csv")))
    return matches[0] if matches else None


def _run_with_details(cmd):
    """Esegue un comando e restituisce l'esito con dettagli in caso di errore."""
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


def _ask_record_dir():
    """Apre una finestra di dialogo per selezionare la cartella della registrazione."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title="Seleziona la cartella della registrazione (es. Sub39)",
        initialdir=RECORDS_DIR if os.path.isdir(RECORDS_DIR) else os.getcwd(),
    )
    root.destroy()
    return selected or None


def _ask_checkpoint_dir():
    """Apre una finestra di dialogo per selezionare la cartella dei pesi."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title="Seleziona la cartella con i pesi/checkpoint",
        initialdir=DEFAULT_CHECKPOINT_DIR if os.path.isdir(DEFAULT_CHECKPOINT_DIR) else os.getcwd(),
    )
    root.destroy()
    return selected or None


def run_main_with_details(eeg_file):
    """Esegue la pipeline di preprocessing (MAIN.py)."""
    return _run_with_details([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_inference_with_details(record_dir, checkpoint_dir):
    """Esegue l'inferenza tramite rete neurale."""
    return _run_with_details([
        sys.executable,
        "network/inference.py",
        "--record-dir",
        record_dir,
        "--checkpoint-dir",
        checkpoint_dir,
        "--non-interactive",
    ])


def run_validation_with_details(record_dir):
    """Esegue la validazione e il plotting (VALIDATION.py Mode 1 e 2)."""
    # Mode 1: Calcolo metriche e fit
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

    # Mode 2: Plotting risultati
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

    return True, "validazione completata"


def main():
    """
    Gestisce l'analisi di una singola registrazione: chiede le cartelle di input
    e lancia in sequenza MAIN.py, inference.py e VALIDATION.py.
    """
    print("\n" + "=" * 70)
    print("RECORD_FULL_ANALYSIS - SINGLE RECORD")
    print("=" * 70)

    # Selezione input
    record_dir = _ask_record_dir()
    if not record_dir:
        print("[ABORT] Nessuna cartella registrazione selezionata.")
        return
    if not os.path.isdir(record_dir):
        print(f"[ABORT] Cartella non valida: {record_dir}")
        return

    checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] Nessuna cartella checkpoint selezionata.")
        return

    rec_name = os.path.basename(record_dir)
    print(f"\n[START] Elaborazione registrazione: {rec_name}")

    eeg_file = _find_first_pm_file(record_dir)
    if not eeg_file:
        print(f"[FAIL] Nessun file .pm.bp.csv o .pm.bp.fe.csv trovato in: {record_dir}")
        return

    # Esecuzione pipeline
    print("\n[1/3] Preprocessing (MAIN.py)...")
    ok_main, main_det = run_main_with_details(eeg_file)
    if not ok_main:
        print(f"[FAIL] Errore in MAIN.py: {main_det}")
        return
    print("[OK] Preprocessing completato.")

    print("\n[2/3] Inferenza (inference.py)...")
    ok_inf, inf_det = run_inference_with_details(record_dir, checkpoint_dir)
    if not ok_inf:
        print(f"[FAIL] Errore in inference.py: {inf_det}")
    else:
        print("[OK] Inferenza completata.")

    print("\n[3/3] Validazione e Plotting (VALIDATION.py)...")
    ok_val, val_det = run_validation_with_details(record_dir)
    if not ok_val:
        print(f"[FAIL] Errore in VALIDATION.py: {val_det}")
    else:
        print("[OK] Validazione completata.")

    # Report finale
    print("\n" + "=" * 70)
    print("ANALISI COMPLETATA")
    print("=" * 70)
    status = "OK" if ok_main and ok_inf and ok_val else "PARZIALE"
    print(f"Soggetto: {rec_name}")
    print(f"Status finale: {status}")
    
    if not ok_inf:
        print(f"[NOTIFIC] L'inferenza non è stata completata correttamente: {inf_det}")
    if not ok_val:
        print(f"[NOTIFIC] La validazione non è stata completata correttamente: {val_det}")


if __name__ == "__main__":
    main()
