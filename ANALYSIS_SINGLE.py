"""Single-recording analysis runner.

Executes sequential pipeline: MAIN.py -> network/inference.py -> VALIDATION.py (Mode 1 & 2).
"""

import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog
from modules.analysis_cli import ask_checkpoint_folder
from modules.analysis_cli import find_first_pm_file as _find_first_pm_file

# Default paths
RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")


def _run_with_details(cmd):
    """Execute subprocess command and return exit status with stderr/stdout tail on failure."""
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
    """Prompt user with file dialog to select recording directory."""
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
    """Ask the user for the model weights folder (see modules/analysis_cli.py)."""
    return ask_checkpoint_folder(DEFAULT_CHECKPOINT_DIR)


def run_main_with_details(eeg_file):
    """Execute preprocessing pipeline via MAIN.py."""
    return _run_with_details([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_inference_with_details(record_dir, checkpoint_dir):
    """Execute neural inference via network/inference.py."""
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
    """Execute validation and plotting via VALIDATION.py (Modes 1 and 2)."""
    # Mode 1: Metric computation and fitting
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

    # Mode 2: Plotting results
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
    """Coordinate single recording processing across preprocessing, inference, and validation."""
    print("\n" + "=" * 70)
    print("RECORD_FULL_ANALYSIS - SINGLE RECORD")
    print("=" * 70)

    # Input selection
    record_dir = _ask_record_dir()
    if not record_dir:
        print("[ABORT] No recording folder selected.")
        return
    if not os.path.isdir(record_dir):
        print(f"[ABORT] Invalid folder: {record_dir}")
        return

    checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] No checkpoint folder selected.")
        return

    rec_name = os.path.basename(record_dir)
    print(f"\n[START] Processing recording: {rec_name}")

    eeg_file = _find_first_pm_file(record_dir)
    if not eeg_file:
        print(f"[FAIL] No .pm.bp.csv or .pm.bp.fe.csv file found in: {record_dir}")
        return

    # Pipeline execution
    print("\n[1/3] Preprocessing (MAIN.py)...")
    ok_main, main_det = run_main_with_details(eeg_file)
    if not ok_main:
        print(f"[FAIL] Error in MAIN.py: {main_det}")
        return
    print("[OK] Preprocessing completed.")

    print("\n[2/3] Inference (inference.py)...")
    ok_inf, inf_det = run_inference_with_details(record_dir, checkpoint_dir)
    if not ok_inf:
        print(f"[FAIL] Error in inference.py: {inf_det}")
    else:
        print("[OK] Inference completed.")

    print("\n[3/3] Validation and plotting (VALIDATION.py)...")
    ok_val, val_det = run_validation_with_details(record_dir)
    if not ok_val:
        print(f"[FAIL] Error in VALIDATION.py: {val_det}")
    else:
        print("[OK] Validation completed.")

    # Final summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)
    status = "OK" if ok_main and ok_inf and ok_val else "PARTIAL"
    print(f"Subject: {rec_name}")
    print(f"Final status: {status}")
    
    if not ok_inf:
        print(f"[NOTICE] The inference did not complete correctly: {inf_det}")
    if not ok_val:
        print(f"[NOTICE] The validation did not complete correctly: {val_det}")


if __name__ == "__main__":
    main()
