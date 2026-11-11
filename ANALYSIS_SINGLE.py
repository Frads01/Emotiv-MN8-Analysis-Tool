"""Single-recording analysis runner.

Executes sequential pipeline: MAIN.py (analysis and neural inference) -> VALIDATION.py (Mode 1 & 2).
"""

import os
import re
import subprocess
from collections import deque
import sys
import tkinter as tk
from tkinter import filedialog
from modules.analysis_cli import ask_checkpoint_folder
from modules.analysis_cli import find_first_pm_file as _find_first_pm_file

# Default paths
RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")


# Progress lines of MAIN.py: "[   12.3s] [STAGE] message"
_PROGRESS_LINE = re.compile(r"^\[\s*\d+\.\d+s\] \[")


def _run_with_details(cmd):
    """Execute subprocess command and return exit status with the output tail on failure.

    The output of the command is captured, except for the progress lines of
    MAIN.py, which are shown as they arrive so the console is not silent for
    minutes. Standard error is merged into standard output.
    """
    process = subprocess.Popen(
        cmd,
        cwd=os.getcwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    last_lines = deque(maxlen=3)
    for line in process.stdout:
        line = line.strip()
        if not line:
            continue
        last_lines.append(line)
        if _PROGRESS_LINE.match(line):
            print(f"    {line}", flush=True)
    returncode = process.wait()
    if returncode == 0:
        return True, ""

    tail = " | ".join(last_lines) if last_lines else "nessun dettaglio disponibile"
    return False, f"rc={returncode}, output: {tail}"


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


def run_main_with_details(eeg_file, checkpoint_dir):
    """Execute preprocessing and neural inference via MAIN.py.

    MAIN.py runs the inference itself and merges its predictions into the
    metric files, so there is no separate inference step.
    """
    return _run_with_details([
        sys.executable, "MAIN.py",
        "--raw-path", eeg_file,
        "--checkpoint-dir", checkpoint_dir,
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
    print("\n[1/2] Preprocessing and inference (MAIN.py)...")
    ok_main, main_det = run_main_with_details(eeg_file, checkpoint_dir)
    if not ok_main:
        print(f"[FAIL] Error in MAIN.py: {main_det}")
        return
    print("[OK] Preprocessing and inference completed.")

    print("\n[2/2] Validation and plotting (VALIDATION.py)...")
    ok_val, val_det = run_validation_with_details(record_dir)
    if not ok_val:
        print(f"[FAIL] Error in VALIDATION.py: {val_det}")
    else:
        print("[OK] Validation completed.")

    # Final summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)
    status = "OK" if ok_main and ok_val else "PARTIAL"
    print(f"Subject: {rec_name}")
    print(f"Final status: {status}")

    if not ok_val:
        print(f"[NOTICE] The validation did not complete correctly: {val_det}")


if __name__ == "__main__":
    main()
