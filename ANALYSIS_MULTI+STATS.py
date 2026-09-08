"""Automated multi-subject batch analysis and statistical validation pipeline.

Executes four sequential phases:
1. Batch processing via ANALYSIS_MULTI.
2. Subject-level coherence evaluation (VALIDATION Option 2).
3. Global statistical ranking across subjects (VALIDATION Option 3).
4. EEG variations summary export to Excel (VALIDATION Option 4).
"""

import sys
import os
import gc
import time
import io
import contextlib
import warnings
from datetime import datetime
import matplotlib.pyplot as plt

# Add current directory to sys.path to ensure correct imports
sys.path.insert(0, os.getcwd())

import ANALYSIS_MULTI

# Monkey-patch ANALYSIS_MULTI weights selection to avoid Tkinter popup
WEIGHTS_DIR = r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\network\weights\final_weights"
ANALYSIS_MULTI._ask_checkpoint_dir = lambda: WEIGHTS_DIR

# Silence stdout from MAIN.main in worker threads to prevent console interleaving
_orig_run_main_with_details = ANALYSIS_MULTI.run_main_with_details

def _clean_run_main_with_details(eeg_file, verbose=False):
    """Execute MAIN.main redirecting stdout to buffer unless verbose."""
    if not verbose:
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                import MAIN
                MAIN.main(raw_path_csv=eeg_file)
            return True, ""
        except Exception as e:
            return False, f"{e} | Log: {buffer.getvalue()[-200:]}"
    return _orig_run_main_with_details(eeg_file, verbose=True)

ANALYSIS_MULTI.run_main_with_details = _clean_run_main_with_details


def _format_warning(w):
    """Format warning object as category name and message."""
    return f"{w.category.__name__}: {w.message}"


def _run_phase(phase_name, phase_func, *args, **kwargs):
    """Execute a pipeline phase with timing, exception handling, and warning capture."""
    print("\n" + "=" * 80)
    print(f" {phase_name} ".center(80, "="))
    print("=" * 80)
    start_time = time.perf_counter()
    captured_warnings = []

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            phase_func(*args, **kwargs)
            status = "OK"
            err_msg = None
        except Exception as e:
            status = "FAIL"
            err_msg = str(e)
            print(f"\n[ERRORE CRITICO] {e}")

        for w in ws:
            captured_warnings.append(_format_warning(w))

    elapsed = time.perf_counter() - start_time

    if captured_warnings:
        warn_counts = {}
        for w in captured_warnings:
            warn_counts[w] = warn_counts.get(w, 0) + 1
        print("\n--- WARNING RILEVATI NELLA FASE ---")
        for msg, count in warn_counts.items():
            print(f" [WARN x{count}] {msg}")

    print(f"\n[STATO FASE] {phase_name}: {status} (Tempo: {elapsed:.2f}s)")
    plt.close("all")
    gc.collect()

    return {
        "name": phase_name,
        "status": status,
        "elapsed": elapsed,
        "error": err_msg,
        "warnings": captured_warnings,
    }


def main():
    """Execute end-to-end multi-subject analysis and validation phases."""
    total_start = time.perf_counter()
    print("\n" + "#" * 80)
    print(" PIPELINE DI ANALISI MULTI-SOGGETTO E STATISTICHE ".center(80, "#"))
    print(f" Inizio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Pesi: {WEIGHTS_DIR} ".center(80, "#"))
    print("#" * 80)

    phase_reports = []

    # Phase 1: Batch processing (ANALYSIS_MULTI)
    p1 = _run_phase("FASE 1/4: PIPELINE BATCH (ANALYSIS_MULTI)", ANALYSIS_MULTI.main)
    phase_reports.append(p1)

    # Phase 2: Subject-level coherence evaluation (VALIDATION Option 2)
    import VALIDATION
    p2 = _run_phase("FASE 2/4: VALUTAZIONE COERENZA PER SOGGETTO (VALIDATION OPZ. 2)", VALIDATION.run_coherence_evaluation)
    phase_reports.append(p2)

    # Phase 3: Global statistical ranking across subjects (VALIDATION Option 3)
    p3 = _run_phase("FASE 3/4: AGGREGAZIONE STATISTICA GLOBALE (VALIDATION OPZ. 3)", VALIDATION.run_global_metric_ranking)
    phase_reports.append(p3)

    # Phase 4: EEG variations summary export to Excel (VALIDATION Option 4)
    p4 = _run_phase("FASE 4/4: RIEPILOGO VARIAZIONI EEG EXCEL (VALIDATION OPZ. 4)", VALIDATION.run_variation_evaluation)
    phase_reports.append(p4)

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 80)
    print(" RIEPILOGO FINALE ESECUZIONE PIPELINE ".center(80, "="))
    print("=" * 80)
    for p in phase_reports:
        mark = "[OK]" if p["status"] == "OK" else "[FAIL]"
        warn_str = f" | {len(p['warnings'])} warning" if p["warnings"] else ""
        print(f" {mark} {p['name']}: {p['status']} ({p['elapsed']:.2f}s){warn_str}")
        if p["error"]:
            print(f"      -> Errore: {p['error']}")
    print("-" * 80)
    print(f" Tempo Totale: {total_elapsed:.2f}s | Fine: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

