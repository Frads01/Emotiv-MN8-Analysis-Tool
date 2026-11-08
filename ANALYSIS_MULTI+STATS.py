"""Automated multi-subject batch analysis and statistical validation pipeline.

Executes sequential phases:
1. Batch processing via ANALYSIS_MULTI.
2. Subject-level coherence evaluation (VALIDATION Option 2).
3. Global statistical ranking across subjects (VALIDATION Option 3).
4. EEG variations summary export to Excel (VALIDATION Option 5).
5. Group-level summary bar plots exported to PDF in RESULTS/plots (VALIDATION Option 6).
6. Questionnaire data processing and report generation (VALIDATION Option 7).
"""

import sys
import traceback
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
            traceback.print_exc()
            return False, f"{type(e).__name__}: {e} | Log: {buffer.getvalue()[-200:]}"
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
            print(f"\n[CRITICAL ERROR] {e}")

        for w in ws:
            captured_warnings.append(_format_warning(w))

    elapsed = time.perf_counter() - start_time

    if captured_warnings:
        warn_counts = {}
        for w in captured_warnings:
            warn_counts[w] = warn_counts.get(w, 0) + 1
        print("\n--- WARNINGS DETECTED IN PHASE ---")
        for msg, count in warn_counts.items():
            print(f" [WARN x{count}] {msg}")

    print(f"\n[PHASE STATUS] {phase_name}: {status} (Time: {elapsed:.2f}s)")
    plt.close("all")
    gc.collect()

    return {
        "name": phase_name,
        "status": status,
        "elapsed": elapsed,
        "error": err_msg,
        "warnings": captured_warnings,
    }


def main(force=False):
    """Execute end-to-end multi-subject analysis and validation phases."""
    total_start = time.perf_counter()
    print("\n" + "#" * 80)
    print(" MULTI-SUBJECT ANALYSIS AND STATISTICAL PIPELINE ".center(80, "#"))
    print(f" Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Weights: {WEIGHTS_DIR} ".center(80, "#"))
    print("#" * 80)

    phase_reports = []

    # Phase 1: Batch processing (ANALYSIS_MULTI)
    p1 = _run_phase("PHASE 1/6: BATCH PIPELINE (ANALYSIS_MULTI)", ANALYSIS_MULTI.main, force=force)
    phase_reports.append(p1)

    # Phase 2: Subject-level evaluation (VALIDATION Option 2)
    import VALIDATION
    p2 = _run_phase("PHASE 2/6: PER-SUBJECT EVALUATION (VALIDATION OPTION 2)", VALIDATION.run_subject_evaluation)
    phase_reports.append(p2)

    # Phase 3: Global statistical ranking across subjects (VALIDATION Option 3)
    p3 = _run_phase("PHASE 3/6: GLOBAL STATISTICAL AGGREGATION (VALIDATION OPTION 3)", VALIDATION.run_global_evaluation)
    phase_reports.append(p3)

    # Phase 4: EEG variations summary export to Excel (VALIDATION Option 5)
    p4 = _run_phase("PHASE 4/6: EEG VARIATIONS SUMMARY EXCEL (VALIDATION OPTION 5)", VALIDATION.run_variation_evaluation)
    phase_reports.append(p4)

    # Phase 5: Group-level summary bar plots PDF export (VALIDATION Option 6)
    p5 = _run_phase("PHASE 5/6: GROUP SUMMARY PLOTS PDF (VALIDATION OPTION 6)", VALIDATION.export_all_summary_plots)
    phase_reports.append(p5)

    # Phase 6: Questionnaire data summary (VALIDATION Option 7)
    p6 = _run_phase("PHASE 6/6: QUESTIONNAIRE DATA SUMMARY (VALIDATION OPTION 7)", VALIDATION.run_questionnaire_summary)
    phase_reports.append(p6)

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 80)
    print(" FINAL PIPELINE EXECUTION SUMMARY ".center(80, "="))
    print("=" * 80)
    for p in phase_reports:
        mark = "[OK]" if p["status"] == "OK" else "[FAIL]"
        warn_str = f" | {len(p['warnings'])} warnings" if p["warnings"] else ""
        print(f" {mark} {p['name']}: {p['status']} ({p['elapsed']:.2f}s){warn_str}")
        if p["error"]:
            print(f"      -> Error: {p['error']}")
    print("-" * 80)
    print(f" Total Time: {total_elapsed:.2f}s | End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-subject analysis and statistical pipeline.")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all subject records.")
    args = parser.parse_args()
    main(force=args.force)
