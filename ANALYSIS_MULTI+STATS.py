"""Automated multi-subject batch analysis and statistical validation pipeline.

One run gives every result of the project. Sequential phases:
1. Batch processing via ANALYSIS_MULTI.
2. Subject-level coherence evaluation (VALIDATION Option 2).
3. Global statistical ranking across subjects (VALIDATION Option 3).
4. EEG variations summary and trends: variations.xlsx, variation_summary.xlsx,
   trends.xlsx (VALIDATION Options 5 and 12).
5. Group-level summary bar plots exported to PDF in RESULTS/plots (VALIDATION Option 6).
6. Questionnaire data processing and report generation (VALIDATION Option 7).
7. NextMind settings (VALIDATION Option 8).
8. Subject summary, subject_summary.xlsx (VALIDATION Option 9).

Phases 2-8 are ``modules.validation.full_run.run_full_validation``, which
VALIDATION option 11 runs on its own (without the batch analysis). Not run:
VALIDATION option 1 (an interactive window) and option 10 (one subject at a
time, from the VALIDATION menu).
"""

import sys
import os
import time
from datetime import datetime

# Add current directory to sys.path to ensure correct imports
sys.path.insert(0, os.getcwd())

import ANALYSIS_MULTI
from modules.validation.full_run import (print_phase_summary, run_full_validation, run_phase,
                                         validation_phases)

# Monkey-patch ANALYSIS_MULTI weights selection to avoid Tkinter popup
WEIGHTS_DIR = r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\network\weights\final_weights"
ANALYSIS_MULTI._ask_checkpoint_dir = lambda: WEIGHTS_DIR


def main(force=False, max_workers=None):
    """Execute end-to-end multi-subject analysis and validation phases."""
    total_start = time.perf_counter()
    print("\n" + "#" * 80)
    print(" MULTI-SUBJECT ANALYSIS AND STATISTICAL PIPELINE ".center(80, "#"))
    print(f" Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Weights: {WEIGHTS_DIR} ".center(80, "#"))
    print("#" * 80)

    total = 1 + len(validation_phases())

    # Phase 1: Batch processing (ANALYSIS_MULTI)
    phase_reports = [run_phase(f"PHASE 1/{total}: BATCH PIPELINE (ANALYSIS_MULTI)", ANALYSIS_MULTI.main,
                               force=force, max_workers=max_workers)]

    # Phases 2-8: the whole validation (same as VALIDATION option 11)
    phase_reports += run_full_validation(first_phase=2, total_phases=total)

    print_phase_summary(phase_reports, time.perf_counter() - total_start,
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-subject analysis and statistical pipeline.")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all subject records.")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"Recordings processed at the same time (default: {ANALYSIS_MULTI.MAX_WORKERS}). "
                             "Lower it if Windows reports WinError 1455 (paging file too small).")
    args = parser.parse_args()
    main(force=args.force, max_workers=args.workers)
