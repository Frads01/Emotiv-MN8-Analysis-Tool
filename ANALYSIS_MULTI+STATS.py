"""Automated multi-subject batch analysis and statistical validation pipeline.

One run gives every result of the project. Sequential phases:
1. Batch processing via ANALYSIS_MULTI.
2. Subject-level coherence evaluation (VALIDATION per-subject evaluation).
3. Global ranking across subjects (VALIDATION global evaluation).
4. Questionnaire data processing (VALIDATION questionnaire data).
5. NextMind settings (VALIDATION NextMind settings).

Phases 2-5 are ``modules.validation.phases.run_validation_phases``. Not run:
the VALIDATION comparison curves (an interactive window).
"""

import sys
import os
import time
from datetime import datetime

# Add current directory to sys.path to ensure correct imports
sys.path.insert(0, os.getcwd())

import ANALYSIS_MULTI
from modules.validation.phases import (print_phase_summary, run_validation_phases, run_phase,
                                         validation_phases)

# Monkey-patch ANALYSIS_MULTI weights selection to avoid Tkinter popup
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "network", "weights", "final_weights")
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

    # The validation phases
    phase_reports += run_validation_phases(first_phase=2, total_phases=total)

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
