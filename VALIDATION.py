"""
VALIDATION.py
=============
Statistical analysis, EEG signal validation, and cross-modal comparison module
supporting Emotiv Performance Metrics and neural network models (TSception).

Lightweight CLI and interactive entrypoint orchestrating modular operations
implemented in `modules.validation`:
1 -- Show comparison curves (curve_comparison.py)
2 -- Per-subject evaluation (subject_evaluation.py)
3 -- Global evaluation (global_evaluation.py)
4 -- Run per-subject and global evaluation (2+3)
5 -- Summary of changes/trends (variation_evaluation.py)
6 -- Print summary plots (summary_plots.py)
7 -- Print questionnaire data (questionnaire_summary.py)

Generated outputs (RESULTS/):
- RESULTS/validation/per_subject.xlsx: Per-subject metrics and initial summary_stats sheet (Option 2).
- RESULTS/validation/global.xlsx: Closest candidates, Wilcoxon tests, Friedman analysis, and legend (Option 3).
- RESULTS/{sub}/report.xlsx: Per-subject task report for closest biomarkers (Option 5).
- RESULTS/{sub}/report_closest_group.xlsx: Per-subject task report for closest group competitors (Option 5).
- RESULTS/global_report.xlsx: Aggregated group-level report across all subjects for closest biomarkers (Option 5).
- RESULTS/plots_summary/: Exported summary bar plots PDF (Option 6).
- RESULTS/forms/forms_summary.xlsx: Consolidated pre/post questionnaires workbook (Option 7).
- RESULTS/forms/*.pdf: Vector PDF plots for demographics, NASA-TLX, SUS, and GEQ (Option 7).
"""

import os
import sys
import argparse
from pathlib import Path

# Limit thread pools to prevent memory/thread exhaustion
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

# Ensure repository root is on sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.validation import (
    run_plot_curve_comparison,
    run_subject_evaluation,
    run_global_evaluation,
    run_variation_evaluation,
    run_summary_plots,
    run_questionnaire_summary,
    run_coherence_evaluation,
    run_global_metric_ranking,
    _find_subject_records_dir,
    _build_subject_workbook,
    build_global_report,
    _select_folder,
    _get_recordings_root,
    _resolve_results_root_dir,
    BASE_DIR,
    RESULTS_DIR,
    VALIDATION_DIR,
    IGNORE_RECORDINGS,
    TASKS,
    TARGET_CANDIDATES,
    EVALUATION_MODE,
)


def main():
    """
    Main CLI and interactive entrypoint for statistical validation and curve inspection.
    """
    parser = argparse.ArgumentParser(description="Statistical validation analysis and EEG curves inspection")
    parser.add_argument(
        "--mode", default=None,
        choices=["1", "2", "3", "4", "5", "6", "7"],
    )
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  STATISTICAL ANALYSIS AND VALIDATION")
    print("=" * 60)

    mode_alias = {
        "exit": "0"
    }

    while True:
        if not args.non_interactive:
            print("\nAvailable operations:")
            print("  1 -- Show comparison curves")
            print("  2 -- Per-subject evaluation")
            print("  3 -- Global evaluation")
            print(" ---")
            print("  4 -- Run per-subject and global evaluation (2+3)")
            print(" ---")
            print("  5 -- Summary of changes/trends")
            print("  6 -- Print summary plots")
            print("  7 -- Print questionnaire data")
            print(" ---")
            print("  0 -- Exit\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive:
                break
            scelta = input("Choose operation [default 1]: ").strip().lower() or "1"

        scelta = mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Exiting...")
            break

        if scelta not in ('1', '2', '3', '4', '5', '6', '7'):
            print("Invalid choice.")
            continue

        if scelta == '1':
            if args.non_interactive:
                print("  [SKIP] Option 1 not supported in --non-interactive")
                break
            base_dir = args.base_dir
            if not base_dir:
                sessions = []
                for p_dir in [os.path.join(os.getcwd(), 'RESULTS'), os.path.join(os.getcwd(), 'RECORDS')]:
                    if os.path.isdir(p_dir):
                        for d in sorted(os.listdir(p_dir)):
                            full_d = os.path.join(p_dir, d)
                            if os.path.isdir(full_d) and not d.startswith('.') and not d.startswith('__') and d.lower() != 'validation':
                                if d not in [s[0] for s in sessions]:
                                    sessions.append((d, full_d))

                print("\n[OPTION 1] Show comparison curves")
                if sessions:
                    print("Available sessions:")
                    for idx, (s_name, s_path) in enumerate(sessions, 1):
                        print(f"  {idx:>2} -- {s_name}")
                    print("  ---")
                    print("   s -- Browse folder (File Explorer / GUI)")
                    print("   0 -- Cancel and return to menu\n")

                    user_pick = input("Choose session [default 1, or 's' to browse]: ").strip().lower()
                    if not user_pick:
                        user_pick = "1"
                    if user_pick in ('0', 'q', 'exit', 'annulla', 'cancel'):
                        print("Returning to menu.")
                        continue
                    elif user_pick == 's':
                        base_dir = _select_folder("Select session folder (RECORDS or RESULTS)")
                    else:
                        try:
                            s_idx = int(user_pick) - 1
                            if 0 <= s_idx < len(sessions):
                                base_dir = sessions[s_idx][1]
                            else:
                                print(f"Invalid index {user_pick}.")
                                continue
                        except ValueError:
                            if os.path.isdir(user_pick):
                                base_dir = user_pick
                            else:
                                print(f"Option or path '{user_pick}' not recognized.")
                                continue
                else:
                    base_dir = _select_folder("Select session folder (RECORDS or RESULTS)")

            if not base_dir:
                print("Selection canceled, returning to menu.")
                continue

            if args.non_interactive:
                print("  [SKIP] Option 1 not supported in --non-interactive")
            else:
                run_plot_curve_comparison(base_dir)

        elif scelta == '2':
            run_subject_evaluation()
        elif scelta == '3':
            run_global_evaluation()
        elif scelta == '4':
            run_subject_evaluation()
            run_global_evaluation()
        elif scelta == '5':
            run_variation_evaluation()
        elif scelta == '6':
            if args.non_interactive:
                print("  [SKIP] Option 6 not supported in --non-interactive")
            else:
                run_summary_plots()
        elif scelta == '7':
            run_questionnaire_summary()

        if args.non_interactive:
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
