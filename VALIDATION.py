"""
VALIDATION.py
=============
Entrypoint orchestrator for the statistical validation and comparison pipeline.
Dispatches operations to modular subpackages in modules/validation/.

Operations:
  1 -- Show comparison curves (interactive UI)
  2 -- Per-subject evaluation (cosine, Spearman, Euclidean, DTW)
  3 -- Global evaluation (closest B*, Wilcoxon + Holm, Friedman)
  4 -- Run per-subject and global evaluation (2+3)
  5 -- Summary of changes/trends (EEG variations.xlsx and variation_summary.xlsx)
  6 -- Print summary plots (multi-tab dashboard & vector PDF export)
  7 -- Print questionnaire data (demographics, NASA-TLX, SUS, GEQ)
  8 -- Print NextMind settings (parameter selection summary & frequency distribution)
  9 -- Summary of extreme/outlier subjects (assembly time, errors, calibration maxConfidence, cognitive peaks)
 10 -- Single subject summary (all stats, tables and plots for one subject -> RESULTS/SINGLE_SUMMARY/{SubXXX})
  0 -- Exit
"""

import os
import sys
import argparse
from pathlib import Path

# Threading optimizations for NumPy / BLAS / MKL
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
    export_all_summary_plots,
    run_questionnaire_summary,
    run_nextmind_settings_summary,
    run_subject_extremes_summary,
    run_single_subject_summary,
    list_available_subjects,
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
        choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
    )
    parser.add_argument("--base-dir", default=None)
    parser.add_argument(
        "--subject", default=None,
        help="Subject for option 10: 'Sub146', '146', the full recording folder name, or a path",
    )
    parser.add_argument(
        "--no-plots", dest="single_plots", action="store_false", default=True,
        help="Option 10: skip the per-subject plot PDFs",
    )
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument(
        "--show-norm", dest="show_norm", action="store_true", default=None,
        help="Display normalized curves (_norm.csv files)",
    )
    parser.add_argument(
        "--raw", dest="show_norm", action="store_false",
        help="Display raw curves (not _norm.csv files)",
    )
    args = parser.parse_args()

    mode_alias = {
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4",
        "5": "5",
        "6": "6",
        "7": "7",
        "8": "8",
        "9": "9",
        "10": "10",
    }

    print("=" * 60)
    print("  STATISTICAL ANALYSIS AND VALIDATION")
    print("=" * 60)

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
            print("  8 -- Print NextMind settings")
            print("  9 -- Summary of extreme/outlier subjects")
            print(" ---")
            print(" 10 -- Single subject summary")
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

        if scelta not in ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10'):
            print("Invalid choice.")
            continue

        if scelta == '1':
            if args.non_interactive:
                print("  [SKIP] Option 1 not supported in --non-interactive")
                break
            base_dir = args.base_dir
            if not base_dir:
                sessions = []
                for parent_folder in ['RECORDS', 'RESULTS']:
                    p_dir = os.path.join(os.getcwd(), parent_folder)
                    if not os.path.isdir(p_dir):
                        continue
                    for d in sorted(os.listdir(p_dir)):
                        if d.startswith('Sub') and d not in IGNORE_RECORDINGS:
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

            show_norm = True if args.show_norm is None else args.show_norm
            run_plot_curve_comparison(base_dir, show_norm=show_norm)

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
                export_all_summary_plots()
            else:
                run_summary_plots()
        elif scelta == '7':
            run_questionnaire_summary()
        elif scelta == '8':
            run_nextmind_settings_summary()
        elif scelta == '9':
            run_subject_extremes_summary()
        elif scelta == '10':
            subject_token = args.subject
            args.subject = None

            if not subject_token:
                if args.non_interactive:
                    print("  [SKIP] Option 10 requires --subject in --non-interactive mode")
                    break

                subjects = list_available_subjects()
                print("\n[OPTION 10] Single subject summary")
                if not subjects:
                    print("No subject recordings found in RESULTS.")
                    continue

                print("Available subjects:")
                for idx, (s_short, s_folder) in enumerate(subjects, 1):
                    print(f"  {idx:>2} -- {s_folder}")
                print("  ---")
                print("   0 -- Cancel and return to menu\n")

                user_pick = input("Choose subject [default 1, or type Sub id]: ").strip()
                if not user_pick:
                    user_pick = "1"
                if user_pick.lower() in ('0', 'q', 'exit', 'annulla', 'cancel'):
                    print("Returning to menu.")
                    continue
                subject_token = user_pick
                if user_pick.isdigit():
                    s_idx = int(user_pick) - 1
                    if 0 <= s_idx < len(subjects):
                        # Small numbers are list positions; anything else is a subject id
                        subject_token = subjects[s_idx][1]

            run_single_subject_summary(subject_token, export_plots=args.single_plots)

        if args.non_interactive:
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
