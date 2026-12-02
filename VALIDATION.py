"""
VALIDATION.py
=============
Entrypoint orchestrator for the statistical validation and comparison pipeline.
Dispatches operations to modular subpackages in modules/validation/.

Operations:
  1 -- Show comparison curves (interactive UI)
  2 -- Per-subject evaluation (cosine, Spearman, Euclidean, DTW)
  3 -- Global evaluation (closest B* by mean rank)
  4 -- Questionnaire data (demographics, NASA-TLX, SUS)
  5 -- NextMind settings (parameter selection summary & frequency distribution)
  6 -- Performance data performances.xlsx (response times, errors, calibration and Vise Challenge results)
  0 -- Exit
# >>> full

Full version (the numbers of the menu below):
  3 -- Global evaluation (closest B*, Wilcoxon + Holm, Friedman)
  4 -- Run per-subject and global evaluation (2+3)
  5 -- Summary of changes/trends (EEG variations_<n>.xlsx, variation_summary.xlsx and trends.xlsx)
  6 -- Print summary plots (multi-tab dashboard & vector PDF export)
  7 -- Print questionnaire data (demographics, NASA-TLX, SUS)
  8 -- Print NextMind settings (parameter selection summary & frequency distribution)
  9 -- Subject summary workbook subject_summary.xlsx (cognitive tests, calibrations, Vise Challenge, SUS, correlations)
 10 -- Single subject summary (all stats, tables and plots of one or more subjects -> RESULTS/{SubXXX_hhmmss_YYmmDD})
 11 -- Full validation (2, 3, 5+12, 6 headless, 7, 8, 9: the validation phases of ANALYSIS_MULTI+STATS)
 12 -- Trends workbook trends.xlsx (biomarker trends inside each task, levels from calibration to Vise; also written by 5)
 13 -- Performance data performances.xlsx (response times, errors, calibration and Vise Challenge results)
# <<< full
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
    run_questionnaire_summary,
    run_nextmind_settings_summary,
    run_performance_summary,
    _select_folder,
    BASE_DIR,
)

#: The menu: ``(key, operation, text)``, in order; ``None`` prints a separator.
MENU = [
    ("1", "curves", "Show comparison curves"),
    ("2", "subject", "Per-subject evaluation"),
    ("3", "global", "Global evaluation"),
    None,
    ("4", "forms", "Print questionnaire data"),
    ("5", "nextmind", "Print NextMind settings"),
    ("6", "performance", "Performance data (performances.xlsx)"),
    None,
]
# >>> full
from modules.validation import (
    run_variation_evaluation,
    run_summary_plots,
    export_all_summary_plots,
    run_subject_summary,
    run_trends_summary,
    run_single_subject_summary,
    list_available_subjects,
)

MENU = [
    ("1", "curves", "Show comparison curves"),
    ("2", "subject", "Per-subject evaluation"),
    ("3", "global", "Global evaluation"),
    None,
    ("4", "subject+global", "Run per-subject and global evaluation (2+3)"),
    None,
    ("5", "variations", "Summary of changes/trends"),
    ("6", "summary_plots", "Print summary plots"),
    ("7", "forms", "Print questionnaire data"),
    ("8", "nextmind", "Print NextMind settings"),
    ("9", "subject_summary", "Subject summary (subject_summary.xlsx)"),
    None,
    ("10", "single", "Single subject summary"),
    ("11", "all", "Full validation (everything except 1 and 10, as in ANALYSIS_MULTI+STATS)"),
    ("12", "trends", "Trends workbook (trends.xlsx)"),
    ("13", "performance", "Performance data (performances.xlsx)"),
    None,
]
# <<< full

#: Operation of every menu key.
ACTIONS = {item[0]: item[1] for item in MENU if item}

# >>> full
import re

#: Words that select every subject in option 10.
ALL_SUBJECTS_WORDS = ("all",)


def _option10_subjects(tokens, subjects):
    """The subjects chosen for option 10.

    Args:
        tokens: what the user gave, one item per subject: a position in the
            list (``1``, ``2`` ...), a range of positions (``2-5``), a subject
            id (``Sub146``, ``146``), a recording folder name or a path;
            ``all`` selects every subject. Positions and ranges
            work as in the PLOTTER prompt.
        subjects: ``list_available_subjects()``, the ``(short id, folder)`` pairs.

    Returns:
        list[str]: the subjects to process, in the given order, without repeats.
    """
    out = []
    for token in tokens:
        token = str(token).strip()
        if not token:
            continue
        if token.lower() in ALL_SUBJECTS_WORDS:
            picked = [folder for _, folder in subjects]
        elif re.fullmatch(r"\d+-\d+", token):
            first, last = (int(x) for x in token.split("-"))
            picked = [subjects[i - 1][1] for i in range(first, last + 1) if 1 <= i <= len(subjects)]
        elif token.isdigit() and 1 <= int(token) <= len(subjects):
            # Small numbers are list positions; anything else is a subject id
            picked = [subjects[int(token) - 1][1]]
        else:
            picked = [token]
        out += [p for p in picked if p not in out]
    return out

# <<< full

def main():
    """
    Main CLI and interactive entrypoint for statistical validation and curve inspection.
    """
    parser = argparse.ArgumentParser(description="Statistical validation analysis and EEG curves inspection")
    parser.add_argument(
        "--mode", default=None,
        choices=list(ACTIONS),
    )
    parser.add_argument("--base-dir", default=None)
    # >>> full
    parser.add_argument(
        "--subject", nargs="+", default=None,
        help="Option 10: one or more subjects ('Sub146', '146', the full recording folder name "
             "or a path), or 'all' for every subject in RESULTS",
    )
    parser.add_argument(
        "--no-plots", dest="single_plots", action="store_false", default=True,
        help="Option 10: skip the per-subject plot PDFs",
    )
    # <<< full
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

    print("=" * 60)
    print("  STATISTICAL ANALYSIS AND VALIDATION")
    print("=" * 60)

    while True:
        if not args.non_interactive:
            print("\nAvailable operations:")
            for item in MENU:
                print(" ---" if item is None else f" {item[0]:>2} -- {item[2]}")
            print("  0 -- Exit\n")

        if args.mode:
            choice = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive:
                break
            choice = input("Choose operation [default 1]: ").strip().lower() or "1"

        if choice == '0':
            print("Exiting...")
            break

        if choice not in ACTIONS:
            print("Invalid choice.")
            continue
        action = ACTIONS[choice]

        if action == "curves":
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
                        if d.startswith('Sub'):
                            full_d = os.path.join(p_dir, d)
                            if os.path.isdir(full_d) and not d.startswith('.') and not d.startswith('__') and d.lower() != 'validation':
                                if d not in [s[0] for s in sessions]:
                                    sessions.append((d, full_d))

                print("\n[OPTION 1] Show comparison curves")
                if sessions:
                    print("Available sessions:")
                    for idx, (s_name, _s_path) in enumerate(sessions, 1):
                        print(f"  {idx:>2} -- {s_name}")
                    print("  ---")
                    print("   s -- Browse folder (File Explorer / GUI)")
                    print("   0 -- Cancel and return to menu\n")

                    user_pick = input("Choose session [default 1, or 's' to browse]: ").strip().lower()
                    if not user_pick:
                        user_pick = "1"
                    if user_pick in ('0', 'q', 'exit', 'cancel'):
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

        elif action == "subject":
            run_subject_evaluation()
        elif action == "global":
            run_global_evaluation()
        elif action == "forms":
            run_questionnaire_summary()
        elif action == "nextmind":
            run_nextmind_settings_summary()
        elif action == "performance":
            run_performance_summary()
        # >>> full
        elif action == "subject+global":
            run_subject_evaluation()
            run_global_evaluation()
        elif action == "variations":
            run_variation_evaluation()
            run_trends_summary()
        elif action == "summary_plots":
            if args.non_interactive:
                export_all_summary_plots()
            else:
                run_summary_plots()
        elif action == "subject_summary":
            run_subject_summary()
        elif action == "single":
            subject_tokens = args.subject
            args.subject = None
            subjects = list_available_subjects()

            if not subject_tokens:
                if args.non_interactive:
                    print("  [SKIP] Option 10 requires --subject in --non-interactive mode")
                    break

                print("\n[OPTION 10] Single subject summary")
                if not subjects:
                    print("No subject recordings found in RESULTS.")
                    continue

                print("Available subjects:")
                for idx, (_s_short, s_folder) in enumerate(subjects, 1):
                    print(f"  {idx:>2} -- {s_folder}")
                print("  ---")
                print("   all -- Every subject")
                print("     0 -- Cancel and return to menu\n")

                user_pick = input("Choose one or more subjects (e.g. 1,4,7 or 2-5 or Sub146) "
                                  "[default 1; 'all' for every subject]: ").strip()
                if not user_pick:
                    user_pick = "1"
                if user_pick.lower() in ('0', 'q', 'exit', 'cancel'):
                    print("Returning to menu.")
                    continue
                subject_tokens = user_pick.replace(",", " ").split()

            chosen = _option10_subjects(subject_tokens, subjects)
            failed = []
            for n, subject_token in enumerate(chosen, 1):
                if len(chosen) > 1:
                    print(f"\n[OPTION 10] Subject {n}/{len(chosen)}: {subject_token}")
                try:
                    if run_single_subject_summary(subject_token, export_plots=args.single_plots) is None:
                        failed.append(subject_token)
                except Exception as e:
                    # One subject that fails does not stop the others
                    print(f"  [ERROR] {subject_token}: {e}")
                    failed.append(subject_token)
            if len(chosen) > 1:
                print(f"\n[OPTION 10] Done: {len(chosen) - len(failed)}/{len(chosen)} subjects"
                      + (f"; failed: {', '.join(failed)}" if failed else ""))
        elif action == "all":
            import time
            from datetime import datetime
            from modules.validation.phases import print_phase_summary, run_validation_phases
            t0 = time.perf_counter()
            reports = run_validation_phases()
            print_phase_summary(reports, time.perf_counter() - t0, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        elif action == "trends":
            run_trends_summary()
        # <<< full

        if args.non_interactive:
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
