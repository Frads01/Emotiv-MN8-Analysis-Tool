"""Whole validation pipeline in one run (VALIDATION option 11).

The same validation phases that ``ANALYSIS_MULTI+STATS.py`` runs after the
batch analysis, on the subjects already in ``RESULTS``. Together they write
every result of the project:

1. per-subject evaluation (option 2);
2. global evaluation (option 3);
3. summary of changes/trends: ``variations_<n>.xlsx``, ``variation_summary.xlsx``
   and ``trends.xlsx`` (options 5 and 12);
4. group summary plots exported to PDF in ``RESULTS/plots`` (option 6, headless);
5. questionnaire summary (option 7);
6. NextMind settings (option 8);
7. subject summary, ``subject_summary.xlsx`` (option 9).

Left out: option 1 (an interactive window) and option 10 (one subject at a
time, run it from the menu when needed).

Each phase is timed and isolated: an exception or a warning is reported and
the next phase still runs.
"""

import gc
import time
import warnings

import matplotlib.pyplot as plt


def run_phase(phase_name, phase_func, *args, **kwargs):
    """Run one phase with timing, exception isolation and warning capture.

    Returns:
        dict: ``name``, ``status`` (OK / FAIL), ``elapsed`` seconds, ``error``
        message and the list of captured ``warnings``.
    """
    print("\n" + "=" * 80)
    print(f" {phase_name} ".center(80, "="))
    print("=" * 80)
    start_time = time.perf_counter()
    captured = []
    err_msg = None

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            phase_func(*args, **kwargs)
            status = "OK"
        except Exception as e:
            status = "FAIL"
            err_msg = str(e)
            print(f"\n[CRITICAL ERROR] {e}")
        captured = [f"{w.category.__name__}: {w.message}" for w in ws]

    elapsed = time.perf_counter() - start_time
    if captured:
        counts = {}
        for w in captured:
            counts[w] = counts.get(w, 0) + 1
        print("\n--- WARNINGS DETECTED IN PHASE ---")
        for msg, count in counts.items():
            print(f" [WARN x{count}] {msg}")

    print(f"\n[PHASE STATUS] {phase_name}: {status} (Time: {elapsed:.2f}s)")
    plt.close("all")
    gc.collect()
    return {"name": phase_name, "status": status, "elapsed": elapsed, "error": err_msg, "warnings": captured}


def print_phase_summary(phase_reports, total_elapsed, end_time):
    """Print the final OK/FAIL table of a list of ``run_phase`` reports."""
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
    print(f" Total Time: {total_elapsed:.2f}s | End: {end_time}")
    print("=" * 80 + "\n")


def validation_phases():
    """The validation phases as ``(label, function)`` pairs, in run order (fewer in the release)."""
    from . import (
        export_all_summary_plots,
        run_global_evaluation,
        run_nextmind_settings_summary,
        run_questionnaire_summary,
        run_subject_evaluation,
        run_subject_summary,
        run_trends_summary,
        run_variation_evaluation,
    )

    def variations_and_trends():
        """Option 5 as in the menu: variations_<n>.xlsx, variation_summary.xlsx, then trends.xlsx."""
        run_variation_evaluation()
        run_trends_summary()

    from modules.release import RELEASE
    if RELEASE:
        # The release has only options 2, 3, 7 (without PDF) and 8
        return [
            ("PER-SUBJECT EVALUATION (VALIDATION OPTION 2)", run_subject_evaluation),
            ("GLOBAL EVALUATION (VALIDATION OPTION 3)", run_global_evaluation),
            ("QUESTIONNAIRE DATA SUMMARY (VALIDATION OPTION 7)", run_questionnaire_summary),
            ("NEXTMIND SETTINGS (VALIDATION OPTION 8)", run_nextmind_settings_summary),
        ]
    return [
        ("PER-SUBJECT EVALUATION (VALIDATION OPTION 2)", run_subject_evaluation),
        ("GLOBAL STATISTICAL AGGREGATION (VALIDATION OPTION 3)", run_global_evaluation),
        ("EEG VARIATIONS SUMMARY EXCEL AND TRENDS (VALIDATION OPTION 5)", variations_and_trends),
        ("GROUP SUMMARY PLOTS PDF (VALIDATION OPTION 6)", export_all_summary_plots),
        ("QUESTIONNAIRE DATA SUMMARY (VALIDATION OPTION 7)", run_questionnaire_summary),
        ("NEXTMIND SETTINGS (VALIDATION OPTION 8)", run_nextmind_settings_summary),
        ("SUBJECT SUMMARY EXCEL (VALIDATION OPTION 9)", run_subject_summary),
    ]


def run_full_validation(first_phase=1, total_phases=None):
    """Run every validation phase in order and return their reports.

    Args:
        first_phase: number shown for the first phase (``ANALYSIS_MULTI+STATS``
            starts from 2, after its batch phase).
        total_phases: total shown in the phase titles; defaults to the last
            phase number.

    Returns:
        list[dict]: one ``run_phase`` report per phase.
    """
    phases = validation_phases()
    total = total_phases or first_phase + len(phases) - 1
    return [
        run_phase(f"PHASE {first_phase + i}/{total}: {label}", func)
        for i, (label, func) in enumerate(phases)
    ]
