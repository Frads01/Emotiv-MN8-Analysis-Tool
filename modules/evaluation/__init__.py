"""
modules.evaluation
==================
Evaluation of the NextMind sessions against usability (SUS), behavior and the
EEG cognitive metrics. Entry point: ``EVALUATION.py``.

Analyses (one sheet each in ``RESULTS/evaluation/evaluation.xlsx``):

- ``cases``: worst / average / best subject by Vise duration, plus extra subjects;
- ``comparison``: the cases side by side, differences, cohort percentiles;
- ``correlations``: Spearman families corrected with Holm and FDR;
- ``sound``: Vise 1 vs Vise 2 by background-sound pair;
- ``itr``: Wolpaw information transfer rate;
- ``sus``: SUS usable / learnable sub-scales;
- ``groups``: Vise tertiles and BCI-inefficiency groups;
- ``calibration``: maxConfidence and success along the calibration trials;
- ``predictors``: demographics and NextMind settings;
- ``eeg`` and ``eeg_vs_outcomes``: level, variability and trend of CL/CS/AT inside
  each task, cohort vs selected cases.
"""

from pathlib import Path

from ..logging_utils import info
from .analyses import (
    ANALYSES, EvaluationConfig, calibration_curve, case_comparison, case_selection, correlations,
    eeg_trends, eeg_vs_outcomes, itr, performance_groups, predictors, sound_effect, sus_subscales,
)
from .data import load_cohort, load_eeg_task_stats
from .report import summary_lines, write_workbook

__all__ = ["EvaluationConfig", "ANALYSES", "run_evaluation"]

OUTPUT_DIRNAME = "evaluation"
OUTPUT_FILENAME = "evaluation.xlsx"


def run_evaluation(cfg=None, results_root="RESULTS", records_root="RECORDS", only=None, out_dir=None):
    """Run the evaluation and write the workbook, the subject table and the summary.

    Args:
        cfg: :class:`EvaluationConfig` (defaults when ``None``).
        results_root: the ``RESULTS`` folder.
        records_root: the ``RECORDS`` folder.
        only: names from :data:`ANALYSES` to run (all when ``None``). The cases
            are always selected, since other analyses use them.
        out_dir: output folder (default ``RESULTS/evaluation``).

    Returns:
        Path: the workbook.
    """
    cfg = cfg or EvaluationConfig()
    results_root, records_root = Path(results_root), Path(records_root)
    out_dir = Path(out_dir) if out_dir else results_root / OUTPUT_DIRNAME
    want = set(only or ANALYSES)

    info("Loading cohort data...")
    df, vise, trials, biomarkers = load_cohort(results_root, records_root, cfg)
    info(f"{len(df)} subjects; biomarkers CL={biomarkers[0]}, CS={biomarkers[1]}, AT={biomarkers[2]}")

    sheets = {"cases": case_selection(df, cfg)}
    if "comparison" in want:
        sheets["comparison"] = case_comparison(df, cfg)
    if "correlations" in want:
        sheets["correlations"] = correlations(df, cfg)
    if "sound" in want:
        sheets["sound"] = sound_effect(vise, cfg)
    if "itr" in want:
        sheets["itr"] = itr(df, cfg)
    if "sus" in want:
        sheets["sus"] = sus_subscales(df, cfg)
    if "groups" in want:
        sheets["groups"] = performance_groups(df, cfg)
    if "calibration" in want:
        sheets["calibration"] = calibration_curve(trials, df, cfg)
    if "predictors" in want:
        sheets["predictors"] = predictors(df, cfg)
    if "eeg" in want:
        info("Reading the epoch-level EEG variations...")
        eeg, curves = load_eeg_task_stats(results_root, list(df.index), biomarkers, cfg.n_bins)
        tables, eeg = eeg_trends(eeg, curves, df, cfg)
        sheets["eeg"] = tables
        sheets["eeg_vs_outcomes"] = eeg_vs_outcomes(eeg, df, cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        eeg.to_csv(out_dir / "eeg_task_stats.csv", index=False)
    sheets["subjects"] = [("Subject table", df.reset_index())]

    path = write_workbook(out_dir / OUTPUT_FILENAME, sheets)
    df.to_csv(out_dir / "subject_table.csv")
    lines = summary_lines(df, cfg, sheets)
    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    info(f"Written: {path}")
    return path
