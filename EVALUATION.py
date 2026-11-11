"""
EVALUATION.py
=============
Evaluation of the NextMind sessions: worst / average / best case, SUS,
correlations with Holm/FDR, sound effect, ITR, SUS sub-scales, performance
groups, calibration learning curve, demographic predictors and the EEG
cognitive metrics (CL/CS/AT) of the selected subjects.

Reads the outputs of the pipeline (``RESULTS/subject_extremes_summary.xlsx``,
regenerated if missing, and the per-task variations) and writes
``RESULTS/evaluation/evaluation.xlsx``, ``subject_table.csv``,
``eeg_task_stats.csv`` and ``summary.txt``.

Examples::

    python EVALUATION.py
    python EVALUATION.py --vise mean --average multivariate
    python EVALUATION.py --extra Sub147 Sub146 Sub123
    python EVALUATION.py --only cases comparison correlations
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.evaluation import ANALYSES, EvaluationConfig, run_evaluation  # noqa: E402


def main():
    d = EvaluationConfig()
    p = argparse.ArgumentParser(description="NextMind / SUS / EEG evaluation")
    p.add_argument("--vise", choices=["first", "mean"], default=d.vise,
                   help="Vise sessions used: first only (default) or mean of the sessions")
    p.add_argument("--average", choices=["duration", "multivariate"], default=d.average_method,
                   help="How the average case is chosen (default: closest to the mean Vise duration)")
    p.add_argument("--extra", nargs="*", default=list(d.extra_subjects), metavar="SubXXX",
                   help=f"Extra subjects to profile next to the cases (default: {' '.join(d.extra_subjects)})")
    p.add_argument("--subjects", nargs="*", default=[], metavar="SubXXX",
                   help="Restrict the evaluation to these subjects (default: all)")
    p.add_argument("--only", nargs="*", choices=ANALYSES, default=None, help="Run only these analyses")
    p.add_argument("--vise-targets", type=int, default=d.vise_targets, help="Targets N for the Vise ITR")
    p.add_argument("--inefficiency", type=float, default=d.bci_inefficiency_pct,
                   help="Calibration success (%% of all trials) below which a subject is BCI-inefficient")
    p.add_argument("--results", default=str(BASE_DIR / "RESULTS"))
    p.add_argument("--records", default=str(BASE_DIR / "RECORDS"))
    p.add_argument("--out", default=None, help="Output folder (default RESULTS/evaluation)")
    a = p.parse_args()

    norm = lambda s: s if s.startswith("Sub") else f"Sub{s}"  # noqa: E731
    cfg = EvaluationConfig(vise=a.vise, average_method=a.average, extra_subjects=tuple(map(norm, a.extra)),
                           subjects=tuple(map(norm, a.subjects)), vise_targets=a.vise_targets,
                           bci_inefficiency_pct=a.inefficiency)
    print("=" * 60 + "\n  NEXTMIND / SUS / EEG EVALUATION\n" + "=" * 60)
    run_evaluation(cfg, a.results, a.records, only=a.only, out_dir=a.out)


if __name__ == "__main__":
    main()
