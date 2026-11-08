"""
``apply_global_processing_pipeline`` non liscia piu` le metriche (2026-11-06).

Prima la pipeline globale applicava una seconda mediana mobile (``global_smoothing``)
a curve gia` lisciate da ``StdMetrics.calculate_raw_metrics``: in FULL_RECORD lo
smoothing avveniva due volte. Ora i valori raw delle variazioni devono uscire dalla
pipeline identici a come sono entrati; la normalizzazione aggiunge solo le chiavi
``*_norm``.
"""
import copy

import numpy as np

from modules import CONSTANTS as cst
from modules import metrics


def _metric_epochs(values):
    return [
        {
            "epoch_idx": i,
            "start_timestamp": 1000.0 + i * 0.25,
            "start_timestamp_rel": i * 0.25,
            "tmin": i * 0.25,
            "tmax": i * 0.25 + 4.0,
            "variations": {
                "bp": {"theta": {"T7": float(v), "T8": float(-v)}},
                "ratio": {"tli": {"avg": float(v) * 2.0}},
            },
        }
        for i, v in enumerate(values)
    ]


def test_pipeline_leaves_raw_variations_untouched(monkeypatch):
    monkeypatch.setattr(cst, "SMOOTH_DATA", True)
    monkeypatch.setattr(cst, "WINSORIZE", False)
    rng = np.random.default_rng(1)
    vals = rng.standard_normal(200)
    vals[::17] += 25.0  # picchi isolati: una mediana mobile li cancellerebbe
    all_metrics = {"full": {"load": _metric_epochs(vals)}}
    before = copy.deepcopy(all_metrics)

    out, _ = metrics.apply_global_processing_pipeline(
        all_task_metrics=all_metrics,
        bands_by_metric={"load": ["theta"]},
        ratios_by_metric={"load": ["tli"]},
    )

    for e_out, e_in in zip(out["full"]["load"], before["full"]["load"]):
        for kind in ("bp", "ratio"):
            for name, chans in e_in["variations"][kind].items():
                for ch, v in chans.items():
                    assert e_out["variations"][kind][name][ch] == v


def test_global_smoothing_is_no_longer_exported():
    assert not hasattr(metrics, "global_smoothing")
