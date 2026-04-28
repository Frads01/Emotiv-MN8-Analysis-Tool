import unittest
import numpy as np
import pandas as pd
import modules.CONSTANTS as cst
import modules.metrics.utils as metrics_utils
from contextlib import contextmanager

@contextmanager
def _override_constants(**kwargs):
    old_vals = {}
    for key, value in kwargs.items():
        if hasattr(cst, key):
            old_vals[key] = getattr(cst, key)
        setattr(cst, key, value)
    try:
        yield
    finally:
        for key, value in old_vals.items():
            setattr(cst, key, value)

class TestClippingLogic(unittest.TestCase):
    def setUp(self):
        self.bands_by_metric = {"load": ["theta", "alpha"]}
        self.ratios_by_metric = {"load": ["tli"]}
        
        # Mock data with negative variations
        self.all_task_metrics = {
            "task1": {
                "load": [
                    {
                        "variations": {
                            "bp": {"theta": {"T7": -10.0, "T8": 20.0, "avg": 5.0},
                                   "alpha": {"T7": 5.0, "T8": -5.0, "avg": 0.0}},
                            "ratio": {"tli": {"T7": -1.0, "T8": 1.0, "avg": 0.0}}
                        },
                        "pm": {
                            "stress": {"raw_var": -15.0, "emo_scaled": 0.5},
                            "attention": {"raw_var": 10.0, "emo_scaled": 0.8}
                        }
                    },
                    {
                        "variations": {
                            "bp": {"theta": {"T7": 10.0, "T8": 30.0, "avg": 20.0},
                                   "alpha": {"T7": 15.0, "T8": 5.0, "avg": 10.0}},
                            "ratio": {"tli": {"T7": 2.0, "T8": 2.0, "avg": 2.0}}
                        },
                        "pm": {
                            "stress": {"raw_var": 25.0, "emo_scaled": 0.6},
                            "attention": {"raw_var": 30.0, "emo_scaled": 0.9}
                        }
                    }
                ]
            }
        }

    def test_global_baseline_clipping(self):
        # Test direct clipping function
        processed = metrics_utils.global_baseline_clipping(
            all_task_metrics=self.all_task_metrics,
            bands_by_metric=self.bands_by_metric,
            ratios_by_metric=self.ratios_by_metric
        )
        
        epoch0 = processed["task1"]["load"][0]
        # Check EEG BP
        self.assertEqual(epoch0["variations"]["bp"]["theta"]["T7"], 0.0)
        self.assertEqual(epoch0["variations"]["bp"]["alpha"]["T8"], 0.0)
        # Check EEG Ratio
        self.assertEqual(epoch0["variations"]["ratio"]["tli"]["T7"], 0.0)
        # Check PM
        self.assertEqual(epoch0["pm"]["stress"]["raw_var"], 0.0)
        self.assertEqual(epoch0["pm"]["attention"]["raw_var"], 10.0)

    def test_pipeline_with_clipping(self):
        with _override_constants(CLIP_DATA=True, WINSORIZE=False, SMOOTH_DATA=False, NORM_TYPE="minmax"):
            processed, ranges = metrics_utils.apply_global_processing_pipeline(
                all_task_metrics=self.all_task_metrics,
                bands_by_metric=self.bands_by_metric,
                ratios_by_metric=self.ratios_by_metric
            )
            
            epoch0 = processed["task1"]["load"][0]
            # Verify clipping happened in pipeline
            self.assertEqual(epoch0["variations"]["bp"]["theta"]["T7"], 0.0)
            self.assertEqual(epoch0["pm"]["stress"]["raw_var"], 0.0)
            
            # Verify normalization (scaled field for PM)
            # For stress: raw_var values after clipping are [0.0, 25.0]. 
            # Plus the 0.0 added in global_normalization pool.
            # Min=0.0, Max=25.0. 
            # epoch0 stress scaled should be (0.0 - 0.0) / 25.0 = 0.0
            self.assertAlmostEqual(epoch0["pm"]["stress"]["scaled"], 0.0)
            
            epoch1 = processed["task1"]["load"][1]
            # epoch1 stress scaled should be (25.0 - 0.0) / 25.0 = 1.0
            self.assertAlmostEqual(epoch1["pm"]["stress"]["scaled"], 1.0)

    def test_normalize_baseline_reference_with_clipping(self):
        # When CLIP_DATA is True, normalize_baseline_reference should map 0.0 to baseline_norm
        baseline_bp_stats = {"T7": {"theta": {"median": 100.0}}}
        baseline_ratio_stats = {"T7": {"tli": {"median": 0.5}}}
        baseline_pm_stats = {"stress": {"median": 0.4}}
        
        global_ranges = {
            ("load", "bp", "theta", "T7"): (0.0, 100.0),
            ("pm", "stress"): (0.0, 1.0)
        }
        
        with _override_constants(CLIP_DATA=True, NORM_TYPE="minmax"):
            bl_ref = metrics_utils.normalize_baseline_reference(
                baseline_bp_stats=baseline_bp_stats,
                baseline_ratio_stats=baseline_ratio_stats,
                baseline_pm_stats=baseline_pm_stats,
                global_ranges=global_ranges,
                bands_by_metric=self.bands_by_metric,
                ratios_by_metric=self.ratios_by_metric
            )
            
            # EEG: baseline_norm is 0.0 normalized in (0.0, 100.0) -> 0.0
            self.assertAlmostEqual(bl_ref["bp"]["load"]["theta"]["T7"]["baseline_norm"], 0.0)
            
            # PM: baseline_norm is 0.4 (raw_bl) normalized in (0.0, 1.0) -> 0.4
            self.assertAlmostEqual(bl_ref["pm"]["stress"]["baseline_norm"], 0.4)

if __name__ == "__main__":
    unittest.main()
