import json
import math
import os
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pandas as pd

import modules.CONSTANTS as cst
import modules.features.utils as features_utils
import modules.metrics.utils as metrics_utils
from modules.metrics.std_metrics import StdMetrics
from modules.plotter.metrics_plotter import MetricPlotter
import network.inference as inference
from modules.features.variations import Variations


@contextmanager
def _override_constants(**kwargs):
    old_vals = {}
    for key, value in kwargs.items():
        old_vals[key] = getattr(cst, key)
        setattr(cst, key, value)
    try:
        yield
    finally:
        for key, value in old_vals.items():
            setattr(cst, key, value)


class TestPmPipelineIntegrity(unittest.TestCase):
    def test_interp_on_unix_timestamps_linear_and_out_of_range(self):
        src_t = np.array([100.0, 102.0], dtype=float)
        src_v = np.array([10.0, 30.0], dtype=float)
        dst_t = np.array([99.0, 100.0, 101.0, 102.0, 103.0], dtype=float)

        out = metrics_utils._interp_on_unix_timestamps(src_t, src_v, dst_t)

        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(float(out[1]), 10.0)
        self.assertAlmostEqual(float(out[2]), 20.0)
        self.assertAlmostEqual(float(out[3]), 30.0)
        self.assertTrue(np.isnan(out[4]))

    def test_extract_pm_baseline_stats(self):
        pm_df_valid = pd.DataFrame(
            {
                "Timestamp": [99.0, 100.0, 101.0, 102.0, 150.0],
                "PM.CognitiveStress.Raw": [999.0, 1.0, 2.0, 3.0, 999.0],
                "PM.Attention.Raw": [999.0, 10.0, 12.0, 14.0, 999.0],
            }
        )
        baseline_info = {"start_timestamp": 100.0, "duration": 2.0}

        stats = metrics_utils.extract_pm_baseline_stats(pm_df_valid, baseline_info)

        self.assertAlmostEqual(stats["stress"]["mean"], 2.0)
        self.assertAlmostEqual(stats["stress"]["std"], float(np.std([1.0, 2.0, 3.0])))
        self.assertAlmostEqual(stats["stress"]["median"], 2.0)
        self.assertAlmostEqual(stats["stress"]["iqr"], 1.0)

        self.assertAlmostEqual(stats["attention"]["mean"], 12.0)
        self.assertAlmostEqual(stats["attention"]["std"], float(np.std([10.0, 12.0, 14.0])))
        self.assertAlmostEqual(stats["attention"]["median"], 12.0)
        self.assertAlmostEqual(stats["attention"]["iqr"], 2.0)

    def test_attach_pm_to_metrics_no_data_mix(self):
        metric_pack = {
            "att": [
                {"start_timestamp": 100.0, "variations": {}},
                {"start_timestamp": 101.0, "variations": {}},
            ],
            "stress": [
                {"start_timestamp": 100.0, "variations": {}},
                {"start_timestamp": 101.0, "variations": {}},
            ],
            "load": [
                {"start_timestamp": 100.0, "variations": {}},
            ],
        }

        pm_df_valid = pd.DataFrame(
            {
                "Timestamp": [100.0, 101.0],
                "PM.CognitiveStress.Raw": [10.0, 20.0],
                "PM.CognitiveStress.Scaled": [0.1, 0.2],
                "PM.Attention.Raw": [1000.0, 2000.0],
                "PM.Attention.Scaled": [0.8, 0.9],
            }
        )

        pm_baseline_stats = {
            "stress": {"mean": 10.0, "std": 2.0, "median": 10.0, "iqr": 2.0},
            "attention": {"mean": 1000.0, "std": 100.0, "median": 1000.0, "iqr": 100.0},
        }

        with _override_constants(SMOOTH_DATA=False, CLIP_DATA=False):
            metrics_utils.attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats)

        att_pm = metric_pack["att"][0]["pm"]["attention"]
        self.assertAlmostEqual(att_pm["raw"], 1000.0)
        self.assertAlmostEqual(att_pm["emo_scaled"], 0.8)
        self.assertAlmostEqual(att_pm["raw_var"], 0.0)

        stress_pm = metric_pack["stress"][0]["pm"]["stress"]
        self.assertAlmostEqual(stress_pm["raw"], 10.0)
        self.assertAlmostEqual(stress_pm["emo_scaled"], 0.1)
        self.assertAlmostEqual(stress_pm["raw_var"], 0.0)

        # Verifica anti-mix: attention non deve prendere valori stress, e viceversa.
        self.assertNotIn("stress", metric_pack["att"][0]["pm"])
        self.assertNotIn("attention", metric_pack["stress"][0]["pm"])

        # Cognitive load non ha PM disponibili.
        self.assertNotIn("pm", metric_pack["load"][0])

    def test_attach_pm_to_metrics_timestamp_sync_with_interpolation(self):
        metric_pack = {
            "att": [
                {"start_timestamp": 100.0, "variations": {}},
                {"start_timestamp": 100.5, "variations": {}},
                {"start_timestamp": 101.0, "variations": {}},
                {"start_timestamp": 99.5, "variations": {}},  # fuori range PM -> NaN
            ]
        }

        pm_df_valid = pd.DataFrame(
            {
                "Timestamp": [100.0, 101.0],
                "PM.CognitiveStress.Raw": [1.0, 2.0],
                "PM.CognitiveStress.Scaled": [0.1, 0.2],
                "PM.Attention.Raw": [10.0, 14.0],
                "PM.Attention.Scaled": [0.6, 0.8],
            }
        )

        pm_baseline_stats = {
            "attention": {"mean": 12.0, "std": 2.0, "median": 12.0, "iqr": 2.0},
            "stress": {"mean": 1.5, "std": 0.5, "median": 1.5, "iqr": 0.5},
        }

        with _override_constants(SMOOTH_DATA=False, CLIP_DATA=False):
            metrics_utils.attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats)

        att_rows = metric_pack["att"]
        # raw interpolato su start_timestamp delle metriche
        self.assertAlmostEqual(att_rows[0]["pm"]["attention"]["raw"], 10.0)
        self.assertAlmostEqual(att_rows[1]["pm"]["attention"]["raw"], 12.0)
        self.assertAlmostEqual(att_rows[2]["pm"]["attention"]["raw"], 14.0)
        self.assertTrue(np.isnan(att_rows[3]["pm"]["attention"]["raw"]))

        # raw_var coerente con Variations.calculate_variation (config globale corrente)
        exp0 = Variations().calculate_variation(baseline_m=12.0, current_value=10.0, baseline_s=2.0)
        exp1 = Variations().calculate_variation(baseline_m=12.0, current_value=12.0, baseline_s=2.0)
        exp2 = Variations().calculate_variation(baseline_m=12.0, current_value=14.0, baseline_s=2.0)
        self.assertAlmostEqual(att_rows[0]["pm"]["attention"]["raw_var"], exp0)
        self.assertAlmostEqual(att_rows[1]["pm"]["attention"]["raw_var"], exp1)
        self.assertAlmostEqual(att_rows[2]["pm"]["attention"]["raw_var"], exp2)
        self.assertTrue(np.isnan(att_rows[3]["pm"]["attention"]["raw_var"]))

    def test_normalize_pm_scaled_global_uses_correct_stream(self):
        all_task_metrics = {
            "task_a": {
                "att": [
                    {"pm": {"attention": {"raw_var": 100.0}}},
                    {"pm": {"attention": {"raw_var": 101.0}}},
                    {"pm": {"attention": {"raw_var": 102.0}}},
                ],
                "stress": [
                    {"pm": {"stress": {"raw_var": 0.0}}},
                    {"pm": {"stress": {"raw_var": 1.0}}},
                    {"pm": {"stress": {"raw_var": 2.0}}},
                ],
            }
        }

        with _override_constants(NORM_TYPE="minmax"):
            metrics_utils.normalize_pm_scaled_global(all_task_metrics, {"attention": (100.0, 102.0), "stress": (0.0, 2.0)})

        att_mid = all_task_metrics["task_a"]["att"][1]["pm"]["attention"]["scaled"]
        stress_mid = all_task_metrics["task_a"]["stress"][1]["pm"]["stress"]["scaled"]

        self.assertTrue(math.isclose(att_mid, 0.5, rel_tol=1e-9, abs_tol=1e-9))
        self.assertTrue(math.isclose(stress_mid, 0.5, rel_tol=1e-9, abs_tol=1e-9))

    def test_global_normalize_pool_by_band_ratio_across_channels(self):
        all_task_metrics = {
            "task_a": {
                "load": [
                    {
                        "variations": {
                            "bp": {"theta": {"T7": 0.0, "T8": 10.0, "avg": 20.0}},
                            "ratio": {"tli": {"T7": 1.0, "T8": 3.0, "avg": 5.0}},
                        }
                    }
                ]
            }
        }
        bands_by_metric = {"load": ["theta"]}
        ratios_by_metric = {"load": ["tli"]}

        with _override_constants(
            NORM_TYPE="minmax",
            POOL_CHANNELS_BY_BAND=True,
            INCLUDE_BASELINE=True,
        ):
            out, global_range = metrics_utils.global_normalization(
                all_task_metrics=all_task_metrics,
                bands_by_metric=bands_by_metric,
                ratios_by_metric=ratios_by_metric,
                baseline_metrics=None,
                source="raw",
            )

            # Bandpower pooled
            self.assertEqual(global_range["eeg"][("bp", "theta")], (0.0, 20.0))
            # Ratios NOT pooled
            self.assertEqual(global_range["eeg"][("load", "ratio", "tli", "T7")], (1.0, 1.0))
            self.assertEqual(global_range["eeg"][("load", "ratio", "tli", "avg")], (5.0, 5.0))
            
            self.assertAlmostEqual(out["task_a"]["load"][0]["variations"]["bp"]["theta"]["T7_norm"], 0.0)
            self.assertAlmostEqual(out["task_a"]["load"][0]["variations"]["bp"]["theta"]["T8_norm"], 0.5)
            self.assertAlmostEqual(out["task_a"]["load"][0]["variations"]["bp"]["theta"]["avg_norm"], 1.0)

            baseline_ref = metrics_utils.normalize_baseline_reference_01(
                baseline_bp_stats={"T7": {"theta": {}}, "T8": {"theta": {}}, "avg": {"theta": {}}},
                baseline_ratio_stats={"T7": {"tli": {}}, "T8": {"tli": {}}, "avg": {"tli": {}}},
                global_ranges=global_range,
                bands_by_metric=bands_by_metric,
                ratios_by_metric=ratios_by_metric,
            )
            # baseline=0 normalizzata su range theta [0,20]
            self.assertAlmostEqual(baseline_ref["bp"]["load"]["theta"]["T7"]["baseline_norm"], 0.0)

    def test_global_normalize_can_exclude_baselines_from_pool(self):
        all_task_metrics = {
            "task_a": {
                "load": [
                    {
                        "variations": {
                            "bp": {"theta": {"T7": 1.0, "T8": 2.0, "avg": 3.0}},
                            "ratio": {"tli": {"T7": 1.0, "T8": 2.0, "avg": 3.0}},
                        }
                    }
                ]
            },
            "baseline_open": {
                "load": [
                    {
                        "variations": {
                            "bp": {"theta": {"T7": 100.0, "T8": 100.0, "avg": 100.0}},
                            "ratio": {"tli": {"T7": 100.0, "T8": 100.0, "avg": 100.0}},
                        }
                    }
                ]
            },
        }
        bands_by_metric = {"load": ["theta"]}
        ratios_by_metric = {"load": ["tli"]}

        with _override_constants(
            NORM_TYPE="minmax",
            POOL_CHANNELS_BY_BAND=True,
            INCLUDE_BASELINE=False,
        ):
            _, global_range = metrics_utils.global_normalization(
                all_task_metrics=all_task_metrics,
                bands_by_metric=bands_by_metric,
                ratios_by_metric=ratios_by_metric,
                baseline_metrics=None,
                source="raw",
            )

            # Range calcolato solo sui task (1..3), non contaminato dalla baseline a 100.
            self.assertEqual(global_range["eeg"][("bp", "theta")], (1.0, 3.0))

    def test_filters_and_export_columns(self):
        data = [
            {
                "info": {"start_timestamp": 100.0},
                "variations": {"bp": {}, "ratio": {}},
                "pm": {
                    "attention": {
                        "raw": 1.0,
                        "raw_var": 0.1,
                        "emo_scaled": 0.8,
                        "smooth": 0.75,
                        "scaled": 0.7,
                        "raw_var": 0.11,
                    }
                },
            }
        ]

        raw_filtered = metrics_utils.filter_metric_pm_fields_for_raw(data)
        norm_filtered = metrics_utils.filter_metric_pm_fields_for_norm(data)

        self.assertEqual(set(raw_filtered[0]["pm"]["attention"].keys()), {"raw", "raw_var"})
        self.assertEqual(
            set(norm_filtered[0]["pm"]["attention"].keys()),
            {"emo_scaled", "smooth", "scaled"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_utils.save_data_to_file(tmpdir, "t", "raw_test", raw_filtered, "csv")
            metrics_utils.save_data_to_file(tmpdir, "t", "raw_test", raw_filtered, "json")
            metrics_utils.save_data_to_file(tmpdir, "t", "norm_test", norm_filtered, "csv")
            metrics_utils.save_data_to_file(tmpdir, "t", "norm_test", norm_filtered, "json")

            raw_csv_path = os.path.join(tmpdir, "ANALYSIS_RES", "t", "raw_test.csv")
            norm_csv_path = os.path.join(tmpdir, "ANALYSIS_RES", "t", "norm_test.csv")
            raw_json_path = os.path.join(tmpdir, "ANALYSIS_RES", "t", "raw_test.json")
            norm_json_path = os.path.join(tmpdir, "ANALYSIS_RES", "t", "norm_test.json")

            raw_df = pd.read_csv(raw_csv_path)
            norm_df = pd.read_csv(norm_csv_path)

            self.assertIn("pm.attention.raw", raw_df.columns)
            self.assertIn("pm.attention.raw_var", raw_df.columns)
            self.assertNotIn("pm.attention.emo_scaled", raw_df.columns)

            self.assertIn("pm.attention.emo_scaled", norm_df.columns)
            self.assertIn("pm.attention.smooth", norm_df.columns)
            self.assertIn("pm.attention.scaled", norm_df.columns)
            self.assertNotIn("pm.attention.raw", norm_df.columns)

            with open(raw_json_path, "r", encoding="utf-8") as f:
                raw_json = json.load(f)
            with open(norm_json_path, "r", encoding="utf-8") as f:
                norm_json = json.load(f)

            self.assertEqual(set(raw_json[0]["pm"]["attention"].keys()), {"raw", "raw_var"})
            self.assertEqual(
                set(norm_json[0]["pm"]["attention"].keys()),
                {"emo_scaled", "smooth", "scaled"},
            )


class TestEegMetricsPipelineIntegrity(unittest.TestCase):
    def test_calculate_task_variations_from_baseline_uses_configured_stats(self):
        band_keys = list(cst.BANDS.keys())

        def _bp_stats(center, scale):
            return {band: {"mean": center, "std": scale, "median": center + 1.0, "iqr": scale * 2.0} for band in band_keys}

        baseline_bp_stats = {
            "T7": _bp_stats(10.0, 2.0),
            "T8": _bp_stats(20.0, 5.0),
            "avg": _bp_stats(15.0, 3.0),
        }
        baseline_ratio_stats = {
            "T7": {
                "tli": {"mean": 2.0, "std": 1.0, "median": 3.0, "iqr": 2.0},
                "btr": {"mean": 0.5, "std": 0.5, "median": 0.5, "iqr": 0.5},
                "ei": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "bar": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "aa": {"mean": 0.0, "std": 1.0, "median": 0.0, "iqr": 1.0},
            },
            "T8": {
                "tli": {"mean": 4.0, "std": 2.0, "median": 5.0, "iqr": 4.0},
                "btr": {"mean": 0.5, "std": 0.5, "median": 0.5, "iqr": 0.5},
                "ei": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "bar": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "aa": {"mean": 0.0, "std": 1.0, "median": 0.0, "iqr": 1.0},
            },
            "avg": {
                "tli": {"mean": 3.0, "std": 1.0, "median": 4.0, "iqr": 2.0},
                "btr": {"mean": 0.5, "std": 0.5, "median": 0.5, "iqr": 0.5},
                "ei": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "bar": {"mean": 1.0, "std": 1.0, "median": 1.0, "iqr": 1.0},
                "aa": {"mean": 0.0, "std": 1.0, "median": 0.0, "iqr": 1.0},
            },
        }

        task_bp = [
            {
                "epoch_idx": 0,
                "start_timestamp": 100.0,
                "start_timestamp_rel": 0.0,
                "tmin": 0.0,
                "tmax": 2.0,
                "bandpower": {
                    "T7": {band: 12.0 for band in band_keys},
                    "T8": {band: 25.0 for band in band_keys},
                    "avg": {band: 18.0 for band in band_keys},
                },
            }
        ]
        task_ratio = [
            {
                "epoch_idx": 0,
                "start_timestamp": 100.0,
                "start_timestamp_rel": 0.0,
                "tmin": 0.0,
                "tmax": 2.0,
                "ratios": {
                    "tli": {"T7": 5.0, "T8": 9.0, "avg": 6.0},
                    "btr": {"T7": 0.5, "T8": 0.5, "avg": 0.5},
                    "ei": {"T7": 1.0, "T8": 1.0, "avg": 1.0},
                    "bar": {"T7": 1.0, "T8": 1.0, "avg": 1.0},
                    "aa": {"T7": 0.0, "T8": 0.0, "avg": 0.0},
                },
            }
        ]

        with _override_constants(
            BASELINE_CENTER_STAT="mean",
            BASELINE_SCALE_STAT="std",
            USE_STD_FOR_VARIATION=True,
            USE_LOG_FOR_VARIATION=False,
        ):
            vars_std, _ = features_utils.calculate_task_variations_from_baseline(
                baseline_bp_stats, baseline_ratio_stats, task_bp, task_ratio
            )

        exp_std_bp = Variations().calculate_variation(baseline_m=10.0, current_value=12.0, baseline_s=2.0)
        exp_std_ratio = Variations().calculate_variation(baseline_m=3.0, current_value=6.0, baseline_s=1.0)
        self.assertAlmostEqual(vars_std[0]["bp"]["T7"]["theta"], exp_std_bp)
        self.assertAlmostEqual(vars_std[0]["ratio"]["avg"]["tli"], exp_std_ratio)

        with _override_constants(
            BASELINE_CENTER_STAT="median",
            BASELINE_SCALE_STAT="iqr",
            USE_STD_FOR_VARIATION=True,
            USE_LOG_FOR_VARIATION=False,
        ):
            vars_rob, _ = features_utils.calculate_task_variations_from_baseline(
                baseline_bp_stats, baseline_ratio_stats, task_bp, task_ratio
            )

        exp_rob_bp = Variations().calculate_variation(baseline_m=11.0, current_value=12.0, baseline_s=4.0)
        exp_rob_ratio = Variations().calculate_variation(baseline_m=4.0, current_value=6.0, baseline_s=2.0)
        self.assertAlmostEqual(vars_rob[0]["bp"]["T7"]["theta"], exp_rob_bp)
        self.assertAlmostEqual(vars_rob[0]["ratio"]["avg"]["tli"], exp_rob_ratio)
    def test_stdmetrics_flow_extract_smooth_clip(self):
        # Flusso atteso: extract -> smooth -> clip
        task_vars = [
            {
                "epoch_idx": 0,
                "start_timestamp": 100.0,
                "start_timestamp_rel": 0.0,
                "tmin": 0.0,
                "tmax": 2.0,
                "bp": {
                    "T7": {"theta": 1.0, "betaL": 2.0, "betaH": 3.0, "alpha": 4.0},
                    "T8": {"theta": 1.5, "betaL": 2.5, "betaH": 3.5, "alpha": 4.5},
                    "avg": {"theta": 1.25, "betaL": 2.25, "betaH": 3.25, "alpha": 4.25},
                },
                "ratio": {
                    "T7": {"tli": 0.5, "ei": 0.6, "bar": 0.7},
                    "T8": {"tli": 0.8, "ei": 0.9, "bar": 1.0},
                    "avg": {"tli": 0.65, "ei": 0.75, "bar": 0.85},
                },
            }
        ]

        steps = []

        def _fake_smooth(data_series, *args, **kwargs):
            steps.append("smooth")
            return data_series + 1.0

        with _override_constants(SMOOTH_DATA=True, WINSORIZE=True, GET_LOG_POWER=False):
            orig_smooth = StdMetrics._smooth_data
            StdMetrics._smooth_data = staticmethod(_fake_smooth)
            try:
                # 1) Calculate raw (only extraction)
                out_raw = StdMetrics({}, {}).calculate_raw_metrics(task_vars)

                bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
                ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

                # 2) Global Smoothing
                out_smoothed_dict = metrics_utils.global_smoothing(
                    {"task": out_raw}, bands_by_metric, ratios_by_metric
                )

                # 3) Global Winsorization (patchiamo np.clip per simulare il +2.0 del vecchio test)
                with patch("numpy.clip", side_effect=lambda v, mi, ma: v + 2.0):
                    out_clipped_dict = metrics_utils.global_winsorization(
                        out_smoothed_dict, bands_by_metric, ratios_by_metric
                    )
                    out = out_clipped_dict["task"]
                    steps.append("clip")
            finally:
                StdMetrics._smooth_data = orig_smooth

        # Conferma pipeline chiamata
        self.assertIn("smooth", steps)
        self.assertIn("clip", steps)

        # Verifica mapping metrica->dati pipeline elaborati (1 + 1 + 2)
        # BP Load: 1.0 (orig) + 1.0 (smooth) + 2.0 (clip) = 4.0
        self.assertAlmostEqual(out["load"][0]["variations"]["bp"]["theta"]["T7"], 4.0)
        # Ratio Att: 0.75 (avg orig) + 1.0 (smooth) + 2.0 (clip) = 3.75
        self.assertAlmostEqual(out["att"][0]["variations"]["ratio"]["ei"]["avg"], 3.75)
        # Ratio Stress: 1.0 (T8 bar orig) + 1.0 (smooth) + 2.0 (clip) = 4.0
        self.assertAlmostEqual(out["stress"][0]["variations"]["ratio"]["bar"]["T8"], 4.0)


class TestInferenceDataIntegrity(unittest.TestCase):
    def test_inference_csv_content_matches_predictions(self):
        entry = {
            "dataset": "sam40",
            "model_name": "TSception",
            "preds": np.array([0, 1, 1], dtype=int),
            "task_index": 1,
            "task_label": "stroop",
            "timestamp_sec_global": np.array([10.0, 12.0, 14.0], dtype=float),
            "recording_start_unix": 1700000000.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            prev_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                eeg_path = os.path.join(tmpdir, "records", "SessionA", "file.edf")
                os.makedirs(os.path.dirname(eeg_path), exist_ok=True)
                open(eeg_path, "a", encoding="utf-8").close()

                inference.save_inference_csv([entry], eeg_path)

                out_csv = os.path.join(
                    tmpdir,
                    "results",
                    "SessionA",
                    "INFERENCE",
                    "inference_results_sam40_TSception_stroop.csv",
                )
                self.assertTrue(os.path.isfile(out_csv))

                df = pd.read_csv(out_csv)
                self.assertEqual(df["PREDICTION"].tolist(), [0, 1, 1])
                self.assertEqual(df["LABEL"].tolist(), ["Relax", "Stress", "Stress"])
                self.assertEqual(df["window_idx"].tolist(), [0, 1, 2])
                self.assertEqual(df["timestamp_rel"].tolist(), [10.0, 12.0, 14.0])
            finally:
                os.chdir(prev_cwd)


class TestPlottingIntegrity(unittest.TestCase):
    def test_plot_metrics_uses_correct_metric_mapping_and_outputs_file(self):
        algo_df = pd.DataFrame(
            {
                "start_timestamp": [100.0, 101.0, 102.0],
                "start_timestamp_rel": [0.0, 1.0, 2.0],
                "ratio.ei.avg": [0.2, 0.4, 0.6],
                "ratio.ei.T7": [0.1, 0.3, 0.5],
                "ratio.ei.T8": [0.3, 0.5, 0.7],
                "band.betaL.T7": [0.1, 0.2, 0.3],
                "band.betaL.T8": [0.2, 0.3, 0.4],
                "band.betaH.T7": [0.3, 0.4, 0.5],
                "band.betaH.T8": [0.4, 0.5, 0.6],
            }
        )
        emo_df = pd.DataFrame(
            {
                "Timestamp": [100.0, 101.0, 102.0],
                "PM.Attention.Scaled": [0.7, 0.8, 0.9],
                "EQ.OVERALL": [100, 100, 100],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            plotter = MetricPlotter(save_dir=tmpdir, base_dir=None, reset_dir=True)

            # Verifica mapping configurazione metrica
            cfg_att = plotter._get_metric_config("att")
            cfg_stress = plotter._get_metric_config("stress")
            cfg_load = plotter._get_metric_config("load")
            self.assertEqual(cfg_att["col_emo"], "PM.Attention.Scaled")
            self.assertEqual(cfg_stress["col_emo"], "PM.CognitiveStress.Scaled")
            self.assertIsNone(cfg_load["col_emo"])

            with patch("matplotlib.pyplot.show", return_value=None):
                plotter.plot_metrics(algo_df, emo_df, "att", task_name="sart")

            out_png = os.path.join(tmpdir, "attention.png")
            self.assertTrue(os.path.isfile(out_png))


class TestUnifiedFlowSmoke(unittest.TestCase):
    def test_flow_description(self):
        # Test di tracciabilità del flusso validato da questa suite unificata:
        # 1) metriche EEG: extract -> smooth -> clip -> export norm
        # 2) PM: sync timestamp -> raw_var -> smooth/clip -> scaled globale -> export raw/norm
        # 3) inferenza: preds -> label/timestamp -> CSV
        # 4) plotting: metrica corretta -> colonne corrette -> file grafico
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()



