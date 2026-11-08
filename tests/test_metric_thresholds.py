"""Tests of the percentile thresholds used by MetricPlotter."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import modules.CONSTANTS as cst
from modules.plotter.metrics_plotter import MetricPlotter


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    monkeypatch.setattr(cst, "UPLIM", 97.5)
    monkeypatch.setattr(cst, "DOWNLIM", 2.5)
    monkeypatch.setattr(cst, "N_THRESH", 4)
    monkeypatch.setattr(cst, "THRESH_TASKS", "all")
    monkeypatch.setattr(cst, "INCLUDE_BASELINE", True)
    monkeypatch.setattr(cst, "VALIDATION_TASKS", ["stroop", "sart", "arithmetic"])


@pytest.mark.parametrize(("n_thresh", "step"), [(3, 475.0), (4, 950.0 / 3.0)])
def test_thresholds_are_equidistant_between_the_percentile_limits(monkeypatch, n_thresh, step):
    monkeypatch.setattr(cst, "N_THRESH", n_thresh)
    thresholds = MetricPlotter._compute_thresholds(np.arange(0.0, 1001.0))

    assert thresholds.size == n_thresh
    assert thresholds[0] == pytest.approx(25.0)
    assert thresholds[-1] == pytest.approx(975.0)
    assert np.diff(thresholds) == pytest.approx([step] * (n_thresh - 1))


def test_thresholds_do_not_follow_the_distribution():
    """The thresholds depend only on the two limits, not on how the values are distributed."""
    data = np.concatenate([np.zeros(900), np.linspace(0.0, 100.0, 100)])
    low, high = np.percentile(data, [2.5, 97.5])
    assert MetricPlotter._compute_thresholds(data) == pytest.approx(np.linspace(low, high, 4))


def test_outliers_do_not_move_the_thresholds():
    data = np.arange(0.0, 1001.0)
    with_outlier = data.copy()
    with_outlier[-1] = 1e9
    assert MetricPlotter._compute_thresholds(with_outlier) == pytest.approx(MetricPlotter._compute_thresholds(data))


def test_baseline_clipping_starts_the_thresholds_at_baseline():
    thresholds = MetricPlotter._compute_thresholds(np.arange(-500.0, 501.0), clip_baseline=True)

    assert thresholds[0] == 0.0
    assert thresholds[-1] == pytest.approx(475.0)
    assert np.diff(thresholds) == pytest.approx([475.0 / 3.0] * 3)


def test_all_values_below_baseline_give_no_thresholds():
    assert MetricPlotter._compute_thresholds(np.arange(-100.0, 0.0), clip_baseline=True) is None


@pytest.mark.parametrize("data", [np.array([]), np.array([1.0, 2.0]), np.full(100, 3.0), np.array([np.nan] * 10)])
def test_insufficient_data_gives_no_thresholds(data):
    assert MetricPlotter._compute_thresholds(data) is None


def test_missing_values_are_ignored():
    data = np.arange(0.0, 1001.0)
    with_nan = np.append(data, [np.nan, np.inf, -np.inf])
    assert MetricPlotter._compute_thresholds(with_nan) == pytest.approx(MetricPlotter._compute_thresholds(data))


@pytest.mark.parametrize(
    ("name", "value"),
    [("N_THRESH", 2), ("N_THRESH", 5), ("DOWNLIM", 98.0), ("UPLIM", 120.0)],
)
def test_invalid_configuration_is_rejected(monkeypatch, name, value):
    monkeypatch.setattr(cst, name, value)
    with pytest.raises(ValueError):
        MetricPlotter._compute_thresholds(np.arange(0.0, 100.0))


def test_snap_goes_to_the_nearest_threshold_and_keeps_nan():
    thresholds = np.array([0.0, 10.0, 20.0, 30.0])
    values = np.array([1.0, 6.0, 14.0, 29.0, np.nan])

    result = MetricPlotter._snap_to_thresholds(values, thresholds)

    assert result[:4].tolist() == [0.0, 10.0, 10.0, 30.0]
    assert np.isnan(result[4])


def _task(values):
    df = pd.DataFrame({"m_avg": values})
    return {"metrics": {"m": {"df": df, "columns": {"avg": "m_avg"}}}}


def _plotter(tasks, tmp_path):
    return MetricPlotter(save_dir=str(tmp_path), all_tasks_data=tasks, selected_metrics=["m"], clip_plotted_data=False)


def test_cache_keeps_the_baseline_clipping_cases_apart(tmp_path):
    plotter = _plotter({"stroop": _task(np.arange(-500.0, 501.0))}, tmp_path)

    assert plotter._metric_thresholds("m", False)[0] < 0.0
    assert plotter._metric_thresholds("m", True)[0] == 0.0


@pytest.mark.parametrize(
    ("task_source", "include_baseline", "expected_max"),
    [
        ("all", True, 300.0),
        ("all", False, 300.0),
        ("cognitive", True, 200.0),
        ("cognitive", False, 100.0),
    ],
)
def test_thresh_tasks_selects_the_tasks_used(monkeypatch, tmp_path, task_source, include_baseline, expected_max):
    monkeypatch.setattr(cst, "THRESH_TASKS", task_source)
    monkeypatch.setattr(cst, "INCLUDE_BASELINE", include_baseline)
    monkeypatch.setattr(cst, "UPLIM", 100.0)
    tasks = {
        "0_baseline": _task(np.linspace(0.0, 200.0, 50)),
        "1_Stroop": _task(np.linspace(0.0, 100.0, 50)),
        "vise_1": _task(np.linspace(0.0, 300.0, 50)),
    }

    assert _plotter(tasks, tmp_path)._metric_thresholds("m")[-1] == pytest.approx(expected_max)


def test_invalid_thresh_tasks_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(cst, "THRESH_TASKS", "nextmind")
    with pytest.raises(ValueError):
        _plotter({"stroop": _task(np.arange(100.0))}, tmp_path)._metric_thresholds("m")


@pytest.mark.parametrize(
    ("n_thresh", "labels"),
    [(3, ["Low", "Medium", "High"]), (4, ["Low", "Normal", "Moderate", "High"])],
)
@pytest.mark.parametrize("mode", ["threshold", "discrete"])
def test_axis_shows_equidistant_labelled_ticks(monkeypatch, tmp_path, mode, n_thresh, labels):
    monkeypatch.setattr(cst, "N_THRESH", n_thresh)
    monkeypatch.setattr(cst, "Y_PLOT_RANGE", mode)
    task = _task(np.linspace(-10.0, 10.0, 200))
    plotter = _plotter({"stroop": task}, tmp_path)
    fig, ax = plt.subplots()

    plotter._plot_metric_components(ax, np.arange(200.0), task["metrics"]["m"], "m")

    ticks = ax.get_yticks()
    tick_labels = [label.get_text().split("\n")[0] for label in ax.get_yticklabels()]
    plt.close(fig)
    assert tick_labels == labels
    assert np.diff(ticks) == pytest.approx([ticks[1] - ticks[0]] * (n_thresh - 1))
