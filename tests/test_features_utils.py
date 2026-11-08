"""
Reference tests for ``modules/features/utils.py`` and for the ``Variations``
class.

This is the scientific core of the pipeline: the baseline statistics, the
decision whether an epoch falls inside a valid interval, and the variation
with respect to the baseline in the three available modes.

Minimal glossary used in this file:

- **epoch**: a 4-second window of signal, described by a dict with
  ``start_timestamp_rel`` (start time in seconds from the beginning of the
  recording) and the power values per band and channel.
- **marker / info**: an interval ``{'tmin': ..., 'tmax': ...}`` in seconds that
  delimits an experimental block, for example a Stroop.
- **variation**: how far a metric is from its baseline value, as a
  percentage, in decibels or in standard deviations.
"""

import numpy as np
import pytest

from modules import CONSTANTS as cst
from modules.features.utils import STAT_KEYS, _get_stats, is_epoch_in_valid_infos
from modules.features.variations import Variations


# ---------------------------------------------------------------------------
# _get_stats: descriptive statistics of a list of values
# ---------------------------------------------------------------------------

def test_get_stats_known_values():
    s = _get_stats([1.0, 2.0, 3.0])
    assert s["mean"] == pytest.approx(2.0)
    assert s["median"] == pytest.approx(2.0)
    assert s["std"] == pytest.approx(np.sqrt(2.0 / 3.0))   # ddof=0, popolazione
    assert s["mad"] == pytest.approx(1.0)
    assert s["mad_scaled"] == pytest.approx(1.4826)
    assert s["q25"] == pytest.approx(1.5)
    assert s["q75"] == pytest.approx(2.5)
    assert s["iqr"] == pytest.approx(1.0)
    assert s["min_val"] == pytest.approx(1.0)
    assert s["max_val"] == pytest.approx(3.0)


def test_get_stats_drops_none_and_nan():
    s = _get_stats([1.0, None, np.nan, 3.0])
    assert s["mean"] == pytest.approx(2.0)
    assert s["min_val"] == pytest.approx(1.0)
    assert s["max_val"] == pytest.approx(3.0)


def test_get_stats_a_single_value_has_zero_spread():
    s = _get_stats([5.0])
    assert s["mean"] == pytest.approx(5.0)
    assert s["std"] == 0.0
    assert s["mad"] == 0.0
    assert s["iqr"] == 0.0


def test_get_stats_mad_scaled_is_mad_times_the_conversion_factor():
    """The 1.4826 factor makes the MAD comparable to a standard deviation."""
    s = _get_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["mad_scaled"] == pytest.approx(s["mad"] * 1.4826)


def test_get_stats_mad_resists_an_outlier_while_std_does_not():
    """Why the pipeline uses median and IQR instead of mean and std."""
    without_outlier = _get_stats([10.0, 11.0, 12.0, 13.0])
    with_outlier = _get_stats([10.0, 11.0, 12.0, 13.0, 10000.0])
    assert with_outlier["std"] > without_outlier["std"] * 100
    assert with_outlier["mad"] == pytest.approx(without_outlier["mad"], rel=1.0)


@pytest.mark.parametrize("data", [[], [None], [np.nan], [None, np.nan]])
def test_get_stats_without_valid_data_returns_all_nan(data):
    s = _get_stats(data)
    assert all(np.isnan(v) for v in s.values())


@pytest.mark.parametrize("data", [[], [None, np.nan], [5.0], [1.0, 2.0, 3.0]])
def test_get_stats_always_returns_the_same_keys(data):
    """The dict has the same shape with or without valid data.

    The two exit branches used to be asymmetric: the normal one had 11 keys,
    the one without valid data 10, because ``slope`` was missing. A caller
    reading ``stats['slope']`` on an empty series got a KeyError. ``slope`` has
    been removed entirely, so the branches now match.
    """
    assert tuple(_get_stats(data).keys()) == STAT_KEYS
    assert len(STAT_KEYS) == 10


def test_get_stats_no_longer_computes_the_slope():
    """``slope`` was removed: it was computed with ``np.polyfit`` at every
    call, for every band, channel, task and subject, and nothing in the
    project read it."""
    assert "slope" not in _get_stats([1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# is_epoch_in_valid_infos: does the epoch overlap a valid interval?
# ---------------------------------------------------------------------------

@pytest.fixture
def epoch_sec(monkeypatch):
    """Fix the epoch length at 4 s, so as not to depend on CONSTANTS."""
    monkeypatch.setattr(cst, "EPOCH_SEC", 4.0, raising=False)
    return 4.0


def test_epoch_valid_if_valid_infos_is_none(epoch_sec):
    """No filter requested: every epoch passes."""
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 999.0}, None) is True


def test_epoch_inside_the_interval(epoch_sec):
    # epoch 10.0 -> 14.0, interval 8.0 -> 20.0
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 8.0, "tmax": 20.0}]) is True


def test_epoch_straddling_the_start_counts_as_valid(epoch_sec):
    """A partial overlap is enough: the epoch 10->14 touches the interval 12->20."""
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 12.0, "tmax": 20.0}]) is True


def test_epoch_entirely_outside(epoch_sec):
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 30.0, "tmax": 40.0}]) is False


def test_epoch_ending_exactly_at_the_interval_start(epoch_sec):
    """Boundary: the epoch 10->14 and the interval 14->20 do not overlap."""
    assert is_epoch_in_valid_infos(
        {"start_timestamp_rel": 10.0}, [{"tmin": 14.0, "tmax": 20.0}]) is False


def test_epoch_valid_if_at_least_one_interval_matches(epoch_sec):
    infos = [{"tmin": 0.0, "tmax": 5.0}, {"tmin": 30.0, "tmax": 40.0}]
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 32.0}, infos) is True


@pytest.mark.parametrize("epoch", [
    {},                                  # no start time
    {"start_timestamp_rel": None},
    {"start_timestamp_rel": float("nan")},
])
def test_epoch_without_a_valid_start_instant_is_dropped(epoch_sec, epoch):
    assert is_epoch_in_valid_infos(epoch, [{"tmin": 0.0, "tmax": 100.0}]) is False


def test_intervals_without_bounds_are_ignored(epoch_sec):
    infos = [{"tmin": None, "tmax": 100.0}, {"tmin": 0.0, "tmax": None}]
    assert is_epoch_in_valid_infos({"start_timestamp_rel": 10.0}, infos) is False


def test_uses_tmin_when_start_timestamp_rel_is_missing(epoch_sec):
    assert is_epoch_in_valid_infos(
        {"tmin": 10.0, "tmax": 14.0}, [{"tmin": 8.0, "tmax": 20.0}]) is True


# ---------------------------------------------------------------------------
# Variations.calculate_variation: the three computation modes
# ---------------------------------------------------------------------------

def test_percent_variation_is_the_default_when_both_flags_are_false():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=12.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(20.0)      # +20% with respect to the baseline


def test_negative_percent_variation():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=5.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(-50.0)


def test_percent_variation_with_a_zero_baseline_returns_the_raw_value():
    """Division by zero avoided: the current value is returned as it is."""
    v = Variations.calculate_variation(
        baseline_m=0.0, current_value=7.0,
        get_log_variation=False, get_std_variation=False)
    assert v == pytest.approx(7.0)


def test_logarithmic_variation_in_decibels():
    """Doubling the power is about +3 dB."""
    v = Variations.calculate_variation(
        baseline_m=1.0, current_value=2.0,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(10 * np.log10(2.0))
    assert v == pytest.approx(3.0103, abs=1e-3)


def test_logarithmic_variation_of_an_identical_value_is_zero_db():
    v = Variations.calculate_variation(
        baseline_m=5.0, current_value=5.0,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(0.0)


@pytest.mark.parametrize("baseline_m, current_value, expected", [
    (1.0, 0.0, -1.0),      # current value not positive
    (1.0, -2.0, -3.0),
    (0.0, 2.0, 2.0),       # baseline not positive
    (-1.0, 2.0, 3.0),
])
def test_logarithmic_variation_falls_back_to_the_difference_if_not_positive(
        baseline_m, current_value, expected):
    """The logarithm needs strictly positive values: otherwise the plain
    difference ``current - baseline`` is used."""
    v = Variations.calculate_variation(
        baseline_m=baseline_m, current_value=current_value,
        get_log_variation=True, get_std_variation=False)
    assert v == pytest.approx(expected)


def test_standardized_variation_in_deviations():
    v = Variations.calculate_variation(
        baseline_m=10.0, current_value=13.0, baseline_s=1.5,
        get_log_variation=False, get_std_variation=True)
    assert v == pytest.approx(2.0)


@pytest.mark.parametrize("baseline_s", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_standardized_variation_with_an_unusable_scale(baseline_s):
    """Missing or non-positive scale: it is replaced by 1e-12, i.e. the ratio
    becomes huge instead of raising a division by zero."""
    v = Variations.calculate_variation(
        baseline_m=0.0, current_value=1.0, baseline_s=baseline_s,
        get_log_variation=False, get_std_variation=True)
    assert v == pytest.approx(1e12)


def test_log_and_std_together_raise_an_error():
    with pytest.raises(ValueError, match="both log and std"):
        Variations.calculate_variation(
            baseline_m=1.0, current_value=2.0,
            get_log_variation=True, get_std_variation=True)


def test_flags_left_at_none_read_the_configuration(monkeypatch):
    """Passing None, the mode is read from CONSTANTS."""
    monkeypatch.setattr(cst, "USE_LOG_FOR_VARIATION", False, raising=False)
    monkeypatch.setattr(cst, "USE_STD_FOR_VARIATION", False, raising=False)
    assert Variations.calculate_variation(baseline_m=10.0, current_value=12.0) == pytest.approx(20.0)

    monkeypatch.setattr(cst, "USE_LOG_FOR_VARIATION", True, raising=False)
    assert Variations.calculate_variation(
        baseline_m=1.0, current_value=2.0) == pytest.approx(10 * np.log10(2.0))
