"""
Reference tests for ``modules/validation/utils.py``.

Purpose: pin down the current behavior of the pure functions used by the
options of ``VALIDATION.py``. "Pure function" here means that the output
depends only on the arguments: no file reading, no internal state, no windows.

These tests do not judge whether the behavior is the desired one. They record
it, so that a refactoring that changes it is noticed at once.
"""

import numpy as np
import pandas as pd
import pytest

from modules.validation.utils import (
    _align_metrics,
    _calc_cosine,
    _calc_dtw,
    _calc_euclidean,
    _calc_spearman,
    _clean_numeric_pair,
    _find_column,
    _format_numeric_value,
    _merge_norm_dataframes,
    _normalize_token,
    _zscore,
)


# ---------------------------------------------------------------------------
# _normalize_token: reduces a string to lower-case letters, digits and underscores
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    ("Vise Challenge 1", "vise_challenge_1"),
    ("  Sub123__114831 ", "sub123_114831"),   # outer spaces removed, double _ merged
    ("ratio.tli.avg", "ratio_tli_avg"),
    ("STROOP", "stroop"),
    ("già", "gi"),                            # non-ASCII characters are dropped
    ("---", ""),                              # underscores at the edges removed
    ("", ""),
    (123, "123"),                             # non-string input converted
    (None, "none"),
])
def test_normalize_token(given, expected):
    assert _normalize_token(given) == expected


# ---------------------------------------------------------------------------
# _format_numeric_value: formatting for the CSV export
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    (1.5, "1.500"),
    (-2.25, "-2.250"),
    (3, "3.0"),            # integer -> float representation, not "3.000"
    (0.0, "0.0"),          # zero does not enter the scientific branch
    (2.0, "2.0"),
    (0.0001, "1.000e-04"),  # below 1e-3 -> scientific notation
    (-0.0005, "-5.000e-04"),
    (0.001, "0.001"),      # exactly 1e-3 is NOT scientific
])
def test_format_numeric_value(given, expected):
    assert _format_numeric_value(given) == expected


def test_format_numeric_value_nan_stays_nan():
    """A missing value is returned as it is, not formatted."""
    result = _format_numeric_value(np.nan)
    assert isinstance(result, float) and np.isnan(result)


# ---------------------------------------------------------------------------
# _clean_numeric_pair: keeps only the samples that are finite in both series
# ---------------------------------------------------------------------------

def test_clean_numeric_pair_drops_non_finite_values_pairwise():
    x, y = _clean_numeric_pair([1, 2, np.nan, 4], [1, 2, 3, np.nan])
    assert x.tolist() == [1.0, 2.0]
    assert y.tolist() == [1.0, 2.0]


def test_clean_numeric_pair_also_drops_infinities():
    x, y = _clean_numeric_pair([1, np.inf, 3], [1, 2, 3])
    assert x.tolist() == [1.0, 3.0]
    assert y.tolist() == [1.0, 3.0]


@pytest.mark.parametrize("x, y", [
    ([], []),
    ([1, 2, 3], []),
    ([1, 2, 3], [1, 2]),       # different shapes -> empty pair, not an error
])
def test_clean_numeric_pair_degenerate_cases(x, y):
    a, b = _clean_numeric_pair(x, y)
    assert a.size == 0 and b.size == 0


# ---------------------------------------------------------------------------
# _zscore: standardizzazione campionaria (ddof=1)
# ---------------------------------------------------------------------------

def test_zscore_uses_the_sample_standard_deviation():
    # on [1,2,3] the deviation with ddof=1 is exactly 1.0
    assert _zscore(np.array([1.0, 2.0, 3.0])).tolist() == [-1.0, 0.0, 1.0]


def test_zscore_of_a_constant_series_returns_zeros():
    """Zero deviation: the function avoids the division by zero."""
    assert _zscore(np.array([5.0, 5.0, 5.0])).tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# The four similarity measures used to rank the candidates
# ---------------------------------------------------------------------------

def test_cosine_of_identical_series_is_one():
    assert _calc_cosine([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)


def test_cosine_of_opposite_series_is_minus_one():
    assert _calc_cosine([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_of_a_rising_monotonic_series_is_one():
    assert _calc_spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_spearman_on_a_constant_series_is_zero():
    """With an undefined rank scipy returns NaN: the function turns it into 0."""
    assert _calc_spearman([1, 2, 3, 4], [5, 5, 5, 5]) == 0.0


def test_euclidean_of_identical_series_is_zero():
    assert _calc_euclidean([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(0.0)


def test_dtw_of_identical_series_is_zero():
    assert _calc_dtw([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(0.0)


@pytest.mark.parametrize("fn", [_calc_cosine, _calc_spearman, _calc_euclidean, _calc_dtw])
def test_every_metric_returns_zero_below_three_samples(fn):
    """Common threshold: fewer than 3 valid samples -> 0.0, not an error."""
    assert fn([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert fn([1.0, np.nan, np.nan], [1.0, 2.0, 3.0]) == 0.0


@pytest.mark.parametrize("fn", [_calc_cosine, _calc_spearman, _calc_euclidean, _calc_dtw])
def test_every_metric_is_symmetric_or_nearly_so(fn):
    """Swapping the arguments does not change the result for these four."""
    x = [1.0, 4.0, 2.0, 8.0, 5.0]
    y = [2.0, 3.0, 5.0, 7.0, 4.0]
    assert fn(x, y) == pytest.approx(fn(y, x), abs=1e-12)


# ---------------------------------------------------------------------------
# _find_column: case-insensitive column lookup
# ---------------------------------------------------------------------------

def test_find_column_ignores_case_and_spaces():
    df = pd.DataFrame({"Epoch_Idx": [1], " Value ": [2]})
    assert _find_column(df, "epoch_idx") == "Epoch_Idx"
    assert _find_column(df, "VALUE") == " Value "


def test_find_column_returns_none_for_a_missing_column():
    assert _find_column(pd.DataFrame({"a": [1]}), "b") is None


def test_find_column_returns_none_for_a_null_dataframe():
    assert _find_column(None, "a") is None


# ---------------------------------------------------------------------------
# _align_metrics: attaches the network predictions to the EEG epochs
# ---------------------------------------------------------------------------

def _sample_inference():
    return pd.DataFrame({
        "timestamp_rel": [0.0, 4.0, 8.0],
        "PROB_CLASS_1": [0.1, 0.5, 0.9],
    })


def test_align_metrics_assigns_the_window_that_contains_the_epoch():
    metrics = pd.DataFrame({"start_timestamp_rel": [0.0, 4.5]})
    result = _align_metrics(metrics, _sample_inference())
    # t=0.0 falls in the window starting at 0; t=4.5 in the one starting at 4
    assert result["PREDICTION"].tolist() == [0.1, 0.5]
    assert result["PROB_CLASS_1"].tolist() == [0.1, 0.5]


def test_align_metrics_out_of_range_uses_the_nearest_window():
    """No window covers t=20: the nearest sample is taken."""
    metrics = pd.DataFrame({"start_timestamp_rel": [20.0]})
    result = _align_metrics(metrics, _sample_inference())
    assert result["PREDICTION"].tolist() == [0.9]


def test_align_metrics_keeps_the_original_columns():
    metrics = pd.DataFrame({"start_timestamp_rel": [0.0], "band.theta.T7": [1.23]})
    result = _align_metrics(metrics, _sample_inference())
    assert result["band.theta.T7"].tolist() == [1.23]


def test_align_metrics_uses_prediction_when_prob_class_1_is_missing():
    inferenza = pd.DataFrame({"timestamp_rel": [0.0, 4.0], "PREDICTION": [0, 1]})
    metrics = pd.DataFrame({"start_timestamp_rel": [4.5]})
    assert _align_metrics(metrics, inferenza)["PREDICTION"].tolist() == [1]


@pytest.mark.parametrize("metrics, inferenza", [
    (pd.DataFrame(), pd.DataFrame({"timestamp_rel": [0.0], "PREDICTION": [1]})),
    (pd.DataFrame({"start_timestamp_rel": [0.0]}), pd.DataFrame()),
])
def test_align_metrics_an_empty_input_returns_an_empty_dataframe(metrics, inferenza):
    assert _align_metrics(metrics, inferenza).empty


# ---------------------------------------------------------------------------
# _merge_norm_dataframes: merging of the *_norm.csv files
# ---------------------------------------------------------------------------

def test_merge_norm_an_empty_list_returns_none():
    assert _merge_norm_dataframes([]) is None
    assert _merge_norm_dataframes([None, pd.DataFrame()]) is None


def test_merge_norm_a_single_frame_is_returned_as_is():
    df = pd.DataFrame({"epoch_idx": [0, 1], "a": [1, 2]})
    result = _merge_norm_dataframes([df])
    pd.testing.assert_frame_equal(result, df)


def test_merge_norm_joins_on_both_keys_when_they_are_present():
    a = pd.DataFrame({"epoch_idx": [0, 1], "start_timestamp_rel": [0.0, 0.5], "x": [1, 2]})
    b = pd.DataFrame({"epoch_idx": [0, 1], "start_timestamp_rel": [0.0, 0.5], "y": [3, 4]})
    result = _merge_norm_dataframes([a, b])
    assert list(result.columns) == ["epoch_idx", "start_timestamp_rel", "x", "y"]
    assert result["y"].tolist() == [3, 4]


def test_merge_norm_inner_join_keeps_only_the_shared_epochs():
    a = pd.DataFrame({"epoch_idx": [0, 1, 2], "x": [1, 2, 3]})
    b = pd.DataFrame({"epoch_idx": [1, 2], "y": [20, 30]})
    result = _merge_norm_dataframes([a, b])
    assert result["epoch_idx"].tolist() == [1, 2]


def test_merge_norm_without_shared_keys_concatenates_the_columns():
    a = pd.DataFrame({"x": [1, 2]})
    b = pd.DataFrame({"y": [3, 4]})
    result = _merge_norm_dataframes([a, b])
    assert sorted(result.columns) == ["x", "y"]
    assert len(result) == 2


def test_merge_norm_does_not_mutate_the_input_frames():
    a = pd.DataFrame({"epoch_idx": [0], "x": [1]})
    b = pd.DataFrame({"epoch_idx": [0], "y": [2]})
    copy_a = a.copy()
    _merge_norm_dataframes([a, b])
    pd.testing.assert_frame_equal(a, copy_a)
