"""
Reference tests for ``modules/metrics/utils.py``.

They cover the pure functions: renaming of the output columns, interpolation
on Unix timestamps, [0, 1] normalization and filtering of the Emotiv PM fields.
"""

import numpy as np
import pytest

from modules import CONSTANTS as cst
from modules.features.utils import STAT_KEYS
from modules.metrics.utils import (
    STAT_SUFFIXES,
    _filter_metric_extra_fields,
    _interp_on_unix_timestamps,
    _remap_output_column_name,
    _remap_stats_column_name,
    _to01_val,
    filter_metric_pm_fields_for_norm,
    filter_metric_pm_fields_for_raw,
)


# ---------------------------------------------------------------------------
# _remap_output_column_name: brings the column names into the canonical form
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    # raw files: now prefixed like all the others
    ("bandpower.T7.theta", "band.theta.T7"),
    ("bandpower.T8.betah", "band.betah.T8"),
    ("ratios.tli.avg", "ratio.tli.avg"),
    ("ratios.ei.T7", "ratio.ei.T7"),
    # canonical form with prefix
    ("bp.T7.theta", "band.theta.T7"),
    ("band.T7.theta", "band.theta.T7"),
    ("ratio.avg.tli", "ratio.tli.avg"),
    # the fields are swapped only if the first one is a channel
    ("variations.bp.T7.theta", "band.theta.T7"),
    ("variations.bp.avg.theta", "band.theta.avg"),
    ("variations.bp.theta.T7", "band.theta.T7"),
    ("variations.band.T7.theta", "band.theta.T7"),
    ("variations.band.theta.T7", "band.theta.T7"),
    ("variations.ratio.avg.tli", "ratio.tli.avg"),
    ("variations.ratio.tli.avg", "ratio.tli.avg"),
])
def test_remap_output_column_name(given, expected):
    assert _remap_output_column_name(given) == expected


@pytest.mark.parametrize("canonical_name", [
    "band.theta.T7", "band.betah.avg", "band.alpha.T8",
    "ratio.tli.avg", "ratio.ei.avg", "ratio.bar.T7",
])
def test_remap_output_column_name_leaves_canonical_names_alone(canonical_name):
    """The channel is already in the last position: the name must not be swapped.

    This is what used to be broken: ``ratio.tli.avg``, the cognitive load
    biomarker, was turned into ``ratio.avg.tli``.
    """
    assert _remap_output_column_name(canonical_name) == canonical_name


@pytest.mark.parametrize("given", [
    "epoch_idx",
    "start_timestamp",
    "band.theta.T7",              # already canonical: must not be touched
    "tli.avg",
    "theta.T7",
    "bandpower.T7.theta.extra",   # too many fields: no rule applies
])
def test_remap_output_column_name_leaves_unknown_names_unchanged(given):
    assert _remap_output_column_name(given) == given


DATA_INPUTS = [
    "bandpower.T7.theta", "bandpower.T8.betah",
    "ratios.tli.avg", "ratios.ei.T7",
    "bp.T7.theta", "bp.avg.betah", "bp.theta.T7",
    "band.T7.theta", "band.theta.T7", "band.betah.avg",
    "ratio.avg.tli", "ratio.tli.avg", "ratio.T7.ei",
    "variations.bp.T7.theta", "variations.bp.theta.T7",
    "variations.band.T7.theta", "variations.band.theta.T7",
    "variations.ratio.avg.tli", "variations.ratio.tli.avg",
    "theta.T7", "tli.avg", "epoch_idx", "start_timestamp",
]


@pytest.mark.parametrize("given", DATA_INPUTS)
def test_remap_output_column_name_is_always_idempotent(given):
    """Applying the renaming twice must give the same result as once.

    It holds for every rule without exceptions. Idempotence is guaranteed by
    the guard on the first field: the swap happens only when that field is a
    channel, i.e. only when the name is not canonical yet.
    """
    once = _remap_output_column_name(given)
    assert _remap_output_column_name(once) == once


@pytest.mark.parametrize("given", DATA_INPUTS)
def test_remap_output_column_name_is_stable_after_five_passes(given):
    name = _remap_output_column_name(given)
    for _ in range(5):
        name = _remap_output_column_name(name)
    assert name == _remap_output_column_name(given)


@pytest.mark.parametrize("prefix", ["band", "ratio"])
@pytest.mark.parametrize("channel", ["T7", "T8", "avg"])
def test_the_channel_always_ends_up_in_last_position(prefix, channel):
    """Contract of the canonical form: ``<prefix>.<metric>.<channel>``."""
    metric = "theta" if prefix == "band" else "tli"
    assert (_remap_output_column_name(f"{prefix}.{channel}.{metric}")
            == f"{prefix}.{metric}.{channel}")
    assert (_remap_output_column_name(f"{prefix}.{metric}.{channel}")
            == f"{prefix}.{metric}.{channel}")


@pytest.mark.parametrize("given", [123, None, 4.5])
def test_remap_output_column_name_ignores_non_strings(given):
    assert _remap_output_column_name(given) is given


# ---------------------------------------------------------------------------
# _remap_stats_column_name: the same for the statistics columns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("given, expected", [
    ("T7.theta.median", "theta.T7.median"),
    ("avg.tli.median", "tli.avg.median"),
    ("T8.alpha.iqr", "alpha.T8.iqr"),
    ("bp.T7.theta.median", "band.theta.T7.median"),
    ("band.T7.theta.iqr", "band.theta.T7.iqr"),
    ("ratio.avg.tli.median", "ratio.tli.avg.median"),
    # the four suffixes that used not to be recognized
    ("T7.theta.mad", "theta.T7.mad"),
    ("T7.theta.mad_scaled", "theta.T7.mad_scaled"),
    ("T7.theta.min_val", "theta.T7.min_val"),
    ("T7.theta.max_val", "theta.T7.max_val"),
    ("ratio.T7.tli.mad", "ratio.tli.T7.mad"),
    ("ratio.avg.tli.max_val", "ratio.tli.avg.max_val"),
])
def test_remap_stats_column_name(given, expected):
    assert _remap_stats_column_name(given) == expected


@pytest.mark.parametrize("suffix", STAT_SUFFIXES)
def test_remap_stats_column_name_covers_every_statistic_produced(suffix):
    """The list of suffixes must match what ``_get_stats`` actually produces.

    It used to be written by hand and wrong: it listed ``min`` and ``max``,
    which do not exist, and left out ``mad``, ``mad_scaled``, ``min_val`` and
    ``max_val``, which do. This is why the ``*_stats.csv`` files mixed two
    forms, ``theta.T7.median`` next to ``T7.theta.mad``.
    """
    assert _remap_stats_column_name(f"T7.theta.{suffix}") == f"theta.T7.{suffix}"


def test_the_suffixes_are_exactly_the_get_stats_keys():
    assert tuple(STAT_SUFFIXES) == STAT_KEYS


# ---------------------------------------------------------------------------
# The prefix of the raw statistics
# ---------------------------------------------------------------------------
#
# In a raw statistics file json_normalize produces 'T7.theta.median': the name
# alone does not say whether 'theta' is a band or an index. The prefix comes
# from save_data_to_file, which knows the subfolder it is writing to.

@pytest.mark.parametrize("given, prefix, expected", [
    ("T7.theta.median", "band.", "band.theta.T7.median"),
    ("theta.T7.median", "band.", "band.theta.T7.median"),
    ("avg.tli.mad_scaled", "ratio.", "ratio.tli.avg.mad_scaled"),
    ("tli.avg.mad_scaled", "ratio.", "ratio.tli.avg.mad_scaled"),
    ("T8.betaH.min_val", "band.", "band.betaH.T8.min_val"),
    # empty prefix: previous behavior, nothing added
    ("T7.theta.median", "", "theta.T7.median"),
])
def test_remap_stats_column_name_adds_the_requested_prefix(given, prefix, expected):
    assert _remap_stats_column_name(given, prefix) == expected


@pytest.mark.parametrize("prefix", ["band.", "ratio.", ""])
@pytest.mark.parametrize("given", ["T7.theta.median", "theta.T7.median",
                                      "avg.tli.iqr", "tli.avg.iqr"])
def test_remap_stats_column_name_stays_idempotent_with_the_prefix(given, prefix):
    once = _remap_stats_column_name(given, prefix)
    assert _remap_stats_column_name(once, prefix) == once


@pytest.mark.parametrize("prefix", ["band.", "ratio."])
def test_the_prefix_is_not_added_twice(prefix):
    name = _remap_stats_column_name("T7.theta.median", prefix)
    assert name.count("band.") + name.count("ratio.") == 1


@pytest.mark.parametrize("suffix", ["slope", "raw", "scaled", "smoothed", "mediana"])
def test_remap_stats_column_name_leaves_an_unknown_suffix_unchanged(suffix):
    assert _remap_stats_column_name(f"T7.theta.{suffix}") == f"T7.theta.{suffix}"


STAT_INPUTS = [
    f"{p}{a}.{b}.{s}"
    for p in ("", "bp.", "band.", "ratio.")
    for a, b in (("T7", "theta"), ("theta", "T7"), ("avg", "tli"), ("tli", "avg"))
    for s in ("median", "mad", "mad_scaled", "min_val", "max_val", "iqr")
]


@pytest.mark.parametrize("given", STAT_INPUTS)
def test_remap_stats_column_name_is_always_idempotent(given):
    once = _remap_stats_column_name(given)
    assert _remap_stats_column_name(once) == once


@pytest.mark.parametrize("prefix", ["band.", "ratio."])
@pytest.mark.parametrize("channel", ["T7", "T8", "avg"])
@pytest.mark.parametrize("suffix", ["median", "iqr", "mad", "min_val"])
def test_in_stats_names_the_channel_comes_before_the_statistic(prefix, channel, suffix):
    """Contratto: ``<prefisso>.<metrica>.<canale>.<statistica>``."""
    metric = "theta" if prefix == "band." else "tli"
    expected = f"{prefix}{metric}.{channel}.{suffix}"
    assert _remap_stats_column_name(f"{prefix}{channel}.{metric}.{suffix}") == expected
    assert _remap_stats_column_name(expected) == expected


# ---------------------------------------------------------------------------
# _interp_on_unix_timestamps: maps a series onto the timestamps of another
# ---------------------------------------------------------------------------

def test_interp_interpolates_linearly():
    result = _interp_on_unix_timestamps([0.0, 10.0], [0.0, 10.0], [2.5, 5.0, 7.5])
    assert result.tolist() == [2.5, 5.0, 7.5]


def test_interp_a_fully_invalid_source_returns_nan():
    result = _interp_on_unix_timestamps([np.nan, np.nan], [1.0, 2.0], [0.0, 1.0])
    assert np.isnan(result).all()


def test_interp_a_single_valid_point_fills_with_that_value():
    """With a single timestamp there is nothing to interpolate: the value is propagated."""
    result = _interp_on_unix_timestamps([5.0], [42.0], [0.0, 5.0, 100.0])
    assert result.tolist() == [42.0, 42.0, 42.0]


def test_interp_sorts_the_source_when_it_arrives_unordered():
    result = _interp_on_unix_timestamps([10.0, 0.0], [10.0, 0.0], [5.0])
    assert result.tolist() == [5.0]


def test_interp_tolerates_up_to_eight_seconds_past_the_edges():
    """Within 8 s of the edge the value is clamped to the edge value, not set to NaN."""
    result = _interp_on_unix_timestamps([0.0, 10.0], [0.0, 10.0], [-7.9, 17.9])
    assert result.tolist() == [0.0, 10.0]


def test_interp_beyond_eight_seconds_returns_nan():
    result = _interp_on_unix_timestamps([0.0, 10.0], [0.0, 10.0], [-20.0, 30.0])
    assert np.isnan(result).all()


def test_interp_duplicate_timestamps_do_not_raise():
    result = _interp_on_unix_timestamps([0.0, 0.0, 10.0], [1.0, 2.0, 10.0], [5.0])
    assert np.isfinite(result).all()


def test_interp_drops_non_finite_source_values():
    result = _interp_on_unix_timestamps([0.0, 5.0, 10.0], [0.0, np.nan, 10.0], [5.0])
    assert result.tolist() == [5.0]   # the point at 5 s was ignored


# ---------------------------------------------------------------------------
# _to01_val: normalization of a scalar into [0, 1]
# ---------------------------------------------------------------------------

def test_to01_minmax(monkeypatch):
    monkeypatch.setattr(cst, "NORM_TYPE", "minmax", raising=False)
    assert _to01_val(5.0, 0.0, 10.0) == pytest.approx(0.5)
    assert _to01_val(0.0, 0.0, 10.0) == pytest.approx(0.0)
    assert _to01_val(10.0, 0.0, 10.0) == pytest.approx(1.0)


def test_to01_minmax_clamps_outside_the_range(monkeypatch):
    monkeypatch.setattr(cst, "NORM_TYPE", "minmax", raising=False)
    assert _to01_val(-5.0, 0.0, 10.0) == 0.0
    assert _to01_val(50.0, 0.0, 10.0) == 1.0


def test_to01_center(monkeypatch):
    """'center' mode: the range is symmetric around zero."""
    monkeypatch.setattr(cst, "NORM_TYPE", "center", raising=False)
    assert _to01_val(0.0, -2.0, 2.0) == pytest.approx(0.5)
    assert _to01_val(2.0, -2.0, 2.0) == pytest.approx(1.0)
    assert _to01_val(-2.0, -2.0, 2.0) == pytest.approx(0.0)


def test_to01_exp_is_a_sigmoid_centred_on_the_mean(monkeypatch):
    monkeypatch.setattr(cst, "NORM_TYPE", "exp", raising=False)
    assert _to01_val(5.0, 0.0, 10.0) == pytest.approx(0.5)
    assert _to01_val(10.0, 0.0, 10.0) > 0.9
    assert _to01_val(0.0, 0.0, 10.0) < 0.1


def test_to01_an_unknown_kind_behaves_like_minmax(monkeypatch):
    monkeypatch.setattr(cst, "NORM_TYPE", "tipo_inesistente", raising=False)
    assert _to01_val(5.0, 0.0, 10.0) == pytest.approx(0.5)


@pytest.mark.parametrize("kind", ["minmax", "exp", "altro"])
def test_to01_equal_percentiles_returns_one_half(monkeypatch, kind):
    """Zero-width range: by project convention, 0.5 is returned."""
    monkeypatch.setattr(cst, "NORM_TYPE", kind, raising=False)
    assert _to01_val(7.0, 3.0, 3.0) == 0.5


def test_to01_center_looks_at_the_absolute_value_not_the_amplitude(monkeypatch):
    """Intended behavior of the 'center' mode, not a defect.

    'center' does not use p1 and p2 as the bounds of an interval: it only
    derives from them a half-width symmetric around zero, ``max(|p1|, |p2|)``.
    This is why the guard for the degenerate case checks the magnitude and
    not the difference ``p2 - p1``, unlike 'minmax' and 'exp'.

    With p1 = p2 = 3 the width is zero but the magnitude is 3, so the guard
    does not fire: the value 7 falls outside [-3, +3] and saturates at 1.0.
    Correct.
    """
    monkeypatch.setattr(cst, "NORM_TYPE", "center", raising=False)
    assert _to01_val(7.0, 3.0, 3.0) == 1.0
    assert _to01_val(2.0, 3.0, 3.0) == pytest.approx((2.0 + 3.0) / 6.0)
    # the guard fires only when the magnitude is zero too
    assert _to01_val(7.0, 0.0, 0.0) == 0.5


@pytest.mark.parametrize("v, p1, p2", [
    (np.nan, 0.0, 10.0),
    (np.inf, 0.0, 10.0),
    (5.0, None, 10.0),
    (5.0, 0.0, None),
    (5.0, np.nan, 10.0),
])
def test_to01_invalid_inputs_return_nan(monkeypatch, v, p1, p2):
    monkeypatch.setattr(cst, "NORM_TYPE", "minmax", raising=False)
    assert np.isnan(_to01_val(v, p1, p2))


# ---------------------------------------------------------------------------
# _filter_metric_extra_fields: keeps only some fields inside the 'pm' pack
# ---------------------------------------------------------------------------

def _sample_epochs():
    return [{
        "epoch_idx": 0,
        "pm": {
            "PM.Attention": {"raw": 1.0, "smoothed": 2.0, "scaled": 3.0},
            "PM.CognitiveStress": {"raw": 4.0},
        },
    }]


def test_filter_raw_keeps_only_the_raw_field():
    result = filter_metric_pm_fields_for_raw(_sample_epochs())
    assert result[0]["pm"] == {
        "PM.Attention": {"raw": 1.0},
        "PM.CognitiveStress": {"raw": 4.0},
    }


def test_filter_norm_drops_entries_missing_the_required_fields():
    """PM.CognitiveStress has only 'raw': with no field to keep, it is removed."""
    result = filter_metric_pm_fields_for_norm(_sample_epochs())
    assert result[0]["pm"] == {"PM.Attention": {"smoothed": 2.0, "scaled": 3.0}}


def test_filter_removes_the_pm_key_when_nothing_is_left():
    epochs = [{"epoch_idx": 0, "pm": {"PM.Attention": {"raw": 1.0}}}]
    result = _filter_metric_extra_fields(epochs, keep_fields=("scaled",), key="pm")
    assert "pm" not in result[0]
    assert result[0]["epoch_idx"] == 0


def test_filter_keeps_the_other_epoch_keys():
    epochs = [{"epoch_idx": 7, "start_timestamp": 123.0, "pm": {"X": {"raw": 1.0}}}]
    result = filter_metric_pm_fields_for_raw(epochs)
    assert result[0]["epoch_idx"] == 7
    assert result[0]["start_timestamp"] == 123.0


def test_filter_ignores_a_pm_packet_that_is_not_a_dict():
    epochs = [{"epoch_idx": 0, "pm": "non un dizionario"}]
    assert _filter_metric_extra_fields(epochs, keep_fields=("raw",))[0]["pm"] == "non un dizionario"


def test_filter_does_not_mutate_the_input_epochs():
    epochs = _sample_epochs()
    filter_metric_pm_fields_for_raw(epochs)
    assert epochs[0]["pm"]["PM.Attention"] == {"raw": 1.0, "smoothed": 2.0, "scaled": 3.0}


def test_filter_on_an_empty_list_returns_an_empty_list():
    assert _filter_metric_extra_fields([], keep_fields=("raw",)) == []
