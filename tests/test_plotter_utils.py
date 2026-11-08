"""
Reference tests for ``modules/plotter/utils.py``.

They cover the three pure functions of the module: the Y-axis label, the
extension of the last step in step plots, and the clipping of the series at
zero.

The actual drawing functions (``plot_line``, ``add_plot_tooltips``) are not
covered: they need a Matplotlib axis and, for the tooltips, the
``mplcursors`` library.
"""

import numpy as np
import pytest

from modules import CONSTANTS as cst
from modules.plotter.utils import _extend_step, _variation_unit_label, clip_data_series


# ---------------------------------------------------------------------------
# _variation_unit_label: label consistent with the scale chosen in CONSTANTS
# ---------------------------------------------------------------------------

@pytest.fixture
def flags_off(monkeypatch):
    """Set every scaling flag to False, so that each test turns on just one."""
    for name in ("USE_LOG_FOR_VARIATION", "USE_STD_FOR_VARIATION",
                 "IS_ROBUST_SCALING", "CLIP_OUTLIERS"):
        monkeypatch.setattr(cst, name, False, raising=False)
    monkeypatch.setattr(cst, "ROBUST_CLIP_IQR", 3.0, raising=False)
    return monkeypatch


def test_the_default_label_is_the_percentage(flags_off):
    assert _variation_unit_label("bp") == "Variation (% vs baseline)"
    assert _variation_unit_label("ratio") == "Variation (% vs baseline)"


def test_the_decibel_label_applies_only_to_bands(flags_off):
    """The log scale applies to the band powers, not to the ratios."""
    flags_off.setattr(cst, "USE_LOG_FOR_VARIATION", True, raising=False)
    assert _variation_unit_label("bp") == "Variation (dB)"
    assert _variation_unit_label("ratio") == "Variation (% vs baseline)"


def test_the_z_score_label(flags_off):
    flags_off.setattr(cst, "USE_STD_FOR_VARIATION", True, raising=False)
    assert _variation_unit_label("bp") == "Variation (Z-score vs baseline)"


def test_the_robust_scale_label_without_clipping(flags_off):
    flags_off.setattr(cst, "IS_ROBUST_SCALING", True, raising=False)
    assert _variation_unit_label("bp") == "Robust scale (IQR units, task)"


def test_the_robust_scale_label_with_clipping_reports_the_iqr_count(flags_off):
    flags_off.setattr(cst, "IS_ROBUST_SCALING", True, raising=False)
    flags_off.setattr(cst, "CLIP_OUTLIERS", True, raising=False)
    flags_off.setattr(cst, "ROBUST_CLIP_IQR", 2.5, raising=False)
    assert _variation_unit_label("bp") == "Robust scale [+-2 IQR task]"   # .0f arrotonda


def test_the_logarithmic_scale_takes_precedence_over_the_others(flags_off):
    """Order of the checks in the code: log, then z-score, then robust."""
    flags_off.setattr(cst, "USE_LOG_FOR_VARIATION", True, raising=False)
    flags_off.setattr(cst, "USE_STD_FOR_VARIATION", True, raising=False)
    flags_off.setattr(cst, "IS_ROBUST_SCALING", True, raising=False)
    assert _variation_unit_label("bp") == "Variation (dB)"


def test_the_default_argument_value_is_bp(flags_off):
    flags_off.setattr(cst, "USE_LOG_FOR_VARIATION", True, raising=False)
    assert _variation_unit_label() == "Variation (dB)"


# ---------------------------------------------------------------------------
# _extend_step: extends the last interval in step plots
# ---------------------------------------------------------------------------

def test_extend_step_repeats_the_last_value_and_extends_the_axis():
    x, y = _extend_step([0.0, 1.0, 2.0], [5.0, 6.0, 7.0])
    assert x.tolist() == [0.0, 1.0, 2.0, 3.0]    # passo dedotto: 2.0 - 1.0 = 1.0
    assert y.tolist() == [5.0, 6.0, 7.0, 7.0]


def test_extend_step_with_an_explicit_step():
    x, y = _extend_step([0.0, 1.0, 2.0], [5.0, 6.0, 7.0], dt=10.0)
    assert x.tolist() == [0.0, 1.0, 2.0, 12.0]
    assert y.tolist() == [5.0, 6.0, 7.0, 7.0]


def test_extend_step_infers_the_step_from_the_last_two_points():
    """The step is not the mean: it is exactly the last interval."""
    x, _ = _extend_step([0.0, 1.0, 5.0], [1.0, 2.0, 3.0])
    assert x.tolist() == [0.0, 1.0, 5.0, 9.0]    # 5.0 - 1.0 = 4.0


@pytest.mark.parametrize("xs, ys", [([], []), ([1.0], [2.0])])
def test_extend_step_below_two_points_changes_nothing(xs, ys):
    x, y = _extend_step(xs, ys)
    assert x.tolist() == xs
    assert y.tolist() == ys


def test_extend_step_does_not_mutate_the_input_arrays():
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([5.0, 6.0, 7.0])
    _extend_step(xs, ys)
    assert xs.tolist() == [0.0, 1.0, 2.0]
    assert ys.tolist() == [5.0, 6.0, 7.0]


# ---------------------------------------------------------------------------
# clip_data_series: zeroes the negative values when clipping is enabled
# ---------------------------------------------------------------------------

def test_clip_on_zeroes_the_negative_values():
    result = clip_data_series(np.array([-2.0, -0.1, 0.0, 3.0]), clip_enabled=True)
    assert result.tolist() == [0.0, 0.0, 0.0, 3.0]


def test_clip_off_leaves_the_series_untouched():
    inside = np.array([-2.0, 3.0])
    result = clip_data_series(inside, clip_enabled=False)
    assert result is inside


def test_clip_left_at_none_reads_the_configuration(monkeypatch):
    inside = np.array([-2.0, 3.0])

    monkeypatch.setattr(cst, "BASELINE_PLOT_CLIP", False, raising=False)
    assert clip_data_series(inside).tolist() == [-2.0, 3.0]

    monkeypatch.setattr(cst, "BASELINE_PLOT_CLIP", True, raising=False)
    assert clip_data_series(inside).tolist() == [0.0, 3.0]


def test_clip_also_works_on_a_plain_python_list(monkeypatch):
    monkeypatch.setattr(cst, "BASELINE_PLOT_CLIP", True, raising=False)
    assert clip_data_series([-1.0, 2.0]).tolist() == [0.0, 2.0]


def test_clip_preserves_missing_values():
    """np.maximum propagates NaN: a missing value stays missing, it does not become 0."""
    result = clip_data_series(np.array([-1.0, np.nan, 2.0]), clip_enabled=True)
    assert result[0] == 0.0
    assert np.isnan(result[1])
    assert result[2] == 2.0
