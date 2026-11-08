"""
Isolation of the FULL_RECORD and TASK_RECORD settings in ``MAIN.py`` (2026-11-06).

``temporary_processing_settings`` applies the settings of a branch by modifying
the shared ``CONSTANTS`` module. While the two branches ran in parallel
threads, the second overwrote the settings of the first: FULL_RECORD read the
``BL_MEDIAN_AFTER_PROCESSING=True`` and ``INTERPOLATE_MISSING_EPOCHS=True`` of
TASK_RECORD, skipped its own smoothing and interpolated the dropped epochs.
"""
import inspect
import re

import MAIN
from modules import CONSTANTS as cst


def test_settings_are_applied_and_restored():
    before = (cst.BL_MEDIAN_AFTER_PROCESSING, cst.INTERPOLATE_MISSING_EPOCHS)
    with MAIN.temporary_processing_settings(**cst.FULL_RECORD_SETTINGS):
        assert cst.BL_MEDIAN_AFTER_PROCESSING is cst.FULL_RECORD_SETTINGS["BL_MEDIAN_AFTER_PROCESSING"]
        assert cst.INTERPOLATE_MISSING_EPOCHS is cst.FULL_RECORD_SETTINGS["INTERPOLATE_MISSING_EPOCHS"]
    assert (cst.BL_MEDIAN_AFTER_PROCESSING, cst.INTERPOLATE_MISSING_EPOCHS) == before


def test_derived_window_follows_the_branch_settings():
    with MAIN.temporary_processing_settings(**cst.TASK_RECORD_SETTINGS):
        assert cst.FILTER_WINLEN_EPOCH == max(1, int(cst.FILTER_WINLEN_SEC / cst.STEP_SEC))


def test_full_and_task_record_do_not_run_concurrently():
    """TASK_RECORD must start only after FULL_RECORD has finished.

    The check is on the source of ``MAIN.main``: the two branches are nested
    functions and cannot run on their own without a complete recording.
    """
    src = inspect.getsource(MAIN.main)
    body = src[src.index("def _run_eeg_processing"):]
    order = [m.group(0) for m in re.finditer(r"t_(full|task)\.(start|join)\(\)", body)][:4]
    assert order == ["t_full.start()", "t_full.join()", "t_task.start()", "t_task.join()"]
