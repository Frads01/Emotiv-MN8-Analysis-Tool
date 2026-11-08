"""
Isolamento delle impostazioni di FULL_RECORD e TASK_RECORD in ``MAIN.py`` (2026-11-06).

``temporary_processing_settings`` applica le impostazioni di un ramo modificando il
modulo condiviso ``CONSTANTS``. Finche` i due rami giravano in thread paralleli, il
secondo sovrascriveva le impostazioni del primo: FULL_RECORD leggeva
``BL_MEDIAN_AFTER_PROCESSING=True`` e ``INTERPOLATE_MISSING_EPOCHS=True`` di
TASK_RECORD, saltava il proprio smoothing e interpolava le epoche scartate.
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
    """TASK_RECORD deve partire solo dopo che FULL_RECORD ha finito.

    Controllo sul sorgente di ``MAIN.main``: i due rami sono funzioni annidate e
    non si possono eseguire da soli senza una registrazione completa.
    """
    src = inspect.getsource(MAIN.main)
    body = src[src.index("def _run_eeg_processing"):]
    order = [m.group(0) for m in re.finditer(r"t_(full|task)\.(start|join)\(\)", body)][:4]
    assert order == ["t_full.start()", "t_full.join()", "t_task.start()", "t_task.join()"]
