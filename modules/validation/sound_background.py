"""Background sound used during the NextMind calibrations and Vise Challenges.

The category is stored in the ``marker_value`` column of the
``*_intervalMarker.csv`` rows of type ``NextmindCalibration`` and
``ViseChallenge`` (set with ``RECORDS/set_sound_background.py``):

* 0 -- not defined (default of the Emotiv export)
* 1 -- no sound
* 2 -- ambient
* 3 -- office

Sessions are matched to the analysis folders by order, as in
``variation_evaluation._build_subject_workbook``: the n-th marker with a
positive duration is ``calibration_<n>`` / ``visechallenge_<n>``.
"""

from pathlib import Path

import pandas as pd

from ..logging_utils import warning

#: Category code -> display label. Code 0 (not defined) is left out on purpose.
SOUND_LABELS = {1: "No sound", 2: "Ambient", 3: "Office"}

#: Category code -> short key used in sheet names (Excel limits them to 31 chars).
SOUND_KEYS = {1: "none", 2: "ambient", 3: "office"}

#: Marker types that carry a sound category, and the sheet prefix they map to.
SOUND_MARKER_TYPES = {
    "NextmindCalibration": "calibration",
    "ViseChallenge": "visechallenge",
}


def read_interval_markers(folders):
    """Concatenate the ``*_intervalMarker.csv`` files of the given folders, in order."""
    dfs = []
    for fld in folders:
        for im_file in sorted(Path(fld).glob("*_intervalMarker.csv")):
            try:
                dfs.append(pd.read_csv(im_file))
            except Exception as e:
                warning(f"could not read {im_file.name}: {e}")
            break
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def subject_session_sounds(records_dir):
    """Sound category of every calibration and Vise session of a subject.

    Args:
        records_dir: the subject's ``RECORDS/<rec>`` folder. Split sessions
            (see ``RECORDS/notes.csv``) are merged as in the rest of the
            pipeline.

    Returns:
        dict: ``{"calibration_1": 2, "visechallenge_2": 3, ...}``, only for
        the sessions whose category is defined (1, 2 or 3).
    """
    if not records_dir:
        return {}
    from modules.processing.data_loader import DataManager
    folders, _ = DataManager.get_subject_recording_folders(str(records_dir))
    df_im = read_interval_markers(folders)
    if df_im.empty or not {"type", "duration", "marker_value"}.issubset(df_im.columns):
        return {}

    sounds = {}
    for m_type, prefix in SOUND_MARKER_TYPES.items():
        rows = df_im[
            (df_im["type"] == m_type) &
            (pd.to_numeric(df_im["duration"], errors="coerce") > 0)
        ]
        codes = pd.to_numeric(rows["marker_value"], errors="coerce").fillna(0).astype(int)
        for idx, code in enumerate(codes.tolist(), 1):
            if code in SOUND_LABELS:
                sounds[f"{prefix}_{idx}"] = code
    return sounds
