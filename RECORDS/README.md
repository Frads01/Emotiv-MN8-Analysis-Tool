# RECORDS

Put here the subject recordings, one folder per recording, named
`Sub<ID>__<anything>` (for example `Sub76__035507_26lug16/`).

Each folder contains the Emotiv export (`*.pm.bp.csv` or `.edf`), the
`*_intervalMarker.csv` file and, optionally, the task logs
(`game_info.csv`, `arithmetic_results.csv`, `sart_results.csv`,
`stroop_results.csv`). See the main `README.md` for details.

Questionnaire CSV files (demographics, NASA-TLX, SUS, optional GEQ) go in
`RECORDS/forms/`; they are read by `VALIDATION.py` mode 7.

`emotiv_plot_visualizer.py` is a stand-alone Dash app to inspect a raw
Emotiv CSV in the browser: `python RECORDS/emotiv_plot_visualizer.py`.

`set_sound_background.py` is a small Tkinter UI to record the background sound
of each calibration / Vise Challenge: `python RECORDS/set_sound_background.py`.
Pick a recording, choose the category of every `NextmindCalibration` and
`ViseChallenge` row and press "Save". The code goes in the `marker_value`
column of `*_intervalMarker.csv` (0 = not defined, 1 = no sound,
2 = ambient, 3 = office); a `.bak` copy of the original file is kept. The
category is used only by the group report (`VALIDATION.py` modes 5 and 6), so
the subject analysis does not need to be run again.
