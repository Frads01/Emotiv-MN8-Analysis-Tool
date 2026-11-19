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

The background sound of the calibrations / Vise Challenges (`marker_value` column of
`*_intervalMarker.csv`) is no longer used: its editor `set_sound_background.py` is in
`LEGACY/SOUND/RECORDS/`.
