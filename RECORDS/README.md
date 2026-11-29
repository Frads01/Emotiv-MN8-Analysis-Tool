# RECORDS

Put here the subject recordings, one folder per recording, named
`Sub<ID>__<anything>` (for example `Sub76__035507_26lug16/`).

Each folder contains the Emotiv export (`*.pm.bp.csv` or `.edf`), the
`*_intervalMarker.csv` file and, optionally, the task logs
(`game_info.csv`, `arithmetic_results.csv`, `sart_results.csv`,
`stroop_results.csv`). See the main `README.md` for details.

Questionnaire CSV files (demographics, NASA-TLX, SUS) go in
`RECORDS/forms/`; they are read by `VALIDATION.py` mode 4.

`generate_mock_recording.py` writes mock recordings to try the pipeline
without real data: same folders, files, columns and sampling rates as a real
session, with synthetic but plausible values (1 baseline, Stroop, SART and
Arithmetic, then 1 or 2 NextMind calibrations and as many Vise Challenges),
plus one row per subject in the questionnaires of `forms/`. The mock subjects
start from `Sub901`:

```bash
python RECORDS/generate_mock_recording.py                # one subject
python RECORDS/generate_mock_recording.py --subjects 5 --seed 1
```

`emotiv_plot_visualizer.py` is a stand-alone Dash app to inspect a raw
Emotiv CSV in the browser: `python RECORDS/emotiv_plot_visualizer.py`.
