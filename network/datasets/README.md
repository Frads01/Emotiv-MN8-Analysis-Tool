# Training datasets (MSD and STEW)

The raw datasets are **not** included. This folder only contains the official
scripts used to turn them into the `.npy` files the TSception networks were
trained on, plus empty placeholder folders that show where the raw files go.
The pre-trained weights in `network/weights/final_weights/` are enough to run
inference: you only need these datasets to regenerate the training data.

## MSD (mental stress)

```
MSD_DS/
├── edf2npy.py
└── EDF/
    ├── Complex Mathematical Problem solving (CMPS)/
    ├── Horrer Video Stimulation/
    ├── Participants Listening to Relaxing Music/
    ├── Stroop Colour Word Test(SCWT)/
    └── Trier Mental Challenge Test (TMCT)/
```

1. Copy the official `.edf` files into the matching category folder.
   The folder names are hard-coded in the script: keep them as they are.
2. Run (from any folder, paths are relative to the script):
   ```bash
   python network/datasets/MSD_DS/edf2npy.py
   ```
3. Output: `MSD_DS/NPY/<category>/SXX.npy`, plus `conversion.log` and
   `dataset_info.md`. **Warning:** an existing `NPY/` folder is deleted first.

## STEW (workload)

```
STEW_DS/
├── dataset_gen.py
└── STEW Dataset/      ← ratings.txt + subXX_lo.txt / subXX_hi.txt
```

1. Copy `ratings.txt` and all `subXX_lo.txt` / `subXX_hi.txt` files into
   `STEW Dataset/` (the space in the name is required).
2. The script uses paths relative to the current folder, so run it from
   inside `STEW_DS/`:
   ```bash
   cd network/datasets/STEW_DS
   python dataset_gen.py
   ```
3. Output: `STEW_Bi_Full/`, `STEW_Tri_Full/`, `STEW_Full/` (one `SXX.npy` per
   subject and class) and `subject_combinations_log.txt`.
