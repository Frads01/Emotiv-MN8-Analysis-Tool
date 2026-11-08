# Put here the official dataset

Copy into this folder the original files of the STEW dataset:

- `ratings.txt`
- `subXX_lo.txt` and `subXX_hi.txt` for every subject, as distributed

Do not rename this folder: `../dataset_gen.py` reads it as `./STEW Dataset`
(relative path, so run the script from inside `network/datasets/STEW_DS/`).
