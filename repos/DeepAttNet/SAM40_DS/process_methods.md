# Differences between Kaggle and DAT preprocessing

## SAM40 Dataset
- Raw, not preprocessed
  - **25s** at **128Hz**

## Kaggle Preprocessing
- Reference link: https://www.kaggle.com/datasets/ayushtibrewal/raw-eeg-stress-dataset-sam40

> [...] The EEG data were further processed to remove the baseline drifts by subtracting the average trend obtained using the Savitzky-Golay filter. Furthermore, the artifacts were also removed from the EEG data by applying wavelet thresholding. [...]

## DeepAttNet Preprocessing
- Reference link: https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2025.1685087/full

> [...] Ear-EEG signals were filtered with a sixth-order Butterworth bandpass filter with cutoff frequencies of 1 Hz and 40 Hz, and an additional 60 Hz notch filter was applied to reduce power-line noise. Finally, the filtered ear-EEG signals were down-sampled to 125 Hz for further analyses. For the paradigm-verification analysis, scalp-EEG was preprocessed using the same pipeline as ear-EEG. [...]

---

# Datasets Types

- Merged: 60s recs (20s from each trial)
- Mixed: same as Merged, but Stress folder contains 13-13-14 recs from stress tasks
- TrialSplit
- TaskSplit