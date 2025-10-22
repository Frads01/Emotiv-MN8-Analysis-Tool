import numpy as np
import mne
import matplotlib
import braindecode
from matplotlib import pyplot as plt

raw = mne.io.read_raw_edf("unity-stroop_MN8_247299_2025.10.10T14.59.58+02.00.edf", preload=True, encoding="latin1")
raw.pick(['T7', 'T8'])
raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})

montage = mne.channels.make_standard_montage('standard_1020')
raw.set_montage(montage)

raw.filter(l_freq=0.0, h_freq=40.0)
raw.plot(
    duration=10.0,           # Show 10 seconds at a time
    n_channels=2,            # Show both channels
    scalings={'eeg': 2000e-6}, # Scale: 4000 microvolts per division
    title='T7 and T8 Raw EEG',
    show=True
)
plt.show()

events = mne.events_from_annotations(raw)