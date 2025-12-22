# https://emotiv.gitbook.io/emotivpro-v3/notes-on-the-data/dc-offset

import mne
from mne.baseline import rescale
from matplotlib import pyplot as plt
from asrpy import ASR
import constants as cst
import edfio
import pyedflib

# region Preprocessing

def filter_data(r):
    r.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ)
    r.notch_filter(freqs=[cst.NOTCH_FREQ_HZ])
    return r


def apply_asr(r):
    asr = ASR(sfreq=r.info['sfreq'], cutoff=20)
    asr.fit(r)
    r = asr.transform(r)
    return r


def epoch_data(r):
    event_len = cst.EPOCH_SEC
    event_overlap = cst.OVERLAP_SEC
    events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)
    
    epochs = mne.Epochs(
        r, tmin=0, tmax=event_len,
        events=events,
        baseline=None,
        preload=True
    )
    # epochs.drop_bad(reject=dict(eeg=cst.REJECT_VOLT_V))
    return epochs


def remove_dc(r, blo_r, blc_r=None):
    r_data = r.get_data()
    r_mean = r_data.mean(axis=1, keepdims=True)
    
    if blo_r is not None:
        bl_data = blo_r.get_data()
        bl_mean = bl_data.mean(axis=1, keepdims=True)
        return mne.io.RawArray(r_data - bl_mean, r.info)
    else:
        return mne.io.RawArray(r_data - r_mean, r.info)


def process(r, blo_r=None, blc_r=None):
    r = remove_dc(r, blo_r, blc_r)
    r = filter_data(r)          # Filtering
    epochs = epoch_data(r)      # Epoching
    return epochs, r

# endregion

# region Helper Functions (Load, Setup, Plotting)

# File loading
def load_file(filepath):
    raw = mne.io.read_raw_edf(filepath, preload=True, encoding="latin1")
    raw = setup_montage(raw)
    print(raw.info)
    return raw


# Setup (electrodes and montage)
def setup_montage(raw):
    raw.pick(['T7', 'T8'])
    raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
    raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
    return raw


# Signal and PSD plotting
def plot(plot_title, r, psd_g=None, psd_e=None):
    r.plot(
        duration=10.0,
        n_channels=2,
        scalings={'eeg': 50e-6},
        title=plot_title,
        show=True,
    )

    if psd_g is not None:
        psd_g.plot(
            average=True,
            picks="eeg",
            exclude="bads",
            amplitude=False,
        )

    if psd_e is not None:
        psd_e.plot(
            average=True,
            picks="eeg",
            exclude="bads",
            amplitude=False,
        )

# endregion

# region Main Function

if __name__ == "__main__":
    baseline_open = cst.BLOPEN_PATH
    baseline_closed = cst.BLCLOSED_PATH
    stroop_path = cst.STROOP_PATH
    
    blopen_raw = ""
    blclosed_raw = ""

    raw = load_file(stroop_path)
    raw = setup_montage(raw)
    raw_dirty = raw.copy()
    psd_dirty_global = raw_dirty.compute_psd(method = 'welch', picks="eeg")

    if baseline_open is not None:
        blopen_raw = load_file(baseline_open)

    if baseline_closed is not None:
        blclosed_raw = load_file(baseline_closed)

    epochs, raw = process(raw, blopen_raw, blclosed_raw)
    psd_global = raw.compute_psd(method = 'welch', picks="eeg")
    psd_epochs = epochs.compute_psd(method = 'multitaper', picks="eeg")

    # Plotting
    plot("T7/T8 Unprocessed", raw_dirty, psd_g=psd_dirty_global)
    # plot("T7/T8 Processed", raw, psd_g=psd_global, psd_e=psd_epochs)
    plt.show()

# endregion