import mne
from matplotlib import pyplot as plt
from asrpy import ASR
from constants import STROOP_PATH, BLOPEN_PATH, BLCLOSED_PATH, BANDS

# region Preprocessing

def filter_data(r):
    r.filter(l_freq=4.0, h_freq=40.0)
    r.notch_filter(freqs=[50.0, 60.0])
    return r


def apply_asr_to_data(r):
    asr = ASR(sfreq=r.info['sfreq'], cutoff=20)
    asr.fit(r)
    r = asr.transform(r)
    return r


def epoch_data(r):
    epochs = mne.Epochs(
        r, tmin=0, tmax=1.0,
        events=mne.make_fixed_length_events(r, overlap=0.0),
        baseline=None,
        preload=True
    )
    epochs.drop_bad(reject=dict(eeg=100e-6))
    return epochs


def baseline_correction(r):
    # @TODO: Baseline correction
    pass


def preprocess(r):
    # r = baseline_correction(r)  # Baseline correction
    r = filter_data(r)          # Filtering
    r = apply_asr_to_data(r)    # Artifact Subspace Reconstruction
    epochs = epoch_data(r)   # Epoching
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
def plot(plot_title, r, psd_g, psd_e=None):
    r.plot(
        duration=10.0,
        n_channels=2,
        scalings={'eeg': 50e-6},
        title=plot_title,
        show=True,
    )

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

def main():
    fp = STROOP_PATH
    raw = load_file(fp)
    raw = setup_montage(raw)

    raw_dirty = raw.copy()
    psd_dirty_global = raw_dirty.compute_psd(method = 'welch', picks="eeg")

    epochs, raw = preprocess(raw)
    psd_global = raw.compute_psd(method = 'welch', picks="eeg")
    psd_epochs = epochs.compute_psd(method = 'multitaper', picks="eeg")

    # Plotting
    plot("T7/T8 Unprocessed", raw_dirty, psd_dirty_global)
    plot("T7/T8 Processed", raw, psd_global, psd_epochs)
    plt.show()


if __name__ == "__main__":
    main()

# endregion