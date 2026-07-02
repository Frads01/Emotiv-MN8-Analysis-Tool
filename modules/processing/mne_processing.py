from . import *
from scipy.signal import savgol_filter
import pywt
import numpy as np
import mne
from autoreject import AutoReject

import mne
import numpy as np
import pywt
from scipy.signal import welch
from autoreject import AutoReject


class MNEProcessing:

    @staticmethod
    def epoch_data(r, raw_path_csv=None, info=None):
        event_len = cst.EPOCH_SEC
        event_overlap = cst.OVERLAP_SEC

        events = mne.make_fixed_length_events(r, duration=event_len, overlap=event_overlap)

        epochs = mne.Epochs(
            r, tmin=0, tmax=event_len,
            events=events,
            baseline=None,
            preload=True,
            reject=dict(eeg=cst.REJECT_VOLT_V) if cst.DO_REJECT else None,
            flat=dict(eeg=1e-6),
            verbose=True,
        )

        # if raw_path_csv is not None and info is not None and getattr(cst, 'DO_REJECT', False):
        #    epochs = MNEProcessing.filter_epochs_by_quality(epochs, raw_path_csv, info)

        return epochs

    @staticmethod
    def filter_epochs_by_quality(epochs, raw_path_csv, info):
        import pandas as pd
        try:
            df = pd.read_csv(raw_path_csv, skiprows=1)
        except Exception as e:
            print(f"Warning: could not read CSV file {raw_path_csv} for quality filtering: {e}")
            return epochs
        rej_thresh = getattr(cst, "EQ_REJECT_THRESH", 75.0)
        
        # Mappatura temporale delle epoche rispetto al CSV
        start_samp = int(round(info['tmin_win'] * cst.SAMPLING_FREQ_HZ))
        epoch_samples = int(round(cst.EPOCH_SEC * cst.SAMPLING_FREQ_HZ))
        indices_to_drop = []
        for k in range(len(epochs)):
            # Determina la finestra dell'epoca k nel CSV
            onset_in_seg = epochs.events[k, 0]
            start_idx = start_samp + onset_in_seg
            end_idx = start_idx + epoch_samples
            # Estrae le righe del CSV corrispondenti a questa epoca
            epoch_df = df.iloc[max(0, start_idx):min(len(df), end_idx)]
            # Controlla la qualità nell'epoca
            if 'EQ.OVERALL' in epoch_df.columns:
                # Estrae i valori non-NaN di qualità registrati in questa epoca
                qualities = pd.to_numeric(epoch_df['EQ.OVERALL'], errors='coerce').dropna()
                
                if len(qualities) > 0:
                    # OPZIONE A: Scarta se la media di qualità dell'epoca è sotto la soglia
                    if qualities.mean() <= rej_thresh:
                        indices_to_drop.append(k)
                        
                    # OPZIONE B (Alternativa): Scarta se ALMENO un valore dell'epoca è <= soglia
                    # if (qualities <= rej_thresh).any():
                    #     indices_to_drop.append(k)
            else:
                cols_to_check = [col for col in ['EQ.T7', 'EQ.T8'] if col in epoch_df.columns]
                if cols_to_check:
                    t_qualities = []
                    for col in cols_to_check:
                        q_col = pd.to_numeric(epoch_df[col], errors='coerce').dropna() * 25.0
                        if len(q_col) > 0:
                            t_qualities.append(q_col.mean())
                    if t_qualities and np.mean(t_qualities) <= rej_thresh:
                        indices_to_drop.append(k)
        if indices_to_drop:
            print(f"Dropping {len(indices_to_drop)}/{len(epochs)} epochs in '{info['label']}' due to EQ quality <= {rej_thresh}%")
            epochs.drop(indices_to_drop, reason=f"EQ quality <= {rej_thresh}%")
        return epochs

    @staticmethod
    def filter(raw):
        cleaned_raw = raw.copy()

        cleaned_raw.notch_filter(freqs=[cst.NOTCH_FREQ_HZ], n_jobs=-1)
        cleaned_raw.filter(l_freq=cst.HIGHPASS_FREQ_HZ, h_freq=cst.LOWPASS_FREQ_HZ, n_jobs=-1)

        cleaned_raw_data = cleaned_raw.get_data()
        cleaned_raw = mne.io.RawArray(cleaned_raw_data, raw.info)

        # limit_v = 30 * 1e-6
        # data = cleaned_raw.get_data()
        # diff = np.diff(data, axis=-1)
        # clipped_diff = np.clip(diff, -limit_v, limit_v)
        # data[:, 1:] = data[:, :-1] + clipped_diff
        # cleaned_raw = mne.io.RawArray(data, raw.info)

        return cleaned_raw

    @staticmethod
    def remove_dc(raw):
        data = raw.get_data()
        mean = data.mean(axis=1, keepdims=True)
        cleaned_raw = mne.io.RawArray(data - mean, raw.info)

        return cleaned_raw