from . import *
from .mne_processing import MNEProcessing

class DataManager:
    @staticmethod
    def load_raw(filepath):
        """Loads raw EEG recording from CSV or EDF and returns an MNE RawArray."""
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, skiprows=1)
            ch_names = list(cst.CHANS_MN8)
            eeg_cols = []
            for ch in ch_names:
                matching = [c for c in df.columns if c.lower() in (f'eeg.{ch.lower()}', ch.lower())]
                eeg_cols.append(matching[0] if matching else f'EEG.{ch}')

            data = df[eeg_cols].values.T  # Shape (n_channels, n_samples)
            data = data * 1e-6

            sfreq = cst.SAMPLING_FREQ_HZ
            info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')

            try:
                with open(filepath, 'r') as f:
                    first_line = f.readline()
                    import re
                    match = re.search(r"start timestamp:(\d+\.\d+)", first_line)
                    if match:
                        start_ts = float(match.group(1))
                        info.set_meas_date(start_ts)
            except Exception as e:
                print(f"Warning: could not set meas_date from CSV: {e}")

            raw = mne.io.RawArray(data, info)
            raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
            return raw

        else:
            raw = mne.io.read_raw_edf(filepath, preload=True, encoding="latin1", infer_types=True)
            chans = [ch for ch in cst.CHANS_MN8 if ch in raw.ch_names]
            if len(chans) < len(cst.CHANS_MN8):
                lower_map = {c.lower(): c for c in raw.ch_names}
                chans = [lower_map[ch.lower()] for ch in cst.CHANS_MN8 if ch.lower() in lower_map]
            raw.pick(chans)
            raw.set_channel_types({ch: 'eeg' for ch in chans})
            raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
            print(raw.info)
            return raw

    @staticmethod
    def load_markers(filepath):
        """Loads interval marker definitions from CSV."""
        markers = pandas.read_csv(filepath, header=0).to_dict(orient='records')
        return markers

    @staticmethod
    def load_emotiv_context(pm_csv_path):
        """
        Loads valid Emotiv PM track while preserving row order.
        Maps PM.CognitiveStress or PM.Stress (for Insight) and PM.Attention.
        """
        pm_df = pd.read_csv(pm_csv_path, skiprows=1)

        stress_source = 'PM.CognitiveStress'
        if 'PM.CognitiveStress.Raw' not in pm_df.columns:
            if 'PM.Stress.Raw' in pm_df.columns:
                stress_source = 'PM.Stress'

        required_cols = [
            'EEG.Counter',
            'Timestamp',
            'PM.Attention.Raw',
            'PM.Attention.Scaled',
            f'{stress_source}.Raw',
            f'{stress_source}.Scaled',
        ]
        missing_cols = [col for col in required_cols if col not in pm_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in input CSV (Emotiv PM): {missing_cols}")

        counter_col = pd.to_numeric(pm_df['EEG.Counter'], errors='coerce')
        timestamp_col = pd.to_numeric(pm_df['Timestamp'], errors='coerce')
        valid_rows = pd.notna(counter_col) & pd.notna(timestamp_col)

        stress_raw = pd.to_numeric(pm_df[f'{stress_source}.Raw'], errors='coerce')[valid_rows]
        stress_scaled = pd.to_numeric(pm_df[f'{stress_source}.Scaled'], errors='coerce')[valid_rows]

        out_dict = {
            'EEG.Counter': counter_col[valid_rows],
            'Timestamp': timestamp_col[valid_rows],
            'PM.CognitiveStress.Raw': stress_raw,
            'PM.CognitiveStress.Scaled': stress_scaled,
            'PM.Stress.Raw': stress_raw,
            'PM.Stress.Scaled': stress_scaled,
            'PM.Attention.Raw': pd.to_numeric(pm_df['PM.Attention.Raw'], errors='coerce')[valid_rows],
            'PM.Attention.Scaled': pd.to_numeric(pm_df['PM.Attention.Scaled'], errors='coerce')[valid_rows],
        }

        pm_df_valid = pd.DataFrame(out_dict)
        if pm_df_valid.empty:
            raise ValueError("No valid EEG.Counter/Timestamp rows found in input CSV (Emotiv PM)")

        pm_df_valid['EEG.Counter'] = pm_df_valid['EEG.Counter'].astype(int)
        pm_df_valid['Timestamp'] = pm_df_valid['Timestamp'].astype(float)
        return pm_df_valid.reset_index(drop=True)

    @staticmethod
    def build_segment_infos(raw, markers):
        """Constructs temporal metadata and window boundaries for experimental task and baseline segments."""
        infos = []

        for idx, marker in enumerate(markers):
            # Get marker info
            marker_type = marker.get('type', '')
            marker_value = marker.get('marker_value', '')
            marker_id = marker.get('marker_id', '')

            if (idx == 0 or idx == 1) and "Baseline" in marker_type:
                baseline_start_offset = cst.BASELINE_START_OFFSET
                baseline_end_offset = cst.BASELINE_END_OFFSET
            else:
                baseline_start_offset = baseline_end_offset = 0

            tmin = float(marker['latency']) + baseline_start_offset
            duration = float(marker['duration']) - (baseline_start_offset + baseline_end_offset)
            start_timestamp = float(marker['timestamp']) + baseline_start_offset
            tmax = tmin + duration

            # Ensure times are within recording bounds
            tmin_win = max(0.0, tmin - cst.EPOCH_SEC)
            tmax_win = min(raw.times[-1], tmax)

            if tmin >= tmax:
                print(f"Skipping marker {marker_type}: invalid time range")
                continue

            infos.append({
                'label': marker_type,
                'value': marker_value,
                'marker_id': marker_id,
                'tmin': tmin,
                'tmax': tmax,
                'tmin_win': tmin_win,
                'tmax_win': tmax_win,
                'start_timestamp': start_timestamp,
                'duration': duration
            })

            print(
                f"Registered segment '{marker_type}' (value={marker_value}): {tmin:.2f}s - {tmax:.2f}s ({tmax - tmin:.2f}s duration)")

        return infos
