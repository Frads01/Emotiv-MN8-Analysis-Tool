from . import *
from .mne_processing import MNEProcessing

class DataManager:
    @staticmethod
    def load_raw(filepath):
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, skiprows=1)
            ch_names = ['T7', 'T8']
            data = df[['EEG.T7', 'EEG.T8']].values.T  # Shape (n_channels, n_samples)
            data = data * 1e-6

            # Definiamo le info per MNE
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
            raw.pick(['T7', 'T8'])
            raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
            raw.set_montage(mne.channels.make_standard_montage('standard_1005'))
            print(raw.info)
            return raw


    # Markers file loading
    @staticmethod
    def load_markers(filepath):
        markers = pandas.read_csv(filepath, header=0).to_dict(orient='records')
        return markers

    @staticmethod
    def load_emotiv_context(pm_csv_path):
        """
        Carica il tracciato PM valido preservando l'ordine di riga.
        Usa PM.CognitiveStress per MN8; se manca, usa PM.Stress come sorgente
        equivalente e la espone con i nomi canonici PM.CognitiveStress.*.
        Se USE_EMOTIV_BANDS=True include anche le colonne POW.*.
        """
        pm_df = pd.read_csv(pm_csv_path, skiprows=1)

        required_cols = [
            'EEG.Counter',
            'Timestamp',
            'PM.Attention.Raw',
            'PM.Attention.Scaled',
        ]
        missing_cols = [col for col in required_cols if col not in pm_df.columns]

        stress_prefix = None
        for candidate in ('PM.CognitiveStress', 'PM.Stress'):
            if f'{candidate}.Raw' in pm_df.columns and f'{candidate}.Scaled' in pm_df.columns:
                stress_prefix = candidate
                break
        if stress_prefix is None:
            missing_cols.extend([
                'PM.CognitiveStress.Raw|PM.Stress.Raw',
                'PM.CognitiveStress.Scaled|PM.Stress.Scaled',
            ])

        POW_COLS = [
            'POW.T7.Theta', 'POW.T7.Alpha', 'POW.T7.BetaL', 'POW.T7.BetaH',
            'POW.T8.Theta', 'POW.T8.Alpha', 'POW.T8.BetaL', 'POW.T8.BetaH',
        ]
        if cst.USE_EMOTIV_BANDS:
            missing_pow = [col for col in POW_COLS if col not in pm_df.columns]
            if missing_pow:
                missing_cols.extend(missing_pow)

        if missing_cols:
            raise ValueError(f"Missing required columns in .pm.bp.csv: {missing_cols}")

        counter_col = pd.to_numeric(pm_df['EEG.Counter'], errors='coerce')
        timestamp_col = pd.to_numeric(pm_df['Timestamp'], errors='coerce')
        valid_rows = pd.notna(counter_col) & pd.notna(timestamp_col)

        out_dict = {
            'EEG.Counter': counter_col[valid_rows],
            'Timestamp': timestamp_col[valid_rows],
            'PM.CognitiveStress.Raw': pd.to_numeric(
                pm_df[f'{stress_prefix}.Raw'], errors='coerce'
            )[valid_rows],
            'PM.CognitiveStress.Scaled': pd.to_numeric(
                pm_df[f'{stress_prefix}.Scaled'], errors='coerce'
            )[valid_rows],
            'PM.Attention.Raw': pd.to_numeric(pm_df['PM.Attention.Raw'], errors='coerce')[valid_rows],
            'PM.Attention.Scaled': pd.to_numeric(pm_df['PM.Attention.Scaled'], errors='coerce')[valid_rows],
        }

        for col in POW_COLS:
            if col in pm_df.columns:
                out_dict[col] = pd.to_numeric(pm_df[col], errors='coerce')[valid_rows]

        pm_df_valid = pd.DataFrame(out_dict)
        if pm_df_valid.empty:
            raise ValueError("No valid EEG.Counter/Timestamp rows found in .pm.bp.csv")

        pm_df_valid['EEG.Counter'] = pm_df_valid['EEG.Counter'].astype(int)
        pm_df_valid['Timestamp'] = pm_df_valid['Timestamp'].astype(float)
        return pm_df_valid.reset_index(drop=True)

    @staticmethod
    def build_segment_infos(raw, markers):
        """
        Costruisce solo i metadati temporali dei segmenti sperimentali.

        Nella pipeline corrente il segnale non viene ritagliato prima
        dell'epoching: baseline e task sono ricavati alla fine splittando le
        epoche/features del record completo con questi intervalli.
        """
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
