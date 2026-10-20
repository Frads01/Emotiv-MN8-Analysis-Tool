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

    @staticmethod
    def parse_notes(notes_csv_path=None):
        """
        Parses notes.csv to extract subject-to-recordings mappings.
        Returns:
            dict: {
                'subject_map': {'123': ['123', '124'], ...},
                'rec_map': {'123': {'subject': '123', 'recs': ['123', '124'], 'is_primary': True, 'primary_rec': '123'}, ...}
            }
        """
        if not notes_csv_path:
            candidates = [
                os.path.join(os.getcwd(), "RECORDS", "notes.csv"),
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "RECORDS", "notes.csv"),
            ]
            for c in candidates:
                if os.path.isfile(c):
                    notes_csv_path = c
                    break

        subject_map = {}
        rec_map = {}
        if not notes_csv_path or not os.path.isfile(notes_csv_path):
            return {'subject_map': subject_map, 'rec_map': rec_map}

        import re
        try:
            df = pd.read_csv(notes_csv_path)
            subj_col = next((c for c in df.columns if 'subject' in str(c).lower()), None)
            rec_col = next((c for c in df.columns if 'rec' in str(c).lower()), None)

            if subj_col and rec_col:
                for _, row in df.iterrows():
                    subj_raw = str(row[subj_col]).strip()
                    rec_raw = str(row[rec_col]).strip()
                    if not subj_raw or subj_raw.lower() == 'nan':
                        continue
                    m = re.findall(r'\d+', rec_raw)
                    if m:
                        subj_id = re.sub(r'\D', '', subj_raw) or m[0]
                        recs = [str(x) for x in m]
                        subject_map[subj_id] = recs
                        for idx, r in enumerate(recs):
                            rec_map[r] = {
                                'subject': subj_id,
                                'recs': recs,
                                'is_primary': (idx == 0),
                                'primary_rec': recs[0],
                                'secondary_recs': recs[1:]
                            }
        except Exception as e:
            print(f"Warning: could not parse notes.csv: {e}")

        return {'subject_map': subject_map, 'rec_map': rec_map}

    @staticmethod
    def get_subject_recording_folders(record_dir_or_file, records_dir=None):
        """
        Resolves all associated recording folders for a given recording or subject.
        Returns:
            list[str]: ordered list of folder paths [primary_dir, secondary_dir, ...]
            dict: metadata {'subject_id': ..., 'primary_rec': ..., 'all_recs': [...]}
        """
        if os.path.isfile(record_dir_or_file):
            record_dir = os.path.dirname(record_dir_or_file)
        else:
            record_dir = record_dir_or_file

        if not records_dir:
            if os.path.basename(os.path.dirname(record_dir)).lower() == "records":
                records_dir = os.path.dirname(record_dir)
            else:
                records_dir = os.path.join(os.getcwd(), "RECORDS")

        folder_name = os.path.basename(record_dir)
        import re
        m = re.search(r"Sub(\d+)", folder_name, re.IGNORECASE)
        rec_id = m.group(1) if m else folder_name

        notes = DataManager.parse_notes()
        rec_info = notes['rec_map'].get(str(rec_id))

        if not rec_info:
            return [record_dir], {'subject_id': str(rec_id), 'primary_rec': str(rec_id), 'all_recs': [str(rec_id)]}

        all_recs = rec_info['recs']
        subj_id = rec_info['subject']
        primary_rec = rec_info['primary_rec']

        folders = []
        if os.path.isdir(records_dir):
            all_entries = sorted(os.listdir(records_dir))
            for r in all_recs:
                matching = [
                    os.path.join(records_dir, d) for d in all_entries
                    if os.path.isdir(os.path.join(records_dir, d)) and re.search(rf"^Sub{r}(__|$)", d, re.IGNORECASE)
                ]
                if matching:
                    folders.append(matching[0])

        if not folders:
            folders = [record_dir]

        return folders, {'subject_id': subj_id, 'primary_rec': primary_rec, 'all_recs': all_recs}

    @staticmethod
    def is_marker_valid(marker, raw_duration=None, session_start_ts=None, record_dir=None):
        """
        Validates interval marker according to strict rules:
        - duration > 0 and finite
        - latency >= 0 and finite
        - timestamp numeric and finite
        - latency <= 18000s (5h) and abs(timestamp - session_start_ts) <= 18000s
        - for ViseChallenge: reject if nextmind_results.csv contains 'Aborted' in completionStatus
        """
        try:
            dur = float(marker.get('duration', 0))
            lat = float(marker.get('latency', 0))
            ts = float(marker.get('timestamp', 0))
        except (ValueError, TypeError):
            return False, "non-numeric duration/latency/timestamp"

        if not (np.isfinite(dur) and np.isfinite(lat) and np.isfinite(ts)):
            return False, "non-finite duration/latency/timestamp"

        if dur <= 0:
            return False, f"invalid duration ({dur} <= 0)"

        if lat < 0:
            return False, f"invalid latency ({lat} < 0)"

        if lat > 18000.0:
            return False, f"latency too far from session start ({lat:.1f}s > 18000s)"

        if session_start_ts is not None and np.isfinite(session_start_ts):
            if abs(ts - session_start_ts) > 18000.0:
                return False, f"timestamp too far from session start ({abs(ts - session_start_ts):.1f}s > 18000s)"

        marker_type = str(marker.get('type', '')).lower()
        if 'vise' in marker_type and record_dir and os.path.isdir(record_dir):
            nm_results = os.path.join(record_dir, "nextmind_results.csv")
            if os.path.isfile(nm_results):
                try:
                    df_nm = pd.read_csv(nm_results)
                    if 'completionStatus' in df_nm.columns:
                        has_abort = df_nm['completionStatus'].astype(str).str.lower().str.contains('abort').any()
                        if has_abort:
                            return False, "nextmind_results.csv contains Aborted status"
                except Exception:
                    pass

        return True, "valid"

    @staticmethod
    def filter_and_select_subject_markers(records_markers):
        """
        Selects tasks according to cross-recording protocol:
        - Baseline: from primary recording (closed eyes preferred)
        - Stroop, SART, Arithmetic: exactly 1 per subject (last recorded and valid)
        - NextmindCalibration: all valid occurrences
        - ViseChallenge: exactly the last 2 valid occurrences
        
        Args:
            records_markers: list of tuples (rec_idx, record_dir, list_of_valid_markers)
        Returns:
            tuple: (baseline_tuple, selected_task_tuples)
                   where each tuple is (rec_idx, marker)
        """
        all_baselines = []
        all_tasks = []

        for rec_idx, record_dir, markers in records_markers:
            for m in markers:
                m_type = str(m.get('type', ''))
                if "baseline" in m_type.lower():
                    all_baselines.append((rec_idx, m))
                else:
                    all_tasks.append((rec_idx, m))

        # Baseline: from primary recording (rec_idx == 0)
        primary_baselines = [b for b in all_baselines if b[0] == 0]
        if not primary_baselines:
            primary_baselines = all_baselines
        if not primary_baselines:
            raise ValueError("Nessuna baseline valida trovata nei marker della registrazione primaria.")

        closed_candidates = [
            b for b in primary_baselines
            if "closed" in str(b[1].get('type', '')).lower()
            or "closed" in str(b[1].get('marker_value', '')).lower()
            or "closed" in str(b[1].get('marker_id', '')).lower()
        ]
        selected_baseline = closed_candidates[0] if closed_candidates else primary_baselines[0]

        selected_tasks = []

        # Cognitive tasks: Stroop, SART, Arithmetic (exactly 1, the last one recorded)
        for cog_task in ['stroop', 'sart', 'arithmetic']:
            matches = [
                (r_idx, m) for (r_idx, m) in all_tasks
                if cog_task == str(m.get('type', '')).strip().lower()
            ]
            if matches:
                matches_sorted = sorted(matches, key=lambda x: float(x[1].get('timestamp', 0)))
                selected_tasks.append(matches_sorted[-1])

        # NextmindCalibration: all valid occurrences
        calib_matches = [
            (r_idx, m) for (r_idx, m) in all_tasks
            if 'calibration' in str(m.get('type', '')).lower()
        ]
        calib_sorted = sorted(calib_matches, key=lambda x: float(x[1].get('timestamp', 0)))
        selected_tasks.extend(calib_sorted)

        # ViseChallenge: exactly the last 2 valid occurrences
        vise_matches = [
            (r_idx, m) for (r_idx, m) in all_tasks
            if 'vise' in str(m.get('type', '')).lower()
        ]
        vise_sorted = sorted(vise_matches, key=lambda x: float(x[1].get('timestamp', 0)))
        selected_tasks.extend(vise_sorted[-2:])

        # Sort all selected tasks chronologically
        selected_tasks_sorted = sorted(selected_tasks, key=lambda x: float(x[1].get('timestamp', 0)))

        return selected_baseline, selected_tasks_sorted
