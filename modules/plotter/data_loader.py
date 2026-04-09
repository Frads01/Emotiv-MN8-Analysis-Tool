from . import *
import re


class DataLoader:

    @classmethod
    def load_all(cls):
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        print("Select Emotiv **.pm.bp.csv file: ", end="")
        emotiv_path = filedialog.askopenfilename(
            title="Select Emotiv pm.bp.csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not emotiv_path:
            raise ValueError("Emotiv file is required")
        print(emotiv_path)

        base_dir = os.path.dirname(emotiv_path)
        results_dir = cls._resolve_results_session_dir(base_dir)

        print("Select task result CSV file: ", end="")
        result_path = filedialog.askopenfilename(
            title="Select task result CSV",
            initialdir=base_dir,
            filetypes=[("CSV files", "*.csv")]
        )
        print(result_path if result_path else "skipped")

        task_name = None
        if result_path:
            basename = os.path.splitext(os.path.basename(result_path))[0]
            task_name = basename.replace('_results', '').strip()
            print(f"Task detected: {task_name}")

        df_raw = cls._load_emotiv_from_path(emotiv_path)

        df_test_res = None
        if result_path:
            try:
                df_test_res = pd.read_csv(result_path)
                print(f"Task results loaded: {os.path.basename(result_path)}")
            except Exception as e:
                print(f"Could not load task result file: {e}")

        df_mwl, df_str = cls._find_inference_files(results_dir, task_name=task_name)

        prob_map_mwl = {'Relaxed': 'prob_relax', 'NormalWL': 'prob_normal', 'HighWL': 'prob_high'}
        prob_map_str = {'Relax': 'relax', 'Stress': 'stress'}

        metrics_map = cls._find_algo_metrics(results_dir, task_name) if task_name else {}

        return df_raw, metrics_map, df_test_res, df_mwl, df_str, prob_map_mwl, prob_map_str, task_name, base_dir

    @staticmethod
    def _resolve_results_session_dir(records_session_dir: str | None) -> str | None:
        """
        Converte una sessione in records/<sessione> nella cartella parallela
        results/<sessione>. Se non applicabile, ritorna il path originale.
        """
        if not records_session_dir:
            return records_session_dir

        norm_path = os.path.normpath(records_session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]

        for i, part in enumerate(parts):
            if part.lower() == 'records':
                parts[i] = 'results'
                mapped_tail = os.path.join(*parts) if parts else ''
                if has_root:
                    mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
                candidate = f"{drive}{mapped_tail}" if drive else mapped_tail
                print(f"Metrics/Inference base dir: {candidate}")
                return candidate

        print(f"Metrics/Inference base dir: {records_session_dir}")
        return records_session_dir

    @classmethod
    def _load_emotiv_from_path(cls, path):
        try:
            df_raw = pd.read_csv(path, header=1)
            cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8',
                            'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled',
                            'EQ.OVERALL']
            available_cols = [c for c in cols_to_keep if c in df_raw.columns]
            print(f"Emotiv loaded: {os.path.basename(path)} ({len(df_raw)} rows)")
            return df_raw[available_cols].copy()
        except Exception as e:
            print(f"Error loading Emotiv file: {e}")
            return None

    @classmethod
    def _find_inference_files(cls, results_dir: str | None, task_name: str | None = None):
        df_mwl, df_str = None, None
        inference_dir = os.path.join(results_dir, 'INFERENCE') if results_dir else None
        if not inference_dir or not os.path.isdir(inference_dir):
            print(f"[WARNING] Inference folder not found: {inference_dir}")
            return df_mwl, df_str

        if not task_name:
            print("[WARNING] Task non selezionato: impossibile scegliere i CSV inferenza per task.")
            return df_mwl, df_str

        task_token = re.sub(r'[^a-z0-9]+', '_', task_name.strip().lower()).strip('_')
        stew_matches = []
        sam40_matches = []

        for dirpath, _, filenames in os.walk(inference_dir):
            for fname in filenames:
                lower = fname.lower()
                if not lower.endswith('.csv'):
                    continue

                base = os.path.splitext(lower)[0]
                tokens = [t for t in re.split(r'[^a-z0-9]+', base) if t]
                if task_token not in tokens:
                    continue

                full_path = str(os.path.join(dirpath, fname))
                if 'stew' in tokens:
                    stew_matches.append(full_path)
                elif 'sam40' in tokens:
                    sam40_matches.append(full_path)

        if len(stew_matches) == 1:
            try:
                df_mwl = pd.read_csv(stew_matches[0])
                print(f"STEW inference loaded: {os.path.basename(stew_matches[0])}")
            except Exception as e:
                print(f"Could not load STEW file {os.path.basename(stew_matches[0])}: {e}")
        else:
            print(f"[WARNING] Atteso 1 file STEW per task '{task_token}', trovati {len(stew_matches)}.")

        if len(sam40_matches) == 1:
            try:
                df_str = pd.read_csv(sam40_matches[0])
                print(f"SAM40 inference loaded: {os.path.basename(sam40_matches[0])}")
            except Exception as e:
                print(f"Could not load SAM40 file {os.path.basename(sam40_matches[0])}: {e}")
        else:
            print(f"[WARNING] Atteso 1 file SAM40 per task '{task_token}', trovati {len(sam40_matches)}.")

        if df_mwl is None:
            print("[WARNING] No STEW inference file found.")
        if df_str is None:
            print("[WARNING] No SAM40 inference file found.")
        return df_mwl, df_str

    @classmethod
    def _find_algo_metrics(cls, base_dir: str, task_name: str):
        """
        Carica solo le metriche cognitive normalizzate:
            ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>_norm.csv
        Le serie vengono mappate sulle chiavi base: load, stress, att.
        """
        metrics_map = {}
        task_path = os.path.join(base_dir, 'ANALYSIS_RES', task_name)
        if not os.path.isdir(task_path):
            print(f"[WARNING] Metrics folder not found: {task_path}")
            return metrics_map

        for key, mcfg in cst.METRICS_CONFIG.items():
            idx    = mcfg['idx']
            fname  = mcfg['fname']
            folder = os.path.join(task_path, f'{idx}_{fname}')
            file_name = f'{idx}_{task_name}_{fname}_norm.csv'
            fpath     = os.path.join(folder, file_name)

            if os.path.isfile(fpath):
                try:
                    metrics_map[key] = pd.read_csv(fpath)
                    print(f"Algo metric loaded [{key}]: {file_name}")
                except Exception as e:
                    print(f"Could not load {file_name}: {e}")
            else:
                print(f"[WARNING] Not found: {fpath}")


        return metrics_map

    # Metodi legacy rimossi: il flusso ufficiale passa solo da load_all().
