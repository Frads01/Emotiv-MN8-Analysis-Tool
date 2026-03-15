from . import *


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

        df_mwl, df_str = cls._find_inference_files(base_dir)

        prob_map_mwl = {'Relaxed': 'prob_relax', 'NormalWL': 'prob_normal', 'HighWL': 'prob_high'}
        prob_map_str = {'Relax': 'relax', 'Stress': 'stress'}

        metrics_map = cls._find_algo_metrics(base_dir, task_name) if task_name else {}

        return df_raw, metrics_map, df_test_res, df_mwl, df_str, prob_map_mwl, prob_map_str, task_name, base_dir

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
    def _find_inference_files(cls, base_dir):
        df_mwl, df_str = None, None
        for dirpath, _, filenames in os.walk(base_dir):
            for fname in filenames:
                lower = fname.lower()
                full  = os.path.join(dirpath, fname)
                if 'stew' in lower and df_mwl is None:
                    try:
                        df_mwl = pd.read_csv(full)
                        print(f"STEW (MWL) inference loaded: {fname}")
                    except Exception as e:
                        print(f"Could not load STEW file {fname}: {e}")
                elif 'sam40' in lower and df_str is None:
                    try:
                        df_str = pd.read_csv(full)
                        print(f"SAM40 (Stress) inference loaded: {fname}")
                    except Exception as e:
                        print(f"Could not load SAM40 file {fname}: {e}")
        if df_mwl is None:
            print("[WARNING] No STEW inference file found.")
        if df_str is None:
            print("[WARNING] No SAM40 inference file found.")
        return df_mwl, df_str

    @classmethod
    def _find_algo_metrics(cls, base_dir, task_name):
        """
        Carica le metriche cognitive dalla struttura definita in METRICS_CONFIG:
            ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>[_norm].csv
        Carica: base (robust), _norm (per-task), _norm_global (globale, opzionale).
        """
        metrics_map = {}
        task_path = os.path.join(base_dir, 'ANALYSIS_RES', task_name)
        if not os.path.isdir(task_path):
            print(f"[WARNING] Metrics folder not found: {task_path}")
            return metrics_map

        suffixes = [
            ('',             lambda k: k),
            ('_norm',        lambda k: f'{k}_norm'),
            ('_norm_global', lambda k: f'{k}_norm_global'),
        ]

        for key, mcfg in cst.METRICS_CONFIG.items():
            idx    = mcfg['idx']
            fname  = mcfg['fname']
            folder = os.path.join(task_path, f'{idx}_{fname}')

            for file_suffix, map_key_fn in suffixes:
                map_key   = map_key_fn(key)
                file_name = f'{idx}_{task_name}_{fname}{file_suffix}.csv'
                fpath     = os.path.join(folder, file_name)

                if os.path.isfile(fpath):
                    try:
                        metrics_map[map_key] = pd.read_csv(fpath)
                        print(f"Algo metric loaded [{map_key}]: {file_name}")
                    except Exception as e:
                        print(f"Could not load {file_name}: {e}")
                elif file_suffix == '':
                    print(f"[WARNING] Not found: {fpath}")

        return metrics_map

        # Nuova struttura (da save_task_results corrente)
        new_structure = {
            'load':   ('load',   None),
            'stress': ('stress', None),
            'att':    ('att',    None),
        }
        # Vecchia struttura (retrocompatibilità)
        old_structure = {
            'load':   (1, 'cognitive_load'),
            'stress': (2, 'stress'),
            'att':    (3, 'attention'),
        }

        suffixes = [
            ('',            lambda k: k),
            ('_norm',       lambda k: f'{k}_norm'),
            ('_norm_global',lambda k: f'{k}_norm_global'),
        ]

        for key in ('load', 'stress', 'att'):
            folder_new, _ = new_structure[key]
            idx_old, name_old = old_structure[key]

            for file_suffix, map_key_fn in suffixes:
                map_key = map_key_fn(key)

                # Tentativo 1 — nuova struttura
                fname_new = f"{task_name}_{key}{file_suffix}.csv"
                fpath_new = os.path.join(task_path, folder_new, fname_new)

                # Tentativo 2 — vecchia struttura
                fname_old = f"{idx_old}_{task_name}_{name_old}{file_suffix}.csv"
                fpath_old = os.path.join(task_path, f"{idx_old}_{name_old}", fname_old)

                loaded = False
                for fpath, fname in [(fpath_new, fname_new), (fpath_old, fname_old)]:
                    if os.path.isfile(fpath):
                        try:
                            metrics_map[map_key] = pd.read_csv(fpath)
                            print(f"Algo metric loaded [{map_key}]: {fname}")
                            loaded = True
                            break
                        except Exception as e:
                            print(f"Could not load {fname}: {e}")

                if not loaded and file_suffix == '':
                    # Avvisa solo per le chiavi base (non per _norm/_norm_global opzionali)
                    print(f"[WARNING] Not found: {key} — cercato in {fpath_new} e {fpath_old}")

        return metrics_map

    @staticmethod
    def load_csv_dialog(title, header=0):
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)
        path = filedialog.askopenfilename(title=title, filetypes=[("CSV files", "*.csv")])
        if not path:
            raise ValueError(f"File {title} not selected")
        return pd.read_csv(path, header=header)

    @classmethod
    def load_raw_emotiv(cls):
        try:
            df_raw = cls.load_csv_dialog("Select RAW EMOTIV file", header=1)
            cols_to_keep = ['Timestamp', 'EEG.T7', 'EEG.T8',
                            'PM.Attention.Scaled', 'PM.CognitiveStress.Scaled',
                            'EQ.OVERALL']
            available_cols = [c for c in cols_to_keep if c in df_raw.columns]
            return df_raw[available_cols].copy()
        except Exception:
            print("No Emotiv RAW file selected. Exiting...")
            return None