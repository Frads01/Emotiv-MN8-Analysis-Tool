"""Load plotting inputs from RECORDS and RESULTS folders."""

import os
import tkinter as tk
from tkinter import filedialog

import pandas as pd

import modules.CONSTANTS as cst

class DataLoader:
    """Resolve result folders and load task, metric, and inference CSV files."""

    @classmethod
    def load_all(cls):
        """
        Carica i dati per tutti i task disponibili (arithmetic, stroop, sart).
        Restituisce un dizionario task_name -> task_data.
        """
        root = tk.Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        print("Select Subject Folder in RECORDS: ", end="")
        records_base = filedialog.askdirectory(
            title="Select Subject Folder (RECORDS)",
            initialdir=os.path.join(os.getcwd(), 'RECORDS')
        )
        if not records_base:
            raise ValueError("Subject folder is required")
        print(records_base)

        results_base = cls._resolve_results_session_dir(records_base)
        if results_base and getattr(cst, 'SPLIT_AT_END', False):
            results_base = os.path.join(results_base, 'TASK_RECORD')
        
        all_tasks_data = {}
        baseline_candidates = []
        analysis_root = os.path.join(results_base, 'ANALYSIS_RES') if results_base else None
        if analysis_root and os.path.isdir(analysis_root):
            for name in ('baseline_open', 'baseline_closed', 'baseline'):
                if os.path.isdir(os.path.join(analysis_root, name)):
                    baseline_candidates.append(name)

        selected_baseline = None
        if len(baseline_candidates) == 1:
            selected_baseline = baseline_candidates[0]
        elif len(baseline_candidates) > 1:
            target = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'open').lower()}"
            selected_baseline = target if target in baseline_candidates else baseline_candidates[0]

        task_list = [t for t in [selected_baseline, 'arithmetic', 'stroop', 'sart'] if t]
        metric_key_map = {'arithmetic': 'load', 'stroop': 'stress', 'sart': 'att'}
        
        for task_name in task_list:
            metric_key = metric_key_map.get(task_name)
            
            # Caricamento Task Results (RECORDS)
            df_test_res = cls._load_task_results(records_base, task_name)

            # Caricamento Metriche Algo (RESULTS)
            metrics_map = cls._find_algo_metrics(results_base, task_name, metric_key)
            
            # Caricamento Inferenza (RESULTS)
            df_net_mwl, df_net_str = cls._find_inference_files(results_base, task_name=task_name)

            if metrics_map:
                all_tasks_data[task_name] = {
                    'metrics_map': metrics_map,
                    'df_test_res': df_test_res,
                    'df_net_mwl': df_net_mwl,
                    'df_net_str': df_net_str,
                    'records_base': records_base,
                    'base_dir': records_base # Per compatibilità
                }

        if not all_tasks_data:
            raise ValueError("No data found for any task.")

        return all_tasks_data, records_base

    @staticmethod
    def _load_task_results(records_base, task_name):
        result_path = os.path.join(records_base, f"{task_name}_results.csv")
        df_test_res = None
        if os.path.isfile(result_path):
            try:
                df_test_res = pd.read_csv(result_path)
                print(f"Task results loaded: {task_name}_results.csv")
            except Exception as e:
                print(f"Could not load task results for {task_name}: {e}")
        return df_test_res

    @staticmethod
    def _resolve_results_session_dir(records_session_dir: str | None) -> str | None:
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
                return f"{drive}{mapped_tail}" if drive else mapped_tail
        return records_session_dir

    @classmethod
    def _find_inference_files(cls, results_dir: str | None, task_name: str | None = None):
        df_net_mwl, df_net_str = None, None
        inference_dir = os.path.join(results_dir, 'INFERENCE') if results_dir else None
        if not inference_dir or not os.path.isdir(inference_dir):
            return df_net_mwl, df_net_str

        task_token = task_name.lower()
        for dirpath, _, filenames in os.walk(inference_dir):
            for fname in filenames:
                lower = fname.lower()
                if not lower.endswith('.csv') or task_token not in lower:
                    continue
                full_path = os.path.join(dirpath, fname)
                if 'stew' in lower:
                    df_net_mwl = pd.read_csv(full_path)
                    print(f"STEW inference loaded: {fname}")
                elif 'sam40' in lower:
                    df_net_str = pd.read_csv(full_path)
                    print(f"SAM40 inference loaded: {fname}")
        return df_net_mwl, df_net_str

    @classmethod
    def _find_algo_metrics(cls, base_dir: str, task_name: str, requested_metric_key: str = None):
        """
        Carica TUTTE le metriche cognitive disponibili per il task selezionato.
        """
        metrics_map = {}
        task_path = os.path.join(base_dir, 'ANALYSIS_RES', task_name)
        if not os.path.isdir(task_path):
            return metrics_map

        for m_key, mcfg in cst.METRICS_CONFIG.items():
            idx, fname = mcfg['idx'], mcfg['fname']
            fpath = os.path.join(task_path, f'{idx}_{fname}', f'{idx}_{task_name}_{fname}.csv')
            if os.path.isfile(fpath):
                try:
                    metrics_map[m_key] = pd.read_csv(fpath)
                    print(f"Algo metric loaded: {os.path.basename(fpath)}")
                except Exception as e:
                    print(f"Error loading {fpath}: {e}")
        
        return metrics_map
