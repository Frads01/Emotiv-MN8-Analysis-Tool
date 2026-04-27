"""
VALIDATION_MULTI.py
===================
Analisi aggregata su più soggetti.

Raccoglie i risultati di VALIDATION_SINGLE per ogni soggetto e calcola:
1. Media e deviazione standard per ogni confronto (baseline vs task, vs emotiv, vs network).
2. T-test a campione unico sugli effect size (Cohen's d) per i confronti baseline vs task.
3. Correlazione media (Spearman) per i confronti vs Emotiv.
4. MAE/RMSE medio per i confronti vs rete neurale.

Nota sulla directory base:
  Deve essere la cartella radice che contiene le sottocartelle RECORDS/ e RESULTS/.
  Esempio: C:/Users/.../python/analysis/
"""

import os
import glob
import argparse
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

from modules import CONSTANTS as cst

# =============================================================================
# CONFIGURAZIONE
# =============================================================================

VALIDATION_FILENAME_MAP = {
    'baseline': 'statistical_comparison_results.csv',
    'emotiv':   'comparison_emotiv.csv',
    'network':  'comparison_network.csv'
}


def _select_root_folder():
    root = tk.Tk(); root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title="Seleziona cartella radice (contiene RECORDS/ e RESULTS/)")
    root.destroy()
    return path or None


def _swap_root_dir(path, src_root, dst_root):
    if not path:
        return path
    norm_path = os.path.normpath(path)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]
    for i, part in enumerate(parts):
        if part.lower() == src_root.lower().strip(os.sep).split(os.sep)[-1]:
            parts[i] = dst_root.strip(os.sep).split(os.sep)[-1]
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
            return f"{drive}{mapped_tail}" if drive else mapped_tail
    return None


def _collect_subject_data(root_dir):
    records_dir = os.path.join(root_dir, 'RECORDS')
    if not os.path.isdir(records_dir):
        print(f"[ERROR] Cartella RECORDS non trovata in {root_dir}")
        return []

    # Cerca tutte le cartelle soggetto (SubXX_...)
    subject_dirs = [
        d for d in glob.glob(os.path.join(records_dir, 'Sub*'))
        if os.path.isdir(d)
    ]
    
    if not subject_dirs:
        print(f"[WARN] Nessuna cartella soggetto trovata in {records_dir}")
        return []

    subjects_payload = []
    for s_dir in subject_dirs:
        s_id = os.path.basename(s_dir)
        # La cartella risultati corrispondente
        res_dir = os.path.join(root_dir, 'RESULTS', s_id, 'VALIDATION')
        
        if not os.path.isdir(res_dir):
            print(f"  [SKIP] {s_id}: cartella VALIDATION non trovata in RESULTS")
            continue

        payload = {'id': s_id, 'files': {}}
        found_any = False
        for key, fname in VALIDATION_FILENAME_MAP.items():
            fpath = os.path.join(res_dir, fname)
            if os.path.isfile(fpath):
                payload['files'][key] = fpath
                found_any = True
        
        if found_any:
            subjects_payload.append(payload)
    
    return subjects_payload


# =============================================================================
# ANALISI AGGREGATA
# =============================================================================

def run_aggregate_baseline(payloads, out_dir):
    """
    Aggrega statistical_comparison_results.csv.
    Esegue t-test one-sample sugli effect size (d) per ogni confronto (bl vs task, metric).
    """
    all_df = []
    for p in payloads:
        if 'baseline' in p['files']:
            df = pd.read_csv(p['files']['baseline'])
            df['subject'] = p['id']
            all_df.append(df)
    
    if not all_df: return None
    df_long = pd.concat(all_df, ignore_index=True)
    
    # Raggruppa per Comparison, Type, Metric
    grouped = df_long.groupby(['Comparison', 'Type', 'Metric'])
    
    summary = []
    for (comp, mtype, metric), group in grouped:
        d_vals = group['effect_size_d'].dropna().values
        if len(d_vals) < 2: continue
        
        # T-test sugli effect size rispetto a 0
        t_stat, p_val = ttest_1samp(d_vals, 0.0)
        
        summary.append({
            'Comparison': comp,
            'Type': mtype,
            'Metric': metric,
            'N_subjects': len(d_vals),
            'd_mean': np.mean(d_vals),
            'd_std': np.std(d_vals, ddof=1),
            't_stat_agg': t_stat,
            'p_value_agg': p_val
        })
    
    df_sum = pd.DataFrame(summary)
    if not df_sum.empty:
        _, df_sum['p_fdr_agg'], _, _ = multipletests(df_sum['p_value_agg'], method='fdr_bh')
    
    df_sum.to_csv(os.path.join(out_dir, 'aggregate_baseline_vs_task.csv'), index=False)
    print(f"  Salvato: aggregate_baseline_vs_task.csv ({len(df_sum)} righe)")
    return df_sum


def run_aggregate_emotiv(payloads, out_dir):
    """
    Aggrega comparison_emotiv.csv.
    Calcola rho medio e p-value aggregato.
    """
    all_df = []
    for p in payloads:
        if 'emotiv' in p['files']:
            df = pd.read_csv(p['files']['emotiv'])
            df['subject'] = p['id']
            all_df.append(df)
    
    if not all_df: return None
    df_long = pd.concat(all_df, ignore_index=True)
    
    # Raggruppa per Task, Metric, Column
    grouped = df_long.groupby(['Task', 'Metric', 'Column'])
    
    summary = []
    for (task, metric, col), group in grouped:
        rho_vals = group['spearman_rho'].dropna().values
        if len(rho_vals) < 2: continue
        
        summary.append({
            'Task': task,
            'Metric': metric,
            'Column': col,
            'N_subjects': len(rho_vals),
            'rho_mean': np.mean(rho_vals),
            'rho_std': np.std(rho_vals, ddof=1),
            'agreement_mean': group['dir_agreement'].mean() if 'dir_agreement' in group.columns else np.nan
        })
    
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(os.path.join(out_dir, 'aggregate_vs_emotiv.csv'), index=False)
    print(f"  Salvato: aggregate_vs_emotiv.csv ({len(df_sum)} righe)")
    return df_sum


def run_aggregate_network(payloads, out_dir):
    """
    Aggrega comparison_network.csv.
    """
    all_df = []
    for p in payloads:
        if 'network' in p['files']:
            df = pd.read_csv(p['files']['network'])
            df['subject'] = p['id']
            all_df.append(df)
    
    if not all_df: return None
    df_long = pd.concat(all_df, ignore_index=True)
    
    grouped = df_long.groupby(['Task', 'Metric', 'Network'])
    
    summary = []
    for (task, metric, net), group in grouped:
        mae_vals = group['mae'].dropna().values
        r_vals = group['pearson_r'].dropna().values
        if len(mae_vals) < 2: continue
        
        summary.append({
            'Task': task,
            'Metric': metric,
            'Network': net,
            'N_subjects': len(mae_vals),
            'mae_mean': np.mean(mae_vals),
            'rmse_mean': group['rmse'].mean(),
            'r_mean': np.mean(r_vals) if len(r_vals) > 0 else np.nan
        })
    
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(os.path.join(out_dir, 'aggregate_vs_network.csv'), index=False)
    print(f"  Salvato: aggregate_vs_network.csv ({len(df_sum)} righe)")
    return df_sum


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analisi statistica aggregata multi-soggetto")
    parser.add_argument("--root-dir", default=None, help="Cartella radice contenente RECORDS/ e RESULTS/")
    args = parser.parse_args()

    print("=" * 60)
    print("  ANALISI STATISTICA AGGREGATA -- MULTI SOGGETTO")
    print("=" * 60)

    root_dir = args.root_dir or _select_root_folder()
    if not root_dir:
        return

    payloads = _collect_subject_data(root_dir)
    if not payloads:
        print("[ABORT] Nessun dato valido trovato.")
        return

    print(f"\nSoggetti trovati con analisi VALIDATION: {len(payloads)}")
    
    out_dir = os.path.join(root_dir, 'RESULTS', 'AGGREGATE_VALIDATION')
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output: {out_dir}\n")

    print("[1/3] Aggregazione Baseline vs Task...")
    run_aggregate_baseline(payloads, out_dir)
    
    print("[2/3] Aggregazione vs Emotiv...")
    run_aggregate_emotiv(payloads, out_dir)
    
    print("[3/3] Aggregazione vs Network...")
    run_aggregate_network(payloads, out_dir)

    print("\nFatto.")


if __name__ == "__main__":
    main()
