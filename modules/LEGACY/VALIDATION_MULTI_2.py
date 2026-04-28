"""
stat_analysis_multi.py
======================
Analisi statistica aggregata per più sessioni/soggetti.

Importa le funzioni core da `VALIDATION_SINGLE.py` e aggrega i risultati
per eseguire test di gruppo (second-level analysis).

Operazioni disponibili:
  1 — Confronto baseline vs task (gruppo)
  2 — Confronto task vs Emotiv PM Scaled (gruppo)
  3 — Confronto task vs Emotiv PM Raw (gruppo)
  4 — Confronto task vs inferenza rete neurale (gruppo)
  5 — Esegui tutto (1-4) con FDR globale
  6 — Plot aggregato metriche ratio per task

Output:
  RESULTS/VALIDATION_MULTI/
      group_baseline_vs_task.csv
      group_emotiv_scaled.csv
      group_emotiv_raw.csv
      group_network.csv
      ratio_metrics_by_task.png
      all_results_fdr_global.csv

Metodologia:
  Per ogni metrica/confronto, estrae il valore sintetico della sessione 
  (es. median_diff o spearman_rho) e testa se la distribuzione di tali valori 
  tra i soggetti è sistematicamente diversa da zero tramite Wilcoxon signed-rank test.
"""

import os
import glob
import re
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import tkinter as tk
from tkinter import filedialog
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# Import costanti e utilities da SINGLE
from VALIDATION_SINGLE import (
    run_baseline_vs_task,
    run_vs_emotiv_scaled,
    run_vs_emotiv_raw,
    run_vs_network,
    _resolve_results_session_dir,
    _ensure_dir,
    _save_csv,
    _format_csv_numeric_columns,
    interpret_correlation,
    ALL_TASKS_ORDERED,
    TASK_SHORT_LABELS,
    RATIO_METRIC_CFG,
)
from modules import CONSTANTS as cst

warnings.filterwarnings("ignore")

RESULTS_ROOT = os.path.join(os.getcwd(), '../../RESULTS')
MULTI_OUT_DIR = os.path.join(RESULTS_ROOT, 'VALIDATION_MULTI')

# =============================================================================
# UTILS
# =============================================================================

def _list_all_sessions():
    """Trova tutte le cartelle in RECORDS che iniziano per Sub."""
    records_dir = os.path.join(os.getcwd(), '../../RECORDS')
    if not os.path.isdir(records_dir):
        return []
    valid_name = re.compile(r"^Sub\d+")
    return sorted([
        os.path.join(records_dir, d)
        for d in os.listdir(records_dir)
        if os.path.isdir(os.path.join(records_dir, d)) and valid_name.match(d)
    ])


def _group_test(values):
    """
    Test di Wilcoxon signed-rank (one-sample) per verificare se la distribuzione
    di valori (es. rho o diff) tra i soggetti è significativamente diversa da 0.
    """
    v = np.array(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:  # Wilcoxon richiede almeno 3-5 campioni per avere senso
        return np.nan, np.nan, np.nan, 'insufficient_data'

    try:
        # Test se la distribuzione è centrata sullo 0
        res = wilcoxon(v)
        stat, p = res.statistic, res.pvalue
        
        # Effect size r = abs(Z) / sqrt(N)
        mu_w = n * (n + 1) / 4
        sigma_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z_val = (stat - mu_w) / (sigma_w + 1e-10)
        eff_size = abs(z_val) / np.sqrt(n)
        
        return stat, p, eff_size, f'wilcoxon_n{n}'
    except Exception:
        return np.nan, np.nan, np.nan, 'error'


# =============================================================================
# CORE MULTI FUNCTIONS
# =============================================================================

def run_group_baseline_vs_task(sessions, out_dir):
    print(f"\n[MULTI] Baseline vs Task - Aggregazione su {len(sessions)} sessioni")
    all_session_data = []

    for sess in sessions:
        # Esegue l'analisi singola (silenziosamente per non intasare il log)
        # Passiamo out_dir temporaneo o nullo per non sporcare le cartelle individuali se non necessario,
        # ma SINGLE salva comunque in VALIDATION della sessione.
        try:
            df = run_baseline_vs_task(sess, _ensure_dir(os.path.join(_resolve_results_session_dir(sess), 'VALIDATION')))
            if df is not None and not df.empty:
                df['session'] = os.path.basename(sess)
                # Calcoliamo la differenza media/mediana per il test di gruppo
                # In single avevamo 'task_mean' e 'baseline_mean'
                df['diff'] = df['task_mean'] - df['baseline_mean']
                all_session_data.append(df)
        except Exception as e:
            print(f"  [SKIP] {os.path.basename(sess)}: {e}")

    if not all_session_data:
        return pd.DataFrame()

    df_total = pd.concat(all_session_data, ignore_index=True)
    group_keys = ['Comparison', 'Type', 'Metric']
    
    results = []
    for keys, grp in df_total.groupby(group_keys):
        diffs = grp['diff'].dropna().values
        stat, p, es, tname = _group_test(diffs)
        
        row = dict(zip(group_keys, keys))
        row.update({
            'analysis': 'group_wilcoxon_baseline_vs_task',
            'n_sessions': len(diffs),
            'W_stat': stat,
            'p_value': p,
            'effect_size_r': es,
            'test_name': tname,
            'mean_diff_global': np.mean(diffs),
            'median_diff_global': np.median(diffs)
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if not df_res.empty:
        _, df_res['p_fdr'], _, _ = multipletests(df_res['p_value'].fillna(1.0), method='fdr_bh')
        _save_csv(_format_csv_numeric_columns(df_res, ['W_stat', 'p_value', 'p_fdr', 'effect_size_r']), 
                  out_dir, 'group_baseline_vs_task.csv')
    return df_res


def run_group_vs_emotiv(sessions, out_dir, raw=False):
    label = "Raw" if raw else "Scaled"
    fname = "group_emotiv_raw.csv" if raw else "group_emotiv_scaled.csv"
    print(f"\n[MULTI] vs Emotiv {label} - Aggregazione su {len(sessions)} sessioni")
    
    all_session_data = []
    func = run_vs_emotiv_raw if raw else run_vs_emotiv_scaled

    for sess in sessions:
        try:
            df = func(sess, _ensure_dir(os.path.join(_resolve_results_session_dir(sess), 'VALIDATION')))
            if df is not None and not df.empty:
                df['session'] = os.path.basename(sess)
                all_session_data.append(df)
        except Exception as e:
            print(f"  [SKIP] {os.path.basename(sess)}: {e}")

    if not all_session_data:
        return pd.DataFrame()

    df_total = pd.concat(all_session_data, ignore_index=True)
    group_keys = ['Task', 'Metric', 'Column', 'Emotiv_ref']
    
    results = []
    for keys, grp in df_total.groupby(group_keys):
        rhos = grp['spearman_rho'].dropna().values
        stat, p, es, tname = _group_test(rhos)
        
        # Per DTW facciamo solo media/mediana descrittiva di gruppo
        dtws = grp['dtw_distance'].dropna().values if 'dtw_distance' in grp.columns else []

        row = dict(zip(group_keys, keys))
        row.update({
            'analysis': f'group_spearman_emotiv_{label.lower()}',
            'n_sessions': len(rhos),
            'W_stat': stat,
            'p_value': p,
            'effect_size_r': es,
            'median_rho_global': np.median(rhos),
            'mean_rho_global': np.mean(rhos),
            'median_dtw_global': np.median(dtws) if len(dtws)>0 else np.nan
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if not df_res.empty:
        _, df_res['p_fdr'], _, _ = multipletests(df_res['p_value'].fillna(1.0), method='fdr_bh')
        _save_csv(_format_csv_numeric_columns(df_res, ['W_stat', 'p_value', 'p_fdr', 'effect_size_r']), 
                  out_dir, fname)
    return df_res


def run_group_vs_network(sessions, out_dir):
    print(f"\n[MULTI] vs Rete Neurale - Aggregazione su {len(sessions)} sessioni")
    all_session_data = []

    for sess in sessions:
        try:
            df = run_vs_network(sess, _ensure_dir(os.path.join(_resolve_results_session_dir(sess), 'VALIDATION')))
            if df is not None and not df.empty:
                df['session'] = os.path.basename(sess)
                all_session_data.append(df)
        except Exception as e:
            print(f"  [SKIP] {os.path.basename(sess)}: {e}")

    if not all_session_data:
        return pd.DataFrame()

    df_total = pd.concat(all_session_data, ignore_index=True)
    group_keys = ['Task', 'Metric', 'Column', 'Network']
    
    results = []
    for keys, grp in df_total.groupby(group_keys):
        # Spearman rho di gruppo (metrica principale)
        rhos = grp['spearman_rho'].dropna().values
        stat, p, es, tname = _group_test(rhos)

        # MAE/RMSE/Pearson descrittivi
        maes  = grp['mae'].dropna().values
        rmses = grp['rmse'].dropna().values
        rs    = grp['pearson_r'].dropna().values

        row = dict(zip(group_keys, keys))
        row.update({
            'analysis':           'group_spearman_network',
            'n_sessions':         len(rhos),
            'W_stat':             stat,
            'p_value':            p,
            'effect_size_r':      es,
            'median_spearman_rho': np.median(rhos) if len(rhos) > 0 else np.nan,
            'mean_mae':           np.mean(maes)  if len(maes)  > 0 else np.nan,
            'mean_rmse':          np.mean(rmses) if len(rmses) > 0 else np.nan,
            'median_pearson_r':   np.median(rs)  if len(rs)    > 0 else np.nan,
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if not df_res.empty:
        _, df_res['p_fdr'], _, _ = multipletests(df_res['p_value'].fillna(1.0), method='fdr_bh')
        _save_csv(_format_csv_numeric_columns(df_res, ['W_stat', 'p_value', 'p_fdr', 'effect_size_r']),
                  out_dir, 'group_network.csv')
    return df_res


def run_plot_ratio_by_task_multi(sessions, out_dir):
    """Plot violino aggregato su tutti i soggetti."""
    print(f"\n[MULTI] Plot Ratio Aggregato - {len(sessions)} sessioni")
    collected = {mk: {} for mk in RATIO_METRIC_CFG}

    for sess in sessions:
        results_session = _resolve_results_session_dir(sess)
        for task in ALL_TASKS_ORDERED:
            for mk, cfg in RATIO_METRIC_CFG.items():
                pattern = os.path.join(results_session, 'ANALYSIS_RES', task, '**', cfg['file_glob'])
                matches = [p for p in glob.glob(pattern, recursive=True) if not p.lower().endswith('_norm_global.csv')]
                if not matches: continue
                try:
                    df = pd.read_csv(matches[0])
                    col = cfg['column'] if cfg['column'] in df.columns else None
                    if not col: continue
                    vals = pd.to_numeric(df[col], errors='coerce').dropna().values
                    if len(vals) > 0:
                        if task not in collected[mk]: collected[mk][task] = []
                        collected[mk][task].extend(vals)
                except Exception: pass

    if all(not d for d in collected.values()):
        print("  [WARN] Nessun dato ratio trovato.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle("Distribuzioni Aggregate Metriche Ratio (Tutti i Soggetti)", fontsize=14, fontweight='bold')

    for ax, (mk, cfg) in zip(axes, RATIO_METRIC_CFG.items()):
        task_data = collected[mk]
        present = [t for t in ALL_TASKS_ORDERED if t in task_data and len(task_data[t]) > 0]
        if not present:
            ax.set_title(cfg['label']); ax.text(0.5, 0.5, 'N/D', ha='center', va='center', transform=ax.transAxes); continue

        all_vals = [task_data[t] for t in present]
        color = cfg['color']

        # Violin plot
        parts = ax.violinplot(all_vals, showmedians=True, showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_edgecolor('black')
            pc.set_alpha(0.6)
        parts['cmedians'].set_edgecolor('black')

        ax.set_title(cfg['label'], fontweight='bold')
        ax.set_xticks(range(1, len(present) + 1))
        ax.set_xticklabels([TASK_SHORT_LABELS.get(t, t) for t in present])
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = os.path.join(out_dir, 'ratio_metrics_by_task_multi.png')
    plt.savefig(save_path, dpi=200)
    print(f"  Salvato: {save_path}")
    if not cst.NON_INTERACTIVE:
        plt.show()


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analisi statistica aggregata (multi-soggetto)")
    parser.add_argument("--mode", default=None, choices=["1", "2", "3", "4", "5", "6", "all"])
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    # Mock CONSTANTS if needed or use it
    setattr(cst, 'NON_INTERACTIVE', args.non_interactive)

    print("=" * 60)
    print("  ANALISI STATISTICA AGGREGATA (MULTI-SOGGETTO)")
    print("=" * 60)

    sessions = _list_all_sessions()
    if not sessions:
        print("[ERR] Nessuna sessione 'SubXXX' trovata in RECORDS/")
        return

    out_dir = _ensure_dir(MULTI_OUT_DIR)
    print(f"Sessioni trovate: {len(sessions)}")
    print(f"Output: {out_dir}\n")

    while True:
        if not args.non_interactive:
            print("Operazioni disponibili:")
            print("  1 — Baseline vs Task (Wilcoxon di gruppo)")
            print("  2 — vs Emotiv PM Scaled (Spearman di gruppo)")
            print("  3 — vs Emotiv PM Raw (Spearman di gruppo)")
            print("  4 — vs Rete Neurale (Pearson di gruppo)")
            print("  5 — Esegui tutto (1-4) con FDR globale")
            print("  6 — Plot aggregato metriche ratio")
            print("  0 — Esci")
            print()

        if args.mode:
            scelta = args.mode if args.mode != "all" else "5"
            args.mode = None
        else:
            if args.non_interactive: break
            scelta = input("Scelta: ").strip()

        if scelta == '0': break

        if scelta == '1':
            run_group_baseline_vs_task(sessions, out_dir)
        elif scelta == '2':
            run_group_vs_emotiv(sessions, out_dir, raw=False)
        elif scelta == '3':
            run_group_vs_emotiv(sessions, out_dir, raw=True)
        elif scelta == '4':
            run_group_vs_network(sessions, out_dir)
        elif scelta == '5':
            print("-- Esecuzione completa (FDR locale per analisi di gruppo) --")
            run_group_baseline_vs_task(sessions, out_dir)
            run_group_vs_emotiv(sessions, out_dir, raw=False)
            run_group_vs_emotiv(sessions, out_dir, raw=True)
            run_group_vs_network(sessions, out_dir)

        elif scelta == '6':
            run_plot_ratio_by_task_multi(sessions, out_dir)

        if args.non_interactive: break

    print("\nFinito.")

if __name__ == "__main__":
    main()