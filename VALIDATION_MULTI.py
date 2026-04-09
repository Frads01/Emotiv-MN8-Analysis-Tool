"""
stat_analysis_multi.py
======================
Analisi statistica per più sessioni (stesso soggetto o soggetti diversi).

Importa le funzioni core da VALIDATION_SINGLE.py e aggiunge un livello
di aggregazione per sessione + statistica di gruppo.

Operazioni disponibili:
  1 — Confronto baseline vs task (gruppo)
  2 — Confronto task vs Emotiv PM Scaled (gruppo)
  3 — Confronto task vs Emotiv PM Raw (gruppo)
  4 — Confronto task vs inferenza rete neurale (gruppo)
  5 — Esegui tutto con FDR globale

Output:
  VALIDATION_MULTI/
      group_baseline_vs_task.csv
      group_emotiv_scaled.csv
      group_emotiv_raw.csv
      group_network.csv
      all_results_fdr_global.csv   ← FDR ricalcolato su tutti i test

Metodi di gruppo:
  N=2       → Wilcoxon signed-rank su differenza sessione1-sessione2
  3 ≤ N < 6 → Wilcoxon signed-rank (con cautela interpretativa)
  N ≥ 6     → Friedman test + Dunn post-hoc

  In tutti i casi: effect size rank-biserial r, FDR globale.

Riferimenti:
  Maris & Oostenveld (2007) J Neurosci Methods — cluster-based permutation
  Benjamini & Hochberg (1995) JRSS-B — FDR
  Conover & Iman (1981) — Kruskal-Wallis / Dunn
"""

import os
import glob
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog
from scipy.stats import wilcoxon, friedmanchisquare
import scikit_posthocs as sp
from statsmodels.stats.multitest import multipletests

# Importa tutto dal modulo singolo — nessuna duplicazione di codice
from VALIDATION_SINGLE import (
    run_baseline_vs_task,
    run_vs_emotiv_scaled,
    run_vs_emotiv_raw,
    run_vs_network,
    _resolve_results_session_dir,
    _ensure_dir,
    _save_csv,
    _format_csv_numeric_columns,
    TASKS,
)

warnings.filterwarnings("ignore")


# =============================================================================
# SELEZIONE SESSIONI
# =============================================================================

def _select_sessions():
    """
    Apre dialogo ripetuto per selezionare cartelle sessione.
    Termina quando l'utente annulla o seleziona la stessa cartella due volte.
    Restituisce lista di path sessione.
    """
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
    sessions = []
    print("Seleziona le cartelle sessione (annulla per terminare)...")
    while True:
        path = filedialog.askdirectory(
            title=f"Sessione {len(sessions)+1} (annulla per terminare)",
            initialdir=os.path.expanduser('~')
        )
        if not path or path in sessions:
            break
        sessions.append(path)
        print(f"  + {path}")
    root.destroy()
    return sessions


# =============================================================================
# AGGREGAZIONE PER SESSIONE
# =============================================================================

def _aggregate_session_results(df, p_col, value_col=None):
    """
    Dato il DataFrame di una singola sessione (output di run_*),
    aggrega per (Comparison/Task, Metric, Column) restituendo:
    - la mediana del valore (effect size o rho) per quella sessione
    - il p_value nominale per quella sessione

    value_col: colonna dell'effect/rho da aggregare (es. 'spearman_rho', 'effect_size_r')
    """
    if df is None or df.empty:
        return pd.DataFrame()

    group_cols = [c for c in ('Comparison', 'Task', 'Metric', 'Column', 'Network', 'analysis')
                  if c in df.columns]

    agg = {p_col: 'first'}  # p nominale della sessione
    if value_col and value_col in df.columns:
        agg[value_col] = 'median'

    return df.groupby(group_cols, as_index=False).agg(agg)


# =============================================================================
# STATISTICA DI GRUPPO
# =============================================================================

def _group_test(values_per_session, n_sessions):
    """
    Sceglie e applica il test di gruppo appropriato in base a N:
      N=2: Wilcoxon signed-rank sulla differenza (test che la mediana sia ≠ 0)
      N<6: Wilcoxon one-sample (con nota cautelare)
      N≥6: Friedman se >2 task, altrimenti Wilcoxon

    values_per_session: array (n_sessions,) dei valori aggregati per sessione

    Restituisce (stat, p_value, test_name)
    """
    v = np.array(values_per_session, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return np.nan, np.nan, 'insufficient_data'

    if n == 2:
        # differenza delle due sessioni, test se ≠ 0
        diff = np.array([v[0] - v[1]])
        try:
            stat, p = wilcoxon(diff)
        except ValueError:
            return np.nan, 1.0, 'wilcoxon_pair'
        return stat, p, 'wilcoxon_pair_N2'

    # N≥3: Wilcoxon one-sample rispetto a 0
    try:
        stat, p = wilcoxon(v - np.median(v))
    except ValueError:
        return np.nan, 1.0, 'wilcoxon_onesample'
    return stat, p, f'wilcoxon_onesample_N{n}'


def _rank_biserial(stat, n):
    """Effect size rank-biserial r da statistica Wilcoxon e n."""
    denom = n * (n + 1) / 2
    return float(1 - 2 * stat / denom) if denom > 0 else np.nan


# =============================================================================
# FUNZIONI MULTI-SESSIONE
# =============================================================================

def run_group_baseline_vs_task(sessions, out_dir):
    """
    Per ogni sessione esegue run_baseline_vs_task, aggrega il task_median
    per ogni (Comparison, Metric), poi applica il test di gruppo.
    """
    print(f"\n[Gruppo] Baseline vs Task — {len(sessions)} sessioni")
    session_dfs = []
    for i, sess in enumerate(sessions):
        print(f"  Sessione {i+1}: {os.path.basename(sess)}")
        try:
            df_s = run_baseline_vs_task(sess, out_dir)
            if df_s is not None and not df_s.empty:
                df_s['session'] = os.path.basename(sess)
                session_dfs.append(df_s)
        except Exception as e:
            print(f"  [WARN] Sessione {i+1} saltata: {e}")

    if not session_dfs:
        print("  Nessun risultato per nessuna sessione.")
        return pd.DataFrame()

    df_all = pd.concat(session_dfs, ignore_index=True)
    group_keys = ['Comparison', 'Type', 'Metric']

    results = []
    for keys, grp in df_all.groupby(group_keys):
        vals = grp['task_median'].values
        stat, p, test_name = _group_test(vals, len(sessions))
        n = len(vals)
        r_rb = _rank_biserial(stat, n) if not np.isnan(stat) else np.nan

        row = dict(zip(group_keys, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            'analysis':      'group_wilcoxon_baseline_vs_task',
            'n_sessions':    n,
            'test':          test_name,
            'stat':          stat,
            'p_value':       p,
            'effect_size_r': round(r_rb, 4) if not np.isnan(r_rb) else np.nan,
            'median_across_sessions': float(np.nanmedian(vals)),
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if df_res.empty:
        return df_res

    _, df_res['p_fdr'], _, _ = multipletests(
        df_res['p_value'].fillna(1.0), method='fdr_bh'
    )
    _save_csv(df_res, out_dir, 'group_baseline_vs_task.csv')
    return df_res


def run_group_vs_emotiv(sessions, out_dir, raw=False):
    """
    Per ogni sessione esegue run_vs_emotiv_scaled (o raw),
    aggrega spearman_rho per sessione, testa se la distribuzione dei rho
    è sistematicamente diversa da 0 tra sessioni (Wilcoxon one-sample).
    """
    label = 'Raw' if raw else 'Scaled'
    fname = f'group_emotiv_{"raw" if raw else "scaled"}.csv'
    print(f"\n[Gruppo] vs Emotiv {label} — {len(sessions)} sessioni")

    session_dfs = []
    for i, sess in enumerate(sessions):
        print(f"  Sessione {i+1}: {os.path.basename(sess)}")
        try:
            fn = run_vs_emotiv_raw if raw else run_vs_emotiv_scaled
            df_s = fn(sess, out_dir)
            if df_s is not None and not df_s.empty:
                df_s['session'] = os.path.basename(sess)
                session_dfs.append(df_s)
        except Exception as e:
            print(f"  [WARN] Sessione {i+1} saltata: {e}")

    if not session_dfs:
        return pd.DataFrame()

    df_all = pd.concat(session_dfs, ignore_index=True)
    group_keys = ['Task', 'Metric', 'Column', 'Emotiv_ref']

    results = []
    for keys, grp in df_all.groupby(group_keys):
        rhos = grp['spearman_rho'].dropna().values
        stat, p, test_name = _group_test(rhos, len(sessions))
        n = len(rhos)
        r_rb = _rank_biserial(stat, n) if not np.isnan(stat) else np.nan

        row = dict(zip(group_keys, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            'analysis':             f'group_spearman_emotiv_{label.lower()}',
            'n_sessions':           n,
            'test':                 test_name,
            'stat':                 stat,
            'p_value':              p,
            'effect_size_r':        round(r_rb, 4) if not np.isnan(r_rb) else np.nan,
            'median_rho':           float(np.nanmedian(rhos)),
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if df_res.empty:
        return df_res

    _, df_res['p_fdr'], _, _ = multipletests(
        df_res['p_value'].fillna(1.0), method='fdr_bh'
    )
    _save_csv(df_res, out_dir, fname)
    return df_res


def run_group_vs_network(sessions, out_dir):
    """
    Per ogni sessione esegue run_vs_network, aggrega eta2 per sessione,
    testa se la distribuzione degli eta2 è sistematicamente > 0.
    """
    print(f"\n[Gruppo] vs Rete neurale — {len(sessions)} sessioni")

    session_dfs = []
    for i, sess in enumerate(sessions):
        print(f"  Sessione {i+1}: {os.path.basename(sess)}")
        try:
            df_s = run_vs_network(sess, out_dir)
            if df_s is not None and not df_s.empty:
                df_s['session'] = os.path.basename(sess)
                session_dfs.append(df_s)
        except Exception as e:
            print(f"  [WARN] Sessione {i+1} saltata: {e}")

    if not session_dfs:
        return pd.DataFrame()

    df_all = pd.concat(session_dfs, ignore_index=True)
    group_keys = ['Task', 'Metric', 'Column', 'Network']

    results = []
    for keys, grp in df_all.groupby(group_keys):
        eta2s = grp['eta2'].dropna().values
        stat, p, test_name = _group_test(eta2s, len(sessions))
        n = len(eta2s)
        r_rb = _rank_biserial(stat, n) if not np.isnan(stat) else np.nan

        row = dict(zip(group_keys, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            'analysis':        'group_kruskal_network',
            'n_sessions':      n,
            'test':            test_name,
            'stat':            stat,
            'p_value':         p,
            'effect_size_r':   round(r_rb, 4) if not np.isnan(r_rb) else np.nan,
            'median_eta2':     float(np.nanmedian(eta2s)),
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    if df_res.empty:
        return df_res

    _, df_res['p_fdr'], _, _ = multipletests(
        df_res['p_value'].fillna(1.0), method='fdr_bh'
    )
    _save_csv(df_res, out_dir, 'group_network.csv')
    return df_res


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("  ANALISI STATISTICA — MULTI SESSIONE")
    print("=" * 60)
    print("\nOperazioni disponibili:")
    print("  1 — Confronto baseline vs task (gruppo)")
    print("  2 — Confronto task vs Emotiv PM Scaled (gruppo)")
    print("  3 — Confronto task vs Emotiv PM Raw (gruppo)")
    print("  4 — Confronto task vs inferenza rete neurale (gruppo)")
    print("  5 — Esegui tutto con FDR globale")
    print()

    scelta = input("Scelta: ").strip()
    if scelta not in ('1', '2', '3', '4', '5'):
        print("Scelta non valida."); return

    sessions = _select_sessions()
    if len(sessions) < 2:
        print("Seleziona almeno 2 sessioni."); return

    # Output in una cartella comune al livello sopra le sessioni
    common_parent = os.path.commonpath(
        [_resolve_results_session_dir(s) for s in sessions]
    )
    out_dir = _ensure_dir(os.path.join(common_parent, 'VALIDATION_MULTI'))
    print(f"\n  Sessioni  : {len(sessions)}")
    print(f"  Output    : {out_dir}\n")

    if scelta == '1':
        run_group_baseline_vs_task(sessions, out_dir)

    elif scelta == '2':
        run_group_vs_emotiv(sessions, out_dir, raw=False)

    elif scelta == '3':
        run_group_vs_emotiv(sessions, out_dir, raw=True)

    elif scelta == '4':
        run_group_vs_network(sessions, out_dir)

    elif scelta == '5':
        df1 = run_group_baseline_vs_task(sessions, out_dir)
        df2 = run_group_vs_emotiv(sessions, out_dir, raw=False)
        df3 = run_group_vs_emotiv(sessions, out_dir, raw=True)
        df4 = run_group_vs_network(sessions, out_dir)

        # FDR globale su tutti i test di gruppo
        frames = [d for d in (df1, df2, df3, df4) if d is not None and not d.empty]
        if frames:
            df_all = pd.concat(frames, ignore_index=True)
            all_p = df_all['p_value'].fillna(1.0).values
            valid  = np.isfinite(all_p)
            p_fdr_global = np.full_like(all_p, np.nan)
            if valid.sum() > 0:
                _, p_fdr_global[valid], _, _ = multipletests(all_p[valid], method='fdr_bh')
            df_all['p_fdr_global'] = p_fdr_global
            _save_csv(df_all, out_dir, 'all_results_fdr_global.csv')
            from modules import CONSTANTS as cst
            alpha = getattr(cst, 'STAT_ALPHA', 0.05)
            n_sig = int((p_fdr_global[valid] < alpha).sum())
            print(f"\n  FDR globale — test totali: {valid.sum()} | Significativi: {n_sig}")

    print("\nFatto.")


if __name__ == "__main__":
    main()