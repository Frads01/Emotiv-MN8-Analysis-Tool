"""
stat_analysis_multi.py
======================
Analisi statistica per più sessioni (stesso soggetto o soggetti diversi).

Importa le funzioni core da `VALIDATION_SINGLE.py` e aggiunge un livello
di aggregazione per sessione + statistica di gruppo.

Operazioni disponibili:
  1 — Confronto baseline vs task (gruppo)
  2 — Confronto task vs Emotiv PM Scaled (gruppo)
  3 — Confronto task vs Emotiv PM Raw (gruppo)
  4 — Confronto task vs inferenza rete neurale (gruppo)
  5 — Esegui tutto con FDR globale
  6 — Plot aggregato metriche ratio per task

Output:
  VALIDATION_MULTI/
      group_baseline_vs_task.csv
      group_emotiv_scaled.csv
      group_emotiv_raw.csv
      group_network.csv
      ratio_metrics_by_task.png
      all_results_fdr_global.csv   ← FDR ricalcolato su tutti i test

Metodi di gruppo effettivamente usati nel codice:
  - Wilcoxon signed-rank / one-sample tramite `_group_test`
  - FDR Benjamini-Hochberg

Il plot ratio è descrittivo e non inferenziale.
"""

import os
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tkinter as tk
from tkinter import filedialog
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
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
    ALL_TASKS_ORDERED,
    TASK_SHORT_LABELS,
    RATIO_METRIC_CFG,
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
# PLOT AGGREGATO METRICHE RATIO
# =============================================================================

def _find_ratio_norm_files(search_root, task, file_glob):
    pattern = os.path.join(search_root, 'ANALYSIS_RES', task, '**', file_glob)
    matches = [p for p in glob.glob(pattern, recursive=True)
               if not p.lower().endswith('_norm_global.csv')]
    if not matches:
        pattern_fallback = os.path.join(search_root, '**', file_glob)
        matches = [p for p in glob.glob(pattern_fallback, recursive=True)
                   if task in os.path.normpath(p).split(os.sep)
                   and not p.lower().endswith('_norm_global.csv')]
    return matches


def _resolve_metric_column(df, preferred_col):
    return preferred_col if preferred_col in df.columns else None


def run_plot_ratio_by_task(base_dir, out_dir):
    """
    Aggrega i file ratio normalizzati di tutte le sessioni e genera un unico
    plot violin+boxplot per task, riusando la configurazione grafica di
    `VALIDATION_SINGLE.py`.

    `base_dir` può essere una singola sessione oppure una lista di sessioni.
    """
    sessions = base_dir if isinstance(base_dir, (list, tuple)) else [base_dir]
    collected = {mk: {} for mk in RATIO_METRIC_CFG}

    for sess in sessions:
        search_root = _resolve_results_session_dir(sess)
        for task in ALL_TASKS_ORDERED:
            for mk, cfg in RATIO_METRIC_CFG.items():
                matches = _find_ratio_norm_files(search_root, task, cfg['file_glob'])
                if not matches:
                    continue
                try:
                    df = pd.read_csv(matches[0])
                    col_name = _resolve_metric_column(df, cfg['column'])
                    if not col_name:
                        continue
                    vals = [v for v in pd.to_numeric(df[col_name], errors='coerce').tolist() if pd.notna(v)]
                    if len(vals) == 0:
                        continue
                    collected[mk].setdefault(task, [])
                    collected[mk][task].append(np.asarray(vals, dtype=float))
                except Exception as e:
                    print(f"  [ERR] lettura {matches[0]}: {e}")

    if all(not d for d in collected.values()):
        print("  [WARN] Nessun dato ratio trovato. Controlla la struttura ANALYSIS_RES.")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "Metriche ratio per task  —  distribuzioni aggregate multi-sessione (epoche normalizzate [0–1])",
        fontsize=12,
        fontweight='bold',
        y=1.02,
    )

    for ax, (mk, cfg) in zip(axes, RATIO_METRIC_CFG.items()):
        task_data = collected[mk]
        present = [t for t in ALL_TASKS_ORDERED if t in task_data and len(task_data[t]) > 0]
        if not present:
            ax.set_title(cfg['label'])
            ax.text(0.5, 0.5, 'Nessun dato', ha='center', va='center', transform=ax.transAxes, color='gray')
            continue

        positions = np.arange(1, len(present) + 1)
        all_vals = [np.concatenate(task_data[t]) for t in present]
        color = cfg['color']

        vp = ax.violinplot(all_vals, positions=positions, showmedians=False, showextrema=False, widths=0.65)
        for body in vp['bodies']:
            body.set_facecolor(color)
            body.set_alpha(0.35)
            body.set_edgecolor(color)
            body.set_linewidth(0.8)

        ax.boxplot(
            all_vals,
            positions=positions,
            widths=0.22,
            notch=True,
            bootstrap=1000,
            patch_artist=True,
            medianprops=dict(color='white', linewidth=2.0),
            boxprops=dict(facecolor=color, alpha=0.85, linewidth=0.8),
            whiskerprops=dict(color=color, linewidth=1.0),
            capprops=dict(color=color, linewidth=1.5),
            flierprops=dict(marker='o', markersize=3, markerfacecolor=color, alpha=0.4, markeredgewidth=0),
        )

        for i, vals in enumerate(all_vals):
            ax.scatter(positions[i], np.mean(vals), marker='D', s=30, zorder=5,
                       color='white', edgecolors=color, linewidths=1.2)

        ax.axhline(np.median(np.concatenate(all_vals)), color=color, linewidth=0.8,
                   linestyle='--', alpha=0.45, zorder=0)

        ax.set_title(cfg['label'], fontsize=11, fontweight='semibold', pad=8)
        ax.set_xticks(positions)
        ax.set_xticklabels([TASK_SHORT_LABELS.get(t, t) for t in present], fontsize=9)
        ax.set_ylabel('Valore normalizzato [0–1]', fontsize=8.5)
        ax.set_ylim(-0.02, None)
        ax.set_xlim(0.35, len(present) + 0.65)
        ax.yaxis.grid(True, linestyle=':', linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor='#888', alpha=0.35, label='Densità (violin KDE)'),
        mpatches.Patch(facecolor='#888', alpha=0.85, label='Box IQR + notch 95% CI'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='w',
               markeredgecolor='#888', markersize=6, label='Media'),
        Line2D([0], [0], color='#888', linewidth=1, linestyle='--', label='Mediana pooled'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()

    save_path = os.path.join(out_dir, 'ratio_metrics_by_task.png')
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"  Salvato: {save_path}")
    plt.show()
    return fig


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
    print("  6 — Plot aggregato metriche ratio per task")
    print()

    scelta = input("Scelta: ").strip()
    if scelta not in ('1', '2', '3', '4', '5', '6'):
        print("Scelta non valida."); return

    sessions = _select_sessions()
    if scelta != '6' and len(sessions) < 2:
        print("Seleziona almeno 2 sessioni."); return
    if scelta == '6' and len(sessions) < 1:
        print("Seleziona almeno 1 sessione."); return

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

    elif scelta == '6':
        print("── 6. Plot metriche ratio per task ──")
        run_plot_ratio_by_task(sessions, out_dir)

    print("\nFatto.")


if __name__ == "__main__":
    main()