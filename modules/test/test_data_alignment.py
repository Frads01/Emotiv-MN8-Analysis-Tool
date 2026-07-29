import os
import pandas as pd
import matplotlib.pyplot as plt
import glob
import sys
import numpy as np
from pathlib import Path

def select_session(records_dir):
    if not records_dir.exists(): return None
    sessions = [d for d in os.listdir(records_dir) if os.path.isdir(os.path.join(records_dir, d))]
    if not sessions: return None
    print("\nSessioni disponibili:"); [print(f"[{i}] {s}") for i, s in enumerate(sessions)]
    while True:
        choice = input(f"\nSeleziona (0-{len(sessions)-1}): ")
        if choice.isdigit() and 0 <= int(choice) < len(sessions): return sessions[int(choice)]

def find_files(session_path):
    pm_bp_files = glob.glob(os.path.join(session_path, "*.pm.bp*.csv"))
    pm_bp_file = next((f for f in pm_bp_files if "NOHEAD" not in f), pm_bp_files[0]) if pm_bp_files else None
    marker_files = glob.glob(os.path.join(session_path, "*_intervalMarker.csv"))
    return pm_bp_file, marker_files[0] if marker_files else None

def get_col_resolved(df_cols, ch, band, side='raw'):
    b_variants = [band, band.lower(), band.replace('BetaL', 'betaL').replace('BetaH', 'betaH')]
    candidates = []
    if side == 'raw':
        for b in b_variants: candidates.extend([f"POW.{ch}.{b}", f"{ch}.{b}", b])
    else:
        for b in b_variants: candidates.extend([f"{b}.{ch}", b])
    return next((c for c in candidates if c in df_cols), None)

def set_robust_ylim(ax, data, color):
    clean = pd.to_numeric(data, errors='coerce').dropna()
    if not clean.empty:
        low, high = np.percentile(clean, [2, 98])
        span = high - low
        padding = span * 0.25 if span > 0 else 1.0
        ax.set_ylim(low - padding, high + padding)
        ax.set_ylabel("Power", color=color, fontweight='bold')

def load_emotiv_csv(path):
    with open(path, 'r') as f:
        first_line = f.readline()
    skip = 1 if 'Timestamp' not in first_line else 0
    df = pd.read_csv(path, skiprows=skip)
    df.columns = [c.strip() for c in df.columns]
    df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
    return df

def main():
    rec_base = Path("../..") / "RECORDS"
    res_base = Path("../..") / "RESULTS"
    if not rec_base.exists(): rec_base = Path("RECORDS")
    if not res_base.exists(): res_base = Path("RESULTS")
    out_base = Path("test_results_alignment")

    session = sys.argv[1] if len(sys.argv) > 1 else select_session(rec_base)
    if not session: return

    pm_path, mk_path = find_files(rec_base / session)
    if not pm_path or not mk_path: return

    df_raw = load_emotiv_csv(pm_path)
    df_mk = pd.read_csv(mk_path)
    def resolve_task_dir(res_base, session, task_type):
        t_low = task_type.lower()
        if 'stroop' in t_low: return 'stroop'
        if 'sart' in t_low: return 'sart'
        if 'arith' in t_low or 'calcolo' in t_low: return 'arithmetic'
        if 'baseline' in t_low:
            analysis_res_dir = res_base / session / "ANALYSIS_RES"
            for name in ['baseline', 'baseline_open', 'baseline_closed']:
                if (analysis_res_dir / name).is_dir():
                    return name
        return t_low

    bands, chans = ['Theta', 'Alpha', 'BetaL', 'BetaH'], ['T7', 'T8']

    for _, marker in df_mk.iterrows():
        t_type, f_start, f_dur = marker['type'], marker['timestamp'], marker['duration']
        start_ts = f_start + (f_dur / 2) - 20 if f_dur > 40 else f_start
        end_ts = start_ts + 40 if f_dur > 40 else f_start + f_dur

        print(f"Analisi {t_type}...")
        raw_cut = df_raw[(df_raw['Timestamp'] >= start_ts) & (df_raw['Timestamp'] <= end_ts)].copy()
        
        t_dir = resolve_task_dir(res_base, session, t_type)
        bp_files = glob.glob(str(res_base / session / "ANALYSIS_RES" / t_dir / "bp" / "*_bp.csv"))
        rt_files = glob.glob(str(res_base / session / "ANALYSIS_RES" / t_dir / "ratio" / "*_ratio.csv"))
        bp_csv = Path(bp_files[0]) if bp_files else None
        rt_csv = Path(rt_files[0]) if rt_files else None

        if bp_csv and bp_csv.exists():
            df_res = pd.read_csv(bp_csv)
            res_cut = df_res[(df_res['start_timestamp'] >= start_ts) & (df_res['start_timestamp'] <= end_ts)]
            
            fig, axes = plt.subplots(4, 2, figsize=(16, 20))
            fig.suptitle(f"Bande - {session} - {t_type}\nBlu: Emotiv Raw | Rosso: Processato", fontsize=16)
            for i, b in enumerate(bands):
                for j, c in enumerate(chans):
                    ax1 = axes[i, j]
                    r_col = get_col_resolved(raw_cut.columns, c, b, 'raw')
                    p_col = get_col_resolved(df_res.columns, c, b, 'res')
                    if r_col:
                        p_raw = raw_cut[['Timestamp', r_col]].dropna()
                        if not p_raw.empty:
                            ax1.plot(p_raw['Timestamp'], p_raw[r_col], 'b-', linewidth=1.2)
                            set_robust_ylim(ax1, p_raw[r_col], 'blue')
                            ax2 = ax1.twinx()
                            if p_col and not res_cut[p_col].dropna().empty:
                                ax2.plot(res_cut['start_timestamp'], res_cut[p_col], 'r-', linewidth=1.5)
                                set_robust_ylim(ax2, res_cut[p_col], 'red')
                    ax1.set_title(f"{b} | {c}")
                    ax1.grid(True, alpha=0.2)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            p = out_base / "bp"; p.mkdir(parents=True, exist_ok=True)
            plt.savefig(p / f"{session}_{t_type}_bp.png", bbox_inches='tight'); plt.close()

        if rt_csv and rt_csv.exists():
            df_rt = pd.read_csv(rt_csv)
            rt_cut = df_rt[(df_rt['start_timestamp'] >= start_ts) & (df_rt['start_timestamp'] <= end_ts)]
            fig, axes = plt.subplots(4, 2, figsize=(16, 20))
            fig.suptitle(f"Ratio - {session} - {t_type}\nVerde: Emotiv Calc | Magenta: Processato", fontsize=16)
            
            for i, r_name in enumerate(['tli', 'btr', 'ei', 'bar']):
                for j, c in enumerate(chans):
                    ax1 = axes[i, j]
                    # Calcolo ratio grezza filtrando NaNs riga per riga
                    cols = [get_col_resolved(raw_cut.columns, c, b, 'raw') for b in bands]
                    valid_cols = [co for co in cols if co]
                    if valid_cols:
                        sub = raw_cut[['Timestamp'] + valid_cols].dropna()
                        if not sub.empty:
                            def get_v(b): return sub[get_col_resolved(sub.columns, c, b, 'raw')]
                            if r_name == 'tli': vals = get_v('Theta') / get_v('Alpha')
                            elif r_name == 'btr': vals = (get_v('BetaL')+get_v('BetaH')) / get_v('Theta')
                            elif r_name == 'ei': vals = (get_v('BetaL')+get_v('BetaH')) / (get_v('Theta')+get_v('Alpha'))
                            else: vals = (get_v('BetaL')+get_v('BetaH')) / get_v('Alpha')
                            
                            ax1.plot(sub['Timestamp'], vals, 'g-', linewidth=1.2)
                            set_robust_ylim(ax1, vals, 'green')
                            ax2 = ax1.twinx()
                            p_col = get_col_resolved(df_rt.columns, c, r_name, 'res')
                            if p_col and not rt_cut[p_col].dropna().empty:
                                ax2.plot(rt_cut['start_timestamp'], rt_cut[p_col], 'm-', linewidth=1.5)
                                set_robust_ylim(ax2, rt_cut[p_col], 'magenta')
                    ax1.set_title(f"Ratio {r_name} | {c}")
                    ax1.grid(True, alpha=0.2)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            p = out_base / "ratio"; p.mkdir(parents=True, exist_ok=True)
            plt.savefig(p / f"{session}_{t_type}_ratio.png", bbox_inches='tight'); plt.close()

if __name__ == "__main__":
    main()
