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
        ax.set_ylabel("Variation %", color=color, fontweight='bold')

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
    
    bands, chans = ['Theta', 'Alpha', 'BetaL', 'BetaH'], ['T7', 'T8']
    
    # 1. Load Baseline Means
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

    bl_dir_name = resolve_task_dir(res_base, session, "baseline")
    baseline_dir = res_base / session / "ANALYSIS_RES" / bl_dir_name
    
    bp_files = glob.glob(str(baseline_dir / "bp" / "*_bp.csv"))
    rt_files = glob.glob(str(baseline_dir / "ratio" / "*_ratio.csv"))
    
    bp_base_path = Path(bp_files[0]) if bp_files else None
    rt_base_path = Path(rt_files[0]) if rt_files else None
    
    if not bp_base_path or not bp_base_path.exists():
        print("Baseline BP file not found. Variations cannot be calculated.")
        return
    
    df_base_bp = pd.read_csv(bp_base_path)
    base_bp_means = df_base_bp.mean(numeric_only=True)
    
    base_rt_means = None
    if rt_base_path.exists():
        df_base_rt = pd.read_csv(rt_base_path)
        base_rt_means = df_base_rt.mean(numeric_only=True)

    for _, marker in df_mk.iterrows():
        t_type, f_start, f_dur = marker['type'], marker['timestamp'], marker['duration']
        # Skip baseline itself for variation comparison usually
        if 'baseline' in t_type.lower(): continue
        
        start_ts = f_start + (f_dur / 2) - 20 if f_dur > 40 else f_start
        end_ts = start_ts + 40 if f_dur > 40 else f_start + f_dur

        print(f"Analisi Variazioni {t_type}...")
        raw_cut = df_raw[(df_raw['Timestamp'] >= start_ts) & (df_raw['Timestamp'] <= end_ts)].copy()
        
        t_dir = resolve_task_dir(res_base, session, t_type)
        var_files = glob.glob(str(res_base / session / "ANALYSIS_RES" / t_dir / "variations" / "*_variations.csv"))
        var_csv = Path(var_files[0]) if var_files else None

        if var_csv and var_csv.exists():
            df_res_var = pd.read_csv(var_csv)
            res_cut = df_res_var[(df_res_var['start_timestamp'] >= start_ts) & (df_res_var['start_timestamp'] <= end_ts)]
            
            # --- BAND VARIATIONS ---
            fig_bp, axes_bp = plt.subplots(4, 2, figsize=(16, 20))
            fig_bp.suptitle(f"Band Variations % - {session} - {t_type}\nBlu: Emotiv Calc | Rosso: Processato", fontsize=16)
            
            for i, b in enumerate(bands):
                for j, c in enumerate(chans):
                    ax1 = axes_bp[i, j]
                    r_col = get_col_resolved(raw_cut.columns, c, b, 'raw')
                    # Result column in variations CSV is usually 'band.theta.T7'
                    res_col = f"band.{b[:1].lower() + b[1:]}.{c}"
                    
                    base_val = base_bp_means.get(f"{b[:1].lower() + b[1:]}.{c}")
                    
                    if r_col and base_val:
                        p_raw = raw_cut[['Timestamp', r_col]].dropna()
                        if not p_raw.empty:
                            # Calculate raw variation %
                            raw_var = (p_raw[r_col] - base_val) / base_val * 100
                            ax1.plot(p_raw['Timestamp'], raw_var, 'b-', linewidth=1.2)
                            set_robust_ylim(ax1, raw_var, 'blue')
                            
                            ax2 = ax1.twinx()
                            if res_col in res_cut.columns and not res_cut[res_col].dropna().empty:
                                ax2.plot(res_cut['start_timestamp'], res_cut[res_col], 'r-', linewidth=1.5)
                                set_robust_ylim(ax2, res_cut[res_col], 'red')
                    ax1.set_title(f"Var% {b} | {c}")
                    ax1.grid(True, alpha=0.2)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            p = out_base / "variations_bp"; p.mkdir(parents=True, exist_ok=True)
            plt.savefig(p / f"{session}_{t_type}_var_bp.png", bbox_inches='tight'); plt.close()

            # --- RATIO VARIATIONS ---
            if base_rt_means is not None:
                fig_rt, axes_rt = plt.subplots(4, 2, figsize=(16, 20))
                fig_rt.suptitle(f"Ratio Variations % - {session} - {t_type}\nVerde: Emotiv Calc | Magenta: Processato", fontsize=16)
                
                for i, r_name in enumerate(['tli', 'btr', 'ei', 'bar']):
                    for j, c in enumerate(chans):
                        ax1 = axes_rt[i, j]
                        res_col = f"ratio.{r_name}.{c}"
                        base_val = base_rt_means.get(f"{r_name}.{c}")
                        
                        # Helper to get raw band
                        def get_b(ch, b_name):
                            col = get_col_resolved(raw_cut.columns, ch, b_name, 'raw')
                            return raw_cut[col] if col else None

                        if base_val:
                            # Calc raw ratio
                            if r_name == 'tli': r_vals = get_b(c,'Theta') / get_b(c,'Alpha')
                            elif r_name == 'btr': r_vals = (get_b(c,'BetaL')+get_b(c,'BetaH')) / get_b(c,'Theta')
                            elif r_name == 'ei': r_vals = (get_b(c,'BetaL')+get_b(c,'BetaH')) / (get_b(c,'Theta')+get_b(c,'Alpha'))
                            else: r_vals = (get_b(c,'BetaL')+get_b(c,'BetaH')) / get_b(c,'Alpha')
                            
                            sub = pd.DataFrame({'T': raw_cut['Timestamp'], 'V': r_vals}).dropna()
                            if not sub.empty:
                                raw_var = (sub['V'] - base_val) / base_val * 100
                                ax1.plot(sub['T'], raw_var, 'g-', linewidth=1.2)
                                set_robust_ylim(ax1, raw_var, 'green')
                                
                                ax2 = ax1.twinx()
                                if res_col in res_cut.columns and not res_cut[res_col].dropna().empty:
                                    ax2.plot(res_cut['start_timestamp'], res_cut[res_col], 'm-', linewidth=1.5)
                                    set_robust_ylim(ax2, res_cut[res_col], 'magenta')
                        ax1.set_title(f"Var% Ratio {r_name} | {c}")
                        ax1.grid(True, alpha=0.2)
                
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                p = out_base / "variations_ratio"; p.mkdir(parents=True, exist_ok=True)
                plt.savefig(p / f"{session}_{t_type}_var_ratio.png", bbox_inches='tight'); plt.close()

if __name__ == "__main__":
    main()
