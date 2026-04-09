"""
stat_analysis_global.py
=======================
Analisi statistica globale (multi-sessione) per la validazione delle metriche EEG.
Aggrega dati intra-soggetto e calcola LMM, ICC e Correlazioni di Spearman.
"""

import os
import sys
import gc
import glob
import re
import tkinter as tk
from tkinter import filedialog
import warnings

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import pingouin as pg
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURAZIONE
# =============================================================================

TASKS = ['stroop', 'sart', 'arithmetic']

METRICS_CONFIG = {
    'load': {'idx': 1, 'fname': 'cognitive_load'},
    'att': {'idx': 2, 'fname': 'attention'},
    'stress': {'idx': 3, 'fname': 'stress'},
}

METRIC_EMOTIV_REF = {
    'stress': 'PM.CognitiveStress.Scaled',
    'att': 'PM.Attention.Scaled',
}

METRIC_EMOTIV_RAW_REF = {
    'stress': 'PM.CognitiveStress.Raw',
    'att': 'PM.Attention.Raw',
}

METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load': 'stew',
}


# =============================================================================
# UTILITIES BASE
# =============================================================================

def _swap_root_dir(path, src_root, dst_root):
    if not path:
        return path
    norm_path = os.path.normpath(path)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]

    for i, part in enumerate(parts):
        if part.lower() == src_root.lower():
            parts[i] = dst_root
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
            return f"{drive}{mapped_tail}" if drive else mapped_tail
    return None


def _normalize_token(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


# =============================================================================
# VALIDAZIONE ED ESTRAZIONE
# =============================================================================

def _prepare_emotiv_raw_norm(df_emotiv):
    """Normalizza le colonne RAW Emotiv nel range [0,1] a livello di singola sessione."""
    for metric_key, raw_col in METRIC_EMOTIV_RAW_REF.items():
        if raw_col not in df_emotiv.columns:
            continue
        raw_vals = pd.to_numeric(df_emotiv[raw_col], errors='coerce')
        vmin, vmax = raw_vals.min(skipna=True), raw_vals.max(skipna=True)
        norm_col = f'{raw_col}__norm01'
        if pd.isna(vmin) or pd.isna(vmax) or abs(vmax - vmin) < 1e-12:
            df_emotiv[norm_col] = np.nan
        else:
            df_emotiv[norm_col] = (raw_vals - vmin) / (vmax - vmin)
    return df_emotiv


def validate_and_extract_session(session_record_dir):
    """
    Verifica l'esistenza di tutti i file dipendenti per la sessione.
    Solleva eccezioni esplicite in caso di anomalie.
    """
    session_id = os.path.basename(session_record_dir)
    session_results_dir = _swap_root_dir(session_record_dir, '../../records', 'results')

    if not session_results_dir or not os.path.isdir(session_results_dir):
        raise FileNotFoundError(f"[{session_id}] Directory 'results' speculare non trovata: {session_results_dir}")

    emotiv_files = glob.glob(os.path.join(session_record_dir, '*.pm.bp.csv'))
    if not emotiv_files:
        raise FileNotFoundError(f"[{session_id}] File Emotiv (.pm.bp.csv) mancante in records.")
    emotiv_path = max(emotiv_files, key=os.path.getmtime)

    files_to_load = {
        'emotiv': emotiv_path,
        'tasks': {},
        'inference': {}
    }

    inf_dir = os.path.join(session_results_dir, 'INFERENCE')
    if not os.path.isdir(inf_dir):
        raise FileNotFoundError(f"[{session_id}] Cartella INFERENCE mancante in results.")

    for task in TASKS:
        files_to_load['tasks'][task] = {'norm_metrics': {}}

        rt_file = os.path.join(session_record_dir, f'{task}_results.csv')
        if not os.path.isfile(rt_file):
            raise FileNotFoundError(f"[{session_id}] Log comportamentale mancante: {rt_file}")
        files_to_load['tasks'][task]['rt_file'] = rt_file

        for net_key in ('sam40', 'stew'):
            task_token = _normalize_token(task)
            ds_token = _normalize_token(net_key)
            inf_matches = [fp for fp in glob.glob(os.path.join(inf_dir, '*.csv'))
                           if ds_token in _normalize_token(os.path.basename(fp))
                           and task_token in _normalize_token(os.path.basename(fp))]
            if not inf_matches:
                raise FileNotFoundError(f"[{session_id}] Inferenza {net_key} mancante per il task {task}.")
            files_to_load['inference'][f"{task}_{net_key}"] = max(inf_matches, key=os.path.getmtime)

        for metric_key, cfg in METRICS_CONFIG.items():
            idx, fname = cfg['idx'], cfg['fname']
            norm_file = os.path.join(session_results_dir, 'ANALYSIS_RES', task, f'{idx}_{fname}',
                                     f'{idx}_{task}_{fname}_norm.csv')
            if not os.path.isfile(norm_file):
                raise FileNotFoundError(f"[{session_id}] Metrica normalizzata mancante: {norm_file}")
            files_to_load['tasks'][task]['norm_metrics'][metric_key] = norm_file

    return session_id, files_to_load


# =============================================================================
# COSTRUZIONE DATAFRAME TIDY
# =============================================================================

def build_global_dataframe(base_dir):
    """Costruisce il DataFrame globale scansionando la directory radice."""
    records_base = os.path.join(base_dir, '../../records') if 'records' not in os.path.normpath(base_dir).split(
        os.sep) else base_dir
    if not os.path.isdir(records_base):
        raise NotADirectoryError(f"Directory base 'records' non valida: {records_base}")

    session_dirs = [os.path.join(records_base, d) for d in os.listdir(records_base)
                    if os.path.isdir(os.path.join(records_base, d)) and not d.startswith('.')]

    global_data = []

    try:
        for s_dir in session_dirs:
            session_id, files = validate_and_extract_session(s_dir)

            df_emotiv = pd.read_csv(files['emotiv'], skiprows=1)
            df_emotiv = _prepare_emotiv_raw_norm(df_emotiv)
            df_emotiv = df_emotiv.sort_values('Timestamp').dropna(subset=['Timestamp'])

            for task in TASKS:
                df_rt = pd.read_csv(files['tasks'][task]['rt_file'])
                if 'responseTime' not in df_rt.columns and 'onsetTime' in df_rt.columns and 'reactionTime' in df_rt.columns:
                    df_rt['responseTime'] = df_rt['onsetTime'] + df_rt['reactionTime']

                # Maschera per tempi di risposta validi per la correlazione (errati o timeout)
                mask_err = pd.Series(False, index=df_rt.index)
                if 'isCorrect' in df_rt.columns: mask_err |= (df_rt['isCorrect'] == False)
                if 'isTimeout' in df_rt.columns: mask_err |= (df_rt['isTimeout'] == True)
                df_rt_err = df_rt[mask_err]

                for metric_key, norm_path in files['tasks'][task]['norm_metrics'].items():
                    df_norm = pd.read_csv(norm_path)
                    if 'start_timestamp' not in df_norm.columns:
                        raise ValueError(f"[{session_id}] 'start_timestamp' mancante in {norm_path}")

                    # Melt per convertire in formato long
                    skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel', 'tmin', 'tmax'}
                    val_cols = [c for c in df_norm.columns if
                                c not in skip_cols and pd.api.types.is_numeric_dtype(df_norm[c])]

                    df_melted = df_norm.melt(
                        id_vars=['start_timestamp'],
                        value_vars=val_cols,
                        var_name='Metric_Name',
                        value_name='Metric_Value'
                    ).rename(columns={'start_timestamp': 'Timestamp'})

                    df_melted['Session_ID'] = session_id
                    df_melted['Task'] = task
                    df_melted['Metric_Group'] = metric_key
                    df_melted = df_melted.sort_values('Timestamp')

                    # Allineamento Emotiv tramite asof (nearest match)
                    ref_scaled_col = METRIC_EMOTIV_REF.get(metric_key)
                    ref_raw_col = f"{METRIC_EMOTIV_RAW_REF.get(metric_key)}__norm01" if metric_key in METRIC_EMOTIV_RAW_REF else None

                    emotiv_cols = ['Timestamp']
                    if ref_scaled_col in df_emotiv.columns: emotiv_cols.append(ref_scaled_col)
                    if ref_raw_col in df_emotiv.columns: emotiv_cols.append(ref_raw_col)

                    df_merged = pd.merge_asof(
                        df_melted,
                        df_emotiv[emotiv_cols],
                        on='Timestamp',
                        direction='nearest',
                        tolerance=2.0
                    )

                    df_merged.rename(columns={
                        ref_scaled_col: 'Ref_Emotiv_Scaled',
                        ref_raw_col: 'Ref_Emotiv_Raw_Norm'
                    }, inplace=True, errors='ignore')

                    # Allineamento RT
                    df_merged['Ref_RT'] = np.nan
                    for _, row in df_rt_err.iterrows():
                        if pd.isna(row.get('onsetTime')) or pd.isna(row.get('responseTime')): continue
                        mask_rt = (df_merged['Timestamp'] >= row['onsetTime']) & (
                                    df_merged['Timestamp'] <= row['responseTime'])
                        df_merged.loc[mask_rt, 'Ref_RT'] = row['reactionTime']

                    # Allineamento Rete Neurale
                    df_merged['Ref_NN'] = np.nan
                    net_key = METRIC_NETWORK_REF.get(metric_key)
                    if net_key:
                        inf_path = files['inference'].get(f"{task}_{net_key}")
                        if inf_path:
                            df_inf = pd.read_csv(inf_path)
                            lbl_col = next(
                                (c for c in ('LABEL', 'label', 'PREDICTION', 'prediction') if c in df_inf.columns),
                                None)
                            if lbl_col and 'timestamp' in df_inf.columns:
                                df_inf = df_inf.sort_values('timestamp').dropna(subset=['timestamp'])
                                df_merged = pd.merge_asof(
                                    df_merged,
                                    df_inf[['timestamp', lbl_col]],
                                    left_on='Timestamp',
                                    right_on='timestamp',
                                    direction='nearest',
                                    tolerance=2.0
                                )
                                df_merged['Ref_NN'] = df_merged[lbl_col]
                                df_merged.drop(columns=['timestamp', lbl_col], inplace=True, errors='ignore')

                    global_data.append(df_merged)

        if not global_data:
            raise ValueError("Nessun dato estratto utile per l'analisi.")

        df_final = pd.concat(global_data, ignore_index=True)
        return df_final

    except Exception as e:
        del global_data
        gc.collect()
        raise RuntimeError(
            f"Errore critico durante la generazione del dataset globale.\nMotivo: {str(e)}\nEsecuzione interrotta. Nessun output generato.")


# =============================================================================
# ANALISI STATISTICA
# =============================================================================

def run_lmm_analysis(df):
    """Calcola l'effetto del task sulle metriche, controllando per Session_ID."""
    results = []
    for metric_name in df['Metric_Name'].unique():
        df_sub = df[df['Metric_Name'] == metric_name].dropna(subset=['Metric_Value', 'Task', 'Session_ID'])
        if len(df_sub['Task'].unique()) > 1 and len(df_sub['Session_ID'].unique()) > 1:
            try:
                model = smf.mixedlm("Metric_Value ~ C(Task)", df_sub, groups=df_sub["Session_ID"])
                fit_res = model.fit(disp=False)
                results.append(
                    {'Metric': metric_name, 'Converged': fit_res.converged, 'P_Values': fit_res.pvalues.to_dict()})
            except Exception:
                continue
    return pd.DataFrame(results)


def run_icc_analysis(df):
    """Calcola l'ICC aggregando i dati per trial/epoca per misurare la stabilità inter-sessione."""
    results = []
    for task in df['Task'].unique():
        for metric_name in df['Metric_Name'].unique():
            df_sub = df[(df['Task'] == task) & (df['Metric_Name'] == metric_name)].dropna(
                subset=['Metric_Value', 'Session_ID'])
            if len(df_sub['Session_ID'].unique()) > 1:
                df_sub['Epoch_ID'] = df_sub.groupby('Session_ID').cumcount()
                try:
                    icc_res = pg.intraclass_corr(data=df_sub, targets='Epoch_ID', raters='Session_ID',
                                                 ratings='Metric_Value')
                    icc_val = icc_res.loc[icc_res['Type'] == 'ICC2', 'ICC'].values[0]
                    results.append({'Task': task, 'Metric': metric_name, 'ICC2': icc_val})
                except Exception:
                    continue
    return pd.DataFrame(results)


def run_global_correlations(df):
    """Calcola Spearman globale aggregando tutte le sessioni."""
    results = []
    for task in df['Task'].unique():
        for metric_name in df['Metric_Name'].unique():
            df_sub = df[(df['Task'] == task) & (df['Metric_Name'] == metric_name)]

            for ref_col in ['Ref_Emotiv_Scaled', 'Ref_Emotiv_Raw_Norm', 'Ref_RT', 'Ref_NN']:
                if ref_col in df_sub.columns:
                    df_clean = df_sub[['Metric_Value', ref_col]].dropna()
                    if len(df_clean) >= 5:
                        rho, pval = spearmanr(df_clean['Metric_Value'], df_clean[ref_col])
                        results.append({'Task': task, 'Metric': metric_name, 'Reference': ref_col, 'Spearman_Rho': rho,
                                        'P_Value': pval})
    return pd.DataFrame(results)


# =============================================================================
# MAIN
# =============================================================================

def main():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    base_dir = filedialog.askdirectory(title="Seleziona la cartella radice (padre di records/ e results/)")
    root.destroy()

    if not base_dir:
        sys.exit(0)

    try:
        df_global = build_global_dataframe(base_dir)

        out_dir = os.path.join(base_dir, 'GLOBAL_ANALYSIS')
        os.makedirs(out_dir, exist_ok=True)

        df_global.to_csv(os.path.join(out_dir, 'global_tidy_dataset.csv'), index=False)

        df_lmm = run_lmm_analysis(df_global)
        df_lmm.to_csv(os.path.join(out_dir, 'lmm_results.csv'), index=False)

        df_icc = run_icc_analysis(df_global)
        df_icc.to_csv(os.path.join(out_dir, 'icc_results.csv'), index=False)

        df_corr = run_global_correlations(df_global)
        df_corr.to_csv(os.path.join(out_dir, 'global_correlations.csv'), index=False)

    except Exception as e:
        print(f"\n[ERRORE FATALE]\n{str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()