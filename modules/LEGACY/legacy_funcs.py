def run_vs_rt(base_dir, out_dir):
    """
    Analizza la correlazione tra metriche cognitive EEG e tempi di risposta (RT).
    Si focalizza sui trial errati o in timeout, ritagliando la registrazione
    nell'intervallo tra l'onetime e la risposta dell'utente.

    Args:
        base_dir (str): Cartella del soggetto.
        out_dir (str): Cartella di output.
    """
    """
    Correlazione (Spearman) tra metriche EEG e tempi di risposta (reactionTime)
    focalizzata sui trial ERRATI (isCorrect=False) o in TIMEOUT (isTimeout=True).

    Per ogni trial errato/timeout:
    1. Si definisce l'intervallo [onsetTime, responseTime].
    2. Si estraggono i campioni della metrica EEG che cadono in tale finestra.
    3. Si calcola la media della metrica in quell'intervallo.
    4. Si correla tale media con il reactionTime del trial.
    """
    results = []

    # File comportamentali per task
    rt_files = {}
    records_dir = _resolve_records_session_dir(base_dir)
    for task in TASKS:
        path = _find(records_dir, f'{task}_results.csv')
        if path:
            df_rt = pd.read_csv(path)
            # Aggiungiamo responseTime se manca (onsetTime + reactionTime)
            if 'onsetTime' in df_rt.columns and 'reactionTime' in df_rt.columns:
                if 'responseTime' not in df_rt.columns:
                    df_rt['responseTime'] = df_rt['onsetTime'] + df_rt['reactionTime']
                rt_files[task] = df_rt
                print(f"  RT caricato [{task}]: {len(df_rt)} trial")
        else:
            print(f"  [WARN] {task}_results.csv non trovato")

    if not rt_files:
        print("  Nessun file RT trovato — skip confronto RT")
        return None

    for task, df_rt in rt_files.items():
        # Filtro: solo trial sbagliati o missati
        mask_err = pd.Series(False, index=df_rt.index)
        if 'isCorrect' in df_rt.columns:
            mask_err |= (df_rt['isCorrect'] == False)
        if 'isTimeout' in df_rt.columns:
            mask_err |= (df_rt['isTimeout'] == True)

        df_err = df_rt[mask_err].copy()
        if df_err.empty:
            print(f"  [SKIP] {task}: nessun trial errato/timeout trovato")
            continue

        print(f"  Analisi {task}: {len(df_err)} trial errati/timeout")

        for metric_key, mcfg in cst.METRICS_CONFIG.items():
            idx = mcfg['idx']
            fname = mcfg['fname']
            fpath = _find_analysis_res(
                base_dir, task,
                f'{idx}_{fname}',
                f'{idx}_{task}_{fname}.csv'
            )
            if not fpath: continue

            df_m = pd.read_csv(os.fspath(fpath))
            if 'start_timestamp' not in df_m.columns:
                continue

            # Colonne EEG da analizzare
            skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel', 'tmin', 'tmax'}
            value_cols = [c for c in df_m.columns
                          if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c])]

            # Per ogni colonna della metrica, calcoliamo la correlazione con RT
            for eeg_col in value_cols:
                trial_data = []

                for _, trial in df_err.iterrows():
                    t_a = trial['onsetTime']
                    t_b = trial['responseTime']
                    rt_val = trial['reactionTime']

                    if pd.isna(t_a) or pd.isna(t_b) or pd.isna(rt_val):
                        continue

                    # Estraiamo campioni EEG nell'intervallo [t_a, t_b]
                    t_eeg = df_m['start_timestamp'].values
                    # Supporto per epoche con durata
                    if 'tmin' in df_m.columns:
                        t_eeg = t_eeg + df_m['tmin'].values

                    mask_samples = (t_eeg >= t_a) & (t_eeg <= t_b)
                    samples = df_m.loc[mask_samples, eeg_col].dropna()

                    if not samples.empty:
                        trial_data.append({
                            'avg_metric': samples.mean(),
                            'reactionTime': rt_val
                        })

                if len(trial_data) < 5:
                    continue

                df_trial_corr = pd.DataFrame(trial_data)
                rho, p_val = spearmanr(df_trial_corr['avg_metric'], df_trial_corr['reactionTime'])

                alpha = getattr(cst, 'STAT_ALPHA', 0.05)
                results.append({
                    'Task': task,
                    'Metric': metric_key,
                    'EEG_col': eeg_col,
                    'n_trials_err': len(trial_data),
                    'spearman_rho': round(rho, 4),
                    'spearman_p': round(p_val, 6),
                    'significant': p_val < alpha,
                    'trend': interpret_correlation(rho),
                })

    df = pd.DataFrame(results)
    _save_csv(df, out_dir, 'comparison_rt_errors.csv')
    sig = df[df['significant']] if 'significant' in df.columns else df
    print(f"  Correlazioni (errori) totali: {len(df)} | Significative: {len(sig)}")
    return df


def _add_ranking_columns_legacy(df_res):
    """
    Ranking locale per ogni Subject x Target.

    Criterio finale coerente con l'ultima scelta metodologica:
    - Spearman sulle serie originali è il criterio primario;
    - se le serie originali sono autocorrelate, il p-value raccomandato usa circular shift;
    - MAE/RMSE sulle derivate prime sono riportati solo come controllo secondario.

    La migliore metrica locale è evidenziata con Best_Selected.
    """
    if df_res is None or df_res.empty:
        return df_res

    df = df_res.copy()
    numeric_cols = [
        'Spearman_rho', 'Spearman_pvalue_RECOMMENDED',
        'Spearman_pvalue_circular_shift_RECOMMENDED',
        'Spearman_pvalue_RECOMMENDED_FDR_BH',
        'MAE_first_diff_minmax', 'RMSE_first_diff_minmax'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def _dtw_similarity_legacy(x, y):
    """
    Valuta la similarità di forma temporale tra due serie tramite Dynamic Time Warping (FastDTW).

    Le serie vengono preventivamente normalizzate con z-score per focalizzarsi sulla concordanza
    morfologica piuttosto che sull'offset o sulla scala assoluta.
    """
    from fastdtw import fastdtw
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return np.nan, np.nan
    mu_x, sd_x = np.nanmean(x), np.nanstd(x)
    mu_y, sd_y = np.nanmean(y), np.nanstd(y)
    xz = (x - mu_x) / sd_x if sd_x > 0 else np.zeros_like(x)
    yz = (y - mu_y) / sd_y if sd_y > 0 else np.zeros_like(y)
    try:
        dist, _ = fastdtw(xz, yz, dist=lambda a, b: abs(a - b))
        dist_per_sample = float(dist) / max(1, len(xz))
        sim = 1.0 / (1.0 + dist_per_sample)
        return dist_per_sample, float(sim)
    except Exception:
        return np.nan, np.nan


def load_task_metrics_for_bound_legacy(task_dir, selected_metrics, bound, loader_cls=None):
    """Legacy helper: loads and slices task metric data to a specific time bound."""
    from pathlib import Path
    b_start, b_end = bound
    if loader_cls is not None:
        loaded_frames = loader_cls._load_task_metric_frames(Path(task_dir))
    else:
        loaded_frames = []
    metric_data = {}

    for metric in selected_metrics:
        if loader_cls is not None:
            payload = loader_cls._metric_payload_from_frames(loaded_frames, metric)
        else:
            payload = None
        if payload is not None:
            sliced = slice_frame_to_single_bound_legacy(payload["df"], b_start, b_end)
            if not sliced.empty:
                metric_data[metric] = {
                    "df": sliced,
                    "columns": payload["columns"],
                    "source": payload["source"],
                }
    return metric_data


def slice_frame_to_single_bound_legacy(frame, start: float, end: float):
    """Legacy helper: slices DataFrame rows within a given timestamp interval."""
    import numpy as np
    import pandas as pd
    if frame.empty or "start_timestamp" not in frame.columns:
        return frame

    timestamps = pd.to_numeric(frame["start_timestamp"], errors="coerce")
    mask = (timestamps >= start) & (timestamps <= end)

    sliced = frame.loc[mask].copy()
    if "epoch_idx" in sliced.columns:
        sliced["epoch_idx"] = np.arange(len(sliced), dtype=int)
    return sliced.reset_index(drop=True)