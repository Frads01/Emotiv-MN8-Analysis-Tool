from . import *

def _get_stats(data):
    clean_data = [x for x in data if x is not None and not np.isnan(x)]
    if not clean_data:
        return {
            'mean': np.nan, 'median': np.nan,
            'std': np.nan, 'mad': np.nan, 'mad_scaled': np.nan,
            'q25': np.nan, 'q75': np.nan, 'iqr': np.nan,
            'min_val': np.nan, 'max_val': np.nan,
        }

    arr    = np.array(clean_data)

    mean        = float(np.mean(arr))
    median      = float(np.median(arr))
    std         = float(np.std(arr))
    mad         = float(np.median(np.abs(arr - median)))
    mad_scaled  = mad * 1.4826
    q25         = float(np.percentile(arr, 25))
    q75         = float(np.percentile(arr, 75))
    iqr         = q75 - q25
    min_val     = float(np.min(arr))
    max_val     = float(np.max(arr))

    return {
        'mean':       mean,
        'median':     median,
        'std':        std,
        'mad':        mad,
        'mad_scaled': mad_scaled,   # robust standard deviation proxy
        'q25':        q25,
        'q75':        q75,
        'iqr':        iqr,
        'min_val':    min_val,
        'max_val':        max_val,
    }


def _interpolate_missing_epochs(data_list, data_type, pm_row_ctx=None):
    """
    Interpola i valori mancanti nelle epoche scartate.

    Args:
        data_list : list[dict]
        data_type : 'bandpower' | 'ratios'

    Returns:
        list[dict] completa con epoche interpolate
    """
    import pandas as pd

    if not data_list:
        return data_list

    indices = [e['epoch_idx'] for e in data_list]
    min_idx, max_idx = min(indices), max(indices)

    if len(indices) == max_idx - min_idx + 1:
        return data_list

    data_dict = {e['epoch_idx']: e for e in data_list}
    complete_data = []

    for current_idx in range(min_idx, max_idx + 1):
        if current_idx in data_dict:
            complete_data.append(data_dict[current_idx])
        else:
            nan_entry = None
            if data_type == 'bandpower':
                bands_present = list(data_list[0]['bandpower']['T7'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    **({'tmin': np.nan, 'tmax': np.nan}
                       if 'tmin' in data_list[0] else {}),
                    'bandpower': {
                        'T7': {b: np.nan for b in bands_present},
                        'T8': {b: np.nan for b in bands_present},
                        'avg': {b: np.nan for b in bands_present}
                    }
                }
            elif data_type == 'ratios':
                ratios_present = list(data_list[0]['ratios'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    **({'tmin': np.nan, 'tmax': np.nan}
                       if 'tmin' in data_list[0] else {}),
                    'ratios': {
                        r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan}
                        for r in ratios_present
                    }
                }

            if nan_entry is not None:
                complete_data.append(nan_entry)

    # Interpola metadati temporali (tmin/tmax solo se presenti)
    timestamps     = pd.Series([e['start_timestamp']     for e in complete_data]).interpolate('linear')
    timestamps_rel = pd.Series([e['start_timestamp_rel'] for e in complete_data]).interpolate('linear')

    has_tmin = 'tmin' in complete_data[0]
    if has_tmin:
        tmin_vals = pd.Series([e['tmin'] for e in complete_data]).interpolate('linear')
        tmax_vals = pd.Series([e['tmax'] for e in complete_data]).interpolate('linear')

    for i, e in enumerate(complete_data):
        e['start_timestamp']     = round(float(timestamps.iloc[i]),     6)
        e['start_timestamp_rel'] = round(float(timestamps_rel.iloc[i]), 6)
        if has_tmin:
            e['tmin'] = round(float(tmin_vals.iloc[i]), 5)
            e['tmax'] = round(float(tmax_vals.iloc[i]), 5)

    # Indicizzazione metadati PM per riga CSV
    if isinstance(pm_row_ctx, dict):
        row0 = pm_row_ctx.get('row0')
        counter_arr = pm_row_ctx.get('counter')
        timestamp_arr = pm_row_ctx.get('timestamp')

        if row0 is not None and counter_arr is not None and timestamp_arr is not None:
            max_len = min(len(counter_arr), len(timestamp_arr))
            for e in complete_data:
                row_idx = int(row0) + int(e['epoch_idx']) * cst.STEP_SAMPLES
                if 0 <= row_idx < max_len:
                    e['csv_counter'] = int(counter_arr[row_idx])
                    e['csv_timestamp'] = round(float(timestamp_arr[row_idx]), 6)

    # Interpola valori specifici
    if data_type == 'bandpower':
        bands_present = list(data_list[0]['bandpower']['T7'].keys())
        for ch in ['T7', 'T8', 'avg']:
            for band in bands_present:
                vals = [e['bandpower'][ch][band] for e in complete_data]
                vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['bandpower'][ch][band] = (
                            float(vals_interp.iloc[i])
                            if not pd.isna(vals_interp.iloc[i])
                            else np.nan
                        )

    elif data_type == 'ratios':
        ratios_present = list(complete_data[0]['ratios'].keys())
        for r in ratios_present:
            for ch in ['T7', 'T8', 'avg']:
                if complete_data[0]['ratios'][r][ch] is None:
                    continue
                vals = [e['ratios'][r][ch] for e in complete_data]
                vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['ratios'][r][ch] = (
                            float(vals_interp.iloc[i])
                            if not pd.isna(vals_interp.iloc[i])
                            else np.nan
                        )

    return complete_data


def calculate_bp_only(epochs, info, pm_row_ctx=None):
    """
    Calcola solo il bandpower per tutte le epoche.
    """
    bp = []
    if pm_row_ctx is None and isinstance(info, dict):
        pm_row_ctx = info.get('pm_row_ctx')

    row0 = None
    counter_arr = None
    timestamp_arr = None
    max_len = 0
    if isinstance(pm_row_ctx, dict):
        row0 = pm_row_ctx.get('row0')
        counter_arr = pm_row_ctx.get('counter')
        timestamp_arr = pm_row_ctx.get('timestamp')
        if row0 is not None and counter_arr is not None and timestamp_arr is not None:
            max_len = min(len(counter_arr), len(timestamp_arr))

    # ---------------------------------------------------------------
    # RAMO USE_EMOTIV_BANDS
    # ---------------------------------------------------------------
    if cst.USE_EMOTIV_BANDS:
        # Auto-disabilita relative/log power
        if cst.GET_RELATIVE_POWER:
            print("[WARNING] USE_EMOTIV_BANDS=True: GET_RELATIVE_POWER auto-disabilitato.")
        if cst.GET_LOG_POWER:
            print("[WARNING] USE_EMOTIV_BANDS=True: GET_LOG_POWER auto-disabilitato.")

        pm_df = info.get('pm_df') if isinstance(info, dict) else None
        if pm_df is None:
            raise ValueError("pm_df non trovato in info. Verificare l'inizializzazione in MAIN.py.")

        POW_BAND_MAP = {
            'theta': 'POW.{ch}.Theta',
            'alpha': 'POW.{ch}.Alpha',
            'betaL': 'POW.{ch}.BetaL',
            'betaH': 'POW.{ch}.BetaH',
        }
        BANDS_EMOTIV = list(POW_BAND_MAP.keys())

        # Verifica colonne
        for band, col_tmpl in POW_BAND_MAP.items():
            for ch in ['T7', 'T8']:
                col = col_tmpl.format(ch=ch)
                if col not in pm_df.columns:
                    raise ValueError(f"USE_EMOTIV_BANDS=True: colonna '{col}' mancante nel pm_df.")

        ts_all = pm_df['Timestamp'].to_numpy(dtype=float)

        # Interpolazione globale NaN su ogni serie POW
        import pandas as _pd
        pow_interp = {}
        for band, col_tmpl in POW_BAND_MAP.items():
            for ch in ['T7', 'T8']:
                col = col_tmpl.format(ch=ch)
                s = _pd.to_numeric(pm_df[col], errors='coerce').interpolate(method='linear')
                pow_interp[(ch, band)] = s.to_numpy(dtype=float)

        # Ritaglia al segmento
        t_start = float(info['start_timestamp'])
        t_end   = t_start + float(info['duration'])
        mask    = (ts_all >= t_start) & (ts_all <= t_end)
        ts_seg  = ts_all[mask]
        pow_seg = {k: v[mask] for k, v in pow_interp.items()}

        if len(ts_seg) == 0:
            raise ValueError(f"USE_EMOTIV_BANDS=True: nessun dato POW nel segmento "
                             f"[{t_start:.3f}, {t_end:.3f}]")

        t_start_global = t_start - float(info['tmin'])
        step = int(round(cst.SAMPLING_FREQ_HZ/cst.EMOTIV_BANDS_SFREQ_HZ))  # = 16
        ts_seg = ts_seg[::step]
        pow_seg = {k: v[::step] for k, v in pow_seg.items()}

        for epoch_idx, sample_idx in enumerate(range(len(ts_seg))):
            t_abs = float(ts_seg[sample_idx])
            t_rel = round(t_abs - t_start_global, 6)

            meta = {
                'epoch_idx':           epoch_idx,
                'start_timestamp':     round(t_abs, 6),
                'start_timestamp_rel': t_rel,
            }

            bp_all_data = {
                'T7':  {b: round(float(pow_seg[('T7', b)][sample_idx]), 6) for b in BANDS_EMOTIV},
                'T8':  {b: round(float(pow_seg[('T8', b)][sample_idx]), 6) for b in BANDS_EMOTIV},
                'avg': {b: round((float(pow_seg[('T7', b)][sample_idx]) +
                            float(pow_seg[('T8', b)][sample_idx])), 6) / 2.0
                        for b in BANDS_EMOTIV},
            }

            bp.append({**meta, 'bandpower': bp_all_data})

        return bp

    events = epochs.events
    sfreq  = epochs.info['sfreq']
    kept_event_times = {}

    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq
        epoch_idx = int(epochs.selection[i])
        kept_event_times[epoch_idx] = event_time_sec

        meta = {
            'epoch_idx':           epoch_idx,
            'start_timestamp':     round(float(info['start_timestamp']) + event_time_sec, 5),
            'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 5),
            'tmin':                round(event_time_sec, 5),
            'tmax':                round(event_time_sec + cst.EPOCH_SEC, 5),
        }

        if row0 is not None and counter_arr is not None and timestamp_arr is not None:
            row_idx = int(row0) + epoch_idx * cst.STEP_SAMPLES
            if 0 <= row_idx < max_len:
                meta['csv_counter'] = int(counter_arr[row_idx])
                meta['csv_timestamp'] = round(float(timestamp_arr[row_idx]), 6)

        # Squeeze epoch data (n_channels, n_times)
        data_2d = epoch.squeeze(0) if epoch.ndim == 3 else epoch

        bp_all_data = Bandpower().calculate_task_bandpowers(data_2d, sfreq)

        bp.append({
            **meta,
            'bandpower': bp_all_data
        })

    if not cst.INTERPOLATE_MISSING_EPOCHS:
        drop_log = getattr(epochs, 'drop_log', None)
        if drop_log is not None and len(drop_log) > 0:
            original_epoch_count = len(drop_log)
        elif bp:
            original_epoch_count = max(e['epoch_idx'] for e in bp) + 1
        else:
            original_epoch_count = 0

        if original_epoch_count > len(bp):
            bp_by_epoch_idx = {int(e['epoch_idx']): e for e in bp}

            if kept_event_times:
                first_kept_idx = min(kept_event_times)
                first_kept_time = kept_event_times[first_kept_idx]
                step_sec = float(getattr(cst, 'STEP_SEC', cst.EPOCH_SEC))
                event_time_base = first_kept_time - first_kept_idx * step_sec
            else:
                step_sec = float(getattr(cst, 'STEP_SEC', cst.EPOCH_SEC))
                event_time_base = 0.0

            template_bp = next((e.get('bandpower') for e in bp if e.get('bandpower')), None)

            def _meta_for_epoch(epoch_idx, event_time_sec):
                meta = {
                    'epoch_idx':           int(epoch_idx),
                    'start_timestamp':     round(float(info['start_timestamp']) + event_time_sec, 5),
                    'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 5),
                    'tmin':                round(event_time_sec, 5),
                    'tmax':                round(event_time_sec + cst.EPOCH_SEC, 5),
                }
                if row0 is not None and counter_arr is not None and timestamp_arr is not None:
                    row_idx = int(row0) + int(epoch_idx) * cst.STEP_SAMPLES
                    if 0 <= row_idx < max_len:
                        meta['csv_counter'] = int(counter_arr[row_idx])
                        meta['csv_timestamp'] = round(float(timestamp_arr[row_idx]), 6)
                return meta

            def _nan_bandpower():
                if template_bp:
                    return {
                        ch: {band: np.nan for band in template_bp.get(ch, {})}
                        for ch in ('T7', 'T8', 'avg')
                    }

                bands = list(cst.BANDS.keys())
                if getattr(cst, 'GET_LOG_POWER', False):
                    bands += [f"{band}_log" for band in cst.BANDS.keys()]
                return {
                    ch: {band: np.nan for band in bands}
                    for ch in ('T7', 'T8', 'avg')
                }

            completed_bp = []
            for epoch_idx in range(original_epoch_count):
                if epoch_idx in bp_by_epoch_idx:
                    completed_bp.append(bp_by_epoch_idx[epoch_idx])
                    continue

                event_time_sec = event_time_base + epoch_idx * step_sec
                completed_bp.append({
                    **_meta_for_epoch(epoch_idx, event_time_sec),
                    'bandpower': _nan_bandpower(),
                })

            bp = completed_bp

    # Interpolazione epoche mancanti
    if cst.INTERPOLATE_MISSING_EPOCHS:
        bp = _interpolate_missing_epochs(bp, 'bandpower', pm_row_ctx)

    return bp


def calculate_ratios_and_stats(bp, info, pm_row_ctx=None):
    """
    Calcola ratios e statistiche partendo dai dati bandpower (bp) forniti.
    """
    if not bp:
        return {}, [], {}

    ratio = []
    idx_calc = Indexes()

    if pm_row_ctx is None and isinstance(info, dict):
        pm_row_ctx = info.get('pm_row_ctx')

    if cst.USE_EMOTIV_BANDS:
        POW_BAND_MAP = {
            'theta': 'POW.{ch}.Theta',
            'alpha': 'POW.{ch}.Alpha',
            'betaL': 'POW.{ch}.BetaL',
            'betaH': 'POW.{ch}.BetaH',
        }
        BANDS_EMOTIV = list(POW_BAND_MAP.keys())

        for epoch in bp:
            meta = {k: v for k, v in epoch.items() if k != 'bandpower'}
            bp_all_data = epoch['bandpower']

            _bp_for_ratios = {
                b: {'T7': bp_all_data['T7'][b], 'T8': bp_all_data['T8'][b]}
                for b in BANDS_EMOTIV
            }
            ratio.append({**meta, 'ratios': idx_calc.calculate_task_ratios(_bp_for_ratios)})

        # Statistiche BP (solo bande Emotiv disponibili)
        bp_stats = {'T7': {}, 'T8': {}, 'avg': {}}
        for ch in ['T7', 'T8', 'avg']:
            for b in BANDS_EMOTIV:
                bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

        # Statistiche Ratio (solo ratio calcolati, btr escluso)
        ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
        available_ratios = list(ratio[0]['ratios'].keys()) if ratio else []
        for ch in ['T7', 'T8', 'avg']:
            for r in available_ratios:
                vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
                ratio_stats[ch][r] = _get_stats(vals) if vals else None

        return bp_stats, ratio, ratio_stats

    for epoch in bp:
        meta = {k: v for k, v in epoch.items() if k != 'bandpower'}
        bp_all_data = epoch['bandpower']

        # Calcolo Ratios basato su bande assolute
        _bp_for_ratios = {
            b: {'T7': bp_all_data['T7'][b], 'T8': bp_all_data['T8'][b]}
            for b in cst.BANDS
        }

        ratio.append({
            **meta,
            'ratios': idx_calc.calculate_task_ratios(_bp_for_ratios)
        })

    # Interpolazione epoche mancanti per i ratio
    if cst.INTERPOLATE_MISSING_EPOCHS:
        ratio = _interpolate_missing_epochs(ratio, 'ratios', pm_row_ctx)

    # ---- Statistiche BP ----
    bp_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        # Statistiche per bande assolute
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

        # Statistiche per bande relative (se presenti)
        if getattr(cst, 'GET_RELATIVE_POWER', False):
            for b in cst.BANDS.keys():
                rel_key = b + '_rel'
                if rel_key in bp[0]['bandpower'][ch]:
                    bp_stats[ch][rel_key] = _get_stats([e['bandpower'][ch][rel_key] for e in bp])

    # ---- Statistiche Ratio ----
    ratio_stats = {'T7': {}, 'T8': {}, 'avg': {}}
    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r][ch] is not None]
            ratio_stats[ch][r] = _get_stats(vals) if vals else None

    return bp_stats, ratio, ratio_stats


def calculate_task_data(epochs, info, pm_row_ctx=None):
    """
    Calcola bandpower e ratio per tutte le epoche (wrapper retrocompatibile).
    """
    bp = calculate_bp_only(epochs, info, pm_row_ctx)
    bp_stats, ratio, ratio_stats = calculate_ratios_and_stats(bp, info, pm_row_ctx)
    return bp, bp_stats, ratio, ratio_stats


def global_winsorize_bands(all_bp: dict):
    """
    Applica la winsorizzazione globale ai valori di bandpower grezzi (bp).
    I limiti (percentili) vengono calcolati su un pool globale per banda e canale.
    La winsorizzazione viene applicata SOLO a T7 e T8. Successivamente, la chiave 'avg'
    viene ricalcolata come media di T7 e T8 per consistenza.
    all_bp è un dict: { task_name: list_of_bp_epochs }
    """
    if not getattr(cst, "WINSORIZE", False):
        return all_bp

    import numpy as np
    from collections import defaultdict
    pool = defaultdict(list)

    def _valid(v):
        return v is not None and not np.isnan(v)

    # 1. Raccolta dati nel pool globale (SOLO T7 e T8, non avg)
    for task_name, bp_epochs in all_bp.items():
        for epoch in bp_epochs:
            bp_all_data = epoch.get('bandpower', {})
            for ch in ('T7', 'T8'):
                ch_data = bp_all_data.get(ch, {})
                for band, val in ch_data.items():
                    if _valid(val):
                        pool[(band, ch)].append(val)

    # 2. Calcolo percentili
    lq, uq = cst.WINSOR_LOWER_Q * 100, cst.WINSOR_UPPER_Q * 100
    limits = {k: np.percentile(v, [lq, uq]) for k, v in pool.items() if v}

    # 3. Applicazione clipping su T7 e T8 e ricalcolo di avg
    for task_name, bp_epochs in all_bp.items():
        for epoch in bp_epochs:
            bp_all_data = epoch.get('bandpower', {})
            for ch in ('T7', 'T8'):
                ch_data = bp_all_data.get(ch, {})
                for band, val in ch_data.items():
                    lim = limits.get((band, ch))
                    if lim is not None and _valid(val):
                        ch_data[band] = float(np.clip(val, lim[0], lim[1]))
            
            # Ricalcola avg = (T7 + T8) / 2
            t7_data = bp_all_data.get('T7', {})
            t8_data = bp_all_data.get('T8', {})
            avg_data = bp_all_data.setdefault('avg', {})
            
            for band in t7_data:
                if band in t8_data:
                    v7 = t7_data[band]
                    v8 = t8_data[band]
                    if _valid(v7) and _valid(v8):
                        avg_data[band] = round((v7 + v8) / 2.0, 6)
                    else:
                        avg_data[band] = np.nan

    return all_bp


def calculate_task_variations_from_baseline(baseline_bp_stats,
                                            baseline_ratio_stats,
                                            task_bp,
                                            task_ratio):
    task_variations = []

    bl_center_key = cst.BASELINE_CENTER_STAT
    bl_scale_key = cst.BASELINE_SCALE_STAT

    for epoch_bp, epoch_ratio in zip(task_bp, task_ratio):
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp']      = {'T7': {}, 'T8': {}, 'avg': {}}
        epoch_var['ratio']   = {'T7': {}, 'T8': {}, 'avg': {}}

        for ch in ['T7', 'T8', 'avg']:
            for band in cst.BANDS.keys():
                if band not in epoch_bp['bandpower']['T7']:
                    continue
                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    baseline_m=baseline_bp_stats[ch][band][bl_center_key],
                    current_value=epoch_bp['bandpower'][ch][band],
                    baseline_s=baseline_bp_stats[ch][band][bl_scale_key],
                )

        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                # Salta ratio non calcolati
                if r not in epoch_ratio['ratios']:
                    continue
                epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                    baseline_m=baseline_ratio_stats[ch][r][bl_center_key],
                    current_value=epoch_ratio['ratios'][r][ch],
                    baseline_s=baseline_ratio_stats[ch][r][bl_scale_key],
                )

        task_variations.append(epoch_var)

    # Statistiche variazioni
    task_variations_stats = {
        'bp':      {'T7': {}, 'T8': {}, 'avg': {}},
        'ratio':   {'T7': {}, 'T8': {}, 'avg': {}},
    }

    for ch in ['T7', 'T8', 'avg']:
        for band in cst.BANDS.keys():
            if band not in task_variations[0]['bp'][ch]:
                continue
            vals = [e['bp'][ch][band] for e in task_variations]
            task_variations_stats['bp'][ch][band] = _get_stats(vals)

    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            if r not in task_variations[0]['ratio'][ch]:
                continue
            vals = [e['ratio'][ch][r] for e in task_variations]
            task_variations_stats['ratio'][ch][r] = _get_stats(vals)


    return task_variations, task_variations_stats

