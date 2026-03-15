from . import *

def _get_stats(data):
    clean_data = [x for x in data if x is not None and not np.isnan(x)]
    if not clean_data:
        return {
            'mean': np.nan, 'median': np.nan,
            'std': np.nan, 'mad': np.nan, 'mad_scaled': np.nan,
            'q25': np.nan, 'q75': np.nan, 'iqr': np.nan,
            'min_val': np.nan, 'max': np.nan,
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
        'mad_scaled': mad_scaled,   # equivalente gaussiano robusto della SD
        'q25':        q25,
        'q75':        q75,
        'iqr':        iqr,
        'min_val':    min_val,
        'max':        max_val,
    }


def _interpolate_missing_epochs(data_list, data_type):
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
            if data_type == 'bandpower':
                bands_present = list(data_list[0]['bandpower']['T7'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'bandpower': {
                        'T7': {b: np.nan for b in bands_present},
                        'T8': {b: np.nan for b in bands_present},
                    }
                }
            elif data_type == 'ratios':
                ratios_present = list(data_list[0]['ratios'].keys())
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    'tmin': np.nan,
                    'tmax': np.nan,
                    'ratios': {
                        r: {'T7': np.nan, 'T8': np.nan, 'avg': np.nan}
                        for r in ratios_present
                    }
                }

            complete_data.append(nan_entry)

    # Interpola metadati temporali
    timestamps     = pd.Series([e['start_timestamp']     for e in complete_data]).interpolate('linear')
    timestamps_rel = pd.Series([e['start_timestamp_rel'] for e in complete_data]).interpolate('linear')
    tmin_vals      = pd.Series([e['tmin']                for e in complete_data]).interpolate('linear')
    tmax_vals      = pd.Series([e['tmax']                for e in complete_data]).interpolate('linear')

    for i, e in enumerate(complete_data):
        e['start_timestamp']     = round(float(timestamps.iloc[i]),     6)
        e['start_timestamp_rel'] = round(float(timestamps_rel.iloc[i]), 6)
        e['tmin']                = round(float(tmin_vals.iloc[i]),      2)
        e['tmax']                = round(float(tmax_vals.iloc[i]),      2)

    # Interpola valori specifici
    if data_type == 'bandpower':
        bands_present = list(data_list[0]['bandpower']['T7'].keys())
        for ch in ['T7', 'T8']:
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


def calculate_task_data(epochs, info):
    """
    Calcola bandpower e ratio per tutte le epoche.

    Returns:
        bp, bp_stats, ratio, ratio_stats
    """
    bp, ratio = [], []

    events = epochs.events
    sfreq  = epochs.info['sfreq']

    idx_calc = Indexes()

    for i, epoch in enumerate(epochs):
        event_time_sec = events[i, 0] / sfreq

        meta = {
            'epoch_idx':           int(epochs.selection[i]),
            'start_timestamp':     round(float(info['start_timestamp']) + event_time_sec, 6),
            'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 6),
            'tmin':                round(event_time_sec - cst.EPOCH_SEC, 2),
            'tmax':                round(event_time_sec, 2),
        }

        # epoch ha shape (1, n_channels, n_times) → squeeze a (n_channels, n_times)
        data_2d = epoch.squeeze(0) if epoch.ndim == 3 else epoch

        # ---- PSD Welch via MNE ----
        spec = PSD().calculate_welch_psd(epochs[i])
        psd_data, _ = spec.get_data(return_freqs=True)

        # ---- Bandpower: calcola potenza assoluta (e relativa se richiesto) ----
        # bp_all_data = { 'T7': { band: float, [band+'_rel': float] }, 'T8': { ... } }
        # Contiene sempre la potenza assoluta; se USE_RELATIVE_POWER=True contiene anche '_rel'
        bp_all_data = Bandpower.calculate_task_bp(data_2d, sfreq, is_relative=cst.USE_RELATIVE_POWER)

        # Formato output pubblico: salva tutti i dati calcolati
        bp.append({
            **meta,
            'bandpower': bp_all_data
        })

        # ---- Ratios: Indexes usa solo le bande assolute (senza '_rel') ----
        # Crea un dict filtrato con solo le bande base per i calcoli dei ratios
        _bp_for_ratios = {
            b: {'T7': bp_all_data['T7'][b], 'T8': bp_all_data['T8'][b]}
            for b in cst.BANDS
        }
        ratio.append({
            **meta,
            'ratios': idx_calc.calculate_task_ratios(_bp_for_ratios)
        })

    # Interpolazione epoche mancanti
    if cst.INTERPOLATE_MISSING_EPOCHS:
        bp      = _interpolate_missing_epochs(bp,      'bandpower')
        ratio   = _interpolate_missing_epochs(ratio,   'ratios')

    # ---- Statistiche BP ----
    bp_stats = {'T7': {}, 'T8': {}}
    for ch in ['T7', 'T8']:
        # Statistiche per bande assolute
        for b in cst.BANDS.keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

        # Statistiche per bande relative (se presenti)
        if cst.USE_RELATIVE_POWER:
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

    return bp, bp_stats, ratio, ratio_stats


def calculate_task_variations_from_baseline(baseline_bp_stats,
                                            baseline_ratio_stats,
                                            task_bp,
                                            task_ratio):
    task_variations = []

    for epoch_bp, epoch_ratio in zip(task_bp, task_ratio):
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp']      = {'T7': {}, 'T8': {}}
        epoch_var['ratio']   = {'T7': {}, 'T8': {}, 'avg': {}}

        for ch in ['T7', 'T8']:
            for band in cst.BANDS.keys():
                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    baseline_mean=baseline_bp_stats[ch][band]['median'],
                    current_value=epoch_bp['bandpower'][ch][band],
                    baseline_std=baseline_bp_stats[ch][band]['std'],
                    is_log=cst.IS_LOG,
                    is_std=cst.USE_STD_FOR_VARIATION,
                )

            # Calcola variazioni per bande relative se presenti
            if cst.USE_RELATIVE_POWER:
                for band in cst.BANDS.keys():
                    rel_key = band + '_rel'
                    if rel_key in epoch_bp['bandpower'][ch] and rel_key in baseline_bp_stats[ch]:
                        epoch_var['bp'][ch][rel_key] = Variations().calculate_variation(
                            baseline_mean=baseline_bp_stats[ch][rel_key]['median'],
                            current_value=epoch_bp['bandpower'][ch][rel_key],
                            baseline_std=baseline_bp_stats[ch][rel_key]['std'],
                            is_log=cst.IS_LOG,
                            is_std=cst.USE_STD_FOR_VARIATION,
                        )

        for ch in ['T7', 'T8', 'avg']:
            for r in cst.RATIOS.keys():
                if not (r == 'aa' and ch in ('T7', 'T8')):
                    epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                        baseline_mean=baseline_ratio_stats[ch][r]['median'],
                        current_value=epoch_ratio['ratios'][r][ch],
                        baseline_std=baseline_ratio_stats[ch][r]['std'],
                        is_std=cst.USE_STD_FOR_VARIATION,
                    )

        task_variations.append(epoch_var)

    # Statistiche variazioni
    task_variations_stats = {
        'bp':      {'T7': {}, 'T8': {}},
        'ratio':   {'T7': {}, 'T8': {}, 'avg': {}},
    }

    for ch in ['T7', 'T8']:
        for band in cst.BANDS.keys():
            if band in task_variations[0]['bp'][ch]:
                vals = [e['bp'][ch][band] for e in task_variations]
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

        # Statistiche per bande relative se presenti
        if cst.USE_RELATIVE_POWER:
            for band in cst.BANDS.keys():
                rel_key = band + '_rel'
                if rel_key in task_variations[0]['bp'][ch]:
                    vals = [e['bp'][ch][rel_key] for e in task_variations]
                    task_variations_stats['bp'][ch][rel_key] = _get_stats(vals)

    for ch in ['T7', 'T8', 'avg']:
        for r in cst.RATIOS.keys():
            if r in task_variations[0]['ratio'][ch]:
                vals = [e['ratio'][ch][r] for e in task_variations]
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)


    return task_variations, task_variations_stats

