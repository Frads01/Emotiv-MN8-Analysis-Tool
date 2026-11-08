import numpy as np

from .. import CONSTANTS as cst
# Rinominata: in questo modulo ``info`` e` gia` il nome del dizionario che
# descrive il task, quindi la funzione di log non puo` chiamarsi allo stesso modo.
from ..logging_utils import info as log_info
from .bandpowers import Bandpower
from .indexes import Indexes
from .variations import Variations

#: Chiavi restituite da :func:`_get_stats`, nell'ordine in cui finiscono nelle
#: colonne dei file di output.
#:
#: E` la sorgente unica di questo elenco. ``modules.metrics.utils`` lo importa
#: per riconoscere quali colonne sono statistiche e rinominarle di conseguenza:
#: cosi` aggiungere o togliere una statistica richiede una modifica in un solo
#: punto.
STAT_KEYS = (
    'mean', 'median', 'std', 'mad', 'mad_scaled',
    'q25', 'q75', 'iqr', 'min_val', 'max_val',
)


def _get_stats(data):
    """Calcola le statistiche descrittive di una metrica su una serie di epoche.

    Scarta i valori mancanti (``None`` e ``NaN``), poi calcola le dieci
    statistiche elencate in :data:`STAT_KEYS`.

    Il dizionario restituito ha **sempre** le stesse dieci chiavi, anche quando
    non resta nessun valore valido: in quel caso valgono tutte ``NaN``. Chi
    riceve il risultato non deve quindi controllare quali chiavi esistono.

    Args:
        data: valori della metrica, uno per epoca. Puo` contenere ``None`` e
            ``NaN``, che vengono ignorati.

    Returns:
        dict: le dieci chiavi di :data:`STAT_KEYS`.

            - ``std`` usa ``ddof=0``, cioe` la deviazione di popolazione, non
              quella campionaria.
            - ``mad`` e` la deviazione assoluta mediana: la mediana degli
              scostamenti in valore assoluto dalla mediana. Resiste agli
              outlier molto meglio della deviazione standard.
            - ``mad_scaled`` e` ``mad * 1.4826``. Il fattore rende la MAD
              confrontabile con una deviazione standard quando i dati sono
              distribuiti normalmente, cosi` le due si possono sostituire a
              vicenda come fattore di scala della baseline.
            - ``iqr`` e` ``q75 - q25``, l'ampiezza entro cui cade la metà
              centrale dei valori.
    """
    clean_data = [x for x in data if x is not None and not np.isnan(x)]
    if not clean_data:
        return {key: np.nan for key in STAT_KEYS}

    arr = np.array(clean_data)

    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))

    return {
        'mean':       float(np.mean(arr)),
        'median':     median,
        'std':        float(np.std(arr)),
        'mad':        mad,
        'mad_scaled': mad * 1.4826,
        'q25':        q25,
        'q75':        q75,
        'iqr':        q75 - q25,
        'min_val':    float(np.min(arr)),
        'max_val':    float(np.max(arr)),
    }


def _interpolate_missing_epochs(data_list, data_type, pm_row_ctx=None):
    """Linearly interpolates missing epoch values across channels and bands for dropped segments."""
    import pandas as pd

    if not data_list:
        return data_list

    indices = [e['epoch_idx'] for e in data_list]
    min_idx, max_idx = min(indices), max(indices)

    if len(indices) == max_idx - min_idx + 1:
        return data_list

    data_dict = {e['epoch_idx']: e for e in data_list}
    complete_data = []

    if data_type == 'bandpower':
        chans_present = list(data_list[0]['bandpower'].keys())
        sample_ch = chans_present[0]
        bands_present = list(data_list[0]['bandpower'][sample_ch].keys())
    elif data_type == 'ratios':
        ratios_present = list(data_list[0]['ratios'].keys())
        sample_ratio = ratios_present[0]
        chans_present = list(data_list[0]['ratios'][sample_ratio].keys())

    for current_idx in range(min_idx, max_idx + 1):
        if current_idx in data_dict:
            complete_data.append(data_dict[current_idx])
        else:
            nan_entry = None
            if data_type == 'bandpower':
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    **({'tmin': np.nan, 'tmax': np.nan}
                       if 'tmin' in data_list[0] else {}),
                    'bandpower': {
                        ch: {b: np.nan for b in bands_present}
                        for ch in chans_present
                    }
                }
            elif data_type == 'ratios':
                nan_entry = {
                    'epoch_idx': current_idx,
                    'start_timestamp': np.nan,
                    'start_timestamp_rel': np.nan,
                    **({'tmin': np.nan, 'tmax': np.nan}
                       if 'tmin' in data_list[0] else {}),
                    'ratios': {
                        r: {ch: np.nan for ch in list(data_list[0]['ratios'][r].keys())}
                        for r in ratios_present
                    }
                }

            if nan_entry is not None:
                complete_data.append(nan_entry)

    # Linearly interpolate temporal metadata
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

    # Map Emotiv PM metadata by CSV row index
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
        for ch in chans_present:
            for band in bands_present:
                vals = [e['bandpower'][ch].get(band, np.nan) for e in complete_data]
                vals_interp = pd.Series(vals, dtype=float).interpolate('linear')
                for i, e in enumerate(complete_data):
                    if pd.isna(vals[i]):
                        e['bandpower'].setdefault(ch, {})[band] = (
                            float(vals_interp.iloc[i])
                            if not pd.isna(vals_interp.iloc[i])
                            else np.nan
                        )

    elif data_type == 'ratios':
        for r in ratios_present:
            for ch in list(data_list[0]['ratios'][r].keys()):
                if complete_data[0]['ratios'][r].get(ch) is None:
                    continue
                vals = [e['ratios'][r].get(ch, np.nan) for e in complete_data]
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
    bp = []
    pm_ctx = pm_row_ctx or info.get('pm_row_ctx')
    row0 = pm_ctx.get('row0') if pm_ctx else None
    counter_arr = pm_ctx.get('counter') if pm_ctx else None
    timestamp_arr = pm_ctx.get('timestamp') if pm_ctx else None
    max_len = len(counter_arr) if counter_arr is not None else 0

    events = epochs.events
    sfreq  = epochs.info['sfreq']
    kept_event_times = {}

    # Su una registrazione intera questo ciclo gira su migliaia di epoche e
    # dura decine di secondi. Senza un segnale periodico sembra bloccato.
    # Il passo e` un decimo del totale, quindi al massimo dieci righe: il
    # confronto con il resto del lavoro per epoca e` trascurabile.
    total_epochs = len(epochs)
    progress_step = max(1, total_epochs // 10)
    task_label = info.get('label', 'task')

    # Dati di tutte le epoche, nello stesso ordine dell'iterazione su ``epochs``.
    epoch_data = [epoch.squeeze(0) if epoch.ndim == 3 else epoch for epoch in epochs]

    # Multitaper: PSD di tutte le epoche in una chiamata (~14x piu` veloce e identica
    # bit per bit alla PSD per epoca). Welch resta per epoca: il detrend lineare di
    # scipy su un blocco di epoche cambia l'ultima cifra dei risultati.
    batched_psd = None
    if cst.PSD_ALGORITHM == "multitaper" and epoch_data:
        batched_psd = Bandpower.compute_psd(np.stack(epoch_data), sfreq)

    for i, data_2d in enumerate(epoch_data):
        if i and i % progress_step == 0:
            log_info(f"{task_label}: bande calcolate su {i}/{total_epochs} epoche "
                     f"({100 * i // total_epochs}%)")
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

        psd_i = None if batched_psd is None else (batched_psd[0], batched_psd[1][i])
        bp_all_data = Bandpower().calculate_task_bandpowers(data_2d, sfreq, psd=psd_i)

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
            original_epoch_count = len(epochs)

        if len(bp) < original_epoch_count:
            bp_by_epoch_idx = {e['epoch_idx']: e for e in bp}
            template_bp = bp[0]['bandpower'] if bp else None

            if bp:
                sorted_bp = sorted(bp, key=lambda e: e['epoch_idx'])
                min_idx = sorted_bp[0]['epoch_idx']
                event_time_base = kept_event_times[min_idx] - min_idx * cst.STEP_SEC
            else:
                event_time_base = 0.0

            def _meta_for_epoch(epoch_idx, event_time_sec):
                meta = {
                    'epoch_idx': epoch_idx,
                    'start_timestamp': round(float(info['start_timestamp']) + event_time_sec, 5),
                    'start_timestamp_rel': round(float(info['tmin']) + event_time_sec, 5),
                    'tmin': round(event_time_sec, 5),
                    'tmax': round(event_time_sec + cst.EPOCH_SEC, 5),
                }
                if row0 is not None and counter_arr is not None and timestamp_arr is not None:
                    row_idx = int(row0) + epoch_idx * cst.STEP_SAMPLES
                    if 0 <= row_idx < max_len:
                        meta['csv_counter'] = int(counter_arr[row_idx])
                        meta['csv_timestamp'] = round(float(timestamp_arr[row_idx]), 6)
                return meta

            def _nan_bandpower():
                if template_bp:
                    return {
                        ch: {band: np.nan for band in template_bp.get(ch, {})}
                        for ch in template_bp.keys()
                    }

                bands = list(cst.BANDS.keys())
                if getattr(cst, 'GET_LOG_POWER', False):
                    bands += [f"{band}_log" for band in cst.BANDS.keys()]
                chans = list(info.get('ch_names', cst.CHANS_MN8)) + ['avg']
                return {
                    ch: {band: np.nan for band in bands}
                    for ch in chans
                }

            completed_bp = []
            for epoch_idx in range(original_epoch_count):
                if epoch_idx in bp_by_epoch_idx:
                    completed_bp.append(bp_by_epoch_idx[epoch_idx])
                    continue

                event_time_sec = event_time_base + epoch_idx * cst.STEP_SEC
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
    ratio = Indexes.calculate_task_indexes(bp)

    # Interpolazione epoche mancanti
    if cst.INTERPOLATE_MISSING_EPOCHS:
        ratio = _interpolate_missing_epochs(ratio, 'ratios', pm_row_ctx)


    # ---- Statistiche BP ----
    chans_bp = list(bp[0]['bandpower'].keys())
    bp_stats = {ch: {} for ch in chans_bp}
    for ch in chans_bp:
        for b in bp[0]['bandpower'][ch].keys():
            bp_stats[ch][b] = _get_stats([e['bandpower'][ch][b] for e in bp])

    # ---- Statistiche Ratio ----
    ratios_list = list(ratio[0]['ratios'].keys())
    sample_ratio = ratios_list[0]
    chans_ratio = list(ratio[0]['ratios'][sample_ratio].keys())
    ratio_stats = {ch: {} for ch in chans_ratio}
    for r in ratios_list:
        for ch in ratio[0]['ratios'][r].keys():
            if ch not in ratio_stats:
                ratio_stats[ch] = {}
            vals = [e['ratios'][r][ch] for e in ratio if e['ratios'][r].get(ch) is not None]
            ratio_stats[ch][r] = _get_stats(vals) if vals else None

    return bp_stats, ratio, ratio_stats


def calculate_task_data(epochs, info, pm_row_ctx=None):
    """Computes bandpowers, ratios, and summary statistics across task epochs."""
    bp = calculate_bp_only(epochs, info, pm_row_ctx)
    log_info(f"{info.get('label', 'task')}: bande completate, calcolo di indici e statistiche")
    bp_stats, ratio, ratio_stats = calculate_ratios_and_stats(bp, info, pm_row_ctx)
    log_info(f"{info.get('label', 'task')}: indici e statistiche completati")
    return bp, bp_stats, ratio, ratio_stats




def is_epoch_in_valid_infos(epoch, valid_infos):
    if valid_infos is None:
        return True
    w_start = epoch.get('start_timestamp_rel', epoch.get('tmin'))
    if w_start is None or (isinstance(w_start, float) and np.isnan(w_start)):
        return False
    w_end = epoch.get('tmax', w_start + getattr(cst, 'EPOCH_SEC', 4.0))
    if 'start_timestamp_rel' in epoch and 'tmin' in epoch and not np.isnan(epoch['tmin']):
        w_end = w_start + (w_end - epoch.get('tmin', w_start))

    for info in valid_infos:
        tmin = info.get('tmin')
        tmax = info.get('tmax')
        if tmin is not None and tmax is not None:
            if w_end > tmin + 1e-5 and w_start < tmax - 1e-5:
                return True
    return False


def global_winsorize_bands(all_bp: dict, valid_infos: list | None = None):
    """
    Applies global percentile winsorization to raw bandpowers.
    Limits are computed across sessions per band and channel.
    """
    if not getattr(cst, "WINSORIZE", False):
        return all_bp

    import numpy as np
    from collections import defaultdict
    pool = defaultdict(list)

    def _valid(v):
        return v is not None and not np.isnan(v)

    # 1. Raccolta dati nel pool globale (canali reali, escludendo i cluster avg)
    for _task_name, bp_epochs in all_bp.items():
        for epoch in bp_epochs:
            if valid_infos is not None and not is_epoch_in_valid_infos(epoch, valid_infos):
                continue
            bp_all_data = epoch.get('bandpower', {})
            real_chans = [ch for ch in bp_all_data.keys() if ch != 'avg']
            for ch in real_chans:
                ch_data = bp_all_data.get(ch, {})
                for band, val in ch_data.items():
                    if _valid(val):
                        pool[(band, ch)].append(val)

    # 2. Calcolo percentili
    lq, uq = cst.WINSOR_LOWER_Q * 100, cst.WINSOR_UPPER_Q * 100
    limits = {k: np.percentile(v, [lq, uq]) for k, v in pool.items() if v}

    # 3. Applicazione clipping e ricalcolo cluster
    for _task_name, bp_epochs in all_bp.items():
        for epoch in bp_epochs:
            bp_all_data = epoch.get('bandpower', {})
            real_chans = [ch for ch in bp_all_data.keys() if ch != 'avg']
            for ch in real_chans:
                ch_data = bp_all_data.get(ch, {})
                for band, val in ch_data.items():
                    lim = limits.get((band, ch))
                    if lim is not None and _valid(val):
                        ch_data[band] = float(np.clip(val, lim[0], lim[1]))
            
            # Ricalcola cluster avg per MN8 (T7, T8)
            if 'T7' in bp_all_data and 'T8' in bp_all_data:
                for band in list(bp_all_data['T7'].keys()):
                    if band in bp_all_data['T8']:
                        v7, v8 = bp_all_data['T7'][band], bp_all_data['T8'][band]
                        if _valid(v7) and _valid(v8):
                            bp_all_data.setdefault('avg', {})[band] = round((v7 + v8) / 2.0, 6)

    return all_bp


def calculate_task_variations_from_baseline(baseline_bp_stats,
                                            baseline_ratio_stats,
                                            task_bp,
                                            task_ratio,
                                            get_log_variation=None):
    task_variations = []

    bl_center_key = cst.BASELINE_CENTER_STAT
    bl_scale_key = cst.BASELINE_SCALE_STAT

    chans_bp = list(baseline_bp_stats.keys())
    chans_ratio = list(baseline_ratio_stats.keys())

    for epoch_bp, epoch_ratio in zip(task_bp, task_ratio):
        epoch_var = {k: v for k, v in epoch_bp.items() if k != 'bandpower'}

        epoch_var['bp']      = {ch: {} for ch in chans_bp}
        epoch_var['ratio']   = {ch: {} for ch in chans_ratio}

        for ch in chans_bp:
            if ch not in epoch_bp['bandpower']:
                continue
            for band in baseline_bp_stats[ch].keys():
                if band not in epoch_bp['bandpower'][ch]:
                    continue
                epoch_var['bp'][ch][band] = Variations().calculate_variation(
                    baseline_m=baseline_bp_stats[ch][band][bl_center_key],
                    current_value=epoch_bp['bandpower'][ch][band],
                    baseline_s=baseline_bp_stats[ch][band][bl_scale_key],
                    get_log_variation=get_log_variation,
                )

        for ch in chans_ratio:
            if ch not in baseline_ratio_stats:
                continue
            for r in baseline_ratio_stats[ch].keys():
                if r not in epoch_ratio['ratios'] or ch not in epoch_ratio['ratios'][r]:
                    continue
                if baseline_ratio_stats[ch][r] is None:
                    continue
                epoch_var['ratio'][ch][r] = Variations().calculate_variation(
                    baseline_m=baseline_ratio_stats[ch][r][bl_center_key],
                    current_value=epoch_ratio['ratios'][r][ch],
                    baseline_s=baseline_ratio_stats[ch][r][bl_scale_key],
                    get_log_variation=get_log_variation,
                )

        task_variations.append(epoch_var)

    # Variation statistics
    task_variations_stats = {
        'bp':      {ch: {} for ch in chans_bp},
        'ratio':   {ch: {} for ch in chans_ratio},
    }

    for ch in chans_bp:
        if ch not in task_variations[0]['bp']:
            continue
        for band in task_variations[0]['bp'][ch].keys():
            vals = [e['bp'][ch][band] for e in task_variations if band in e['bp'][ch]]
            if vals:
                task_variations_stats['bp'][ch][band] = _get_stats(vals)

    for ch in chans_ratio:
        if ch not in task_variations[0]['ratio']:
            continue
        for r in task_variations[0]['ratio'][ch].keys():
            vals = [e['ratio'][ch][r] for e in task_variations if r in e['ratio'][ch]]
            if vals:
                task_variations_stats['ratio'][ch][r] = _get_stats(vals)

    return task_variations, task_variations_stats

