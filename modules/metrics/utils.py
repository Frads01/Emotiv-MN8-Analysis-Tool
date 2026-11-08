import json
import os

import numpy as np
import pandas
import pandas as pd

from .. import CONSTANTS as cst
from .std_metrics import StdMetrics
import re
from pathlib import Path

# is_epoch_in_valid_infos era duplicata qui, identica a quella di
# features/utils.py. Ora esiste una sola copia, quella del modulo che
# produce le epoche.
from ..features.utils import STAT_KEYS, is_epoch_in_valid_infos
from ..logging_utils import warning

# ---------------------------------------------------------------------------
# Forma canonica dei nomi di colonna
# ---------------------------------------------------------------------------
#
# Un nome di colonna e` canonico quando il canale sta in ULTIMA posizione:
#
#     band.<banda>.<canale>                  es. band.theta.T7
#     ratio.<indice>.<canale>                es. ratio.tli.avg
#     band.<banda>.<canale>.<statistica>     es. band.theta.T7.median
#     ratio.<indice>.<canale>.<statistica>   es. ratio.tli.avg.iqr
#
# Le funzioni di rinomina qui sotto portano in questa forma i nomi che
# `pandas.json_normalize` ricava dai dizionari in memoria, dove l'ordine dei
# campi segue l'annidamento (prima il canale, poi la banda).
#
# Tutte le regole sono IDEMPOTENTI: applicarle due volte da` lo stesso
# risultato di applicarle una volta. L'idempotenza e` garantita dalla guardia
# su CANALI_E_CLUSTER: lo scambio avviene solo se il primo campo e` un canale,
# cioe` solo se il nome NON e` ancora canonico. Senza quella guardia un nome
# gia` corretto come `ratio.tli.avg` verrebbe rovinato in `ratio.avg.tli`.

#: Canali reali dell'headset MN8 piu` il cluster mediato.
#: Un nome e` da scambiare quando il PRIMO campo dopo il prefisso e` uno di
#: questi: vuol dire che il canale sta in posizione sbagliata.
CHANNELS_AND_CLUSTERS = frozenset({"T7", "T8", "avg"})

#: Suffissi che identificano una colonna di statistica.
#: Vengono da ``STAT_KEYS`` in ``modules/features/utils.py``, cioe` dalle chiavi
#: che ``_get_stats`` produce davvero. Prima erano elencati a mano e l'elenco
#: era sbagliato: conteneva ``min`` e ``max``, che non esistono, e non
#: conteneva ``mad``, ``mad_scaled``, ``min_val`` e ``max_val``, che esistono.
STAT_SUFFIXES = tuple(STAT_KEYS)

#: Alternativa regex dei suffissi, dal piu` lungo al piu` corto.
#: L'ordine decrescente evita che ``mad`` consumi il prefisso di
#: ``mad_scaled`` lasciando l'ancora ``$`` senza corrispondenza.
_RX_STAT = "|".join(re.escape(s) for s in sorted(STAT_SUFFIXES, key=len, reverse=True))


def _valid(v):
    """True se il valore e` utilizzabile, cioe` non ``None`` e non ``NaN``.

    Era definita tre volte, identica, annidata dentro ``global_winsorization``,
    ``global_normalization`` e ``normalize_baseline_reference``.
    """
    return v is not None and not np.isnan(v)


def _to01(v, vmin, vmax):
    """Normalizza un valore nell'intervallo [0, 1] secondo ``cst.NORM_TYPE``.

    Era definita due volte, annidata dentro ``global_normalization`` e
    ``normalize_baseline_reference``: i due corpi differivano solo per il nome
    dei parametri, ``p1, p2`` contro ``vmin, vmax``.

    Args:
        v: il valore da normalizzare.
        vmin: estremo inferiore dell'intervallo di riferimento, calcolato
            globalmente su tutti i task.
        vmax: estremo superiore dello stesso intervallo.

    Returns:
        float: il valore portato in [0, 1], oppure ``NaN`` se ``v`` non e`
        utilizzabile. Il calcolo dipende da ``cst.NORM_TYPE``:

            - ``minmax`` riscala linearmente fra vmin e vmax e satura ai bordi;
            - ``center`` usa un intervallo simmetrico attorno allo zero, di
              ampiezza ``max(|vmin|, |vmax|)``. Non guarda l'ampiezza
              ``vmax - vmin``, quindi con vmin uguale a vmax il risultato non
              vale 0.5 a meno che anche il modulo sia nullo: e` voluto;
            - ``exp`` applica una sigmoide centrata sulla media dei due
              estremi.

        Con un intervallo di ampiezza nulla restituisce 0.5.

    Raises:
        ValueError: se ``cst.NORM_TYPE`` non e` uno dei tre valori previsti.

    Nota: esiste anche :func:`_to01_val`, che fa lo stesso calcolo ma e` piu`
    tollerante. Accetta estremi ``None`` restituendo ``NaN``, e con un
    ``NORM_TYPE`` sconosciuto ripiega su minmax invece di sollevare un errore.
    Le due non sono state unite perche` unificare il ramo dell'errore
    cambierebbe il comportamento dei rispettivi chiamanti.
    """
    if not _valid(v):
        return np.nan

    match cst.NORM_TYPE:
        case "minmax":
            if abs(vmax - vmin) < 1e-12:
                return 0.5
            return float(np.clip((float(v) - vmin) / (vmax - vmin), 0.0, 1.0))
        case "center":
            bound = max(abs(vmin), abs(vmax))
            if bound < 1e-12:
                return 0.5
            return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
        case "exp":
            average = (vmax + vmin) / 2.0
            range_ = vmax - vmin
            scaled = 1.0 / (1 + np.exp(-5.0 * (float(v) - average) / range_))
            return float(scaled)
        case _:
            raise ValueError(f"Unknown normalization: {cst.NORM_TYPE}")


def _canonical_name(prefix, first, second, suffix=""):
    """Mette il canale in ultima posizione, se non lo e` gia`.

    Args:
        prefisso: ``"band."``, ``"ratio."`` oppure ``""``.
        primo: primo campo dopo il prefisso.
        secondo: secondo campo dopo il prefisso.
        suffisso: statistica finale, con il punto davanti, oppure stringa vuota.

    Returns:
        str: il nome canonico. Se ``primo`` e` un canale i due campi vengono
        scambiati; altrimenti restano come sono, perche` il nome e` gia`
        canonico e toccarlo lo romperebbe.
    """
    if first in CHANNELS_AND_CLUSTERS:
        return f"{prefix}{second}.{first}{suffix}"
    return f"{prefix}{first}.{second}{suffix}"


def _remap_output_column_name(col_name):
    """Porta nella forma canonica il nome di una colonna di dati.

    Gestisce i nomi che arrivano da ``json_normalize`` sulle strutture in
    memoria. Le forme riconosciute, con un esempio ciascuna:

    ===============================  ======================
    in ingresso                      in uscita
    ===============================  ======================
    ``bandpower.T7.theta``           ``band.theta.T7``
    ``ratios.tli.avg``               ``ratio.tli.avg``
    ``bp.T7.theta``                  ``band.theta.T7``
    ``band.T7.theta``                ``band.theta.T7``
    ``ratio.avg.tli``                ``ratio.tli.avg``
    ``variations.bp.T7.theta``       ``band.theta.T7``
    ``variations.band.T7.theta``     ``band.theta.T7``
    ``variations.ratio.avg.tli``     ``ratio.tli.avg``
    ===============================  ======================

    Un nome che nessuna regola riconosce viene restituito intatto, e cosi` un
    valore che non sia una stringa.
    """
    if not isinstance(col_name, str):
        return col_name

    # bandpower.T7.theta -> band.theta.T7
    m = re.match(r"^bandpower\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # ratios.tli.avg -> ratio.tli.avg
    m = re.match(r"^ratios\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # bp.T7.theta -> band.theta.T7
    m = re.match(r"^bp\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # band.T7.theta -> band.theta.T7   (band.theta.T7 resta invariato)
    m = re.match(r"^band\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # ratio.avg.tli -> ratio.tli.avg   (ratio.tli.avg resta invariato)
    m = re.match(r"^ratio\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # variations.bp.T7.theta -> band.theta.T7
    m = re.match(r"^variations\.(?:bp|band)\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2))

    # variations.ratio.avg.tli -> ratio.tli.avg
    m = re.match(r"^variations\.ratio\.([^.]+)\.([^.]+)$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2))

    # Riferimento di baseline, cinque campi con la dimensione cognitiva:
    #   bp.load.theta.T7.baseline_norm -> band.theta.T7.load.baseline_norm
    #   ratio.load.tli.avg.baseline    -> ratio.tli.avg.load.baseline
    # La dimensione passa dopo il canale, cosi` i primi tre campi restano la
    # forma canonica. Rete di sicurezza: oggi la struttura di
    # `normalize_baseline_reference` produce gia` l'ordine giusto, ma un
    # produttore che usasse il vecchio ordine verrebbe corretto in esportazione.
    m = re.match(r"^(bp|band|ratio)\.([^.]+)\.([^.]+)\.([^.]+)\.(baseline|baseline_norm)$",
                 col_name)
    if m:
        testa, dim, metric, channel, suff = m.groups()
        prefix = "ratio." if testa == "ratio" else "band."
        if channel in CHANNELS_AND_CLUSTERS and dim not in CHANNELS_AND_CLUSTERS:
            return f"{prefix}{metric}.{channel}.{dim}.{suff}"
        return col_name

    return col_name


def _remap_stats_column_name(col_name, raw_prefix=""):
    """Porta nella forma canonica il nome di una colonna di statistiche.

    Come :func:`_remap_output_column_name`, ma per i nomi che terminano con una
    statistica fra quelle di :data:`STAT_SUFFIXES`:

    =========================  ============  ===========================
    in ingresso                prefisso      in uscita
    =========================  ============  ===========================
    ``bp.T7.theta.min_val``    (indiff.)     ``band.theta.T7.min_val``
    ``band.T7.theta.iqr``      (indiff.)     ``band.theta.T7.iqr``
    ``ratio.avg.tli.max_val``  (indiff.)     ``ratio.tli.avg.max_val``
    ``T7.theta.median``        ``"band."``   ``band.theta.T7.median``
    ``avg.tli.mad_scaled``     ``"ratio."``  ``ratio.tli.avg.mad_scaled``
    ``T7.theta.median``        ``""``        ``theta.T7.median``
    =========================  ============  ===========================

    Args:
        col_name: nome della colonna.
        prefisso_grezzo: prefisso da aggiungere ai nomi che non ne hanno uno,
            ``"band."`` oppure ``"ratio."``. Serve per i file di statistiche
            grezze, dove ``json_normalize`` produce ``T7.theta.median``: il
            nome da solo non dice se ``theta`` sia una banda o un indice, quindi
            l'informazione arriva da :func:`save_data_to_file`, che sa in quale
            sottocartella sta scrivendo. Vuoto significa: non aggiungere nulla.
    """
    if not isinstance(col_name, str):
        return col_name

    # bp.T7.theta.median -> band.theta.T7.median
    m = re.match(rf"^bp\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2), f".{m.group(3)}")

    # band.T7.theta.median -> band.theta.T7.median
    m = re.match(rf"^band\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("band.", m.group(1), m.group(2), f".{m.group(3)}")

    # ratio.avg.tli.median -> ratio.tli.avg.median
    m = re.match(rf"^ratio\.([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name("ratio.", m.group(1), m.group(2), f".{m.group(3)}")

    # T7.theta.median -> band.theta.T7.median   (statistiche grezze)
    m = re.match(rf"^([^.]+)\.([^.]+)\.({_RX_STAT})$", col_name)
    if m:
        return _canonical_name(raw_prefix, m.group(1), m.group(2), f".{m.group(3)}")

    return col_name


def load_emotiv_pm(path):
    """
    Loads Emotiv Performance Metrics file (.pm.bp.csv).

    Args:
        path (str): File path to Emotiv CSV.

    Returns:
        list[dict]: List of records containing PM values and timestamps.
    """
    emotiv_rec = pandas.read_csv(path, header=1)
    pm_columns = [col for col in emotiv_rec.columns if "PM." in col or "Timestamp" in col]
    pms = emotiv_rec[pm_columns].to_dict(orient='records')
    return pms


def _interp_on_unix_timestamps(src_timestamp, src_values, dst_timestamp):
    src_t = np.asarray(src_timestamp, dtype=float)
    src_v = np.asarray(src_values, dtype=float)
    dst_t = np.asarray(dst_timestamp, dtype=float)

    valid = np.isfinite(src_t) & np.isfinite(src_v)
    if not np.any(valid):
        return np.full(dst_t.shape, np.nan, dtype=float)

    src_t = src_t[valid]
    src_v = src_v[valid]

    order = np.argsort(src_t)
    src_t = src_t[order]
    src_v = src_v[order]

    uniq_t, uniq_idx = np.unique(src_t, return_index=True)
    uniq_v = src_v[uniq_idx]

    if uniq_t.size == 1:
        out = np.full(dst_t.shape, np.nan, dtype=float)
        out[np.isfinite(dst_t)] = float(uniq_v[0])
        return out

    out = np.interp(dst_t, uniq_t, uniq_v)
    # Clamp small boundary discrepancies within 8s; set NaN only for far points
    far_out = (dst_t < uniq_t[0] - 8.0) | (dst_t > uniq_t[-1] + 8.0)
    out[far_out] = np.nan
    return out


def attach_pm_to_metrics(metric_pack, pm_df_valid, pm_baseline_stats=None, bl_info=None, valid_infos=None):
    from .std_metrics import StdMetrics

    pm_timestamp = pd.to_numeric(pm_df_valid['Timestamp'], errors='coerce').to_numpy(dtype=float)

    # Definizione sorgenti PM per MN8 (PM.CognitiveStress e PM.Attention)
    # Per specifica, il campo Scaled di Emotiv (in [0, 1]) costituisce la serie .raw originale
    def _get_pm_col(name):
        col_scaled = f'PM.{name}.Scaled'
        if col_scaled in pm_df_valid.columns:
            return pd.to_numeric(pm_df_valid[col_scaled], errors='coerce').to_numpy(dtype=float)
        col_raw = f'PM.{name}.Raw'
        if col_raw in pm_df_valid.columns:
            return pd.to_numeric(pm_df_valid[col_raw], errors='coerce').to_numpy(dtype=float)
        return None

    pm_sources = {}
    stress_vals = _get_pm_col('CognitiveStress')
    if stress_vals is not None:
        pm_sources['stress'] = stress_vals

    att_vals = _get_pm_col('Attention')
    if att_vals is not None:
        pm_sources['attention'] = att_vals

    metric_to_pm = {
        'stress':  [pm for pm in ['stress'] if pm in pm_sources],
        'att':     [pm for pm in ['attention'] if pm in pm_sources],
    }

    smooth_enabled = getattr(cst, "SMOOTH_DATA", False)
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    for metric_key, pm_names in metric_to_pm.items():
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]
        if not any(np.isfinite(dst_timestamps)):
            dst_timestamps = [float(epoch.get('start_timestamp_rel', np.nan)) for epoch in metric_data]

        for pm_name in pm_names:
            raw_interp = _interp_on_unix_timestamps(pm_timestamp, pm_sources[pm_name], dst_timestamps)

            # 1. Smoothing coerente con impostazioni EEG
            if smooth_enabled and any(np.isfinite(raw_interp)):
                if valid_infos:
                    raw_series_smoothed = pd.Series(raw_interp).copy()
                    for info in valid_infos:
                        seg_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [info])]
                        if not seg_indices:
                            continue
                        i_start = seg_indices[0]
                        i_end = seg_indices[-1]
                        pad_start = max(0, i_start - half_win)
                        pad_end = min(len(raw_interp), i_end + 1 + half_win)
                        ctx_vals = raw_interp[pad_start:pad_end]
                        if any(np.isfinite(ctx_vals)):
                            s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                            offset = i_start - pad_start
                            for k, idx in enumerate(seg_indices):
                                val_s = s_series.iloc[offset + k]
                                raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
                    smoothed_series = raw_series_smoothed.to_numpy(dtype=float)
                else:
                    smoothed_series = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
            else:
                smoothed_series = raw_interp.copy()

            # 2. Scaling su pool dei soli task validi
            if valid_infos:
                valid_mask = np.array([is_epoch_in_valid_infos(e, valid_infos) for e in metric_data], dtype=bool)
                pool_vals = smoothed_series[valid_mask]
            else:
                pool_vals = smoothed_series
            pool_finite = pool_vals[np.isfinite(pool_vals)]

            if len(pool_finite) > 0:
                p_min = float(np.min(pool_finite))
                p_max = float(np.max(pool_finite))
            else:
                p_min, p_max = 0.0, 1.0

            scaled_series = np.array([_to01_val(v, p_min, p_max) for v in smoothed_series], dtype=float)

            # 3. Memorizzazione nei tre livelli (.raw, .smoothed, .scaled)
            for i, epoch in enumerate(metric_data):
                epoch_pm = epoch.setdefault('pm', {})
                epoch_pm[pm_name] = {
                    'raw': float(raw_interp[i]) if np.isfinite(raw_interp[i]) else np.nan,
                    'smoothed': float(smoothed_series[i]) if np.isfinite(smoothed_series[i]) else np.nan,
                    'scaled': float(scaled_series[i]) if np.isfinite(scaled_series[i]) else np.nan,
                }


def attach_tsc_to_metrics(metric_pack, tsc_sources, valid_infos=None):
    """
    Aggancia le inferenze neurali TSCeption (STEW per cognitive load, MSD per stress)
    memorizzando i tre livelli: .raw, .smoothed, .scaled.
    """
    from .std_metrics import StdMetrics

    smooth_enabled = getattr(cst, "SMOOTH_DATA", False)
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    metric_mapping = {
        'stew': 'cl',
        'msd': 'stress',
    }

    for ds_key, metric_key in metric_mapping.items():
        if ds_key not in tsc_sources:
            continue
        metric_data = metric_pack.get(metric_key)
        if not metric_data:
            continue

        src_data = tsc_sources[ds_key]
        src_ts = src_data.get('timestamp')
        src_probs = src_data.get('probs')
        if src_ts is None or src_probs is None or len(src_ts) == 0:
            continue

        dst_timestamps = [float(epoch.get('start_timestamp', np.nan)) for epoch in metric_data]
        if not any(np.isfinite(dst_timestamps)):
            dst_timestamps = [float(epoch.get('start_timestamp_rel', np.nan)) for epoch in metric_data]

        raw_interp = _interp_on_unix_timestamps(src_ts, src_probs, dst_timestamps)

        # 1. Smoothing
        if smooth_enabled and any(np.isfinite(raw_interp)):
            if valid_infos:
                raw_series_smoothed = pd.Series(raw_interp).copy()
                for info in valid_infos:
                    seg_indices = [i for i, e in enumerate(metric_data) if is_epoch_in_valid_infos(e, [info])]
                    if not seg_indices:
                        continue
                    i_start = seg_indices[0]
                    i_end = seg_indices[-1]
                    pad_start = max(0, i_start - half_win)
                    pad_end = min(len(raw_interp), i_end + 1 + half_win)
                    ctx_vals = raw_interp[pad_start:pad_end]
                    if any(np.isfinite(ctx_vals)):
                        s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                        offset = i_start - pad_start
                        for k, idx in enumerate(seg_indices):
                            val_s = s_series.iloc[offset + k]
                            raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
                smoothed_series = raw_series_smoothed.to_numpy(dtype=float)
            else:
                smoothed_series = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
        else:
            smoothed_series = raw_interp.copy()

        # 2. Scaling su pool valid_infos
        if valid_infos:
            valid_mask = np.array([is_epoch_in_valid_infos(e, valid_infos) for e in metric_data], dtype=bool)
            pool_vals = smoothed_series[valid_mask]
        else:
            pool_vals = smoothed_series
        pool_finite = pool_vals[np.isfinite(pool_vals)]

        if len(pool_finite) > 0:
            p_min = float(np.min(pool_finite))
            p_max = float(np.max(pool_finite))
        else:
            p_min, p_max = 0.0, 1.0

        scaled_series = np.array([_to01_val(v, p_min, p_max) for v in smoothed_series], dtype=float)

        # 3. Memorizzazione in epoch['tsc'][ds_key]
        for i, epoch in enumerate(metric_data):
            epoch_tsc = epoch.setdefault('tsc', {})
            epoch_tsc[ds_key] = {
                'raw': float(raw_interp[i]) if np.isfinite(raw_interp[i]) else np.nan,
                'smoothed': float(smoothed_series[i]) if np.isfinite(smoothed_series[i]) else np.nan,
                'scaled': float(scaled_series[i]) if np.isfinite(scaled_series[i]) else np.nan,
            }


def _filter_metric_extra_fields(data, keep_fields, key='pm'):
    filtered = []
    for epoch in data:
        row = {**epoch}
        pack = row.get(key)
        if isinstance(pack, dict):
            out_pack = {}
            for item_name, item_vals in pack.items():
                if not isinstance(item_vals, dict):
                    continue
                out_vals = {}
                for f in keep_fields:
                    if f in item_vals:
                        out_vals[f] = item_vals[f]
                if out_vals:
                    out_pack[item_name] = out_vals
            if out_pack:
                row[key] = out_pack
            else:
                row.pop(key, None)
        filtered.append(row)
    return filtered


def filter_metric_pm_fields_for_raw(data):
    return _filter_metric_extra_fields(data, keep_fields=('raw',), key='pm')


def filter_metric_pm_fields_for_norm(data):
    return _filter_metric_extra_fields(data, keep_fields=('smoothed', 'scaled'), key='pm')


def save_data_to_file(save_path, subfolder, var_name, data, ext='csv'):
    """
    Saves structured data (JSON or CSV) inside the target analysis directory.

    Args:
        save_path (str): Subject base directory (e.g. RESULTS/Sub49_...).
        subfolder (str): Relative subfolder (e.g. 'stroop/bp').
        var_name (str): Filename without extension.
        data (dict | list | pd.DataFrame): Data payload.
        ext (str): File extension ('csv' or 'json'). Default is 'csv'.
    """
    # Use save_path directly for path resolution
    if "FULL_RECORD" in save_path:
        parts = subfolder.split('/')
        if len(parts) > 1 and parts[0] == "full_record":
            subfolder = '/'.join(parts[1:])
        path = os.path.join(save_path, subfolder)
    elif subfolder == "baseline_reference":
        path = os.path.join(save_path, subfolder)
    else:
        path = os.path.join(save_path, 'ANALYSIS_RES', subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, f"{var_name}.{ext}")

    if ext == 'json':
        with open(full_path, 'w') as f:
            json.dump(data, f, indent=4)
    else:
        df_export = pd.json_normalize(data)
        # Prima la rinomina dei nomi di dato, poi quella delle statistiche, e
        # solo sulle colonne che terminano davvero con una statistica.
        # L'elenco dei suffissi viene da STAT_SUFFIXES: la catena di endswith
        # scritta a mano che stava qui elencava '.min' e '.max', che non
        # esistono, e ometteva '.mad', '.mad_scaled', '.min_val' e '.max_val',
        # che esistono. Per questo nei file *_stats.csv convivevano due forme:
        # 'theta.T7.median' accanto a 'T7.theta.mad'.
        stat_suffix_dots = tuple(f".{s}" for s in STAT_SUFFIXES)

        # I file di statistiche grezze hanno colonne come 'T7.theta.median':
        # il nome da solo non dice se 'theta' e` una banda o un indice. La
        # sottocartella lo dice, quindi il prefisso arriva da qui.
        raw_prefix = {"bp": "band.", "ratio": "ratio."}.get(
            subfolder.rstrip('/').split('/')[-1], "")

        remapped_cols = []
        for col_name in df_export.columns:
            new_col_name = _remap_output_column_name(col_name)
            if col_name.endswith(stat_suffix_dots):
                new_col_name = _remap_stats_column_name(new_col_name, raw_prefix)
            remapped_cols.append(new_col_name)
        df_export.columns = remapped_cols

        # Strip PM metadata from final exported CSVs
        cols_to_drop = {
            c for c in df_export.columns
            if c in {'csv_counter', 'csv_timestamp'}
        }
        if cols_to_drop:
            df_export = df_export.drop(columns=list(cols_to_drop), errors='ignore')

        import numpy as np
        float_cols = df_export.select_dtypes(include=['float', 'float32', 'float64']).columns
        df_export[float_cols] = df_export[float_cols].round(3)

        for col in ['start_timestamp', 'start_timestamp_rel', 'tmin', 'tmax']:
            if col in df_export.columns:
                df_export[col] = df_export[col].map(
                    lambda x: '' if (x is None or not np.isfinite(x)) else f"{float(x):.3f}"
                )

        df_export.to_csv(full_path, index=False, float_format='%.3f')


def save_task_results(save_path, name_task,
                      t_bp, t_bp_stats,
                      t_ratio, t_ratio_stats,
                      t_vars, t_vars_s,
                      t_metrics):
    """
    Exports single-task results (bandpowers, ratios, variations) to disk.

    Args:
        save_path (str): Subject base directory.
        name_task (str): Task identifier slug.
        t_bp (list): Bandpower records.
        t_bp_stats (dict): Bandpower summary statistics.
        t_ratio (list): Cognitive ratio records.
        t_ratio_stats (dict): Ratio summary statistics.
        t_vars (list): Baseline-relative variation records.
        t_vars_s (dict): Variation summary statistics.
        t_metrics (dict): Cognitive metric outputs from StdMetrics.
    """
    # --- Bandpower ---
    for var_name, data in [
        (f"{name_task}_bp", t_bp),
        (f"{name_task}_bp_stats", t_bp_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/bp", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/bp", var_name, data, "csv")

    # --- Ratio ---
    for var_name, data in [
        (f"{name_task}_ratio", t_ratio),
        (f"{name_task}_ratio_stats", t_ratio_stats),
    ]:
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/ratio", var_name, data, "csv")

    # --- Variations ---
    for var_name, data in [
        (f"{name_task}_variations", t_vars),
        (f"{name_task}_variations_stats", t_vars_s),
    ]:
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "json")
        save_data_to_file(save_path, f"{name_task}/variations", var_name, data, "csv")


def global_winsorization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        valid_infos: list | None = None,
) -> dict:
    """
    Applica la winsorizzazione globale ai valori raw di tutte le metriche.
    I limiti (percentili) vengono calcolati su un pool globale per banda/ratio,
    coerentemente con la logica di pooling della normalizzazione.
    """
    if not getattr(cst, "WINSORIZE", False) or cst.GET_LOG_POWER or getattr(cst, "WINSOR_ON_BANDS", True):
        return all_task_metrics

    from collections import defaultdict
    pool = defaultdict(list)

    def _get_pool_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _is_baseline_name(name):
        name = re.sub(r"^\d+_", "", str(name))
        return name == "baseline" or name.startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = "baseline_closed"

    # 1. Raccolta dati nel pool globale
    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline:
                continue
            if re.sub(r"^\d+_", "", str(task_name)) not in {"baseline", chosen_baseline}:
                continue
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                if valid_infos is not None and not is_epoch_in_valid_infos(epoch, valid_infos):
                    continue
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        if _valid(bp.get(ch)):
                            pool[_get_pool_key(metric_key, "bp", band, ch)].append(bp[ch])
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        if _valid(rt.get(ch)):
                            pool[_get_pool_key(metric_key, "ratio", ratio, ch)].append(rt[ch])



    # 2. Calcolo percentili
    lq, uq = cst.WINSOR_LOWER_Q * 100, cst.WINSOR_UPPER_Q * 100
    limits = {k: np.percentile(v, [lq, uq]) for k, v in pool.items() if v}

    # 3. Applicazione clipping basato su percentili
    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        lim = limits.get(_get_pool_key(metric_key, "bp", band, ch))
                        if lim is not None and _valid(bp.get(ch)):
                            bp[ch] = float(np.clip(bp[ch], lim[0], lim[1]))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        lim = limits.get(_get_pool_key(metric_key, "ratio", ratio, ch))
                        if lim is not None and _valid(rt.get(ch)):
                            rt[ch] = float(np.clip(rt[ch], lim[0], lim[1]))



    return all_task_metrics


def smooth_raw_features(bp_list=None, ratio_list=None, valid_infos=None):
    """
    Applica lo smoothing temporale sui segmenti validi per bandpower e ratio grezzi.
    Preserva gli estremi dei confini del task tramite padding contestuale dai campioni continui adiacenti.
    """
    if not getattr(cst, "SMOOTH_DATA", True):
        return bp_list, ratio_list

    from .std_metrics import StdMetrics
    half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2

    def _smooth_series(epoch_list, extract_fn, assign_fn):
        if valid_infos:
            for info in valid_infos:
                seg_indices = [i for i, e in enumerate(epoch_list) if is_epoch_in_valid_infos(e, [info])]
                if not seg_indices:
                    continue
                i_start, i_end = seg_indices[0], seg_indices[-1]
                pad_start = max(0, i_start - half_win)
                pad_end = min(len(epoch_list), i_end + 1 + half_win)
                ctx_vals = [extract_fn(epoch_list[i]) for i in range(pad_start, pad_end)]
                if any(v is not None and not np.isnan(v) for v in ctx_vals):
                    s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                    offset = i_start - pad_start
                    for k, idx in enumerate(seg_indices):
                        val_s = s_series.iloc[offset + k]
                        assign_fn(epoch_list[idx], float(val_s) if pd.notna(val_s) else np.nan)
        else:
            vals = [extract_fn(e) for e in epoch_list]
            if any(v is not None and not np.isnan(v) for v in vals):
                s_series = StdMetrics._smooth_data(pd.Series(vals))
                for i in range(len(epoch_list)):
                    val_s = s_series.iloc[i]
                    assign_fn(epoch_list[i], float(val_s) if pd.notna(val_s) else np.nan)

    # 1. Bandpower
    if bp_list:
        chans = [ch for ch in bp_list[0]['bandpower'].keys() if ch != 'avg']
        if chans:
            bands = list(bp_list[0]['bandpower'][chans[0]].keys())
            for ch in chans:
                for band in bands:
                    _smooth_series(
                        bp_list,
                        lambda e, c=ch, b=band: e['bandpower'].get(c, {}).get(b, np.nan),
                        lambda e, v, c=ch, b=band: e['bandpower'][c].update({b: v})
                    )
            # Ricalcola cluster avg per MN8 (T7, T8)
            for epoch in bp_list:
                bp_all = epoch.get('bandpower', {})
                if 'T7' in bp_all and 'T8' in bp_all:
                    for band in bands:
                        if band in bp_all['T7'] and band in bp_all['T8']:
                            v7, v8 = bp_all['T7'][band], bp_all['T8'][band]
                            if v7 is not None and not np.isnan(v7) and v8 is not None and not np.isnan(v8):
                                bp_all.setdefault('avg', {})[band] = round((v7 + v8) / 2.0, 6)

    # 2. Ratio
    if ratio_list:
        ratios_keys = list(ratio_list[0]['ratios'].keys())
        for r in ratios_keys:
            for ch in ratio_list[0]['ratios'][r].keys():
                _smooth_series(
                    ratio_list,
                    lambda e, r_key=r, c=ch: e['ratios'].get(r_key, {}).get(c, np.nan),
                    lambda e, v, r_key=r, c=ch: e['ratios'][r_key].update({c: v})
                )

    return bp_list, ratio_list


def apply_global_processing_pipeline(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        valid_infos: list | None = None,
        skip_winsorize: bool = False,
):
    """
    Executes global processing pipeline:
    1. Winsorization
    2. Global Normalization

    Lo smoothing non e` piu` qui: le metriche arrivano gia` lisciate una volta da
    ``StdMetrics.calculate_raw_metrics`` (FULL_RECORD) o da ``smooth_raw_features``
    sulle bande grezze (TASK_RECORD). Il secondo passaggio (``global_smoothing``)
    applicava la mediana mobile due volte alle curve di FULL_RECORD ed e` stato
    rimosso il 2026-11-06 (LEGACY/removed_2026-11-06/modules/metrics/utils_removed.py).
    """

    # 1. Winsorization
    if getattr(cst, "WINSORIZE", False) and not skip_winsorize:
        all_task_metrics = global_winsorization(
            all_task_metrics=all_task_metrics,
            bands_by_metric=bands_by_metric,
            ratios_by_metric=ratios_by_metric,
            valid_infos=valid_infos,
        )

    # 2. Normalization
    all_task_metrics, global_ranges = global_normalization(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
        valid_infos=valid_infos,
    )

    return all_task_metrics, global_ranges


def global_normalization(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
        valid_infos: list | None = None,
) -> tuple[dict, dict]:
    """Unified global [0, 1] normalization for EEG metrics and Emotiv PMs."""
    from collections import defaultdict

    def _is_baseline_name(name):
        name = re.sub(r"^\d+_", "", str(name))
        return name == "baseline" or name.startswith("baseline_")

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    def _push_values(container, metric_pack):
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            for epoch in metric_data:
                if valid_infos is not None and not is_epoch_in_valid_infos(epoch, valid_infos):
                    continue
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        k = _get_range_key(metric_key, "bp", band, ch)
                        v = bp.get(ch)
                        if _valid(v): container[k].append(float(v))
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        k = _get_range_key(metric_key, "ratio", ratio, ch)
                        v = rt.get(ch)
                        if _valid(v): container[k].append(float(v))



    # 1) Pool globale
    global_vals = defaultdict(list)
    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = "baseline_closed"

    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline:
                continue
            if re.sub(r"^\d+_", "", str(task_name)) not in {"baseline", chosen_baseline}:
                continue
        _push_values(global_vals, t_metrics)

    if include_baseline and baseline_metrics:
        _push_values(global_vals, baseline_metrics)

    # # Assicuriamoci che lo 0.0 (baseline) sia incluso nel pool per mappare correttamente
    # for k in global_vals:
    #     global_vals[k].append(0.0)

    # 2) Ranges globali
    global_range = {}
    if getattr(cst, "NORM_RANGE", None) == "all":
        eeg_vals = []
        for k, vals in global_vals.items():
            if k[0] not in ("pm", "pm_scaled") and vals:
                eeg_vals.extend(vals)
        if eeg_vals:
            arr = np.asarray(eeg_vals, dtype=float)
            eeg_rng = (float(arr.min()), float(arr.max()))
        else:
            eeg_rng = None

        for k, vals in global_vals.items():
            if vals:
                if k[0] not in ("pm", "pm_scaled"):
                    if eeg_rng is not None:
                        global_range[k] = eeg_rng
                else:
                    arr = np.asarray(vals, dtype=float)
                    global_range[k] = (float(arr.min()), float(arr.max()))
    else:
        for k, vals in global_vals.items():
            if vals:
                arr = np.asarray(vals, dtype=float)
                global_range[k] = (float(arr.min()), float(arr.max()))

    # 3) Applicazione normalizzazione
    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            for epoch in metric_data:
                var = epoch.get("variations", {})

                # EEG
                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    rng_avg = global_range.get(_get_range_key(metric_key, "bp", band, "avg"))
                    for ch in [c for c in bp.keys() if not str(c).endswith('_norm')]:
                        rng = global_range.get(_get_range_key(metric_key, "bp", band, ch))
                        if rng is None:
                            rng = rng_avg
                        bp[f"{ch}_norm"] = _to01(bp.get(ch), *rng) if rng else np.nan
                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    rng_avg = global_range.get(_get_range_key(metric_key, "ratio", ratio, "avg"))
                    for ch in [c for c in rt.keys() if not str(c).endswith('_norm')]:
                        rng = global_range.get(_get_range_key(metric_key, "ratio", ratio, ch))
                        if rng is None:
                            rng = rng_avg
                        rt[f"{ch}_norm"] = _to01(rt.get(ch), *rng) if rng else np.nan



    return all_task_metrics, global_range


def normalize_baseline_reference(
        baseline_bp_stats: dict,
        baseline_ratio_stats: dict,
        baseline_pm_stats: dict,
        global_ranges: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
) -> dict:
    """
    Costruisce un riferimento baseline comune nello stesso spazio [0,1] delle metriche.
    Il campo 'baseline' contiene il valore grezzo originale (pre-variazione),
    mentre 'baseline_norm' è il valore normalizzato nel range globale [0,1].
    """
    global_range_eeg = global_ranges.get("eeg", {})  # Note: updated keys below
    if not global_range_eeg:  # fallback to the whole dict if structure is flat
        global_range_eeg = global_ranges

    bl_center_key = getattr(cst, 'BASELINE_CENTER_STAT', 'median')

    def _get_range_key(metric_key, kind, name, ch):
        if kind == "bp" and getattr(cst, "POOL_CHANNELS_BY_BAND", False):
            return ("bp", name)
        return (metric_key, kind, name, ch)

    # L'annidamento del dizionario decide i nomi delle colonne, perche`
    # json_normalize li costruisce unendo le chiavi con un punto. L'ordine e`
    # quindi quello della forma canonica: prefisso, metrica, canale, e solo
    # dopo la dimensione cognitiva.
    #
    #   out["band"]["theta"]["T7"]["load"]["baseline_norm"]
    #     -> band.theta.T7.load.baseline_norm
    #
    # La dimensione (load, att, stress) non si puo` omettere: la stessa banda
    # compare sotto piu` dimensioni con intervalli di normalizzazione diversi,
    # quindi 'band.alpha.T7' da solo sarebbe ambiguo fra load e stress.
    out = {
        "norm_type": cst.NORM_TYPE,
        "band": {},
        "ratio": {},
        "pm": {}
    }

    # 1. Bandpower
    for metric_key, bands in bands_by_metric.items():
        for band in bands:
            out["band"].setdefault(band, {})
            rng_avg = global_range_eeg.get(_get_range_key(metric_key, "bp", band, "avg"))
            all_bp_chans = list(baseline_bp_stats.keys())
            for ch in all_bp_chans:
                rng_key = _get_range_key(metric_key, "bp", band, ch)
                rng = global_range_eeg.get(rng_key)
                if rng is None:
                    rng = rng_avg

                stats = baseline_bp_stats.get(ch, {}).get(band)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["band"][band].setdefault(ch, {})[metric_key] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 2. Ratios
    for metric_key, ratios in ratios_by_metric.items():
        for ratio in ratios:
            out["ratio"].setdefault(ratio, {})
            rng_avg = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, "avg"))
            all_ratio_chans = list(baseline_ratio_stats.keys())
            for ch in all_ratio_chans:
                rng = global_range_eeg.get(_get_range_key(metric_key, "ratio", ratio, ch))
                if rng is None:
                    rng = rng_avg

                stats = baseline_ratio_stats.get(ch, {}).get(ratio)
                raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0

                baseline_norm = _to01(0.0, *rng) if rng else np.nan

                out["ratio"][ratio].setdefault(ch, {})[metric_key] = {
                    "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                    "baseline_norm": baseline_norm,
                }

    # 3. PM (Se statistiche baseline fornite)
    if baseline_pm_stats:
        for pm_name in baseline_pm_stats.keys():
            rng = global_range_eeg.get(("pm", pm_name))
            stats = baseline_pm_stats.get(pm_name)
            raw_bl = stats.get(bl_center_key, 0.0) if isinstance(stats, dict) else 0.0
            baseline_norm = _to01(0.0, *rng) if rng else np.nan
            out["pm"][pm_name] = {
                "baseline": float(raw_bl) if _valid(raw_bl) else 0.0,
                "baseline_norm": baseline_norm,
            }

    return out





def save_processed_global(save_path, name_task, t_metrics):
    """Exports processed results. For full_record includes only .raw for pm/tsc; for TASK_RECORD includes .raw, .smoothed, .scaled."""
    target_extra_fields = ('raw',) if name_task == "full_record" else ('raw', 'smoothed', 'scaled')

    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx = mcfg["idx"]
        fname = mcfg["fname"]
        folder = f"{name_task}/{idx}_{fname}"
        data = t_metrics.get(metric_key, [])
        if not data:
            continue

        filtered_data = []
        for epoch in data:
            var = epoch.get("variations", {})
            out_var = {"bp": {}, "ratio": {}}

            for band, channels in var.get("bp", {}).items():
                row = {}
                for ch, val in channels.items():
                    if not str(ch).endswith('_norm'):
                        row[ch] = val
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch, val in channels.items():
                    if not str(ch).endswith('_norm'):
                        row[ch] = val
                if row:
                    out_var["ratio"][ratio] = row

            row = {**epoch, "variations": out_var}

            # Filtro campi PM e TSC
            for extra_key in ('pm', 'tsc'):
                pack = epoch.get(extra_key)
                if isinstance(pack, dict):
                    out_pack = {}
                    for item_name, item_vals in pack.items():
                        if not isinstance(item_vals, dict):
                            continue
                        entry = {}
                        for f in target_extra_fields:
                            if f in item_vals:
                                entry[f] = item_vals[f]
                        if entry:
                            out_pack[item_name] = entry
                    if out_pack:
                        row[extra_key] = out_pack
                    else:
                        row.pop(extra_key, None)

            filtered_data.append(row)

        vname = f"{idx}_{name_task}_{fname}"
        if name_task == "full_record":
            subject_token = "full_record"
            components = os.path.normpath(save_path).split(os.sep)
            for comp in reversed(components):
                if comp.startswith("Sub"):
                    subject_token = comp.split('_')[0].lower()
                    break
            vname = f"{idx}_{subject_token}_{fname}"
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


def save_norm_global(save_path, name_task, t_metrics):
    """Exports globally normalized results (*_norm), preserving normalized values and .smoothed/.scaled for pm/tsc."""
    target_extra_fields = ('smoothed', 'scaled')

    for metric_key, mcfg in cst.METRICS_CONFIG.items():
        idx = mcfg["idx"]
        fname = mcfg["fname"]
        folder = f"{name_task}/{idx}_{fname}"
        data = t_metrics.get(metric_key, [])

        if not data:
            continue

        filtered_data = []
        for epoch in data:
            var = epoch.get("variations", {})
            out_var = {"bp": {}, "ratio": {}}

            for band, channels in var.get("bp", {}).items():
                row = {}
                for ch_key, val in channels.items():
                    if str(ch_key).endswith('_norm'):
                        ch_name = str(ch_key)[:-5]
                        row[ch_name] = val
                if row:
                    out_var["bp"][band] = row

            for ratio, channels in var.get("ratio", {}).items():
                row = {}
                for ch_key, val in channels.items():
                    if str(ch_key).endswith('_norm'):
                        ch_name = str(ch_key)[:-5]
                        row[ch_name] = val
                if row:
                    out_var["ratio"][ratio] = row

            row = {**epoch, "variations": out_var}

            # Filtro campi PM e TSC per file normalizzato
            for extra_key in ('pm', 'tsc'):
                pack = epoch.get(extra_key)
                if isinstance(pack, dict):
                    out_pack = {}
                    for item_name, item_vals in pack.items():
                        if not isinstance(item_vals, dict):
                            continue
                        entry = {}
                        for f in target_extra_fields:
                            if f in item_vals:
                                entry[f] = item_vals[f]
                        if entry:
                            out_pack[item_name] = entry
                    if out_pack:
                        row[extra_key] = out_pack
                    else:
                        row.pop(extra_key, None)

            filtered_data.append(row)

        vname = f"{idx}_{name_task}_{fname}_norm"
        if name_task == "full_record":
            subject_token = "full_record"
            components = os.path.normpath(save_path).split(os.sep)
            for comp in reversed(components):
                if comp.startswith("Sub"):
                    subject_token = comp.split('_')[0].lower()
                    break
            vname = f"{idx}_{subject_token}_{fname}_norm"
        save_data_to_file(save_path, folder, vname, filtered_data, "json")
        save_data_to_file(save_path, folder, vname, filtered_data, "csv")


def _match_task_inference_file(task_name: str, ds: str, inf_dir: str | Path) -> str | None:
    """Matches a task segment name to its corresponding neural inference CSV file."""
    if not inf_dir or not os.path.isdir(str(inf_dir)):
        return None
    candidates = list(Path(inf_dir).glob(f"*inference_results_{ds}_*.csv"))
    clean = re.sub(r"^\d+_", "", str(task_name)).lower()
    trial_m = re.search(r"(\d+)$", clean)
    trial_num = trial_m.group(1) if trial_m else None

    for c in candidates:
        c_clean = c.stem.lower()
        if "baseline" in clean and "baseline" in c_clean:
            return str(c)
        if "stroop" in clean and "stroop" in c_clean:
            return str(c)
        if "arithmetic" in clean and "arithmetic" in c_clean:
            return str(c)
        if "sart" in clean and "sart" in c_clean:
            return str(c)
        if "calibration" in clean and "calibration" in c_clean:
            if trial_num and trial_num in c_clean:
                return str(c)
            elif not trial_num:
                return str(c)
        if ("vise" in clean or "challenge" in clean) and ("vise" in c_clean or "challenge" in c_clean):
            if trial_num and trial_num in c_clean:
                return str(c)
            elif not trial_num:
                return str(c)
    clean_compact = re.sub(r"[^a-z0-9]", "", clean)
    for c in candidates:
        c_clean = re.sub(r"[^a-z0-9]", "", c.stem.lower())
        if clean_compact in c_clean:
            return str(c)
    return None


def _to01_val(v, p1, p2):
    """Normalizes scalar value to [0, 1] according to configured NORM_TYPE."""
    if not np.isfinite(v) or p1 is None or p2 is None or not np.isfinite(p1) or not np.isfinite(p2):
        return np.nan
    norm_type = getattr(cst, "NORM_TYPE", "minmax")
    if norm_type == "minmax":
        if abs(p2 - p1) < 1e-12:
            return 0.5
        return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0))
    elif norm_type == "center":
        bound = max(abs(p1), abs(p2))
        if bound < 1e-12:
            return 0.5
        return float(np.clip((float(v) + bound) / (2 * bound), 0.0, 1.0))
    elif norm_type == "exp":
        average = (p2 + p1) / 2.0
        rng_ = p2 - p1
        return float(1.0 / (1.0 + np.exp(-5.0 * (float(v) - average) / rng_))) if abs(rng_) > 1e-12 else 0.5
    else:
        return float(np.clip((float(v) - p1) / (p2 - p1), 0.0, 1.0)) if abs(p2 - p1) >= 1e-12 else 0.5


def _sync_inference_series(df_inf, df_metric, smooth_enabled, valid_infos=None):
    """Interpolates neural inference probabilities onto metric epoch timestamps and generates smoothed series."""
    if df_inf is None or df_inf.empty or df_metric is None or df_metric.empty:
        return None, None

    src_ts = pd.to_numeric(df_inf.get("timestamp"), errors="coerce").to_numpy(dtype=float) if "timestamp" in df_inf.columns else None
    src_ts_rel = pd.to_numeric(df_inf.get("timestamp_rel"), errors="coerce").to_numpy(dtype=float) if "timestamp_rel" in df_inf.columns else None
    prob_raw = pd.to_numeric(df_inf.get("PROB_CLASS_1"), errors="coerce").to_numpy(dtype=float)

    dst_ts = pd.to_numeric(df_metric.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_metric.columns else None
    dst_ts_rel = pd.to_numeric(df_metric.get("start_timestamp_rel"), errors="coerce").to_numpy(dtype=float) if "start_timestamp_rel" in df_metric.columns else None

    # Step verification: assert inference step == analysis step (no interpolation across different steps/frequencies)
    inf_time = src_ts if src_ts is not None and np.any(np.isfinite(src_ts)) else src_ts_rel
    dst_time = dst_ts if dst_ts is not None and np.any(np.isfinite(dst_ts)) else dst_ts_rel
    if inf_time is not None and dst_time is not None:
        inf_valid = inf_time[np.isfinite(inf_time)]
        dst_valid = dst_time[np.isfinite(dst_time)]
        if len(inf_valid) > 1 and len(dst_valid) > 1:
            inf_diffs = np.diff(np.sort(inf_valid))
            inf_diffs = inf_diffs[inf_diffs > 1e-4]
            dst_diffs = np.diff(np.sort(dst_valid))
            dst_diffs = dst_diffs[dst_diffs > 1e-4]
            inf_step = float(np.nanmedian(inf_diffs)) if len(inf_diffs) > 0 else np.nan
            analysis_step = float(np.nanmedian(dst_diffs)) if len(dst_diffs) > 0 else float(getattr(cst, "STEP_SEC", 0.5))
            if np.isfinite(inf_step) and np.isfinite(analysis_step):
                if abs(inf_step - analysis_step) > 0.05:
                    raise ValueError(
                        f"Mismatch step temporale: inferenza={inf_step:.3f}s, atteso={analysis_step:.3f}s. "
                        f"Rieseguire l'inferenza con STEP_SEC={analysis_step:.3f}s."
                    )

    if src_ts is not None and dst_ts is not None and np.any(np.isfinite(src_ts)) and np.any(np.isfinite(dst_ts)):
        raw_interp = _interp_on_unix_timestamps(src_ts, prob_raw, dst_ts)
    elif src_ts_rel is not None and dst_ts_rel is not None:
        raw_interp = _interp_on_unix_timestamps(src_ts_rel, prob_raw, dst_ts_rel)
    else:
        return None, None

    # Smoothing coerente
    if smooth_enabled and np.any(np.isfinite(raw_interp)):
        half_win = getattr(cst, "FILTER_WINLEN_EPOCH", 10) // 2
        if valid_infos and "start_timestamp" in df_metric.columns:
            raw_series_smoothed = pd.Series(raw_interp).copy()
            for info in valid_infos:
                tmin_i, tmax_i = info.get("tmin"), info.get("tmax")
                if tmin_i is not None and tmax_i is not None:
                    seg_indices = [
                        i for i, ts_val in enumerate(dst_ts)
                        if np.isfinite(ts_val) and (tmin_i - 1e-5 <= ts_val <= tmax_i + 1e-5)
                    ]
                    if not seg_indices:
                        continue
                    i_start = seg_indices[0]
                    i_end = seg_indices[-1]
                    pad_start = max(0, i_start - half_win)
                    pad_end = min(len(raw_interp), i_end + 1 + half_win)
                    ctx_vals = raw_interp[pad_start:pad_end]
                    if any(np.isfinite(ctx_vals)):
                        s_series = StdMetrics._smooth_data(pd.Series(ctx_vals))
                        offset = i_start - pad_start
                        for k, idx in enumerate(seg_indices):
                            val_s = s_series.iloc[offset + k]
                            raw_series_smoothed.iloc[idx] = float(val_s) if pd.notna(val_s) else np.nan
            smoothed_interp = raw_series_smoothed.to_numpy(dtype=float)
        else:
            smoothed_interp = StdMetrics._smooth_data(pd.Series(raw_interp)).to_numpy(dtype=float)
    else:
        smoothed_interp = raw_interp.copy()

    return raw_interp, smoothed_interp


def _update_target_metric_files(metric_folder: Path, ds_key: str, raw, smoothed, scaled, is_full_record: bool):
    """Appends standardized inference metric fields (.raw, .smoothed, .scaled) to CSV and JSON files inside metric folder."""
    if not metric_folder.is_dir():
        return

    # Rimozione tassativa delle vecchie colonne legacy/obsolete
    alias_cols = [
        f"pm.{ds_key}.raw_var", f"{ds_key}.raw_var",
        f"pm.{ds_key}.scaled", f"{ds_key}.scaled",
        f"pm.{ds_key}.raw_norm", f"{ds_key}.raw_norm",
        f"tsc.{ds_key}.raw_var", f"tsc.{ds_key}.raw_norm",
    ]
    if is_full_record:
        non_norm_drops = alias_cols + [f"tsc.{ds_key}.smoothed", f"tsc.{ds_key}.scaled"]
    else:
        non_norm_drops = alias_cols

    # 1. Raw / Non-norm CSV & JSON
    raw_csvs = [f for f in metric_folder.glob("*.csv") if not f.name.endswith("_norm.csv")]
    raw_jsons = [f for f in metric_folder.glob("*.json") if not f.name.endswith("_norm.json")]

    for r_csv in raw_csvs:
        try:
            df = pd.read_csv(r_csv)
            df = df.drop(columns=[c for c in non_norm_drops if c in df.columns], errors="ignore")
            if raw is not None and len(df) == len(raw):
                df[f"tsc.{ds_key}.raw"] = raw
            if not is_full_record:
                if smoothed is not None and len(df) == len(smoothed):
                    df[f"tsc.{ds_key}.smoothed"] = smoothed
                if scaled is not None and len(df) == len(scaled):
                    df[f"tsc.{ds_key}.scaled"] = scaled
            float_cols = df.select_dtypes(include=['float', 'float32', 'float64']).columns
            df[float_cols] = df[float_cols].round(3)
            df.to_csv(r_csv, index=False, float_format='%.3f')
        except Exception as e:
            print(f"Error updating raw csv {r_csv}: {e}")

    for r_json in raw_jsons:
        try:
            with open(r_json, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                for idx, epoch in enumerate(data):
                    epoch_tsc = epoch.setdefault("tsc", {})
                    epoch_tsc.pop("raw_var", None)
                    epoch_tsc.pop("raw_norm", None)
                    val_r = float(raw[idx]) if (raw is not None and idx < len(raw) and np.isfinite(raw[idx])) else np.nan
                    epoch_tsc[ds_key] = {"raw": val_r}
                    if not is_full_record:
                        val_sm = float(smoothed[idx]) if (smoothed is not None and idx < len(smoothed) and np.isfinite(smoothed[idx])) else np.nan
                        val_sc = float(scaled[idx]) if (scaled is not None and idx < len(scaled) and np.isfinite(scaled[idx])) else np.nan
                        epoch_tsc[ds_key]["smoothed"] = val_sm
                        epoch_tsc[ds_key]["scaled"] = val_sc
                with open(r_json, "w") as f:
                    json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error updating raw json {r_json}: {e}")

    # 2. Norm CSV & JSON (solo in FULL_RECORD)
    norm_csvs = [f for f in metric_folder.glob("*_norm.csv")]
    norm_jsons = [f for f in metric_folder.glob("*_norm.json")]

    for n_csv in norm_csvs:
        try:
            df_norm = pd.read_csv(n_csv)
            df_norm = df_norm.drop(columns=[c for c in alias_cols if c in df_norm.columns], errors="ignore")
            if smoothed is not None and len(df_norm) == len(smoothed):
                df_norm[f"tsc.{ds_key}.smoothed"] = smoothed
            if scaled is not None and len(df_norm) == len(scaled):
                df_norm[f"tsc.{ds_key}.scaled"] = scaled
            float_cols = df_norm.select_dtypes(include=['float', 'float32', 'float64']).columns
            df_norm[float_cols] = df_norm[float_cols].round(3)
            df_norm.to_csv(n_csv, index=False, float_format='%.3f')
        except Exception as e:
            print(f"Error updating norm csv {n_csv}: {e}")

    for n_json in norm_jsons:
        try:
            with open(n_json, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                for idx, epoch in enumerate(data):
                    epoch_tsc = epoch.setdefault("tsc", {})
                    epoch_tsc.pop("raw_var", None)
                    epoch_tsc.pop("raw_norm", None)
                    val_sm = float(smoothed[idx]) if (smoothed is not None and idx < len(smoothed) and np.isfinite(smoothed[idx])) else np.nan
                    val_sc = float(scaled[idx]) if (scaled is not None and idx < len(scaled) and np.isfinite(scaled[idx])) else np.nan
                    epoch_tsc[ds_key] = {"smoothed": val_sm, "scaled": val_sc}
                with open(n_json, "w") as f:
                    json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error updating norm json {n_json}: {e}")


def attach_inferences_to_results(record_results_dir: str | Path):
    """Synchronizes STEW into cognitive load and MSD into stress files with standardized .raw, .smoothed, .scaled."""
    rec_dir = Path(record_results_dir)
    if not rec_dir.is_dir():
        return False

    smooth_enabled = getattr(cst, "SMOOTH_DATA", True)

    # Identificazione intervalli validi da TASK_RECORD per pooling normalizzazione
    task_rec_dir = rec_dir / "TASK_RECORD"
    task_res_dir = task_rec_dir / "ANALYSIS_RES"
    valid_task_ranges = []
    if task_res_dir.is_dir():
        for td in sorted(task_res_dir.iterdir()):
            if td.is_dir() and "baseline" not in td.name.lower():
                any_csv = next(td.glob("*/*.csv"), None)
                if any_csv:
                    try:
                        df_t = pd.read_csv(any_csv)
                        if "start_timestamp" in df_t.columns:
                            ts = pd.to_numeric(df_t["start_timestamp"], errors="coerce").dropna()
                            if len(ts) > 0:
                                valid_task_ranges.append((float(ts.min()), float(ts.max()) + getattr(cst, "EPOCH_SEC", 4.0)))
                    except Exception as e:
                        warning(f"lettura del CSV delle metriche per il timestamp di riferimento non riuscita: {e}")

    def _is_ts_in_valid_tasks(ts):
        if not valid_task_ranges or not np.isfinite(ts):
            return True
        return any(t0 - 1e-4 <= ts <= t1 + 1e-4 for t0, t1 in valid_task_ranges)

    # A) FULL_RECORD
    full_dirs = sorted([d for d in rec_dir.iterdir() if d.is_dir() and d.name.startswith("FULL_RECORD")])
    for f_dir in full_dirs:
        inf_dir = f_dir / "INFERENCE"
        if not inf_dir.is_dir():
            continue
        stew_f = next(inf_dir.glob("*inference_results_stew_*.csv"), None)
        msd_f = next(inf_dir.glob("*inference_results_msd_*.csv"), None)
        df_stew = pd.read_csv(stew_f) if stew_f and os.path.isfile(stew_f) else None
        df_msd = pd.read_csv(msd_f) if msd_f and os.path.isfile(msd_f) else None

        # 1_cognitive_load (stew)
        cl_dir = f_dir / "1_cognitive_load"
        if cl_dir.is_dir() and df_stew is not None:
            raw_csv = next((f for f in cl_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
            if raw_csv:
                df_cl = pd.read_csv(raw_csv)
                raw_interp, smoothed_interp = _sync_inference_series(df_stew, df_cl, smooth_enabled)
                if raw_interp is not None and smoothed_interp is not None:
                    # Calcolo min/max solo sul pool di epoch validi
                    ts_arr = pd.to_numeric(df_cl.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_cl.columns else np.array([])
                    if len(ts_arr) == len(smoothed_interp) and valid_task_ranges:
                        mask_valid = np.array([_is_ts_in_valid_tasks(t) for t in ts_arr], dtype=bool)
                        pool_vals = smoothed_interp[mask_valid]
                    else:
                        pool_vals = smoothed_interp
                    pool_finite = pool_vals[np.isfinite(pool_vals)]
                    rng_scl = (float(np.min(pool_finite)), float(np.max(pool_finite))) if len(pool_finite) > 0 else (0.0, 1.0)
                    scaled = np.array([_to01_val(x, *rng_scl) for x in smoothed_interp], dtype=float)
                    _update_target_metric_files(cl_dir, "stew", raw_interp, smoothed_interp, scaled, is_full_record=True)

        # 3_stress (msd)
        str_dir = f_dir / "3_stress"
        if str_dir.is_dir() and df_msd is not None:
            raw_csv = next((f for f in str_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
            if raw_csv:
                df_str = pd.read_csv(raw_csv)
                raw_interp, smoothed_interp = _sync_inference_series(df_msd, df_str, smooth_enabled)
                if raw_interp is not None and smoothed_interp is not None:
                    ts_arr = pd.to_numeric(df_str.get("start_timestamp"), errors="coerce").to_numpy(dtype=float) if "start_timestamp" in df_str.columns else np.array([])
                    if len(ts_arr) == len(smoothed_interp) and valid_task_ranges:
                        mask_valid = np.array([_is_ts_in_valid_tasks(t) for t in ts_arr], dtype=bool)
                        pool_vals = smoothed_interp[mask_valid]
                    else:
                        pool_vals = smoothed_interp
                    pool_finite = pool_vals[np.isfinite(pool_vals)]
                    rng_scl = (float(np.min(pool_finite)), float(np.max(pool_finite))) if len(pool_finite) > 0 else (0.0, 1.0)
                    scaled = np.array([_to01_val(x, *rng_scl) for x in smoothed_interp], dtype=float)
                    _update_target_metric_files(str_dir, "msd", raw_interp, smoothed_interp, scaled, is_full_record=True)

    # B) TASK_RECORD
    task_inf_dir = task_rec_dir / "INFERENCE"
    if task_res_dir.is_dir() and task_inf_dir.is_dir():
        task_dirs = sorted([d for d in task_res_dir.iterdir() if d.is_dir()])
        task_data_cache = {}

        stew_pool_scl = []
        msd_pool_scl = []

        include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))

        for t_dir in task_dirs:
            t_name = t_dir.name
            is_bl = "baseline" in t_name.lower()
            stew_f = _match_task_inference_file(t_name, "stew", task_inf_dir)
            msd_f = _match_task_inference_file(t_name, "msd", task_inf_dir)

            df_stew = pd.read_csv(stew_f) if stew_f and os.path.isfile(stew_f) else None
            df_msd = pd.read_csv(msd_f) if msd_f and os.path.isfile(msd_f) else None

            # Stew sync
            stew_res = (None, None)
            cl_dir = t_dir / "1_cognitive_load"
            if cl_dir.is_dir() and df_stew is not None:
                raw_csv = next((f for f in cl_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
                if raw_csv:
                    df_cl = pd.read_csv(raw_csv)
                    raw_interp, smoothed_interp = _sync_inference_series(df_stew, df_cl, smooth_enabled)
                    stew_res = (raw_interp, smoothed_interp)
                    if (not is_bl or include_baseline) and smoothed_interp is not None:
                        stew_pool_scl.extend(smoothed_interp[np.isfinite(smoothed_interp)])

            # MSD sync
            msd_res = (None, None)
            str_dir = t_dir / "3_stress"
            if str_dir.is_dir() and df_msd is not None:
                raw_csv = next((f for f in str_dir.glob("*.csv") if not f.name.endswith("_norm.csv")), None)
                if raw_csv:
                    df_str = pd.read_csv(raw_csv)
                    raw_interp, smoothed_interp = _sync_inference_series(df_msd, df_str, smooth_enabled)
                    msd_res = (raw_interp, smoothed_interp)
                    if (not is_bl or include_baseline) and smoothed_interp is not None:
                        msd_pool_scl.extend(smoothed_interp[np.isfinite(smoothed_interp)])

            task_data_cache[t_name] = {"stew": stew_res, "msd": msd_res}

        # Derivazione min/max dal pool dei soli task validi
        stew_rng_scl = (float(np.min(stew_pool_scl)), float(np.max(stew_pool_scl))) if len(stew_pool_scl) > 0 else (0.0, 1.0)
        msd_rng_scl = (float(np.min(msd_pool_scl)), float(np.max(msd_pool_scl))) if len(msd_pool_scl) > 0 else (0.0, 1.0)

        for t_dir in task_dirs:
            t_name = t_dir.name
            cached = task_data_cache.get(t_name, {})

            # Stew update
            stew_raw, stew_sm = cached.get("stew", (None, None))
            if stew_raw is not None and stew_sm is not None:
                scaled = np.array([_to01_val(x, *stew_rng_scl) for x in stew_sm], dtype=float)
                _update_target_metric_files(t_dir / "1_cognitive_load", "stew", stew_raw, stew_sm, scaled, is_full_record=False)

            # MSD update
            msd_raw, msd_sm = cached.get("msd", (None, None))
            if msd_raw is not None and msd_sm is not None:
                scaled = np.array([_to01_val(x, *msd_rng_scl) for x in msd_sm], dtype=float)
                _update_target_metric_files(t_dir / "3_stress", "msd", msd_raw, msd_sm, scaled, is_full_record=False)

    return True
