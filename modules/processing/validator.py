"""Debug validation helpers for comparing epoch samples with raw data."""

import numpy as np


def verify_signal_integrity(raw_edf_orig, epoch_data, epoch_idx, start_timestamp, info_seg):
    """
    Verifica se il valore nell'epoca coincide con l'EDF originale dopo rimozione DC.

    :param raw_edf_orig: Oggetto MNE Raw del file EDF originale (senza filtri pesanti)
    :param epoch_data: Array dei dati dell'epoca (già processati)
    :param epoch_idx: Indice dell'epoca da controllare
    :param start_timestamp: Timestamp di riferimento
    :param info_seg: Metadati del segmento
    """
    # 1. Calcolo offset temporale nell'EDF originale
    edf_start_time = raw_edf_orig.info['meas_date'].timestamp()
    target_rel_time = start_timestamp - edf_start_time

    # 2. Estrazione dello stesso segmento usato per la rimozione DC
    raw_check = raw_edf_orig.copy().crop(tmin=info_seg['tmin_win'], tmax=info_seg['tmax_win'])

    # 3. Applicazione rimozione DC (stessa logica di MNEProcessing.remove_dc)
    data_check = raw_check.get_data()
    data_clean = data_check - data_check.mean(axis=1, keepdims=True)

    # 4. Confronto
    # Trova il campione corrispondente nel segmento pulito
    sample_idx = raw_check.time_as_index(target_rel_time - info_seg['tmin_win'])[0]
    val_orig_clean = data_clean[:, sample_idx]
    val_epoch = epoch_data[:, 0]  # Primo campione dell'epoca (se start_timestamp è l'inizio)

    print(f"Diff: {np.abs(val_orig_clean - val_epoch).max()}")
