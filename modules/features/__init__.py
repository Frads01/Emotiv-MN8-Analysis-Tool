"""
modules.features
================
Estrazione delle feature EEG da epoche MNE.

Contiene tre classi di calcolo e le funzioni di alto livello che le
combinano:

- :class:`Bandpower` - potenze di banda per canale (theta, alpha, betaL, betaH).
- :class:`Indexes` - indici cognitivi derivati dalle bande (tli, btr, ei, bar).
- :class:`Variations` - variazione di una metrica rispetto alla baseline, in
  percentuale, in decibel oppure in deviazioni standard.

Le funzioni di ``utils`` sono il punto di ingresso usato da ``MAIN.py``:
``calculate_task_data`` per l'intero blocco, ``calculate_bp_only`` e
``calculate_ratios_and_stats`` per i due passi separati,
``global_winsorize_bands`` per il taglio dei valori estremi e
``calculate_task_variations_from_baseline`` per le variazioni.

Questo file espone soltanto l'interfaccia pubblica del package. Non importa
librerie per conto dei sottomoduli: ciascuno dichiara le proprie dipendenze.
"""

from .bandpowers import Bandpower
from .indexes import Indexes
from .variations import Variations
from .utils import (
    STAT_KEYS,
    calculate_bp_only,
    calculate_ratios_and_stats,
    calculate_task_data,
    calculate_task_variations_from_baseline,
    global_winsorize_bands,
    is_epoch_in_valid_infos,
)

__all__ = [
    "Bandpower",
    "Indexes",
    "Variations",
    "STAT_KEYS",
    "calculate_bp_only",
    "calculate_ratios_and_stats",
    "calculate_task_data",
    "calculate_task_variations_from_baseline",
    "global_winsorize_bands",
    "is_epoch_in_valid_infos",
]
