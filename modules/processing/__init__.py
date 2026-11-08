"""
modules.processing
==================
Lettura delle registrazioni e condizionamento del segnale, a monte di tutto il
resto.

- :class:`DataManager` - trova le cartelle di una registrazione, legge i
  marker e i file Emotiv, e risolve le **sessioni divise**: due soggetti hanno
  la registrazione su due cartelle, mappate in ``RECORDS/notes.csv``. Per
  questo le cartelle di ``RECORDS/`` non vanno mai lette una per una: va
  sempre usata ``DataManager.get_subject_recording_folders()``, altrimenti un
  soggetto risulta senza dati e un altro con metà.
- :class:`MNEProcessing` - filtri notch e passabanda, rimozione della
  componente continua, suddivisione in epoche sovrapposte.
- ``verify_signal_integrity`` - controllo di integrita` del segnale.

Questo file espone soltanto l'interfaccia pubblica del package. Non importa
librerie per conto dei sottomoduli: ciascuno dichiara le proprie dipendenze.
"""

from .data_loader import DataManager
from .mne_processing import MNEProcessing
from .validator import verify_signal_integrity

__all__ = [
    "DataManager",
    "MNEProcessing",
    "verify_signal_integrity",
]
