"""
modules.analysis_cli
====================
Richieste all'utente condivise dagli script di analisi.

``ANALYSIS_MULTI.py`` e ``ANALYSIS_SINGLE.py`` avevano la stessa funzione
``_ask_checkpoint_dir`` scritta due volte, identica. Entrambe dipendevano da un
``DEFAULT_CHECKPOINT_DIR`` definito a livello di modulo con lo stesso valore,
``<cartella corrente>/network/weights``.

Qui la cartella di partenza si passa come argomento, cosi` la funzione non
dipende da una costante globale e si puo` riusare con altri percorsi.
"""

import glob
import os
import tkinter as tk
from tkinter import filedialog

__all__ = ["ask_checkpoint_folder", "find_first_pm_file"]


def find_first_pm_file(record_dir):
    """Locate first .pm.bp*.csv file in the target recording directory.

    Era duplicata identica in ANALYSIS_SINGLE.py e ANALYSIS_MULTI.py.
    """
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp*.csv")))
    return matches[0] if matches else None


def ask_checkpoint_folder(default_folder=None, title=None):
    """Apre una finestra di scelta cartella per i pesi dei modelli.

    La finestra viene portata in primo piano e distrutta subito dopo la scelta,
    così non resta una finestra Tk vuota in giro.

    Args:
        cartella_predefinita: cartella da cui partire. Se non esiste, o se non
            viene passata, si parte dalla cartella di lavoro corrente.
        titolo: titolo della finestra. Se non viene passato si usa quello
            predefinito in italiano.

    Returns:
        str | None: il percorso scelto, oppure ``None`` se l'utente annulla.
    """
    if default_folder and os.path.isdir(default_folder):
        initial_folder = default_folder
    else:
        initial_folder = os.getcwd()

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title=title or "Seleziona la cartella con i pesi/checkpoint",
        initialdir=initial_folder,
    )
    root.destroy()
    return selected or None
