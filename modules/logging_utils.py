"""
modules.logging_utils
=====================
Messaggi di diagnostica della pipeline.

Prima ogni modulo scriveva i propri avvisi con ``print(f"[WARNING] ...")``, in
una ventina di punti, e in altri 41 non li scriveva affatto: c'era un
``except: pass`` che inghiottiva l'errore senza lasciare traccia. Due bug sono
rimasti invisibili per questo motivo.

Queste quattro funzioni sono il punto unico da cui passano i messaggi. Scrivono
su ``sys.stderr``, non su ``stdout``, cosi` non si mescolano all'output dei menu
interattivi e si possono dirottare su file con una redirezione separata.

Uso tipico::

    from ..logging_utils import warning

    try:
        df = pd.read_csv(percorso)
    except Exception as e:
        warning(f"lettura di {percorso} non riuscita: {e}")
        return None

Le funzioni non sollevano mai eccezioni: un problema nella diagnostica non deve
fermare l'analisi.

Non c'e` dipendenza da ``logging`` della libreria standard. Introdurlo
richiederebbe configurare un logger negli entry point e cambierebbe dove
finiscono i messaggi; il formato ``[LIVELLO] testo`` e` quello che il progetto
usa gia` e che compare negli output salvati.
"""

import sys

__all__ = ["debug", "error", "info", "warning"]

#: Mostra o nasconde i messaggi di :func:`debug`. I messaggi di debug servono
#: per i punti che possono scattare molte volte durante un singolo disegno,
#: dove un avviso per ogni volta riempirebbe il terminale.
SHOW_DEBUG = False


def _emit(level, message):
    try:
        print(f"[{level}] {message}", file=sys.stderr, flush=True)
    except Exception:
        # La diagnostica non deve mai interrompere l'analisi: se perfino la
        # scrittura del messaggio fallisce, si tira avanti in silenzio.
        pass


def warning(message):
    """Segnala un problema che non interrompe l'elaborazione.

    Da usare quando un dato manca, un file non si legge o un calcolo
    opzionale non riesce, e l'analisi puo` continuare senza quel pezzo.

    Args:
        message: descrizione di cosa non e` riuscito. Conviene indicare il
            contesto e, se c'e` un'eccezione, includerla: ``f"...: {e}"``.
    """
    _emit("WARNING", message)


def error(message):
    """Segnala un problema che impedisce di produrre il risultato richiesto.

    Non solleva eccezioni: chi chiama decide se fermarsi o proseguire.
    """
    _emit("ERROR", message)


def info(message):
    """Informazione sull'avanzamento, non un problema."""
    _emit("INFO", message)


def debug(message):
    """Dettaglio utile solo durante la diagnosi, silenzioso per default.

    Attivabile con ``SHOW_DEBUG = True`` oppure con la variabile d'ambiente
    ``PAT_DEBUG=1``. Serve per i punti che possono scattare a ogni ridisegno
    di un grafico, dove un avviso per ogni volta sarebbe rumore.
    """
    if SHOW_DEBUG:
        _emit("DEBUG", message)


def _debug_from_environment():
    import os
    return os.environ.get("PAT_DEBUG", "").strip() not in ("", "0", "false", "False")


if _debug_from_environment():
    SHOW_DEBUG = True
