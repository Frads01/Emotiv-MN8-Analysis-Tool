"""
modules.plotter.results_paths
=============================
Funzioni di supporto condivise fra i tre plotter.

Prima queste sette funzioni erano scritte due volte ciascuna: una copia in
``ComparisonPlotter`` o in ``DataLoader`` e una in ``MetricPlotter``. I corpi
erano identici, a parte lo stile delle virgolette. Tenerne una sola copia evita
che le due versioni divergano senza che nessuno se ne accorga.

Tutte le funzioni di questo modulo sono pure: il risultato dipende solo dagli
argomenti, non leggono file e non hanno stato interno.

Cosa NON sta qui, e perche`
---------------------------
``_normalize_task_name`` esiste in due versioni diverse, una in
``ComparisonPlotter`` e una in ``DataLoader``, e **non sono state unificate**.
Non sono equivalenti: su 24 nomi di task provati danno un risultato diverso in
7 casi. Le differenze sono quattro.

1. La versione di ``ComparisonPlotter`` riconosce ``calibration`` e
   ``calibrazione`` da soli; quella di ``DataLoader`` pretende che nel nome
   compaia anche ``nextmind``.
2. ``ComparisonPlotter`` riconosce ``vise`` da solo; ``DataLoader`` pretende
   anche ``nextmind`` oppure ``challenge``.
3. ``ComparisonPlotter`` ha tre regole in piu`, per ``stroop``, ``sart`` e
   ``arith``; ``DataLoader`` non le ha.
4. Sui caratteri non ASCII si comportano in modo diverso, perche` una usa
   ``str.isalnum()`` e l'altra ``re.sub(r"[^a-z0-9]+")``. La prima conserva le
   lettere accentate, la seconda le sostituisce con un underscore.

Unificarle cambierebbe quali file vengono cercati per quali task, cioe`
cambierebbe i risultati dell'analisi. Prima serve decidere quale delle due
regole e` quella corretta. Per questo :func:`task_result_candidates` riceve il
nome **gia` normalizzato** come secondo argomento: ogni classe applica la
propria regola e passa il risultato.
"""

import os

import numpy as np
import pandas as pd

__all__ = [
    "confidence_color",
    "get_metric_components",
    "numeric_time",
    "resolve_results_session_dir",
    "result_kind",
    "task_result_candidates",
    "time_formatter",
]


def resolve_results_session_dir(records_session_dir):
    """Converte il percorso di una sessione da ``RECORDS/`` a ``RESULTS/``.

    Sostituisce il primo segmento di percorso che si chiama ``records``, con
    qualunque combinazione di maiuscole e minuscole, con ``RESULTS``. Conserva
    la lettera di unita` su Windows e la radice su Linux.

    Args:
        records_session_dir: percorso della cartella di registrazione. Se e`
            vuoto o ``None`` viene restituito tale e quale.

    Returns:
        Il percorso corrispondente sotto ``RESULTS``, oppure il percorso di
        partenza se non contiene nessun segmento ``records``.

    Esempi::

        resolve_results_session_dir("RECORDS/Sub123")   # "RESULTS/Sub123"
        resolve_results_session_dir("x/RECORDS/y")      # "x/RESULTS/y"
        resolve_results_session_dir("niente/qui")       # "niente/qui"

    Viene sostituita solo la prima occorrenza: ``RECORDS/RECORDS/Sub1`` diventa
    ``RESULTS/RECORDS/Sub1``.
    """
    if not records_session_dir:
        return records_session_dir

    norm_path = os.path.normpath(records_session_dir)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]

    for i, part in enumerate(parts):
        if part.lower() == 'records':
            parts[i] = 'RESULTS'
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
            return f"{drive}{mapped_tail}" if drive else mapped_tail

    return records_session_dir


def task_result_candidates(task_name, task_norm):
    """Elenca i nomi di file in cui possono stare i risultati di un task.

    Args:
        task_name: nome del task come compare nella cartella, per esempio
            ``5_nextmind_vise_1``.
        task_norm: lo stesso nome dopo la normalizzazione. Viene passato
            dall'esterno perche` le due classi chiamanti normalizzano in modo
            diverso: la ragione e` spiegata nella docstring del modulo.

    Returns:
        list[str]: i nomi di file da provare, nell'ordine, senza ripetizioni.
    """
    candidates = [f'{task_name}_results.csv', f'{task_norm}_results.csv']
    if task_norm == 'nextmind_calibration':
        candidates.append('nextmind_calibration_results.csv')
    if task_norm in {'vise_challenge', 'nextmind'}:
        candidates.append('nextmind_results.csv')
    return list(dict.fromkeys(candidates))


def get_metric_components(metric_str):
    """Scompone il nome di una metrica in base, canale e canali secondari.

    Args:
        metric_str: nome della metrica, per esempio ``ratio.tli.avg``.

    Returns:
        tuple: la terna ``(base, canale, canali_secondari)``.

            Con almeno tre campi separati da punto, l'ultimo e` il canale e il
            resto e` la base, quindi ``ratio.tli.avg`` da`
            ``("ratio.tli", "avg", ["T7", "T8"])``. Con meno di tre campi il
            canale vale ``"avg"`` e la base e` il nome intero, quindi
            ``tli.avg`` da` ``("tli.avg", "avg", ["T7", "T8"])``.

    I canali secondari sono sempre ``["T7", "T8"]``, cioe` i due elettrodi
    dell'headset MN8.
    """
    metric_str = str(metric_str).strip()
    parts = metric_str.split('.')
    if len(parts) >= 3:
        primary = parts[-1]
        base_metric = ".".join(parts[:-1])
    else:
        primary = "avg"
        base_metric = metric_str

    secondaries = ["T7", "T8"]

    return base_metric, primary, secondaries


def result_kind(df):
    """Capisce di che tipo e` un file di risultati guardando le sue colonne.

    Args:
        df: il DataFrame letto dal file dei risultati.

    Returns:
        str: ``"nextmind_calibration"`` se ci sono le colonne della
        calibrazione BCI, ``"nextmind"`` se c'e` quella di completamento del
        montaggio, altrimenti ``"standard"``, cioe` un test cognitivo.

    Il confronto ignora maiuscole e minuscole. La calibrazione ha la precedenza:
    un file che avesse entrambe le colonne viene classificato come calibrazione.
    """
    columns = {str(col).lower() for col in df.columns}
    if {'maxconfidencetime', 'maxconfidence'} & columns:
        return 'nextmind_calibration'
    if 'completionstatus' in columns:
        return 'nextmind'
    return 'standard'


def numeric_time(row, column, fallback=None):
    """Legge un tempo da una riga, con una colonna di ripiego.

    Args:
        row: la riga, un dizionario oppure una Series di pandas.
        column: nome della colonna da leggere.
        fallback: colonna da usare se la prima non contiene un numero finito.

    Returns:
        float: il valore della prima colonna se e` un numero finito; altrimenti
        quello della colonna di ripiego; altrimenti ``NaN``.

    I valori che non si possono convertire diventano ``NaN`` invece di
    sollevare un errore.
    """
    value = pd.to_numeric(row.get(column), errors='coerce')
    if np.isfinite(value):
        return float(value)
    if fallback is None:
        return np.nan
    return pd.to_numeric(row.get(fallback), errors='coerce')


def confidence_color(value):
    """Traduce una confidenza fra 0 e 1 in un colore dal rosso al verde.

    Args:
        value: la confidenza. I valori fuori dall'intervallo [0, 1] vengono
            riportati entro i bordi; quelli non numerici valgono 0.

    Returns:
        tuple: la terna RGB, con le tre componenti fra 0 e 1. Confidenza 0 da`
        rosso pieno ``(1, 0, 0)``, confidenza 1 da` verde ``(0, 0.7, 0)``, e i
        valori intermedi stanno sul segmento fra i due.
    """
    confidence = pd.to_numeric(value, errors='coerce')
    if not np.isfinite(confidence):
        confidence = 0.0
    confidence = float(np.clip(confidence, 0.0, 1.0))
    red = np.asarray((1.0, 0.0, 0.0))
    green = np.asarray((0.0, 0.7, 0.0))
    return tuple(red + (green - red) * confidence)


def time_formatter(val, pos=None):
    """Formatta un numero di secondi come ``mm:ss``, per le etichette dell'asse.

    Args:
        val: i secondi. I valori negativi prendono il segno meno davanti.
        pos: posizione del tick. Matplotlib la passa ai formattatori ma qui non
            serve: esiste solo perche` la firma sia compatibile con
            ``ticker.FuncFormatter``.

    Returns:
        str: per esempio ``"02:35"`` oppure ``"-00:40"``.
    """
    sign = "-" if val < 0 else ""
    v = abs(val)
    mins = int(v // 60)
    secs = int(v % 60)
    return f"{sign}{mins:02d}:{secs:02d}"
