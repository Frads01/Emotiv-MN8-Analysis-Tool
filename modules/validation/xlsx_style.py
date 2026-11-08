"""
modules.validation.xlsx_style
=============================
Formattazione dei fogli Excel prodotti dalle opzioni di ``VALIDATION.py``.

Prima queste tre funzioni erano scritte in quattro file diversi:
``apply_border`` come funzione annidata in ``global_evaluation.py`` e in
``subject_evaluation.py``, ``autofit_forms_sheet`` in
``questionnaire_summary.py`` e in ``validation/utils.py``, e
``autofit_columns`` in ``validation/utils.py`` con una variante in
``variation_evaluation.py``.

Le due versioni di ``autofit_columns`` non erano identiche: la variante salta
la colonna D e usa una larghezza minima di 16 invece di 14. La differenza e`
ora espressa con due parametri, cosi` il comportamento di entrambi i chiamanti
resta esattamente quello di prima.
"""

from openpyxl.styles import Border
from openpyxl.utils import get_column_letter

__all__ = ["apply_border", "autofit_columns", "autofit_forms_sheet"]


def apply_border(cell, top=None, bottom=None, left=None, right=None):
    """Aggiunge dei bordi a una cella conservando quelli che ha gia`.

    ``openpyxl`` non permette di modificare un bordo esistente: assegnando
    ``cell.border`` si sostituisce tutto l'oggetto. Questa funzione rilegge i
    quattro lati attuali e sovrascrive solo quelli passati come argomento.

    Args:
        cell: la cella di openpyxl.
        top: oggetto ``Side`` per il lato superiore, oppure ``None`` per
            conservare quello che c'e` gia`.
        bottom: come ``top``, per il lato inferiore.
        left: come ``top``, per il lato sinistro.
        right: come ``top``, per il lato destro.
    """
    cur = cell.border
    cell.border = Border(
        top=top if top is not None else (cur.top if cur else None),
        bottom=bottom if bottom is not None else (cur.bottom if cur else None),
        left=left if left is not None else (cur.left if cur else None),
        right=right if right is not None else (cur.right if cur else None),
    )


def autofit_columns(ws, min_width=14, padding=3, skip=()):
    """Allarga le colonne in base al testo piu` lungo che contengono.

    I numeri in virgola mobile vengono misurati come compaiono nel foglio,
    cioe` con due decimali, non con tutte le cifre che hanno in memoria. Le
    celle che contengono piu` righe vengono misurate riga per riga: conta la
    riga piu` lunga, non la somma delle lunghezze.

    Args:
        ws: il foglio di openpyxl.
        min_width: larghezza minima, in caratteri. Nessuna colonna scende sotto
            questo valore, nemmeno se e` vuota.
        padding: caratteri di margine aggiunti alla lunghezza misurata.
        salta: lettere di colonna da lasciare come sono, per esempio ``{"D"}``.
            Serve ai fogli che hanno una colonna di note la cui larghezza e`
            stata scelta a mano e non va ricalcolata.
    """
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        if col_letter in skip:
            continue
        max_len = 0
        for cell in col:
            val = cell.value
            if val is not None:
                if isinstance(val, float):
                    val_str = f"{val:.2f}"
                else:
                    val_str = str(val)
                for line in val_str.split("\n"):
                    max_len = max(max_len, len(line))
        ws.column_dimensions[col_letter].width = max(max_len + padding, min_width)


def autofit_forms_sheet(ws):
    """Allarga le colonne di un foglio di questionari.

    Differisce da :func:`autofit_columns` in tre punti: misura ogni cella con
    ``str()`` senza trattare i numeri in virgola mobile in modo speciale, non
    spezza le celle che contengono piu` righe, e usa margine 4 con larghezza
    minima 12.

    Resta una funzione a se` perche` i fogli dei questionari contengono i testi
    lunghi delle domande, dove questi valori danno un risultato piu` leggibile.

    Args:
        ws: il foglio di openpyxl.
    """
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
