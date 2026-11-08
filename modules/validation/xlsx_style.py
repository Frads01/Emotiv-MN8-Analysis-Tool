"""
modules.validation.xlsx_style
=============================
Formatting of the Excel sheets produced by the options of ``VALIDATION.py``.

These helpers are shared by ``global_evaluation.py``,
``subject_evaluation.py``, ``questionnaire_summary.py``,
``variation_evaluation.py`` and ``validation/utils.py``. The two callers of
``autofit_columns`` differ (one skips column D and uses a minimum width of 16
instead of 14); the difference is expressed through two parameters.
"""

from openpyxl.styles import Border
from openpyxl.utils import get_column_letter

__all__ = ["apply_border", "autofit_columns", "autofit_forms_sheet"]


def apply_border(cell, top=None, bottom=None, left=None, right=None):
    """Add borders to a cell while keeping the ones it already has.

    ``openpyxl`` does not allow changing an existing border: assigning
    ``cell.border`` replaces the whole object. This function reads the four
    current sides and overwrites only the ones passed as arguments.

    Args:
        cell: the openpyxl cell.
        top: ``Side`` object for the top side, or ``None`` to keep the
            existing one.
        bottom: as ``top``, for the bottom side.
        left: as ``top``, for the left side.
        right: as ``top``, for the right side.
    """
    cur = cell.border
    cell.border = Border(
        top=top if top is not None else (cur.top if cur else None),
        bottom=bottom if bottom is not None else (cur.bottom if cur else None),
        left=left if left is not None else (cur.left if cur else None),
        right=right if right is not None else (cur.right if cur else None),
    )


def autofit_columns(ws, min_width=14, padding=3, skip=()):
    """Widen the columns to fit the longest text they contain.

    Floats are measured as they appear in the sheet, i.e. with two decimals,
    not with all the digits they have in memory. Multi-line cells are
    measured line by line: the longest line counts, not the sum.

    Args:
        ws: the openpyxl worksheet.
        min_width: minimum width, in characters. No column goes below this
            value, not even an empty one.
        padding: margin characters added to the measured length.
        skip: column letters to leave untouched, for example ``{"D"}``. Used
            by sheets with a notes column whose width was chosen by hand.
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
    """Widen the columns of a questionnaire sheet.

    Differs from :func:`autofit_columns` in three ways: it measures each cell
    with ``str()`` without special handling of floats, it does not split
    multi-line cells, and it uses a margin of 4 with a minimum width of 12.

    It stays a separate function because the questionnaire sheets contain the
    long question texts, where these values give a more readable result.

    Args:
        ws: the openpyxl worksheet.
    """
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
