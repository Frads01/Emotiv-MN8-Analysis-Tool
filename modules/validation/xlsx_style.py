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

from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .. import CONSTANTS as cst

__all__ = [
    "GROUP_SIDE", "apply_border", "autofit_columns", "autofit_forms_sheet",
    "paint_title_band", "variation_definition", "write_readme_sheet",
]

#: Black medium line that separates two groups of columns or of rows (two
#: tasks, two sessions, two subjects) in the summary workbooks.
GROUP_SIDE = Side(style="medium", color="000000")

_BAND_FILL = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
_BAND_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_README_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1F497D")
_README_ITEM_FONT = Font(name="Calibri", size=11, bold=True)
_README_TEXT_FONT = Font(name="Calibri", size=11)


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


def paint_title_band(ws, row, first_col, last_col):
    """Turn a title row into a dark band as wide as the table below it.

    The band marks where the table of a task, of an action or of a group of
    sessions starts. Only the style changes: the title stays in the first
    cell and the other cells stay empty, so the readers that recognise a
    title as "a row with nothing after the first cell" still work.

    Args:
        ws: the openpyxl worksheet.
        row: the row of the title.
        first_col: first column of the band (1-based).
        last_col: last column of the band (1-based).
    """
    for col in range(first_col, last_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = _BAND_FILL
        cell.font = _BAND_FONT


def variation_definition():
    """Plain-language definition of the CL / CS / AT values of the workbooks.

    Built from the constants in use, so the text follows the settings: window
    length and step, baseline condition and statistic, and which of the three
    formulas of ``Variations.calculate_variation`` is active.

    Returns:
        str: the definition, ready for a ``readme`` sheet.
    """
    epoch = getattr(cst, "EPOCH_SEC", 4.0)
    step = getattr(cst, "STEP_SEC", 0.25)
    center = getattr(cst, "BASELINE_CENTER_STAT", "median")
    eyes = getattr(cst, "BASELINE_TYPE", "closed")
    if getattr(cst, "USE_STD_FOR_VARIATION", False):
        formula = (f"(window value - baseline {center}) / baseline spread, "
                   f"a z-score and not a percentage")
        examples = "0 = same as at rest, +1 = one baseline spread above rest"
    elif getattr(cst, "USE_LOG_FOR_VARIATION", False):
        formula = f"10 * log10(window value / baseline {center}), in decibels"
        examples = "0 = same as at rest, +3 = about twice the rest value"
    else:
        formula = f"window value / baseline {center} * 100 - 100, a percentage change"
        examples = ("0 = same as at rest, +50 = 50% above rest, "
                    "-30 = 30% below rest")
    return (
        f"The EEG is cut into windows of {epoch:g} s that advance by {step:g} s. "
        f"For every window the biomarker is compared with the resting baseline "
        f"(eyes {eyes}): {formula}. The number in the tables is the MEAN of "
        f"these values over all the windows of the task. It is a LEVEL, not a "
        f"slope: {examples}. It does not say whether the biomarker rises or "
        f"falls during the task."
    )


def write_readme_sheet(wb, title, sections, name="readme"):
    """Add an explanatory sheet as the last sheet of a workbook.

    It goes after the data sheets, so the workbook opens on the data. Call it
    once every other sheet has been created.

    Layout: the title, then one dark band per section followed by its
    ``item | explanation`` rows. The explanations wrap inside a wide column.

    Args:
        wb: the openpyxl workbook.
        title: first line of the sheet, what the file is.
        sections: list of ``(heading, [(item, explanation), ...])``.
        name: name of the sheet.

    Returns:
        the worksheet.
    """
    ws = wb.create_sheet(name)
    ws.cell(row=1, column=1, value=title).font = _README_TITLE_FONT
    row = 3
    for heading, items in sections:
        ws.cell(row=row, column=1, value=heading)
        paint_title_band(ws, row, 1, 2)
        row += 1
        for item, text in items:
            c_item = ws.cell(row=row, column=1, value=item)
            c_item.font = _README_ITEM_FONT
            c_item.alignment = Alignment(vertical="top", wrap_text=True)
            c_text = ws.cell(row=row, column=2, value=text)
            c_text.font = _README_TEXT_FONT
            c_text.alignment = Alignment(vertical="top", wrap_text=True)
            # Excel does not grow the row for wrapped text written by openpyxl
            # on every viewer: the height is set from the number of lines.
            lines = max(-(-len(str(text)) // 115), -(-len(str(item)) // 34), 1)
            ws.row_dimensions[row].height = 15 * lines + 3
            row += 1
        row += 1
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 125
    ws.sheet_view.showGridLines = False
    return ws
