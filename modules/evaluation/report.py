"""
modules.evaluation.report
=========================
Writing of ``RESULTS/evaluation/evaluation.xlsx`` and of the console summary.
"""

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill

from ..validation.xlsx_style import autofit_columns

__all__ = ["write_workbook", "summary_lines"]

ALPHA = 0.05

_TITLE = Font(bold=True, size=12)
_HEADER = Font(bold=True)
_FILL_HEADER = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
_FILL_SIG = PatternFill(start_color="FFE699", end_color="FFE699", fill_type="solid")
_FILL_SIG_CORR = PatternFill(start_color="A9D08E", end_color="A9D08E", fill_type="solid")
_P_COLS = ("p", "p Wilcoxon", "p Kruskal-Wallis", "p Mann-Whitney", "p Friedman", "p vs 0 (Wilcoxon)", "p slope ≠ 0")
_P_CORR = ("p Holm", "p FDR")


def _write_tables(writer, sheet, tables, alpha):
    row = 0
    for title, table in tables:
        table = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
        pd.DataFrame([[title]]).to_excel(writer, sheet_name=sheet, startrow=row, header=False, index=False)
        table.to_excel(writer, sheet_name=sheet, startrow=row + 1, index=False)
        ws = writer.sheets[sheet]
        ws.cell(row=row + 1, column=1).font = _TITLE
        for j, col in enumerate(table.columns, 1):
            cell = ws.cell(row=row + 2, column=j)
            cell.font, cell.fill = _HEADER, _FILL_HEADER
            if col in _P_COLS or col in _P_CORR:
                fill = _FILL_SIG_CORR if col in _P_CORR else _FILL_SIG
                for i, v in enumerate(table[col], row + 3):
                    if isinstance(v, (int, float)) and not pd.isna(v) and v < alpha:
                        ws.cell(row=i, column=j).fill = fill
        for r in ws.iter_rows(min_row=row + 3, max_row=row + 2 + len(table)):
            for c in r:
                if isinstance(c.value, float):
                    c.number_format = "0.000" if abs(c.value) < 10 else "0.00"
        row += len(table) + 4


def write_workbook(path, sheets, alpha=0.05):
    """Write ``{sheet: [(title, DataFrame), ...]}`` to one workbook."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, tables in sheets.items():
            _write_tables(writer, sheet[:31], tables, alpha)
        for ws in writer.book.worksheets:
            autofit_columns(ws, min_width=10, padding=2)
            for col in ws.column_dimensions.values():
                col.width = min(col.width, 60)
    return path


def _fmt_p(p):
    return "n/a" if p is None or pd.isna(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def summary_lines(df, cfg, sheets):
    """A short text summary of the key results."""
    c, dur = cfg.cases, "Vise duration (s)"
    L = [f"Subjects: {len(df)}   Vise: {cfg.vise}   average case: {cfg.average_method}", "",
         "CASES"]
    for role, s in c.items():
        L.append(f"  {role:8s} {s}: {dur} = {df.loc[s, dur]:.1f}, calibrations = {df.loc[s, 'Calibrations']:.0f}, "
                 f"success = {df.loc[s, 'Calibration success, all trials (%)']:.0f}%, SUS = {df.loc[s, 'SUS']:.1f}")
    L += ["", "CORRELATION FAMILIES (Spearman; * p<0.05, ** survives Holm)"]
    for title, t in sheets.get("correlations", []):
        if t.empty:
            continue
        L.append(f"  {title} — {int(t['tests in family'].iloc[0])} tests")
        for _, r in t.head(4).iterrows():
            mark = "**" if r["p Holm"] < ALPHA else ("*" if r["p"] < ALPHA else "")
            L.append(f"    {r['variable']:45s} rho={r['rho']:+.2f} p={_fmt_p(r['p'])} Holm={_fmt_p(r['p Holm'])} "
                     f"FDR={_fmt_p(r['p FDR'])} {mark}")
    snd = dict(sheets.get("sound", [])).get("Vise 1 vs Vise 2 by sound pair")
    if snd is not None and not snd.empty:
        L += ["", "SOUND (Vise 1 vs Vise 2)"]
        for _, r in snd.iterrows():
            L.append(f"  {r['sounds (Vise 1 → Vise 2)']:22s} N={r['N']:2d} {r['metric']:18s} "
                     f"median diff={r['median diff (2 - 1)']:+.2f} p={_fmt_p(r['p Wilcoxon'])}")
    return L



