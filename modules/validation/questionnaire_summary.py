"""
questionnaire_summary.py
========================
Pre- and post-experience questionnaire data processing, statistical aggregation,
and publication-quality vector PDF chart generation (Option 7).
Produces RESULTS/forms_summary.xlsx and the PDF plots (in RESULTS/plots/forms/)
for Demographics, NASA-TLX, SUS, and GEQ.
"""

import os
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill

from .utils import BASE_DIR, RESULTS_DIR
from ..logging_utils import error, info, warning
from .xlsx_style import autofit_forms_sheet

#: The four closed questions of the demographics questionnaire, in the same
#: order as the CSV columns (fourth to seventh). The actual column is attached
#: at runtime by :func:`_demographics_questions`.
_DEMO_QUESTIONS = (
    {
        "short_title": "Do you know what a Brain-Computer Interface (BCI) is?",
        "options": ["Yes", "No"],
        "letters": ["A", "B"]
    },
    {
        "short_title": "Have you ever used a Brain-Computer Interface (BCI)?",
        "options": ["Yes", "No"],
        "letters": ["A", "B"]
    },
    {
        "short_title": "Do you have any visual defects that require or might require the use of glasses?",
        "options": ["Yes", "No"],
        "letters": ["A", "B"]
    },
    {
        "short_title": "How often do you wear in-ear headphones?",
        "options": ["Never", "Rarely", "Occasionally", "Often", "Always"],
        "letters": ["A", "B", "C", "D", "E"]
    },
)

#: The three yes/no questions repeated in Italian in the individual plots.
#: Each entry holds the title and the two file names the PDF is saved under.
_DEMO_QUESTIONS_ITA = (
    {
        "title": "Sai cos'è una Brain-Computer Interface (BCI)?",
        "file_tag": "1_conoscenza_bci",
        "alt_tag": "demographics_q1_conoscenza_bci"
    },
    {
        "title": "Hai mai utilizzato una Brain-Computer Interface (BCI)?",
        "file_tag": "2_utilizzo_bci",
        "alt_tag": "demographics_q2_utilizzo_bci"
    },
    {
        "title": "Presenti difetti visivi che richiedono\no potrebbero richiedere l'uso di occhiali?",
        "file_tag": "3_difetti_visivi",
        "alt_tag": "demographics_q3_difetti_visivi"
    },
)

#: Green for yes, red for no, in the same tones as the other plots.
_DEMO_BAR_COLORS = ["#27ae60", "#c0392b"]

#: How many subjects the horizontal yes/no plot includes: the first ones by
#: ascending ``ID Tester``. ``None`` includes all of them.
DEMO_HBAR_MAX_SUBJECTS = 12

#: The five option letters used as column headers.
_DEMO_LETTERS = ["A", "B", "C", "D", "E"]


def _demographics_questions(q_cols):
    """Attach to each fixed question the CSV column that holds it."""
    return [dict(q, col=col) for q, col in zip(_DEMO_QUESTIONS, q_cols)]


def _option_counts(df_demo, column, lowercase=False):
    """How many times each answer to a question appears, ignoring whitespace."""
    values = df_demo[column].astype(str).str.strip()
    if lowercase:
        values = values.str.lower()
    return values.value_counts()


def _row_per_letter(short_title, letters, per_letter):
    """One sheet row: the title, then one value for each of the five letters.

    Letters the question does not use stay empty cells, as in the original
    report. ``per_letter`` receives the option index and returns the value to
    write.
    """
    row = [short_title]
    for opt in _DEMO_LETTERS:
        row.append(per_letter(letters.index(opt)) if opt in letters else "")
    return row


def _demographics_sheet(wb, df_demo, questions_config, n_participants,
                        age_mean, age_std):
    """Write the ``demographics`` sheet: counts and correspondence table."""
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    sub_header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    bold_font = Font(name="Calibri", size=11, bold=True)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")

    ws_demo = wb.create_sheet(title="demographics")
    ws_demo.append(["Participant Count", n_participants])
    ws_demo.append(["Age Mean", round(age_mean, 2)])
    ws_demo.append(["Age Std", round(age_std, 2)])
    ws_demo.append([])

    # Multiple choice question counts
    headers_mc = ["Question", "A", "B", "C", "D", "E"]
    ws_demo.append(headers_mc)
    for q in questions_config:
        counts = _option_counts(df_demo, q["col"])
        ws_demo.append(_row_per_letter(
            q["short_title"], q["letters"],
            lambda i, q=q, counts=counts: int(counts.get(q["options"][i], 0))))

    ws_demo.append([])
    ws_demo.append(["Correspondence Table: Option Letters to Response Text"])
    ws_demo.append(["Question", "Option A", "Option B", "Option C", "Option D", "Option E"])
    for q in questions_config:
        ws_demo.append(_row_per_letter(
            q["short_title"], q["letters"], lambda i, q=q: q["options"][i]))

    ws_demo["A1"].font = bold_font
    ws_demo["A2"].font = bold_font
    ws_demo["A3"].font = bold_font
    for cell in ws_demo[5]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
    ws_demo["A5"].alignment = left_align

    for cell in ws_demo[11]:
        cell.font = bold_font
    for cell in ws_demo[12]:
        cell.font = header_font
        cell.fill = sub_header_fill
        cell.alignment = center_align
    ws_demo["A12"].alignment = left_align

    autofit_forms_sheet(ws_demo)


def _plot_demographics_grid(df_demo, questions_config, out_dir):
    """The English summary PDF: four horizontal bar charts."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for idx, q in enumerate(questions_config):
        ax = axes[idx]
        counts = _option_counts(df_demo, q["col"])
        opts = q["options"]
        vals = [int(counts.get(opt, 0)) for opt in opts]

        y_pos = np.arange(len(opts))[::-1]
        bars = ax.barh(y_pos, vals[::-1], color="#2b5c8f", height=0.55, edgecolor="black", linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(opts[::-1], fontsize=10, fontweight="medium")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Number of Participants", fontsize=10, fontweight="bold")
        title_text = textwrap.fill(q["short_title"], width=42)
        ax.set_title(title_text, fontsize=11, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle="--", alpha=0.5)

        for bar, val in zip(bars, vals[::-1]):
            ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", ha="left", fontsize=10, fontweight="bold")

        max_val = max(vals) if vals else 1
        ax.set_xlim(0, max_val + 1.8)

    fig.tight_layout()
    pdf_path = out_dir / "demographics_summary.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")


def _plot_demographics_ita(df_demo, q_cols, n_participants, out_dir):
    """The Italian PDFs: one per question plus the three-panel summary.

    Each individual plot is written to three folders (``RESULTS/plots/pdf``,
    ``plots/pdf`` in the project root and ``out_dir``) and under two
    different names, because the thesis cites them in both forms.
    """
    plots_pdf_dir = out_dir.parent / "pdf"
    plots_pdf_dir.mkdir(parents=True, exist_ok=True)
    root_plots_pdf_dir = BASE_DIR / "plots" / "pdf"
    root_plots_pdf_dir.mkdir(parents=True, exist_ok=True)

    bar_colors = _DEMO_BAR_COLORS
    questions_ita = [dict(q, col=col)
                     for q, col in zip(_DEMO_QUESTIONS_ITA, q_cols)]

    # 1. Generate 1 individual plot per question, saved inside plots/pdf/
    for q in questions_ita:
        counts = _option_counts(df_demo, q["col"], lowercase=True)
        v_yes = int(counts.get("yes", 0))
        v_no = int(counts.get("no", 0))
        vals = [v_yes, v_no]
        opts = ["Sì", "No"]
        x_pos = np.arange(len(opts))

        fig_single, ax_s = plt.subplots(figsize=(5.0, 3.8))
        bars = ax_s.bar(x_pos, vals, color=bar_colors, width=0.40, edgecolor="#1c2833", linewidth=1.0, zorder=3)
        ax_s.set_xticks(x_pos)
        ax_s.set_xticklabels(opts, fontsize=11, fontweight="bold")
        max_y = max(vals) if vals else n_participants
        ax_s.set_ylim(0, max_y + 2.2)
        ax_s.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
        ax_s.set_ylabel("Numero di partecipanti", fontsize=10.5, fontweight="bold")
        ax_s.set_title(q["title"], fontsize=10.0, fontweight="bold", pad=12)
        ax_s.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

        for b, val in zip(bars, vals):
            pct = (val / n_participants) * 100.0 if n_participants > 0 else 0.0
            ax_s.text(b.get_x() + b.get_width() / 2, val + 0.35,
                      f"{val} ({pct:.1f}%)", ha="center", va="bottom",
                      fontsize=9.5, fontweight="bold", color="#1c2833")

        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
        fig_single.tight_layout()

        # Save to both RESULTS/plots/pdf and root plots/pdf (and out_dir)
        for dest_dir in [plots_pdf_dir, root_plots_pdf_dir, out_dir]:
            fig_single.savefig(dest_dir / f"{q['file_tag']}.pdf", format="pdf", bbox_inches="tight")
            fig_single.savefig(dest_dir / f"{q['alt_tag']}.pdf", format="pdf", bbox_inches="tight")
        plt.close(fig_single)
        print(f"[OK] Saved individual plot: {plots_pdf_dir / (q['file_tag'] + '.pdf')}")

    # 2. Also generate the updated 3-in-1 Italian summary plot with coherent colors
    fig_ita, axes_ita = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=True)
    all_vals = []
    for q in questions_ita:
        counts = _option_counts(df_demo, q["col"], lowercase=True)
        all_vals.append([int(counts.get("yes", 0)), int(counts.get("no", 0))])

    max_v = max(max(v) for v in all_vals) if all_vals else n_participants
    y_top = max_v + 2.5

    for idx, (ax, q, (v_yes, v_no)) in enumerate(zip(axes_ita, questions_ita, all_vals)):
        opts_ita = ["Sì", "No"]
        vals = [v_yes, v_no]
        x_pos = np.arange(len(opts_ita))

        bars = ax.bar(x_pos, vals, color=bar_colors, width=0.42, edgecolor="#1c2833", linewidth=0.8, zorder=3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(opts_ita, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, y_top)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
        wrapped_t = textwrap.fill(q["title"].replace("\n", " "), width=26)
        ax.set_title(wrapped_t, fontsize=8.4, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

        for b, val in zip(bars, vals):
            pct = (val / n_participants) * 100.0 if n_participants > 0 else 0.0
            ax.text(b.get_x() + b.get_width() / 2, val + 0.35,
                    f"{val}\n({pct:.1f}%)", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color="#1c2833")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if idx == 0:
            ax.set_ylabel("Numero di partecipanti", fontsize=9.5, fontweight="bold")

    fig_ita.tight_layout()
    pdf_ita_path = out_dir / "demographics_bci_vision_summary.pdf"
    fig_ita.savefig(pdf_ita_path, format="pdf", bbox_inches="tight")
    fig_ita.savefig(out_dir / "demographics_bci_vision_ita.pdf", format="pdf", bbox_inches="tight")
    fig_ita.savefig(plots_pdf_dir / "demographics_bci_vision_summary.pdf", format="pdf", bbox_inches="tight")
    fig_ita.savefig(root_plots_pdf_dir / "demographics_bci_vision_summary.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig_ita)
    print(f"[OK] Saved {pdf_ita_path}")


def _plot_demographics_hbar(df_demo, q_cols, out_dir, max_subjects=None):
    """The compact Italian PDF: the three yes/no questions as horizontal bars.

    The questions are labelled (a), (b) and (c), in the order of
    ``_DEMO_QUESTIONS_ITA``: their text belongs in the caption of the figure.
    ``max_subjects`` restricts the plot to the first subjects by ascending
    ``ID Tester``. Each bar is labelled with its count only.
    """
    if max_subjects is not None:
        if "ID Tester" in df_demo.columns:
            ids = pd.to_numeric(df_demo["ID Tester"], errors="coerce")
            df_demo = df_demo.loc[ids.sort_values(kind="stable").index]
        df_demo = df_demo.head(max_subjects)
    n_subjects = len(df_demo)

    questions = list(zip(_DEMO_QUESTIONS_ITA, q_cols))
    labels = [f"({chr(ord('a') + i)})" for i in range(len(questions))]
    yes_vals, no_vals = [], []
    for _, col in questions:
        counts = _option_counts(df_demo, col, lowercase=True)
        yes_vals.append(int(counts.get("yes", 0)))
        no_vals.append(int(counts.get("no", 0)))

    bar_h = 0.30
    # Question (a) at the top; within each question, "yes" above "no".
    y_centers = np.arange(len(questions))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    series = (("Sì", yes_vals, y_centers + bar_h / 2, _DEMO_BAR_COLORS[0]),
              ("No", no_vals, y_centers - bar_h / 2, _DEMO_BAR_COLORS[1]))
    for name, vals, y_pos, color in series:
        bars = ax.barh(y_pos, vals, height=bar_h, color=color, label=name,
                       edgecolor="#1c2833", linewidth=0.8, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(val + 0.012 * max(n_subjects, 1) + 0.05, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color="#1c2833")

    ax.set_yticks(y_centers)
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Quesito", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Numero di partecipanti", fontsize=10.5, fontweight="bold")
    # Room on the right for the count of a bar as long as the whole sample.
    ax.set_xlim(0, max(n_subjects, 1) * 1.08)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=8, steps=[1, 2, 5, 10]))
    # No tick beyond the sample size: the extra room only hosts the labels.
    ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= n_subjects])
    ax.tick_params(axis="x", labelsize=10.5)
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Above the axes, so that it never covers a bar or its label.
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
              fontsize=9.5, handlelength=1.4, columnspacing=1.4, borderaxespad=0.2)

    fig.tight_layout()
    file_name = "demographics_bci_vision_hbar.pdf"
    for dest_dir in (out_dir, out_dir.parent / "pdf", BASE_DIR / "plots" / "pdf"):
        dest_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest_dir / file_name, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_dir / file_name} ({n_subjects} subjects)")


def _process_demographics(forms_dir, wb, out_dir):
    """
    Process Demographics questionnaire: compute participant count, age stats,
    multiple-choice contingency counts, correspondence table, and horizontal bar plots.
    """
    demo_file = forms_dir / "Cognitive State Analysis in XR Environments - Demographic Analysis [ENG].csv"
    if not demo_file.is_file():
        candidates = list(forms_dir.glob("*Demographic*.csv"))
        demo_file = candidates[0] if candidates else None

    if not demo_file or not demo_file.is_file():
        error("Demographics CSV file not found in RECORDS/forms/")
        return

    df_demo = pd.read_csv(demo_file)
    q_cols = list(df_demo.columns[3:7])

    age_series = pd.to_numeric(df_demo['Age'], errors='coerce')
    invalid_ages = df_demo[age_series.isna()]
    if not invalid_ages.empty:
        for _, r in invalid_ages.iterrows():
            warning(f"Invalid age value in {demo_file.name} for subject {r.get('ID Tester')}: {r.get('Age')}")

    age_mean = float(age_series.mean())
    age_std = float(age_series.std(ddof=1))
    n_participants = len(df_demo)
    questions_config = _demographics_questions(q_cols)

    _demographics_sheet(wb, df_demo, questions_config, n_participants,
                        age_mean, age_std)
    _plot_demographics_grid(df_demo, questions_config, out_dir)
    _plot_demographics_ita(df_demo, q_cols, n_participants, out_dir)
    _plot_demographics_hbar(df_demo, q_cols, out_dir,
                            max_subjects=DEMO_HBAR_MAX_SUBJECTS)



#: The six NASA-TLX subscales, in the order they appear in the CSV and in all
#: the reports.
_NASA_SUBSCALES = ['Mental Demand', 'Physical Demand', 'Temporal Demand',
                   'Performance', 'Effort', 'Frustration']

#: The color of each subscale in the stacked bar chart.
_NASA_COLORS = {
    'Mental Demand': '#377eb8',
    'Physical Demand': '#ff7f00',
    'Temporal Demand': '#4daf4a',
    'Performance': '#984ea3',
    'Effort': '#e41a1c',
    'Frustration': '#a65628'
}

#: The questionnaire compares the subscales in pairs: six subscales give
#: fifteen comparisons, and the counts of each subject must sum to fifteen.
_NASA_COMPARISONS = 15


def _nasatlx_subject_results(df_nasa, comp_cols, file_name):
    """For each subject: ratings, counts, weights and overall score.

    The ``Performance`` scale of the questionnaire is inverted (1 = poor,
    10 = excellent), so it is aligned with the others as ``(11 - x) * 10``.
    A rating that is missing or outside 1-10 becomes 1.0 and produces a
    warning. A subject whose comparisons do not sum to fifteen produces a
    warning but is still included.
    """
    subject_results = []
    for _, row in df_nasa.iterrows():
        sub_id = str(row['ID Tester'])
        tallies = {s: 0 for s in _NASA_SUBSCALES}
        for c in comp_cols:
            val = str(row[c]).strip()
            if val in tallies:
                tallies[val] += 1

        sum_tally = sum(tallies.values())
        if sum_tally != _NASA_COMPARISONS:
            warning(f"NASA-TLX tallies in {file_name} for subject {sub_id} sum to {sum_tally} != 15!")

        ratings = {}
        for s in _NASA_SUBSCALES:
            v = pd.to_numeric(row[s], errors='coerce')
            if pd.isna(v) or v < 1 or v > 10:
                warning(f"Invalid NASA-TLX rating in {file_name} for subject {sub_id}, subscale {s}: {row[s]}")
                v = 1.0
            if s == 'Performance':
                ratings[s] = (11.0 - float(v)) * 10.0
            else:
                ratings[s] = float(v) * 10.0

        weights = {s: tallies[s] / float(_NASA_COMPARISONS) for s in _NASA_SUBSCALES}
        overall = sum(ratings[s] * weights[s] for s in _NASA_SUBSCALES)

        subject_results.append({
            "Subject": sub_id,
            "Ratings": ratings,
            "Tallies": tallies,
            "Weights": weights,
            "Overall": overall
        })
    return subject_results


def _nasatlx_summary_rows(subject_results):
    """The cohort mean of each subscale, with the total count and weight."""
    n_subs = len(subject_results)
    summary_rows = []
    for s in _NASA_SUBSCALES:
        mean_rating = np.mean([sr["Ratings"][s] for sr in subject_results])
        total_tally = sum([sr["Tallies"][s] for sr in subject_results])
        overall_weight = (total_tally / (float(_NASA_COMPARISONS) * n_subs)
                          if n_subs > 0 else 0.0)
        summary_rows.append({
            "Subscale": s,
            "Mean Rating": mean_rating,
            "Total Tally": total_tally,
            "Overall Weight": overall_weight
        })
    return summary_rows


def _nasatlx_sheet(wb, subject_results, summary_rows, overall_mean, overall_std):
    """Write the ``nasatlx`` sheet: the cohort summary and one block per subject."""
    subscales = _NASA_SUBSCALES
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    sub_header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    section_fill = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
    bold_font = Font(name="Calibri", size=11, bold=True)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")

    ws_nasa = wb.create_sheet(title="nasatlx")
    ws_nasa.append(["Subscale", "Mean Rating", "Total Tally", "Overall Weight"])
    for sr in summary_rows:
        ws_nasa.append([sr["Subscale"], round(sr["Mean Rating"], 2), sr["Total Tally"], round(sr["Overall Weight"], 4)])

    ws_nasa.append(["Overall Mean", round(overall_mean, 2)])
    ws_nasa.append(["Overall Std", round(overall_std, 2)])
    ws_nasa.append([])

    for sr in subject_results:
        ws_nasa.append([f"Subject: {sr['Subject']}"])
        ws_nasa.append(["Subscale", "Rating", "Tally", "Weight"])
        for s in subscales:
            ws_nasa.append([s, round(sr["Ratings"][s], 2), sr["Tallies"][s], round(sr["Weights"][s], 2)])
        ws_nasa.append(["Overall =", round(sr["Overall"], 2)])
        ws_nasa.append([])

    for cell in ws_nasa[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
    ws_nasa["A1"].alignment = left_align

    for r_idx in range(1, ws_nasa.max_row + 1):
        val = str(ws_nasa.cell(row=r_idx, column=1).value or "")
        if val.startswith("Subject:"):
            ws_nasa.cell(row=r_idx, column=1).font = bold_font
            ws_nasa.cell(row=r_idx, column=1).fill = section_fill
        elif val == "Subscale" and r_idx > 1:
            for c_idx in range(1, 5):
                c = ws_nasa.cell(row=r_idx, column=c_idx)
                c.font = header_font
                c.fill = sub_header_fill
                c.alignment = center_align
        elif val.startswith("Overall =") or val.startswith("Overall Mean") or val.startswith("Overall Std"):
            ws_nasa.cell(row=r_idx, column=1).font = bold_font
            ws_nasa.cell(row=r_idx, column=2).font = bold_font

    autofit_forms_sheet(ws_nasa)


def _plot_nasatlx_stacked(subject_results, out_dir):
    """The stacked bar PDF: the weight of each subscale, subject by subject."""
    subscales = _NASA_SUBSCALES
    n_subs = len(subject_results)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    y_positions = list(range(n_subs)) + [n_subs + 0.6]
    y_labels = [f"Sub {sr['Subject']}" for sr in subject_results] + [f"Overall (N={n_subs})"]

    subscale_colors = _NASA_COLORS

    matrix_pct = np.zeros((len(y_labels), 6))
    matrix_raw = np.zeros((len(y_labels), 6))

    for i, sr in enumerate(subject_results):
        for j, s in enumerate(subscales):
            matrix_raw[i, j] = sr["Tallies"][s]
            matrix_pct[i, j] = (sr["Tallies"][s] / 15.0) * 100.0

    total_tallies = [sum(sr["Tallies"][s] for sr in subject_results) for s in subscales]
    grand_total = sum(total_tallies) if sum(total_tallies) > 0 else 1.0

    for j, s in enumerate(subscales):
        matrix_raw[-1, j] = total_tallies[j]
        matrix_pct[-1, j] = (total_tallies[j] / grand_total) * 100.0

    lefts = np.zeros(len(y_labels))
    for j, s in enumerate(subscales):
        widths = matrix_pct[:, j]
        raw_vals = matrix_raw[:, j]
        color = subscale_colors[s]

        # Individual subjects
        bars_subj = ax.barh(y_positions[:-1], widths[:-1], left=lefts[:-1], color=color,
                            label=s, height=0.55, edgecolor="white", linewidth=0.8)
        for bar, w, raw, cur_l in zip(bars_subj, widths[:-1], raw_vals[:-1], lefts[:-1]):
            if raw > 0:
                ax.text(cur_l + w / 2.0, bar.get_y() + bar.get_height() / 2.0,
                        f"{int(raw)}", va="center", ha="center", color="white",
                        fontweight="bold", fontsize=9.5)

        # Overall bar (highlighted with prominent height, dark border)
        ax.barh([y_positions[-1]], [widths[-1]], left=[lefts[-1]], color=color,
                height=0.82, edgecolor="#1c2833", linewidth=1.2)
        w_ov = widths[-1]
        raw_ov = raw_vals[-1]
        if raw_ov > 0:
            lbl = f"{int(raw_ov)}\n({w_ov:.1f}%)" if w_ov >= 7.0 else f"{int(raw_ov)}"
            ax.text(lefts[-1] + w_ov / 2.0, y_positions[-1],
                    lbl, va="center", ha="center", color="white",
                    fontweight="bold", fontsize=9)

        lefts += widths

    # Visual separator line between subjects and overall
    if len(y_positions) > 1:
        sep_y = (y_positions[-2] + y_positions[-1]) / 2.0
        ax.axhline(sep_y, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
    ax.get_yticklabels()[-1].set_fontsize(11)
    ax.get_yticklabels()[-1].set_color("#1a365d")

    ax.set_xlim(0, 100)
    ax.set_xlabel("Subscale Weight (%) [15 Comparisons = 100%]", fontsize=11, fontweight="bold")
    ax.set_title("NASA-TLX Subscale Pairwise Comparison Weights & Tallies", fontsize=12, fontweight="bold", pad=12)

    # Secondary top axis showing tally count for individual subjects
    ax_top = ax.secondary_xaxis('top', functions=(lambda x: x * 15.0 / 100.0, lambda x: x * 100.0 / 15.0))
    ax_top.set_xlabel("Individual Subject Tally Count (out of 15)", fontsize=10, fontweight="bold")
    ax_top.set_xticks(range(0, 16, 3))

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True, fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.invert_yaxis()

    fig.tight_layout()
    pdf_path = out_dir / "nasatlx_stacked.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")


def _plot_nasatlx_boxplot(subject_results, all_overalls, out_dir):
    """The box plot PDF: how the ratings are distributed across the subjects.

    Over each box the individual points are scattered with a small random
    jitter, so that they do not overlap when two subjects give the same
    rating.
    """
    subscales = _NASA_SUBSCALES
    fig, ax = plt.subplots(figsize=(10, 6))
    box_data = [[sr["Ratings"][s] for sr in subject_results] for s in subscales]
    box_data.append(all_overalls)
    box_labels = subscales + ["Overall"]

    try:
        bp = ax.boxplot(box_data, patch_artist=True, tick_labels=box_labels, widths=0.5,
                        boxprops=dict(facecolor="#d9e6f2", color="#1f497d", linewidth=1.2),
                        medianprops=dict(color="#b22222", linewidth=2.0),
                        whiskerprops=dict(color="#1f497d", linewidth=1.2),
                        capprops=dict(color="#1f497d", linewidth=1.2))
    except TypeError:
        bp = ax.boxplot(box_data, patch_artist=True, labels=box_labels, widths=0.5,
                        boxprops=dict(facecolor="#d9e6f2", color="#1f497d", linewidth=1.2),
                        medianprops=dict(color="#b22222", linewidth=2.0),
                        whiskerprops=dict(color="#1f497d", linewidth=1.2),
                        capprops=dict(color="#1f497d", linewidth=1.2))

    bp['boxes'][-1].set_facecolor("#ffe6cc")
    bp['boxes'][-1].set_edgecolor("#cc6600")

    for i, d in enumerate(box_data, 1):
        jitter = np.random.normal(0, 0.04, size=len(d))
        ax.plot(np.full_like(d, i) + jitter, d, 'o', color="#1f497d" if i <= 6 else "#cc6600",
                alpha=0.6, markersize=6, markeredgecolor="black")

    ax.set_ylabel("Workload Rating / Score (0-100)", fontsize=11, fontweight="bold")
    ax.set_ylim(-5, 105)
    ax.set_title("NASA-TLX Subscales & Overall Score Distribution Across Subjects", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=20, ha="right", fontsize=10, fontweight="bold")

    fig.tight_layout()
    pdf_path = out_dir / "nasatlx_boxplot.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")


def _process_nasatlx(forms_dir, wb, out_dir):
    """
    Process NASA Task Load Index: invert Performance scale (1=Poor -> 10=Excellent),
    verify 15 comparison tallies, compute weighted subscales and overall scores,
    and generate stacked bar and boxplot summary PDF charts.
    """
    nasa_file = forms_dir / "NASA Task Load Index (NASA-TLX) [ENG].csv"
    if not nasa_file.is_file():
        candidates = list(forms_dir.glob("*NASA*.csv"))
        nasa_file = candidates[0] if candidates else None

    if not nasa_file or not nasa_file.is_file():
        error("NASA-TLX CSV file not found in RECORDS/forms/")
        return

    df_nasa = pd.read_csv(nasa_file)
    comp_cols = [c for c in df_nasa.columns if c.startswith('Comparison')]

    info("NASA-TLX Performance scale is inverted (1=Poor, 10=Excellent). Inverting score as (11 - x) * 10.")

    subject_results = _nasatlx_subject_results(df_nasa, comp_cols, nasa_file.name)
    summary_rows = _nasatlx_summary_rows(subject_results)

    all_overalls = [sr["Overall"] for sr in subject_results]
    overall_mean = float(np.mean(all_overalls))
    overall_std = float(np.std(all_overalls, ddof=1)) if len(all_overalls) > 1 else 0.0

    _nasatlx_sheet(wb, subject_results, summary_rows, overall_mean, overall_std)
    _plot_nasatlx_stacked(subject_results, out_dir)
    _plot_nasatlx_boxplot(subject_results, all_overalls, out_dir)


def sus_rating(score):
    """Adjective rating of a SUS score (Bangor et al. thresholds)."""
    if score >= 84.1:
        return "Best imaginable"
    elif score >= 77.2:
        return "Excellent"
    elif score >= 71.1:
        return "Good"
    elif score >= 51.7:
        return "Okay"
    else:
        return "Poor"


def _process_sus(forms_dir, wb, out_dir):
    """
    Process System Usability Scale (SUS): compute positive, negative, and overall scores,
    classify adjective rating, append sheet sus, and export sus_summary.pdf plot.
    """
    sus_file = forms_dir / "System Usability Evaluation (SUS) - NextMind [ENG].csv"
    if not sus_file.is_file():
        candidates = list(forms_dir.glob("*SUS*.csv"))
        sus_file = candidates[0] if candidates else None

    if not sus_file or not sus_file.is_file():
        error("SUS CSV file not found in RECORDS/forms/")
        return

    df_sus = pd.read_csv(sus_file)
    item_cols = [c for c in df_sus.columns if c not in ['Informazioni cronologiche', 'ID Tester']]
    if len(item_cols) != 10:
        warning(f"Expected 10 items in SUS ({sus_file.name}), found {len(item_cols)}")

    sus_results = []
    for _, row in df_sus.iterrows():
        sub_id = str(row['ID Tester'])
        for col in item_cols:
            v = pd.to_numeric(row[col], errors='coerce')
            if pd.isna(v) or v < 1 or v > 5:
                warning(f"Invalid SUS item value in {sus_file.name} for subject {sub_id}, item {col}: {row[col]}")

        # A subject with a non-numeric answer (e.g. "xxx" from who did not do
        # the assembly) has no SUS: left out, as in subject_summary.xlsx.
        if pd.to_numeric(row[item_cols], errors='coerce').isna().any():
            warning(f"SUS of subject {sub_id} left out: non-numeric answers")
            continue

        pos_score = sum(int(row[item_cols[i]]) - 1 for i in range(0, 10, 2))
        neg_score = sum(5 - int(row[item_cols[i]]) for i in range(1, 10, 2))
        sus_score = 2.5 * (pos_score + neg_score)
        rating_label = sus_rating(sus_score)

        sus_results.append({
            "Subject": sub_id,
            "Positive Score (odd items)": pos_score,
            "Negative Score (even items)": neg_score,
            "SUS Score": sus_score,
            "Rating": rating_label
        })

    mean_sus_raw = np.mean([sr["SUS Score"] for sr in sus_results])
    int_mean_sus = int(round(mean_sus_raw))
    overall_rating = sus_rating(int_mean_sus)

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    section_fill = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
    bold_font = Font(name="Calibri", size=11, bold=True)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")

    ws_sus = wb.create_sheet(title="sus")
    ws_sus.append(["Subject", "Positive Score (odd items)", "Negative Score (even items)", "SUS Score", "Rating"])
    for sr in sus_results:
        ws_sus.append([sr["Subject"], sr["Positive Score (odd items)"], sr["Negative Score (even items)"], round(sr["SUS Score"], 2), sr["Rating"]])

    ws_sus.append(["Overall", "", "", int_mean_sus, overall_rating])

    for cell in ws_sus[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
    ws_sus["A1"].alignment = left_align

    last_row = ws_sus.max_row
    for c in range(1, 6):
        cell = ws_sus.cell(row=last_row, column=c)
        cell.font = bold_font
        cell.fill = section_fill
        if c >= 4:
            cell.alignment = center_align

    autofit_forms_sheet(ws_sus)

    # Plot: sus_summary.pdf
    fig, ax = plt.subplots(figsize=(10, 6))
    sub_labels = [f"Sub {sr['Subject']}" for sr in sus_results]
    scores = [sr["SUS Score"] for sr in sus_results]
    x_pos = np.arange(len(sub_labels))

    ax.axhspan(84.1, 100, color='#2ca02c', alpha=0.15, label='Best imaginable (≥ 84.1)')
    ax.axhspan(77.2, 84.1, color='#1f77b4', alpha=0.15, label='Excellent (77.2 - 84.0)')
    ax.axhspan(71.1, 77.2, color='#ff7f0e', alpha=0.15, label='Good (71.1 - 77.1)')
    ax.axhspan(51.7, 71.1, color='#d62728', alpha=0.10, label='Okay (51.7 - 71.0)')
    ax.axhspan(0, 51.7, color='#7f7f7f', alpha=0.10, label='Poor (< 51.7)')

    bars = ax.bar(x_pos, scores, color='#1f497d', width=0.55, edgecolor='black', linewidth=0.8, zorder=3)
    ax.axhline(mean_sus_raw, color='#b22222', linestyle='--', linewidth=2.0, zorder=4,
               label=f'Mean SUS ({mean_sus_raw:.1f} → {int_mean_sus}: {overall_rating})')

    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{sc:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(sub_labels, rotation=25, ha='right', fontsize=10, fontweight='bold')
    ax.set_ylabel("SUS Score (0-100)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_title("System Usability Scale (SUS) - Subject Scores & Benchmarks", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc='lower right', frameon=True, fontsize=9)
    ax.grid(axis='y', linestyle=':', alpha=0.6)

    fig.tight_layout()
    pdf_path = out_dir / "sus_summary.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")


def _process_geq(forms_dir, wb, out_dir):
    """
    Process optional Game Experience Questionnaire (Core Module): compute the 7 component scores
    per subject and overall mean, create sheet geq, and generate geq_summary.pdf plot.
    """
    geq_file = forms_dir / "Game Experience Questionnaire [ENG].csv"
    if not geq_file.is_file():
        candidates = list(forms_dir.glob("*Game Experience*.csv"))
        geq_file = candidates[0] if candidates else None

    if not geq_file or not geq_file.is_file():
        info("Optional GEQ questionnaire file not found in RECORDS/forms/. Skipping geq sheet.")
        return

    df_geq = pd.read_csv(geq_file)
    item_cols = [c for c in df_geq.columns if c not in ['Informazioni cronologiche', 'ID Tester']]
    if len(item_cols) != 33:
        warning(f"Expected 33 items in GEQ Core Module ({geq_file.name}), found {len(item_cols)}")

    geq_components = {
        "Competence": [2, 10, 15, 17, 21],
        "Sensory and Imaginative Immersion": [3, 12, 18, 19, 27, 30],
        "Flow": [5, 13, 25, 28, 31],
        "Tension/Annoyance": [22, 24, 29],
        "Challenge": [11, 23, 26, 32, 33],
        "Negative affect": [7, 8, 9, 16],
        "Positive affect": [1, 4, 6, 14, 20]
    }

    for _, r in df_geq.iterrows():
        sub_id = str(r['ID Tester'])
        for c in item_cols:
            v = pd.to_numeric(r[c], errors='coerce')
            if pd.isna(v) or v < 0 or v > 4:
                warning(f"Invalid GEQ item value in {geq_file.name} for subject {sub_id}, item {c}: {r[c]}")

    geq_results = []
    for _, row in df_geq.iterrows():
        sub_id = str(row['ID Tester'])
        # A subject with a non-numeric answer (e.g. "xxx" from who did not play
        # the Vise Challenge) has no GEQ: left out instead of stopping option 7.
        answers = pd.to_numeric(row[item_cols], errors='coerce')
        if answers.isna().any():
            warning(f"GEQ of subject {sub_id} left out: {int(answers.isna().sum())} non-numeric answers")
            continue
        comp_vals = {"Subject": sub_id}
        for comp_name, items in geq_components.items():
            vals = [float(row[item_cols[i-1]]) for i in items if (i-1) < len(item_cols)]
            comp_vals[comp_name] = float(np.mean(vals)) if vals else 0.0
        geq_results.append(comp_vals)

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    section_fill = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
    bold_font = Font(name="Calibri", size=11, bold=True)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")

    ws_geq = wb.create_sheet(title="geq")
    comp_names = list(geq_components.keys())
    headers_geq = ["Subject"] + comp_names
    ws_geq.append(headers_geq)

    for gr in geq_results:
        ws_geq.append([gr["Subject"]] + [round(gr[c], 2) for c in comp_names])

    mean_row = ["Mean"]
    for c in comp_names:
        c_mean = float(np.mean([gr[c] for gr in geq_results]))
        mean_row.append(round(c_mean, 2))
    ws_geq.append(mean_row)

    for cell in ws_geq[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
    ws_geq["A1"].alignment = left_align

    last_row = ws_geq.max_row
    for c in range(1, len(headers_geq) + 1):
        cell = ws_geq.cell(row=last_row, column=c)
        cell.font = bold_font
        cell.fill = section_fill
        if c > 1:
            cell.alignment = center_align

    autofit_forms_sheet(ws_geq)

    # Plot: geq_summary.pdf
    fig, ax = plt.subplots(figsize=(11, 6))
    means = [float(np.mean([gr[c] for gr in geq_results])) for c in comp_names]
    stds = [float(np.std([gr[c] for gr in geq_results], ddof=1)) for c in comp_names]
    x_pos = np.arange(len(comp_names))

    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color='#3470a3', edgecolor='black',
                  linewidth=0.8, alpha=0.9, ecolor='#1a334d', error_kw=dict(lw=1.5, capthick=1.5))

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.1,
                f"{m:.2f} ± {s:.2f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x_pos)
    wrapped_labels = [textwrap.fill(c, width=14) for c in comp_names]
    ax.set_xticklabels(wrapped_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Component Score (0-4)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 4.8)
    ax.set_title("Game Experience Questionnaire (GEQ) - Core Module Components (Mean ± SD)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    fig.tight_layout()
    pdf_path = out_dir / "geq_summary.pdf"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {pdf_path}")


def run_questionnaire_summary(records_root=None, results_root=None):
    """
    Main entrypoint for Option 7: process pre- and post-experience questionnaires
    (Demographics, NASA-TLX, SUS, GEQ), export forms_summary.xlsx and vector PDF plots.
    """
    print("\n" + "=" * 60)
    print("  QUESTIONNAIRE DATA SUMMARY & ANALYSIS (OPTION 7)")
    print("=" * 60)

    if records_root is not None:
        forms_dir = Path(records_root) / "forms"
    else:
        forms_dir = BASE_DIR / "RECORDS" / "forms"
    if not forms_dir.is_dir():
        forms_dir = Path(os.getcwd()) / "RECORDS" / "forms"

    results_dir = Path(results_root) if results_root is not None else RESULTS_DIR
    out_dir = results_dir / "plots" / "forms"  # PDF plots; out_dir.parent is RESULTS/plots

    out_dir.mkdir(parents=True, exist_ok=True)
    out_excel = results_dir / "forms_summary.xlsx"

    info(f"Source forms directory: {forms_dir}")
    info(f"Output forms directory: {out_dir}")

    wb = openpyxl.Workbook()

    # Process all questionnaires
    _process_demographics(forms_dir, wb, out_dir)
    _process_nasatlx(forms_dir, wb, out_dir)
    _process_sus(forms_dir, wb, out_dir)
    _process_geq(forms_dir, wb, out_dir)

    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1:
        wb.remove(wb["Sheet"])

    wb.save(out_excel)
    print(f"\n[OK] Excel summary successfully saved to: {out_excel} (sheets: {wb.sheetnames})")
    print("[OK] Questionnaire processing and PDF plot generation completed.\n")


