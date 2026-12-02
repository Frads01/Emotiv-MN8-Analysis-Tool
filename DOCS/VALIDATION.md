# Statistical validation (`VALIDATION.py`)

Technical guide to the statistical validation, the cross-modal comparison and the reports produced by `VALIDATION.py`.

---

## 1. Goal

`VALIDATION.py` validates the time series of the extracted EEG biomarkers (band powers and ratios) by comparing them with reference series (*targets*):

1. **Emotiv Performance Metrics (PM)**: the proprietary stress and attention indexes.
2. **TSception predictions**: networks trained on public benchmark datasets (STEW for cognitive load, MSD for stress). See [NETWORK.md](NETWORK.md).

The analysis finds which EEG candidate series **covaries most and stays closest** to each reference.

---

## 2. Targets and candidates (19 pairs)

All the statistics are computed on 19 candidate–target pairs grouped in 5 targets (`TARGET_CANDIDATES` in `modules/validation/utils.py`):

| Target | Construct | EEG candidates |
|---|---|---|
| `tsc.stew` | Cognitive load predicted by TSception (STEW) | `band.theta.avg`<br>`ratio.tli.avg` |
| `pm.stress.scaled` | Normalized stress level from Emotiv PM | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `tsc.msd` | Stress level predicted by TSception (MSD) | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `stress_combined` | **Derived target**: arithmetic mean of the `pm.stress.scaled` and `tsc.msd` scores | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.bar.avg` |
| `pm.attention.scaled` | Normalized attention level from Emotiv PM | `band.beta.avg`<br>`band.betah.avg`<br>`band.betal.avg`<br>`ratio.ei.avg`<br>`ratio.btr.avg` |

> **Sign convention and standardization.** Before the computation every series is standardized to zero mean and unit standard deviation (z-score). In the literature the expected relation between each candidate and its construct is positive (e.g. Beta power and the Beta/Alpha ratio increase with stress), so the **signed value** is used: a negative score penalizes the candidate.

Cognitive load, stress and attention are later summarized by one winning biomarker each: the B* of `tsc.stew` (CL), `stress_combined` (CS) and `pm.attention.scaled` (AT). `PLOTTER.py` uses them for its curves.

---

## 3. Menu and command line

```bash
python VALIDATION.py                                  # interactive menu
python VALIDATION.py --mode <1-6> [--non-interactive]
python VALIDATION.py --mode 1 --show-norm | --raw
```

| Option | Function | Output |
| :--- | :--- | :--- |
| 1 | Comparison curves (Tkinter GUI) | — |
| 2 | Per-subject evaluation (`run_subject_evaluation`) | `RESULTS/validation/per_subject.xlsx` |
| 3 | Global evaluation (`run_global_evaluation`) | `RESULTS/validation/global.xlsx` |
| 4 | Questionnaire data (demographics, NASA-TLX, SUS) | `RESULTS/forms_summary.xlsx` |
| 5 | NextMind settings summary | `RESULTS/nextmind_settings.xlsx` |
| 6 | Performance data (`run_performance_summary`) | `RESULTS/performances.xlsx` |

Option 3 needs `per_subject.xlsx` and runs option 2 automatically when it is missing.

`ANALYSIS_MULTI+STATS.py` runs the batch analysis and then options 2, 3, 4 and 5 in this order (`modules/validation/phases.py`). Each phase is timed and isolated (an error or warning is reported and the next phase still runs), and a final table lists the outcome of every phase.

```mermaid
flowchart TD
    Raw[EEG, PM and TSception data] --> Op2[Option 2: run_subject_evaluation]
    Op2 --> PerSub[per_subject.xlsx]
    PerSub --> Op3[Option 3: run_global_evaluation]
    Op3 --> Global[global.xlsx: B* of every target]
    Global --> Plotter[PLOTTER.py: curves of CL, CS, AT]
```

---

## 4. Options in detail

### Option 1: visual curve comparison (`run_plot_curve_comparison`)

Opens the interactive Tkinter/Matplotlib window:

- one tab per recorded task of the subject (`baseline`, `stroop`, `sart`, `arithmetic`, NextMind calibration, Vise Challenge);
- checkboxes for the band powers, the ratios (`BAR`, `TLI`, `EI`, `BTR`), the Emotiv PM indexes and the TSception probabilities;
- trend options (original, degree-4 regression, SSA), baseline reference lines, normalized or raw curves;
- the agreement metrics of the selected series, computed live.

### Option 2: per-subject evaluation (`run_subject_evaluation`)

For each subject, computes closeness and shape metrics between the curves of the 19 pairs (on the FULL_RECORD series).

**Measures:**

1. **Cosine similarity** (primary measure, `EVALUATION_MODE`), on the z-scored vectors $\mathbf{x}$ and $\mathbf{y}$ of length $M$:
   $$\text{cosine}(\mathbf{x}, \mathbf{y}) = \frac{\sum_{t=1}^M x_t y_t}{\sqrt{\sum_{t=1}^M x_t^2} \sqrt{\sum_{t=1}^M y_t^2}}$$
   On z-scored data it coincides with Pearson's correlation. Values in $[-1, +1]$; the higher, the more the candidate follows the reference.
2. **Spearman's rho**: non-parametric rank correlation over the epochs, robust to monotonic non-linear transformations and outliers.
3. **Normalized Euclidean distance**:
   $$d_{\text{euc}} = \frac{\|\mathbf{x} - \mathbf{y}\|_2}{\sqrt{2M}}$$
   The lower, the closer the values.
4. **Normalized Dynamic Time Warping (DTW)**: FastDTW distance, which allows small time shifts, normalized by the series length. If the computation fails the cell is NaN, never another distance.

**Within-subject ranks.** Within each target (among its $K$ candidates) every measure gets a rank:

- similarities (`cosine`, `spearman_rho`): $\text{rank} = \text{rankdata}(-\text{score})$ (**rank 1 = highest value**);
- distances (`euclidean`, `dtw`): $\text{rank} = \text{rankdata}(\text{score})$ (**rank 1 = smallest distance**).

**Output: `RESULTS/validation/per_subject.xlsx`**

- one sheet per subject (`subXXX`): 19 rows (the pairs), the raw values of the 4 measures and their 4 ranks (`rank_cosine`, ...);
- `summary_stats`: group summary with mean and median of the raw values and of the ranks of each pair;
- `legend`: glossary and conventions.

### Option 3: global evaluation (`run_global_evaluation`)

Chooses the winning candidate of every target from the active measure (cosine similarity). For each target the global mean rank of each candidate is computed over the $N$ subjects:
$$\bar{R}_c = \frac{1}{N} \sum_{i=1}^N \text{rank}_{i,c}$$
The candidate with the **lowest mean rank** is **B\*** (the series systematically closest to the target). Ties are broken by the highest mean cosine.

**Output: `RESULTS/validation/global.xlsx`**

- `closest`: one row per target (5 rows):
  - `b_star_rank`: B\*, the candidate with the lowest mean rank;
  - `mean_cosine`, `global_mean_rank`: its mean cosine and its mean rank;
  - `b_star_mean`: the candidate with the highest mean cosine, and `rank_vs_mean_diverge` (True when it is not B\*, a sign that a few subjects weigh much on the mean);
  - `second`: the runner-up, `delta_mean_vs_second` (gap of the mean cosine from it) and `n_b_star_better_vs_second` (subjects in which B\* has a higher cosine than the runner-up);
- `legend`: how to read the columns.

### Option 4: questionnaires (`run_questionnaire_summary`)

Reads the CSV files in `RECORDS/forms/` (demographics, NASA-TLX, SUS), computes the scores (NASA-TLX weighted workload, SUS score and adjective rating) and writes `RESULTS/forms_summary.xlsx`, one sheet per questionnaire (`demographics`, `nasatlx`, `sus`). No plot is written.

### Option 5: NextMind settings (`run_nextmind_settings_summary`)

Reads the NextMind parameters chosen by every subject and writes `RESULTS/nextmind_settings.xlsx`: the settings of each subject and the frequency distribution of every parameter (count and percentage), also printed in the terminal.

### Performance data (`run_performance_summary`)

Reads the raw CSVs in `RECORDS` of every subject in `RESULTS` and writes `RESULTS/performances.xlsx`. No EEG value is used. Every sheet ends with Mean, Std, Min, Max and N.

- `subj_cognitive_tests`: one row per subject. For SART, Stroop and Arithmetic: mean and standard deviation of the response time (answered trials only), correct answers, errors (wrong answer), timeouts (no answer) and accuracy (% of correct answers over all the trials).
- `subj_calibration_mean`: one row per subject, mean over its NextMind calibrations (every session weighs the same): trials, successes (`maxConfidence` >= 0.999) per session and in total, success rate, mean `maxConfidence`, seconds from the onset of a successful trial to its maximum confidence.
- `subj_visechallenge`: one row per subject and Vise Challenge session: actions, task duration (time spent in the actions), mean action duration, correct and wrong selections, mean seconds between two correct selections (the first one from the onset of the action).

---

## 5. Glossary

### EEG biomarkers

All the `.avg` values are the mean of the two temporal channels (T7, T8). Band edges as in `modules/CONSTANTS.py`.

- `band.theta.avg`: theta power (4–7 Hz). Associated with cognitive load and working memory.
- `band.alpha.avg`: alpha power (8–12 Hz). Associated with relaxed wakefulness and cortical inhibition.
- `band.beta.avg`: whole beta power (12–25 Hz). Canonical marker of cortical activation and stress.
- `band.betal.avg`: low beta power (12–16 Hz).
- `band.betah.avg`: high beta power (16–25 Hz). Highly reactive to alertness and acute stress.
- `ratio.bar.avg`: Beta/Alpha ratio (betaH / alpha). Marker of stress and vigilance.
- `ratio.tli.avg`: Task Load Index (theta / alpha). Marker of cognitive load.
- `ratio.ei.avg`: Engagement Index (betaH / (alpha + theta)). Marker of attentional engagement.
- `ratio.btr.avg`: Beta/Theta ratio (betaH / theta). Marker of selective attention and focus.

### Targets

- `tsc.stew`: continuous workload probability predicted by TSception trained on STEW.
- `tsc.msd`: continuous stress probability predicted by TSception trained on MSD.
- `pm.stress.scaled`: Emotiv PM stress index (scaled 0–1).
- `pm.attention.scaled`: Emotiv PM attention/focus index (scaled 0–1).
- `stress_combined`: composite score $(score_{\text{pm}} + score_{\text{msd}}) / 2$.
