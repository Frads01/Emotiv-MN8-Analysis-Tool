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

Cognitive load, stress and attention are later summarized by one winning biomarker each: the B* of `tsc.stew` (CL), `stress_combined` (CS) and `pm.attention.scaled` (AT).

---

## 3. Menu and command line

```bash
python VALIDATION.py                                  # interactive menu
python VALIDATION.py --mode <1-12> [--non-interactive]
python VALIDATION.py --mode 10 --subject Sub146 [Sub147 ...|all] [--no-plots]
python VALIDATION.py --mode 1 --show-norm | --raw
```

| Option | Function | Output |
| :--- | :--- | :--- |
| 1 | Comparison curves (Tkinter GUI) | — |
| 2 | Per-subject evaluation (`run_subject_evaluation`) | `RESULTS/validation/per_subject.xlsx` |
| 3 | Global evaluation (`run_global_evaluation`) | `RESULTS/validation/global.xlsx` |
| 4 | Options 2 + 3 in sequence | both files |
| 5 | Summary of changes/trends (`run_variation_evaluation`, then `run_trends_summary`) | `RESULTS/<sub>/variations.xlsx`, `RESULTS/variation_summary.xlsx`, `RESULTS/variation_summary_sound.xlsx`, `RESULTS/trends.xlsx` |
| 6 | Summary plots (GUI and PDF export) | `RESULTS/plots/*.pdf` |
| 7 | Questionnaire data (demographics, NASA-TLX, SUS, GEQ) | `RESULTS/forms_summary.xlsx` and PDFs in `RESULTS/plots/forms/` |
| 8 | NextMind settings summary | `RESULTS/nextmind_settings.*` |
| 9 | Subject summary | `RESULTS/subject_summary.xlsx` |
| 10 | Single-subject summary | `RESULTS/SINGLE_SUMMARY/<SubXXX>/` |
| 11 | Full validation: options 2, 3, 5 (with 12), 6 (headless PDF export), 7, 8 and 9, in sequence | the files of those options |
| 12 | Trends workbook (`run_trends_summary`; option 5 writes it too) | `RESULTS/trends.xlsx` |

Options that need the output of a previous one (e.g. 5 needs `global.xlsx`) run it automatically when it is missing.

```mermaid
flowchart TD
    Raw[EEG, PM and TSception data] --> Op2[Option 2: run_subject_evaluation]
    Op2 --> PerSub[per_subject.xlsx]
    PerSub --> Op3[Option 3: run_global_evaluation]
    Op3 --> Global[global.xlsx: closest B*, Wilcoxon, Friedman]
    Global --> Op5[Option 5: run_variation_evaluation]
    Op5 --> RepSub[RESULTS/sub/variations.xlsx]
    Op5 --> RepGrp[RESULTS/variation_summary.xlsx]
    RepGrp --> Op6[Option 6: summary plots]
    Global --> Op10[Option 10: single-subject summary]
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

### Option 3: global inferential evaluation (`run_global_evaluation`)

Group-level inference based on the active measure (cosine similarity).

1. **Winning candidate B\*.** For each target the global mean rank of each candidate is computed over the $N$ subjects:
   $$\bar{R}_c = \frac{1}{N} \sum_{i=1}^N \text{rank}_{i,c}$$
   The candidate with the **lowest mean rank** is **B\*** (the series systematically closest to the target). Ties are broken by the highest mean cosine.
2. **Friedman omnibus test.** Non-parametric repeated-measures test of whether the $K$ candidates of a target differ globally: statistic $Q$, $df = K - 1$, $p_{\text{friedman}}$, and Kendall's $W$ as effect size (0 to 1).
3. **Paired Wilcoxon signed-rank post-hoc tests (B\* vs each competitor).** For each competitor $c \neq B^*$ the within-subject differences are
   $$d_i = \text{score}_{B^*, i} - \text{score}_{c, i}$$
   - exact two-sided Wilcoxon test (normal approximation if the exact one is not applicable), with the rank-biserial correlation as effect size;
   - diagnostics on the right of the sheet: Fisher skewness $g_1$ of $d_i$ and the exact two-sided binomial sign test $p_{\text{sign}}$, robust to violations of the symmetry assumption;
   - **Holm–Bonferroni correction** over the competitors of the target:
     $$p_{\text{holm}, (j)} = \min\left(1, \, (M - j + 1) \cdot p_{(j)}\right)$$
   Tests that could not be run are shown as `N/D` and left out of the correction.
4. **Final status (`final_status`):**
   - `closest group` if $p_{\text{holm}} \ge 0.05$: the difference from B\* is not statistically distinguishable, so the competitor performs comparably;
   - `farther` if $p_{\text{holm}} < 0.05$ (B\* is clearly better); `farther (median_d <= 0 anomaly)` flags a significant result whose median difference is not positive;
   - `test non eseguito` (test not run) when the p-value is missing.

**Output: `RESULTS/validation/global.xlsx`**

- `closest`: the 5 targets with B\*, mean score, global mean rank, gap from the second best and the size of the closest group (`n_in_closest_group`);
- `wilcoxon`: every B\* vs competitor comparison with raw p, Holm p and `final_status`, plus a summary sub-table (`b_star_status`: clear winner or closest group);
- `friedman`: every candidate ordered by mean rank, with $Q$, $p$ and Kendall's $W$;
- `legend`: how to read the results.

### Option 5: summary of changes/trends (`run_variation_evaluation`)

Extracts the physiological and behavioral values per experimental task and aggregates them at group level, using the three winning biomarkers (CL, CS, AT) of `global.xlsx`.

- **`RESULTS/<sub>/variations.xlsx`**: one workbook per subject.
- **`RESULTS/variation_summary.xlsx`**: the same tables aggregated over the sessions of all the subjects. Continuous metrics are pooled with the law of total variance (mean weighted by the epochs of each session, std = within-session + between-session variance); counts use the mean and sample std across sessions. N is the number of sessions with a value.

The subject tables have the columns `Metric` | `Mean` | `Std` | `Median` | `IQR` | `Min` | `Max` (a hidden column D holds `N`): the four distribution columns describe the same EEG windows or trials as the mean, and are N/A for the metrics that are one number per session (counts). In the group file the calibration, Vise and sound sheets put their tables side by side: `Metric`, then one `Mean` | `Std` | `N` | `Median` | `IQR` | `Min` | `Max` column group per session or sound, with the group header `<name> (sessions: n, subjects: k)`; there, and in `cognitive_task`, `Median` … `Max` describe the session medians of the column, the values of the group box plots.

| Sheet | Time window | Content |
| :--- | :--- | :--- |
| `baseline` (subject only) | `[timestamp, timestamp + duration]` of the closed-eyes baseline marker | the winning biomarkers. Not written in the group file: it is close to 0 by construction |
| `cognitive_task` | the interval of each test, one section per task (`Task: SART`, `Task: Stroop`, `Task: Arithmetic`) | biomarkers, `reactionTime`, correct, error and timeout responses |
| `calibration_N` (subject) | the calibration interval, plus one table per trial | biomarkers, `diff_onset_maxconf_sec` (latency between stimulus onset and max confidence), `maxConfidence_success_count` (trials that reached confidence 1) |
| `calibration` (group) | as `calibration_N`; column groups `CalibrationMean` \| `Calibration 1` \| `Calibration 2` \| ... | every calibration session of every subject, then the N-th session of the subjects that have one (subjects of `IGNORE_RECORDINGS` excluded) |
| `visechallenge_N` (subject) | the assembly interval (`Global`) and each action (`Action: ...`: Explode Vise, Assemble Left/Center/Right) | biomarkers, correct and wrong selections, `action_duration`, `correct_selection_interval` |
| `visechallenge` (group) | as `visechallenge_N`; column groups `ViseChallengeMean` \| `Vise Task 1` \| `Vise Task 2` \| ... in every section | every Vise session of every subject, then the Vise sessions of each condition (subjects of `IGNORE_RECORDINGS` excluded) |
| `nextmind_transitions` (group) | consecutive NextMind sessions of each subject, in three tables one under the other: `Calibration → Calibration` (column groups `Calibration 1 → Calibration 2` \| ...), `Last calibration → Vise Task` and `Vise Task → Vise Task`; each group has `Mean` \| `Std` \| `N` \| `p` | change of every metric from one session to the next (see below) |
| `calibration_sound` (file `variation_summary_sound.xlsx`) | as `calibration`; column groups `No sound` \| `Ambient` \| `Office` | the calibration sessions with each background sound |
| `vise_sound` (file `variation_summary_sound.xlsx`) | as `visechallenge`; column groups `No sound` \| `Ambient` \| `Office` | the Vise sessions with each background sound |

The last sheet of `variation_summary.xlsx` is `readme`: it says which sheet answers which question and explains in plain words every sheet, metric and calculation (what the CL/CS/AT value is, how `Mean`, `Std` and `N` are computed, which subjects are left out of which groups). In every sheet a dark band opens the table of a task, of an action or of a kind of transition, and a black vertical line separates two groups of columns.

The calibration and Vise sessions are detected dynamically from the `========` separators in `nextmind_calibration_results.csv` and `nextmind_results.csv`. Vise runs marked as aborted are excluded.

**`nextmind_transitions`.** It measures how each metric changes from one NextMind session to the next. The sessions of every subject run in the order `calibration_1` … `calibration_n`, `visechallenge_1`, `visechallenge_2` (checked on the interval markers of all the recordings), so the transitions are *Calibration i → Calibration i+1*, *Last calibration → Vise Task 1* (whatever the number of calibrations of the subject) and *Vise Task 1 → Vise Task 2*. For each subject the change is the session mean of the next session minus that of the previous one, for every metric the two sessions share: the three biomarkers always, the calibration or Vise metrics only between sessions of the same task. `Mean` and `Std` are the mean and the sample standard deviation of the changes over the subjects, `N` is the number of subjects, and `p` is the two-sided Wilcoxon signed-rank test of the changes against 0 (not corrected for multiple comparisons, N/A with fewer than two subjects). A positive `Mean` means the metric is higher in the later session. Each of the three tables lists only the metrics its sessions share, and a metric whose change is 0 for every subject (`correct_selections`: the task ends only when every selection is done) is left out.


The sound comparison is written to a workbook of its own, `variation_summary_sound.xlsx` (sheets `calibration_sound`, `vise_sound`, `readme`), only if at least one session has a background sound defined: the code is read from the `marker_value` column of the `NextmindCalibration` / `ViseChallenge` rows of `RECORDS/<rec>/*_intervalMarker.csv` (1 = no sound, 2 = ambient, 3 = office, 0 = not defined, set with `RECORDS/set_sound_background.py`); the n-th marker with a positive duration is session `calibration_n` / `visechallenge_n`. As in the `calibration` sheet, every session with a defined sound counts as one entry, here of its category; sessions with code 0 and the subjects of `IGNORE_RECORDINGS` are left out, so the sound columns can add up to fewer sessions than `CalibrationMean` / `ViseChallengeMean`.

### Option 6: summary plots

Box plots of the cognitive variations (CL, CS, AT), one per task, three boxes each:

- `1_cognitive_tasks.pdf`: the cognitive tasks (sart, stroop, arithmetic);
- `2_nextmind_tasks.pdf`: the nextmind tasks, calibration 1 … N and vise1;
- `3_vise1_actions.pdf`: the actions of vise1 (Explode Vise, Assemble Left / Center / Right).

Each value of a box is a subject: the median of the windows of CL, CS or AT the subject recorded during that task (`variation_evaluation.collect_subject_samples`, the same windows as `variations.xlsx`). Calibration n collects the subjects who did an n-th calibration, so its `n` under the axis label can be smaller than the group. The subjects of `IGNORE_RECORDINGS` are left out of every box. The box spans the first to third quartile, the line and the number above it are the median of the subjects, the whiskers reach the last value within 1.5 IQR and the dots are the values beyond. `SummaryPlotsApp` shows the same figures, one tab each, with editable titles and PDF export; the headless export writes them to `RESULTS/plots/`.

The behavioral metrics (reaction times, counts, time to max confidence, action durations, selection intervals) are not plotted: they stay in the tables of the report. The plots of the background sound, of the transitions between nextmind tasks and of the assembly phase differences are in `LEGACY/removed_2026-11-19/`.

### Options 7–9

- **7, questionnaires**: reads the CSV files in `RECORDS/forms/` (demographics, NASA-TLX, SUS, optional GEQ), computes the scores (NASA-TLX weighted workload, SUS score and adjective rating, GEQ components) and writes `RESULTS/forms_summary.xlsx` plus PDF charts in `RESULTS/plots/forms/`.
- **8, NextMind settings**: frequency distribution of the NextMind parameters chosen by the subjects.
- **9, subject summary** (`RESULTS/subject_summary.xlsx`): one workbook with a row per subject (or per subject and session) in each sheet, followed by the mean, std, min, max and N of the rows. A black vertical line separates the groups of columns (one test from the next, the performance from the biomarkers) and a horizontal one separates the subjects that have more than one row:
  - `cognitive_tests`: response times, correct/error/timeout counts, accuracy and CL/CS/AT variations of SART, Stroop and Arithmetic;
  - `calibration` and `calibration_mean`: trials, `maxConfidence` successes, mean `maxConfidence`, onset-to-maxConfidence time and CL/CS/AT variations of every calibration session, and averaged over the sessions of each subject (with the number of sessions and the total successes);
  - `visechallenge` and `visechallenge_mean`: duration, selections and CL/CS/AT variations per session and averaged per subject;
  - `sus`: the ten SUS answers of every subject read from `RECORDS/forms/*SUS*.csv`, the positive and negative scores, the SUS score, its adjective rating and z-score; the rows under the table give the mean answer per item and the item texts follow;
  - `readme` (last sheet): which sheet answers which question, and what every column and calculation means, including the definition of the CL/CS/AT `Δ%` (mean level of the task with respect to the baseline, not a slope).

  The workbook holds values only: it computes no statistical test.

  `tools/verify_summary.py` recomputes the behavioural values of this workbook and the group means of `variation_summary.xlsx` straight from the CSV files in `RECORDS/`, without importing the project modules, and reports every difference.

### Option 10: single-subject summary

Collects, for one subject, everything the options above produce at group level and writes it to `RESULTS/SINGLE_SUMMARY/<SubXXX>/`. Several subjects can be done in one run: list them after `--subject` (`Sub146 Sub147`, `146`, a folder name, or `all` for every subject in `RESULTS/`), or, at the menu prompt, enter positions as in PLOTTER (`1,4,7`, `2-5`, `all`). A subject that fails does not stop the others; the subjects that failed are listed at the end.

```
single_summary.xlsx      info, metrics, metrics_vs_group, variation tables, forms,
                         nextmind_settings, cohort_position, legend
plots/                   the box plots of option 6, drawn on this subject only (PDF)
extremes_position.txt    where the subject sits in the cohort
```

The plots of `plots/` have the same names and layout as `RESULTS/plots/` (option 6), but each box is drawn from the windows the subject recorded during the task (`variation_evaluation.collect_subject_samples`), with one box per calibration of the subject.

Data is read back from the files of the global options (regenerated if missing), so the single-subject figures match the group reports. B\*, Wilcoxon and Friedman are cohort-level by definition and always come from `global.xlsx`.

### Option 11: full validation

Runs on its own the validation part of `ANALYSIS_MULTI+STATS.py`, i.e. everything after the batch analysis, on the subjects already in `RESULTS/`: option 2, option 3, option 5 (with `trends.xlsx`), the headless export of option 6, option 7, option 8 and option 9, in this order. Left out: option 1 (an interactive window) and option 10 (one subject at a time, run from the menu when needed). Each phase is timed and isolated (an error or warning is reported and the next phase still runs), and a final table lists the outcome of every phase. Both entry points use `modules/validation/full_run.py`, so they always run the same phases.

```bash
python VALIDATION.py --mode 11 --non-interactive
```

### Option 12: trends workbook (`run_trends_summary`)

`RESULTS/trends.xlsx` (`modules/validation/trends_summary.py`; option 5 writes it too, after `variation_summary.xlsx`). How the three winning biomarkers change during each task and from the calibration to the assembly. Each sheet opens with a few lines that explain it.

| Sheet | One row per | Content |
| :--- | :--- | :--- |
| `subject_task_trends` | subject and task (cognitive tests, every calibration, every Vise session) | the class of the time course of CL, CS and AT inside the task, the fitted change from start to end and the p-value that decides the class |
| `subject_cognitive_trends` | subject and cognitive test (Stroop, SART, Arithmetic) | the level of CL, CS and AT in the test (mean Δ% of `variations.xlsx`) and what each one does during the test: class, fitted change from start to end, p-value |
| `group_cognitive_trends` | cognitive test and biomarker | how many subjects show each class (description), median level, then the group test: median change from start to end, subjects that fall / rise, Wilcoxon signed-rank test of the changes against 0, Holm over the three biomarkers of the test. Every subject is kept |
| `subject_calib_to_vise` | subject and biomarker | the mean Δ% of every calibration, of all the calibrations (each one weighs the same, as `calibration_mean` of `subject_summary.xlsx`), of Vise Task 1 and of Vise Task 2; then the change (Vise level minus calibration level) for `Calibration 1 → Vise Task 1`, `Calibrations mean → Vise Task 1`, `Calibration 1 → Vise Task 2`, `Calibrations mean → Vise Task 2` |
| `group_calib_to_vise` | comparison and biomarker | the test over the subjects of the changes of the previous sheet |
| `subject_vise_actions` | subject, Vise session and biomarker | the level of each action, in order (Explode, Left, Center, Right): the assembly action by action, an alternative to its row in `subject_task_trends` (10 equal pieces of time); `Explode windows` is the number of EEG windows of Explode |

**Trend inside a task.** `modules/validation/task_trends.py` classifies the time course with the classifier of the single-subject plots (`modules/plotter/trend.py`): the windows of the task (the same as `variations.xlsx`) are split into 10 blocks, the block medians are fitted with a line and a parabola; rising / falling = significant slope (p < 0.05) and a change of at least 5 points, rises-then-falls / falls-then-rises = significant bend with the turning point between 20% and 80% of the task and both arms of at least 5 points, flat otherwise, `n/a` with fewer than 30 windows. The class of a subject depends on the windows of that subject only and is a DESCRIPTION: the windows overlap by 87.5%, so neighbouring block medians are alike and the p-value of one subject comes out smaller than it should; no multiple-test correction is applied. A short session (a calibration lasts about 70 s) has little data, so `flat` there means that no trend could be shown.

**Cognitive tests.** `group_cognitive_trends` uses the change from start to end of every subject (the same of `subject_cognitive_trends`) as one number per subject, with the same test and correction as the calibration-to-Vise sheets (below). Note: in the recordings of Sub127 (Sub128) and Sub139 the SART marker appears twice, the second time after Arithmetic. The pipeline uses the last one, which is the right one (confirmed on 18 November 2026); this is why their folders are `2_arithmetic`, `3_sart`. The test order of the protocol is always Stroop, SART, Arithmetic.

**EEG windows of the actions.** The level of an action of the Vise Challenge (the `Action:` tables of `variations.xlsx`, the per-action tables of `variation_summary.xlsx`, the action plots and the sheet `subject_vise_actions` of `trends.xlsx`) uses only the EEG windows (4 s, `EPOCH_SEC`) that lie entirely inside the action, from `onsetTime` to `responseTime` of `nextmind_results.csv`. Between two actions there is a fixed pause (3.56 s after Explode, 2.16 s after Left and Center): a window that started near the end of an action would carry it. Explode Vise lasts about 3.4 s (median; 2.3–10.9 s), less than one window: it keeps the window that starts at its onset, mostly Explode then the pause, never Left; in 26 sessions out of 36 that is its only window. The whole tasks (`Global`, cognitive tests, calibrations) keep the rule "the windows that start inside the interval": their files hold only windows entirely inside the task (`MAIN.py`).

**Calibration → Vise.** The levels are the mean Δ% of the whole sessions, read from `variations.xlsx`. In `group_calib_to_vise` each subject gives one number per comparison and biomarker, its change; the two-sided Wilcoxon signed-rank test checks whether the changes tend to one side of 0. It needs at least 6 subjects (`MIN_WILCOXON_SUBJECTS`: with 5 the p-value cannot go below 0.0625). The changes are rounded to 8 decimals first, so two changes of the same size (the levels have two decimals) count as a tie. The three p-values of a comparison (CL, CS, AT) are corrected together with Holm; `Group result` is higher / lower (sign of the median change) when the corrected p is below 0.05. The subjects of `IGNORE_RECORDINGS` are left out of the group test only.

```bash
python VALIDATION.py --mode 12 --non-interactive
```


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

### Behavioral and BCI parameters

- `reactionTime`: time (s) between stimulus onset (or action start) and the response.
- correct / error / timeout responses: counts of correct answers, wrong answers and stimuli left unanswered within the time limit.
- `effectiveOnsetTime`: Unix time when the NextMind calibration stimulus actually became visible.
- `maxConfidenceTime`: Unix time when the NextMind decoder reached its maximum confidence.
- `diff_onset_maxconf_sec`: $|effectiveOnsetTime - maxConfidenceTime|$ in seconds, the BCI activation latency of the neurotag.
- `maxConfidence`: maximum confidence reached by the decoder in a trial (0 to 1; $1.0$ = neurotag activated).
- `maxConfidence_success_count`: number of calibration trials in which the neurotag was activated.
- `selectionTriggers`: JSON array of the selection events of a Vise Challenge action; used to compute the correct and wrong selections and `correct_selection_interval` (mean time between consecutive correct selections).
- `action_duration`: duration (s) of a Vise Challenge action.
