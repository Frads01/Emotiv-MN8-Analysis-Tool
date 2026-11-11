"""
modules.evaluation.analyses
===========================
The analyses of ``EVALUATION.py``. Each function returns a list of
``(title, DataFrame)`` tables, written by :mod:`.report` to one sheet each.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .data import COGNITIVE_TESTS, EEG_TASKS, METRIC_CODES
from .stats import (
    center_distance, correlation_family, kruskal_test, paired_test, percentile_in,
    select_cases, spearman, two_group_test,
)

__all__ = ["EvaluationConfig", "ANALYSES"]


@dataclass
class EvaluationConfig:
    """Settings of one evaluation run (all overridable from the command line)."""
    #: ``first`` = Vise session 1 only, ``mean`` = mean of the Vise sessions.
    vise: str = "first"
    #: ``duration`` = average case closest to the mean Vise duration;
    #: ``multivariate`` = closest to the mean of ``average_features``.
    average_method: str = "duration"
    average_features: tuple = ("Vise duration (s)", "Vise wrong selections", "Calibrations",
                               "Last calibration success (%)", "Last calibration onset→maxConf (s)")
    #: Subjects added to the case comparison and EEG profiles (e.g. discordant SUS).
    extra_subjects: tuple = ("Sub147", "Sub146")
    #: Restrict the whole evaluation to these subjects (empty = all).
    subjects: tuple = ()
    vise_targets: int = 4
    calibration_targets: int = 3
    success_threshold: float = 0.999
    #: Below this calibration success (% of all trials) a subject is "BCI-inefficient".
    bci_inefficiency_pct: float = 50.0
    #: |z| from which a subject is dropped in the robustness column of the correlations.
    outlier_z: float = 2.0
    #: Drop calibration trial 0, whose maxConfidence is ~0.99 in almost every session (artifact).
    drop_first_trial: bool = True
    n_bins: int = 10
    cases: dict = field(default_factory=dict)


DUR = "Vise duration (s)"

NEXTMIND_VARS = ["Vise duration (s)", "Vise wrong selections", "Vise ITR (bit/min)", "Calibrations",
                 "First calibration success (%)", "Calibration success, all trials (%)",
                 "Calibration failed trials", "Last calibration success (%)",
                 "Last calibration mean maxConfidence", "Last calibration onset→maxConf (s)",
                 "Last calibration ITR (bit/min)"]
EEG_VARS = [f"Vise {m} Δ%" for m in METRIC_CODES] + [f"Last calibration {m} Δ%" for m in METRIC_CODES]
COG_VARS = [f"{t} {k}" for t in COGNITIVE_TESTS for k in ("RT (s)", "errors")]
DEMO_VARS = ["Age", "Knows BCI", "Used BCI", "Visual defect", "In-ear headphones use (0-4)",
             "Setting scale level", "Setting distance level"]


def _present(df, cols):
    return [c for c in cols if c in df.columns]


# =============================================================================
def case_selection(df, cfg):
    """Worst / average / best subject and the alternatives for the average."""
    feats = _present(df, cfg.average_features)
    cases = select_cases(df, DUR, cfg.average_method, feats)
    extras = [s for s in cfg.extra_subjects if s in df.index and s not in cases.values()]
    cfg.cases = {**cases, **{f"extra {i + 1}": s for i, s in enumerate(extras)}}

    dur = df[DUR]
    cand = pd.DataFrame({
        f"|{DUR} - mean|": (dur - dur.mean()).abs(),
        f"|{DUR} - median|": (dur - dur.median()).abs(),
        "distance from mean (multivariate)": center_distance(df, feats, "mean"),
        "distance from median (multivariate)": center_distance(df, feats, "median"),
    }).sort_values(f"|{DUR} - mean|")
    sel = pd.DataFrame([{"role": r, "subject": s, DUR: df.loc[s, DUR], "SUS": df.loc[s, "SUS"]}
                        for r, s in cfg.cases.items()])
    note = pd.DataFrame({"setting": ["Vise sessions", "average case method", "multivariate features",
                                     f"cohort mean / median {DUR}"],
                         "value": [cfg.vise, cfg.average_method, ", ".join(feats),
                                   f"{dur.mean():.2f} / {dur.median():.2f}"]})
    return [("Selected cases", sel), ("Settings", note), ("Average-case candidates (z-scored distances)", cand.round(3).reset_index())]


def case_comparison(df, cfg):
    """The selected subjects side by side, with the cohort and the differences."""
    cols = _present(df, NEXTMIND_VARS + EEG_VARS + ["SUS", "SUS usable", "SUS learnable"] + COG_VARS)
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    tab = pd.DataFrame(index=cols)
    for role, s in cfg.cases.items():
        tab[f"{role} ({s})"] = num.loc[s]
    tab["cohort mean"], tab["cohort median"], tab["cohort std"] = num.mean(), num.median(), num.std()
    c = cfg.cases
    diff = pd.DataFrame(index=cols)
    for a, b in (("worst", "average"), ("best", "average"), ("worst", "best")):
        diff[f"{a} - {b}"] = num.loc[c[a]] - num.loc[c[b]]
        diff[f"{a} / {b}"] = num.loc[c[a]] / num.loc[c[b]].replace(0, np.nan)
    pct = pd.DataFrame({f"{r} ({s})": [percentile_in(num[col], num.loc[s, col]) for col in cols]
                        for r, s in cfg.cases.items()}, index=cols)
    return [("Values", tab.reset_index(names="variable")),
            ("Pairwise differences and ratios", diff.reset_index(names="variable")),
            ("Percentile in the cohort", pct.reset_index(names="variable"))]


def correlations(df, cfg):
    """Spearman families, each corrected with Holm and FDR."""
    # The ITRs are derived from duration and success: left out of the families
    # (they would only repeat those variables), reported in the ``itr`` sheet.
    predictors = [c for c in _present(df, NEXTMIND_VARS + EEG_VARS + COG_VARS) if "ITR" not in c]
    fams = [("A: SUS vs all", "SUS", predictors),
            ("B: Vise duration vs all", DUR, predictors),
            ("C: SUS usable vs NextMind", "SUS usable", [c for c in _present(df, NEXTMIND_VARS + EEG_VARS[:3]) if "ITR" not in c]),
            ("D: SUS learnable vs NextMind", "SUS learnable", [c for c in _present(df, NEXTMIND_VARS + EEG_VARS[:3]) if "ITR" not in c])]
    out = [(f"Family {name} ({target})", correlation_family(df, target, preds, name, cfg.outlier_z))
           for name, target, preds in fams if target in df]
    items = [c for c in df.columns if c.startswith("SUS item")]
    for target in ("Calibrations", DUR):
        out.append((f"Family E: SUS items vs {target}",
                    correlation_family(df, target, items, f"E: items vs {target}", cfg.outlier_z)))
    return out


def sound_effect(vise, cfg):
    """Vise session 1 vs 2, grouped by the pair of background sounds."""
    v = vise.copy()
    v["n"] = v["Session"].str.extract(r"(\d+)$").astype(float)
    v1, v2 = v[v.n == 1].set_index("Subject"), v[v.n == 2].set_index("Subject")
    both = v1.index.intersection(v2.index)
    if cfg.subjects:
        both = both.intersection(list(cfg.subjects))
    pair = (v1.loc[both, "Sound"].astype(str) + " → " + v2.loc[both, "Sound"].astype(str))
    metrics = [("Task duration (s)", "Task duration (s)"), ("Wrong selections", "Wrong selections")] + \
              [(f"{m} Δ%", next(c for c in v.columns if str(c).startswith(f"{m} Δ%"))) for m in METRIC_CODES]
    rows = []
    for p, subs in pair.groupby(pair).groups.items():
        for label, col in metrics:
            a = pd.to_numeric(v1.loc[subs, col], errors="coerce")
            b = pd.to_numeric(v2.loc[subs, col], errors="coerce")
            rows.append({"sounds (Vise 1 → Vise 2)": p, "N": len(subs), "metric": label,
                         "median Vise 1": a.median(), "median Vise 2": b.median(),
                         "median diff (2 - 1)": (b - a).median(), "mean diff (2 - 1)": (b - a).mean(),
                         "N Vise 2 > Vise 1": int((b > a).sum()), "p Wilcoxon": paired_test(a, b)})
    note = pd.DataFrame({"note": [
        "The order of the sounds is fixed, so a difference can also be practice (learning).",
        "The EEG metrics (CL/CS/AT) are the ones to read for a sound effect."]})
    return [("Vise 1 vs Vise 2 by sound pair", pd.DataFrame(rows)), ("Notes", note)]


def itr(df, cfg):
    cols = _present(df, [DUR, "Vise wrong selections", "Vise ITR (bit/min)", "Last calibration success (%)",
                         "Last calibration ITR (bit/min)", "SUS", "SUS usable", "SUS learnable"])
    tab = df[cols].sort_values("Vise ITR (bit/min)", ascending=False).reset_index()
    corr = pd.DataFrame([{"x": x, "y": y, **dict(zip(("N", "rho", "p"), spearman(df[x], df[y])))}
                         for x in _present(df, ["Vise ITR (bit/min)", "Last calibration ITR (bit/min)"])
                         for y in _present(df, ["SUS", "SUS usable", "SUS learnable", "Vise ITR (bit/min)"]) if x != y])
    note = pd.DataFrame({"note": [f"Wolpaw ITR. Vise: N = {cfg.vise_targets} targets, accuracy = correct / all selections, "
                                  "time = task duration.",
                                  f"Calibration: N = {cfg.calibration_targets} positions, accuracy = success rate of the "
                                  "last calibration, time = mean interval between trial onsets."]})
    return [("ITR per subject", tab), ("Correlations", corr), ("Definition", note)]


def sus_subscales(df, cfg):
    if "SUS usable" not in df:
        return [("SUS sub-scales", pd.DataFrame({"note": ["SUS item answers not available"]}))]
    tab = df[["SUS", "SUS usable", "SUS learnable", "SUS item 4", "SUS item 10", "Calibrations", DUR]].sort_values("SUS").reset_index()
    desc = df[["SUS", "SUS usable", "SUS learnable"]].describe().T.reset_index(names="scale")
    rows = []
    for sc in ("SUS", "SUS usable", "SUS learnable"):
        a, b = df[df.Calibrations == 1][sc], df[df.Calibrations > 1][sc]
        rows.append({"scale": sc, "1 calibration N": len(a), "median": a.median(), "mean": a.mean(),
                     ">1 calibrations N": len(b), "median ": b.median(), "mean ": b.mean(),
                     "p Mann-Whitney": two_group_test(a, b)})
    test = pd.DataFrame([{"test": "usable vs learnable (Wilcoxon)", "p": paired_test(df["SUS usable"], df["SUS learnable"])},
                         {"test": "usable ~ learnable (Spearman rho)", "p": spearman(df["SUS usable"], df["SUS learnable"])[2],
                          "rho": spearman(df["SUS usable"], df["SUS learnable"])[1]}])
    return [("Scores (Lewis & Sauro: usable = items 1,2,3,5,6,7,8,9; learnable = items 4,10)", tab),
            ("Descriptives", desc), ("By number of calibrations", pd.DataFrame(rows)), ("Tests", test)]


def performance_groups(df, cfg):
    g = df.copy()
    g["Vise tertile"] = pd.qcut(g[DUR].rank(method="first"), 3, labels=["fast", "medium", "slow"])
    g["BCI efficiency"] = np.where(g["Calibration success, all trials (%)"] < cfg.bci_inefficiency_pct,
                                   "inefficient", "efficient")
    members = g[[DUR, "Vise tertile", "Calibration success, all trials (%)", "BCI efficiency", "SUS"]].sort_values(DUR).reset_index()
    vars_ = _present(g, ["SUS", "SUS usable", "SUS learnable"] + NEXTMIND_VARS + EEG_VARS + COG_VARS
                     + [f"{t} {m} Δ%" for t in COGNITIVE_TESTS for m in METRIC_CODES])
    rows = []
    for v in vars_:
        x = pd.to_numeric(g[v], errors="coerce")
        tert = [x[g["Vise tertile"] == k] for k in ("fast", "medium", "slow")]
        eff, ineff = x[g["BCI efficiency"] == "efficient"], x[g["BCI efficiency"] == "inefficient"]
        rows.append({"variable": v, "fast": tert[0].median(), "medium": tert[1].median(), "slow": tert[2].median(),
                     "p Kruskal-Wallis": kruskal_test(tert), "efficient": eff.median(), "inefficient": ineff.median(),
                     "p Mann-Whitney": two_group_test(eff, ineff)})
    cross = pd.crosstab(g["Vise tertile"], g["BCI efficiency"]).reset_index()
    note = pd.DataFrame({"note": [f"Medians per group. BCI-inefficient = calibration success over all trials < {cfg.bci_inefficiency_pct:g}%.",
                                  f"{len(rows)} tests per column, not corrected: read only the strong ones."]})
    return [("Members", members), ("Group medians and tests", pd.DataFrame(rows)), ("Tertile x efficiency", cross), ("Notes", note)]


def calibration_curve(trials, df, cfg):
    if trials.empty:
        return [("Calibration curve", pd.DataFrame({"note": ["no calibration trials found"]}))]
    t = trials[trials.Subject.isin(df.index)].copy()
    per_trial = t.groupby("trialIndex")[["maxConfidence", "success"]].mean().T.reset_index(names="trial")
    if cfg.drop_first_trial:
        t = t[t.trialIndex > 0]
    keys = ["Subject", "calibration"]
    rho = t.groupby(keys).apply(lambda d: spearman(d.trialIndex, d.maxConfidence)[1], include_groups=False).dropna()
    t["block"] = pd.cut(t.trialIndex, [-1, 4, 8, 99], labels=["trials 1-4", "trials 5-8", "trials 9+"])
    rows = [{"test": "rho(trial, maxConfidence) per session > 0", "value": f"median {rho.median():.3f}, "
             f"{(rho > 0).sum()}/{len(rho)} positive", "p": stats.wilcoxon(rho).pvalue if len(rho) > 1 else np.nan}]
    blocks = []
    for label, sub in (("all sessions", t), ("first calibration", t[t.calibration == 1]),
                       ("later calibrations", t[t.calibration > 1])):
        for v in ("maxConfidence", "success"):
            b = sub.groupby(keys + ["block"], observed=True)[v].mean().unstack().dropna()
            p = stats.friedmanchisquare(*[b[c] for c in b.columns]).pvalue if len(b) > 1 and b.shape[1] > 2 else np.nan
            blocks.append({"sessions": label, "N sessions": len(b), "variable": v,
                           **b.mean().round(3).to_dict(), "p Friedman": p})
    pos = t.groupby(keys + ["targetPosition"])["success"].mean().unstack().dropna()
    rows.append({"test": "success by target position", "value": str(pos.mean().round(3).to_dict()),
                 "p": stats.friedmanchisquare(*[pos[c] for c in pos.columns]).pvalue if len(pos) > 1 else np.nan})
    fl = t.groupby(keys).maxConfidence.mean().unstack()
    fl = fl[fl.notna().sum(axis=1) > 1]
    if len(fl) > 1:
        last = fl.apply(lambda r: r.dropna().iloc[-1], axis=1)
        rows.append({"test": f"first vs last calibration maxConfidence (N={len(fl)})",
                     "value": f"{fl[1].mean():.3f} → {last.mean():.3f}", "p": paired_test(fl[1], last)})
    curves = trials[trials.Subject.isin(cfg.cases.values())].pivot_table(
        index=["Subject", "calibration"], columns="trialIndex", values="maxConfidence").round(2).reset_index()
    note = ("trial 0 excluded from the tests (maxConfidence ~0.99 in almost every session: artifact)"
            if cfg.drop_first_trial else "all trials used")
    return [("Mean per trial (all trials, all sessions)", per_trial), ("Blocks of trials", pd.DataFrame(blocks)),
            ("Tests", pd.DataFrame(rows)), ("maxConfidence of the selected cases", curves),
            ("Notes", pd.DataFrame({"note": [note, f"success = maxConfidence >= {cfg.success_threshold}"]}))]


def predictors(df, cfg):
    outcomes = _present(df, [DUR, "Vise ITR (bit/min)", "Calibrations", "Calibration success, all trials (%)",
                             "Last calibration success (%)", "SUS", "SUS usable", "SUS learnable"])
    rows = []
    for x in _present(df, DEMO_VARS + ["Setting feedback"]):
        col = df[x]
        levels = col.dropna().unique()
        for y in outcomes:
            if x == "Setting feedback" or (len(levels) == 2 and set(levels) <= {0.0, 1.0}):
                if len(levels) != 2:
                    continue
                a, b = df[y][col == levels[0]].dropna(), df[y][col == levels[1]].dropna()
                rows.append({"predictor": x, "outcome": y, "test": "Mann-Whitney",
                             "groups": f"{levels[0]} (n={len(a)}, med={a.median():.1f}) vs {levels[1]} (n={len(b)}, med={b.median():.1f})",
                             "N": len(a) + len(b), "rho": np.nan, "p": two_group_test(a, b)})
            else:
                n, r, p = spearman(col, df[y])
                rows.append({"predictor": x, "outcome": y, "test": "Spearman", "groups": "", "N": n, "rho": r, "p": p})
    out = pd.DataFrame(rows).dropna(subset=["p"])
    from statsmodels.stats.multitest import multipletests
    out["p Holm"] = multipletests(out.p, method="holm")[1]
    out["p FDR"] = multipletests(out.p, method="fdr_bh")[1]
    values = df[_present(df, DEMO_VARS + ["Setting feedback"])].reset_index()
    return [("Tests (one family)", out.sort_values("p").reset_index(drop=True)), ("Values", values)]


def eeg_trends(eeg, curves, df, cfg):
    """Cohort trend inside each task, and the selected subjects against it."""
    if eeg.empty:
        return [("EEG", pd.DataFrame({"note": ["no epoch-level variations found"]}))]
    order = [EEG_TASKS[k] for k in EEG_TASKS]
    key = ["task", "metric"]
    coh = eeg.groupby(key)[["mean", "std", "slope per min", "rho time", "last - first"]].median()
    coh["p slope ≠ 0"] = eeg.groupby(key)["slope per min"].apply(lambda v: paired_test(v, v * 0))
    coh["N slope > 0"] = eeg.groupby(key)["slope per min"].apply(lambda v: f"{(v > 0).sum()}/{v.notna().sum()}")
    coh = coh.reset_index()
    coh["task"] = pd.Categorical(coh.task, order, ordered=True)
    coh = coh.sort_values(key)

    # leave-one-out shape similarity with the cohort curve
    sims = []
    for (s, task, m), c in curves.items():
        others = [curves[(o, task, m)] for o in df.index if o != s and (o, task, m) in curves]
        if not others:
            continue
        ref = np.nanmean(np.vstack(others), axis=0)
        ok = ~np.isnan(c) & ~np.isnan(ref)
        sims.append({"Subject": s, "task": EEG_TASKS[task], "metric": m,
                     "shape r vs cohort": stats.pearsonr(c[ok], ref[ok])[0] if ok.sum() > 2 else np.nan})
    eeg = eeg.merge(pd.DataFrame(sims), on=["Subject", "task", "metric"], how="left")

    cohort_curves = []
    for task_key, task in EEG_TASKS.items():
        for m in METRIC_CODES:
            cs = [curves[(s, task_key, m)] for s in df.index if (s, task_key, m) in curves]
            if cs:
                cohort_curves.append({"task": task, "metric": m,
                                      **{f"bin {i + 1}": v for i, v in enumerate(np.nanmean(np.vstack(cs), axis=0))}})

    case_rows, case_curves = [], []
    for role, s in cfg.cases.items():
        for _, r in eeg[eeg.Subject == s].iterrows():
            ref = eeg[(eeg.task == r.task) & (eeg.metric == r.metric)]
            case_rows.append({"role": role, "Subject": s, "task": r.task, "metric": r.metric,
                              "mean": r["mean"], "mean pct": percentile_in(ref["mean"], r["mean"]),
                              "std": r["std"], "std pct": percentile_in(ref["std"], r["std"]),
                              "slope per min": r["slope per min"],
                              "slope pct": percentile_in(ref["slope per min"], r["slope per min"]),
                              "last - first": r["last - first"], "shape r vs cohort": r["shape r vs cohort"]})
        for task_key, task in EEG_TASKS.items():
            for m in METRIC_CODES:
                if (s, task_key, m) in curves:
                    case_curves.append({"role": role, "Subject": s, "task": task, "metric": m,
                                        **{f"bin {i + 1}": v for i, v in enumerate(curves[(s, task_key, m)])}})

    def zprofile(value):
        piv = eeg.pivot_table(index="Subject", columns=["metric", "task"], values=value)
        z = (piv - piv.mean()) / piv.std()
        sel = [s for s in cfg.cases.values() if s in z.index]
        return z.loc[sel].T.reset_index()

    pm = eeg.pivot_table(index="Subject", columns=["metric", "task"], values="mean")
    react = []
    for m in METRIC_CODES:
        tests = [c for c in ("Stroop", "SART", "Arithmetic") if (m, c) in pm.columns]
        if (m, "Vise 1") not in pm.columns or not tests:
            continue
        diff = pm[(m, "Vise 1")] - pm[[(m, c) for c in tests]].mean(axis=1)
        row = {"metric": m, "cohort median": diff.median(), "p vs 0 (Wilcoxon)": paired_test(diff, diff * 0)}
        for role, s in cfg.cases.items():
            if s in diff.index:
                row[f"{role} ({s})"] = diff[s]
                row[f"{role} pct"] = percentile_in(diff, diff[s])
        react.append(row)

    return [("Cohort: median per task (Δ% vs baseline; slope in Δ%/min)", coh),
            ("Cohort mean curves (10 bins of normalized time)", pd.DataFrame(cohort_curves)),
            ("Selected cases vs cohort (pct = percentile in the cohort)", pd.DataFrame(case_rows)),
            ("Selected cases: z-score of the mean Δ% per task", zprofile("mean")),
            ("Selected cases: z-score of the within-task std", zprofile("std")),
            ("Reactivity: Vise 1 mean minus mean of the cognitive tests", pd.DataFrame(react)),
            ("Selected cases: curves (10 bins)", pd.DataFrame(case_curves))], eeg


def eeg_vs_outcomes(eeg, df, cfg):
    """Within-task variability and slope of CL/CS/AT against performance and SUS."""
    out = []
    for task in ("Last calibration", "Vise 1"):
        for m in METRIC_CODES:
            sub = eeg[(eeg.task == task) & (eeg.metric == m)].set_index("Subject")
            for feat in ("std", "slope per min"):
                for y in _present(df, [DUR, "Calibration success, all trials (%)", "SUS"]):
                    n, r, p = spearman(sub[feat], df[y].reindex(sub.index))
                    out.append({"task": task, "metric": m, "feature": feat, "vs": y, "N": n, "rho": r, "p": p})
    o = pd.DataFrame(out).dropna(subset=["p"])
    from statsmodels.stats.multitest import multipletests
    o["p FDR"] = multipletests(o.p, method="fdr_bh")[1]
    o["p Holm"] = multipletests(o.p, method="holm")[1]
    return [("Spearman (one family)", o.sort_values("p").reset_index(drop=True))]


ANALYSES = ("cases", "comparison", "correlations", "sound", "itr", "sus", "groups", "calibration",
            "predictors", "eeg")
