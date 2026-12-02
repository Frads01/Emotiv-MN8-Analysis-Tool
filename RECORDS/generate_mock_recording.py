"""
Generate mock recordings to test the pipeline without real data.

Every mock recording has the structure of a real session (same folders, file
names, columns, sampling rates and formats) with plausible but synthetic
values:

- the Emotiv export of the EEG headset (MN8, channels T7 and T8):
  ``<name>.pm.bp.csv`` (EEG at 128 Hz, band powers at 8 Hz, Performance
  Metrics and EEG quality at 2 Hz), ``<name>.edf``, ``<name>.json`` (markers)
  and ``<name>_intervalMarker.csv``;
- the task logs: ``stroop_results.csv``, ``sart_results.csv``,
  ``arithmetic_results.csv``;
- the NextMind files: ``nextmind_calibration_results.csv``,
  ``nextmind_results.csv`` (Vise Challenge), ``nextmind_settings.csv``,
  ``nextmind_log.csv`` and ``game_info.csv``;
- one row per subject in the three questionnaires of ``RECORDS/forms/``
  (demographics, NASA-TLX, SUS), created when missing.

Session: 1 closed-eyes baseline, 1 Stroop, 1 SART, 1 Arithmetic, then N NextMind
calibrations and N Vise Challenges, with N drawn at random (1 or 2) for each
subject. The EEG is coloured noise plus theta, alpha and beta rhythms whose
amplitude changes with the task, so the band powers and the cognitive
indexes vary across tasks as in a real session.

Usage (from the project root):
    python RECORDS/generate_mock_recording.py                  # one subject, Sub901
    python RECORDS/generate_mock_recording.py --subjects 3     # Sub901, Sub902, Sub903
    python RECORDS/generate_mock_recording.py --first-id 950 --seed 7 --out path/to/RECORDS

The mock subjects start from ID 901, so they do not mix with the real ones.
A subject that already has a folder is skipped, unless ``--overwrite`` is given:
then its folder is replaced. A subject that already has a row in a questionnaire
gets it replaced.
"""

import argparse
import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FS = 128                      # EEG sampling rate (Hz)
POW_STEP = FS // 8            # band powers every 16 samples (8 Hz)
PM_STEP = FS // 2             # Performance Metrics and EEG quality every 64 samples (2 Hz)
TZ = timezone(timedelta(hours=1))
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

CSV_COLUMNS = [
    "Timestamp", "EEG.Counter", "EEG.Interpolated", "EEG.T7", "EEG.T8", "EEG.RawCq", "EEG.Battery",
    "EEG.BatteryPercent", "MarkerIndex", "MarkerType", "MarkerValueInt", "EEG.MarkerHardware",
    "CQ.T7", "CQ.T8", "CQ.Overall", "EQ.SampleRateQuality", "EQ.OVERALL", "EQ.T7", "EQ.T8",
    "PM.Attention.IsActive", "PM.Attention.Scaled", "PM.Attention.Raw", "PM.Attention.Min", "PM.Attention.Max",
    "PM.CognitiveStress.IsActive", "PM.CognitiveStress.Scaled", "PM.CognitiveStress.Raw",
    "PM.CognitiveStress.Min", "PM.CognitiveStress.Max",
    "POW.T7.Theta", "POW.T7.Alpha", "POW.T7.BetaL", "POW.T7.BetaH", "POW.T7.Gamma",
    "POW.T8.Theta", "POW.T8.Alpha", "POW.T8.BetaL", "POW.T8.BetaH", "POW.T8.Gamma",
]

#: Band edges (Hz) of the Emotiv band powers.
POW_BANDS = {"Theta": (4, 8), "Alpha": (8, 12), "BetaL": (12, 16), "BetaH": (16, 25), "Gamma": (25, 45)}

#: Rhythm amplitude (µV, standard deviation) of every task: theta, alpha, beta.
#: Closed eyes: strong alpha; mental arithmetic: more theta; tests and
#: NextMind tasks: more beta and less alpha than the baseline.
TASK_RHYTHMS = {
    "rest": (6.0, 3.6, 2.6),
    "Baseline_Closed": (5.6, 7.5, 2.2),
    "Stroop": (6.6, 3.0, 3.4),
    "SART": (6.2, 3.4, 3.0),
    "Arithmetic": (7.8, 2.8, 3.3),
    "NextmindCalibration": (6.4, 3.2, 3.8),
    "ViseChallenge": (6.8, 2.9, 4.0),
}

#: Mean of the Emotiv Performance Metrics (scaled 0-1) in every task: attention, stress.
TASK_PM = {
    "rest": (0.48, 0.30),
    "Baseline_Closed": (0.40, 0.26),
    "Stroop": (0.58, 0.36),
    "SART": (0.55, 0.33),
    "Arithmetic": (0.60, 0.40),
    "NextmindCalibration": (0.57, 0.34),
    "ViseChallenge": (0.62, 0.37),
}

#: Questionnaire files of RECORDS/forms and their header (as exported by the forms).
FORMS = {
    "demographics": (
        "Cognitive State Analysis in XR Environments - Demographic Analysis [ENG].csv",
        ["Informazioni cronologiche", "ID Tester", "Age",
         "Do you know what a Brainstem Neural Interface (BCI) is?",
         "Have you ever used a Brainstem Interface (BCI)?",
         "Do you have any visual defects that require or might require the use of glasses "
         "(for example, myopia, astigmatism, or strabismus)?",
         "How often do you wear in-ear headphones?"]),
    "nasatlx": (
        "NASA Task Load Index (NASA-TLX) [ENG].csv",
        ["Informazioni cronologiche", "ID Tester", "Mental Demand", "Physical Demand", "Temporal Demand",
         "Performance", "Effort", "Frustration"] + [f"Comparison {i}" for i in range(1, 16)]),
    "sus": (
        "System Usability Evaluation (SUS) - NextMind [ENG].csv",
        ["Informazioni cronologiche", "ID Tester",
         "1. I think that I would like to use this system frequently.",
         "2. I found the system unnecessarily complex.",
         "3. I thought the system was easy to use.",
         "4. I think that I would need the support of a technical person to be able to use this system.",
         "5. I found the various functions in this system were well-integrated.",
         "6. I thought there was too much inconsistency in this system.",
         "7. I would imagine that most people would learn to use this system very quickly.",
         "8. I found the system very cumbersome to use.",
         "9. I felt very confident using the system.",
         "10. I needed to learn a lot of things before I could get going with this system."]),
}

NASA_SCALES = ["Mental Demand", "Physical Demand", "Temporal Demand", "Performance", "Effort", "Frustration"]
#: The 15 NASA-TLX comparisons, in the order of the form.
NASA_PAIRS = [(a, b) for i, a in enumerate(NASA_SCALES) for b in NASA_SCALES[i + 1:]]


# ----------------------------------------------------------------------------- session plan
def plan_session(rng, n_nextmind):
    """Intervals of the session: ``[(type, start s, duration s)]`` from the recording start, and its length."""
    t = rng.uniform(5.0, 6.5)
    plan = [("Baseline_Closed", t, 180.0 + rng.uniform(-0.05, 0.05))]
    t += 180.0
    for task, dur in (("Stroop", rng.uniform(240, 244)), ("SART", rng.uniform(240, 242)),
                      ("Arithmetic", rng.uniform(240, 256))):
        t += rng.uniform(130, 160)
        plan.append((task, t, dur))
        t += dur
    t += rng.uniform(300, 420)  # NextMind headset setup
    for i in range(n_nextmind):
        if i:
            t += rng.uniform(44, 50)
        dur = rng.uniform(69.3, 70.6)
        plan.append(("NextmindCalibration", t, dur))
        t += dur
    t += rng.uniform(30, 40)
    for i in range(n_nextmind):
        if i:
            t += rng.uniform(5, 10)
        dur = rng.uniform(55, 90)
        plan.append(("ViseChallenge", t, dur))
        t += dur
    return plan, t + rng.uniform(6, 12)


def task_at(plan, n_samples):
    """Task name of every EEG sample (``rest`` outside the intervals)."""
    labels = np.full(n_samples, "rest", dtype=object)
    for task, start, dur in plan:
        labels[int(start * FS):int((start + dur) * FS)] = task
    return labels


def smooth_gain(labels, table, column, rng, seconds=4.0):
    """Value of ``table[task][column]`` for every sample, smoothed over ``seconds`` and slightly noisy."""
    raw = np.array([table[t][column] for t in labels], dtype=float)
    k = int(seconds * FS)
    kernel = np.hanning(k) / np.hanning(k).sum()
    smooth = np.convolve(np.pad(raw, (k, k), mode="edge"), kernel, mode="same")[k:-k]
    drift = np.interp(np.arange(len(raw)), np.arange(0, len(raw), FS * 10),
                      rng.normal(1.0, 0.08, size=len(range(0, len(raw), FS * 10))))
    return smooth * drift


# ----------------------------------------------------------------------------- signals
def band_noise(rng, n, lo, hi):
    """White noise filtered to [lo, hi] Hz, unit standard deviation."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / FS)
    spec[(freqs < lo) | (freqs > hi)] = 0
    out = np.fft.irfft(spec, n)
    return out / out.std()


def pink_noise(rng, n, exponent=0.9):
    """1/f^exponent noise, unit standard deviation."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / FS)
    spec[1:] /= freqs[1:] ** (exponent / 2)
    spec[0] = 0
    out = np.fft.irfft(spec, n)
    return out / out.std()


def make_eeg(rng, labels):
    """EEG of T7 and T8 in µV (Emotiv offset around 4200 µV) and the sample indexes of the artifacts."""
    n = len(labels)
    gains = [smooth_gain(labels, TASK_RHYTHMS, c, rng) for c in range(3)]
    artifacts = np.sort(rng.choice(n - FS, size=max(1, int(n / FS / 25)), replace=False))
    channels = []
    for offset in (rng.uniform(4150, 4250), rng.uniform(4140, 4240)):
        sig = 16.0 * pink_noise(rng, n) + rng.uniform(80, 160) * band_noise(rng, n, 0.005, 0.4)
        for (lo, hi), gain in zip(((4, 8), (8, 12), (13, 25)), gains):
            sig += gain * band_noise(rng, n, lo, hi)
        sig += 1.5 * np.sin(2 * np.pi * 50 * np.arange(n) / FS + rng.uniform(0, 2 * np.pi))
        for a in artifacts:  # blinks and movements: a few hundred µV for a fraction of a second
            width = int(rng.uniform(0.2, 0.6) * FS)
            sig[a:a + width] += rng.uniform(-1, 1) * rng.uniform(80, 400) * np.hanning(width)
        channels.append(offset + sig)
    return np.vstack(channels), artifacts


def band_powers(eeg):
    """Emotiv-like band powers (µV²/Hz) every 16 samples, over 2 s Hann windows: ``{(channel, band): array}``."""
    win = 2 * FS
    hann = np.hanning(win)
    starts = np.arange(0, eeg.shape[1], POW_STEP)
    freqs = np.fft.rfftfreq(win, 1 / FS)
    out = {}
    for ci, ch in enumerate(("T7", "T8")):
        # Window ending at each sample: pad the start so the first windows exist too
        x = np.pad(eeg[ci] - eeg[ci].mean(), (win - 1, 0), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, win)[starts]
        frames = frames - frames.mean(axis=1, keepdims=True)
        psd = np.abs(np.fft.rfft(frames * hann, axis=1)) ** 2 / (FS * (hann ** 2).sum()) * 2
        for band, (lo, hi) in POW_BANDS.items():
            mask = (freqs >= lo) & (freqs < hi)
            out[(ch, band)] = psd[:, mask].mean(axis=1) * 0.25
    return out


def performance_metrics(rng, labels, n_rows):
    """Attention and stress (scaled 0-1, raw, min, max) at 2 Hz, following the task with some inertia."""
    tasks = labels[::PM_STEP][:n_rows]
    out = {}
    for name, col, min_range, max_range, noise in (
            ("Attention", 0, (-0.95, -0.80), (0.82, 0.95), 0.035),
            ("CognitiveStress", 1, (32.0, 33.2), (38.8, 39.8), 0.02)):
        target = np.array([TASK_PM[t][col] for t in tasks])
        value = np.empty(n_rows)
        v = target[0]
        for i in range(n_rows):
            v += 0.05 * (target[i] - v) + rng.normal(0, noise)
            value[i] = v
        scaled = np.clip(value, 0.02, 0.89)
        p_min = np.full(n_rows, rng.uniform(*min_range))
        p_max = np.full(n_rows, rng.uniform(*max_range))
        out[name] = {"Scaled": scaled, "Raw": p_min + scaled * (p_max - p_min), "Min": p_min, "Max": p_max}
    return out


def eeg_quality(rng, n_rows, artifacts):
    """EQ of T7 and T8 (0-4) at 2 Hz: mostly 4, lower around the artifacts and in a few bad stretches."""
    eq = np.full((2, n_rows), 4.0)
    eq[rng.random((2, n_rows)) < 0.05] = 3.0
    for a in artifacts:
        r = a // PM_STEP
        eq[:, r:r + int(rng.integers(1, 4))] = rng.integers(0, 3)
    for _ in range(int(rng.integers(1, 4))):
        r = int(rng.integers(0, n_rows - 20))
        eq[:, r:r + int(rng.integers(4, 16))] = 0.0
    return eq


# ----------------------------------------------------------------------------- task logs
def stroop_log(rng, t0, dur):
    """Stroop trials: a word every ~4.2 s, 2 s to answer."""
    colors = ["RED", "BLUE", "GREEN", "YELLOW"]
    rows, onset, i = [], t0 + rng.uniform(1.0, 2.0), 0
    while onset < t0 + dur - 4.0:
        word, ink = rng.choice(colors), rng.choice(colors)
        if rng.random() < 0.03:
            rt, correct, timeout = 2.0, False, True
        else:
            rt = float(np.clip(rng.lognormal(np.log(0.68), 0.25) + (0.08 if word != ink else 0), 0.42, 1.95))
            correct, timeout = bool(rng.random() > 0.04), False
        rows.append([i, word, ink, onset, onset + rt, rt, correct, timeout])
        onset += rng.uniform(3.8, 4.6) + rt * 0.3
        i += 1
    return pd.DataFrame(rows, columns=["trialIndex", "wordText", "inkColorName", "onsetTime", "responseTime",
                                       "reactionTime", "isCorrect", "isTimeout"])


def sart_log(rng, t0, dur):
    """SART trials: digits 1-9 every ~2.4 s, 1.75 s window; withhold the response on 3."""
    rows, onset, i = [], t0 + rng.uniform(0.4, 0.8), 0
    while onset < t0 + dur - 2.5 and i < 100:
        digit = int(rng.integers(1, 10))
        if digit == 3:
            commission = rng.random() < 0.2
            rt = float(rng.uniform(0.25, 0.45)) if commission else 1.75 + rng.uniform(0, 0.002)
            correct, timeout = not commission, False
        elif rng.random() < 0.03:
            rt, correct, timeout = 1.75 + rng.uniform(0, 0.002), False, True
        else:
            rt = float(np.clip(rng.lognormal(np.log(0.35), 0.25), 0.22, 1.2))
            correct, timeout = True, False
        rows.append([i, digit, onset, onset + rt, rt, correct, timeout])
        onset += rng.uniform(2.3, 2.5) + (rt if rt < 1.7 else 0) * 0.1
        i += 1
    return pd.DataFrame(rows, columns=["trialIndex", "displayedNumber", "onsetTime", "responseTime",
                                       "reactionTime", "isCorrect", "isTimeout"])


def arithmetic_log(rng, t0, dur):
    """Mental arithmetic: one expression every ~16 s, 20 s to answer."""
    rows, onset, i = [], t0 + rng.uniform(1.0, 2.0), 0
    while onset < t0 + dur - 18.0:
        op = rng.choice(["x", ":", "+"], p=[0.5, 0.3, 0.2])
        if op == "x":
            a, b = int(rng.integers(110, 300)), int(rng.integers(3, 12))
            expr, result = f"{a} x {b}", a * b
        elif op == ":":
            b, q = int(rng.integers(3, 10)), int(rng.integers(20, 120))
            expr, result = f"{b * q} : {b}", q
        else:
            a, b = int(rng.integers(100, 700)), int(rng.integers(100, 400))
            expr, result = f"{a} + {b}", a + b
        if rng.random() < 0.06:
            rt, correct, timeout = 20.0, False, True
        else:
            rt = float(np.clip(rng.normal(13.5, 4.0), 5.0, 19.8))
            correct, timeout = bool(rng.random() > 0.12), False
        rows.append([i, onset, onset + rt, rt, expr, result, correct, timeout])
        onset += rt + rng.uniform(3.3, 3.7)
        i += 1
    return pd.DataFrame(rows, columns=["trialIndex", "onsetTime", "responseTime", "reactionTime", "expression",
                                       "correctResult", "isCorrect", "isTimeout"])


def calibration_log(rng, t0, skill):
    """One NextMind calibration: 12 trials (Left, Center, Right), one every ~5.1 s."""
    rows, onset = [], t0 + rng.uniform(3.7, 4.1)
    for i in range(12):
        wait = rng.uniform(0.13, 0.48)
        trial_time = rng.uniform(3.001, 3.005)
        eff = onset - wait
        success = rng.random() < skill
        conf = rng.choice([1.0, 0.99]) if success else rng.uniform(0.05, 0.3)
        conf_t = onset + (rng.uniform(1.6, 2.0) if success else rng.uniform(1.0, 2.95))
        rows.append([i, ["Left", "Center", "Right"][i % 3], wait, onset, eff, onset + trial_time, trial_time,
                     conf_t, conf, wait + trial_time])
        onset += rng.uniform(4.95, 5.3)
    return rows


def vise_log(rng, t0, dur):
    """One Vise Challenge: Explode Vise, then Assemble Left / Center / Right (4 selections each)."""
    rows, onset = [], t0 + rng.uniform(2.5, 3.5)
    actions = [("Vise", "Explode Vise", 1), ("Left", "Assemble Left", 4), ("Center", "Assemble Center", 4),
               ("Right", "Assemble Right", 4)]
    explode = rng.uniform(1.9, 4.5)
    budget = dur - 3.5 - 3.56 - 2 * 2.16 - 1.0 - explode
    shares = np.concatenate([[explode], rng.dirichlet([4, 4, 4]) * budget])
    for i, ((element, action, n_ok), length) in enumerate(zip(actions, shares)):
        length = max(length, 1.8 if i == 0 else 6.0)
        n_wrong = int(rng.random() < 0.25) if i else 0
        times = np.sort(rng.uniform(onset + 0.8, onset + length, size=n_ok + n_wrong))
        times[-1] = onset + length
        flags = [True] * (n_ok + n_wrong)
        for k in rng.choice(n_ok + n_wrong - 1, size=n_wrong, replace=False) if n_wrong else []:
            flags[k] = False
        triggers = [{"timestampUnix": round(float(t), 5), "isCorrect": f} for t, f in zip(times, flags)]
        rows.append([i, element, onset, onset + length, length, action, n_wrong,
                     json.dumps(triggers, separators=(",", ":")), "Success", "NextMind"])
        onset += length + (3.56 if i == 0 else 2.16)
    return rows


def nextmind_log(rng, start, end, cal_ivals, vise_actions):
    """NextMind confidence of every neurotag at 4 Hz, from the headset setup to the end."""
    cols = ["timestamp", "contact_quality", "NT_Calibration_Left", "NT_Calibration_Center", "NT_Calibration_Right",
            "NT_Results_1", "NT_Results_2", "NT_Results_3", "NT_CustomizePanel", "NT_TaskSettingPanel_Top",
            "NT_TaskSettingPanel_Bottom", "NT_TaskSettingPanel_Left", "NT_TaskSettingPanel_Right", "NT_Explosion"]
    pieces = [f"NT_PieceAssembly_{p}{side}" for side in ("Left", "Center", "Right") for p in "ABCD"]
    cols += pieces
    ts = np.arange(start, end, 0.245)
    df = pd.DataFrame(np.nan, index=range(len(ts)), columns=cols)
    df["timestamp"] = ts
    cq = (rng.random(len(ts)) < 0.75).astype(float)
    cq[rng.random(len(ts)) < 0.03] = np.nan
    df["contact_quality"] = cq

    def fill(columns, t0, t1):
        m = (ts >= t0) & (ts <= t1)
        for c in columns:
            df.loc[m, c] = np.clip(rng.beta(0.6, 2.2, size=m.sum()) + (rng.random(m.sum()) < 0.05), 0, 1)

    for t0, t1 in cal_ivals:
        fill(["NT_Calibration_Left", "NT_Calibration_Center", "NT_Calibration_Right"], t0, t1)
        fill(["NT_Results_1", "NT_Results_2", "NT_Results_3"], t1, t1 + 13)
    for action, t0, t1 in vise_actions:
        if action == "Explode Vise":
            m = (ts >= t0) & (ts <= t1)
            df.loc[m, "NT_Explosion"] = rng.uniform(0, 0.3, size=m.sum())
        else:
            side = action.split()[-1]
            fill([p for p in pieces if p.endswith(side)], t0, t1)
    return df


# ----------------------------------------------------------------------------- writers
def write_blocks(path, header, blocks, fmt):
    """CSV with one block per session, separated by ``========`` lines (header only in the first block)."""
    lines = [",".join(header)]
    for b, rows in enumerate(blocks):
        if b:
            lines.append("========")
        lines += [fmt(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_emotiv_csv(path, title, t_start, ts, eeg, markers, pow_, pm, eq, counter, battery, rng):
    """The ``.pm.bp.csv`` export: one row per EEG sample, the slower streams on every 16th / 64th row."""
    n = len(ts)
    data = {c: np.full(n, np.nan) for c in CSV_COLUMNS}
    data["Timestamp"] = ts.copy()
    data["EEG.Counter"] = counter.astype(float)
    data["EEG.Interpolated"] = np.zeros(n)
    data["EEG.T7"], data["EEG.T8"] = eeg
    data["EEG.RawCq"] = np.zeros(n)
    data["EEG.Battery"] = np.full(n, 2.0)
    data["EEG.BatteryPercent"] = battery
    data["EEG.MarkerHardware"] = np.zeros(n)
    data["CQ.T7"] = np.full(n, 4.0)
    data["CQ.T8"] = np.full(n, 4.0)
    data["CQ.Overall"] = np.full(n, 100.0)
    pm_rows = np.arange(0, n, PM_STEP)[:eq.shape[1]]
    data["EQ.SampleRateQuality"][pm_rows] = 1.0
    data["EQ.T7"][pm_rows], data["EQ.T8"][pm_rows] = eq
    data["EQ.OVERALL"][pm_rows] = eq.mean(axis=0) * 25
    for name in ("Attention", "CognitiveStress"):
        data[f"PM.{name}.IsActive"][pm_rows] = 1.0
        for k in ("Scaled", "Raw", "Min", "Max"):
            data[f"PM.{name}.{k}"][pm_rows] = pm[name][k][:len(pm_rows)]
    pow_rows = np.arange(0, n, POW_STEP)
    for (ch, band), values in pow_.items():
        data[f"POW.{ch}.{band}"][pow_rows] = values[:len(pow_rows)]
    df = pd.DataFrame(data)
    for c in ("MarkerIndex", "MarkerType", "MarkerValueInt"):
        df[c] = pd.array([pd.NA] * n, dtype="Int64")
    for idx, (_task, t0, dur) in enumerate(markers, start=1):
        for t, sign in ((t_start + t0, 1), (t_start + t0 + dur, -1)):
            row = int(np.argmin(np.abs(ts - t)))
            df.loc[row, ["MarkerIndex", "MarkerType", "MarkerValueInt"]] = [sign * idx, 2, 0]
            df.loc[row, "Timestamp"] = t
    header = (f"title:{title}, start timestamp:{t_start:.6f}, stop timestamp:{ts[-1]:.6f}, headset type:MN8, "
              f"headset serial:{rng.integers(0, 16 ** 4):04X}, headset firmware:27, channels:39, "
              f"sampling rate:eeg_128;pm_2;pow_8, samples:{n}    , version:2.2, ")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(header + "\n")
        df.to_csv(fh, index=False, float_format="%.6f", na_rep="", lineterminator="\n")


def write_edf(path, title, start_dt, ts, eeg, eq, markers, counter, battery):
    """The ``.edf`` export: 22 signals at 128 Hz, 1 s records (same header layout as the Emotiv export)."""
    n_rec = len(ts) // FS
    n = n_rec * FS
    rel = ts[:n] - ts[0]
    eq_full = np.repeat(eq, PM_STEP, axis=1)[:, :n]
    marker_idx = np.zeros(n)
    for idx, (_task, t0, dur) in enumerate(markers, start=1):
        for t, sign in ((t0, 1), (t0 + dur, -1)):
            row = int(round(t * FS))
            if row < n:
                marker_idx[row] = sign * idx
    # label, physical min/max, digital min/max, values
    signals = [
        ("TIME_STAMP_s", 0, 16000, 0, 16000, np.floor(rel)),
        ("TIME_STAMP_ms", 0, 999, 0, 9990, (rel % 1) * 1000),
        ("COUNTER", 0, 32000, 0, 32000, counter[:n]),
        ("INTERPOLATED", 0, 16000, 0, 16000, np.zeros(n)),
        ("T7", 0, 16000, 0, 31200, eeg[0, :n]),
        ("T8", 0, 16000, 0, 31200, eeg[1, :n]),
        ("RAW_CQ", 0, 16000, 0, 16000, np.zeros(n)),
        ("BATTERY", 0, 16000, 0, 16000, np.full(n, 2.0)),
        ("BATTERY_PERCENT", 0, 16000, 0, 16000, battery[:n]),
        ("MarkerIndex", -32768, 32767, -32768, 32767, marker_idx),
        ("MarkerType", -32768, 32767, -32768, 32767, np.where(marker_idx != 0, 2, 0)),
        ("MarkerValueInt", -32768, 32767, -32768, 32767, np.zeros(n)),
        ("MARKER_HARDWARE", 0, 16000, 0, 16000, np.zeros(n)),
        ("CQ_T7", 0, 16000, 0, 16000, np.full(n, 4.0)),
        ("CQ_T8", 0, 16000, 0, 16000, np.full(n, 4.0)),
        ("CQ_Overall", 0, 16000, 0, 16000, np.full(n, 100.0)),
        ("EQ_SampleRateQua", -1, 1, -100, 100, np.ones(n)),
        ("EQ_OVERALL", 0, 16000, 0, 16000, eq_full.mean(axis=0) * 25),
        ("EQ_T7", 0, 16000, 0, 16000, eq_full[0]),
        ("EQ_T8", 0, 16000, 0, 16000, eq_full[1]),
        ("CQ_CMS", 0, 16000, 0, 16000, np.full(n, 4.0)),
        ("CQ_DRL", 0, 16000, 0, 16000, np.full(n, 4.0)),
    ]
    ns = len(signals)

    def field(value, width):
        return str(value)[:width].ljust(width)

    header = (field("0", 8) + field("", 80) + field(title, 80) + start_dt.strftime("%d.%m.%y")
              + start_dt.strftime("%H.%M.%S") + field(256 * (ns + 1), 8)
              + field(start_dt.isoformat(timespec="microseconds"), 44) + field(n_rec, 8) + field(1, 8)
              + field(ns, 4))
    columns = [("label", 16), ("transducer", 80), ("dim", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8),
               ("dmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]
    values = {"label": [s[0] for s in signals], "transducer": ["emotiv electrode"] * ns, "dim": ["uV"] * ns,
              "pmin": [s[1] for s in signals], "pmax": [s[2] for s in signals], "dmin": [s[3] for s in signals],
              "dmax": [s[4] for s in signals], "prefilter": [""] * ns, "nsamp": [FS] * ns, "reserved": [""] * ns}
    header += "".join(field(v, w) for name, w in columns for v in values[name])
    digital = []
    for _label, pmin, pmax, dmin, dmax, v in signals:
        d = (np.asarray(v, dtype=float) - pmin) * (dmax - dmin) / (pmax - pmin) + dmin
        digital.append(np.clip(np.round(d), -32768, 32767).astype("<i2").reshape(n_rec, FS))
    records = np.stack(digital, axis=1)  # (records, signals, samples)
    with open(path, "wb") as fh:
        fh.write(header.encode("latin-1"))
        fh.write(records.tobytes())


def iso(t):
    """Unix time as the ISO text of the Emotiv export (local time, +01:00)."""
    return datetime.fromtimestamp(t, TZ).isoformat(timespec="microseconds")


def write_marker_json(path, markers, t_start, end_t, rng):
    """The ``.json`` export with the interval markers."""
    items = []
    for idx, (task, t0, dur) in enumerate(markers, start=1):
        s, e = t_start + t0, t_start + t0 + dur
        items.append({
            "autoEndOnDisconnect": False, "deleted": False, "endDatetime": iso(e), "extras": {},
            "index": idx, "label": task,
            "originalEndDatetime": datetime.fromtimestamp(round(e - rng.uniform(0, 0.002), 3), TZ)
            .isoformat(timespec="microseconds"),
            "originalStartDatetime": datetime.fromtimestamp(round(s - rng.uniform(0, 0.002), 3), TZ)
            .isoformat(timespec="microseconds"),
            "port": "Software", "startDatetime": iso(s), "type": "interval",
            "uuid": str(uuid.UUID(int=int(rng.integers(0, 2 ** 63)) << 64 | int(rng.integers(0, 2 ** 63)), version=4)),
            "value": "0",
        })
    doc = {"Markers": items, "connectionType": "bluetooth", "exportApp": "com.example.cortex-app",
           "exportTime": datetime.fromtimestamp(end_t + 60, TZ).isoformat(timespec="milliseconds"),
           "headsetType": "MN8", "mappings": None, "montageType": "UNKNOWN",
           "recordId": str(uuid.UUID(int=int(rng.integers(0, 2 ** 63)), version=4)), "user": "mock_user"}
    path.write_text(json.dumps(doc, indent=4), encoding="utf-8")


def write_forms(forms_dir, sid, rng, when):
    """Add (or replace) the row of subject ``sid`` in the three questionnaires."""
    forms_dir.mkdir(parents=True, exist_ok=True)
    # As exported by the forms: "07/10/2026 9:02:55 AM CET" (day/month, hour without leading zero)
    stamp = f"{when:%d/%m/%Y} {int(when.strftime('%I'))}:{when:%M:%S %p} CET"
    weights = {s: 0 for s in NASA_SCALES}
    picks = []
    pref = dict(zip(NASA_SCALES, rng.dirichlet([4, 1, 3, 3, 3, 1.5])))
    for a, b in NASA_PAIRS:
        pick = a if rng.random() < pref[a] / (pref[a] + pref[b]) else b
        weights[pick] += 1
        picks.append(pick)
    positive = int(rng.integers(3, 6))
    rows = {
        "demographics": [stamp, sid, int(rng.integers(19, 32)), rng.choice(["Yes", "No"], p=[0.35, 0.65]),
                         rng.choice(["Yes", "No"], p=[0.1, 0.9]), rng.choice(["Yes", "No"]),
                         rng.choice(["Always", "Often", "Rarely", "Never"], p=[0.2, 0.45, 0.3, 0.05])],
        "nasatlx": [stamp, sid] + [int(rng.integers(lo, hi)) for lo, hi in ((5, 10), (1, 4), (3, 9), (4, 9),
                                                                          (5, 10), (1, 7))] + picks,
        "sus": [stamp, sid] + [int(np.clip(positive + rng.integers(-1, 2), 1, 5)) if i % 2 == 0
                               else int(np.clip(6 - positive + rng.integers(-1, 2), 1, 5)) for i in range(10)],
    }
    for key, (fname, header) in FORMS.items():
        path = forms_dir / fname
        df = pd.read_csv(path, dtype=str) if path.is_file() else pd.DataFrame(columns=header)
        df = df[df["ID Tester"].astype(str).str.strip() != str(sid)]
        df = pd.concat([df, pd.DataFrame([[str(v) for v in rows[key]]], columns=df.columns)], ignore_index=True)
        df.to_csv(path, index=False, lineterminator="\n")


# ----------------------------------------------------------------------------- one subject
def make_subject(out_dir, sid, rng, start_dt, forms=True):
    """Write the whole recording of subject ``sid`` in ``out_dir``; returns its folder."""
    n_nextmind = int(rng.integers(1, 3))
    plan, total = plan_session(rng, n_nextmind)
    t_start = start_dt.timestamp() + rng.uniform(0, 1)
    start_dt = datetime.fromtimestamp(t_start, TZ)
    n = int(total * FS)
    ts = t_start + np.arange(n) / FS
    labels = task_at(plan, n)

    end_dt = datetime.fromtimestamp(ts[-1] + rng.uniform(60, 120), TZ)
    folder = out_dir / f"Sub{sid}__{end_dt:%H%M%S}_{end_dt:%y}{MONTHS[end_dt.month - 1]}{end_dt:%d}"
    folder.mkdir(parents=True, exist_ok=True)
    base = f"Sub{sid}__MN8_{int(rng.integers(100000, 999999))}_{start_dt:%Y.%m.%dT%H.%M.%S}+01.00"
    title = f"Sub{sid}_"

    eeg, artifacts = make_eeg(rng, labels)
    n_pm = len(range(0, n, PM_STEP))
    pm = performance_metrics(rng, labels, n_pm)
    eq = eeg_quality(rng, n_pm, artifacts)
    pow_ = band_powers(eeg)
    counter = (np.arange(n) + int(rng.integers(0, 128))) % 128
    first = int(rng.integers(50, 95))
    battery = np.round(np.linspace(first, first - n / FS / 230, n))
    write_emotiv_csv(folder / f"{base}.pm.bp.csv", title, t_start, ts, eeg, plan, pow_, pm, eq, counter, battery,
                     rng)
    write_edf(folder / f"{base}.edf", title, start_dt, ts, eeg, eq, plan, counter, battery)
    write_marker_json(folder / f"{base}.json", plan, t_start, ts[-1], rng)

    markers = pd.DataFrame([{"latency": t0, "duration": dur, "type": task, "marker_value": 0, "key": -1,
                             "timestamp": t_start + t0, "marker_id": i}
                            for i, (task, t0, dur) in enumerate(plan, start=1)])
    markers.to_csv(folder / f"{base}_intervalMarker.csv", index=False, float_format="%.6f", lineterminator="\n")

    by_type = {}
    for task, t0, dur in plan:
        by_type.setdefault(task, []).append((t_start + t0, dur))
    fmt5 = {"float_format": "%.5f", "index": False, "lineterminator": "\n"}
    stroop_log(rng, *by_type["Stroop"][0]).to_csv(folder / "stroop_results.csv", **fmt5)
    sart_log(rng, *by_type["SART"][0]).to_csv(folder / "sart_results.csv", **fmt5)
    arithmetic_log(rng, *by_type["Arithmetic"][0]).to_csv(folder / "arithmetic_results.csv", **fmt5)

    skill = rng.uniform(0.3, 0.8)
    cal_blocks = [calibration_log(rng, t0, skill) for t0, _ in by_type["NextmindCalibration"]]
    write_blocks(folder / "nextmind_calibration_results.csv",
                 ["trialIndex", "targetPosition", "waitTime", "onsetTime", "effectiveOnsetTime", "responseTime",
                  "trialTime", "maxConfidenceTime", "maxConfidence", "totalDuration"], cal_blocks,
                 lambda r: f"{r[0]},{r[1]}," + ",".join(f"{v:.5f}" for v in r[2:]))
    vise_blocks = [vise_log(rng, t0, dur) for t0, dur in by_type["ViseChallenge"]]

    def vise_row(r):
        trig = '"' + r[7].replace('"', '""') + '"'
        return f"{r[0]},{r[1]},{r[2]:.5f},{r[3]:.5f},{r[4]:.5f},{r[5]},{r[6]},{trig},{r[8]},{r[9]}"
    write_blocks(folder / "nextmind_results.csv",
                 ["trialIndex", "element", "onsetTime", "responseTime", "reactionTime", "action", "errorCount",
                  "selectionTriggers", "completionStatus", "inputMethod"], vise_blocks, vise_row)

    setting = [rng.choice(["Circle"]), rng.choice(["GlowAndTriangle", "TriangleAndPerimeter", "Glow"], p=[0.8, 0.15, 0.05])]
    level = int(rng.choice([2, 1, 0, 4], p=[0.75, 0.12, 0.06, 0.07]))
    scale = {0: 0.8, 1: 0.9, 2: 1.0, 4: 1.2}[level]
    dist = int(rng.choice([4, 3], p=[0.75, 0.25]))
    dist_mult = 1.0 if dist == 4 else float(rng.choice([0.8011, 0.7877]))
    row = f"0,{setting[0]},{setting[1]},{level},{scale:.4f},100.0000,{dist},{dist_mult:.4f},4"
    write_blocks(folder / "nextmind_settings.csv",
                 ["trialIndex", "shape", "feedback", "scaleLevel", "scaleMultiplier", "confidence", "distanceLevel",
                  "distanceMultiplier", "neuroTagQtyLevel"], [[row]] * len(vise_blocks), lambda r: r)

    cal_ivals = [(t0, t0 + dur) for t0, dur in by_type["NextmindCalibration"]]
    vise_actions = [(r[5], r[2], r[3]) for block in vise_blocks for r in block]
    nm_start = cal_ivals[0][0] - rng.uniform(150, 220)
    log = nextmind_log(rng, nm_start, ts[-1] - 2, cal_ivals, vise_actions)
    log["timestamp"] = log["timestamp"].map(lambda t: f"{t:.6f}")
    log.to_csv(folder / "nextmind_log.csv", index=False, float_format="%.4f", na_rep="NaN", lineterminator="\n")

    grade = int(rng.choice([0, 1, 2, 3], p=[0.1, 0.4, 0.4, 0.1]))
    info = [("subjectId", f"Sub{sid}"), ("subjectNumber", sid), ("subjectName", ""),
            ("hasCalibrationResult", "True"), ("calibrationGrade", grade), ("calibrationGradeName", "EDCBA"[grade]),
            ("calibrationSavedAt", f"{cal_ivals[-1][1] + rng.uniform(5, 15):.5f}"),
            ("unityWindowMonitor", r"\\.\DISPLAY1"), ("monitorResolutionPixelsX", 1920),
            ("monitorResolutionPixelsY", 1080), ("monitorWindowsRawDpiX", "141.0000"),
            ("monitorWindowsRawDpiY", "141.0000"), ("monitorUnityDpiX", "120.0000"), ("monitorUnityDpiY", "120.0000"),
            ("monitorRawDpiX", "141.0000"), ("monitorRawDpiY", "141.0000"), ("monitorRawDpiSource", "Windows API"),
            ("monitorResolutionInchesX", "13.6170"), ("monitorResolutionInchesY", "7.6596"),
            ("monitorResolutionMillimetersX", "345.8723"), ("monitorResolutionMillimetersY", "194.5532"),
            ("appResolutionPixelsX", 1920), ("appResolutionPixelsY", 1080), ("appResolutionInchesX", "13.6170"),
            ("appResolutionInchesY", "7.6596"), ("appResolutionMillimetersX", "345.8723"),
            ("appResolutionMillimetersY", "194.5532"), ("neuroTagViewingDistanceCm", "60.0000"),
            ("neuroTagOptimalVisualAngleDegrees", "4.3000"), ("neuroTagDiameterOrSideMillimeters", "45.0507"),
            ("neuroTagDiameterOrSidePixels", "250.0843"), ("neuroTagAppDiameterOrSideMillimeters", "45.0507"),
            ("neuroTagAppDiameterOrSidePixels", "250.0843")]
    (folder / "game_info.csv").write_text("field,value\n" + "".join(f"{k},{v}\n" for k, v in info), encoding="utf-8")

    if forms:
        write_forms(out_dir / "forms", sid, rng, end_dt + timedelta(minutes=int(rng.integers(3, 15))))
    return folder, n_nextmind


def main():
    """Parse the arguments and write the mock recordings."""
    parser = argparse.ArgumentParser(description="Generate mock recordings with the structure of a real session.")
    parser.add_argument("--subjects", type=int, default=1, help="Number of mock subjects (default: 1)")
    parser.add_argument("--first-id", type=int, default=901, help="ID of the first mock subject (default: 901)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed, for repeatable data")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent),
                        help="Folder of the recordings (default: this RECORDS folder)")
    parser.add_argument("--no-forms", dest="forms", action="store_false",
                        help="Do not add the subjects to the questionnaires of <out>/forms")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the recordings of subjects that already exist (otherwise they are skipped)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    rng = np.random.default_rng(args.seed)
    day = datetime(2026, 11, 2, 9, 0, tzinfo=TZ)
    written = 0
    for k in range(args.subjects):
        sid = args.first_id + k
        start = day + timedelta(days=k, hours=float(rng.uniform(0, 6)))
        existing = sorted(p for p in out_dir.glob(f"Sub{sid}__*") if p.is_dir())
        if existing and not args.overwrite:
            print(f"[SKIP] Sub{sid}: already in {out_dir} ({existing[0].name}); use --overwrite to replace it")
            continue
        for old in existing:
            shutil.rmtree(old)
        folder, n_nm = make_subject(out_dir, sid, rng, start, forms=args.forms)
        written += 1
        print(f"[OK] Sub{sid}: {folder} ({n_nm} calibration(s), {n_nm} Vise Challenge(s))")
    if args.forms and written:
        print(f"[OK] Questionnaires updated in {out_dir / 'forms'}")


if __name__ == "__main__":
    main()
