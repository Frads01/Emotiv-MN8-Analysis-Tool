"""
modules.plotter.results_paths
=============================
Helper functions shared by the three plotters.

Keeping a single copy of these functions, instead of one per plotter class,
prevents the versions from drifting apart unnoticed.

All the functions in this module are pure: the result depends only on the
arguments, they read no files and keep no internal state.

What is NOT here, and why
-------------------------
``_normalize_task_name`` exists in two different versions, one in
``ComparisonPlotter`` and one in ``DataLoader``, and they **have not been
unified**. They are not equivalent: on 24 task names tried they give a
different result in 7 cases. There are four differences.

1. The ``ComparisonPlotter`` version recognizes ``calibration`` and
   ``calibrazione`` on their own; the ``DataLoader`` version also requires
   ``nextmind`` in the name.
2. ``ComparisonPlotter`` recognizes ``vise`` on its own; ``DataLoader`` also
   requires ``nextmind`` or ``challenge``.
3. ``ComparisonPlotter`` has three extra rules, for ``stroop``, ``sart`` and
   ``arith``; ``DataLoader`` does not.
4. They behave differently on non-ASCII characters, because one uses
   ``str.isalnum()`` and the other ``re.sub(r"[^a-z0-9]+")``. The first keeps
   accented letters, the second replaces them with an underscore.

Unifying them would change which files are looked up for which tasks, i.e. it
would change the results of the analysis. It first needs a decision on which
of the two rules is correct. This is why :func:`task_result_candidates` takes
the **already normalized** name as its second argument: each class applies its
own rule and passes the result.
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
    """Convert the path of a session from ``RECORDS/`` to ``RESULTS/``.

    Replaces the first path segment called ``records``, in any combination of
    upper and lower case, with ``RESULTS``. Keeps the drive letter on Windows
    and the root on Linux.

    Args:
        records_session_dir: path of the recording folder. If empty or
            ``None`` it is returned as is.

    Returns:
        The corresponding path under ``RESULTS``, or the original path if it
        contains no ``records`` segment.

    Examples::

        resolve_results_session_dir("RECORDS/Sub123")   # "RESULTS/Sub123"
        resolve_results_session_dir("x/RECORDS/y")      # "x/RESULTS/y"
        resolve_results_session_dir("nothing/here")     # "nothing/here"

    Only the first occurrence is replaced: ``RECORDS/RECORDS/Sub1`` becomes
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
    """List the file names that may hold the behavioral results of a task.

    Args:
        task_name: task name as it appears in the folder, for example
            ``5_nextmind_vise_1``.
        task_norm: the same name after normalization. It is passed in from
            outside because the two calling classes normalize differently:
            the reason is explained in the module docstring.

    Returns:
        list[str]: the file names to try, in order, without duplicates.
    """
    candidates = [f'{task_name}_results.csv', f'{task_norm}_results.csv']
    if task_norm == 'nextmind_calibration':
        candidates.append('nextmind_calibration_results.csv')
    if task_norm in {'vise_challenge', 'nextmind'}:
        candidates.append('nextmind_results.csv')
    return list(dict.fromkeys(candidates))


def get_metric_components(metric_str):
    """Split a metric name into base, channel and secondary channels.

    Args:
        metric_str: name of the metric, for example ``ratio.tli.avg``.

    Returns:
        tuple: ``(base, channel, secondary_channels)``.

            With at least three dot-separated fields, the last one is the
            channel and the rest is the base, so ``ratio.tli.avg`` gives
            ``("ratio.tli", "avg", ["T7", "T8"])``. With fewer than three
            fields the channel is ``"avg"`` and the base is the whole name, so
            ``tli.avg`` gives ``("tli.avg", "avg", ["T7", "T8"])``.

    The secondary channels are always ``["T7", "T8"]``, the two electrodes of
    the MN8 headset.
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
    """Tell the kind of a results file from its columns.

    Args:
        df: the DataFrame read from the results file.

    Returns:
        str: ``"nextmind_calibration"`` if it has the BCI calibration columns,
        ``"nextmind"`` if it has the completion-status column, otherwise
        ``"standard"``, i.e. a cognitive test.

    The comparison ignores case. Calibration takes precedence: a file with
    both columns is classified as calibration.
    """
    columns = {str(col).lower() for col in df.columns}
    if {'maxconfidencetime', 'maxconfidence'} & columns:
        return 'nextmind_calibration'
    if 'completionstatus' in columns:
        return 'nextmind'
    return 'standard'


def numeric_time(row, column, fallback=None):
    """Read a time value from a row, with a fallback column.

    Args:
        row: the row, a dict or a pandas Series.
        column: name of the column to read.
        fallback: column to use if the first one does not hold a finite number.

    Returns:
        float: the value of the first column if it is a finite number;
        otherwise the value of the fallback column; otherwise ``NaN``.

    Values that cannot be converted become ``NaN`` instead of raising.
    """
    value = pd.to_numeric(row.get(column), errors='coerce')
    if np.isfinite(value):
        return float(value)
    if fallback is None:
        return np.nan
    return pd.to_numeric(row.get(fallback), errors='coerce')


def confidence_color(value):
    """Map a confidence between 0 and 1 to a color from red to green.

    Args:
        value: the confidence. Values outside [0, 1] are clipped to the
            bounds; non-numeric values count as 0.

    Returns:
        tuple: the RGB triple, each component between 0 and 1. Confidence 0
        gives full red ``(1, 0, 0)``, confidence 1 gives green
        ``(0, 0.7, 0)``, and intermediate values lie on the segment between.
    """
    confidence = pd.to_numeric(value, errors='coerce')
    if not np.isfinite(confidence):
        confidence = 0.0
    confidence = float(np.clip(confidence, 0.0, 1.0))
    red = np.asarray((1.0, 0.0, 0.0))
    green = np.asarray((0.0, 0.7, 0.0))
    return tuple(red + (green - red) * confidence)


def time_formatter(val, pos=None):
    """Format a number of seconds as ``mm:ss``, for axis labels.

    Args:
        val: the seconds. Negative values get a leading minus sign.
        pos: tick position. Matplotlib passes it to formatters but it is not
            needed here: it exists only so that the signature is compatible
            with ``ticker.FuncFormatter``.

    Returns:
        str: for example ``"02:35"`` or ``"-00:40"``.
    """
    sign = "-" if val < 0 else ""
    v = abs(val)
    mins = int(v // 60)
    secs = int(v % 60)
    return f"{sign}{mins:02d}:{secs:02d}"
