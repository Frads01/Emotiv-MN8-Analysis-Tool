"""Loading of the per-task metric files and behavioral results used by the plots."""

import os
import re
import sys
from pathlib import Path
import pandas as pd
import numpy as np

import modules.CONSTANTS as cst
from ..logging_utils import error


# Re-exported to keep the module interface unchanged: the implementation lives
# in results_paths.py, shared with metrics_plotter.py.
from .results_paths import (  # noqa: E402,F401
    get_metric_components,
    resolve_results_session_dir,
    task_result_candidates,
)


class DataLoader:
    """Loads selected EEG and PM metrics for task and recording plots."""

    METRIC_DIR_RE = re.compile(r"^\d+_")

    @classmethod
    def _list_records(cls) -> tuple[str, list[str], list[str]]:
        """List the recordings of ``RECORDS/`` that can be opened.

        Only folders holding an Emotiv export (``*.pm.bp*.csv`` or
        ``*.edf``) are listed, so service folders such as ``forms`` (the
        questionnaire answers) are left out. Secondary folders of split
        sessions are hidden too (their primary folder lists them).

        Returns:
            tuple: ``(records_dir, entries, labels)``, the folder names and
            the labels to show on the terminal.
        """
        records_dir = os.path.join(os.getcwd(), "RECORDS")
        if not os.path.isdir(records_dir):
            raise ValueError(f"RECORDS folder not found: {records_dir}")

        def is_recording(folder: Path) -> bool:
            return any(True for _ in folder.glob("*.pm.bp*.csv")) or any(True for _ in folder.glob("*.edf"))

        entries = sorted([
            d for d in os.listdir(records_dir)
            if os.path.isdir(os.path.join(records_dir, d)) and not d.startswith((".", "_"))
            and is_recording(Path(records_dir, d))
        ])

        if not entries:
            raise ValueError(f"No recording found in: {records_dir}")

        from modules.processing.data_loader import DataManager
        notes = DataManager.parse_notes()
        rec_map = notes.get('rec_map', {})

        filtered_entries = []
        display_labels = []
        for entry in entries:
            m = re.search(r"Sub(\d+)", entry, re.IGNORECASE)
            rec_id = m.group(1) if m else entry
            rec_info = rec_map.get(str(rec_id))
            if rec_info and not rec_info.get('is_primary', True):
                continue
            filtered_entries.append(entry)
            if rec_info and rec_info.get('secondary_recs'):
                sec_str = ";".join(rec_info['secondary_recs'])
                display_labels.append(f"{entry} [include {sec_str}]")
            else:
                display_labels.append(entry)

        return records_dir, filtered_entries, display_labels

    @classmethod
    def _select_record_cli(cls) -> str:
        """Ask on the terminal which recording of ``RECORDS/`` to open.

        Entering 0 exits the program.

        Returns:
            str: path of the selected recording folder.
        """
        records_dir, entries, labels = cls._list_records()
        cls._print_record_menu(labels)

        while True:
            choice = input("\nSelect a recording (number): ").strip()
            if choice == "0":
                print("Exiting the application.")
                sys.exit(0)
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(entries):
                    return os.path.join(records_dir, entries[idx - 1])
            print(f"Invalid choice. Enter a number between 1 and {len(entries)} (or 0 to exit).")

    @classmethod
    def select_records_cli(cls) -> list[str]:
        """Ask on the terminal which recordings of ``RECORDS/`` to open.

        Accepts numbers separated by commas or spaces, ranges (``2-5``) and
        ``all``. Entering 0 exits the program.

        Returns:
            list[str]: paths of the selected recording folders, in the order
            they were entered and without duplicates.
        """
        records_dir, entries, labels = cls._list_records()
        cls._print_record_menu(labels)
        print("Several recordings: 1,4,7 or 2-5 or all")
        print("By subject number: Sub145, 145, 145-150 (a number above the list size is a subject)")

        while True:
            choice = input("\nSelect the recordings (numbers): ").strip().lower()
            if choice == "0":
                print("Exiting the application.")
                sys.exit(0)
            indices = cls._parse_record_choice(choice, entries)
            if indices:
                return [os.path.join(records_dir, entries[i - 1]) for i in indices]
            print(f"Invalid choice. Enter list numbers between 1 and {len(entries)}, "
                  f"subject numbers (Sub145 or 145), ranges such as 2-5, 'all' (or 0 to exit).")

    @classmethod
    def resolve_records(cls, names: list[str]) -> list[str]:
        """Map recording names given on the command line to their folders.

        A name matches a folder of ``RECORDS/`` with the same name, ignoring
        case, or the folder of the same subject number (``Sub101`` or
        ``101``).

        Raises:
            ValueError: if a name matches no folder or more than one.
        """
        records_dir, entries, _ = cls._list_records()
        resolved = []
        for name in names:
            wanted = name.strip().lower()
            matches = [e for e in entries if e.lower() == wanted]
            if not matches:
                num = re.sub(r"^sub", "", wanted)
                matches = [e for e in entries
                           if (m := re.search(r"Sub(\d+)", e, re.IGNORECASE)) and m.group(1) == num]
            if len(matches) != 1:
                found = ", ".join(matches) if matches else "none"
                raise ValueError(f"Recording '{name}' must match exactly one folder of {records_dir} (found: {found})")
            path = os.path.join(records_dir, matches[0])
            if path not in resolved:
                resolved.append(path)
        return resolved

    @staticmethod
    def _print_record_menu(labels: list[str]) -> None:
        print("\n--- RECORDING SELECTION ---")
        for i, label in enumerate(labels, start=1):
            print(f"[{i}] {label}")
        print("[0] Exit")

    @staticmethod
    def _parse_record_choice(choice: str, entries: list[str]) -> list[int]:
        """Turn the terminal answer into 1-based indices of ``entries``; empty list if invalid.

        Accepted tokens, separated by commas, spaces or semicolons:

        - ``all``: every recording;
        - list numbers and ranges (``4``, ``2-5``);
        - subject numbers, with the ``Sub`` prefix (``Sub145``,
          ``Sub145-150``) or bare when larger than the list
          (``145``, ``145-150``). A subject range takes the subjects of the
          range that exist; a single subject must exist.
        """
        n_entries = len(entries)
        if choice in {"all", "*", "tutti"}:
            return list(range(1, n_entries + 1))

        by_subject = {}
        for i, entry in enumerate(entries, start=1):
            m = re.search(r"Sub(\d+)", entry, re.IGNORECASE)
            if m:
                by_subject.setdefault(int(m.group(1)), i)

        indices = []
        for token in re.split(r"[,\s;]+", choice.strip().lower()):
            if not token:
                continue
            m = re.fullmatch(r"(sub)?(\d+)(?:-(?:sub)?(\d+))?", token)
            if not m:
                return []
            lo = int(m.group(2))
            hi = int(m.group(3)) if m.group(3) else lo
            if lo > hi:
                return []

            if not m.group(1) and hi <= n_entries:
                if lo < 1:
                    return []
                span = list(range(lo, hi + 1))
            elif m.group(1) or lo > n_entries:
                span = [by_subject[s] for s in range(lo, hi + 1) if s in by_subject]
                if not span or (lo == hi and lo not in by_subject):
                    print(f"No recording of subject {token} in the list "
                          f"(the second folder of a split session opens with the first one).")
                    return []
            else:
                return []  # bare range mixing list numbers and subject numbers

            for idx in span:
                if idx not in indices:
                    indices.append(idx)
        return indices

    @classmethod
    def load_all(cls, records_base: str | None = None):
        """Load every task of a recording with the metrics chosen by the validation.

        Args:
            records_base: recording folder in ``RECORDS/``; asked on the
                terminal if not given.

        Returns:
            tuple: ``(tasks, records_base, selected_metrics, metric_labels)``.
            ``tasks`` maps each task name to its metric frames, behavioral
            results, start/end timestamps, label and dirty (low contact
            quality) intervals, ordered with the baseline first and then by
            protocol step.

        Raises:
            ValueError: if the folder, TASK_RECORD or the selected metrics
                are missing.
        """
        if not records_base:
            records_base = cls._select_record_cli()

        if not records_base:
            raise ValueError("Subject folder is required")

        print(f"Selected folder: {records_base}")

        results_base = cls._resolve_results_session_dir(records_base)
        task_record_root = os.path.join(results_base, "TASK_RECORD", "ANALYSIS_RES")
        if not os.path.isdir(task_record_root):
            raise ValueError(f"TASK_RECORD not found: {task_record_root}")

        selected_metrics, metric_labels = cls._load_selected_metrics(results_base)
        signal_quality = cls._load_signal_quality(records_base)
        dirty_intervals = cls._dirty_intervals_from_quality(signal_quality)
        tasks = cls._discover_tasks(task_record_root)
        all_tasks_data = {}

        for task_name in tasks:
            task_dir = os.path.join(task_record_root, task_name)
            metric_data = cls._load_task_metrics(
                task_dir,
                selected_metrics,
                records_base=records_base,
                results_session_dir=results_base,
                task_name=task_name,
            )
            if not metric_data:
                continue

            t_start = cls._task_start_timestamp(metric_data)
            t_end = cls._task_end_timestamp(metric_data)
            df_test_res = cls._load_task_results(records_base, task_name)
            if df_test_res is not None and np.isfinite(t_start) and np.isfinite(t_end):
                df_test_res = cls._slice_test_results_to_bound(df_test_res, (t_start, t_end))

            trial_match = re.search(r"_(\d+)$", task_name)
            trial_idx = int(trial_match.group(1)) if trial_match else None

            all_tasks_data[task_name] = {
                "metrics": metric_data,
                "df_test_res": df_test_res,
                "start_timestamp": t_start,
                "end_timestamp": t_end,
                "display_name": cls._task_label(task_name),
                "trial_index": trial_idx,
                "is_trial_split": trial_idx is not None,
                "dirty_intervals": dirty_intervals,
                "signal_quality": signal_quality,
                "task_dir": task_dir,
            }

        if not all_tasks_data:
            raise ValueError("No selected metric data found in TASK_RECORD.")

        ordered = dict(
            sorted(
                all_tasks_data.items(),
                key=lambda item: (
                    not cls._is_baseline(item[0]),
                    cls._task_step_index(item[0]),
                    item[1]["start_timestamp"],
                    item[0].lower(),
                ),
            )
        )
        return ordered, records_base, selected_metrics, metric_labels

    # Implementation in results_paths.py, shared with ComparisonPlotter.
    _resolve_results_session_dir = staticmethod(resolve_results_session_dir)

    @classmethod
    def _load_selected_metrics(cls, results_session_dir: str) -> tuple[list[str], dict[str, str]]:
        """Read the EEG metrics selected by the global validation.

        Uses the first selection file found by
        :meth:`_find_validation_selection_file`, keeps only positively
        correlated metrics and one winner per target domain.

        Returns:
            tuple: ``(metrics, labels)``, the list of metric names
            (``band.*``/``ratio.*``) and a ``{metric: "TARGET - metric"}`` map.
        """
        results_root = Path(results_session_dir).parent
        selection_file = cls._find_validation_selection_file(results_root)
        if selection_file is None:
            raise ValueError(f"Validation metric selection not found in {results_root}. Expected global.xlsx or GLOBAL_BEST.xlsx in validation/")

        if str(selection_file).lower().endswith(('.xlsx', '.xls')):
            xl = pd.ExcelFile(selection_file)
            sheet = 'closest' if 'closest' in xl.sheet_names else ('FINAL' if 'FINAL' in xl.sheet_names else xl.sheet_names[0])
            df = xl.parse(sheet)
        else:
            df = pd.read_csv(selection_file)

        metric_col = "EEG_Metric" if "EEG_Metric" in df.columns else ("b_star_rank" if "b_star_rank" in df.columns else None)
        if not metric_col:
            raise ValueError(f"Missing EEG_Metric or b_star_rank column in {selection_file}")

        df_positive = cls._filter_positive_spearman(df)
        df_filtered = cls._filter_validation_best_rows(df_positive) if "b_star_rank" not in df.columns else df
        selected = []
        metric_labels = {}
        seen = set()

        target_col = "Target" if "Target" in df_filtered.columns else ("target" if "target" in df_filtered.columns else ("pm/tsc" if "pm/tsc" in df_filtered.columns else None))

        if target_col and target_col in df_filtered.columns:
            targets_lower = df_filtered[target_col].astype(str).str.strip().str.lower()
            if any("stress_combined" in t for t in targets_lower):
                is_competing_stress = (targets_lower.str.contains("stress") | targets_lower.str.contains("msd")) & ~targets_lower.str.contains("stress_combined")
                df_filtered = df_filtered.loc[~is_competing_stress]

        for _, row in df_filtered.iterrows():
            raw_metric = str(row[metric_col]).dropna() if hasattr(row[metric_col], "dropna") else str(row[metric_col])
            metric = cls._plot_metric_from_validation_value(raw_metric)
            if metric is None:
                continue
            key = metric.lower()
            if key not in seen:
                seen.add(key)
                selected.append(metric)

                target_raw = str(row[target_col]) if target_col and target_col in row else ""
                target_label = cls._clean_target_label(target_raw)
                metric_labels[metric] = f"{target_label} - {metric}"

        if not selected:
            raise ValueError(f"No band/ratio metrics found in {selection_file}")
        print(f"Selected EEG metrics from {selection_file.name}: {', '.join(selected)}")
        return selected, metric_labels

    @staticmethod
    def _task_label(task_name: str) -> str:
        """Human-readable task name: step prefix removed, title case."""
        if not task_name:
            return "Task"
        label = re.sub(r"^\d+_", "", str(task_name))
        return label.replace("_", " ").title()

    @staticmethod
    def _clean_target_label(target_name: str) -> str:
        """Map a validation target name to its display domain (e.g. ``STRESS``)."""
        tn = str(target_name).strip().lower()
        if "stew" in tn or "cognitive" in tn:
            return "COGNITIVE LOAD"
        if "msd" in tn or "stress" in tn:
            return "STRESS"
        if "attention" in tn:
            return "ATTENTION"
        if "engagement" in tn:
            return "ENGAGEMENT"
        if not tn:
            return "METRIC"
        return tn.replace("pm.", "").replace("tsc.", "").replace(".raw", "").replace(".smoothed", "").replace(".scaled", "").upper()

    @classmethod
    def _filter_positive_spearman(cls, df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
        """Drop the metrics whose correlation score is negative or zero (<= ``eps``)."""
        if df.empty:
            return df

        filtered = df.copy()

        if "Is_Negative_Correlation" in filtered.columns:
            is_neg = filtered["Is_Negative_Correlation"].map(cls._as_bool)
            filtered = filtered.loc[~is_neg]

        score_cols = [
            "PRIMARY_Global_Pearson_r_FisherZ",
            "Pearson_primary_score",
            "Pearson_r",
            "pearson_r",
            "PRIMARY_Global_Spearman_rho_FisherZ",
            "Spearman_primary_score",
            "Spearman_rho",
            "PRIMARY_Metric_Score",
            "Final_Score_Spearman",
            "Spearman_rho_mean",
            "Spearman_mean",
        ]
        score_col = next((c for c in score_cols if c in filtered.columns), None)
        if score_col:
            score_vals = pd.to_numeric(filtered[score_col], errors="coerce")
            filtered = filtered.loc[score_vals > eps]

        return filtered

    @classmethod
    def _find_validation_selection_file(cls, results_root: Path) -> Path | None:
        """Return the first existing validation selection file, in order of preference."""
        candidates = [
            results_root / "validation" / "global.xlsx",
            results_root / "validation" / "GLOBAL_BEST.xlsx",
            results_root / "VALIDATION" / "GLOBAL_BEST.xlsx",
            results_root / "GLOBAL_BEST.xlsx",
            results_root / "global.xlsx",
            results_root / "validation" / "global_best.xlsx",
            results_root / "global_best.xlsx",
            results_root / "validation" / "coherence_global_best_metric_by_target.csv",
            results_root / "coherence_global_best_metric_by_target.csv",
            results_root / "validation" / "coherence_global_metric_ranking.csv",
            results_root / "coherence_global_metric_ranking.csv",
            results_root / "validation" / "coherence_metric_selection.csv",
            results_root / "coherence_metric_selection.csv",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def _resolve_competing_target_rows(cls, candidate_rows: list) -> pd.Series:
        """Pick the best of several candidate rows according to ``cst.EVALUATION_MODE``.

        The rows are sorted by the configured criterion (Spearman, Euclidean,
        cosine, DTW or a mean rank of several), with the other scores as
        tie-breakers, and the first one is returned.
        """
        if len(candidate_rows) <= 1:
            return candidate_rows[0]

        raw_mode = getattr(cst, "EVALUATION_MODE", "spearman")
        if isinstance(raw_mode, (list, tuple, set)):
            raw_items = [str(x).lower().strip() for x in raw_mode]
        elif isinstance(raw_mode, str):
            s = raw_mode.lower().strip()
            raw_items = ['spearman', 'euclidean', 'cosine', 'dwt'] if s == 'all' else [re.sub(r'[^a-z]', '', x) for x in re.split(r'[,+_\s/]+', s) if x.strip()]
        else:
            raw_items = [str(raw_mode).lower().strip()]

        valid_canonical = ['spearman', 'euclidean', 'cosine', 'dwt']
        selected = [m for m in valid_canonical if any((m in item or (m == 'dwt' and 'dtw' in item)) for item in raw_items)]
        if not selected:
            selected = ['spearman']
        mode_str = '_'.join(selected) if len(selected) > 1 else selected[0]

        def _get_val(row, cols, default=np.nan):
            for c in cols:
                if c in row and pd.notna(pd.to_numeric(row[c], errors="coerce")):
                    return float(row[c])
            return default

        spearman_cols = [
            "PRIMARY_Global_Spearman_rho_FisherZ", "Spearman_primary_score",
            "Spearman_rho", "Subject_Spearman_rho", "PRIMARY_Metric_Score"
        ]
        euclidean_cols = [
            "PRIMARY_Global_Euclidean_distance_Median", "Euclidean_distance",
            "Subject_Euclidean_distance", "Final_Score_Euclidean"
        ]
        cosine_cols = [
            "PRIMARY_Global_Cosine_similarity_Median", "Cosine_similarity",
            "Subject_Cosine_similarity", "Final_Score_Cosine"
        ]
        dwt_cols = [
            "PRIMARY_Global_DWT_distance_Median", "DWT_distance",
            "Subject_DWT_distance", "Final_Score_DWT", "SECONDARY_Global_DWT_distance"
        ]

        def _sort_key(row):
            rho = _get_val(row, spearman_cols, -np.inf)
            eucl = _get_val(row, euclidean_cols, np.inf)
            cos = _get_val(row, cosine_cols, -np.inf)
            dwt = _get_val(row, dwt_cols, np.inf)

            if mode_str == "spearman":
                return (-rho, eucl, dwt, -cos)
            elif mode_str == "euclidean":
                return (eucl, dwt, -rho, -cos)
            elif mode_str == "cosine":
                return (-cos, -rho, eucl, dwt)
            elif mode_str == "dwt":
                return (dwt, eucl, -rho, -cos)
            elif mode_str == "euclidean_dwt":
                rank_mean = _get_val(row, ["Rank_Euclidean_DWT_Mean", "PRIMARY_Global_Rank_Euclidean_DWT_Mean", "Euclidean_DWT_Global_Rank"], np.inf)
                return (rank_mean, eucl, dwt, -rho, -cos)
            elif mode_str == "spearman_cosine":
                rank_mean = _get_val(row, ["Rank_Spearman_Cosine_Mean", "PRIMARY_Global_Rank_Spearman_Cosine_Mean"], np.inf)
                return (rank_mean, eucl, dwt, -rho, -cos)
            elif mode_str == "spearman_euclidean":
                rank_mean = _get_val(row, ["Rank_Spearman_Euclidean_Mean", "PRIMARY_Global_Rank_Spearman_Euclidean_Mean"], np.inf)
                return (rank_mean, -cos, -rho, eucl, dwt)
            elif mode_str == "euclidean_cosine":
                rank_mean = _get_val(row, ["Rank_Euclidean_Cosine_Mean", "PRIMARY_Global_Rank_Euclidean_Cosine_Mean"], np.inf)
                return (rank_mean, -rho, eucl, dwt, -cos)
            else:
                rank_mean = _get_val(row, ["Rank_All_Mean", "PRIMARY_Global_Rank_All_Mean", "All_Global_Rank"], np.inf)
                return (rank_mean, eucl, dwt, -rho, -cos)

        sorted_rows = sorted(candidate_rows, key=_sort_key)
        return sorted_rows[0]

    @classmethod
    def _filter_validation_best_rows(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Select the winning metric of each domain:

        - Cognitive load (tsc.stew): the metric ranked 1.
        - Stress (tsc.msd vs pm.stress): a single winner chosen with
          EVALUATION_MODE (``stress_combined`` wins if present).
        - Attention (pm.attention vs pm.engagement): a single winner chosen
          with EVALUATION_MODE.
        """
        if df.empty:
            return df

        # First extract the top-1 rows of each target
        top_df = pd.DataFrame()
        if "PRIMARY_Best_Metric_Selected" in df.columns:
            mask = df["PRIMARY_Best_Metric_Selected"].map(cls._as_bool)
            top_df = df.loc[mask].copy()
        elif "PRIMARY_Global_Rank" in df.columns:
            rank = pd.to_numeric(df["PRIMARY_Global_Rank"], errors="coerce")
            top_df = df.loc[rank == 1].copy()
        elif "Best_Selected" in df.columns:
            mask = df["Best_Selected"].map(cls._as_bool)
            top_df = df.loc[mask].copy()
        elif "Final_Rank_Spearman" in df.columns:
            rank = pd.to_numeric(df["Final_Rank_Spearman"], errors="coerce")
            top_df = df.loc[rank == 1].copy()
        else:
            top_df = df.copy()

        if top_df.empty:
            return df

        target_col = "Target" if "Target" in top_df.columns else "pm/tsc"
        if target_col not in top_df.columns:
            return top_df

        filtered_rows = []
        stress_rows = []
        attention_rows = []

        for _, row in top_df.iterrows():
            t_name = str(row[target_col]).strip().lower()
            if "msd" in t_name or "stress" in t_name:
                stress_rows.append(row)
            elif "attention" in t_name or "engagement" in t_name:
                attention_rows.append(row)
            else:
                filtered_rows.append(row)

        if stress_rows:
            combined_row = next((r for r in stress_rows if "stress_combined" in str(r.get(target_col, "")).lower()), None)
            best_stress = combined_row if combined_row is not None else cls._resolve_competing_target_rows(stress_rows)
            filtered_rows.append(best_stress)

        if attention_rows:
            best_attention = cls._resolve_competing_target_rows(attention_rows)
            filtered_rows.append(best_attention)

        return pd.DataFrame(filtered_rows)

    @staticmethod
    def _plot_metric_from_validation_value(raw_metric: str) -> str | None:
        """Return the metric name if it is a ``band.*`` or ``ratio.*`` metric, else None."""
        parts = str(raw_metric).strip().split(".")
        if len(parts) < 2 or parts[0].lower() not in {"band", "ratio"}:
            return None
        return raw_metric.strip()

    @staticmethod
    def _as_bool(value) -> bool:
        """Interpret booleans, numbers and strings such as ``"yes"``/``"1"`` as a bool."""
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}
        if pd.isna(value):
            return False
        return bool(value)

    @classmethod
    def _discover_tasks(cls, task_record_root: str) -> list[str]:
        return [
            entry.name
            for entry in Path(task_record_root).iterdir()
            if entry.is_dir()
        ]

    @staticmethod
    def _slice_test_results_to_bound(df_test_res: pd.DataFrame | None, bound: tuple[float, float]) -> pd.DataFrame | None:
        """Keep the behavioral results whose time falls inside ``bound`` (start, end)."""
        if df_test_res is None or df_test_res.empty:
            return df_test_res

        start_b, end_b = bound
        time_cols = ["onsetTime", "effectiveOnsetTime", "responseTime", "timestamp"]
        time_col = next((c for c in time_cols if c in df_test_res.columns), None)
        if time_col is None:
            return df_test_res

        times = pd.to_numeric(df_test_res[time_col], errors="coerce")
        mask = (times >= start_b) & (times <= end_b)
        sliced = df_test_res.loc[mask].copy()
        return sliced.reset_index(drop=True)

    @classmethod
    def _load_task_metrics(
        cls,
        task_dir: str,
        selected_metrics: list[str],
        records_base: str | None = None,
        results_session_dir: str | None = None,
        task_name: str | None = None,
    ) -> dict:
        """Load, for one task, the frame and columns of every selected metric.

        Returns:
            dict: ``{metric: {"df", "columns", "source"}}`` for the metrics found.
        """
        loaded_frames = cls._load_task_metric_frames(Path(task_dir))
        metric_data = {}
        for metric in selected_metrics:
            payload = cls._metric_payload_from_frames(loaded_frames, metric)
            if payload is not None:
                metric_data[metric] = payload
        return metric_data

    @classmethod
    def _load_task_metric_frames(cls, root_dir: Path) -> list[tuple[Path, pd.DataFrame]]:
        """Read the non-normalized, non-statistics metric CSVs of a task folder."""
        if not root_dir.is_dir():
            return []

        candidates = []
        for metric_dir in sorted(root_dir.iterdir()):
            if not metric_dir.is_dir() or not cls.METRIC_DIR_RE.match(metric_dir.name):
                continue
            metric_files = [
                p for p in sorted(metric_dir.glob("*.csv"))
                if not p.stem.lower().endswith("_norm") and "stats" not in p.stem.lower()
            ]
            candidates.extend(metric_files)

        loaded_frames = []
        for path in candidates:
            try:
                loaded_frames.append((path, pd.read_csv(path)))
            except Exception as exc:
                print(f"Could not load {path}: {exc}")
        return loaded_frames

    @classmethod
    def _metric_payload_from_frames(cls, loaded_frames, metric: str):
        for path, frame in loaded_frames:
            columns = cls._component_columns(frame, metric)
            if columns:
                return {
                    "df": frame,
                    "columns": columns,
                    "source": str(path),
                }
        return None

    @classmethod
    def _component_columns(cls, frame: pd.DataFrame, metric: str) -> dict:
        """Map each channel of a metric (primary and T7/T8) to its column in ``frame``."""
        base_metric, primary, secondaries = get_metric_components(metric)
        lookup = {str(col).lower(): col for col in frame.columns}
        columns = {}

        p_wanted = f"{base_metric}.{primary}".lower()
        if p_wanted in lookup:
            columns[primary] = lookup[p_wanted]
        elif metric.lower() in lookup:
            columns[primary] = lookup[metric.lower()]

        for sec in secondaries:
            sec_wanted = f"{base_metric}.{sec}".lower()
            if sec_wanted in lookup:
                columns[sec] = lookup[sec_wanted]

        return columns

    @classmethod
    def _load_task_results(cls, records_base: str, task_name: str):
        """Load the behavioral results of a task from the recording folders.

        For Stroop, SART and Arithmetic the last folder that has them wins.
        For the other tasks the results of all the folders of the subject are
        concatenated, skipping aborted NextMind sessions.

        Raises:
            RuntimeError: if the results of several folders cannot be merged.
        """
        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(records_base)
        norm = cls._normalize_task_name(task_name)
        candidates = cls._task_result_candidates(task_name)

        if norm in {"stroop", "sart", "arithmetic"}:
            for folder in reversed(folders):
                for cand in candidates:
                    p = os.path.join(folder, cand)
                    if os.path.isfile(p):
                        try:
                            df = pd.read_csv(p)
                            if not df.empty:
                                print(f"Task results loaded: {p}")
                                return df
                        except Exception as exc:
                            print(f"Could not load task results from {p}: {exc}")
            return None

        dfs = []
        for folder in folders:
            for cand in candidates:
                p = os.path.join(folder, cand)
                if os.path.isfile(p):
                    try:
                        df = pd.read_csv(p)
                        if norm in {"vise_challenge", "nextmind"}:
                            if "completionStatus" in df.columns:
                                has_abort = df["completionStatus"].astype(str).str.lower().str.contains("abort").any()
                                if has_abort:
                                    print(f"Skipping aborted results in {p}")
                                    continue
                        dfs.append(df)
                        print(f"Task results loaded: {p}")
                    except Exception as exc:
                        print(f"Could not load task results from {p}: {exc}")

        if not dfs:
            return None
        if len(dfs) == 1:
            return dfs[0]
        try:
            return pd.concat(dfs, ignore_index=True)
        except Exception as e:
            # Returning only one folder here would silently plot half of a
            # split session (Sub123 = 123 + 124, Sub127 = 127 + 128).
            # Better to stop.
            error(f"could not merge the results of {task_name} from "
                  f"{len(dfs)} folders of the subject: {e}")
            raise RuntimeError(
                f"Cannot merge the results of '{task_name}' coming from "
                f"{len(dfs)} recording folders. A plot built on only one of "
                f"them would show part of the session without saying so, so "
                f"the processing stops here."
            ) from e

    @staticmethod
    def _task_result_candidates(task_name: str) -> list[str]:
        """File names that may hold the results of a task (see results_paths.py)."""
        # The normalization stays the one of this class: the results_paths.py
        # docstring explains why the two versions are not merged.
        return task_result_candidates(
            task_name, DataLoader._normalize_task_name(task_name))

    @staticmethod
    def _normalize_task_name(task_name: str | None) -> str:
        """Canonical task token: lower case, no step prefix or trial suffix.

        NextMind calibration and Vise Challenge variants map to
        ``nextmind_calibration`` and ``vise_challenge``.
        """
        if not task_name:
            return ""
        token = re.sub(r"[^a-z0-9]+", "_", str(task_name).strip().lower()).strip("_")
        token = re.sub(r"^\d+_", "", token)
        token = re.sub(r"_\d+$", "", token)
        compact = token.replace("_", "")
        if "nextmind" in compact and "calibration" in compact:
            return "nextmind_calibration"
        if "nextmind" in compact and "vise" in compact:
            return "vise_challenge"
        if "vise" in compact and ("challenge" in compact or "challange" in compact):
            return "vise_challenge"
        return token

    @staticmethod
    def _task_start_timestamp(metric_data: dict) -> float:
        """Earliest ``start_timestamp`` over the metric frames (``inf`` if none)."""
        starts = []
        for payload in metric_data.values():
            df = payload["df"]
            if "start_timestamp" in df.columns:
                values = pd.to_numeric(df["start_timestamp"], errors="coerce")
                if values.notna().any():
                    starts.append(float(values.min()))
        return min(starts) if starts else np.inf

    @staticmethod
    def _task_end_timestamp(metric_data: dict) -> float:
        """Latest epoch end over the metric frames (``inf`` if none)."""
        ends = []
        for payload in metric_data.values():
            df = payload["df"]
            if "start_timestamp" in df.columns:
                values = pd.to_numeric(df["start_timestamp"], errors="coerce")
                if "tmax" in df.columns and "tmin" in df.columns:
                    durations = pd.to_numeric(df["tmax"], errors="coerce") - pd.to_numeric(df["tmin"], errors="coerce")
                    ends.append(float((values + durations).max()))
                elif values.notna().any():
                    ends.append(float(values.max()))
        return max(ends) if ends else np.inf

    @staticmethod
    def _is_baseline(task_name: str) -> bool:
        return DataLoader._normalize_task_name(task_name) == "baseline"

    @staticmethod
    def _task_step_index(task_name: str) -> int:
        match = re.match(r"^\s*(\d+)_", str(task_name))
        return int(match.group(1)) if match else 10**9

    # Emotiv contact quality (CQ, every EEG sample) and EEG signal quality
    # (EQ, 2 Hz). Overall columns are 0-100, per-channel columns 0-4.
    QUALITY_COLUMNS = ("EQ.OVERALL", "EQ.T7", "EQ.T8", "EQ.SampleRateQuality",
                       "CQ.Overall", "CQ.T7", "CQ.T8")

    @classmethod
    def _load_signal_quality(cls, records_base: str | None) -> pd.DataFrame | None:
        """EQ and CQ of the subject over all its recording folders, at the EQ rate.

        Returns:
            DataFrame with ``Timestamp`` and the available
            :attr:`QUALITY_COLUMNS`, one row per EQ sample (2 Hz; CQ is the
            value at that sample), sorted by time; None if no folder has them.
        """
        if not records_base or not os.path.exists(records_base):
            return None

        from modules.processing.data_loader import DataManager
        folders, _ = DataManager.get_subject_recording_folders(records_base)
        frames = [df for df in (cls._load_quality_from_folder(f) for f in folders) if df is not None]
        if not frames:
            return None
        quality = pd.concat(frames, ignore_index=True)
        return quality.sort_values("Timestamp").drop_duplicates("Timestamp").reset_index(drop=True)

    @classmethod
    def _find_raw_file(cls, folder: str) -> Path | None:
        """Return the raw Emotiv export of a folder: the first file that has ``EQ.OVERALL``.

        The ``*.pm.bp*.csv`` exports are tried first. Other CSV files of the
        folder (results, NextMind logs, markers) are skipped by checking their
        header, since their names do not follow a single pattern.
        """
        root = Path(folder)
        ordered = (sorted(root.glob("*.pm.bp.fe.csv")) + sorted(root.glob("*.pm.bp.csv"))
                   + sorted(root.glob("*_record.csv")) + sorted(root.glob("*.csv")))
        seen = set()
        for path in ordered:
            if path in seen:
                continue
            seen.add(path)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fp:
                    head = fp.readline() + fp.readline()
            except OSError:
                continue
            if "EQ.OVERALL" in head:
                return path
        for path in sorted(root.glob("*.parquet")):
            try:
                pd.read_parquet(path, columns=["EQ.OVERALL"])
                return path
            except Exception:
                continue
        return None

    @classmethod
    def _load_quality_from_folder(cls, folder: str) -> pd.DataFrame | None:
        """EQ/CQ columns of the raw export of one folder (see :meth:`_load_signal_quality`)."""
        if not folder or not os.path.isdir(folder):
            return None
        raw_file = cls._find_raw_file(folder)
        if raw_file is None:
            print(f"Warning: no raw Emotiv export with EQ/CQ found in {folder}")
            return None

        wanted = {"Timestamp", "OriginalTimestamp", *cls.QUALITY_COLUMNS}
        try:
            if raw_file.suffix.lower() == ".parquet":
                df = pd.read_parquet(raw_file)
                df = df[[c for c in df.columns if c in wanted]]
            else:
                with open(raw_file, "r", encoding="utf-8", errors="ignore") as fp:
                    first_line = fp.readline()
                skip = 1 if first_line.strip().startswith("title:") or "timestamp:" in first_line.lower() else 0
                df = pd.read_csv(raw_file, skiprows=skip, low_memory=False, usecols=lambda c: c in wanted)
        except Exception as exc:
            print(f"Warning: could not read EQ/CQ from {raw_file}: {exc}")
            return None

        if "Timestamp" not in df.columns and "OriginalTimestamp" in df.columns:
            df = df.rename(columns={"OriginalTimestamp": "Timestamp"})
        if "Timestamp" not in df.columns or "EQ.OVERALL" not in df.columns:
            return None
        df = df.drop(columns=["OriginalTimestamp"], errors="ignore").apply(pd.to_numeric, errors="coerce")
        df = df[df["Timestamp"].notna() & df["EQ.OVERALL"].notna()]
        return df.reset_index(drop=True) if not df.empty else None

    # EQ columns checked against cst.EQ_REJECT_THRESH, with the factor that
    # brings them to 0-100 (per-channel values are 0-4).
    EQ_REJECT_COLUMNS = (("EQ.OVERALL", 1.0), ("EQ.T7", 25.0), ("EQ.T8", 25.0))

    @classmethod
    def eq_below_threshold(cls, quality: pd.DataFrame) -> np.ndarray:
        """Boolean mask of the samples to discard for low EEG quality.

        A sample is discarded when ``EQ.OVERALL`` or any single channel
        (T7, T8, scaled to 0-100) is below ``cst.EQ_REJECT_THRESH``: one bad
        channel is enough.
        """
        thresh = float(getattr(cst, "EQ_REJECT_THRESH", 75.0))
        below = np.zeros(len(quality), dtype=bool)
        for col, scale in cls.EQ_REJECT_COLUMNS:
            if col in quality.columns:
                below |= quality[col].to_numpy(dtype=float) * scale < thresh
        return below

    @classmethod
    def _dirty_intervals_from_quality(cls, quality: pd.DataFrame | None) -> list[tuple[float, float]]:
        """Merged runs of samples to discard (see :meth:`eq_below_threshold`), as ``(start, end)``."""
        if quality is None or quality.empty:
            return []
        timestamps = quality["Timestamp"].to_numpy(dtype=float)
        is_dirty = cls.eq_below_threshold(quality)

        raw_intervals = []
        i = 0
        n = len(timestamps)
        while i < n:
            if is_dirty[i]:
                start_t = float(timestamps[i])
                while i < n and is_dirty[i]:
                    i += 1
                raw_intervals.append((start_t, float(timestamps[i - 1])))
            else:
                i += 1
        return cls._merge_intervals(raw_intervals, tolerance=1.0)


    @staticmethod
    def _merge_intervals(intervals: list[tuple[float, float]], tolerance: float = 1.0) -> list[tuple[float, float]]:
        """Merge intervals that overlap or are closer than ``tolerance`` seconds."""
        if not intervals:
            return []
        sorted_intervals = sorted(intervals, key=lambda x: x[0])
        merged = [list(sorted_intervals[0])]
        for current_start, current_end in sorted_intervals[1:]:
            prev_start, prev_end = merged[-1]
            if current_start <= prev_end + tolerance:
                merged[-1][1] = max(prev_end, current_end)
            else:
                merged.append([current_start, current_end])
        return [(start, end) for start, end in merged]

