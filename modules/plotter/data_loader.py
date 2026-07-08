import os
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import numpy as np
import pandas as pd


class DataLoader:
    """Carica le metriche selezionate esclusivamente dalla TASK_RECORD."""

    COMPONENTS = ("T7", "T8", "avg")
    METRIC_DIR_RE = re.compile(r"^\d+_")

    @classmethod
    def load_all(cls):
        root = tk.Tk()
        root.withdraw()
        root.call("wm", "attributes", ".", "-topmost", True)
        try:
            print("Select Subject Folder in RECORDS: ", end="")
            records_base = filedialog.askdirectory(
                title="Select Subject Folder (RECORDS)",
                initialdir=os.path.join(os.getcwd(), "RECORDS"),
            )
        finally:
            root.destroy()

        if not records_base:
            raise ValueError("Subject folder is required")
        print(records_base)

        results_base = cls._resolve_results_session_dir(records_base)
        task_record_root = os.path.join(results_base, "TASK_RECORD", "ANALYSIS_RES")
        if not os.path.isdir(task_record_root):
            raise ValueError(f"TASK_RECORD not found: {task_record_root}")

        selected_metrics = cls._load_selected_metrics(results_base)
        tasks = cls._discover_tasks(task_record_root)
        all_tasks_data = {}

        for task_name in tasks:
            task_dir = os.path.join(task_record_root, task_name)
            metric_data = cls._load_task_metrics(task_dir, selected_metrics)
            if not metric_data:
                continue

            all_tasks_data[task_name] = {
                "metrics": metric_data,
                "df_test_res": cls._load_task_results(records_base, task_name),
                "start_timestamp": cls._task_start_timestamp(metric_data),
            }

        if not all_tasks_data:
            raise ValueError("No selected metric data found in TASK_RECORD.")

        ordered = dict(
            sorted(
                all_tasks_data.items(),
                key=lambda item: (
                    not cls._is_baseline(item[0]),
                    item[1]["start_timestamp"],
                    item[0].lower(),
                ),
            )
        )
        return ordered, records_base, selected_metrics

    @staticmethod
    def _resolve_results_session_dir(records_session_dir: str | None) -> str | None:
        if not records_session_dir:
            return records_session_dir
        norm_path = os.path.normpath(records_session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]
        for i, part in enumerate(parts):
            if part.lower() == "records":
                parts[i] = "RESULTS"
                mapped_tail = os.path.join(*parts) if parts else ""
                if has_root:
                    mapped_tail = os.sep + mapped_tail if mapped_tail else os.sep
                return f"{drive}{mapped_tail}" if drive else mapped_tail
        return records_session_dir

    @classmethod
    def _load_selected_metrics(cls, results_session_dir: str) -> list[str]:
        results_root = Path(results_session_dir).parent
        selection_csv = results_root / "coherence_global_best_metric_by_target.csv"
        if not selection_csv.is_file():
            raise ValueError(f"Global metric selection not found: {selection_csv}")

        df = pd.read_csv(selection_csv)
        if "EEG_Metric" not in df.columns:
            raise ValueError(f"Missing EEG_Metric column in {selection_csv}")

        selected = []
        seen = set()
        for raw_metric in df["EEG_Metric"].dropna().astype(str):
            parts = raw_metric.strip().split(".")
            if len(parts) < 2 or parts[0].lower() not in {"band", "ratio"}:
                continue
            metric = f"{parts[0].lower()}.{parts[1]}"
            key = metric.lower()
            if key not in seen:
                seen.add(key)
                selected.append(metric)

        if not selected:
            raise ValueError(f"No band/ratio metrics found in {selection_csv}")
        print(f"Selected EEG metrics: {', '.join(selected)}")
        return selected

    @classmethod
    def _discover_tasks(cls, task_record_root: str) -> list[str]:
        return [
            entry.name
            for entry in Path(task_record_root).iterdir()
            if entry.is_dir()
        ]

    @classmethod
    def _load_task_metrics(cls, task_dir: str, selected_metrics: list[str]) -> dict:
        candidates = []
        for metric_dir in sorted(Path(task_dir).iterdir()):
            if not metric_dir.is_dir() or not cls.METRIC_DIR_RE.match(metric_dir.name):
                continue
            candidates.extend(
                p for p in sorted(metric_dir.glob("*.csv"))
                if p.stem.lower().endswith("_norm")
                and "stats" not in p.stem.lower()
            )

        loaded_frames = []
        for path in candidates:
            try:
                loaded_frames.append((path, pd.read_csv(path)))
            except Exception as exc:
                print(f"Could not load {path}: {exc}")

        metric_data = {}
        for metric in selected_metrics:
            for path, frame in loaded_frames:
                columns = cls._component_columns(frame, metric)
                if columns:
                    metric_data[metric] = {
                        "df": frame,
                        "columns": columns,
                        "source": str(path),
                    }
                    break
        return metric_data

    @classmethod
    def _component_columns(cls, frame: pd.DataFrame, metric: str) -> dict:
        lookup = {str(col).lower(): col for col in frame.columns}
        columns = {}
        for component in cls.COMPONENTS:
            wanted = f"{metric}.{component}".lower()
            if wanted in lookup:
                columns[component] = lookup[wanted]
        return columns

    @staticmethod
    def _load_task_results(records_base: str, task_name: str):
        result_path = next(
            (
                os.path.join(records_base, filename)
                for filename in DataLoader._task_result_candidates(task_name)
                if os.path.isfile(os.path.join(records_base, filename))
            ),
            None,
        )
        if result_path is None:
            return None
        try:
            df = pd.read_csv(result_path)
            print(f"Task results loaded: {os.path.basename(result_path)}")
            return df
        except Exception as exc:
            print(f"Could not load task results for {task_name}: {exc}")
            return None

    @staticmethod
    def _task_result_candidates(task_name: str) -> list[str]:
        norm = DataLoader._normalize_task_name(task_name)
        candidates = [f"{task_name}_results.csv", f"{norm}_results.csv"]
        if norm == "nextmind_calibration":
            candidates.append("nextmind_calibration_results.csv")
        if norm in {"vise_challenge", "nextmind"}:
            candidates.append("nextmind_results.csv")
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _normalize_task_name(task_name: str | None) -> str:
        if not task_name:
            return ""
        token = re.sub(r"[^a-z0-9]+", "_", str(task_name).strip().lower()).strip("_")
        compact = token.replace("_", "")
        if "nextmind" in compact and "calibration" in compact:
            return "nextmind_calibration"
        if "vise" in compact and "challenge" in compact:
            return "vise_challenge"
        return token

    @staticmethod
    def _task_start_timestamp(metric_data: dict) -> float:
        starts = []
        for payload in metric_data.values():
            df = payload["df"]
            if "start_timestamp" in df.columns:
                values = pd.to_numeric(df["start_timestamp"], errors="coerce")
                if values.notna().any():
                    starts.append(float(values.min()))
        return min(starts) if starts else np.inf

    @staticmethod
    def _is_baseline(task_name: str) -> bool:
        return task_name.lower() == "baseline" or task_name.lower().startswith("baseline_")
