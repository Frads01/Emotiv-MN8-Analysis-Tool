import glob
import json
import os

import numpy as np
import pandas as pd

from .. import CONSTANTS as cst


class ThresholdCalculatorSingle:
    """Calcola soglie adattive dai CSV metrici o dai baseline *_stats.csv."""

    TASKS = ("stroop", "sart", "arithmetic")
    META_COLS = {"epoch_idx", "start_timestamp", "start_timestamp_rel", "tmin", "tmax"}

    def __init__(self, base_dir: str):
        self.base_dir = base_dir

    @staticmethod
    def _percentiles(values: np.ndarray) -> tuple[float, float, float, float]:
        p10 = float(np.percentile(values, 10))
        p25 = float(np.percentile(values, 25))
        p75 = float(np.percentile(values, 75))
        p90 = float(np.percentile(values, 90))
        return p10, p25, p75, p90

    @staticmethod
    def _bowley_skew(median_v: float, q25: float, q75: float, iqr: float) -> float:
        if abs(iqr) < 1e-12:
            return 0.0
        return float((q75 + q25 - 2.0 * median_v) / iqr)

    @staticmethod
    def _build_entry(values: np.ndarray, scale: str, source: str, task: str | None = None) -> dict | None:
        clean = pd.Series(values).dropna().astype(float).values
        if len(clean) < 4:
            return None

        p10, p25, p75, p90 = ThresholdCalculatorSingle._percentiles(clean)
        median_v = float(np.median(clean))
        iqr = float(p75 - p25)
        skew_bowley = ThresholdCalculatorSingle._bowley_skew(median_v, p25, p75, iqr)

        return {
            "low": round(p10, 3),
            "mid_low": round(p25, 3),
            "mid_high": round(p75, 3),
            "high": round(p90, 3),
            "p10": round(p10, 3),
            "p25": round(p25, 3),
            "p75": round(p75, 3),
            "p90": round(p90, 3),
            "median": round(median_v, 3),
            "iqr": round(iqr, 3),
            "skew_bowley": round(skew_bowley, 3),
            "scale": scale,
            "source": source,
            "task": task,
            "n_epochs": int(len(clean)),
        }

    @staticmethod
    def _metric_filename(task: str, metric_key: str) -> str:
        return f"adaptive_thresholds_{task}_{metric_key}.json"

    @staticmethod
    def _baseline_metric_filename(baseline_type: str, metric_key: str) -> str:
        return f"adaptive_thresholds_baseline_{baseline_type}_{metric_key}.json"

    @staticmethod
    def _scale_label() -> str:
        return "robust_iqr" if bool(getattr(cst, "IS_ROBUST_SCALING", False)) else "percent_change"

    @staticmethod
    def _normalize_col_key(col_name: str) -> str:
        """Converte colonne note in chiavi compatibili col plotter quando possibile."""
        parts = col_name.split(".")
        if len(parts) == 4 and parts[:2] == ["variations", "bp"]:
            # variations.bp.betaH.T7 -> betaH_T7
            return f"{parts[2]}_{parts[3]}"
        if len(parts) == 4 and parts[:2] == ["variations", "ratio"]:
            # variations.ratio.tli.avg -> tli
            ratio, ch = parts[2], parts[3]
            return ratio if ch == "avg" else f"{ratio}_{ch}"
        return col_name

    def _metric_file_path(self, task: str, idx: int, fname: str) -> str | None:
        path = os.path.join(
            self.base_dir,
            "ANALYSIS_RES",
            task,
            f"{idx}_{fname}",
            f"{idx}_{task}_{fname}.csv",
        )
        # Se non esiste nella cartella dei risultati, cerchiamo in records (fallback per compatibilità)
        if not os.path.isfile(path):
            # Prova a risalire dalla cartella results alla cartella records
            # self.base_dir èresults/Sub49...
            # records_base = results/Sub49... sostituendo results con records? 
            # In realtà è meglio non complicare troppo se non serve, ma l'utente ha detto 
            # "non più nella cartella della registrazione records... ma in results"
            # quindi ThresholdCalculatorSingle che è inizializzato con save_path cercherà in results.
            pass
        return path if os.path.isfile(path) else None

    @staticmethod
    def _append_value(bucket: dict[str, list[float]], key: str, value) -> None:
        if value is None or pd.isna(value):
            return
        bucket.setdefault(key, []).append(float(value))

    def _series_from_metric_entries(self, metric_entries: list[dict]) -> dict[str, list[float]]:
        series: dict[str, list[float]] = {}
        for epoch in metric_entries:
            vars_node = epoch.get("variations", {})

            for band, ch_map in vars_node.get("bp", {}).items():
                for ch in ("T7", "T8"):
                    self._append_value(series, f"{band}_{ch}", ch_map.get(ch))

            for ratio, ch_map in vars_node.get("ratio", {}).items():
                for ch in ("avg", "T7", "T8"):
                    key = ratio if ch == "avg" else f"{ratio}_{ch}"
                    self._append_value(series, key, ch_map.get(ch))

        return {k: v for k, v in series.items() if len(v) >= 4}

    def _series_from_metric_csv(self, fpath: str) -> dict[str, list[float]]:
        df_m = pd.read_csv(fpath)
        value_cols = [
            c for c in df_m.columns
            if c not in self.META_COLS and pd.api.types.is_numeric_dtype(df_m[c])
        ]

        out: dict[str, list[float]] = {}
        for col in value_cols:
            key = self._normalize_col_key(col)
            vals = pd.Series(df_m[col]).dropna().astype(float).tolist()
            if len(vals) >= 4:
                out[key] = vals
        return out

    def _persist_metric_file(self, out_dir: str, task: str, metric_fname: str, content: dict) -> None:
        task_dir = os.path.join(out_dir, task)
        os.makedirs(task_dir, exist_ok=True)
        out_path = os.path.join(task_dir, self._metric_filename(task, metric_fname))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2)

    def compute_thresholds(self, all_task_metrics: dict | None = None, out_dir: str | None = None) -> dict:
        """
        Calcola soglie dalle serie metriche principali (senza _norm/_norm_global)
        in ANALYSIS_RES/<task>/<idx>_<fname>/<idx>_<task>_<fname>.csv.
        """
        scale = self._scale_label()
        by_task_metric: dict[str, dict[str, dict]] = {}

        for task in self.TASKS:
            metric_map: dict[str, dict] = {}

            for metric_key, cfg in cst.METRICS_CONFIG.items():
                source_file = None
                if all_task_metrics and task in all_task_metrics:
                    metric_rows = all_task_metrics.get(task, {}).get(metric_key)
                    metric_series = self._series_from_metric_entries(metric_rows) if metric_rows else {}
                    source_tag = "in_memory_task_metrics"
                else:
                    fpath = self._metric_file_path(task, cfg["idx"], cfg["fname"])
                    if not fpath:
                        continue
                    metric_series = self._series_from_metric_csv(fpath)
                    source_file = os.path.basename(fpath)
                    source_tag = "analysis_res_main_metrics"

                metric_entries: dict[str, dict] = {}
                for entry_key, values in metric_series.items():
                    entry = self._build_entry(np.array(values, dtype=float), scale=scale, source=source_tag, task=task)
                    if entry is not None:
                        metric_entries[entry_key] = entry

                if not metric_entries:
                    continue

                metric_map[cfg["fname"]] = {
                    **metric_entries,
                    "__meta__": {
                        "method": "task_series_percentiles",
                        "scale": scale,
                        "task": task,
                        "metric": cfg["fname"],
                        "source_file": source_file,
                        "source": source_tag,
                        "skew_handling": "quantile_based (P10/P25/P75/P90 + Bowley skew diagnostic)",
                    },
                }

                if out_dir:
                    self._persist_metric_file(out_dir, task, cfg["fname"], metric_map[cfg["fname"]])

            if metric_map:
                by_task_metric[task] = metric_map
        return {
            "by_task_metric": by_task_metric,
            "__meta__": {
                "scale": scale,
                "layout": "one file per task per metric",
            },
        }

    def compute_thresholds_baseline(self, out_dir: str | None = None) -> dict:
        """
        Calcola soglie dai file baseline *_stats.csv della baseline selezionata
        (open/closed), convertendo in scala coerente con IS_ROBUST_SCALING.
        """
        bl_type = getattr(cst, "BASELINE_TYPE", "closed")
        scale = self._scale_label()

        bp_stats_name = f"baseline_{bl_type}_bp_stats.csv"
        ratio_stats_name = f"baseline_{bl_type}_ratio_stats.csv"

        # Cerca i file baseline nella cartella dei risultati (results/)
        bp_matches = glob.glob(os.path.join(self.base_dir, "**", bp_stats_name), recursive=True)
        ratio_matches = glob.glob(os.path.join(self.base_dir, "**", ratio_stats_name), recursive=True)

        # Se non trovati in results/, prova a cercarli nella cartella records originale
        if not bp_matches:
            # Ricostruisce il percorso verso records/
            # Se self.base_dir è 'results/Sub49...' -> 'records/Sub49...'
            records_dir = self.base_dir.replace("results", "records", 1)
            bp_matches = glob.glob(os.path.join(records_dir, "**", bp_stats_name), recursive=True)
            ratio_matches = glob.glob(os.path.join(records_dir, "**", ratio_stats_name), recursive=True)

        if not bp_matches:
            raise FileNotFoundError(f"File non trovato: {bp_stats_name}")

        df_bp = pd.read_csv(bp_matches[0])
        df_ratio = pd.read_csv(ratio_matches[0]) if ratio_matches else None
        if df_bp.empty:
            raise ValueError("baseline bp_stats vuoto")

        row_bp = df_bp.iloc[0]
        row_ratio = df_ratio.iloc[0] if (df_ratio is not None and not df_ratio.empty) else None

        def first_valid(row: pd.Series | None, prefixes: list[str], stat_names: tuple[str, ...]) -> float | None:
            if row is None:
                return None
            for prefix in prefixes:
                for stat in stat_names:
                    col = f"{prefix}.{stat}"
                    if col in row.index and not pd.isna(row[col]):
                        return float(row[col])
            return None

        def from_stats(prefixes: list[str], row: pd.Series | None) -> dict | None:
            median_raw = first_valid(row, prefixes, ("median",))
            q25_raw = first_valid(row, prefixes, ("q25",))
            q75_raw = first_valid(row, prefixes, ("q75",))
            iqr_raw = first_valid(row, prefixes, ("iqr",))

            if iqr_raw is None and q25_raw is not None and q75_raw is not None:
                iqr_raw = float(q75_raw - q25_raw)

            if median_raw is None or q25_raw is None or q75_raw is None or iqr_raw is None:
                return None
            if abs(median_raw) < 1e-12:
                return None

            # p10/p90 se presenti; altrimenti stima asimmetrica skew-aware
            p10_raw = first_valid(row, prefixes, ("p10",))
            p90_raw = first_valid(row, prefixes, ("p90",))
            if p10_raw is None or p90_raw is None:
                skew = self._bowley_skew(median_raw, q25_raw, q75_raw, iqr_raw)
                low_k = 0.5 * float(np.exp(-skew))
                high_k = 0.5 * float(np.exp(skew))
                if p10_raw is None:
                    p10_raw = float(q25_raw - low_k * iqr_raw)
                if p90_raw is None:
                    p90_raw = float(q75_raw + high_k * iqr_raw)

            def to_pct(v_raw: float) -> float:
                return float((v_raw - median_raw) / abs(median_raw) * 100.0)

            p10_pct = to_pct(p10_raw)
            p25_pct = to_pct(q25_raw)
            p75_pct = to_pct(q75_raw)
            p90_pct = to_pct(p90_raw)
            median_pct = 0.0
            iqr_pct = float(p75_pct - p25_pct)
            if abs(iqr_pct) < 1e-12:
                return None

            if bool(getattr(cst, "IS_ROBUST_SCALING", False)):
                p10 = (p10_pct - median_pct) / iqr_pct
                p25 = (p25_pct - median_pct) / iqr_pct
                p75 = (p75_pct - median_pct) / iqr_pct
                p90 = (p90_pct - median_pct) / iqr_pct
            else:
                p10, p25, p75, p90 = p10_pct, p25_pct, p75_pct, p90_pct

            skew_final = self._bowley_skew(float(np.median([p25, p75])), p25, p75, float(p75 - p25))

            return {
                "low": round(float(p10), 3),
                "mid_low": round(float(p25), 3),
                "mid_high": round(float(p75), 3),
                "high": round(float(p90), 3),
                "p10": round(float(p10), 3),
                "p25": round(float(p25), 3),
                "p75": round(float(p75), 3),
                "p90": round(float(p90), 3),
                "median": 0.0 if not bool(getattr(cst, "IS_ROBUST_SCALING", False)) else round(float(np.median([p25, p75])), 3),
                "iqr": round(float(p75 - p25), 3),
                "skew_bowley": round(float(skew_final), 3),
                "iqr_pct": round(float(iqr_pct), 3),
                "scale": scale,
                "source": f"baseline_{bl_type}_stats",
                "task": f"baseline_{bl_type}",
            }

        out_by_metric: dict[str, dict] = {}

        for cfg_key, cfg in cst.METRICS_CONFIG.items():
            metric_name = cfg["fname"]
            metric_entries: dict[str, dict] = {}

            for band in cfg.get("bands", []):
                for ch in ("T7", "T8"):
                    key = f"{band}_{ch}"
                    prefixes = [f"{ch}.{band}", f"bandpower.{ch}.{band}", f"bp.{ch}.{band}"]
                    entry = from_stats(prefixes, row_bp)
                    if entry is not None:
                        metric_entries[key] = entry

            if row_ratio is not None:
                for ratio in cfg.get("ratios", []):
                    for ch in ("T7", "T8", "avg"):
                        key = ratio if ch == "avg" else f"{ratio}_{ch}"
                        prefixes = [
                            f"{ch}.{ratio}",
                            f"ratios.{ch}.{ratio}",
                            f"ratios.{ratio}.{ch}",
                            f"ratio.{ch}.{ratio}",
                            f"ratio.{ratio}.{ch}",
                        ]
                        entry = from_stats(prefixes, row_ratio)
                        if entry is not None:
                            metric_entries[key] = entry

            if not metric_entries:
                continue

            out_by_metric[metric_name] = {
                **metric_entries,
                "__meta__": {
                    "method": "baseline_stats_percentiles",
                    "scale": scale,
                    "baseline_type": bl_type,
                    "metric": metric_name,
                    "source": "baseline_*_bp_stats.csv + baseline_*_ratio_stats.csv",
                    "skew_handling": "quantile-based + asymmetric p10/p90 fallback via Bowley skew",
                },
            }

            if out_dir:
                baseline_dir = os.path.join(out_dir, f"baseline_{bl_type}")
                os.makedirs(baseline_dir, exist_ok=True)
                out_path = os.path.join(
                    baseline_dir,
                    self._baseline_metric_filename(bl_type, metric_name),
                )
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(out_by_metric[metric_name], f, indent=2)

        return {
            "by_metric": out_by_metric,
            "__meta__": {
                "scale": scale,
                "baseline_type": bl_type,
                "layout": "one baseline file per metric",
            },
        }


class ThresholdCalculatorMulti:
    """Calcola soglie adattive dai CSV metrici o dai baseline *_stats.csv."""

    TASKS = ("stroop", "sart", "arithmetic")
    META_COLS = {"epoch_idx", "start_timestamp", "start_timestamp_rel", "tmin", "tmax"}

    def __init__(self, base_dir: str):
        self.base_dir = base_dir