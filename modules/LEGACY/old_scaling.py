import numpy as np
from .. import CONSTANTS as cst

def global_robust_scaling(
        all_task_metrics: dict,
        bands_by_metric: dict,
        ratios_by_metric: dict,
        baseline_metrics: dict | None = None,
) -> tuple[dict, dict]:
    """
    Applica robust scaling globale: (x - median_global) / IQR_global.
    """
    from collections import defaultdict

    do_clip = bool(getattr(cst, "CLIP_OUTLIERS", False))
    clip_val = float(getattr(cst, "ROBUST_CLIP_IQR", 3.0))

    def _valid(v):
        return v is not None and not np.isnan(v)

    def _push_metric_values(container, metric_pack):
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = metric_pack.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        k = (metric_key, "bp", band, ch)
                        v = bp.get(ch)
                        if _valid(v):
                            container[k].append(float(v))

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        k = (metric_key, "ratio", ratio, ch)
                        v = rt.get(ch)
                        if _valid(v):
                            container[k].append(float(v))

    def _is_baseline_name(name):
        return str(name).startswith("baseline_")

    include_baseline = bool(getattr(cst, "INCLUDE_BASELINE", False))
    chosen_baseline = f"baseline_{getattr(cst, 'BASELINE_TYPE', 'closed')}"

    global_raw_vals = defaultdict(list)
    for task_name, t_metrics in all_task_metrics.items():
        if _is_baseline_name(task_name):
            if not include_baseline or task_name != chosen_baseline:
                continue
        _push_metric_values(global_raw_vals, t_metrics)

    if include_baseline and baseline_metrics:
        _push_metric_values(global_raw_vals, baseline_metrics)

    scaled_stats = {}
    for k, vals in global_raw_vals.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        if iqr < 1e-9:
            iqr = 1.0
        scaled_stats[k] = {"median": float(med), "iqr": iqr}

    def _scale(v, st):
        if not _valid(v):
            return np.nan
        out = (float(v) - st["median"]) / st["iqr"]
        if do_clip:
            out = float(np.clip(out, -clip_val, clip_val))
        return float(out)

    for _, t_metrics in all_task_metrics.items():
        for metric_key, bands in bands_by_metric.items():
            ratios = ratios_by_metric.get(metric_key, [])
            metric_data = t_metrics.get(metric_key, [])
            if not metric_data:
                continue

            for epoch in metric_data:
                var = epoch.get("variations", {})

                for band in bands:
                    bp = var.get("bp", {}).get(band, {})
                    for ch in ("T7", "T8", "avg"):
                        st = scaled_stats.get((metric_key, "bp", band, ch))
                        bp[f"{ch}_scaled"] = _scale(bp.get(ch), st) if st else np.nan

                for ratio in ratios:
                    rt = var.get("ratio", {}).get(ratio, {})
                    for ch in ("T7", "T8", "avg"):
                        st = scaled_stats.get((metric_key, "ratio", ratio, ch))
                        rt[f"{ch}_scaled"] = _scale(rt.get(ch), st) if st else np.nan

    return all_task_metrics, scaled_stats
