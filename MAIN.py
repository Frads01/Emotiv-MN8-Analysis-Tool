# USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002

from tkinter import Tk, filedialog
from slugify import slugify
import os, sys
import modules.plotter as plotter
import modules.features as features
import modules.metrics as metrics
import modules.processing as processing
import modules.CONSTANTS as cst
import glob

baseplotter = plotter.BasePlotter()


def print_settings_summary():
    """Stampa un riepilogo dei settings principali utilizzati dall'analisi."""
    print("\n" + "="*80)
    print(" RIEPILOGO SETTINGS UTILIZZATI ".center(80, "="))
    print("="*80)

    # Parametri di acquisizione
    print(f"\n{'ACQUISIZIONE E CAMPIONAMENTO':^80}")
    print("-" * 80)
    print(f"  Frequenza campionamento: {cst.SAMPLING_FREQ_HZ} Hz")
    print(f"  Canali EEG: {list(cst.CHANS_ENUM.keys())}")

    # Parametri epoching
    print(f"\n{'EPOCHING':^80}")
    print("-" * 80)
    print(f"  Durata epoca: {cst.EPOCH_SEC} s ({cst.EPOCH_SAMPLES} campioni)")
    print(f"  Step epoca: {cst.STEP_SEC} s ({cst.STEP_SAMPLES} campioni)")
    print(f"  Overlap: {cst.OVERLAP_SEC} s ({cst.OVERLAP_SAMPLES} campioni)")
    print(f"  Soglia reiezione: {cst.REJECT_VOLT_V * 1e6:.1f} µV")

    # Baseline
    print(f"\n{'BASELINE':^80}")
    print("-" * 80)
    print(f"  Tipo baseline: {cst.BASELINE_TYPE.upper()}")
    print(f"  Offset inizio: {cst.BASELINE_START_OFFSET} s")
    print(f"  Offset fine: {cst.BASELINE_END_OFFSET} s")

    # Bande di frequenza
    print(f"\n{'BANDE DI FREQUENZA':^80}")
    print("-" * 80)
    for band, (low, high) in cst.BANDS.items():
        print(f"  {band:10s}: {low:5.1f} - {high:5.1f} Hz")
    print(f"  Range totale: {cst.FREQ_RANGE[0]} - {cst.FREQ_RANGE[1]} Hz")

    # Ratios
    print(f"\n{'RATIOS':^80}")
    print("-" * 80)
    for ratio_name, bands in cst.RATIOS.items():
        print(f"  {ratio_name.upper():5s}: {' / '.join(bands)}")

    # Filtraggio
    print(f"\n{'FILTRAGGIO':^80}")
    print("-" * 80)
    print(f"  Passa-alto: {cst.HIGHPASS_FREQ_HZ} Hz")
    print(f"  Passa-basso: {cst.LOWPASS_FREQ_HZ} Hz")
    print(f"  Notch: {', '.join(map(str, cst.NOTCH_FREQ_HZ))} Hz")
    # print(f"  Ordine Butterworth: {cst.BUTTER_ORDER}")

    # Preprocessing
    print(f"\n{'PREPROCESSING':^80}")
    print("-" * 80)
    print(f"  Interpolazione epoche mancanti: {'SÌ' if cst.INTERPOLATE_MISSING_EPOCHS else 'NO'}")
    print(f"  Robust scaling (IQR baseline): SÌ")
    print(f"    → Clip outlier: {'SÌ' if cst.CLIP_OUTLIERS else 'NO'}")
    if cst.CLIP_OUTLIERS:
        print(f"    → Clip a ±{cst.ROBUST_CLIP_IQR} IQR")
    print(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
    if cst.SMOOTH_DATA:
        print(f"    → Metodo: {cst.SMOOTH_MODE}")
        print(f"    → Finestra: {cst.SMOOTH_WIN_SECS} s ({cst.SMOOTH_WIN_LEN} epoche)")

    # Calcoli
    print(f"\n{'METODI DI CALCOLO':^80}")
    print("-" * 80)
    print(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.USE_RELATIVE_POWER else 'NO'}")
    print(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
    print(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
    print(f"  Normalizzazione logaritmica: {'SÌ' if cst.IS_LOG else 'NO'}")

    # Metriche cognitive
    print(f"\n{'METRICHE COGNITIVE':^80}")
    print("-" * 80)
    for metric, config in cst.METRICS_CONFIG.items():
        print(f"  {config['label']}:")
        print(f"    Bande: {', '.join(config['bands'])}")
        print(f"    Ratios: {', '.join(config['ratios'])}")

    print("\n" + "="*80 + "\n")


def load_files():
    root = Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)

    print("Select raw EDF file: ", end="")
    raw_path_edf = filedialog.askopenfilename(title="Select Raw EDF", filetypes=[("EDF files", "*.edf")])
    if not raw_path_edf:
        raise ValueError("Raw EDF file is required")
    print(f"{raw_path_edf}")

    # Auto-detect sibling files in the same directory
    base_dir = os.path.dirname(raw_path_edf)

    # Find **_intervalMarker.csv
    marker_candidates = glob.glob(os.path.join(base_dir, "*_intervalMarker.csv"))
    if not marker_candidates:
        raise FileNotFoundError(f"No *_intervalMarker.csv found in: {base_dir}")
    if len(marker_candidates) > 1:
        print(f"[WARNING] Multiple marker files found, using first: {marker_candidates[0]}")
    markers_path = marker_candidates[0]
    print(f"Markers auto-detected: {markers_path}")

    # Find **.pm.bp.csv
    emotiv_candidates = glob.glob(os.path.join(base_dir, "*.pm.bp.csv"))
    if not emotiv_candidates:
        raise FileNotFoundError(f"No *.pm.bp.csv found in: {base_dir}")
    if len(emotiv_candidates) > 1:
        print(f"[WARNING] Multiple Emotiv files found, using first: {emotiv_candidates[0]}")
    emotiv_path = emotiv_candidates[0]
    print(f"Emotiv auto-detected: {emotiv_path}")

    return raw_path_edf, markers_path, emotiv_path


def main():
    # 1. Loading and Initial Preprocessing
    raw_path_edf, markers_path, emotiv_path = load_files()
    task_raw = processing.data_loader.DataManager.load_raw(raw_path_edf)
    markers = processing.data_loader.DataManager.load_markers(markers_path)
    emotiv_pm = metrics.load_emotiv_pm(emotiv_path)

    fname = raw_path_edf.split("/")[-2]
    save_path = "/".join(raw_path_edf.split("/")[:-1])

    # Filter and montage setup (includes EEG + Performance StdMetrics)
    cleaned_raw = processing.mne_processing.MNEProcessing.filter(task_raw)
    infos_list, cleaned_raws_list = processing.data_loader.DataManager.split_record(cleaned_raw, markers)

    if len(cleaned_raws_list) <= 2:
        raise ValueError("Insufficient segments. Required: Open Baseline, Closed Baseline, Tasks.")

    # 2. Segment Processing (Baselines and Tasks)
    cleaned_epochs_list = [processing.data_loader.MNEProcessing.epoch_data(seg) for seg in cleaned_raws_list]

    # Baseline processing
    baseline_open = {
        'info': infos_list[0],
        'raw': cleaned_raws_list[0],
        'epochs': cleaned_epochs_list[0]
    }

    baseline_closed = {
        'info': infos_list[1],
        'raw': cleaned_raws_list[1],
        'epochs': cleaned_epochs_list[1]
    }

    blo_bp, blo_bp_s, blo_ratio, blo_ratio_s = features.calculate_task_data(baseline_open['epochs'], baseline_open['info'])
    blc_bp, blc_bp_s, blc_ratio, blc_ratio_s = features.calculate_task_data(baseline_closed['epochs'], baseline_closed['info'])

    for name, data, subfolder in [
        ("baseline_open_bp",           blo_bp,    "baseline_open/bp"),
        ("baseline_open_bp_stats",     blo_bp_s,  "baseline_open/bp"),
        ("baseline_open_ratio",        blo_ratio, "baseline_open/ratio"),
        ("baseline_open_ratio_stats",  blo_ratio_s, "baseline_open/ratio"),
    ]:
        metrics.save_data_to_file(save_path, subfolder, name, data, "json")
        metrics.save_data_to_file(save_path, subfolder, name, data, "csv")

    for name, data, subfolder in [
        ("baseline_closed_bp",          blc_bp,    "baseline_closed/bp"),
        ("baseline_closed_bp_stats",    blc_bp_s,  "baseline_closed/bp"),
        ("baseline_closed_ratio",       blc_ratio, "baseline_closed/ratio"),
        ("baseline_closed_ratio_stats", blc_ratio_s, "baseline_closed/ratio"),
    ]:
        metrics.save_data_to_file(save_path, subfolder, name, data, "json")
        metrics.save_data_to_file(save_path, subfolder, name, data, "csv")

    match cst.BASELINE_TYPE:
        case "open":
            BL_BP_STATS, BL_RATIO_STATS = blo_bp_s, blo_ratio_s
        case "closed" | _:
            BL_BP_STATS, BL_RATIO_STATS = blc_bp_s, blc_ratio_s

    metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
    metric_plotter = plotter.MetricPlotter(
        bl_bp_stats=BL_BP_STATS,
        bl_ratio_stats=BL_RATIO_STATS
    )

    # 3. Task Loop
    all_task_metrics = {}   # { name_task: t_metrics } — usato per normalize_global

    for idx, (info, raw, epochs) in enumerate(zip(infos_list[2:], cleaned_raws_list[2:], cleaned_epochs_list[2:])):
        name_task = f"{slugify(info['label'])}"
        print(f"\n---- Processing {info['label']} ----")

        t_bp, t_bp_stats, t_ratio, t_ratio_stats = features.calculate_task_data(epochs, info)
        t_vars, t_vars_s = features.calculate_task_variations_from_baseline(
            BL_BP_STATS, BL_RATIO_STATS, t_bp, t_ratio)

        t_metrics = metric_obj.calculate_metrics(t_vars, t_vars_s, t_bp, t_ratio, emotiv_pm)

        metrics.save_task_results(
            save_path, name_task,
            t_bp, t_bp_stats,
            t_ratio, t_ratio_stats,
            t_vars, t_vars_s,
            t_metrics
        )

        all_task_metrics[name_task] = t_metrics
        print(f"Export completed for: {name_task}")

    # 4. Normalizzazione globale [0,1] per confronto cross-task / Emotiv / reti
    # _norm     → per-task (dinamica interna, già salvato in save_task_results)
    # _norm_global → su tutti i task insieme (scala comune, confrontabile con Emotiv)
    if all_task_metrics:
        print("\n---- Global normalization ----")

        # Costruisce bands_by_metric e ratios_by_metric da METRICS_CONFIG
        bands_by_metric  = {k: v.get('bands',  []) for k, v in cst.METRICS_CONFIG.items()}
        ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

        all_task_metrics, global_range = metrics.normalize_global(
            all_task_metrics, bands_by_metric, ratios_by_metric)

        for name_task, t_metrics in all_task_metrics.items():
            metrics.save_norm_global(save_path, name_task, t_metrics)
            print(f"  norm_global saved: {name_task}")

        print(f"  Global range computed over {len(all_task_metrics)} task(s):")
        for (metric_key, dtype, key, ch), (vmin, vmax) in sorted(global_range.items()):
            print(f"    {metric_key} / {dtype}.{key}.{ch}: [{vmin:.3f}, {vmax:.3f}]")

    # Stampa riepilogo settings alla fine
    print_settings_summary()


if __name__ == "__main__":
    main()