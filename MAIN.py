# USING OPEN-EYES BL: https://www.sciencedirect.com/science/article/pii/S1388245707004002

from tkinter import Tk, filedialog
from slugify import slugify
import os
import argparse
import json
import numpy as np
from sklearn.cluster import KMeans
import modules.features as features
import modules.metrics as metrics
import modules.processing as processing
import modules.CONSTANTS as cst
import glob


def print_settings_summary():
    """
    Stampa un riepilogo dei parametri di configurazione e dei settings principali
    utilizzati durante l'esecuzione dell'analisi EEG (frequenze, epoche, baseline,
    filtri, preprocessing e metriche cognitive).
    """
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
    print(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
    if cst.SMOOTH_DATA:
        print(f"    → Metodo: {cst.FILTER_TYPE}")
        print(f"    → Finestra: {cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)")

    # Calcoli
    print(f"\n{'METODI DI CALCOLO':^80}")
    print("-" * 80)
    print(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.GET_RELATIVE_POWER else 'NO'}")
    print(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
    print(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
    print(f"  Variazione con LOG : {'SÌ' if cst.USE_LOG_FOR_VARIATION else 'NO'}")

    # Metriche cognitive
    print(f"\n{'METRICHE COGNITIVE':^80}")
    print("-" * 80)
    for metric, config in cst.METRICS_CONFIG.items():
        print(f"  {config['label']}:")
        print(f"    Bande: {', '.join(config['bands'])}")
        print(f"    Ratios: {', '.join(config['ratios'])}")

    print("\n" + "="*80 + "\n")


def load_files(raw_path_csv=None):
    """
    Seleziona il CSV della registrazione EEG e identifica automaticamente:
    - file marker (*_intervalMarker.csv)
    - file Emotiv PM (*.pm.bp.csv)

    Returns:
        tuple: (raw_path_csv, markers_path)
    """
    if raw_path_csv is None:
        root = Tk()
        root.withdraw()
        root.call('wm', 'attributes', '.', '-topmost', True)

        print("Select raw EEG CSV file: ", end="")
        raw_path_csv = filedialog.askopenfilename(
            title="Select Raw EEG CSV",
            filetypes=[("CSV files", "*.csv")]
        )
        if not raw_path_csv:
            raise ValueError("Raw EEG CSV file is required")

    raw_name = os.path.basename(raw_path_csv)
    if not raw_name.endswith(".pm.bp.csv"):
        raise ValueError("Selected CSV is not a raw EEG file. Select the recording CSV.")
    print(f"{raw_path_csv}")

    base_dir = os.path.dirname(raw_path_csv)

    marker_candidates = glob.glob(os.path.join(base_dir, "*_intervalMarker.csv"))
    if not marker_candidates:
        raise FileNotFoundError(f"No *_intervalMarker.csv found in: {base_dir}")
    if len(marker_candidates) > 1:
        print(f"[WARNING] Multiple marker files found, using first: {marker_candidates[0]}")
    markers_path = marker_candidates[0]
    print(f"Markers auto-detected: {markers_path}")

    # Rimuove la prima riga inutile e salva come .NOHEAD.csv
    nohead_path = raw_path_csv.replace(".pm.bp.csv", ".pm.bp.NOHEAD.csv")
    try:
        with open(raw_path_csv, 'r', encoding='utf-8') as f_in:
            lines = f_in.readlines()
        with open(nohead_path, 'w', encoding='utf-8') as f_out:
            f_out.writelines(lines[1:])
        print(f"File Emotiv senza intestazione salvato in: {nohead_path}")
    except Exception as e:
        print(f"Avviso: Impossibile creare il file NOHEAD: {e}")

    return raw_path_csv, markers_path


def main(raw_path_csv=None):
    """
    Punto di ingresso principale dell'applicazione di analisi.
    Coordina il flusso di lavoro.
    """
    # 1. Loading and Initial Preprocessing
    raw_path_csv, markers_path = load_files(raw_path_csv=raw_path_csv)
    task_raw = processing.data_loader.DataManager.load_raw(raw_path_csv)
    markers = processing.data_loader.DataManager.load_markers(markers_path)
    pm_df_valid = processing.data_loader.DataManager.load_emotiv_context(raw_path_csv)

    record_name = os.path.basename(os.path.dirname(raw_path_csv))
    save_path = os.path.join("RESULTS", record_name)

    analysis_res_path = os.path.join(save_path, 'ANALYSIS_RES')
    if os.path.exists(analysis_res_path):
        import shutil
        shutil.rmtree(analysis_res_path)
        print(f"Cleanup: removed old RESULTS in {analysis_res_path}")

    if getattr(cst, 'EMOTIV_PROCESSING', False):
        cleaned_raw = processing.emotiv_processing.EmotivProcessing.process(task_raw)
    else:
        cleaned_raw = processing.mne_processing.MNEProcessing.filter(task_raw)
        cleaned_raw = processing.mne_processing.MNEProcessing.remove_dc(cleaned_raw)
    infos_list, cleaned_raws_list = processing.data_loader.DataManager.split_record(cleaned_raw, markers)

    # Salva i grafici dei segnali per canale e delle PSD delle bande dei singoli segmenti
    plots_dir = os.path.join(save_path, "PLOTS")
    from modules.plotter.base_plotter import BasePlotter
    bp_plotter = BasePlotter(save_dir=plots_dir)
    for info, raw_seg in zip(infos_list, cleaned_raws_list):
        seg_label = slugify(info['label'])
        # bp_plotter.plot_raw(raw_seg, seg_label)
        # bp_plotter.plot_psd(raw_seg, seg_label)
        # bp_plotter.plot_tfr(raw_seg, seg_label)


    pm_counter_arr = pm_df_valid['EEG.Counter'].to_numpy()
    pm_timestamp_arr = pm_df_valid['Timestamp'].to_numpy()

    for info in infos_list:
        candidates_idx = pm_df_valid.index[pm_df_valid['Timestamp'] >= float(info['start_timestamp'])]
        if len(candidates_idx) == 0:
            raise ValueError(f"No PM row found for segment start_timestamp={info['start_timestamp']}")

        info['pm_row_ctx'] = {
            'row0': int(candidates_idx[0]),
            'counter': pm_counter_arr,
            'timestamp': pm_timestamp_arr,
        }
        info['pm_df'] = pm_df_valid

    # Rileva gli indici dei segmenti di tipo Baseline
    baseline_indices = [i for i, info in enumerate(infos_list) if "Baseline" in info.get('label', '')]
    num_baselines = len(baseline_indices)

    # Scelta della baseline applicando i criteri definiti
    if num_baselines == 0:
        # Requisito: "se non ce ne sono, lancia un errore."
        raise ValueError("Nessuna baseline trovata nei marker.")
    elif num_baselines == 1:
        # Requisito: "se ce n'è solo 1, prende l'unica presente, SEMPRE con index 0"
        selected_baseline_idx = baseline_indices[0]
    elif num_baselines == 2:
        # Requisito: "se ce ne sono 2, prende quella specificata in BASELINE_TYPE"
        if cst.BASELINE_TYPE.lower() == 'open':
            selected_baseline_idx = baseline_indices[0]
        else:
            selected_baseline_idx = baseline_indices[1]
    else:
        raise ValueError(f"Trovate troppe baseline ({num_baselines}). Massimo consentito: 2.")

    # Isola i task identificando i segmenti che non sono baseline
    task_indices = [i for i in range(len(infos_list)) if i not in baseline_indices]
    if not task_indices:
        raise ValueError("Nessun task trovato nei marker.")

    # 2. Segment Processing (Baselines and Tasks)
    cleaned_epochs_list = [
        processing.data_loader.MNEProcessing.epoch_data(seg, raw_path_csv, info)
        for seg, info in zip(cleaned_raws_list, infos_list)
    ]

    all_task_metrics = {}

    baseline = {
        'info': infos_list[selected_baseline_idx],
        'raw': cleaned_raws_list[selected_baseline_idx],
        'epochs': cleaned_epochs_list[selected_baseline_idx]
    }

    pm_baseline_closed_stats = metrics.extract_pm_baseline_stats(pm_df_valid, baseline['info'])

    if getattr(cst, "WINSORIZE", False) and getattr(cst, "WINSOR_ON_BANDS", True):
        # 1. Calcolo solo i bandpower per baseline e tutti i task
        bl_bp = features.calculate_bp_only(baseline['epochs'], baseline['info'])
        
        task_infos = [infos_list[i] for i in task_indices]
        task_raws = [cleaned_raws_list[i] for i in task_indices]
        task_epochs = [cleaned_epochs_list[i] for i in task_indices]
        
        task_bps = {}
        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            task_bps[name_task] = features.calculate_bp_only(epochs, info)
            
        # 2. Winsorizzazione globale dei bandpower
        all_bp = {"baseline": bl_bp}
        for name_task, bp in task_bps.items():
            all_bp[name_task] = bp
            
        all_bp = features.global_winsorize_bands(all_bp)
        
        # Recupero i bp winsorizzati
        bl_bp = all_bp["baseline"]
        for name_task in task_bps:
            task_bps[name_task] = all_bp[name_task]
            
        # 3. Calcolo ratio e statistiche per baseline e tasks usando i bp winsorizzati
        bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_ratios_and_stats(bl_bp, baseline['info'])
        
        bl_vars, bl_vars_s = features.calculate_task_variations_from_baseline(
            bl_bp_s,
            bl_ratio_s,
            bl_bp, bl_ratio,
        )

        bl_metrics = metrics.StdMetrics(bl_bp_s, bl_ratio_s).calculate_raw_metrics(bl_vars)
        metrics.attach_pm_to_metrics(bl_metrics, pm_df_valid, pm_baseline_closed_stats)

        BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s
        metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
        PM_BL_STATS = pm_baseline_closed_stats

        for base_name, bp, bp_s, ratio, ratio_s, vars_data, vars_s, base_metrics in [
            ("baseline", bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s, bl_metrics),
        ]:
            for name, data, subfolder in [
                (f"{base_name}_bp", bp, f"{base_name}/bp"),
                (f"{base_name}_bp_stats", bp_s, f"{base_name}/bp"),
                (f"{base_name}_ratio", ratio, f"{base_name}/ratio"),
                (f"{base_name}_ratio_stats", ratio_s, f"{base_name}/ratio"),
                (f"{base_name}_variations", vars_data, f"{base_name}/variations"),
                (f"{base_name}_variations_stats", vars_s, f"{base_name}/variations"),
            ]:
                metrics.save_data_to_file(save_path, subfolder, name, data, "json")
                metrics.save_data_to_file(save_path, subfolder, name, data, "csv")

        # Flusso dei tasks con bp winsorizzati
        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            print(f"\n---- Processing {info['label']} ----")

            t_bp = task_bps[name_task]
            t_bp_stats, t_ratio, t_ratio_stats = features.calculate_ratios_and_stats(t_bp, info)
            
            t_vars, t_vars_stats = features.calculate_task_variations_from_baseline(
                BL_BP_STATS,
                BL_RATIO_STATS,
                t_bp, t_ratio
            )

            t_metrics = metric_obj.calculate_raw_metrics(t_vars)
            metrics.attach_pm_to_metrics(t_metrics, pm_df_valid, PM_BL_STATS)

            metrics.save_task_results(
                save_path, name_task,
                t_bp, t_bp_stats,
                t_ratio, t_ratio_stats,
                t_vars, t_vars_stats,
                t_metrics
            )

            all_task_metrics[name_task] = t_metrics
            print(f"Export completed for: {name_task}")
    else:
        bl_bp, bl_bp_s, bl_ratio, bl_ratio_s = features.calculate_task_data(
            baseline['epochs'], baseline['info']
        )

        bl_vars, bl_vars_s = features.calculate_task_variations_from_baseline(
            bl_bp_s,
            bl_ratio_s,
            bl_bp, bl_ratio,
        )

        bl_metrics = metrics.StdMetrics(bl_bp_s, bl_ratio_s).calculate_raw_metrics(bl_vars)
        metrics.attach_pm_to_metrics(bl_metrics, pm_df_valid, pm_baseline_closed_stats)

        BL_BP_STATS, BL_RATIO_STATS = bl_bp_s, bl_ratio_s

        metric_obj = metrics.StdMetrics(BL_BP_STATS, BL_RATIO_STATS)
        PM_BL_STATS = pm_baseline_closed_stats

        for base_name, bp, bp_s, ratio, ratio_s, vars_data, vars_s, base_metrics in [
            ("baseline", bl_bp, bl_bp_s, bl_ratio, bl_ratio_s, bl_vars, bl_vars_s, bl_metrics),
        ]:
            for name, data, subfolder in [
                (f"{base_name}_bp", bp, f"{base_name}/bp"),
                (f"{base_name}_bp_stats", bp_s, f"{base_name}/bp"),
                (f"{base_name}_ratio", ratio, f"{base_name}/ratio"),
                (f"{base_name}_ratio_stats", ratio_s, f"{base_name}/ratio"),
                (f"{base_name}_variations", vars_data, f"{base_name}/variations"),
                (f"{base_name}_variations_stats", vars_s, f"{base_name}/variations"),
            ]:
                metrics.save_data_to_file(save_path, subfolder, name, data, "json")
                metrics.save_data_to_file(save_path, subfolder, name, data, "csv")

        # 3. Task Loop
        # Sostituzione dei vettori statici [2:] con quelli dinamici estratti da task_indices
        task_infos = [infos_list[i] for i in task_indices]
        task_raws = [cleaned_raws_list[i] for i in task_indices]
        task_epochs = [cleaned_epochs_list[i] for i in task_indices]

        for idx, (info, raw, epochs) in enumerate(zip(task_infos, task_raws, task_epochs)):
            name_task = f"{slugify(info['label'])}"
            print(f"\n---- Processing {info['label']} ----")

            try:
                t_bp, t_bp_stats, t_ratio, t_ratio_stats = features.calculate_task_data(epochs, info)
                t_vars, t_vars_stats = features.calculate_task_variations_from_baseline(
                    BL_BP_STATS,
                    BL_RATIO_STATS,
                    t_bp, t_ratio
                )

                t_metrics = metric_obj.calculate_raw_metrics(t_vars)
                metrics.attach_pm_to_metrics(t_metrics, pm_df_valid, PM_BL_STATS)

                metrics.save_task_results(
                    save_path, name_task,
                    t_bp, t_bp_stats,
                    t_ratio, t_ratio_stats,
                    t_vars, t_vars_stats,
                    t_metrics
                )

                all_task_metrics[name_task] = t_metrics
                print(f"Export completed for: {name_task}")
            except ValueError as e:
                print(f"[WARNING] Skipping task {info['label']}: {e}")

    # 5. Robust scaling globale + normalizzazione globale [0,1]
    print("\n---- Global normalization ----")

    bands_by_metric = {k: v.get('bands', []) for k, v in cst.METRICS_CONFIG.items()}
    ratios_by_metric = {k: v.get('ratios', []) for k, v in cst.METRICS_CONFIG.items()}

    # NOTA: le chiamate a 'blo_metrics' che genererebbero errori (poiché mancanti se si carica solo 1 baseline)
    # sono state lasciate identiche, come richiesto, mantenendo l'attuale stato di incoerenza del codice.
    all_task_metrics["baseline"] = bl_metrics
    baseline_metrics = None

    all_task_metrics, global_range = metrics.apply_global_processing_pipeline(
        all_task_metrics=all_task_metrics,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
        baseline_metrics=baseline_metrics,
    )

    baseline_reference_norm = metrics.normalize_baseline_reference(
        baseline_bp_stats=BL_BP_STATS,
        baseline_ratio_stats=BL_RATIO_STATS,
        baseline_pm_stats=PM_BL_STATS,
        global_ranges=global_range,
        bands_by_metric=bands_by_metric,
        ratios_by_metric=ratios_by_metric,
    )
    metrics.save_data_to_file(
        save_path,
        "baseline_reference",
        "baseline_reference_norm",
        baseline_reference_norm,
        "json",
    )
    metrics.save_data_to_file(
        save_path,
        "baseline_reference",
        "baseline_reference_norm",
        baseline_reference_norm,
        "csv",
    )

    for name_task, t_metrics in all_task_metrics.items():
        metrics.save_processed_global(save_path, name_task, t_metrics)
        metrics.save_norm_global(save_path, name_task, t_metrics)
        print(f"  processed and norm saved: {name_task}")

    print_settings_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EEG analysis pipeline")
    parser.add_argument(
        "--raw-path",
        dest="raw_path",
        default=None,
        help="Percorso assoluto del file .pm.bp.csv da processare"
    )
    args = parser.parse_args()
    main(raw_path_csv=args.raw_path)
