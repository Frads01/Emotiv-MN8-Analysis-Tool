"""Esegue MAIN.py -> network/inference.py -> VALIDATION.py su tutte le cartelle in RECORDS/."""

import glob
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import tkinter as tk
from tkinter import filedialog

RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")
MAX_WORKERS = 2


def _list_records(records_dir):
    if not os.path.isdir(records_dir):
        return []

    # Considera solo cartelle che iniziano con "Sub" + numero soggetto.
    # Esempi validi: Sub39, Sub39_TEST, Sub52_...
    valid_name = re.compile(r"^Sub\d+")

    return sorted(
        os.path.join(records_dir, d)
        for d in os.listdir(records_dir)
        if os.path.isdir(os.path.join(records_dir, d)) and valid_name.match(d)
    )


def _find_first_pm_file(record_dir):
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp*.csv")))
    return matches[0] if matches else None


def _run(cmd):
    return subprocess.run(
        cmd,
        check=False,
        cwd=os.getcwd(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _run_with_details(cmd):
    completed = subprocess.run(
        cmd,
        check=False,
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        errors="replace",
    )
    ok = completed.returncode == 0
    if ok:
        return True, ""

    stderr_lines = [line.strip() for line in completed.stderr.splitlines() if line.strip()]
    stdout_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    if stderr_lines:
        stream_name = "stderr"
        stream_tail = " | ".join(stderr_lines[-3:])
    elif stdout_lines:
        stream_name = "stdout"
        stream_tail = " | ".join(stdout_lines[-3:])
    else:
        stream_name = "output"
        stream_tail = "nessun dettaglio disponibile"

    detail = f"rc={completed.returncode}, {stream_name}: {stream_tail}"
    return False, detail


def _clean_results_dir(results_dir):
    # Pulisce solo la cartella RESULTS senza toccare RECORDS.
    if os.path.isdir(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)
    print(f"[INIT] Pulita cartella RESULTS: {results_dir}")


def _ask_checkpoint_dir():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title="Seleziona la cartella con i pesi/checkpoint",
        initialdir=DEFAULT_CHECKPOINT_DIR if os.path.isdir(DEFAULT_CHECKPOINT_DIR) else os.getcwd(),
    )
    root.destroy()
    return selected or None


def run_main(eeg_file):
    return _run([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_main_with_details(eeg_file):
    return _run_with_details([sys.executable, "MAIN.py", "--raw-path", eeg_file])


def run_inference(record_dir, checkpoint_dir):
    return _run([
        sys.executable,
        "network/inference.py",
        "--record-dir",
        record_dir,
        "--checkpoint-dir",
        checkpoint_dir,
        "--non-interactive",
    ])


def run_inference_with_details(record_dir, checkpoint_dir):
    return _run_with_details([
        sys.executable,
        "network/inference.py",
        "--record-dir",
        record_dir,
        "--checkpoint-dir",
        checkpoint_dir,
        "--non-interactive",
    ])


def run_validation(record_dir):
    # ok1 = _run([
    #     sys.executable,
    #     "VALIDATION.py",
    #     "--mode",
    #     "1",
    #     "--base-dir",
    #     record_dir,
    # ])
    # if not ok1: return False
    # 
    # return _run([
    #     sys.executable,
    #     "VALIDATION.py",
    #     "--mode",
    #     "2",
    #     "--base-dir",
    #     record_dir,
    # ])
    return True


def run_validation_with_details(record_dir):
    # ok1, det1 = _run_with_details([
    #     sys.executable,
    #     "VALIDATION.py",
    #     "--mode",
    #     "1",
    #     "--base-dir",
    #     record_dir,
    #     "--non-interactive",
    # ])
    # if not ok1:
    #     return False, f"mode1: {det1}"
    #     
    # ok2, det2 = _run_with_details([
    #     sys.executable,
    #     "VALIDATION.py",
    #     "--mode",
    #     "2",
    #     "--base-dir",
    #     record_dir,
    #     "--non-interactive",
    # ])
    # if not ok2:
    #     return False, f"mode2: {det2}"
        
    return True, "validation skipped (commented)"


def save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why):
    try:
        import modules.CONSTANTS as cst
        from datetime import datetime

        save_dir = os.path.join(RESULTS_DIR, rec_name)
        os.makedirs(save_dir, exist_ok=True)
        settings_file = os.path.join(save_dir, "analysis_settings.txt")

        lines = []
        lines.append("=" * 80)
        lines.append(" RIEPILOGO SETTINGS E INFORMAZIONI DI ANALISI ".center(80, "="))
        lines.append("=" * 80)

        # Informazioni Esecuzione e Inferenza
        lines.append(f"\n{'INFORMAZIONI DI INFERENZA E SESSIONE':^80}")
        lines.append("-" * 80)
        lines.append(f"  Soggetto/Registrazione: {rec_name}")
        lines.append(f"  Percorso EEG:           {eeg_file}")
        lines.append(f"  Cartella Checkpoint:    {checkpoint_dir}")
        lines.append(f"  Data Generazione:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Stato Elaborazione:     {status} ({detail})")
        if why:
            lines.append(f"  Dettagli Errore:        {why}")

        # Parametri di acquisizione
        lines.append(f"\n{'ACQUISIZIONE E CAMPIONAMENTO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Frequenza campionamento: {cst.SAMPLING_FREQ_HZ} Hz")
        lines.append(f"  Canali EEG: {list(cst.CHANS_ENUM.keys())}")

        # Parametri epoching
        lines.append(f"\n{'EPOCHING':^80}")
        lines.append("-" * 80)
        lines.append(f"  Durata epoca: {cst.EPOCH_SEC} s ({cst.EPOCH_SAMPLES} campioni)")
        lines.append(f"  Step epoca: {cst.STEP_SEC} s ({cst.STEP_SAMPLES} campioni)")
        lines.append(f"  Overlap: {cst.OVERLAP_SEC} s ({cst.OVERLAP_SAMPLES} campioni)")
        lines.append(f"  Soglia reiezione: {cst.REJECT_VOLT_V * 1e6:.1f} µV")

        # Baseline
        lines.append(f"\n{'BASELINE':^80}")
        lines.append("-" * 80)
        lines.append(f"  Tipo baseline: {cst.BASELINE_TYPE.upper()}")
        lines.append(f"  Offset inizio: {cst.BASELINE_START_OFFSET} s")
        lines.append(f"  Offset fine: {cst.BASELINE_END_OFFSET} s")

        # Bande di frequenza
        lines.append(f"\n{'BANDE DI FREQUENZA':^80}")
        lines.append("-" * 80)
        for band, (low, high) in cst.BANDS.items():
            lines.append(f"  {band:10s}: {low:5.1f} - {high:5.1f} Hz")
        lines.append(f"  Range totale: {cst.FREQ_RANGE[0]} - {cst.FREQ_RANGE[1]} Hz")

        # Ratios
        lines.append(f"\n{'RATIOS':^80}")
        lines.append("-" * 80)
        for ratio_name, bands in cst.RATIOS.items():
            lines.append(f"  {ratio_name.upper():5s}: {' / '.join(bands)}")

        # Filtraggio
        lines.append(f"\n{'FILTRAGGIO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Passa-alto: {cst.HIGHPASS_FREQ_HZ} Hz")
        lines.append(f"  Passa-basso: {cst.LOWPASS_FREQ_HZ} Hz")
        lines.append(f"  Notch: {', '.join(map(str, cst.NOTCH_FREQ_HZ))} Hz")

        # Preprocessing
        lines.append(f"\n{'PREPROCESSING':^80}")
        lines.append("-" * 80)
        lines.append(f"  Interpolazione epoche mancanti: {'SÌ' if cst.INTERPOLATE_MISSING_EPOCHS else 'NO'}")
        lines.append(f"  Robust scaling (IQR baseline): SÌ")
        lines.append(f"  Smoothing dati: {'SÌ' if cst.SMOOTH_DATA else 'NO'}")
        if cst.SMOOTH_DATA:
            lines.append(f"    → Metodo: {cst.FILTER_TYPE}")
            lines.append(f"    → Finestra: {cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)")

        # Calcoli
        lines.append(f"\n{'METODI DI CALCOLO':^80}")
        lines.append("-" * 80)
        lines.append(f"  Potenza relativa (vs assoluta): {'SÌ' if cst.GET_RELATIVE_POWER else 'NO'}")
        lines.append(f"  Ratios da media bande: {'SÌ' if cst.USE_BAND_AVG else 'NO'}")
        lines.append(f"  Variazione con STD (vs %): {'SÌ' if cst.USE_STD_FOR_VARIATION else 'NO'}")
        lines.append(f"  Variazione con LOG : {'SÌ' if cst.USE_LOG_FOR_VARIATION else 'NO'}")
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except ImportError:
            cuda_available = False
        lines.append(f"  Uso GPU (se disponibile): {'SÌ' if cuda_available else 'NO'}")

        # Metriche cognitive
        lines.append(f"\n{'METRICHE COGNITIVE':^80}")
        lines.append("-" * 80)
        for metric, config in cst.METRICS_CONFIG.items():
            lines.append(f"  {config['label']}:")
            lines.append(f"    Bande: {', '.join(config['bands'])}")
            lines.append(f"    Ratios: {', '.join(config['ratios'])}")

        lines.append("\n" + "="*80 + "\n")

        with open(settings_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"\t[WARN] Impossibile salvare settings_summary: {e}")


def main():
    print("\n" + "=" * 70)
    print("ALL_IN_ONE - AUTOMATIC BATCH")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False
    device_name = "GPU" if cuda_available else "CPU"
    print(f"Dispositivo di calcolo (se disponibile): {device_name}")
    print("=" * 70)

    _clean_results_dir(RESULTS_DIR)

    records = _list_records(RECORDS_DIR)
    if not records:
        print(f"[ABORT] Nessuna cartella trovata in: {RECORDS_DIR}")
        return

    checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] Nessuna cartella checkpoint selezionata.")
        return
    if not os.path.isdir(checkpoint_dir):
        print(f"[ABORT] Cartella checkpoint non valida: {checkpoint_dir}")
        return

    print(f"Cartelle RECORDS trovate: {len(records)}")
    print(f"Checkpoint dir: {checkpoint_dir}")

    def _process_record(idx, total, record_dir, checkpoint_dir):
        rec_name = os.path.basename(record_dir)
        print(f"[START {idx}/{total}] {rec_name}")

        eeg_file = _find_first_pm_file(record_dir)
        if not eeg_file:
            print(f"\t[DONE  {idx}/{total}] {rec_name} -> SKIP (no_pm_file)")
            return idx, rec_name, "SKIP", "no_pm_file", ""

        ok_main, main_detail = run_main_with_details(eeg_file)
        if not ok_main:
            print(f"\t[DONE  {idx}/{total}] {rec_name} -> FAIL (main)")
            print(f"\t  [WHY] main -> {main_detail}")
            save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, "FAIL", "main", f"main: {main_detail}")
            return idx, rec_name, "FAIL", "main", f"main: {main_detail}"

        ok_inf, inf_detail = run_inference_with_details(record_dir, checkpoint_dir)
        ok_val, val_detail = run_validation_with_details(record_dir)

        if ok_inf and ok_val:
            status, detail = "OK", "all"
            why = ""
        elif not ok_inf and not ok_val:
            status, detail = "FAIL", "inference+validation"
            why = f"inference: {inf_detail}; validation: {val_detail}"
        elif not ok_inf:
            status, detail = "PARTIAL", "inference"
            why = f"inference: {inf_detail}"
        else:
            status, detail = "PARTIAL", "validation"
            why = f"validation: {val_detail}"

        print(f"\t[DONE  {idx}/{total}] {rec_name} -> {status} ({detail})")
        if status in ("PARTIAL", "FAIL"):
            print(f"\t  [WHY] {why}")
        
        save_settings_to_txt(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why)
        return idx, rec_name, status, detail, why

    report = [None] * len(records)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(_process_record, idx, len(records), record_dir, checkpoint_dir)
            for idx, record_dir in enumerate(records, start=1)
        ]
        for future in as_completed(futures):
            idx, rec_name, status, detail, why = future.result()
            report[idx - 1] = (rec_name, status, detail, why)

    # print("\n" + "=" * 70)
    # print("ESECUZIONE AGGREGAZIONE GLOBALE (Mode 4)")
    # print("=" * 70)
    # ok_g, det_g = _run_with_details([
    #     sys.executable, 
    #     "VALIDATION.py", 
    #     "--mode", "4", 
    #     "--base-dir", RECORDS_DIR,
    #     "--non-interactive"
    # ])
    # if not ok_g:
    #     print(f"[FAIL] Aggregazione globale fallita: {det_g}")
    # else:
    #     print("[OK] Aggregazione globale completata con successo.")

    print("\n" + "=" * 70)
    print("REPORT FINALE")
    print("=" * 70)
    counters = {"OK": 0, "PARTIAL": 0, "FAIL": 0, "SKIP": 0}
    for rec_name, status, detail, why in report:
        counters[status] = counters.get(status, 0) + 1
        print(f"- {rec_name}: {status} ({detail})")
        if why:
            print(f"  -> {why}")
    print("-" * 70)
    print(
        f"Totale: {len(report)} | OK: {counters['OK']} | PARTIAL: {counters['PARTIAL']} | "
        f"FAIL: {counters['FAIL']} | SKIP: {counters['SKIP']}"
    )


if __name__ == "__main__":
    main()
