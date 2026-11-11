"""Batch execution runner across all recording directories in RECORDS/."""

import contextlib
import glob
import io
import multiprocessing
import os
import re
import shutil
import threading
import time
import traceback
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

RECORDS_DIR = os.path.join(os.getcwd(), "RECORDS")
RESULTS_DIR = os.path.join(os.getcwd(), "RESULTS")
DEFAULT_CHECKPOINT_DIR = os.path.join(os.getcwd(), "network", "weights")

# Recordings processed at the same time, each in its own process. Every
# process holds its own copy of the libraries, of the models and of the
# recording being analysed, so this value is what bounds the RAM in use.
# Processes, not threads: MAIN.main modifies the CONSTANTS module
# (temporary_processing_settings), which threads would share.
MAX_WORKERS = 4

# How many characters of a worker's captured output are reported on failure.
_LOG_TAIL_CHARS = 1500


def _list_records(records_dir):
    """Scan and list valid subject recording directories matching 'Sub<ID>'."""
    if not os.path.isdir(records_dir):
        return []

    from modules.processing.data_loader import DataManager
    notes = DataManager.parse_notes()
    rec_map = notes.get('rec_map', {})

    # Filter for directories matching 'Sub' followed by subject ID
    valid_name = re.compile(r"^Sub\d+")

    records = []
    for d in sorted(os.listdir(records_dir)):
        p = os.path.join(records_dir, d)
        if not (os.path.isdir(p) and valid_name.match(d)):
            continue
        m = re.search(r"Sub(\d+)", d, re.IGNORECASE)
        rec_id = m.group(1) if m else d
        rec_info = rec_map.get(str(rec_id))
        if rec_info and not rec_info.get('is_primary', True):
            continue
        records.append(p)

    return records


def _clean_results_dir(results_dir):
    """Purge and recreate results directory."""
    if os.path.isdir(results_dir):
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)
    print(f"[INIT] RESULTS folder cleaned: {results_dir}")


def _ask_checkpoint_dir():
    """Ask the user for the model weights folder (see modules/analysis_cli.py)."""
    return ask_checkpoint_folder(DEFAULT_CHECKPOINT_DIR)


import MAIN
from network.inference import preload_checkpoints
from modules.logging_utils import warning
from modules.analysis_cli import ask_checkpoint_folder
from modules.analysis_cli import find_first_pm_file as _find_first_pm_file


# Models loaded by this process, by checkpoint folder. Filled on first use, so
# every worker process loads the weights once and reuses them.
_WORKER_MODELS = {}

# Queue on which a worker process reports its progress to the main process,
# which is the only one writing on the console. Set by _init_worker.
_PROGRESS_QUEUE = None


def _short_name(rec_name):
    """``Sub147`` from ``Sub147__035354_26nov04``."""
    return rec_name.split("__")[0]


def _log_line(rec_name, stage, message):
    """Write a timestamped progress line without breaking the progress bar."""
    line = f"[{time.strftime('%H:%M:%S')}] {_short_name(rec_name):<7} | {stage:<11} | {message}"
    if HAS_TQDM:
        tqdm.write(line)
    else:
        print(line, flush=True)


def _report_progress(rec_name, stage, message):
    """Send a progress line of this worker to the main process."""
    # One line per saved segment would flood the console: the end of
    # TASK_RECORD is already announced by the END line.
    if message.startswith("segment saved"):
        return
    if _PROGRESS_QUEUE is not None:
        _PROGRESS_QUEUE.put((rec_name, stage, message))


def _print_progress(progress_queue):
    """Print the progress lines of the workers until the ``None`` sentinel arrives."""
    while True:
        item = progress_queue.get()
        if item is None:
            return
        _log_line(*item)


def _format_duration(seconds):
    """``95`` -> ``1m 35s``."""
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def _init_worker(n_workers, progress_queue=None):
    """Prepare a worker process: progress queue and PyTorch thread limit.

    The threads are limited so the processes do not oversubscribe the CPU.
    """
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = progress_queue
    try:
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, n_workers)))
    except Exception as e:
        warning(f"could not limit the PyTorch threads of the worker: {e}")


def _worker_models(checkpoint_dir):
    """The models of ``checkpoint_dir``, loaded once per process."""
    if checkpoint_dir not in _WORKER_MODELS:
        _WORKER_MODELS[checkpoint_dir] = preload_checkpoints(checkpoint_dir)
    return _WORKER_MODELS[checkpoint_dir]


def run_main_with_details(eeg_file, checkpoint_dir=None, verbose=False):
    """Run MAIN.main (analysis and inference) on a recording.

    Unless ``verbose``, the output is captured so the processes do not
    interleave their logs on the console; its tail is returned on failure.

    Returns:
        tuple: ``(ok, detail, inference)``. ``ok`` is False when the analysis
        raised, with the reason in ``detail``. ``inference`` is the
        ``{"ok", "error"}`` dict returned by MAIN.main.
    """
    buffer = io.StringIO()
    try:
        with contextlib.ExitStack() as stack:
            if not verbose:
                stack.enter_context(contextlib.redirect_stdout(buffer))
                stack.enter_context(contextlib.redirect_stderr(buffer))
            models = _worker_models(checkpoint_dir) if checkpoint_dir else None
            inference = MAIN.main(raw_path_csv=eeg_file, checkpoint_dir=checkpoint_dir,
                                  preloaded_models=models)
        return True, "", inference or {"ok": False, "error": "no inference status returned"}
    except Exception as e:
        detail = f"{type(e).__name__}: {e}"
        log_tail = buffer.getvalue()[-_LOG_TAIL_CHARS:].strip()
        if log_tail:
            detail += f" | Log: {log_tail}"
        else:
            detail += f" | {traceback.format_exc(limit=3)}"
        return False, detail, {"ok": False, "error": "analysis failed"}


def _process_record(idx, record_dir, checkpoint_dir, verbose=False):
    """Analyse one recording; runs in a worker process.

    Returns:
        tuple: ``(idx, rec_name, status, detail, why, elapsed_seconds)``.
    """
    rec_name = os.path.basename(record_dir)
    t_start = time.perf_counter()

    sub_res = os.path.join(RESULTS_DIR, rec_name)
    if os.path.isdir(sub_res):
        shutil.rmtree(sub_res)

    eeg_file = _find_first_pm_file(record_dir)
    if not eeg_file:
        return idx, rec_name, "SKIP", "no_pm_file", "", time.perf_counter() - t_start

    # MAIN.main runs the analysis and, on a thread of its own, the inference,
    # whose predictions it then merges into the metric files.
    MAIN.set_progress_listener(
        lambda stage, message: _report_progress(rec_name, stage, message))
    try:
        ok_main, main_detail, inference = run_main_with_details(
            eeg_file, checkpoint_dir=checkpoint_dir, verbose=verbose)
    finally:
        MAIN.set_progress_listener(None)
    if not ok_main:
        status, detail, why = "FAIL", "main", f"main: {main_detail}"
    elif not inference.get("ok"):
        status, detail, why = "PARTIAL", "inference", f"inference: {inference.get('error', '')}"
    else:
        status, detail, why = "OK", "all", ""

    save_settings_to_json(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why)
    gc.collect()
    return idx, rec_name, status, detail, why, time.perf_counter() - t_start


def _to_json_compatible(val):
    """Recursively convert objects to JSON-serializable types."""
    import numpy as np
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple, set)):
        return [_to_json_compatible(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_compatible(v) for k, v in val.items()}
    return str(val)


def _get_current_constants():
    """Extract normalized dictionary of uppercase constants from modules.CONSTANTS."""
    import modules.CONSTANTS as cst
    constants = {}
    for attr in dir(cst):
        if attr.isupper() and not attr.startswith('__'):
            val = getattr(cst, attr)
            if callable(val) or type(val).__name__ == 'module':
                continue
            constants[attr] = _to_json_compatible(val)
    return constants


def _get_checkpoint_manifest(checkpoint_dir):
    """Extract metadata (size, mtime) of model checkpoints for caching check."""
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return {}
    manifest = {}
    pt_files = sorted(glob.glob(os.path.join(checkpoint_dir, '**', '*.pt'), recursive=True))
    for fp in pt_files:
        rel = os.path.relpath(fp, checkpoint_dir)
        manifest[rel] = {
            "size": os.path.getsize(fp),
            "mtime": os.path.getmtime(fp),
        }
    return manifest


def save_settings_to_json(record_dir, eeg_file, checkpoint_dir, rec_name, status, detail, why):
    """Export analysis configuration and session parameters to JSON file."""
    try:
        from datetime import datetime
        import json

        save_dir = os.path.join(RESULTS_DIR, rec_name)
        os.makedirs(save_dir, exist_ok=True)
        settings_file = os.path.join(save_dir, "analysis_settings.json")

        legacy_txt = os.path.join(save_dir, "analysis_settings.txt")
        if os.path.isfile(legacy_txt):
            try:
                os.remove(legacy_txt)
            except OSError as e:
                warning(f"could not remove the old settings.txt: {e}")

        data = {
            "session": {
                "record_name": rec_name,
                "record_dir": os.path.abspath(record_dir) if record_dir else None,
                "eeg_file": os.path.abspath(eeg_file) if eeg_file else None,
                "checkpoint_dir": os.path.abspath(checkpoint_dir) if checkpoint_dir else None,
                "status": status,
                "detail": detail,
                "error": why,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "constants": _get_current_constants(),
            "checkpoints": _get_checkpoint_manifest(checkpoint_dir),
        }

        with open(settings_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"\t[WARN] Could not save analysis_settings.json: {e}")


save_settings_to_txt = save_settings_to_json


def _is_record_up_to_date(rec_name, checkpoint_dir, current_constants, current_manifest):
    """Verify if subject outputs exist and match current CONSTANTS and checkpoint weights."""
    import json
    from datetime import datetime

    save_dir = os.path.join(RESULTS_DIR, rec_name)
    settings_json = os.path.join(save_dir, "analysis_settings.json")
    settings_txt = os.path.join(save_dir, "analysis_settings.txt")

    # Check key output artifacts
    if not os.path.isdir(save_dir):
        return False
    task_rec = os.path.join(save_dir, "TASK_RECORD")
    if not os.path.isdir(task_rec):
        return False
    if not os.path.isdir(os.path.join(task_rec, "ANALYSIS_RES")):
        return False
    if not os.path.isdir(os.path.join(task_rec, "INFERENCE")):
        return False
    if not any(d.startswith("FULL_RECORD") and os.path.isdir(os.path.join(save_dir, d)) for d in os.listdir(save_dir)):
        return False

    # Migrate legacy txt if json is missing but outputs are intact
    if not os.path.isfile(settings_json) and os.path.isfile(settings_txt):
        try:
            data = {
                "session": {
                    "record_name": rec_name,
                    "record_dir": None,
                    "eeg_file": None,
                    "checkpoint_dir": os.path.abspath(checkpoint_dir) if checkpoint_dir else None,
                    "status": "OK",
                    "detail": "migrated_from_legacy_txt",
                    "error": "",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
                "constants": current_constants,
                "checkpoints": current_manifest,
            }
            with open(settings_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            try:
                os.remove(settings_txt)
            except OSError as e:
                warning(f"could not remove the outdated settings.txt: {e}")
            return True
        except Exception as e:
            warning(f"could not convert the old settings.txt of {rec_name}, "
                    f"the record will be reprocessed: {e}")
            return False

    if not os.path.isfile(settings_json):
        return False

    try:
        with open(settings_json, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("session", {}).get("status") != "OK":
            return False
        if saved.get("constants") != current_constants:
            return False
        if current_manifest and saved.get("checkpoints") != current_manifest:
            return False
        return True
    except Exception as e:
        warning(f"could not read settings.json of {rec_name}, "
                f"the record will be reprocessed: {e}")
        return False


def main(force=False, checkpoint_dir=None, max_workers=None):
    """Execute batch processing pipeline across all subject recordings.

    Args:
        force: clean RESULTS and reprocess every recording.
        checkpoint_dir: folder with the model weights; asked when missing.
        max_workers: recordings processed at the same time (default ``MAX_WORKERS``).
    """
    print("\n" + "=" * 70)
    print("ALL_IN_ONE - AUTOMATIC BATCH")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False
    device_name = "GPU" if cuda_available else "CPU"
    print(f"Compute device (if available): {device_name}")
    print("=" * 70)

    if force:
        _clean_results_dir(RESULTS_DIR)
    else:
        os.makedirs(RESULTS_DIR, exist_ok=True)

    records = _list_records(RECORDS_DIR)
    if not records:
        print(f"[ABORT] No folder found in: {RECORDS_DIR}")
        return

    if not checkpoint_dir:
        checkpoint_dir = _ask_checkpoint_dir()
    if not checkpoint_dir:
        print("[ABORT] No checkpoint folder selected.")
        return
    if not os.path.isdir(checkpoint_dir):
        print(f"[ABORT] Invalid checkpoint folder: {checkpoint_dir}")
        return

    print(f"RECORDS folders found: {len(records)}")
    print(f"Checkpoint dir: {checkpoint_dir}")

    current_constants = _get_current_constants()
    current_manifest = _get_checkpoint_manifest(checkpoint_dir)

    cached_map = {}
    if not force:
        for r in records:
            r_name = os.path.basename(r)
            cached_map[r_name] = _is_record_up_to_date(r_name, checkpoint_dir, current_constants, current_manifest)
    else:
        for r in records:
            cached_map[os.path.basename(r)] = False

    cached_count = sum(1 for v in cached_map.values() if v)
    if cached_count > 0:
        print(f"[CACHE] {cached_count}/{len(records)} recordings already up to date with CONSTANTS and checkpoints.")

    if cached_count == len(records):
        print("[CACHE] All the recordings are already processed and consistent. Nothing to recompute.")
        report = [(os.path.basename(r), "OK", "cached", "") for r in records]
        print("\n" + "=" * 70)
        print("REPORT FINALE")
        print("=" * 70)
        for rec_name, status, detail, why in report:
            print(f"- {rec_name}: {status} ({detail})")
        print("-" * 70)
        print(f"Totale: {len(report)} | OK: {len(report)} | PARTIAL: 0 | FAIL: 0 | SKIP: 0")
        return

    report = [None] * len(records)
    pending = []
    for idx, record_dir in enumerate(records, start=1):
        rec_name = os.path.basename(record_dir)
        if cached_map.get(rec_name, False):
            report[idx - 1] = (rec_name, "OK", "cached", "")
        else:
            pending.append((idx, record_dir))

    n_workers = max(1, min(max_workers or MAX_WORKERS, len(pending)))
    print(f"Recordings to process: {len(pending)} | parallel processes: {n_workers}")
    pbar = tqdm(total=len(pending), desc="Elaborazione Registrazioni", unit="rec") if HAS_TQDM else None

    # "spawn" on every platform: each worker starts from a clean interpreter
    # with its own CONSTANTS module and its own models.
    mp_context = multiprocessing.get_context("spawn")
    progress_queue = mp_context.Queue()
    printer = threading.Thread(target=_print_progress, args=(progress_queue,),
                               name="Thread-PROGRESS", daemon=True)
    printer.start()

    durations = {}
    batch_start = time.perf_counter()
    done = 0
    try:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context,
                                 initializer=_init_worker,
                                 initargs=(n_workers, progress_queue)) as executor:
            futures = {
                executor.submit(_process_record, idx, record_dir, checkpoint_dir, False): (idx, record_dir)
                for idx, record_dir in pending
            }
            for future in as_completed(futures):
                idx, record_dir = futures[future]
                elapsed = None
                try:
                    idx, rec_name, status, detail, why, elapsed = future.result()
                except Exception as e:
                    # The worker process died (e.g. out of memory) before returning
                    rec_name, status, detail = os.path.basename(record_dir), "FAIL", "worker"
                    why = f"worker: {type(e).__name__}: {e}"
                report[idx - 1] = (rec_name, status, detail, why)
                durations[rec_name] = elapsed
                done += 1
                took = f" in {_format_duration(elapsed)}" if elapsed is not None else ""
                progress_queue.put((rec_name, "DONE", f"{status}{took} ({done}/{len(pending)} completed)"))
                if pbar:
                    pbar.set_postfix_str(f"Ultimo: {_short_name(rec_name)} ({status})")
                    pbar.update(1)
    finally:
        # Let the printer flush what is left, then stop it
        progress_queue.put(None)
        printer.join(timeout=10)

    if pbar:
        pbar.close()

    print("\n" + "=" * 70)
    print("REPORT FINALE")
    print("=" * 70)
    counters = {"OK": 0, "PARTIAL": 0, "FAIL": 0, "SKIP": 0}
    for rec_name, status, detail, why in report:
        counters[status] = counters.get(status, 0) + 1
        elapsed = durations.get(rec_name)
        took = f", {_format_duration(elapsed)}" if elapsed is not None else ""
        print(f"- {rec_name}: {status} ({detail}{took})")
        if why:
            print(f"  -> {why}")
    print("-" * 70)
    print(
        f"Totale: {len(report)} | OK: {counters['OK']} | PARTIAL: {counters['PARTIAL']} | "
        f"FAIL: {counters['FAIL']} | SKIP: {counters['SKIP']} | "
        f"Tempo: {_format_duration(time.perf_counter() - batch_start)}"
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-subject batch analysis.")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all records.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory containing model checkpoints.")
    parser.add_argument("--workers", type=int, default=None,
                        help=f"Recordings processed at the same time (default: {MAX_WORKERS}).")
    args = parser.parse_args()
    main(force=args.force, checkpoint_dir=args.checkpoint_dir, max_workers=args.workers)
