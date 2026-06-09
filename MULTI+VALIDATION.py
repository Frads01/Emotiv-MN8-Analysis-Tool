import sys
import os
import re
import subprocess

# Add current directory to sys.path to ensure correct imports
sys.path.insert(0, os.getcwd())

import ANALYSIS_MULTI

# Monkey-patch ANALYSIS_MULTI weights selection to avoid Tkinter popup
WEIGHTS_DIR = r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\network\weights\fixed_csv_best"
ANALYSIS_MULTI._ask_checkpoint_dir = lambda: WEIGHTS_DIR

def get_records():
    records_dir = os.path.join(os.getcwd(), "RECORDS")
    if not os.path.isdir(records_dir):
        return []
    valid_name = re.compile(r"^Sub\d+")
    return sorted(
        os.path.join(records_dir, d)
        for d in os.listdir(records_dir)
        if os.path.isdir(os.path.join(records_dir, d)) and valid_name.match(d)
    )

def main():
    print(f"Avvio di ANALYSIS_MULTI con directory pesi: {WEIGHTS_DIR}")
    ANALYSIS_MULTI.main()

    records = get_records()
    if not records:
        print("Nessun soggetto trovato nella cartella RECORDS.")
        return

    while True:
        print("\nSoggetti disponibili per la visualizzazione delle curve (VALIDATION.py opzione 1):")
        for idx, rec in enumerate(records, start=1):
            print(f"  {idx} -- {os.path.basename(rec)}")
        print(f"  {len(records) + 1} -- Esegui per tutti i soggetti")
        print("  0 -- Esci")

        try:
            scelta = input(f"Scegli un'opzione [0-{len(records) + 1}]: ").strip()
            if scelta == '0':
                print("Uscita.")
                break
            if not scelta:
                continue
            
            scelta_idx = int(scelta)
            if 1 <= scelta_idx <= len(records):
                selected_records = [records[scelta_idx - 1]]
            elif scelta_idx == len(records) + 1:
                selected_records = records
            else:
                print("Selezione non valida.")
                continue
        except ValueError:
            print("Scelta non numerica.")
            continue

        for rec in selected_records:
            print(f"\nVisualizzazione curve per il soggetto: {os.path.basename(rec)}")
            subprocess.run([
                sys.executable,
                "VALIDATION.py",
                "--mode", "1",
                "--base-dir", rec
            ])

if __name__ == "__main__":
    main()