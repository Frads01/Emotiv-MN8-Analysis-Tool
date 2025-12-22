import os
import shutil
import random


def process_eeg_folders_with_report():
    # --- CONFIGURAZIONE PERCORSI ---
    base_src_dir = "Merged_Preprocessed_DAT_NPY_128"
    base_dst_dir = "Mixed_Preprocessed_DAT_NPY_128"

    # Cartelle sorgenti
    src_relax = os.path.join(base_src_dir, "Relax")
    # Usiamo un dizionario per mappare il nome "logico" al percorso reale
    src_stress_dirs = {
        "Arithmetic": os.path.join(base_src_dir, "Arithmetic_Stress"),
        "Mirror": os.path.join(base_src_dir, "Mirror_Image_Stress"),
        "Stroop": os.path.join(base_src_dir, "Stroop_Stress")
    }

    # Cartelle destinazione
    dst_relax = os.path.join(base_dst_dir, "Relax")
    dst_stress = os.path.join(base_dst_dir, "Stress")

    # Struttura per il report finale: { "NomeSorgente": [lista_file_copiati] }
    report = {
        "Relax": [],
        "Arithmetic": [],
        "Mirror": [],
        "Stroop": []
    }

    # Pulizia/Creazione cartelle destinazione
    if os.path.exists(base_dst_dir):
        shutil.rmtree(base_dst_dir)
    os.makedirs(dst_relax)
    os.makedirs(dst_stress)

    # --- FASE 1: GESTIONE RELAX ---
    print("--- Elaborazione RELAX ---")
    if os.path.exists(src_relax):
        relax_files = [f for f in os.listdir(src_relax) if f.endswith('.npy')]
        n_relax = len(relax_files)

        for f in relax_files:
            shutil.copy2(os.path.join(src_relax, f), os.path.join(dst_relax, f))
            # Aggiungiamo al report
            report["Relax"].append(f)
    else:
        print(f"Errore: {src_relax} non trovata.")
        n_relax = 0

    # --- FASE 2: GESTIONE STRESS ---
    print("--- Elaborazione STRESS ---")

    # Calcolo quote
    num_sources = len(src_stress_dirs)
    if n_relax > 0:
        base_count = n_relax // num_sources
        remainder = n_relax % num_sources
    else:
        base_count = 0
        remainder = 0

    # Set per evitare duplicati di nome nella cartella target Stress
    existing_filenames = set()

    for i, (stress_type, src_path) in enumerate(src_stress_dirs.items()):
        if not os.path.exists(src_path):
            print(f"Saltata {stress_type}: percorso non trovato.")
            continue

        # Target per questa specifica cartella
        target_quota = base_count + (1 if i < remainder else 0)

        # Lista file disponibili mescolata
        available_files = [f for f in os.listdir(src_path) if f.endswith('.npy')]
        random.shuffle(available_files)

        copied_count = 0

        for filename in available_files:
            # Stop se quota raggiunta
            if copied_count >= target_quota:
                break

            # Controllo collisione (scarta se esiste già)
            if filename in existing_filenames:
                continue

                # Copia
            src_file = os.path.join(src_path, filename)
            dst_file = os.path.join(dst_stress, filename)
            shutil.copy2(src_file, dst_file)

            # Aggiornamento tracking
            existing_filenames.add(filename)
            report[stress_type].append(filename)  # Aggiungi al report
            copied_count += 1

    # --- STAMPA DEL REPORT FINALE ---
    print("\n" + "=" * 50)
    print("REPORT DI COPIA FILE")
    print("=" * 50)

    total_stress_copied = 0

    # Ordiniamo le chiavi per stampare prima Relax, poi le stress
    categories = ["Relax", "Arithmetic", "Mirror", "Stroop"]

    for category in categories:
        files_list = report.get(category, [])
        count = len(files_list)

        if category != "Relax":
            total_stress_copied += count

        print(f"\nSORGENTE: {category.upper()}")
        print(f"File copiati: {count}")
        print("-" * 20)
        # Stampa la lista dei file (indentata)
        if count > 0:
            # Ordina alfabeticamente per leggibilità
            for f in sorted(files_list):
                print(f"  - {f}")
        else:
            print("  (Nessun file copiato)")

    print("\n" + "=" * 50)
    print(f"BILANCIAMENTO FINALE:")
    print(f"Totale Relax : {len(report['Relax'])}")
    print(f"Totale Stress: {total_stress_copied}")

    if len(report['Relax']) == total_stress_copied:
        print("ESITO: Perfettamente bilanciato.")
    else:
        print("ESITO: Sbilanciato (controllare disponibilità file o collisioni nomi).")
    print("=" * 50)


if __name__ == "__main__":
    process_eeg_folders_with_report()