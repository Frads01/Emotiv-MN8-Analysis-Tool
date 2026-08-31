import os
import glob
import shutil
import pandas as pd

def process_calibration_csv(file_path):
    """
    Corregge i timestamp, il waitTime per trial e il totalDuration di un file nextmind_calibration_results.csv.
    Utilizza sempre il file di backup '.bak' come fonte dati originale per evitare doppi shift.
    """
    try:
        backup_path = file_path + ".bak"
        
        # Se il backup non esiste, crealo prima di modificare
        if not os.path.exists(backup_path):
            shutil.copy2(file_path, backup_path)
            print(f"[BACKUP] Creato backup originale: {backup_path}")

        # Legge SEMPRE dalla sorgente originale (il backup .bak)
        df_orig = pd.read_csv(backup_path)
        
        required_cols = {'trialIndex', 'waitTime', 'onsetTime', 'effectiveOnsetTime', 'responseTime', 'trialTime', 'totalDuration'}
        if not required_cols.issubset(df_orig.columns):
            print(f"[SKIP] Colonne mancanti in {file_path}")
            return

        df = df_orig.copy()

        # 1. Recupera la pausa REALE eseguita PRIMA di ogni trial (shift 1 del waitTime originale)
        # Per il trial 0, la pausa precedente è 0.0
        pre_trial_wait = df_orig['waitTime'].shift(1).fillna(0.0)

        # 2. Aggiorna la colonna waitTime in modo che rappresenti la pausa PRE-TRIAL per ciascun trial
        df['waitTime'] = pre_trial_wait

        # 3. Ricalcola effectiveOnsetTime con il waitTime pre-trial
        df['effectiveOnsetTime'] = df['onsetTime'] - df['waitTime']

        # 4. Ricalcola totalDuration sommando il waitTime pre-trial a trialTime
        df['totalDuration'] = df['waitTime'] + df['trialTime']

        # 5. Salva il file CSV corretto mantenendo la formattazione numerica a 5 decimali
        df.to_csv(file_path, index=False, float_format='%.5f')
        print(f"[SUCCESS] Aggiornati waitTime, effectiveOnsetTime e totalDuration in: {file_path}")

    except Exception as e:
        print(f"[ERRORE] Errore nell'elaborazione di {file_path}: {e}")

def main():
    records_dir = r"C:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\RECORDS"
    tool_dir = r"/"

    csv_files = glob.glob(os.path.join(records_dir, "**", "nextmind_calibration_results.csv"), recursive=True)
    legacy_files = glob.glob(os.path.join(tool_dir, "../modules", "LEGACY", "**", "nextmind_calibration_results.csv"), recursive=True)
    
    all_files = sorted(list(set(csv_files + legacy_files)))

    if not all_files:
        print("Nessun file CSV di calibrazione trovato.")
        return

    print(f"\nTrovati {len(all_files)} file CSV da aggiornare:")
    for f in all_files:
        print(f" - {f}")

    print("\nInizio aggiornamento...")
    for f in all_files:
        process_calibration_csv(f)

    print("\nElaborazione completata per tutti i file!")

if __name__ == "__main__":
    main()
