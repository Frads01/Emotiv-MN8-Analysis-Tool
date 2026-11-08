"""One-off fix of the NextMind calibration result files (pre-trial waitTime and durations)."""

import os
import glob
import shutil
import pandas as pd

def process_calibration_csv(file_path):
    """Fix the timestamps, per-trial waitTime and totalDuration of a nextmind_calibration_results.csv.

    Always reads the '.bak' backup as the original data source, so running it
    twice does not shift the values twice.
    """
    try:
        backup_path = file_path + ".bak"
        
        # Create the backup before changing anything, if it does not exist yet
        if not os.path.exists(backup_path):
            shutil.copy2(file_path, backup_path)
            print(f"[BACKUP] Original backup created: {backup_path}")

        # ALWAYS read from the original source (the .bak backup)
        df_orig = pd.read_csv(backup_path)
        
        required_cols = {'trialIndex', 'waitTime', 'onsetTime', 'effectiveOnsetTime', 'responseTime', 'trialTime', 'totalDuration'}
        if not required_cols.issubset(df_orig.columns):
            print(f"[SKIP] Missing columns in {file_path}")
            return

        df = df_orig.copy()

        # 1. Recover the ACTUAL pause made BEFORE each trial (original waitTime shifted by 1)
        # For trial 0 the previous pause is 0.0
        pre_trial_wait = df_orig['waitTime'].shift(1).fillna(0.0)

        # 2. Make the waitTime column hold the PRE-TRIAL pause of each trial
        df['waitTime'] = pre_trial_wait

        # 3. Recompute effectiveOnsetTime with the pre-trial waitTime
        df['effectiveOnsetTime'] = df['onsetTime'] - df['waitTime']

        # 4. Recompute totalDuration as pre-trial waitTime + trialTime
        df['totalDuration'] = df['waitTime'] + df['trialTime']

        # 5. Save the fixed CSV with 5-decimal number formatting
        df.to_csv(file_path, index=False, float_format='%.5f')
        print(f"[SUCCESS] waitTime, effectiveOnsetTime and totalDuration updated in: {file_path}")

    except Exception as e:
        print(f"[ERROR] Error while processing {file_path}: {e}")

def main():
    """Fix every nextmind_calibration_results.csv found under RECORDS."""
    records_dir = r"C:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\RECORDS"
    tool_dir = r"/"

    csv_files = glob.glob(os.path.join(records_dir, "**", "nextmind_calibration_results.csv"), recursive=True)
    legacy_files = glob.glob(os.path.join(tool_dir, "../modules", "LEGACY", "**", "nextmind_calibration_results.csv"), recursive=True)
    
    all_files = sorted(list(set(csv_files + legacy_files)))

    if not all_files:
        print("No calibration CSV file found.")
        return

    print(f"\nFound {len(all_files)} CSV files to update:")
    for f in all_files:
        print(f" - {f}")

    print("\nStarting the update...")
    for f in all_files:
        process_calibration_csv(f)

    print("\nProcessing completed for all the files!")

if __name__ == "__main__":
    main()
