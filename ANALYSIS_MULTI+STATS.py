import sys
import os

# Add current directory to sys.path to ensure correct imports
sys.path.insert(0, os.getcwd())

import ANALYSIS_MULTI

# Monkey-patch ANALYSIS_MULTI weights selection to avoid Tkinter popup
WEIGHTS_DIR = r"c:\Users\franc\Desktop\Tesi\Codice\python_analysis_tool\network\weights\fixed_csv_best"
ANALYSIS_MULTI._ask_checkpoint_dir = lambda: WEIGHTS_DIR

def main():
    print(f"Avvio di ANALYSIS_MULTI con directory pesi: {WEIGHTS_DIR}")
    ANALYSIS_MULTI.main()

    import VALIDATION
    print("\nEsecuzione di VALIDATION.py opzione 2...")
    VALIDATION.run_coherence_evaluation()
    print("\nEsecuzione di VALIDATION.py opzione 3...")
    VALIDATION.run_durbin_watson_test()
    print("\nEsecuzione di VALIDATION.py opzione 4...")
    VALIDATION.run_global_metric_ranking()

if __name__ == "__main__":
    main()