import json
import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox
from sklearn.metrics import f1_score, accuracy_score


def recompute_from_json(json_path, avg="macro"):
    with open(json_path) as f:
        state = json.load(f)

    accs, f1s = [], []
    fold_accs, fold_f1s = {}, {}

    for subj, d in sorted(state.items(), key=lambda x: x[1]["fold"]):
        fold_idx = d["fold"]
        pred = np.array(d["pred"])
        true = np.array(d["true"])

        # Ricalcola dalle predizioni grezze (fonte di verità)
        acc = accuracy_score(true, pred)
        f1 = f1_score(true, pred, average=avg, zero_division=0)

        accs.append(acc)
        f1s.append(f1)
        fold_accs[fold_idx] = acc
        fold_f1s[fold_idx] = f1

    return {
        "n_folds_done": len(accs),
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fold_accs": fold_accs,
        "fold_f1s": fold_f1s,
    }


def parse_filename_components(fpath):
    """
    Estrae validation, dataset e hp_str dal pattern:
    {validation}_state_{dataset}_{hyperparams}.json
    """
    name = os.path.basename(fpath).replace(".json", "")
    parts = name.split("_state_")
    if len(parts) < 2:
        # Fallback se il nome non segue rigorosamente il pattern dello stato
        return "validation", "unknown", name

    validation = parts[0]
    rest = parts[1]

    # Estrae il dataset (es. msd, stew, sam40) convertendolo in maiuscolo
    sub_parts = rest.split("_")
    dataset = sub_parts[0].upper()

    return validation, dataset, name


def process_files(files, selected_averages):
    if not selected_averages:
        messagebox.showwarning("Attenzione", "Seleziona almeno un tipo di F1 (avg).")
        return

    model = "TSception"

    # Struttura temporanea per raggruppare i file per dataset e validazione
    for avg_mode in selected_averages:
        # Dizionario per accumulare le righe relative alla specifica combinazione
        # Chiave: (validation, dataset) -> Valore: lista di righe
        dataset_groups = {}

        for fpath in files:
            validation, dataset, hp_str = parse_filename_components(fpath)
            group_key = (validation, dataset)

            if group_key not in dataset_groups:
                dataset_groups[group_key] = []

            metrics = recompute_from_json(fpath, avg=avg_mode)

            row = {
                "model": model,
                "dataset": dataset,
                "eval_scheme": validation.upper(),
                "hp_str": hp_str,
                "n_folds_done": metrics["n_folds_done"],
                "acc_mean": metrics["acc_mean"],
                "acc_std": metrics["acc_std"],
                "f1_mean": metrics["f1_mean"],
                "f1_std": metrics["f1_std"],
                "f1_avg_type": avg_mode,
            }

            fold_accs = metrics["fold_accs"]
            fold_f1s = metrics["fold_f1s"]
            for i in sorted(fold_accs.keys()):
                row[f"fold{i}_acc"] = fold_accs[i]
            for i in sorted(fold_f1s.keys()):
                row[f"fold{i}_f1"] = fold_f1s[i]

            dataset_groups[group_key].append(row)

        # Genera i CSV per ciascun gruppo identificato
        for (validation, dataset), rows in dataset_groups.items():
            out_dir = f"weights/{model}-{dataset}_val"
            os.makedirs(out_dir, exist_ok=True)

            out_filename = f"{validation}_results_{model}_{dataset}_{avg_mode.upper()}.csv"
            out_path = os.path.join(out_dir, out_filename)

            # Riordina in verso decrescente PRIMA per f1_mean e POI per acc_mean
            df = pd.DataFrame(rows).sort_values(by=["acc_mean", "f1_mean"], ascending=False).reset_index(drop=True)
            df.to_csv(out_path, index=False)
            print(f"[OK] Salvato: {out_path}")

    messagebox.showinfo("Successo", "Elaborazione completata con successo.")


def main():
    # Finestra principale nascosta per il primo dialogo
    root = tk.Tk()
    root.withdraw()

    print("[INFO] Seleziona i file JSON...")
    files = filedialog.askopenfilenames(
        title="Seleziona i file JSON di stato",
        filetypes=[("JSON files", "*.json")],
        initialdir=r"./weights"
    )

    if not files:
        print("[INFO] Nessun file selezionato. Uscita.")
        return

    files = sorted(list(files))

    # Creazione della piccola finestra per le opzioni dei parametri
    options_win = tk.Toplevel(root)
    options_win.title("Opzioni di Calcolo")
    options_win.geometry("250x180")

    # Assicura il focus e arresta il flusso fino alla chiusura o conferma
    options_win.grab_set()

    tk.Label(options_win, text="Seleziona i tipi di F1 (avg):", font=("Arial", 10, "bold")).pack(pady=10)

    var_macro = tk.BooleanVar(value=True)
    var_binary = tk.BooleanVar(value=True)
    var_weighted = tk.BooleanVar(value=True)

    tk.Checkbutton(options_win, text="macro", variable=var_macro).pack(anchor="w", padx=40)
    tk.Checkbutton(options_win, text="binary", variable=var_binary).pack(anchor="w", padx=40)
    tk.Checkbutton(options_win, text="weighted", variable=var_weighted).pack(anchor="w", padx=40)

    def on_confirm():
        averages = []
        if var_macro.get(): averages.append("macro")
        if var_binary.get(): averages.append("binary")
        if var_weighted.get(): averages.append("weighted")

        options_win.destroy()
        process_files(files, averages)
        root.destroy()

    tk.Button(options_win, text="Elabora", command=on_confirm, width=15).pack(pady=15)

    root.mainloop()


if __name__ == "__main__":
    main()