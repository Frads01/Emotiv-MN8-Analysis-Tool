"""Recalculate classification metrics from cross-validation JSON state files and export CSV summaries."""

import json
import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox
from sklearn.metrics import f1_score, accuracy_score


def recompute_from_json(json_path, avg="macro"):
    """Recompute fold-wise and aggregate accuracy and F1 score from raw predictions."""
    with open(json_path) as f:
        state = json.load(f)

    accs, f1s = [], []
    fold_accs, fold_f1s = {}, {}

    for _subj, d in sorted(state.items(), key=lambda x: x[1]["fold"]):
        fold_idx = d["fold"]
        pred = np.array(d["pred"])
        true = np.array(d["true"])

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
    """Extract validation scheme, dataset, and hyperparameter tokens from state filename."""
    name = os.path.basename(fpath).replace(".json", "")
    parts = name.split("_state_")
    if len(parts) < 2:
        return "validation", "unknown", name

    validation = parts[0]
    rest = parts[1]

    sub_parts = rest.split("_")
    dataset = sub_parts[0].upper()

    return validation, dataset, name


def process_files(files, selected_averages):
    """Process state JSON files, recompute performance metrics, and export ranking CSV tables."""
    if not selected_averages:
        messagebox.showwarning("Attenzione", "Seleziona almeno un tipo di F1 (avg).")
        return

    model = "TSception"

    for avg_mode in selected_averages:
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

        for (validation, dataset), rows in dataset_groups.items():
            out_dir = f"weights/{model}-{dataset}_val"
            os.makedirs(out_dir, exist_ok=True)

            out_filename = f"{validation}_results_{model}_{dataset}_{avg_mode.upper()}.csv"
            out_path = os.path.join(out_dir, out_filename)

            df = pd.DataFrame(rows).sort_values(by=["acc_mean", "f1_mean"], ascending=False).reset_index(drop=True)
            df.to_csv(out_path, index=False)
            print(f"[OK] Saved: {out_path}")

    messagebox.showinfo("Successo", "Elaborazione completata con successo.")


def main():
    """GUI entrypoint for selecting state JSON files and metric averaging schemes."""
    # Hidden main window for the first dialog
    root = tk.Tk()
    root.withdraw()

    print("[INFO] Select the JSON files...")
    files = filedialog.askopenfilenames(
        title="Seleziona i file JSON di stato",
        filetypes=[("JSON files", "*.json")],
        initialdir=r"./weights"
    )

    if not files:
        print("[INFO] No file selected. Exiting.")
        return

    files = sorted(list(files))

    # Small window with the computation options
    options_win = tk.Toplevel(root)
    options_win.title("Opzioni di Calcolo")
    options_win.geometry("250x180")

    # Keep the focus and block until the window is closed or confirmed
    options_win.grab_set()

    tk.Label(options_win, text="Seleziona i tipi di F1 (avg):", font=("Arial", 10, "bold")).pack(pady=10)

    var_macro = tk.BooleanVar(value=True)
    var_binary = tk.BooleanVar(value=True)
    var_weighted = tk.BooleanVar(value=True)

    tk.Checkbutton(options_win, text="macro", variable=var_macro).pack(anchor="w", padx=40)
    tk.Checkbutton(options_win, text="binary", variable=var_binary).pack(anchor="w", padx=40)
    tk.Checkbutton(options_win, text="weighted", variable=var_weighted).pack(anchor="w", padx=40)

    def on_confirm():
        """Collect the selected averaging schemes, close the dialog and process the files."""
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