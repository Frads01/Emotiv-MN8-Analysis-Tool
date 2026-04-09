import os
import tkinter as tk
from tkinter import filedialog
import csv


def analizza_struttura_csv(file_path):
    """
    Legge il CSV usando la virgola.
    Se la prima riga è sporca (non ha virgole), passa alla seconda.
    """
    try:
        with open(file_path, mode='r', encoding='utf-8', errors='ignore') as f:
            prima_riga = f.readline().strip()

            # Se la riga 1 non contiene virgole o è un'intestazione di testo (---)
            # consideriamo l'header alla riga 2
            if "," not in prima_riga or prima_riga.startswith("---"):
                header_line = f.readline().strip()
            else:
                header_line = prima_riga

            if not header_line:
                return "File vuoto o intestazione non trovata"

            # Leggiamo i label usando la virgola
            reader = csv.reader([header_line], delimiter=',')
            headers = next(reader)

            # Pulizia spazi e rimozione eventuali campi vuoti
            labels = [h.strip() for h in headers if h.strip()]
            num_columns = len(labels)

            # Formattazione per la stampa (mostriamo i primi 12 label se sono troppi)
            labels_preview = ", ".join(labels[:12])
            if num_columns > 12:
                labels_preview += f" ... (+ altre {num_columns - 12} colonne)"

            return f"Colonne: {num_columns} | Labels: {labels_preview}"

    except Exception as e:
        return f"Errore lettura: {e}"


def seleziona_cartella():
    """Finestra di selezione cartella in topmost."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    percorso = filedialog.askdirectory(title="Seleziona la cartella da analizzare")
    root.destroy()
    return percorso


def stampa_contenuto_ricorsivo(cartella_base):
    print(f"\n--- ANALISI CARTELLA: {cartella_base} ---\n")

    for root, dirs, files in os.walk(cartella_base):
        # Calcola la profondità per l'indentazione
        profondita = root.replace(cartella_base, '').count(os.sep)
        indent = "    " * profondita

        # Nome cartella originale (case-sensitive)
        nome_cartella = os.path.basename(root)
        if nome_cartella:
            print(f"{indent}📁 {nome_cartella}/")

        file_indent = "    " * (profondita + 1)

        # Ordiniamo i file alfabeticamente mantenendo il case originale
        for nome_file in sorted(files):
            print(f"{file_indent}📄 {nome_file}")

            # Se è un CSV, analizziamo la struttura
            if nome_file.lower().endswith('.csv'):
                full_path = os.path.join(root, nome_file)
                info_csv = analizza_struttura_csv(full_path)
                print(f"{file_indent}   └─ 📊 {info_csv}")


if __name__ == "__main__":
    path = seleziona_cartella()

    if path:
        stampa_contenuto_ricorsivo(path)
        print("\n--- Fine Report ---")
    else:
        print("Nessuna cartella selezionata.")