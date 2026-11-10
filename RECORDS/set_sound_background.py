"""Set the background sound used during the calibrations and Vise Challenges.

Minimal Tkinter UI: pick a recording folder on the left, choose the sound
category of each ``NextmindCalibration`` / ``ViseChallenge`` row on the right,
then press "Save". The value goes in the ``marker_value`` column of the
``*_intervalMarker.csv`` file; every other row and column is left untouched.

Categories:
    0 -- not defined
    1 -- no sound
    2 -- ambient
    3 -- office

Run with: ``python RECORDS/set_sound_background.py``
"""

import csv
import io
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

RECORDS_DIR = Path(__file__).resolve().parent
SOUND_TYPES = ("NextmindCalibration", "ViseChallenge")
CHOICES = ["0 - not defined", "1 - no sound", "2 - ambient", "3 - office"]


def find_marker_file(rec_dir):
    """The ``*_intervalMarker.csv`` of a recording folder, or None."""
    files = sorted(rec_dir.glob("*_intervalMarker.csv"))
    return files[0] if files else None


def read_markers(path):
    """Read the marker file keeping its line terminator.

    Returns:
        tuple: (header, rows, line terminator), rows as lists of strings.
    """
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    reader = csv.reader(io.StringIO(raw, newline=""))
    header = next(reader)
    rows = [r for r in reader if r]
    return header, rows, newline


def write_markers(path, header, rows, newline):
    """Write the marker file back, with a one-time ``.bak`` copy of the original."""
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator=newline)
    writer.writerow(header)
    writer.writerows(rows)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def sound_summary(rec_dir):
    """Short text with the current codes, e.g. ``C: 1 2 | V: 3 0``."""
    path = find_marker_file(rec_dir)
    if not path:
        return "no marker file"
    try:
        header, rows, _ = read_markers(path)
        i_type, i_val = header.index("type"), header.index("marker_value")
    except (ValueError, StopIteration, UnicodeDecodeError):
        return "unreadable"
    cal = [r[i_val] for r in rows if r[i_type] == "NextmindCalibration"]
    vise = [r[i_val] for r in rows if r[i_type] == "ViseChallenge"]
    return f"C: {' '.join(cal) or '-'} | V: {' '.join(vise) or '-'}"


class SoundApp:
    """Folder list on the left, editor of the selected marker file on the right."""

    def __init__(self, root):
        self.root = root
        root.title("Background sound - intervalMarker")
        root.geometry("820x460")

        self.folders = sorted(
            d for d in RECORDS_DIR.iterdir()
            if d.is_dir() and d.name.startswith("Sub")
        )
        self.current = None  # (path, header, rows, newline)
        self.row_vars = []   # (row index, StringVar)

        left = ttk.Frame(root, padding=6)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Recording").pack(anchor="w")
        self.listbox = tk.Listbox(left, width=46, exportselection=False, font=("Consolas", 9))
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.load_selected())
        self.refresh_list()

        right = ttk.Frame(root, padding=6)
        right.pack(side="left", fill="both", expand=True)
        self.title_lbl = ttk.Label(right, text="Select a recording", font=("Arial", 10, "bold"))
        self.title_lbl.pack(anchor="w")

        all_row = ttk.Frame(right)
        all_row.pack(fill="x", pady=6)
        ttk.Label(all_row, text="Set all to:").pack(side="left")
        self.all_var = tk.StringVar(value=CHOICES[0])
        ttk.Combobox(all_row, textvariable=self.all_var, values=CHOICES,
                     state="readonly", width=18).pack(side="left", padx=4)
        ttk.Button(all_row, text="Apply", command=self.apply_all).pack(side="left")

        self.rows_frame = ttk.Frame(right)
        self.rows_frame.pack(fill="both", expand=True)

        bottom = ttk.Frame(right)
        bottom.pack(fill="x")
        self.status = ttk.Label(bottom, text="", foreground="#27ae60")
        self.status.pack(side="left")
        ttk.Button(bottom, text="Save", command=self.save).pack(side="right")

    def refresh_list(self):
        """Fill the folder list with the current codes of each recording."""
        sel = self.listbox.curselection()
        self.listbox.delete(0, "end")
        for d in self.folders:
            self.listbox.insert("end", f"{d.name.split('__')[0]:<8} {sound_summary(d)}")
        if sel:
            self.listbox.selection_set(sel[0])

    def load_selected(self):
        """Show one combobox per calibration / Vise row of the selected recording."""
        sel = self.listbox.curselection()
        if not sel:
            return
        rec_dir = self.folders[sel[0]]
        for w in self.rows_frame.winfo_children():
            w.destroy()
        self.row_vars = []
        self.current = None
        self.status.config(text="")

        path = find_marker_file(rec_dir)
        self.title_lbl.config(text=rec_dir.name)
        if not path:
            ttk.Label(self.rows_frame, text="No *_intervalMarker.csv in this folder").pack(anchor="w")
            return
        header, rows, newline = read_markers(path)
        i_type, i_val = header.index("type"), header.index("marker_value")
        i_dur = header.index("duration")
        self.current = (path, header, rows, newline)

        counters = {t: 0 for t in SOUND_TYPES}
        for idx, r in enumerate(rows):
            if r[i_type] not in SOUND_TYPES:
                continue
            counters[r[i_type]] += 1
            line = ttk.Frame(self.rows_frame)
            line.pack(fill="x", pady=2)
            dur = float(r[i_dur]) if r[i_dur] else 0.0
            note = "  (duration 0, ignored)" if dur <= 0 else ""
            ttk.Label(line, text=f"{r[i_type]} #{counters[r[i_type]]}  [{dur:.0f} s]{note}",
                      width=44).pack(side="left")
            code = r[i_val] if r[i_val] in ("0", "1", "2", "3") else "0"
            var = tk.StringVar(value=CHOICES[int(code)])
            ttk.Combobox(line, textvariable=var, values=CHOICES,
                         state="readonly", width=18).pack(side="left")
            self.row_vars.append((idx, var))

        if not self.row_vars:
            ttk.Label(self.rows_frame, text="No calibration / Vise rows in this file").pack(anchor="w")

    def apply_all(self):
        """Copy the "Set all to" value into every row (not saved yet)."""
        for _, var in self.row_vars:
            var.set(self.all_var.get())

    def save(self):
        """Write the chosen codes in ``marker_value`` and refresh the list."""
        if not self.current:
            return
        path, header, rows, newline = self.current
        i_val = header.index("marker_value")
        for idx, var in self.row_vars:
            rows[idx][i_val] = var.get().split(" ", 1)[0]
        try:
            write_markers(path, header, rows, newline)
        except OSError as e:
            messagebox.showerror("Save failed", str(e), parent=self.root)
            return
        self.status.config(text=f"Saved {path.name}")
        self.refresh_list()


if __name__ == "__main__":
    root = tk.Tk()
    SoundApp(root)
    root.mainloop()
