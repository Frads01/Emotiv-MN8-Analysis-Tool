"""
modules.analysis_cli
====================
User prompts shared by the analysis runners (``ANALYSIS_SINGLE.py`` and
``ANALYSIS_MULTI.py``).

The starting folder of the dialog is passed as an argument, so the helpers do
not depend on a module-level constant and can be reused with other paths.
"""

import glob
import os
import tkinter as tk
from tkinter import filedialog

__all__ = ["ask_checkpoint_folder", "find_first_pm_file"]


def find_first_pm_file(record_dir):
    """Return the first ``*.pm.bp*.csv`` file in a recording folder.

    Args:
        record_dir: recording folder to search (not recursive).

    Returns:
        str | None: path of the first match in alphabetical order, or ``None``
        if the folder contains no Emotiv performance-metrics export.
    """
    matches = sorted(glob.glob(os.path.join(record_dir, "*.pm.bp*.csv")))
    return matches[0] if matches else None


def ask_checkpoint_folder(default_folder=None, title=None):
    """Open a folder-picker dialog for the model weights.

    The dialog is brought to the front and its Tk root is destroyed right
    after the choice, so no empty Tk window is left around.

    Args:
        default_folder: folder to start from. If it does not exist, or is not
            given, the dialog starts from the current working directory.
        title: window title. If not given, the default (Italian) title is used.

    Returns:
        str | None: the selected path, or ``None`` if the user cancels.
    """
    if default_folder and os.path.isdir(default_folder):
        initial_folder = default_folder
    else:
        initial_folder = os.getcwd()

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        title=title or "Seleziona la cartella con i pesi/checkpoint",
        initialdir=initial_folder,
    )
    root.destroy()
    return selected or None
