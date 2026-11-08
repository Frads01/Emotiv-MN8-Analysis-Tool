"""
modules.processing
==================
Reading the recordings and conditioning the signal, upstream of everything
else.

- :class:`DataManager` - finds the folders of a recording, reads the markers
  and the Emotiv files, and resolves **split sessions**: two subjects have
  their recording spread over two folders, mapped in ``RECORDS/notes.csv``.
  For this reason the folders in ``RECORDS/`` must never be read one by one:
  always use ``DataManager.get_subject_recording_folders()``, otherwise one
  subject ends up with no data and another with half of it.
- :class:`MNEProcessing` - notch and band-pass filters, DC offset removal,
  splitting into overlapping epochs.
- ``verify_signal_integrity`` - signal integrity check.

This file only exposes the public interface of the package. It does not import
libraries on behalf of the submodules: each one declares its own dependencies.
"""

from .data_loader import DataManager
from .mne_processing import MNEProcessing
from .validator import verify_signal_integrity

__all__ = [
    "DataManager",
    "MNEProcessing",
    "verify_signal_integrity",
]
