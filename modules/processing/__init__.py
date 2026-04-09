import sys
import os
import mne
import numpy as np
import pandas
import pandas as pd
import pywt
from scipy.fft import fft
from scipy.signal import lfilter
from .. import CONSTANTS as cst

from .data_loader import DataManager
from .mne_processing import MNEProcessing
from .emotiv_processing import EmotivProcessing
from .validator import verify_signal_integrity

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

if parent_dir not in sys.path:
    sys.path.append(parent_dir)