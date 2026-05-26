import os
import sys

import numpy as np
from mne.time_frequency import psd_array_multitaper, psd_array_welch
from mne_features.univariate import compute_pow_freq_bands
from scipy.integrate import simpson
from .. import CONSTANTS as cst

from .indexes import Indexes
from .psd import PSD
from .bandpowers import Bandpower
from .variations import Variations
from .utils import *

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

if parent_dir not in sys.path:
    sys.path.append(parent_dir)