import json
import math
import os
import sys
from typing import Optional, Union, Any
import numpy as np
import pandas
import pandas as pd
from scipy.signal import medfilt, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess
from .. import CONSTANTS as cst

from .std_metrics import StdMetrics
from .emotiv_scaler import EmotivScaler
from .utils import *

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

if parent_dir not in sys.path:
    sys.path.append(parent_dir)