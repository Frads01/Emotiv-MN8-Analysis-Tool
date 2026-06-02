import json
import math
import os
import sys
from typing import Optional, Union, Any
import numpy as np
import pandas
import pandas as pd
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.signal import lfilter, lfilter_zi, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess
from .. import CONSTANTS as cst

from .std_metrics import StdMetrics
from .utils import *

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

if parent_dir not in sys.path:
    sys.path.append(parent_dir)