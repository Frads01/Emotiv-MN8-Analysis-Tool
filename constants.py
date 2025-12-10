import numpy as np

STROOP_PATH = "records/stroop_251106_155628/stroop_MN8_413186_2025.11.06T15.54.52+01.00.edf"

BLCLOSED_PATH = "records/bl_closed_251106_155156/bl_closed_MN8_413186_2025.11.06T15.51.33+01.00.edf"

BLOPEN_PATH = "records/bl_open_251106_155120/bl_open_MN8_413186_2025.11.06T15.50.56+01.00.edf"

BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'gamma': (25, 45)
}

# Coefficienti fissi forniti (validi per 128Hz)
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}