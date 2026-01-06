import numpy as np


# --- PATHS ---
STROOP_PATH = "records/stroop_251106_155628/stroop_MN8_413186_2025.11.06T15.54.52+01.00.edf"
STROOP_PATH_CSV = "records/stroop_251106_155628/stroop_MN8_413186_2025.11.06T15.54.52+01.00.md.pm.bp.csv"

BLCLOSED_PATH = "records/bl_closed_251106_155156/bl_closed_MN8_413186_2025.11.06T15.51.33+01.00.edf"
BLCLOSED_PATH_CSV = "records/bl_closed_251106_155156/bl_closed_MN8_413186_2025.11.06T15.51.33+01.00.md.pm.bp.csv"

BLOPEN_PATH = "records/bl_open_251106_155120/bl_open_MN8_413186_2025.11.06T15.50.56+01.00.edf"
BLOPEN_PATH_CSV = "records/bl_open_251106_155120/bl_open_MN8_413186_2025.11.06T15.50.56+01.00.md.pm.bp.csv"



# --- PARAMS ---
SAMPLING_FREQ_HZ = 128.0            # Frequenza di campionamento MN8

EPOCH_SAMPLES = 256                                 # Lunghezza epoca in campioni
STEP_SAMPLES = 16                                   # Slide epoca in campioni
EPOCH_SEC = EPOCH_SAMPLES / SAMPLING_FREQ_HZ        # Lunghezza epoca in secondi
STEP_SEC = STEP_SAMPLES / SAMPLING_FREQ_HZ          # Slide epoca in secondi
OVERLAP_SEC = EPOCH_SEC - STEP_SEC                  # Overlap epoca in secondi
N_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)       # Numero di campioni per epoca

HIGHPASS_FREQ_HZ = 4.0              # Frequenza di taglio filtro passa-alto
LOWPASS_FREQ_HZ = 40.0              # Frequenza di taglio filtro passa-basso
NOTCH_FREQ_HZ = 50.0                # Frequenza di taglio filtro notch

REJECT_VOLT_V = 100e-6              # Soglia di rejection epoche

CHANS_ENUM = { 'T7': 0, 'T8': 1 }


# --- BANDS ---
BANDS = {
    'theta': (4, 8),
    'alpha': (8, 12),
    # 'betaL': (12, 16),
    # 'betaH': (16, 25),
    'beta': (12, 25),
    'gamma': (25, 45),
}


# --- EMOTIV HP FILTER COEFFS ---
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}