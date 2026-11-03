"""EEG analysis configuration and processing constants."""

import numpy as np


# =============================================================================
# ACQUISITION AND SAMPLING PARAMETERS
# =============================================================================

# Frequenza di campionamento del segnale EEG (Hz).
# Valori: float > 0 (es. 128.0, 256.0)
SAMPLING_FREQ_HZ = 128.0

# Available EEG channels
# Canali EEG disponibili per il dispositivo acquisitore.
# Valori: list[str] (es. ['T7', 'T8'] per Emotiv MN8)
CHANS_MN8 = ['T7', 'T8']

# Mappatura dei canali a indice intero (0-indexed).
# Valori: dict[str, int]
CHANS_ENUM_MN8 = {'T7': 0, 'T8': 1}

# Riferimento al mapping canali attivo.
# Valori: dict[str, int]
CHANS_ENUM = CHANS_ENUM_MN8


# =============================================================================
# EPOCHING PARAMETERS
# =============================================================================

# Utilizzo delle potenze di banda precalcolate dal software Emotiv invece di PSD raw.
# Valori: bool (True, False)
USE_EMOTIV_BANDS = False

# Abilita pipeline di elaborazione specifica per tracciati Emotiv.
# Valori: bool (True, False)
EMOTIV_PROCESSING = False

# Frequenza di campionamento delle potenze di banda precalcolate di Emotiv (Hz).
# Valori: float > 0 (tipicamente 8.0)
EMOTIV_BANDS_SFREQ_HZ = 8.0

# Durata di ciascuna epoca/finestra di analisi in secondi.
# Valori: float > 0 (es. 1.0, 2.0, 4.0)
EPOCH_SEC = 4.0

# Passo temporale di avanzamento della finestra (stride) in secondi.
# Valori: float > 0, tipicamente <= EPOCH_SEC (es. 0.5, 1.0, 2.0, 4.0)
STEP_SEC = 0.5 if not USE_EMOTIV_BANDS else 1/EMOTIV_BANDS_SFREQ_HZ

# Sovrapposizione temporale tra finestre consecutive (secondi).
# Valori: float >= 0 (calcolato come EPOCH_SEC - STEP_SEC)
OVERLAP_SEC = EPOCH_SEC - STEP_SEC

# Algoritmo di stima della densità spettrale di potenza (PSD).
# Valori: "multitaper" | "welch"
PSD_ALGORITHM = "multitaper"

# Numero di campioni per epoca.
# Valori: int > 0 (calcolato come int(SAMPLING_FREQ_HZ * EPOCH_SEC))
EPOCH_SAMPLES = int(SAMPLING_FREQ_HZ * EPOCH_SEC)

# Numero di campioni di spostamento tra epoche.
# Valori: int > 0 (calcolato come int(SAMPLING_FREQ_HZ * STEP_SEC))
STEP_SAMPLES = int(SAMPLING_FREQ_HZ * STEP_SEC)

# Numero di campioni sovrapposti tra epoche.
# Valori: int >= 0 (calcolato come int(SAMPLING_FREQ_HZ * OVERLAP_SEC))
OVERLAP_SAMPLES = int(SAMPLING_FREQ_HZ * OVERLAP_SEC)

# Abilita il rigetto automatico delle epoche con artefatti di voltaggio.
# Valori: bool (True, False)
DO_REJECT = True

# Soglia di ampiezza picco-picco per il rigetto degli artefatti (Volt).
# Valori: float > 0 (es. 250e-6 = 250 µV, 300e-6 = 300 µV)
REJECT_VOLT_V = 200e-6

# Soglia minima di qualità del segnale / contatto elettrodi (%).
# Valori: float nel range [0.0, 100.0] (es. 50.0)
EQ_REJECT_THRESH = 50.0

# =============================================================================
# BASELINE PARAMETERS
# =============================================================================

# RANGE: [0s, 180s]
# Offset in secondi da scartare all'inizio della registrazione della baseline.
# Valori: int | float >= 0 (es. 0, 5, 10)
BASELINE_START_OFFSET = 0

# Offset in secondi da scartare alla fine della registrazione della baseline.
# Valori: int | float >= 0 (es. 0, 5, 10)
BASELINE_END_OFFSET = 0

# Tipo/condizione di baseline da impiegare per normalizzazione e variazioni.
# Valori: "closed" (occhi chiusi) | "open" (occhi aperti)
BASELINE_TYPE = "closed"


# =============================================================================
# BANDE DI FREQUENZA
# =============================================================================

# Definizione delle bande di frequenza EEG (Hz)
# Valori: dict[str, tuple[float, float]], con tuple (fmin, fmax) in [0.5, 50.0]
BANDS = {
    'theta': (4, 7),
    'alpha': (8, 12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta': (12, 25),
    # 'gamma': (25, 45),
}

# Range for total power calculation (Hz)
# Intervallo complessivo di frequenze (fmin, fmax) per il calcolo della potenza totale e filtraggio.
# Valori: tuple[float, float] (es. (4, 25))
FREQ_RANGE = (4, 25)

# Precomputed Emotiv bandpower column headers
# Intestazioni delle colonne Emotiv per potenze di banda su T7 e T8.
# Valori: list[str]
pbt7_heads = ['POW.T7.Theta', 'POW.T7.Alpha', 'POW.T7.BetaL', 'POW.T7.BetaH']
pbt8_heads = ['POW.T8.Theta', 'POW.T8.Alpha', 'POW.T8.BetaL', 'POW.T8.BetaH']


# =============================================================================
# RATIOS AND COGNITIVE METRICS
# =============================================================================

# Definizione dei rapporti tra bande EEG:
#   - 'tli': Theta/Alpha Index (Theta / Alpha)
#   - 'btr': Beta/Theta Ratio (Beta / Theta)
#   - 'ei':  Engagement Index (Beta / (Theta + Alpha))
#   - 'bar': Beta/Alpha Ratio (Beta / Alpha)
# Valori: dict[str, tuple[str, ...]] con nomi bande corrispondenti alle chiavi di BANDS
RATIOS = {
    'tli': ('theta', 'alpha'),           # Theta/Alpha Index
    'btr': ('beta', 'theta'),           # Beta High/Theta Ratio
    'ei': ('alpha', 'beta', 'theta'),   # Engagement Index
    'bar': ('beta', 'alpha')            # Beta High/Alpha Ratio
}

# Pesi moltiplicativi applicati alla banda alpha nel calcolo dei ratio.
# Valori: dict[str, float | int], dove i valori sono >= 0 (default 1 o 1.0)
ALPHA_WEIGHTS = {
    'tli': 1,
    'ei':  1,
    'bar': 1
}

# Configurazione pipeline e output per le dimensioni cognitive.
# Valori: dict[str, dict] contenente:
#   - "idx": int (ordine numerico progressivo)
#   - "folder": str (nome cartella di output)
#   - "fname": str (prefisso per il salvataggio dei file)
#   - "bands": list[str] (nomi delle bande associate)
#   - "ratios": list[str] (nomi dei ratio associati)
#   - "label": str (etichetta descrittiva per visualizzazione)
METRICS_CONFIG = {
    "load": {
        "idx":    1,
        "folder": "1_cognitive_load",
        "fname":  "cognitive_load",
        "bands":  ["theta", "alpha"],
        "ratios": ["tli"],
        "label":  "Cognitive Load"
    },
    "att": {
        "idx":    2,
        "folder": "2_attention",
        "fname":  "attention",
        "bands":  ["betaL", "betaH"],
        "ratios": ["ei", "btr"],
        "label":  "Attention"
    },
    "stress": {
        "idx":    3,
        "folder": "3_stress",
        "fname":  "stress",
        "bands":  ["betaH", "alpha"] if USE_EMOTIV_BANDS else ["betaH", "alpha", "beta"],
        "ratios": ["bar"],
        "label":  "Stress"
    }
}


# =============================================================================
# FILTERING PARAMETERS
# =============================================================================

# Ordine del filtro IIR Butterworth.
# Valori: int >= 1 (tipicamente 2, 4, o 5)
BUTTER_ORDER = 2

# Frequenza di taglio inferiore del filtro passa-alto (Hz).
# Valori: float > 0 (es. 0.5, 1.0, 2.0)
HIGHPASS_FREQ_HZ = 2.0

# Frequenza di taglio superiore del filtro passa-basso (Hz).
# Valori: float > HIGHPASS_FREQ_HZ (es. 30.0, 35.0, 45.0)
LOWPASS_FREQ_HZ = 35.0

# Frequenze per il filtro notch / elimina-banda anti-rete elettrica (Hz).
# Valori: float | tuple[float, ...] (es. 50.0, 60.0 oppure (50.0, 60.0))
NOTCH_FREQ_HZ = 50.0, 60.0

# Coefficienti precalcolati del filtro IIR (numeratore "b", denominatore "a").
# Valori: dict[str, np.ndarray]
FILTER_COEFFS = {
    "b": np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000]),
    "a": np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])
}


# =============================================================================
# NORMALIZATION AND PREPROCESSING PARAMETERS
# =============================================================================

# Interpola linearmente le epoche mancanti o scartate da artifact rejection.
# Valori: bool (True, False)
INTERPOLATE_MISSING_EPOCHS = True

# Separate processing profiles for continuous vs task-segmented data
# Se True applica parametri dedicati per la sessione intera (FULL_RECORD) e per i singoli task (TASK_RECORD).
# Valori: bool (True, False)
SEPARATE_RECORD_PIPELINES = True

# Se True calcola i ratio usando la media delle potenze di banda tra canali prima della divisione.
# Valori: bool (True, False)
USE_BAND_AVG = False

# Calcolo della potenza relativa (bandpower divisa per la potenza totale in FREQ_RANGE).
# Valori: bool (True, False)
GET_RELATIVE_POWER = False

# Applicazione della trasformazione logaritmica naturale alle potenze di banda (ln(x)).
# Valori: bool (True, False)
GET_LOG_POWER = False

# Standardizzazione delle variazioni rispetto alla deviazione standard della baseline.
# Valori: bool (True, False)
USE_STD_FOR_VARIATION = False

# Limite di deviazioni standard per identificazione outlier o clipping.
# Valori: float > 0 (es. 2.0, 2.5, 3.0)
STD_LIM = 2.5

# Calcolo della variazione logaritmica: ln(task) - ln(baseline).
# Valori: bool (True, False)
USE_LOG_FOR_VARIATION = True

# Statistica di tendenza centrale della baseline per il calcolo delle variazioni.
# Valori: 'median' | 'mean'
BASELINE_CENTER_STAT = 'median'

# Statistica di dispersione della baseline per il calcolo delle variazioni / standardizzazione.
# Valori: 'iqr' | 'std' | 'mad' | 'mad_scaled'
BASELINE_SCALE_STAT = 'iqr'

# Sottrae la mediana della baseline dalle variazioni dopo il processing per centrare a 0.
# Valori: bool (True, False)
BL_MEDIAN_AFTER_PROCESSING = True

# Metodo di normalizzazione globale delle metriche in range [0, 1].
# Valori: "minmax" | "center" | "exp"
#   - "minmax": scaling lineare min-max classico con clipping in [0, 1]
#   - "center": scaling centrato a 0.5 usando max(|vmin|, |vmax|)
#   - "exp": scaling sigmoideo esponenziale non lineare
NORM_TYPE = "minmax"

# Range fisso (min, max) per la normalizzazione; se None è calcolato dinamicamente dai dati.
# Valori: tuple[float, float] | None
NORM_RANGE = None

# Inclusione dei dati di baseline nel calcolo del range globale di normalizzazione e nei plot.
# Valori: bool (True, False)
INCLUDE_BASELINE = True

# Applicazione di interpolazione continua per il rendering delle curve nei grafici.
# Valori: bool (True, False)
INTERPOLATE_GRAPHS = True

# Metodo di calcolo delle soglie semantiche delle metriche.
# Per scale asimmetriche (es. potenze/ratio in variazione %), le soglie vengono
# calcolate nello spazio logaritmico (dB) e poi riconvertite per preservare lo scaling semantico.
# Valori: "tertile" | "quartile" | "kmeans"
#   - "tertile": suddivisione in terzili (0, 33.3%, 66.7%, 100%)
#   - "quartile": suddivisione in quartili tramite centri [12.5%, 37.5%, 62.5%, 87.5%]
#   - "kmeans": clustering k-means a 4 centri
THRESH_MODE = "tertile"

# Metodo di calcolo delle soglie per i plot.
# Per scale asimmetriche (es. potenze/ratio in variazione %), il MAD viene
# calcolato nello spazio logaritmico (dB) e poi riconvertito nella scala originale.
# Valori: "percentile" | "mad"
#   - "percentile": soglie calcolate tramite THRESH_MODE
#   - "mad": soglie calcolate tramite mediana +- 1 MAD / 2 MAD
PLOT_NORM = "mad"

# Origine dei dati per il calcolo del MAD quando PLOT_NORM == "mad".
# Valori: "baseline" | "cognitive"
#   - "baseline": calcola mediana e MAD solo sui dati di baseline
#   - "cognitive": calcola mediana e MAD sui task cognitivi (Stroop, SART, Arithmetic)
MAD_SOURCE = "baseline"

# Modalità di scalatura dell'asse Y nei plot delle metriche.
# Valori: "threshold" | "continue" | "discrete"
#   - "threshold": asse riscalato semanticamente per zone (Low, Normal, Medium, High)
#   - "continue": asse continuo standard con valori continui raw/normalizzati
#   - "discrete": asse mappato su livelli discreti interi
Y_PLOT_RANGE = "continue"

# Taglia i valori dei grafici inferiori a 0 (o al valore di baseline).
# Valori: bool (True, False)
CLIP_PLOTTED_DATA = False

# Abilita la winsorizzazione (capping degli outlier estremi su quantili).
# Valori: bool (True, False)
WINSORIZE       = False

# Se True applica la winsorizzazione anche alle singole bande oltre che ai ratio.
# Valori: bool (True, False)
WINSOR_ON_BANDS = False

# Quantile inferiore per la winsorizzazione.
# Valori: float in [0.0, 0.5) (es. 0.00, 0.05, 0.10)
WINSOR_LOWER_Q  = 0.10

# Quantile superiore per la winsorizzazione.
# Valori: float in (0.5, 1.0] (es. 0.90, 0.95, 1.00)
WINSOR_UPPER_Q  = 0.90


# =============================================================================
# SMOOTHING PARAMETERS
# =============================================================================

# Abilita lo smoothing temporale delle curve delle metriche.
# Valori: bool (True, False)
SMOOTH_DATA = True

# Algoritmo generale di smoothing da applicare.
# Valori: "filter" | "ssa"
#   - "filter": applica filtri mobili temporali (definiti in FILTER_TYPE)
#   - "ssa": Singular Spectrum Analysis (decomposizione per estrazione del trend)
SMOOTH_TYPE = "filter"

# Numero di componenti singolari principali da conservare nella ricostruzione SSA.
# Valori: int >= 1 (tipicamente 1, 2, 3)
SSA_DEGREE = 2

# Lunghezza della finestra temporale di smoothing in secondi.
# Valori: int | float > 0 (es. 3, 5, 10)
FILTER_WINLEN_SEC = 5

# Lunghezza della finestra di smoothing espressa in numero di epoche.
# Valori: int >= 1 (calcolato come int(FILTER_WINLEN_SEC / STEP_SEC))
FILTER_WINLEN_EPOCH = int(FILTER_WINLEN_SEC / STEP_SEC)

# Tipologia di filtro mobile applicato quando SMOOTH_TYPE == "filter".
# Valori: "median" | "sma" | "ema" | "ewma" | "savgol" | "lowess" | "hampel"
#   - "median": filtro a mediana mobile (robusto a picchi isolati)
#   - "sma": media mobile semplice (uniform filter)
#   - "ema": media mobile esponenziale
#   - "ewma": media mobile esponenziale pesata
#   - "savgol": filtro polinomiale di Savitzky-Golay
#   - "lowess": regressione locale ponderata (Locally Weighted Scatterplot Smoothing)
#   - "hampel": filtro Hampel (sostituzione outlier basata su mediana e MAD locale)
FILTER_TYPE = "median"

# Grado del polinomio per il filtro Savitzky-Golay.
# Valori: int >= 1 (tipicamente 2 o 3, deve essere strettamente minore della finestra del filtro)
SAVGOL_DEGREE = 2

# Numero di deviazioni standard / MAD per la soglia del filtro Hampel.
# Valori: float > 0 (tipicamente 2.5, 3.0)
HAMPEL_SIGMAS = 3.0


# =============================================================================
# DEFAULT SETTINGS
# =============================================================================

# Parametri di elaborazione per la registrazione continua completa (FULL_RECORD).
# Valori: dict con chiavi corrispondenti ai parametri di epoca, filtro, rigetto e normalizzazione
FULL_RECORD_SETTINGS = {
    "EPOCH_SEC": EPOCH_SEC,
    "STEP_SEC": STEP_SEC,
    "DO_REJECT": DO_REJECT,
    "REJECT_VOLT_V": REJECT_VOLT_V,
    "SMOOTH_DATA": SMOOTH_DATA,
    "SMOOTH_TYPE": SMOOTH_TYPE,
    "FILTER_WINLEN_SEC": FILTER_WINLEN_SEC,
    "FILTER_TYPE": FILTER_TYPE,
    "WINSORIZE": WINSORIZE,

    "INTERPOLATE_MISSING_EPOCHS": False,
    "USE_LOG_FOR_VARIATION": True,
    "BL_MEDIAN_AFTER_PROCESSING": True,
}

# Parametri di elaborazione per le registrazioni segmentate per task (TASK_RECORD).
# Valori: dict con chiavi corrispondenti ai parametri di epoca, filtro, rigetto e normalizzazione
TASK_RECORD_SETTINGS = {
    "EPOCH_SEC": EPOCH_SEC,                 # 4s
    "STEP_SEC": STEP_SEC,                   # 0.5s
    "DO_REJECT": DO_REJECT,                 # True
    "REJECT_VOLT_V": REJECT_VOLT_V,         # 200e-6
    "SMOOTH_DATA": SMOOTH_DATA,             # True
    "SMOOTH_TYPE": SMOOTH_TYPE,             # filter
    "FILTER_WINLEN_SEC": FILTER_WINLEN_SEC, # 5s
    "FILTER_TYPE": FILTER_TYPE,             # median
    "WINSORIZE": WINSORIZE,                 # False

    "INTERPOLATE_MISSING_EPOCHS": True,
    "USE_LOG_FOR_VARIATION": False,
    "BL_MEDIAN_AFTER_PROCESSING": False,
}


# =============================================================================
# EMOTIV PERFORMANCE METRICS
# =============================================================================

# Canali delle metriche prestazionali (PM) di Emotiv da elaborare.
# Valori: list[str] (es. ['PM.CognitiveStress', 'PM.Attention', 'PM.Engagement', ...])
PM_CHANNELS = ['PM.CognitiveStress', 'PM.Attention']


# =============================================================================
# VISUALIZATION OPTIONS
# =============================================================================

# Genera grafici del segnale EEG raw.
# Valori: bool (True, False)
PLOT_RAW = False

# Genera grafici della densità spettrale di potenza (PSD).
# Valori: bool (True, False)
PLOT_PSD = False

# Genera grafici dell'andamento temporale delle potenze di banda.
# Valori: bool (True, False)
PLOT_BANDPOWERS = False

# Genera grafici dell'andamento temporale degli indici cognitivi (ratio).
# Valori: bool (True, False)
PLOT_RATIO = False

# Genera grafici delle variazioni rispetto alla baseline.
# Valori: bool (True, False)
PLOT_VARIATIONS = False

# Genera matrici e grafici di correlazione tra metriche.
# Valori: bool (True, False)
PLOT_CORRELATION = False

# Mostra tooltip interattivi con dettagli al passaggio del cursore nei grafici.
# Valori: bool (True, False)
PLOT_TOOLTIPS = False

# Mostra i grafici di validazione e confronto con metriche di riferimento.
# Valori: bool (True, False)
PLOT_VALIDATION = False

# Metrica di similarità/distanza usata per valutare e ordinare i candidati rispetto al target.
# Valori: "cosine" | "spearman" | "euclidean" | "dtw" (o "dwt")
#   - "cosine": similarità del coseno (inversa della distanza)
#   - "spearman": correlazione di rango di Spearman (spearman_rho)
#   - "euclidean": distanza euclidea standard
#   - "dtw" / "dwt": distanza Dynamic Time Warping
EVALUATION_MODE = "cosine" # ['spearman', 'euclidean', 'cosine', 'dwt']


# =============================================================================
# VALIDATION AND COHERENCE CONSTANTS
# =============================================================================

# Lista di registrazioni (nomi cartelle/file) da escludere dalla validazione.
# Valori: list[str] (es. ['REC_01', 'SUBJ_02'])
IGNORE_RECORDINGS = []

# Nomi colonna delle potenze di banda grezze (banda.canale).
# Valori: list[str]
BP_METRICS_RAW = [
    'theta.T7', 'theta.T8',
    'alpha.T7', 'alpha.T8',
    'betaL.T7', 'betaL.T8',
    'betaH.T7', 'betaH.T8',
]

# Nomi colonna dei ratio cognitivi grezzi mediati.
# Valori: list[str]
RATIO_METRICS_RAW = [
    'tli.avg', 'ei.avg', 'bar.avg',
]

# Mappatura tra metrica di banda grezza e colonna della mediana nelle statistiche di baseline.
# Valori: dict[str, str]
BP_STATS_MEDIAN_COL = {
    'theta.T7': 'theta.T7.median',
    'theta.T8': 'theta.T8.median',
    'alpha.T7': 'alpha.T7.median',
    'alpha.T8': 'alpha.T8.median',
    'betaL.T7': 'betaL.T7.median',
    'betaL.T8': 'betaL.T8.median',
    'betaH.T7': 'betaH.T7.median',
    'betaH.T8': 'betaH.T8.median',
}

# Mappatura tra metrica di ratio grezza e colonna della mediana nelle statistiche di baseline.
# Valori: dict[str, str]
RATIO_STATS_MEDIAN_COL = {
    'tli.avg': 'tli.avg.median',
    'ei.avg':  'ei.avg.median',
    'bar.avg': 'bar.avg.median',
}

# Task cognitivi considerati nell'analisi di validazione.
# Valori: list[str] (es. ['stroop', 'sart', 'arithmetic'])
VALIDATION_TASKS = ['stroop', 'sart', 'arithmetic']

# Riferimento metriche Emotiv per ciascuna dimensione cognitiva ('pm.stress', 'pm.attention').
# Valori: dict[str, str]
METRIC_EMOTIV_REF = {
    'stress': 'pm.stress',
    'att':    'pm.attention',
}

# Riferimento ai dataset/modelli esterni per validazione ('sam40', 'stew').
# Valori: dict[str, str]
METRIC_NETWORK_REF = {
    'stress': 'sam40',
    'load':   'stew',
}

# Configurazione grafica e pattern file per i file normalizzati dei ratio.
# Valori: dict[str, dict] contenente file_glob, column, label, color
RATIO_METRIC_CFG = {
    'tli': {'file_glob': '1_*cognitive_load*_norm.csv', 'column': 'ratio.tli.avg', 'label': 'TLI (Cognitive Load)', 'color': '#4C72B0'},
    'ei':  {'file_glob': '2_*attention*_norm.csv',      'column': 'ratio.ei.avg',  'label': 'EI (Attention)',         'color': '#DD8452'},
    'bar': {'file_glob': '3_*stress*_norm.csv',         'column': 'ratio.bar.avg', 'label': 'BAR (Stress)',           'color': '#55A868'},
}

# Se True plotta le fasi del task NextMind in un unico subplot aggregato anziché separati.
# Valori: bool (True, False)
PLOT_NEXTMIND_AS_SINGLE_PLOT = False

# Mappatura tra identificativo interno del task e label descrittiva per i plot.
# Valori: dict[str, str]
TASK_SHORT_LABELS = {
    'baseline':        'BL Closed',
    'baseline_closed': 'BL Closed',
    'stroop':          'Stroop',
    'sart':            'SART',
    'arithmetic':      'Arithm',
    'nextmind_calibration': 'NextMind Cal',
    'vise_challenge':       'Vise',
    'nextmind':        'NextMind',
}

# Ordine canonico sequenziale di esecuzione/visualizzazione dei task.
# Valori: list[str]
ALL_TASKS_ORDERED = ['baseline', 'arithmetic', 'sart', 'stroop', 'nextmind']

# Mappatura dei task con suffissi di output e prefissi dei file delle metriche.
# Valori: dict[str, dict[str, str]]
TASK_MAPPING = {
    'arithmetic': {
        'inf_suffix': 'Arithmetic',
        'c_load_prefix': '1_arithmetic_cognitive_load',
        'att_prefix': '2_arithmetic_attention',
        'str_prefix': '3_arithmetic_stress'
    },
    'sart': {
        'inf_suffix': 'SART',
        'c_load_prefix': '1_sart_cognitive_load',
        'att_prefix': '2_sart_attention',
        'str_prefix': '3_sart_stress'
    },
    'stroop': {
        'inf_suffix': 'Stroop',
        'c_load_prefix': '1_stroop_cognitive_load',
        'att_prefix': '2_stroop_attention',
        'str_prefix': '3_stroop_stress'
    }
}

