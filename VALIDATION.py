"""
VALIDATION.py
=======================
Modulo per l'analisi statistica, validazione del segnale EEG e confronto
con parametri di stato emotivo (Emotiv Performance Metrics) e modelli di Rete Neurale (TSception).

Operazioni disponibili (menu interattivo / CLI):
  1 -- Visualizza curve di confronto: Interfaccia interattiva Tkinter per visualizzare
       e confrontare simultaneamente curve EEG, indici Emotiv PM, predizioni di rete neurale (SAM40, STEW, MSD)
       e metriche di qualità del segnale EEG.
  2 -- Valutazione di coerenza per soggetto: Pipeline statistica per registrazioni continue complete (FULL_RECORD).
       Include test di stazionarietà ADF con eventuale trasformazione (detrend lineare o differenze prime),
       correlazione di Spearman sulla coppia stazionaria, intervallo di confidenza al 95% tramite Moving Block Bootstrap
       sui dati grezzi, e calcolo di Distanza Euclidea (normalizzata RMSE), Cosine Similarity e Dynamic Time Warping (DWT) su dati scalati [0, 1].
  3 -- Aggregazione globale e best-1 finali su tutti i soggetti: Meta-analisi dei risultati individuali.
       Aggrega i coefficienti di Spearman tramite trasformata z di Fisher, calcola il tasso di significatività inter-soggetto
       basato sull'esclusione dello zero dal CI al 95%, e produce i ranking globali secondo l'EVALUATION_MODE configurato.

Output generati (cartella RESULTS/):
  - RESULTS/validation/best_by_subject.xlsx: Risultati compatti per soggetto e target (Opzione 2).
  - RESULTS/validation/coherence_evaluation_results_debug_full.csv: Risultati estesi completi con dettagli diagnostici (Opzione 2).
  - RESULTS/validation/global_ranking.xlsx: Ranking globale consolidato con metriche aggregate (Opzione 3).
  - RESULTS/validation/GLOBAL_BEST.xlsx: Biomarcatori EEG vincenti globali (Best-1) per ciascun target (Opzione 3).
  - RESULTS/{REC}/best_metric.xlsx: Biomarcatori vincenti a livello individuale per registrazione.
  - RESULTS/{REC}/top3_metric.xlsx: Top-3 locali per registrazione e target.

Metodologia:
  - Valutazione di coerenza (Opzione 2): Prepara la coppia di serie temporali rendendola stazionaria
    (test ADF gerarchico: serie grezza -> detrend lineare -> differenze prime).
    Calcola la correlazione di rango di Spearman (rho) e verifica l'autocorrelazione (Ljung-Box) sulla coppia stazionaria,
    stima l'intervallo di confidenza al 95% con Moving Block Bootstrap (Künsch, 1989) sui dati grezzi,
    e calcola Distanza Euclidea (RMSE), Cosine Similarity e Dynamic Time Warping (DWT) su serie scalate in [0, 1].
  - Aggregazione globale (Opzione 3): Combina i coefficienti rho individuali mediante trasformata z di Fisher,
    valuta la consistenza del CI 95% tra soggetti ed esegue il ranking deterministico secondo EVALUATION_MODE.
"""
import argparse
import sys
import os

# Limit OpenBLAS and OMP thread pools to prevent memory/thread exhaustion errors
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import glob
import re
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from tkinter import filedialog, ttk
import tkinter as tk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastdtw import fastdtw
from scipy.stats import wilcoxon, pearsonr, spearmanr, rankdata, t
from scipy.signal import detrend
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from modules.plotter.comparison_plotter import ComparisonPlotter
from modules import CONSTANTS as cst
from modules.metrics.std_metrics import StdMetrics

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURAZIONE E COSTANTI GLOBALI
# =============================================================================

# Percorsi base del modulo
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
RESULTS_DIR = BASE_DIR / "RESULTS"
VALIDATION_DIR = RESULTS_DIR / "validation"

# Costanti importate da CONSTANTS.py
IGNORE_RECORDINGS = cst.IGNORE_RECORDINGS
BP_METRICS_RAW = cst.BP_METRICS_RAW
RATIO_METRICS_RAW = cst.RATIO_METRICS_RAW
BP_STATS_MEDIAN_COL = cst.BP_STATS_MEDIAN_COL
RATIO_STATS_MEDIAN_COL = cst.RATIO_STATS_MEDIAN_COL
TASKS = getattr(cst, 'VALIDATION_TASKS', ['stroop', 'sart', 'arithmetic'])
METRIC_EMOTIV_REF = cst.METRIC_EMOTIV_REF
METRIC_NETWORK_REF = cst.METRIC_NETWORK_REF
RATIO_METRIC_CFG = cst.RATIO_METRIC_CFG
TASK_SHORT_LABELS = cst.TASK_SHORT_LABELS
ALL_TASKS_ORDERED = cst.ALL_TASKS_ORDERED
TASK_MAPPING = cst.TASK_MAPPING


# =============================================================================
# UTILITIES GENERALI E GESTIONE FILE
# =============================================================================

def _select_folder(title="Seleziona cartella soggetto"):
    """
    Apre una finestra di dialogo modale Tkinter per selezionare una cartella sul filesystem.

    Parameters:
        title (str): Titolo della finestra di selezione.

    Returns:
        str | None: Percorso assoluto della cartella selezionata, oppure None se annullata.
    """
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title=title, initialdir=os.path.join(os.getcwd(), 'RECORDS'))
    root.destroy()
    return path or None


def _get_dynamic_tasks(search_root):
    """
    Rileva dinamicamente i task e la baseline disponibili nella cartella dei risultati.

    Parameters:
        search_root (str): Cartella root in cui cercare i file di baseline.

    Returns:
        list[str]: Elenco ordinato dei task disponibili per il plotting.

    Raises:
        ValueError: Se non viene trovata alcuna baseline tra i risultati.
    """
    candidate_bls = ['baseline', 'baseline_closed']
    found_bls = [bl for bl in candidate_bls if _find(search_root, f'{bl}_bp.csv')]

    if not found_bls:
        raise ValueError("Nessuna baseline trovata nei risultati.")

    selected_bl = found_bls[0]
    return [selected_bl, 'arithmetic', 'sart', 'stroop']


def _find(folder, filename):
    """
    Cerca ricorsivamente la prima occorrenza di un file in una directory.

    Parameters:
        folder (str): Directory di ricerca iniziale.
        filename (str): Nome esatto del file da localizzare.

    Returns:
        str | None: Percorso del file se trovato, altrimenti None.
    """
    matches = glob.glob(os.path.join(folder, '**', filename), recursive=True)
    return matches[0] if matches else None


def _find_analysis_res(base_dir, task, subfolder, filename):
    """
    Localizza il file di risultato di analisi per registrazioni intere (FULL_RECORD) o per task.

    Parameters:
        base_dir (str): Directory base di partenza (es. cartella della registrazione).
        task (str): Nome del task o contesto.
        subfolder (str): Sottocartella dell'analisi (es. '1_cognitive_load').
        filename (str): Nome del file atteso.

    Returns:
        str | None: Percorso assoluto del file se esistente, altrimenti None.
    """
    parent = 'FULL_RECORD'
    full_filename = filename.replace(f"_{task}_", "_full_record_")
    if 'RECORDS' in base_dir:
        results_dir = base_dir.replace('RECORDS', 'RESULTS', 1)
        path_res = os.path.join(results_dir, parent, subfolder, full_filename)
        if os.path.isfile(path_res):
            return path_res
    path = os.path.join(base_dir, parent, subfolder, full_filename)
    return path if os.path.isfile(path) else None


def _find_metric_norm(base_dir, task, idx, fname):
    """
    Localizza il file normalizzato `*_norm.csv` di una metrica per un task/registrazione.

    Parameters:
        base_dir (str): Cartella base.
        task (str): Identificativo task.
        idx (str | int): Prefisso numerico dell'indice (es. '1', '2', '3').
        fname (str): Nome descrittivo della metrica (es. 'cognitive_load').

    Returns:
        str | None: Percorso del file se trovato, altrimenti None.
    """
    return _find_analysis_res(
        base_dir, task,
        f'{idx}_{fname}',
        f'{idx}_{task}_{fname}_norm.csv'
    )


def _normalize_token(value):
    """
    Normalizza una stringa in un token minuscolo contenente solo caratteri alfanumerici e underscore.

    Parameters:
        value (any): Valore o stringa di input.

    Returns:
        str: Stringa normalizzata.
    """
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _resolve_results_root_dir(base_dir):
    """
    Risolve il percorso della cartella RESULTS corrispondente alla cartella RECORDS specificata.

    Parameters:
        base_dir (str): Percorso della sessione o cartella dati.

    Returns:
        str: Percorso della directory RESULTS corrispondente.
    """
    norm_base = os.path.normpath(base_dir)
    if 'results' in norm_base.lower().split(os.sep):
        return base_dir
    mapped = base_dir.replace('RECORDS', 'RESULTS').replace('records', 'RESULTS').replace('Results', 'RESULTS')
    if not os.path.isdir(mapped):
        os.makedirs(mapped, exist_ok=True)
    return mapped if mapped else base_dir


def _find_inference_csv(base_dir, dataset_key, task):
    """
    Cerca il file CSV di inferenza TSception più recente nella cartella FULL_RECORD/INFERENCE.

    Parameters:
        base_dir (str): Percorso base della registrazione.
        dataset_key (str): Chiave del dataset/modello (es. 'sam40', 'stew', 'msd').
        task (str): Identificativo task.

    Returns:
        str | None: Percorso del file CSV di inferenza se trovato, altrimenti None.
    """
    results_dir = _resolve_results_root_dir(base_dir)
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_dir, parent)
    if not os.path.isdir(inf_dir):
        return None
    ds_token = _normalize_token(dataset_key)
    matches = [
        fp for glob_file in [glob.glob(os.path.join(inf_dir, '*.csv'))] for fp in glob_file
        if ds_token in [t for t in re.split(r'[^a-z0-9]+', os.path.splitext(os.path.basename(fp))[0].lower()) if t]
    ]
    return max(matches, key=os.path.getmtime) if matches else None


def _find_task_norm_files(base_dir, task):
    """
    Restituisce l'elenco ordinato di tutti i file `*_norm.csv` trovati all'interno della cartella FULL_RECORD.

    Parameters:
        base_dir (str): Cartella base della registrazione.
        task (str): Nome del task (non usato direttamente poiché si opera su FULL_RECORD).

    Returns:
        list[str]: Lista dei percorsi dei file `*_norm.csv` validi.
    """
    results_dir = _resolve_results_root_dir(base_dir)
    if not results_dir:
        return []
    parent = 'FULL_RECORD'
    pattern = os.path.join(results_dir, parent, '**', '*_norm.csv')
    matches = [p for p in glob.glob(pattern, recursive=True)
               if not p.lower().endswith('_norm_global.csv')]
    return sorted(matches)


def _collect_task_plot_payloads(base_dir):
    """
    Raccoglie e prepara i dati per la visualizzazione delle curve per tutti i task ordinati.

    Parameters:
        base_dir (str): Cartella base della sessione/soggetto.

    Returns:
        tuple[str, list[tuple[str, list[str], dict | None]]]:
            Percorso della cartella RESULTS e lista di tuple (task, file EEG normalizzati, dizionario modelli inferenza).
    """
    results_session = _resolve_results_root_dir(base_dir)
    parent = os.path.join('FULL_RECORD', 'INFERENCE')
    inf_dir = os.path.join(results_session, parent) if results_session else None
    task_payloads = []

    tasks_ordered = ALL_TASKS_ORDERED

    for task in tasks_ordered:
        eeg_files = _find_task_norm_files(results_session, task)
        if not eeg_files:
            print(f"  [SKIP] {task}: nessun file _norm trovato")
            continue
        network_paths = {}
        if inf_dir and os.path.isdir(inf_dir):
            for ds in ('sam40', 'stew', 'msd'):
                candidates = [
                    fp for fp in glob.glob(os.path.join(inf_dir, "*.csv"))
                    if ds in os.path.basename(fp).lower()
                ]
                if candidates:
                    network_paths[ds] = max(candidates, key=os.path.getmtime)
        task_payloads.append((task, eeg_files, network_paths or None))

    has_nextmind = any(t == 'nextmind' for t, _, _ in task_payloads)
    if has_nextmind:
        nm_entry = next((item for item in task_payloads if item[0] == 'nextmind'), None)
        if nm_entry:
            task_payloads.append(('nextmind_calibration', nm_entry[1], nm_entry[2]))
            task_payloads.append(('vise_challenge', nm_entry[1], nm_entry[2]))

    return results_session, task_payloads


def _metric_value_columns(df_m):
    """
    Estrae i nomi delle colonne numeriche di feature da un DataFrame, escludendo timestamp e indici di epoca.

    Parameters:
        df_m (pd.DataFrame): DataFrame contenente le feature.

    Returns:
        list[str]: Lista dei nomi di colonna contenenti valori numerici di metrica.
    """
    skip_cols = {'epoch_idx', 'start_timestamp', 'start_timestamp_rel',
                 'tmin', 'tmax', 'csv_counter', 'csv_timestamp'}
    return [c for c in df_m.columns
            if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c])]


def _resolve_metric_column(df, preferred_col):
    """
    Verifica se la colonna preferita è presente nel DataFrame.

    Parameters:
        df (pd.DataFrame): DataFrame da verificare.
        preferred_col (str): Nome della colonna cercata.

    Returns:
        str | None: Nome della colonna se presente, altrimenti None.
    """
    return preferred_col if preferred_col in df.columns else None


def _ensure_dir(path):
    """
    Assicura che la directory specificata esista creandola se necessario.

    Parameters:
        path (str): Percorso della directory.

    Returns:
        str: Percorso della directory.
    """
    os.makedirs(path, exist_ok=True)
    return path


def _save_csv(df, out_dir, filename):
    """
    Salva un DataFrame in formato CSV nella directory specificata.

    Parameters:
        df (pd.DataFrame): DataFrame da salvare.
        out_dir (str): Directory di destinazione.
        filename (str): Nome del file CSV.

    Returns:
        str: Percorso completo del file salvato.
    """
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"  Salvato: {path} ({len(df)} righe)")
    return path


def _format_numeric_value(value):
    """
    Formatta un singolo valore numerico per esportazione CSV (notazione scientifica per valori molto piccoli, altrimenti fino a 6 decimali).

    Parameters:
        value (any): Valore da formattare.

    Returns:
        str | any: Valore formattato come stringa o inalterato se NaN.
    """
    if pd.isna(value):
        return value
    v = float(value)
    if v != 0.0 and abs(v) < 1e-4:
        return f"{v:.6e}"
    return f"{v:.6f}" if not float(v).is_integer() else f"{v}"


def _format_csv_numeric_columns(df, numeric_cols):
    """
    Formatta le colonne numeriche specificate in un DataFrame.

    Parameters:
        df (pd.DataFrame): DataFrame di input.
        numeric_cols (list[str]): Elenco delle colonne numeriche da formattare.

    Returns:
        pd.DataFrame: Copia del DataFrame con le colonne formattate.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce').map(_format_numeric_value)
    return out



# =============================================================================
# COHERENCE EVALUATION (OPZIONE 2)
# =============================================================================

def _align_metrics(df_metrics, df_inference):
    """
    Allinea temporalmente le predizioni di rete neurale (inferenza) con le epoche delle metriche EEG.

    Cerca per ciascuna epoca EEG la predizione con timestamp relativo sovrapposto all'intervallo temporale
    dell'epoca, oppure seleziona il punto di inferenza temporalmente più vicino.

    Parameters:
        df_metrics (pd.DataFrame): DataFrame delle metriche EEG con colonna 'start_timestamp_rel'.
        df_inference (pd.DataFrame): DataFrame di inferenza con colonna 'timestamp_rel'.

    Returns:
        pd.DataFrame: Copia di df_metrics con colonna 'PREDICTION' e colonna target allineate.
    """
    if df_metrics.empty or df_inference.empty:
        return pd.DataFrame()

    df_inf_sorted = df_inference.sort_values('timestamp_rel')

    if 'start' in df_inf_sorted.columns and 'end' in df_inf_sorted.columns:
        durations = df_inf_sorted['end'] - df_inf_sorted['start']
    else:
        durations = 4.0

    target_col = 'PROB_CLASS_1' if 'PROB_CLASS_1' in df_inference.columns else ('PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in df_inference.columns else 'PREDICTION')

    aligned_values = []
    for _, row in df_metrics.iterrows():
        t = row['start_timestamp_rel']
        match = df_inf_sorted[(df_inf_sorted['timestamp_rel'] <= t + 0.01) & 
                              (t < df_inf_sorted['timestamp_rel'] + durations - 0.01)]

        if not match.empty:
            aligned_values.append(match.iloc[0][target_col])
        else:
            closest_idx = (df_inf_sorted['timestamp_rel'] - t).abs().idxmin()
            aligned_values.append(df_inf_sorted.loc[closest_idx, target_col])

    df_aligned = df_metrics.copy()
    df_aligned['PREDICTION'] = aligned_values
    df_aligned[target_col] = aligned_values
    return df_aligned


def _clean_numeric_series(x):
    """
    Converte una sequenza in un array NumPy unidimensionale di float e rimuove NaN/Inf.

    Parameters:
        x (pd.Series | np.ndarray | list): Serie di input.

    Returns:
        np.ndarray: Array NumPy 1D contenente solo valori finiti.
    """
    arr = np.asarray(x, dtype=float)
    return arr[np.isfinite(arr)]


def _clean_numeric_pair(x, y):
    """
    Allinea a coppie due serie numeriche mantenendo solo le posizioni valide e finite in entrambe.

    Parameters:
        x (pd.Series | np.ndarray | list): Prima serie.
        y (pd.Series | np.ndarray | list): Seconda serie.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coppia di array 1D allineati senza NaN o Inf.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _safe_adf(series, alpha=0.05):
    """
    Esegue il test Augmented Dickey-Fuller (ADF) per testare la stazionarietà della serie.

    Ipotesi nulla (H0): La serie possiede una radice unitaria (non stazionaria).
    Ipotesi alternativa (H1): La serie è stazionaria (p < alpha).

    Parameters:
        series (pd.Series | np.ndarray): Serie temporale da analizzare.
        alpha (float): Livello di significatività (default: 0.05).

    Returns:
        tuple[float, float, bool]: Statistica ADF, p-value, e flag booleano di stazionarietà.
    """
    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan, np.nan, False
    try:
        stat, pvalue, *_ = adfuller(s, autolag="AIC")
        return float(stat), float(pvalue), bool(pvalue < alpha)
    except Exception:
        return np.nan, np.nan, False


def _safe_ljungbox(series, lag=None, alpha=0.05):
    """
    Esegue il test di Ljung-Box per valutare la presenza di autocorrelazione seriale.

    Ipotesi nulla (H0): I residui sono indipendenti (assenza di autocorrelazione).
    Ipotesi alternativa (H1): È presente autocorrelazione seriale significativa (p < alpha).

    Parameters:
        series (pd.Series | np.ndarray): Serie temporale.
        lag (int | None): Numero di lag da considerare; se None, impostato a min(10, N//5).
        alpha (float): Livello di significatività (default: 0.05).

    Returns:
        tuple[float, float, int, bool]: Statistica LB, p-value, lag utilizzato, flag di autocorrelazione.
    """
    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan, np.nan, np.nan, False
    if lag is None:
        # Per serie ~300: lag 10 è una diagnostica semplice e leggibile.
        lag = min(10, max(1, len(s) // 5))
    try:
        lb = acorr_ljungbox(s, lags=[lag], return_df=True)
        stat = float(lb.iloc[0]["lb_stat"])
        pvalue = float(lb.iloc[0]["lb_pvalue"])
        return stat, pvalue, lag, bool(pvalue < alpha)
    except Exception:
        return np.nan, np.nan, lag, False


def _lag1_autocorr(series):
    """
    Calcola il coefficiente di autocorrelazione a lag 1 di una serie temporale.

    Parameters:
        series (pd.Series | np.ndarray): Serie temporale.

    Returns:
        float: Coefficiente di autocorrelazione r1 o NaN se dati insufficienti.
    """
    s = _clean_numeric_series(series)
    if len(s) < 3 or np.nanstd(s) == 0:
        return np.nan
    return float(np.corrcoef(s[:-1], s[1:])[0, 1])


def _first_zero_acf_lag(series, max_lag=50):
    """
    Identifica il lag a cui la funzione di autocorrelazione (ACF) scende a zero o diventa negativa.

    Fornisce una stima pratica della memoria temporale e della finestra di correlazione seriale.

    Parameters:
        series (pd.Series | np.ndarray): Serie temporale.
        max_lag (int): Massimo numero di lag da valutare (default: 50).

    Returns:
        int | float: Primo lag con ACF <= 0, oppure NaN se non raggiunto.
    """
    s = _clean_numeric_series(series)
    if len(s) < 20 or np.nanstd(s) == 0:
        return np.nan
    nlags = min(max_lag, len(s) // 2 - 1)
    if nlags < 1:
        return np.nan
    try:
        vals = acf(s, nlags=nlags, fft=True)
        for k in range(1, len(vals)):
            if vals[k] <= 0:
                return int(k)
        return np.nan
    except Exception:
        return np.nan


def _diagnose_single_series(series, alpha=0.05):
    """
    Esegue una diagnosi approfondita di stazionarietà (ADF) e autocorrelazione (Ljung-Box) su una serie singola.

    Valuta la serie allo stato grezzo (raw), dopo detrend lineare e dopo differenziazione prima,
    determinando la trasformazione consigliata per renderla stazionaria.

    Parameters:
        series (pd.Series | np.ndarray): Serie temporale.
        alpha (float): Livello di significatività per i test (default: 0.05).

    Returns:
        dict: Dizionario completo con statistiche ADF, Ljung-Box, lag1 autocorr e trasformazione suggerita.
    """
    s = _clean_numeric_series(series)
    adf_stat_raw, adf_p_raw, stationary_raw = _safe_adf(s, alpha=alpha)
    lb_stat_raw, lb_p_raw, lb_lag, autocorr_raw = _safe_ljungbox(s, alpha=alpha)

    if len(s) >= 20 and np.nanstd(s) > 0:
        s_det = detrend(s, type="linear")
        s_diff = np.diff(s)
    else:
        s_det = s
        s_diff = s

    adf_stat_det, adf_p_det, stationary_det = _safe_adf(s_det, alpha=alpha)
    adf_stat_diff, adf_p_diff, stationary_diff = _safe_adf(s_diff, alpha=alpha)

    if stationary_raw:
        suggested = "raw"
        s_after = s
    elif stationary_det:
        suggested = "linear_detrend"
        s_after = s_det
    else:
        suggested = "first_difference"
        s_after = s_diff

    adf_stat_after, adf_p_after, stationary_after = _safe_adf(s_after, alpha=alpha)
    lb_stat_after, lb_p_after, lb_lag_after, autocorr_after = _safe_ljungbox(s_after, alpha=alpha)

    return {
        "N": len(s),
        "ADF_stat_raw": adf_stat_raw,
        "ADF_pvalue_raw": adf_p_raw,
        "ADF_Stationary_raw": "Yes" if stationary_raw else "No",
        "LjungBox_stat_raw": lb_stat_raw,
        "LjungBox_pvalue_raw": lb_p_raw,
        "LjungBox_lag_raw": lb_lag,
        "Autocorrelation_raw": "Yes" if autocorr_raw else "No",
        "lag1_autocorr_raw": _lag1_autocorr(s),
        "first_zero_acf_lag_raw": _first_zero_acf_lag(s),
        "ADF_pvalue_after_linear_detrend": adf_p_det,
        "ADF_pvalue_after_first_difference": adf_p_diff,
        "Suggested_Transform": suggested,
        "ADF_stat_after_transform": adf_stat_after,
        "ADF_pvalue_after_transform": adf_p_after,
        "ADF_Stationary_after_transform": "Yes" if stationary_after else "No",
        "LjungBox_stat_after_transform": lb_stat_after,
        "LjungBox_pvalue_after_transform": lb_p_after,
        "LjungBox_lag_after_transform": lb_lag_after,
        "Autocorrelation_after_transform": "Yes" if autocorr_after else "No",
        "lag1_autocorr_after_transform": _lag1_autocorr(s_after),
        "first_zero_acf_lag_after_transform": _first_zero_acf_lag(s_after),
    }


def _prepare_stationary_pair(x, y, alpha=0.05):
    """
    Prepara una coppia di serie temporali per il calcolo della correlazione rendendole entrambe stazionarie.

    Pipeline gerarchica decisionale:
      1. Se entrambe le serie sono già stazionarie (ADF p < alpha): usa le serie originali ('raw').
      2. Altrimenti prova ad applicare il detrend lineare a entrambe ('linear_detrend').
      3. Se non basta a raggiungere la stazionarietà congiunta: calcola le differenze prime discrete ('first_difference').

    Parameters:
        x (np.ndarray): Prima serie temporale.
        y (np.ndarray): Seconda serie temporale.
        alpha (float): Soglia di significatività del test ADF (default: 0.05).

    Returns:
        tuple[np.ndarray, np.ndarray, str, dict]:
            Serie x trasformata, serie y trasformata, nome del metodo applicato ('raw', 'linear_detrend', 'first_difference'),
            e dizionario diagnostico dei valori ADF.
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 3:
        return x, y, "insufficient_data", {
            "ADF_x_raw": np.nan, "ADF_y_raw": np.nan,
            "ADF_x_after": np.nan, "ADF_y_after": np.nan,
            "stationary_raw_both": False, "stationary_after_both": False,
        }

    _, px_raw, sx_raw = _safe_adf(x, alpha=alpha)
    _, py_raw, sy_raw = _safe_adf(y, alpha=alpha)
    if sx_raw and sy_raw:
        return x, y, "raw", {
            "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
            "ADF_x_after": px_raw, "ADF_y_after": py_raw,
            "stationary_raw_both": True, "stationary_after_both": True,
        }

    x_det = detrend(x, type="linear")
    y_det = detrend(y, type="linear")
    _, px_det, sx_det = _safe_adf(x_det, alpha=alpha)
    _, py_det, sy_det = _safe_adf(y_det, alpha=alpha)
    if sx_det and sy_det:
        return x_det, y_det, "linear_detrend", {
            "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
            "ADF_x_after": px_det, "ADF_y_after": py_det,
            "stationary_raw_both": False, "stationary_after_both": True,
        }

    x_diff = np.diff(x)
    y_diff = np.diff(y)
    _, px_diff, sx_diff = _safe_adf(x_diff, alpha=alpha)
    _, py_diff, sy_diff = _safe_adf(y_diff, alpha=alpha)
    return x_diff, y_diff, "first_difference", {
        "ADF_x_raw": px_raw, "ADF_y_raw": py_raw,
        "ADF_x_after": px_diff, "ADF_y_after": py_diff,
        "stationary_raw_both": False, "stationary_after_both": bool(sx_diff and sy_diff),
    }


def _spearman_block_bootstrap_ci(x, y, block_length=None, n_bootstrap=2000, alpha=0.05):
    """
    Calcola l'intervallo di confidenza bootstrap al (1-alpha)% per il coefficiente di Spearman (rho)
    utilizzando il Moving Block Bootstrap (Künsch, 1989).

    Ricampiona blocchi temporali contigui sovrapposti di lunghezza `block_length`
    simultaneamente su x e y per preservare sia la struttura di dipendenza seriale interna
    sia la relazione temporale tra le due serie.

    Parameters:
        x (pd.Series | np.ndarray | list): Prima serie temporale (dati grezzi).
        y (pd.Series | np.ndarray | list): Seconda serie temporale (dati grezzi).
        block_length (int | None): Lunghezza del blocco. Se None, stimata come round(n**(1/3)), min 2.
        n_bootstrap (int): Numero di repliche bootstrap (default: 2000).
        alpha (float): Livello di significatività (default: 0.05 per CI 95%).

    Returns:
        tuple[float, float, int, int]: (ci_lower, ci_upper, n_bootstrap_effettivo, block_length_usato).
    """
    x, y = _clean_numeric_pair(x, y)
    n = len(x)
    if n < 4 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan, 0, 0

    if block_length is None:
        block_length = max(2, int(np.round(n ** (1.0 / 3.0))))
    else:
        block_length = max(2, int(block_length))
    block_length = min(block_length, n)

    rho_obs, _ = spearmanr(x, y)
    if not np.isfinite(rho_obs):
        return np.nan, np.nan, 0, block_length

    m = n - block_length + 1
    if m <= 0:
        return np.nan, np.nan, 0, block_length

    k_blocks = int(np.ceil(n / block_length))
    starts = np.random.randint(0, m, size=(n_bootstrap, k_blocks))
    offsets = np.arange(block_length)
    boot_indices = (starts[:, :, None] + offsets[None, None, :]).reshape(n_bootstrap, -1)
    boot_indices = boot_indices[:, :n]

    x_boot = x[boot_indices]
    y_boot = y[boot_indices]

    rx = rankdata(x_boot, axis=1).astype(float)
    ry = rankdata(y_boot, axis=1).astype(float)

    rx_c = rx - np.mean(rx, axis=1, keepdims=True)
    ry_c = ry - np.mean(ry, axis=1, keepdims=True)

    norm_x = np.sqrt(np.sum(rx_c ** 2, axis=1))
    norm_y = np.sqrt(np.sum(ry_c ** 2, axis=1))
    denom = norm_x * norm_y

    valid_mask = denom > 0
    if not np.any(valid_mask):
        return np.nan, np.nan, 0, block_length

    boot_rhos = np.full(n_bootstrap, np.nan)
    boot_rhos[valid_mask] = np.sum(rx_c[valid_mask] * ry_c[valid_mask], axis=1) / denom[valid_mask]

    valid_rhos = boot_rhos[np.isfinite(boot_rhos)]
    n_eff_boot = len(valid_rhos)
    if n_eff_boot == 0:
        return np.nan, np.nan, 0, block_length

    lower_p = (alpha / 2.0) * 100.0
    upper_p = (1.0 - alpha / 2.0) * 100.0
    ci_lower = float(np.percentile(valid_rhos, lower_p))
    ci_upper = float(np.percentile(valid_rhos, upper_p))
    return float(ci_lower), float(ci_upper), int(n_eff_boot), int(block_length)


def _zscore_series(x):
    """
    Standardizza una serie numerica sottraendo la media e dividendo per la deviazione standard (z-score).

    Parameters:
        x (np.ndarray): Serie di input.

    Returns:
        np.ndarray: Serie z-score normalizzata.
    """
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x, dtype=float)
    return (x - mu) / sd


def _minmax01(x):
    """
    Scala una serie numerica nell'intervallo [0, 1] tramite trasformazione Min-Max.

    Parameters:
        x (np.ndarray): Serie di input.

    Returns:
        np.ndarray: Serie scalata in [0, 1].
    """
    x = np.asarray(x, dtype=float)
    mn = np.nanmin(x)
    mx = np.nanmax(x)
    if not np.isfinite(mx - mn) or (mx - mn) == 0:
        return np.zeros_like(x, dtype=float)
    return (x - mn) / (mx - mn)


def _euclidean_distance_minmax(x, y):
    """
    Calcola la distanza euclidea normalizzata (RMSE) tra due serie temporali scalate indipendentemente in [0, 1].

    Parameters:
        x (np.ndarray): Prima serie.
        y (np.ndarray): Seconda serie.

    Returns:
        float: Valore della distanza euclidea normalizzata in scala [0, 1].
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.nan
    xn = _minmax01(x)
    yn = _minmax01(y)
    return float(np.sqrt(np.nanmean((xn - yn) ** 2)))


def _cosine_similarity_minmax(x, y):
    """
    Calcola la cosine similarity tra due serie temporali scalate indipendentemente in [0, 1].

    Parameters:
        x (np.ndarray): Prima serie.
        y (np.ndarray): Seconda serie.

    Returns:
        float: Valore di cosine similarity compreso tra 0 e 1 (o [-1, 1]).
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.nan
    xn = _minmax01(x)
    yn = _minmax01(y)
    norm_x = np.linalg.norm(xn)
    norm_y = np.linalg.norm(yn)
    if norm_x == 0 or norm_y == 0:
        return np.nan
    return float(np.dot(xn, yn) / (norm_x * norm_y))


def _dwt_distance_minmax(x, y):
    """
    Calcola la distanza Dynamic Time Warping (DTW) tra due serie temporali scalate indipendentemente in [0, 1].

    Parameters:
        x (np.ndarray): Prima serie.
        y (np.ndarray): Seconda serie.

    Returns:
        float: Valore della distanza DTW normalizzata per la lunghezza del path.
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.nan
    xn = _minmax01(x)
    yn = _minmax01(y)
    try:
        dist, path = fastdtw(xn, yn, dist=lambda a, b: abs(a - b))
        return float(dist / len(path)) if len(path) > 0 else float(dist)
    except Exception:
        return np.nan


def _first_difference_pair(x, y):
    """
    Allinea due serie e ne calcola le rispettive derivate prime discrete tramite differenze finite consecutive.

    Parameters:
        x (np.ndarray): Prima serie temporale.
        y (np.ndarray): Seconda serie temporale.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coppia di array contenenti le differenze prime discrete (dx, dy).
    """
    x, y = _clean_numeric_pair(x, y)
    if len(x) < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.diff(x), np.diff(y)


def _assign_final_rank(df, group_cols, sort_cols, ascending, output_col):
    """
    Assegna un ranking intero progressivo deterministico e stabile gestendo esplicitamente i criteri di tie-break.

    Parameters:
        df (pd.DataFrame): DataFrame da ordinare e rankare.
        group_cols (list[str]): Colonne su cui raggruppare (es. ['Subject', 'Target']).
        sort_cols (list[str]): Colonne gerarchiche di ordinamento per il tie-break.
        ascending (list[bool]): Direzioni di ordinamento corrispondenti a sort_cols.
        output_col (str): Nome della colonna di output in cui salvare il rank finale.

    Returns:
        pd.DataFrame: DataFrame con la nuova colonna di rank aggiunta.
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    for col in sort_cols:
        if col not in df.columns:
            df[col] = np.nan

    orig_col = f'_orig_order_for_{output_col}'
    df[orig_col] = np.arange(len(df))
    sort_by = list(group_cols) + list(sort_cols)
    sort_ascending = [True] * len(group_cols) + list(ascending)
    df_sorted = df.sort_values(sort_by, ascending=sort_ascending, kind='mergesort')

    if group_cols:
        df_sorted[output_col] = df_sorted.groupby(group_cols).cumcount() + 1
    else:
        df_sorted[output_col] = np.arange(len(df_sorted)) + 1

    rank_map = df_sorted.set_index(orig_col)[output_col]
    df[output_col] = df[orig_col].map(rank_map).astype(int)
    df.drop(columns=[orig_col], inplace=True)
    return df


def _parse_evaluation_mode(raw_mode=None):
    """
    Interpreta il parametro EVALUATION_MODE.
    Supporta:
      - Singola metrica: "spearman", "euclidean", "cosine", "dwt"
      - Due metriche: ("spearman", "cosine"), ["spearman", "euclidean"], ("euclidean", "dwt"), "spearman, cosine", ecc.
      - Tre o piu metriche: "all", ("spearman", "euclidean", "cosine", "dwt"), ecc.

    Returns:
        tuple[list[str], str]: (lista ordinata delle metriche selezionate, stringa identificativa univoca)
    """
    if raw_mode is None:
        raw_mode = getattr(cst, 'EVALUATION_MODE', 'spearman')

    if isinstance(raw_mode, (list, tuple, set)):
        raw_items = [str(x).lower().strip() for x in raw_mode]
    elif isinstance(raw_mode, str):
        s = raw_mode.lower().strip()
        if s == 'all':
            raw_items = ['spearman', 'euclidean', 'cosine', 'dwt']
        else:
            raw_items = [re.sub(r'[^a-z]', '', x) for x in re.split(r'[,+_\s/]+', s) if x.strip()]
    else:
        raw_items = [str(raw_mode).lower().strip()]

    valid_canonical = ['spearman', 'euclidean', 'cosine', 'dwt']
    selected = []
    for item in raw_items:
        for m in valid_canonical:
            if (m in item or (m == 'dwt' and 'dtw' in item)) and m not in selected:
                selected.append(m)

    if not selected:
        selected = ['spearman']

    mode_str = '_'.join(selected) if len(selected) > 1 else selected[0]
    return selected, mode_str


def _add_ranking_columns(df_res):
    """
    Calcola e aggiunge le colonne di ranking locale per ogni coppia (Subject x Target).

    Criteri di ordinamento e tie-break:
      - 1 metrica (es. "spearman", "euclidean", "dwt"): Rango primario con tie-break ordinato sulle restanti
      - 2 metriche (es. "euclidean", "dwt"): Media combinata dei 2 ranghi con tie-break sulle metriche rimanenti
      - Tutte le metriche ("all"): Media combinata di tutti i ranghi con tie-break

    Assegna Final_Rank e Best_Selected in base alla modalità impostata in cst.EVALUATION_MODE.

    Parameters:
        df_res (pd.DataFrame): DataFrame contenente i risultati di coerenza del soggetto.

    Returns:
        pd.DataFrame: DataFrame arricchito con rank locali e indicatori di significatività.
    """
    if df_res is None or df_res.empty:
        return df_res

    df = df_res.copy()
    numeric_cols = ['Spearman_rho', 'Spearman_CI_lower', 'Spearman_CI_upper', 'Euclidean_distance', 'Cosine_similarity', 'DWT_distance']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'Spearman_rho' in df.columns:
        df['Spearman_primary_score'] = df['Spearman_rho']
    else:
        df['Spearman_primary_score'] = np.nan

    group_cols = [c for c in ['Subject', 'pm/tsc'] if c in df.columns]

    if group_cols:
        df['Rank_Spearman'] = df.groupby(group_cols)['Spearman_primary_score'].rank(
            ascending=False, method='min', na_option='bottom'
        )
        if 'Euclidean_distance' in df.columns:
            df['Rank_Euclidean'] = df.groupby(group_cols)['Euclidean_distance'].rank(
                ascending=True, method='min', na_option='bottom'
            )
        if 'Cosine_similarity' in df.columns:
            df['Rank_Cosine'] = df.groupby(group_cols)['Cosine_similarity'].rank(
                ascending=False, method='min', na_option='bottom'
            )
        if 'DWT_distance' in df.columns:
            df['Rank_DWT'] = df.groupby(group_cols)['DWT_distance'].rank(
                ascending=True, method='min', na_option='bottom'
            )
    else:
        df['Rank_Spearman'] = df['Spearman_primary_score'].rank(ascending=False, method='min', na_option='bottom')
        if 'Euclidean_distance' in df.columns:
            df['Rank_Euclidean'] = df['Euclidean_distance'].rank(ascending=True, method='min', na_option='bottom')
        if 'Cosine_similarity' in df.columns:
            df['Rank_Cosine'] = df['Cosine_similarity'].rank(ascending=False, method='min', na_option='bottom')
        if 'DWT_distance' in df.columns:
            df['Rank_DWT'] = df['DWT_distance'].rank(ascending=True, method='min', na_option='bottom')

    # 1. Metriche singole
    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_Spearman', 'Spearman_primary_score', 'Euclidean_distance', 'DWT_distance', 'Cosine_similarity'],
        [True, False, True, True, False],
        'Final_Rank_Spearman',
    )

    if 'Euclidean_distance' in df.columns:
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Euclidean', 'Euclidean_distance', 'DWT_distance', 'Spearman_primary_score', 'Cosine_similarity'],
            [True, True, True, False, False],
            'Final_Rank_Euclidean',
        )

    if 'Cosine_similarity' in df.columns:
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Cosine', 'Cosine_similarity', 'Spearman_primary_score', 'Euclidean_distance', 'DWT_distance'],
            [True, False, False, True, True],
            'Final_Rank_Cosine',
        )

    if 'DWT_distance' in df.columns:
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_DWT', 'DWT_distance', 'Euclidean_distance', 'Spearman_primary_score', 'Cosine_similarity'],
            [True, True, True, False, False],
            'Final_Rank_DWT',
        )

    # 2. Coppie di metriche con tie-break sulle metriche rimanenti
    if 'Rank_Spearman' in df.columns and 'Rank_Cosine' in df.columns:
        df['Rank_Spearman_Cosine_Mean'] = df[['Rank_Spearman', 'Rank_Cosine']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Spearman_Cosine_Mean', 'Rank_Euclidean', 'Euclidean_distance', 'DWT_distance', 'Spearman_primary_score', 'Cosine_similarity'],
            [True, True, True, True, False, False],
            'Final_Rank_Spearman_Cosine',
        )

    if 'Rank_Spearman' in df.columns and 'Rank_Euclidean' in df.columns:
        df['Rank_Spearman_Euclidean_Mean'] = df[['Rank_Spearman', 'Rank_Euclidean']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Spearman_Euclidean_Mean', 'Rank_DWT', 'DWT_distance', 'Rank_Cosine', 'Cosine_similarity', 'Spearman_primary_score', 'Euclidean_distance'],
            [True, True, True, True, False, False, True],
            'Final_Rank_Spearman_Euclidean',
        )

    if 'Rank_Euclidean' in df.columns and 'Rank_Cosine' in df.columns:
        df['Rank_Euclidean_Cosine_Mean'] = df[['Rank_Euclidean', 'Rank_Cosine']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Euclidean_Cosine_Mean', 'Rank_Spearman', 'Spearman_primary_score', 'DWT_distance', 'Euclidean_distance', 'Cosine_similarity'],
            [True, True, False, True, True, False],
            'Final_Rank_Euclidean_Cosine',
        )

    if 'Rank_Euclidean' in df.columns and 'Rank_DWT' in df.columns:
        df['Rank_Euclidean_DWT_Mean'] = df[['Rank_Euclidean', 'Rank_DWT']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Euclidean_DWT_Mean', 'Rank_Spearman', 'Spearman_primary_score', 'Euclidean_distance', 'DWT_distance', 'Cosine_similarity'],
            [True, True, False, True, True, False],
            'Final_Rank_Euclidean_DWT',
        )

    if 'Rank_Spearman' in df.columns and 'Rank_DWT' in df.columns:
        df['Rank_Spearman_DWT_Mean'] = df[['Rank_Spearman', 'Rank_DWT']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Spearman_DWT_Mean', 'Rank_Euclidean', 'Euclidean_distance', 'Spearman_primary_score', 'DWT_distance', 'Cosine_similarity'],
            [True, True, True, False, True, False],
            'Final_Rank_Spearman_DWT',
        )

    if 'Rank_Cosine' in df.columns and 'Rank_DWT' in df.columns:
        df['Rank_Cosine_DWT_Mean'] = df[['Rank_Cosine', 'Rank_DWT']].mean(axis=1)
        df = _assign_final_rank(
            df,
            group_cols,
            ['Rank_Cosine_DWT_Mean', 'Rank_Euclidean', 'Euclidean_distance', 'DWT_distance', 'Spearman_primary_score', 'Cosine_similarity'],
            [True, True, True, True, False, False],
            'Final_Rank_Cosine_DWT',
        )

    # 3. Tutte le metriche ("all")
    rank_cols_for_all = [c for c in ['Rank_Spearman', 'Rank_Euclidean', 'Rank_Cosine', 'Rank_DWT'] if c in df.columns]
    if rank_cols_for_all:
        df['Rank_All_Mean'] = df[rank_cols_for_all].mean(axis=1)
    else:
        df['Rank_All_Mean'] = np.nan

    df = _assign_final_rank(
        df,
        group_cols,
        ['Rank_All_Mean', 'Euclidean_distance', 'DWT_distance', 'Spearman_primary_score', 'Cosine_similarity'],
        [True, True, True, False, False],
        'Final_Rank_All',
    )

    # Risoluzione del Final_Rank attivo secondo EVALUATION_MODE
    selected_metrics, eval_mode_str = _parse_evaluation_mode(getattr(cst, 'EVALUATION_MODE', 'spearman'))
    sel_set = set(selected_metrics)

    if len(selected_metrics) == 1:
        metric = selected_metrics[0]
        if metric == 'euclidean' and 'Final_Rank_Euclidean' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Euclidean']
        elif metric == 'cosine' and 'Final_Rank_Cosine' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Cosine']
        elif metric == 'dwt' and 'Final_Rank_DWT' in df.columns:
            df['Final_Rank'] = df['Final_Rank_DWT']
        else:
            df['Final_Rank'] = df['Final_Rank_Spearman']
    elif len(selected_metrics) == 2:
        if sel_set == {'euclidean', 'dwt'} and 'Final_Rank_Euclidean_DWT' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Euclidean_DWT']
        elif sel_set == {'spearman', 'cosine'} and 'Final_Rank_Spearman_Cosine' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Spearman_Cosine']
        elif sel_set == {'spearman', 'euclidean'} and 'Final_Rank_Spearman_Euclidean' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Spearman_Euclidean']
        elif sel_set == {'euclidean', 'cosine'} and 'Final_Rank_Euclidean_Cosine' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Euclidean_Cosine']
        elif sel_set == {'spearman', 'dwt'} and 'Final_Rank_Spearman_DWT' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Spearman_DWT']
        elif sel_set == {'cosine', 'dwt'} and 'Final_Rank_Cosine_DWT' in df.columns:
            df['Final_Rank'] = df['Final_Rank_Cosine_DWT']
        else:
            df['Final_Rank'] = df['Final_Rank_Spearman']
    else:
        if 'Final_Rank_All' in df.columns:
            df['Final_Rank'] = df['Final_Rank_All']
        else:
            df['Final_Rank'] = df['Final_Rank_Spearman']

    df['Best_Selected'] = df['Final_Rank'] == 1
    df['Best_Spearman_Selected'] = df['Final_Rank_Spearman'] == 1
    if 'Final_Rank_Euclidean' in df.columns:
        df['Best_Euclidean_Selected'] = df['Final_Rank_Euclidean'] == 1
    if 'Final_Rank_Cosine' in df.columns:
        df['Best_Cosine_Selected'] = df['Final_Rank_Cosine'] == 1
    if 'Final_Rank_DWT' in df.columns:
        df['Best_DWT_Selected'] = df['Final_Rank_DWT'] == 1
    if 'Final_Rank_All' in df.columns:
        df['Best_All_Selected'] = df['Final_Rank_All'] == 1

    if 'Spearman_Significant_CI' in df.columns:
        df['Spearman_significant_CI'] = df['Spearman_Significant_CI'].astype(bool)
    elif 'Spearman_CI_lower' in df.columns and 'Spearman_CI_upper' in df.columns:
        low = pd.to_numeric(df['Spearman_CI_lower'], errors='coerce')
        up = pd.to_numeric(df['Spearman_CI_upper'], errors='coerce')
        df['Spearman_significant_CI'] = low.notna() & up.notna() & ~((low <= 0) & (up >= 0))
    else:
        df['Spearman_significant_CI'] = False

    df['Selection_Method'] = f'evaluation_mode_{eval_mode_str}'
    return df


def _build_selection_ready_dataframe(df_res):
    """
    Genera il DataFrame compatto contenente solo le colonne essenziali per la selezione e la meta-analisi.

    Una riga = Subject x Target x EEG_Metric.
    Rinomina le colonne con nomenclature standard per la pubblicazione e l'aggregazione.

    Parameters:
        df_res (pd.DataFrame): DataFrame completo con i risultati per tutti i soggetti.

    Returns:
        pd.DataFrame: DataFrame compatto ordinato per Subject, Target e Final_Rank.
    """
    if df_res is None or df_res.empty:
        return df_res

    df = df_res.copy()

    rename_map = {
        'band/ratio': 'EEG_Metric',
        'pm/tsc': 'Target',
    }
    df = df.rename(columns=rename_map)

    df['Is_Negative_Correlation'] = df['Spearman_rho'].apply(lambda r: True if pd.notna(r) and r < 0 else False)

    compact_cols = [
        'Subject',
        'Target',
        'EEG_Metric',
        'Best_Selected',
        'Final_Rank',
        'Final_Rank_Spearman',
        'Final_Rank_Euclidean',
        'Final_Rank_Cosine',
        'Final_Rank_DWT',
        'Final_Rank_Spearman_Cosine',
        'Final_Rank_Spearman_Euclidean',
        'Final_Rank_Euclidean_Cosine',
        'Final_Rank_Euclidean_DWT',
        'Final_Rank_Spearman_DWT',
        'Final_Rank_Cosine_DWT',
        'Final_Rank_All',
        'Spearman_rho',
        'Spearman_CI_lower',
        'Spearman_CI_upper',
        'Spearman_significant_CI',
        'Euclidean_distance',
        'Cosine_similarity',
        'DWT_distance',
        'Rank_All_Mean',
        'Rank_Spearman_Cosine_Mean',
        'Rank_Spearman_Euclidean_Mean',
        'Rank_Euclidean_Cosine_Mean',
        'Rank_Euclidean_DWT_Mean',
        'Block_Bootstrap_N',
        'Block_Bootstrap_Length',
        'Best_Spearman_Selected',
        'Best_Euclidean_Selected',
        'Best_Cosine_Selected',
        'Best_DWT_Selected',
        'Best_All_Selected',
        'Is_Negative_Correlation',
        'N_used',
    ]
    compact_cols = [c for c in compact_cols if c in df.columns]
    df = df[compact_cols].copy()

    sort_cols = [c for c in ['Subject', 'Target', 'Final_Rank'] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


LOCAL_SELECTION_METHODS = [
    {
        'key': 'spearman',
        'label': 'Spearman',
        'rank_col': 'Final_Rank_Spearman',
        'best_col': 'Best_Spearman_Selected',
    },
    {
        'key': 'euclidean',
        'label': 'Euclidean_distance',
        'rank_col': 'Final_Rank_Euclidean',
        'best_col': 'Best_Euclidean_Selected',
    },
    {
        'key': 'cosine',
        'label': 'Cosine_similarity',
        'rank_col': 'Final_Rank_Cosine',
        'best_col': 'Best_Cosine_Selected',
    },
    {
        'key': 'dwt',
        'label': 'DWT_distance',
        'rank_col': 'Final_Rank_DWT',
        'best_col': 'Best_DWT_Selected',
    },
    {
        'key': 'euclidean_dwt',
        'label': 'Euclidean_DWT',
        'rank_col': 'Final_Rank_Euclidean_DWT',
        'best_col': 'Best_Euclidean_DWT_Selected',
    },
    {
        'key': 'spearman_cosine',
        'label': 'Spearman_Cosine',
        'rank_col': 'Final_Rank_Spearman_Cosine',
        'best_col': 'Best_Spearman_Cosine_Selected',
    },
    {
        'key': 'spearman_euclidean',
        'label': 'Spearman_Euclidean',
        'rank_col': 'Final_Rank_Spearman_Euclidean',
        'best_col': 'Best_Spearman_Euclidean_Selected',
    },
    {
        'key': 'euclidean_cosine',
        'label': 'Euclidean_Cosine',
        'rank_col': 'Final_Rank_Euclidean_Cosine',
        'best_col': 'Best_Euclidean_Cosine_Selected',
    },
    {
        'key': 'all',
        'label': 'Combined_All',
        'rank_col': 'Final_Rank_All',
        'best_col': 'Best_All_Selected',
    },
]


def _build_legenda_dataframe():
    """
    Restituisce un DataFrame con la legenda descrittiva di tutte le colonne usate nelle tabelle di selezione.
    """
    legenda = [
        ("Subject", "Identificativo della registrazione/soggetto."),
        ("Target", "Metrica target di riferimento (Stress, Cognitive Load, Attention, o output di rete/PM)."),
        ("EEG_Metric", "Biomarcatore EEG analizzato (banda di frequenza o rapporto tra bande)."),
        ("Best_Selected", "Indicatore booleano (True per la metrica con rank 1 secondo l'EVALUATION_MODE attivo)."),
        ("Final_Rank", "Rango deterministico complessivo secondo l'EVALUATION_MODE attivo configurato."),
        ("Final_Rank_Spearman", "Rango deterministico basato su Spearman rho con tie-break: Spearman > Distanza Euclidea > DWT > Cosine Similarity."),
        ("Final_Rank_Euclidean", "Rango deterministico basato su Distanza Euclidea con tie-break: Distanza Euclidea > DWT > Spearman > Cosine Similarity."),
        ("Final_Rank_Cosine", "Rango deterministico basato su Cosine Similarity con tie-break: Cosine Similarity > Spearman > Distanza Euclidea > DWT."),
        ("Final_Rank_DWT", "Rango deterministico basato su Dynamic Time Warping (DTW) con tie-break: DWT > Distanza Euclidea > Spearman > Cosine Similarity."),
        ("Final_Rank_Spearman_Cosine", "Rango deterministico basato sulla media Spearman + Cosine con tie-break su Distanza Euclidea."),
        ("Final_Rank_Spearman_Euclidean", "Rango deterministico basato sulla media Spearman + Euclidean con tie-break su DWT."),
        ("Final_Rank_Euclidean_Cosine", "Rango deterministico basato sulla media Euclidean + Cosine con tie-break su DWT."),
        ("Final_Rank_Euclidean_DWT", "Rango deterministico basato sulla media Euclidean + DWT con tie-break su Spearman rho."),
        ("Final_Rank_Spearman_DWT", "Rango deterministico basato sulla media Spearman + DWT con tie-break su Distanza Euclidea."),
        ("Final_Rank_Cosine_DWT", "Rango deterministico basato sulla media Cosine + DWT con tie-break su Distanza Euclidea."),
        ("Final_Rank_All", "Rango deterministico basato sulla media di tutti i ranghi con tie-break: Distanza Euclidea > DWT > Spearman > Cosine Similarity."),
        ("Spearman_rho", "Coefficiente di correlazione per ranghi di Spearman tra EEG e Target su serie raw."),
        ("Spearman_CI_lower", "Limite inferiore dell'intervallo di confidenza al 95% per Spearman rho (Moving Block Bootstrap)."),
        ("Spearman_CI_upper", "Limite superiore dell'intervallo di confidenza al 95% per Spearman rho (Moving Block Bootstrap)."),
        ("Spearman_significant_CI", "True se l'intervallo di confidenza al 95% non include lo zero (correlazione statisticamente significativa)."),
        ("Euclidean_distance", "Distanza Euclidea normalizzata (RMSE) tra le serie temporali scalate in [0, 1]."),
        ("Cosine_similarity", "Cosine similarity tra le serie temporali scalate in [0, 1]."),
        ("DWT_distance", "Distanza Dynamic Time Warping (DTW) normalizzata tra le serie temporali scalate in [0, 1]."),
        ("Rank_All_Mean", "Media aritmetica dei ranghi Spearman, Distanza Euclidea, Cosine Similarity e DWT."),
        ("Rank_Euclidean_DWT_Mean", "Media aritmetica dei ranghi Distanza Euclidea e Dynamic Time Warping (DWT)."),
        ("Block_Bootstrap_N", "Numero di repliche bootstrap effettive calcolate (2000)."),
        ("Block_Bootstrap_Length", "Lunghezza del blocco temporale contiguo usato nel Moving Block Bootstrap."),
        ("Best_Spearman_Selected", "True per la metrica con rank 1 secondo il criterio Spearman."),
        ("Best_Euclidean_Selected", "True per la metrica con rank 1 secondo il criterio Distanza Euclidea."),
        ("Best_Cosine_Selected", "True per la metrica con rank 1 secondo il criterio Cosine Similarity."),
        ("Best_DWT_Selected", "True per la metrica con rank 1 secondo il criterio Dynamic Time Warping (DWT)."),
        ("Best_All_Selected", "True per la metrica con rank 1 secondo il criterio combinato All."),
        ("Is_Negative_Correlation", "True se il coefficiente Spearman rho e' negativo (relazione inversa)."),
        ("N_used", "Numero di epoche temporali valide utilizzate nel calcolo."),
        ("Selection_Criterion", "Criterio di selezione applicato al foglio."),
        ("Criterion_Rank", "Rango progressivo della metrica secondo lo specifico criterio del foglio."),
    ]
    return pd.DataFrame(legenda, columns=["Nome_Campo", "Descrizione"])


def _build_global_legenda_dataframe():
    """
    Restituisce un DataFrame con la legenda descrittiva delle colonne della meta-analisi globale di coorte.
    """
    legenda = [
        ("Target", "Metrica target di riferimento (Stress, Cognitive Load, Attention, PM o Inferenza rete)."),
        ("EEG_Metric", "Biomarcatore EEG analizzato (banda di frequenza o rapporto tra bande)."),
        ("PRIMARY_Best_Metric_Selected", "True per la metrica vincente globale per il target secondo l'EVALUATION_MODE attivo."),
        ("PRIMARY_Global_Rank", "Rango globale deterministico principale secondo l'EVALUATION_MODE configurato."),
        ("Spearman_Best_Metric_Selected", "True per la metrica vincente globale secondo il criterio Spearman Fisher-Z."),
        ("Euclidean_Best_Metric_Selected", "True per la metrica vincente globale secondo il criterio Distanza Euclidea."),
        ("Cosine_Best_Metric_Selected", "True per la metrica vincente globale secondo il criterio Cosine Similarity."),
        ("DWT_Best_Metric_Selected", "True per la metrica vincente globale secondo il criterio Dynamic Time Warping (DWT)."),
        ("All_Best_Metric_Selected", "True per la metrica vincente globale secondo il criterio combinato All."),
        ("Spearman_Global_Rank", "Rango globale basato su Spearman Fisher-Z con tie-break: Spearman > Distanza Euclidea > DWT > Cosine Similarity."),
        ("Euclidean_Global_Rank", "Rango globale basato su Distanza Euclidea con tie-break: Distanza Euclidea > DWT > Spearman > Cosine Similarity."),
        ("Cosine_Global_Rank", "Rango globale basato su Cosine Similarity con tie-break: Cosine Similarity > Spearman > Distanza Euclidea > DWT."),
        ("DWT_Global_Rank", "Rango globale basato su Dynamic Time Warping (DWT) con tie-break: DWT > Distanza Euclidea > Spearman > Cosine Similarity."),
        ("Spearman_Cosine_Global_Rank", "Rango globale basato sulla media Spearman + Cosine con tie-break su Distanza Euclidea."),
        ("Spearman_Euclidean_Global_Rank", "Rango globale basato sulla media Spearman + Euclidean con tie-break su DWT."),
        ("Euclidean_Cosine_Global_Rank", "Rango globale basato sulla media Euclidean + Cosine con tie-break su DWT."),
        ("Euclidean_DWT_Global_Rank", "Rango globale basato sulla media Euclidean + DWT con tie-break su Spearman rho."),
        ("Spearman_DWT_Global_Rank", "Rango globale basato sulla media Spearman + DWT con tie-break su Distanza Euclidea."),
        ("Cosine_DWT_Global_Rank", "Rango globale basato sulla media Cosine + DWT con tie-break su Distanza Euclidea."),
        ("All_Global_Rank", "Rango globale basato sulla media dei ranghi globali con tie-break: Distanza Euclidea > DWT > Spearman > Cosine Similarity."),
        ("Is_Negative_Correlation", "True se la correlazione globale Fisher-Z e' negativa (relazione inversa)."),
        ("PRIMARY_Global_Spearman_rho_FisherZ", "Media dei coefficienti Spearman calcolata tramite trasformata Z di Fisher su tutti i soggetti."),
        ("SECONDARY_Global_Spearman_Mean_Rank", "Media aritmetica dei ranghi locali assegnati alla metrica tra tutti i soggetti della coorte."),
        ("SECONDARY_Spearman_Significant_Subject_Rate", "Percentuale di soggetti (0.0 - 1.0) in cui l'intervallo di confidenza al 95% esclude lo zero."),
        ("SECONDARY_Global_Euclidean_distance", "Media della Distanza Euclidea normalizzata (RMSE) tra tutti i soggetti."),
        ("SECONDARY_Global_Cosine_similarity", "Media della Cosine Similarity tra tutti i soggetti."),
        ("SECONDARY_Global_DWT_distance", "Media della Distanza Dynamic Time Warping (DTW) normalizzata tra tutti i soggetti."),
        ("Selection_Criterion", "Nome descrittivo del criterio di selezione applicato al foglio."),
        ("Criterion_Rank", "Rango progressivo della metrica secondo lo specifico criterio del foglio."),
    ]
    return pd.DataFrame(legenda, columns=["Nome_Campo", "Descrizione"])


def _save_local_selection_outputs(df_selection, output_dir):
    """
    Esporta i file Excel compatti dei biomarcatori vincenti (best_metric.xlsx)
    e della Top-3 (top3_metric.xlsx) con foglio di Legenda per ciascuna registrazione.

    Fogli inclusi:
      - FINAL (in base a EVALUATION_MODE attivo)
      - spearman
      - euclidean
      - cosine
      - dwt
      - all
      - Legenda

    Parameters:
        df_selection (pd.DataFrame): DataFrame compatto filtrato per singola registrazione.
        output_dir (str | Path): Cartella del soggetto (es. RESULTS/{REC}/).

    Returns:
        list[Path]: Percorsi dei file Excel salvati.
    """
    if df_selection is None or df_selection.empty:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    df_legenda = _build_legenda_dataframe()
    _, eval_mode = _parse_evaluation_mode(getattr(cst, 'EVALUATION_MODE', 'spearman'))

    # 1. best_metric.xlsx: fogli FINAL, spearman, euclidean, cosine, dwt, all, Legenda
    if 'Best_Selected' in df_selection.columns:
        df_final = df_selection[df_selection['Best_Selected'].astype(bool)].copy()
    elif 'Final_Rank' in df_selection.columns:
        df_final = df_selection[pd.to_numeric(df_selection['Final_Rank'], errors='coerce') == 1].copy()
    else:
        df_final = df_selection.copy()
    df_final['Selection_Criterion'] = f'EVALUATION_MODE_{eval_mode}'
    df_final['Criterion_Rank'] = 1

    # Spearman sheet
    mask_sp = df_selection['Best_Spearman_Selected'].astype(bool) if 'Best_Spearman_Selected' in df_selection.columns else (pd.to_numeric(df_selection.get('Final_Rank_Spearman'), errors='coerce') == 1)
    df_sp_best = df_selection.loc[mask_sp].copy()
    df_sp_best['Selection_Criterion'] = 'Spearman'
    df_sp_best['Criterion_Rank'] = 1

    # Euclidean sheet
    mask_eucl = df_selection['Best_Euclidean_Selected'].astype(bool) if 'Best_Euclidean_Selected' in df_selection.columns else (pd.to_numeric(df_selection.get('Final_Rank_Euclidean'), errors='coerce') == 1)
    df_eucl_best = df_selection.loc[mask_eucl].copy()
    df_eucl_best['Selection_Criterion'] = 'Euclidean_distance'
    df_eucl_best['Criterion_Rank'] = 1

    # Cosine sheet
    mask_cos = df_selection['Best_Cosine_Selected'].astype(bool) if 'Best_Cosine_Selected' in df_selection.columns else (pd.to_numeric(df_selection.get('Final_Rank_Cosine'), errors='coerce') == 1)
    df_cos_best = df_selection.loc[mask_cos].copy()
    df_cos_best['Selection_Criterion'] = 'Cosine_similarity'
    df_cos_best['Criterion_Rank'] = 1

    # DWT sheet
    mask_dwt = df_selection['Best_DWT_Selected'].astype(bool) if 'Best_DWT_Selected' in df_selection.columns else (pd.to_numeric(df_selection.get('Final_Rank_DWT'), errors='coerce') == 1)
    df_dwt_best = df_selection.loc[mask_dwt].copy()
    df_dwt_best['Selection_Criterion'] = 'DWT_distance'
    df_dwt_best['Criterion_Rank'] = 1

    # All sheet
    mask_all = df_selection['Best_All_Selected'].astype(bool) if 'Best_All_Selected' in df_selection.columns else (pd.to_numeric(df_selection.get('Final_Rank_All'), errors='coerce') == 1)
    df_all_best = df_selection.loc[mask_all].copy()
    df_all_best['Selection_Criterion'] = 'Combined_All'
    df_all_best['Criterion_Rank'] = 1

    best_xlsx = output_dir / 'best_metric.xlsx'
    with pd.ExcelWriter(best_xlsx, engine='openpyxl') as writer:
        df_final.to_excel(writer, sheet_name='FINAL', index=False)
        df_sp_best.to_excel(writer, sheet_name='spearman', index=False)
        df_eucl_best.to_excel(writer, sheet_name='euclidean', index=False)
        df_cos_best.to_excel(writer, sheet_name='cosine', index=False)
        df_dwt_best.to_excel(writer, sheet_name='dwt', index=False)
        df_all_best.to_excel(writer, sheet_name='all', index=False)
        df_legenda.to_excel(writer, sheet_name='Legenda', index=False)
    saved.append(best_xlsx)

    # 2. top3_metric.xlsx: fogli spearman, euclidean, cosine, dwt, all, Legenda
    rank_sp = pd.to_numeric(df_selection.get('Final_Rank_Spearman'), errors='coerce')
    df_sp_top3 = df_selection.loc[rank_sp <= 3].copy() if rank_sp is not None else df_selection.copy()
    df_sp_top3['Selection_Criterion'] = 'Spearman'
    if 'Final_Rank_Spearman' in df_sp_top3.columns:
        df_sp_top3['Criterion_Rank'] = pd.to_numeric(df_sp_top3['Final_Rank_Spearman'], errors='coerce')
    sort_sp = [c for c in ['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'] if c in df_sp_top3.columns]
    if sort_sp:
        df_sp_top3 = df_sp_top3.sort_values(sort_sp)

    rank_eucl = pd.to_numeric(df_selection.get('Final_Rank_Euclidean'), errors='coerce')
    df_eucl_top3 = df_selection.loc[rank_eucl <= 3].copy() if rank_eucl is not None else df_selection.copy()
    df_eucl_top3['Selection_Criterion'] = 'Euclidean_distance'
    if 'Final_Rank_Euclidean' in df_eucl_top3.columns:
        df_eucl_top3['Criterion_Rank'] = pd.to_numeric(df_eucl_top3['Final_Rank_Euclidean'], errors='coerce')
    sort_eucl = [c for c in ['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'] if c in df_eucl_top3.columns]
    if sort_eucl:
        df_eucl_top3 = df_eucl_top3.sort_values(sort_eucl)

    rank_cos = pd.to_numeric(df_selection.get('Final_Rank_Cosine'), errors='coerce')
    df_cos_top3 = df_selection.loc[rank_cos <= 3].copy() if rank_cos is not None else df_selection.copy()
    df_cos_top3['Selection_Criterion'] = 'Cosine_similarity'
    if 'Final_Rank_Cosine' in df_cos_top3.columns:
        df_cos_top3['Criterion_Rank'] = pd.to_numeric(df_cos_top3['Final_Rank_Cosine'], errors='coerce')
    sort_cos = [c for c in ['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'] if c in df_cos_top3.columns]
    if sort_cos:
        df_cos_top3 = df_cos_top3.sort_values(sort_cos)

    rank_dwt = pd.to_numeric(df_selection.get('Final_Rank_DWT'), errors='coerce')
    df_dwt_top3 = df_selection.loc[rank_dwt <= 3].copy() if rank_dwt is not None else df_selection.copy()
    df_dwt_top3['Selection_Criterion'] = 'DWT_distance'
    if 'Final_Rank_DWT' in df_dwt_top3.columns:
        df_dwt_top3['Criterion_Rank'] = pd.to_numeric(df_dwt_top3['Final_Rank_DWT'], errors='coerce')
    sort_dwt = [c for c in ['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'] if c in df_dwt_top3.columns]
    if sort_dwt:
        df_dwt_top3 = df_dwt_top3.sort_values(sort_dwt)

    rank_all = pd.to_numeric(df_selection.get('Final_Rank_All'), errors='coerce')
    df_all_top3 = df_selection.loc[rank_all <= 3].copy() if rank_all is not None else df_selection.copy()
    df_all_top3['Selection_Criterion'] = 'Combined_All'
    if 'Final_Rank_All' in df_all_top3.columns:
        df_all_top3['Criterion_Rank'] = pd.to_numeric(df_all_top3['Final_Rank_All'], errors='coerce')
    sort_all = [c for c in ['Subject', 'Target', 'Criterion_Rank', 'EEG_Metric'] if c in df_all_top3.columns]
    if sort_all:
        df_all_top3 = df_all_top3.sort_values(sort_all)

    top3_xlsx = output_dir / 'top3_metric.xlsx'
    with pd.ExcelWriter(top3_xlsx, engine='openpyxl') as writer:
        df_sp_top3.to_excel(writer, sheet_name='spearman', index=False)
        df_eucl_top3.to_excel(writer, sheet_name='euclidean', index=False)
        df_cos_top3.to_excel(writer, sheet_name='cosine', index=False)
        df_dwt_top3.to_excel(writer, sheet_name='dwt', index=False)
        df_all_top3.to_excel(writer, sheet_name='all', index=False)
        df_legenda.to_excel(writer, sheet_name='Legenda', index=False)
    return saved


def _fisher_z_mean(rhos):
    """
    Calcola la media di un insieme di coefficienti di correlazione mediante la trasformata z di Fisher.

    Formula:
        z = arctanh(r)
        z_mean = mean(z)
        r_mean = tanh(z_mean)

    Parameters:
        rhos (list[float] | pd.Series | np.ndarray): Insieme di coefficienti di correlazione r.

    Returns:
        float: Coefficiente medio rho aggregato, o NaN se dati vuoti.
    """
    vals = pd.to_numeric(pd.Series(rhos), errors='coerce').dropna().astype(float)
    if len(vals) == 0:
        return np.nan
    vals = np.clip(vals, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(vals))))


def _build_global_subject_aggregate_dataframe(df_selection, subject_group='Subject'):
    """
    Aggrega i risultati di coerenza dei singoli soggetti in una valutazione globale di gruppo su tutti i soggetti.

    Procedura di aggregazione:
      1. Calcola per ciascuna coppia (Target x EEG_Metric) la media Fisher-z dei coefficienti Spearman (rho).
      2. Calcola il rank medio tra i soggetti (`Global_Spearman_Mean_Rank`).
      3. Calcola la quota di soggetti con CI 95% che esclude lo zero (`Spearman_Significant_Subject_Rate`).
      4. Calcola le medie globali di Distanza Euclidea e Cosine Similarity.
      5. Assegna i rank globali con ordinamento deterministico e tie-break:
         - Spearman: Spearman > Distanza Euclidea > Cosine Similarity
         - Euclidean: Distanza Euclidea > Spearman > Cosine Similarity
         - Cosine: Cosine Similarity > Spearman > Distanza Euclidea
         - All: Media dei 3 ranghi > Spearman > Distanza Euclidea > Cosine Similarity
      6. Assegna PRIMARY_Global_Rank e PRIMARY_Best_Metric_Selected in base a cst.EVALUATION_MODE.

    Parameters:
        df_selection (pd.DataFrame): DataFrame compatto di selezione contenente i dati di tutti i soggetti.
        subject_group (str): Nome della colonna di raggruppamento soggetto.

    Returns:
        pd.DataFrame: Tabella globale consolidata ordinata per Target e PRIMARY_Global_Rank.
    """
    if df_selection is None or df_selection.empty:
        return df_selection

    df = df_selection.copy()
    required = {'Subject', 'Target', 'EEG_Metric', 'Spearman_rho'}
    if not required.issubset(set(df.columns)):
        missing = sorted(required - set(df.columns))
        print(f"[WARNING] Aggregazione globale saltata. Colonne mancanti: {missing}")
        return pd.DataFrame()

    numeric_cols = [
        'Spearman_rho', 'Spearman_primary_score',
        'Euclidean_distance', 'Cosine_similarity', 'DWT_distance',
        'Final_Rank_Spearman', 'Rank_Spearman', 'Rank_Euclidean', 'Rank_Cosine', 'Rank_DWT'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'Spearman_primary_score' not in df.columns:
        df['Spearman_primary_score'] = df['Spearman_rho']

    if 'Spearman_significant_CI' in df.columns:
        df['Spearman_significant'] = df['Spearman_significant_CI'].astype(bool)
    elif 'Spearman_Significant_CI' in df.columns:
        df['Spearman_significant'] = df['Spearman_Significant_CI'].astype(bool)
    else:
        df['Spearman_significant'] = np.nan

    rank_col_name = 'Final_Rank_Spearman' if 'Final_Rank_Spearman' in df.columns else ('Rank_Spearman' if 'Rank_Spearman' in df.columns else None)

    subject_group = ['Subject', 'Target', 'EEG_Metric']
    agg_spec = {
        'Subject_Spearman_rho': ('Spearman_rho', 'median'),
        'Subject_Spearman_Significant': ('Spearman_significant', 'max'),
        'Subject_Euclidean_distance': ('Euclidean_distance', 'median') if 'Euclidean_distance' in df.columns else ('Spearman_rho', lambda x: np.nan),
        'Subject_Cosine_similarity': ('Cosine_similarity', 'median') if 'Cosine_similarity' in df.columns else ('Spearman_rho', lambda x: np.nan),
        'Subject_DWT_distance': ('DWT_distance', 'median') if 'DWT_distance' in df.columns else ('Spearman_rho', lambda x: np.nan),
    }
    if rank_col_name:
        agg_spec['Subject_Rank_Spearman'] = (rank_col_name, 'mean')

    subj = df.groupby(subject_group, dropna=False).agg(**agg_spec).reset_index()

    rows = []
    for (target, eeg_metric), g in subj.groupby(['Target', 'EEG_Metric'], dropna=False):
        global_rho = _fisher_z_mean(g['Subject_Spearman_rho'])
        mean_rank = float(pd.to_numeric(g['Subject_Rank_Spearman'], errors='coerce').mean()) if 'Subject_Rank_Spearman' in g.columns else np.nan
        row = {
            'Target': target,
            'EEG_Metric': eeg_metric,
            'Global_Spearman_Mean_Rank': mean_rank,
            'Global_Spearman_rho_FisherZ': global_rho,
            'Global_Spearman_for_rank': global_rho if np.isfinite(global_rho) else np.nan,
            'Global_Euclidean_distance': float(pd.to_numeric(g['Subject_Euclidean_distance'], errors='coerce').mean()),
            'Global_Cosine_similarity': float(pd.to_numeric(g['Subject_Cosine_similarity'], errors='coerce').mean()),
            'Global_DWT_distance': float(pd.to_numeric(g['Subject_DWT_distance'], errors='coerce').mean()),
            'Spearman_Significant_Subject_Rate': float(pd.to_numeric(g['Subject_Spearman_Significant'], errors='coerce').mean()),
        }
        rows.append(row)

    glob = pd.DataFrame(rows)
    if glob.empty:
        return glob

    # 1. Spearman global rank: Spearman > Euclidean > DWT > Cosine
    glob['Rank_Global_Spearman'] = glob.groupby('Target')['Global_Spearman_for_rank'].rank(
        ascending=False, method='min', na_option='bottom'
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_Spearman', 'Global_Spearman_for_rank', 'Spearman_Significant_Subject_Rate', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Cosine_similarity'],
        [True, False, False, True, True, False],
        'Final_Global_Rank_Spearman',
    )

    # 2. Euclidean global rank: Euclidean > DWT > Spearman > Cosine
    glob['Rank_Global_Euclidean'] = glob.groupby('Target')['Global_Euclidean_distance'].rank(
        ascending=True, method='min', na_option='bottom'
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_Euclidean', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Spearman_for_rank', 'Global_Cosine_similarity'],
        [True, True, True, False, False],
        'Final_Global_Rank_Euclidean',
    )

    # 3. Cosine global rank: Cosine > Spearman > Euclidean > DWT
    glob['Rank_Global_Cosine'] = glob.groupby('Target')['Global_Cosine_similarity'].rank(
        ascending=False, method='min', na_option='bottom'
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_Cosine', 'Global_Cosine_similarity', 'Global_Spearman_for_rank', 'Global_Euclidean_distance', 'Global_DWT_distance'],
        [True, False, False, True, True],
        'Final_Global_Rank_Cosine',
    )

    # 4. DWT global rank: DWT > Euclidean > Spearman > Cosine
    glob['Rank_Global_DWT'] = glob.groupby('Target')['Global_DWT_distance'].rank(
        ascending=True, method='min', na_option='bottom'
    )
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_DWT', 'Global_DWT_distance', 'Global_Euclidean_distance', 'Global_Spearman_for_rank', 'Global_Cosine_similarity'],
        [True, True, True, False, False],
        'Final_Global_Rank_DWT',
    )

    # 5. Coppie di metriche globali con tie-break sulla metrica rimanente
    # Spearman + Cosine
    if 'Rank_Global_Spearman' in glob.columns and 'Rank_Global_Cosine' in glob.columns:
        glob['Rank_Global_Spearman_Cosine_Mean'] = glob[['Rank_Global_Spearman', 'Rank_Global_Cosine']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Spearman_Cosine_Mean', 'Rank_Global_Euclidean', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Spearman_for_rank', 'Global_Cosine_similarity'],
            [True, True, True, True, False, False],
            'Final_Global_Rank_Spearman_Cosine',
        )

    # Spearman + Euclidean
    if 'Rank_Global_Spearman' in glob.columns and 'Rank_Global_Euclidean' in glob.columns:
        glob['Rank_Global_Spearman_Euclidean_Mean'] = glob[['Rank_Global_Spearman', 'Rank_Global_Euclidean']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Spearman_Euclidean_Mean', 'Rank_Global_DWT', 'Global_DWT_distance', 'Rank_Global_Cosine', 'Global_Cosine_similarity', 'Global_Spearman_for_rank', 'Global_Euclidean_distance'],
            [True, True, True, True, False, False, True],
            'Final_Global_Rank_Spearman_Euclidean',
        )

    # Euclidean + Cosine
    if 'Rank_Global_Euclidean' in glob.columns and 'Rank_Global_Cosine' in glob.columns:
        glob['Rank_Global_Euclidean_Cosine_Mean'] = glob[['Rank_Global_Euclidean', 'Rank_Global_Cosine']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Euclidean_Cosine_Mean', 'Rank_Global_DWT', 'Global_DWT_distance', 'Rank_Global_Spearman', 'Global_Spearman_for_rank', 'Global_Euclidean_distance', 'Global_Cosine_similarity'],
            [True, True, True, True, False, True, False],
            'Final_Global_Rank_Euclidean_Cosine',
        )

    # Euclidean + DWT
    if 'Rank_Global_Euclidean' in glob.columns and 'Rank_Global_DWT' in glob.columns:
        glob['Rank_Global_Euclidean_DWT_Mean'] = glob[['Rank_Global_Euclidean', 'Rank_Global_DWT']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Euclidean_DWT_Mean', 'Rank_Global_Spearman', 'Global_Spearman_for_rank', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Cosine_similarity'],
            [True, True, False, True, True, False],
            'Final_Global_Rank_Euclidean_DWT',
        )

    # Spearman + DWT
    if 'Rank_Global_Spearman' in glob.columns and 'Rank_Global_DWT' in glob.columns:
        glob['Rank_Global_Spearman_DWT_Mean'] = glob[['Rank_Global_Spearman', 'Rank_Global_DWT']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Spearman_DWT_Mean', 'Rank_Global_Euclidean', 'Global_Euclidean_distance', 'Global_Spearman_for_rank', 'Global_DWT_distance', 'Global_Cosine_similarity'],
            [True, True, True, False, True, False],
            'Final_Global_Rank_Spearman_DWT',
        )

    # Cosine + DWT
    if 'Rank_Global_Cosine' in glob.columns and 'Rank_Global_DWT' in glob.columns:
        glob['Rank_Global_Cosine_DWT_Mean'] = glob[['Rank_Global_Cosine', 'Rank_Global_DWT']].mean(axis=1)
        glob = _assign_final_rank(
            glob,
            ['Target'],
            ['Rank_Global_Cosine_DWT_Mean', 'Rank_Global_Euclidean', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Spearman_for_rank', 'Global_Cosine_similarity'],
            [True, True, True, True, False, False],
            'Final_Global_Rank_Cosine_DWT',
        )

    # 6. Tutte le metriche ("all")
    all_rank_cols = [c for c in ['Rank_Global_Spearman', 'Rank_Global_Euclidean', 'Rank_Global_Cosine', 'Rank_Global_DWT'] if c in glob.columns]
    glob['Rank_Global_All_Mean'] = glob[all_rank_cols].mean(axis=1)
    glob = _assign_final_rank(
        glob,
        ['Target'],
        ['Rank_Global_All_Mean', 'Global_Euclidean_distance', 'Global_DWT_distance', 'Global_Spearman_for_rank', 'Global_Cosine_similarity'],
        [True, True, True, False, False],
        'Final_Global_Rank_All',
    )

    selected_metrics, eval_mode_str = _parse_evaluation_mode(getattr(cst, 'EVALUATION_MODE', 'spearman'))
    sel_set = set(selected_metrics)

    if len(selected_metrics) == 1:
        metric = selected_metrics[0]
        if metric == 'euclidean' and 'Final_Global_Rank_Euclidean' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Euclidean']
        elif metric == 'cosine' and 'Final_Global_Rank_Cosine' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Cosine']
        elif metric == 'dwt' and 'Final_Global_Rank_DWT' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_DWT']
        else:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman']
    elif len(selected_metrics) == 2:
        if sel_set == {'euclidean', 'dwt'} and 'Final_Global_Rank_Euclidean_DWT' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Euclidean_DWT']
        elif sel_set == {'spearman', 'cosine'} and 'Final_Global_Rank_Spearman_Cosine' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman_Cosine']
        elif sel_set == {'spearman', 'euclidean'} and 'Final_Global_Rank_Spearman_Euclidean' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman_Euclidean']
        elif sel_set == {'euclidean', 'cosine'} and 'Final_Global_Rank_Euclidean_Cosine' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Euclidean_Cosine']
        elif sel_set == {'spearman', 'dwt'} and 'Final_Global_Rank_Spearman_DWT' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman_DWT']
        elif sel_set == {'cosine', 'dwt'} and 'Final_Global_Rank_Cosine_DWT' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Cosine_DWT']
        else:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman']
    else:
        if 'Final_Global_Rank_All' in glob.columns:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_All']
        else:
            glob['PRIMARY_Global_Rank'] = glob['Final_Global_Rank_Spearman']

    glob['PRIMARY_Best_Metric_Selected'] = glob['PRIMARY_Global_Rank'] == 1
    glob['Spearman_Best_Metric_Selected'] = glob['Final_Global_Rank_Spearman'] == 1
    glob['Euclidean_Best_Metric_Selected'] = glob['Final_Global_Rank_Euclidean'] == 1
    glob['Cosine_Best_Metric_Selected'] = glob['Final_Global_Rank_Cosine'] == 1
    if 'Final_Global_Rank_DWT' in glob.columns:
        glob['DWT_Best_Metric_Selected'] = glob['Final_Global_Rank_DWT'] == 1
    glob['All_Best_Metric_Selected'] = glob['Final_Global_Rank_All'] == 1

    rename_sections = {
        'Final_Global_Rank_Spearman': 'Spearman_Global_Rank',
        'Final_Global_Rank_Euclidean': 'Euclidean_Global_Rank',
        'Final_Global_Rank_Cosine': 'Cosine_Global_Rank',
        'Final_Global_Rank_DWT': 'DWT_Global_Rank',
        'Final_Global_Rank_Spearman_Cosine': 'Spearman_Cosine_Global_Rank',
        'Final_Global_Rank_Spearman_Euclidean': 'Spearman_Euclidean_Global_Rank',
        'Final_Global_Rank_Euclidean_Cosine': 'Euclidean_Cosine_Global_Rank',
        'Final_Global_Rank_Euclidean_DWT': 'Euclidean_DWT_Global_Rank',
        'Final_Global_Rank_Spearman_DWT': 'Spearman_DWT_Global_Rank',
        'Final_Global_Rank_Cosine_DWT': 'Cosine_DWT_Global_Rank',
        'Final_Global_Rank_All': 'All_Global_Rank',
        'Global_Spearman_Mean_Rank': 'SECONDARY_Global_Spearman_Mean_Rank',
        'Global_Spearman_rho_FisherZ': 'PRIMARY_Global_Spearman_rho_FisherZ',
        'Spearman_Significant_Subject_Rate': 'SECONDARY_Spearman_Significant_Subject_Rate',
        'Global_Euclidean_distance': 'SECONDARY_Global_Euclidean_distance',
        'Global_Cosine_similarity': 'SECONDARY_Global_Cosine_similarity',
        'Global_DWT_distance': 'SECONDARY_Global_DWT_distance',
    }
    glob = glob.rename(columns=rename_sections)

    glob['Is_Negative_Correlation'] = glob['PRIMARY_Global_Spearman_rho_FisherZ'].apply(lambda r: True if pd.notna(r) and r < 0 else False)

    final_cols = [
        'Target', 'EEG_Metric',
        'PRIMARY_Best_Metric_Selected',
        'PRIMARY_Global_Rank',
        'Spearman_Best_Metric_Selected',
        'Euclidean_Best_Metric_Selected',
        'Cosine_Best_Metric_Selected',
        'DWT_Best_Metric_Selected',
        'All_Best_Metric_Selected',
        'Spearman_Global_Rank',
        'Euclidean_Global_Rank',
        'Cosine_Global_Rank',
        'DWT_Global_Rank',
        'Spearman_Cosine_Global_Rank',
        'Spearman_Euclidean_Global_Rank',
        'Euclidean_Cosine_Global_Rank',
        'Euclidean_DWT_Global_Rank',
        'Spearman_DWT_Global_Rank',
        'Cosine_DWT_Global_Rank',
        'All_Global_Rank',
        'Is_Negative_Correlation',
        'PRIMARY_Global_Spearman_rho_FisherZ',
        'SECONDARY_Global_Spearman_Mean_Rank',
        'SECONDARY_Spearman_Significant_Subject_Rate',
        'SECONDARY_Global_Euclidean_distance',
        'SECONDARY_Global_Cosine_similarity',
        'SECONDARY_Global_DWT_distance',
    ]
    final_cols = [c for c in final_cols if c in glob.columns]
    glob = glob[final_cols].sort_values(['Target', 'PRIMARY_Global_Rank'])
    return glob


def _merge_norm_dataframes(frames):
    """
    Merge sicuro dei file *_norm.
    Evita il merge su tutte le colonne comuni, che può eliminare righe se due file
    condividono colonne numeriche non identiche. Usa invece chiavi temporali/epoch.
    """
    frames = [df.copy() for df in frames if df is not None and not df.empty]
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]

    key_candidates = [
        ["epoch_idx", "start_timestamp_rel"],
        ["epoch_idx"],
        ["start_timestamp_rel"],
        ["start_timestamp"],
    ]
    keys = None
    for cand in key_candidates:
        if all(all(k in df.columns for k in cand) for df in frames):
            keys = cand
            break

    if keys is None:
        # Fallback: concat per posizione, rimuovendo colonne duplicate.
        out = pd.concat([df.reset_index(drop=True) for df in frames], axis=1)
        return out.loc[:, ~out.columns.duplicated()]

    out = frames[0]
    for i, df in enumerate(frames[1:], start=2):
        # Tieni tutte le colonne nuove + le chiavi; evita duplicati non necessari.
        cols_to_use = keys + [c for c in df.columns if c not in out.columns]
        out = pd.merge(out, df[cols_to_use], on=keys, how="inner", validate="one_to_one")
    return out


def calculate_coherence_metrics(series1, series2, alpha=0.05):
    """
    Valuta la coerenza tra due serie (Opzione 2).

    1. Applica smoothing configurato in CONSTANTS tramite StdMetrics._smooth_data (se cst.SMOOTH_DATA è abilitato).
    2. Prepara la coppia stazionaria tramite _prepare_stationary_pair (ADF test / detrend lineare / differenze prime).
    3. Valuta l'autocorrelazione (Ljung-Box) su entrambe le serie stazionarie.
    4. Calcola il coefficiente di Spearman (rho) sulle serie smoothate come metrica principale.
    5. Calcola il coefficiente di Spearman (rho) sulle serie stazionarie (x_stat, y_stat) per diagnostica.
    6. Calcola l'intervallo di confidenza al (1-alpha)% per Spearman tramite Moving Block Bootstrap sui dati grezzi (x_raw, y_raw) senza smoothing.
    7. Calcola la distanza euclidea normalizzata (RMSE) e la cosine similarity sui dati scalati in [0, 1].
    """
    s1 = pd.Series(series1, dtype=float)
    s2 = pd.Series(series2, dtype=float)

    # if getattr(cst, "SMOOTH_DATA", True):
    #     s1_smooth = StdMetrics._smooth_data(s1)
    #     s2_smooth = StdMetrics._smooth_data(s2)
    #     x_smooth, y_smooth = _clean_numeric_pair(s1_smooth, s2_smooth)
    #     x_raw, y_raw = _clean_numeric_pair(s1, s2)
    # else:
    x_raw, y_raw = _clean_numeric_pair(s1, s2)
    x_smooth = np.asarray(x_raw, dtype=float)
    y_smooth = np.asarray(y_raw, dtype=float)

    x_stat, y_stat, stat_method, stat_diag = _prepare_stationary_pair(x_smooth, y_smooth, alpha=alpha)
    dx, dy = _first_difference_pair(x_smooth, y_smooth)

    lb_stat_raw_x, lb_p_raw_x, lb_lag_raw_x, autocorr_raw_x = _safe_ljungbox(x_stat, alpha=alpha)
    lb_stat_raw_y, lb_p_raw_y, lb_lag_raw_y, autocorr_raw_y = _safe_ljungbox(y_stat, alpha=alpha)
    lb_stat_x, lb_p_x, lb_lag_x, autocorr_x = _safe_ljungbox(dx, alpha=alpha)
    lb_stat_y, lb_p_y, lb_lag_y, autocorr_y = _safe_ljungbox(dy, alpha=alpha)

    eucl_dist = _euclidean_distance_minmax(x_smooth, y_smooth)
    cos_sim = _cosine_similarity_minmax(x_smooth, y_smooth)
    dwt_dist = _dwt_distance_minmax(x_smooth, y_smooth)

    out = {
        "N_used": len(x_raw),
        "N_first_diff_used": len(dx),
        "Transform_Method": stat_method,
        "Spearman_Input": "smoothed_raw",
        "ADF_x_raw": stat_diag.get("ADF_x_raw", np.nan),
        "ADF_y_raw": stat_diag.get("ADF_y_raw", np.nan),
        "ADF_x_after": stat_diag.get("ADF_x_after", np.nan),
        "ADF_y_after": stat_diag.get("ADF_y_after", np.nan),
        "stationary_raw_both": stat_diag.get("stationary_raw_both", False),
        "stationary_after_both": stat_diag.get("stationary_after_both", False),
        "Series_Autocorrelation_x": "Yes" if autocorr_raw_x else "No",
        "Series_Autocorrelation_y": "Yes" if autocorr_raw_y else "No",
        "Series_LjungBox_stat_x": lb_stat_raw_x,
        "Series_LjungBox_pvalue_x": lb_p_raw_x,
        "Series_LjungBox_lag_x": lb_lag_raw_x,
        "Series_LjungBox_stat_y": lb_stat_raw_y,
        "Series_LjungBox_pvalue_y": lb_p_raw_y,
        "Series_LjungBox_lag_y": lb_lag_raw_y,
        "Derivative_Autocorrelation_x": "Yes" if autocorr_x else "No",
        "Derivative_Autocorrelation_y": "Yes" if autocorr_y else "No",
        "Derivative_LjungBox_stat_x": lb_stat_x,
        "Derivative_LjungBox_pvalue_x": lb_p_x,
        "Derivative_LjungBox_lag_x": lb_lag_x,
        "Derivative_LjungBox_stat_y": lb_stat_y,
        "Derivative_LjungBox_pvalue_y": lb_p_y,
        "Derivative_LjungBox_lag_y": lb_lag_y,
        "Euclidean_distance": eucl_dist,
        "Cosine_similarity": cos_sim,
        "DWT_distance": dwt_dist,
    }

    rho_raw = np.nan
    if len(x_smooth) >= 4 and np.nanstd(x_smooth) > 0 and np.nanstd(y_smooth) > 0:
        try:
            r_raw, _ = spearmanr(x_smooth, y_smooth)
            if np.isfinite(r_raw):
                rho_raw = float(r_raw)
        except Exception:
            rho_raw = np.nan

    rho_stat = np.nan
    if len(x_stat) >= 4 and np.nanstd(x_stat) > 0 and np.nanstd(y_stat) > 0:
        try:
            r_stat, _ = spearmanr(x_stat, y_stat)
            if np.isfinite(r_stat):
                rho_stat = float(r_stat)
        except Exception:
            rho_stat = np.nan

    ci_lower, ci_upper, n_boot, bl_len = _spearman_block_bootstrap_ci(x_raw, y_raw, n_bootstrap=2000, alpha=alpha)
    sig_ci = bool(np.isfinite(ci_lower) and np.isfinite(ci_upper) and not (ci_lower <= 0 <= ci_upper))

    out.update({
        "Spearman_rho": rho_raw,
        "Spearman_rho_stationary": rho_stat,
        "Spearman_CI_lower": ci_lower,
        "Spearman_CI_upper": ci_upper,
        "Spearman_Significant_CI": sig_ci,
        "Block_Bootstrap_N": n_boot,
        "Block_Bootstrap_Length": bl_len,
    })
    return out


def run_coherence_evaluation():
    """
    Esegue la valutazione di coerenza (Opzione 2) sull'intera registrazione continua per tutti i soggetti in RESULTS/.

    Procedura:
    1. Scansiona le sottocartelle in RESULTS/ ed individua i file *_norm.csv e le predizioni di rete in FULL_RECORD/INFERENCE.
    2. Allinea e fonde i dati di carica cognitiva (1_cognitive_load), attenzione (2_attention) e stress (3_stress).
    3. Calcola le metriche di coerenza (Spearman su serie stazionaria, CI 95% con Moving Block Bootstrap,
       Distanza Euclidea e Cosine Similarity) per ciascuna coppia EEG-target.
    """
    sys.setrecursionlimit(20000)
    
    print("================================================================================")
    print("      VALUTAZIONE DI COERENZA (SPEARMAN, DISTANZA EUCLIDEA, COSINE SIMILARITY, DWT)")
    print("================================================================================")
    
    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return
        
    recordings = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(RESULTS_DIR / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS]
    
    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return
        
    print(f"Trovate {len(recordings)} registrazioni:")
    for r in sorted(recordings):
        print(f" - {r}")
    print("================================================================================\n")
    
    results = []
    
    def get_col(df, options):
        if df is None:
            return None
        for opt in options:
            if opt in df.columns:
                return opt
        return None

    def get_required_col(df, options, series_label, record_id, task_name, optional=False):
        col = get_col(df, options)
        if col is not None:
            return col
        if optional:
            return None
        available = list(df.columns) if df is not None else []
        raise ValueError(
            f"[VALIDATION ERROR] Serie obbligatoria '{series_label}' non trovata per la registrazione '{record_id}' (Task: '{task_name}'). "
            f"Opzioni cercate: {options}. Colonne disponibili: {available}"
        )

    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        print(f"\n>>> REGISTRAZIONE: {rec}")
        print("-" * 80)
        
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()
        
        if use_full_record:
            print("  Trovata cartella FULL_RECORD. Esecuzione su registrazione intera.")
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir,
                'inference_dir': full_record_dir / "INFERENCE"
            })]
        else:
            print("  Cartella FULL_RECORD non trovata. Salto: validation usa solo FULL_RECORD.")
            continue
                
        for task, task_info in tasks_to_process:
            print(f"  Elaborazione Task: {task.upper()}...")
            task_path = task_info['analysis_res_dir']
            inference_dir = task_info['inference_dir']
            
            # 1. Cognitive load
            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)
            stew_inf_file = inference_dir / f"inference_results_stew_TSception_{task_info['inf_suffix']}.csv"
            
            # 2. Stress
            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)
            msd_inf_file = inference_dir / f"inference_results_msd_TSception_{task_info['inf_suffix']}.csv"
            
            # 3. Attention
            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

            # Check existence of norm files
            if not (cl_file and os.path.exists(cl_file)):
                raise ValueError(f"[VALIDATION ERROR] File cognitive_load_norm non trovato per '{rec}' (Task: '{task}'). Prefix: {task_info['c_load_prefix']}")
            if not (str_file and os.path.exists(str_file)):
                raise ValueError(f"[VALIDATION ERROR] File stress_norm non trovato per '{rec}' (Task: '{task}'). Prefix: {task_info['str_prefix']}")
            if not (att_file and os.path.exists(att_file)):
                raise ValueError(f"[VALIDATION ERROR] File attention_norm non trovato per '{rec}' (Task: '{task}'). Prefix: {task_info['att_prefix']}")

            df_cl_load = pd.read_csv(cl_file)
            df_att_load = pd.read_csv(att_file)
            df_str_load = pd.read_csv(str_file)
            df_norm_merged = _merge_norm_dataframes([df_cl_load, df_att_load, df_str_load])

            # =========================================================================
            # ----- COGNITIVE LOAD: tsc.stew VS theta.avg, theta.af, theta.all, tli.avg, tli.af_pz -----
            # =========================================================================
            if not stew_inf_file.exists():
                raise ValueError(f"[VALIDATION ERROR] File di inferenza STEW ('tsc.stew') non trovato per '{rec}' (Task: '{task}'). Path: {stew_inf_file}")
            
            df_stew = pd.read_csv(stew_inf_file)
            df_aligned_stew = _align_metrics(df_cl_load, df_stew)
            stew_pred_col = get_col(df_aligned_stew, ['PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED', 'PREDICTION'])
            if not stew_pred_col:
                raise ValueError(f"[VALIDATION ERROR] Colonna di predizione STEW non trovata in {stew_inf_file} per '{rec}'.")

            stew_pred = df_aligned_stew[stew_pred_col]

            cl_features = [
                ('band.theta.avg', ['band.theta.avg']),
                ('band.theta.af', ['band.theta.avg_af', 'band.theta.af']),
                ('band.theta.all', ['band.theta.avg_all', 'band.theta.all']),
                ('ratio.tli.avg', ['ratio.tli.avg']),
                ('ratio.tli.af_pz', ['ratio.tli.af_pz']),
            ]

            for feat_name, options in cl_features:
                col_name = get_required_col(df_aligned_stew, options, feat_name, rec, task)
                coh = calculate_coherence_metrics(df_aligned_stew[col_name], stew_pred)
                results.append({
                    'Subject': rec, 'Task': task,
                    'band/ratio': col_name, 'pm/tsc': 'tsc.stew',
                    **coh
                })

            # =========================================================================
            # ----- STRESS: pm.stress.scaled & tsc.msd VS betaH.avg, betaH.avg_all, bar.avg, bar.avg_all -----
            # =========================================================================
            pm_stress_scaled_col = get_required_col(
                df_norm_merged,
                ['pm.stress.scaled', 'PM.Stress.Scaled'],
                'pm.stress.scaled', rec, task
            )

            if not msd_inf_file.exists():
                raise ValueError(f"[VALIDATION ERROR] File di inferenza MSD ('tsc.msd') non trovato per '{rec}' (Task: '{task}'). Path: {msd_inf_file}")

            df_msd = pd.read_csv(msd_inf_file)
            df_aligned_msd = _align_metrics(df_norm_merged, df_msd)
            msd_pred_col = get_col(df_aligned_msd, ['PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED', 'PREDICTION'])
            if not msd_pred_col:
                raise ValueError(f"[VALIDATION ERROR] Colonna di predizione MSD non trovata in {msd_inf_file} per '{rec}'.")

            stress_targets = [
                (pm_stress_scaled_col, df_norm_merged),
                ('tsc.msd', df_aligned_msd)
            ]

            stress_features = [
                ('band.betaH.avg', ['band.betaH.avg']),
                ('band.betaH.avg_all', ['band.betaH.avg_all', 'band.betaH.all']),
                ('ratio.bar.avg', ['ratio.bar.avg']),
                ('ratio.bar.avg_all', ['ratio.bar.avg_all', 'ratio.bar.all']),
            ]

            for target_name, df_target_data in stress_targets:
                target_series = df_target_data[msd_pred_col] if target_name == 'tsc.msd' else df_target_data[target_name]
                for feat_name, options in stress_features:
                    col_name = get_required_col(df_target_data, options, feat_name, rec, task)
                    coh = calculate_coherence_metrics(df_target_data[col_name], target_series)
                    results.append({
                        'Subject': rec, 'Task': task,
                        'band/ratio': col_name, 'pm/tsc': target_name,
                        **coh
                    })

            # =========================================================================
            # ----- ATTENTION & ENGAGEMENT: pm.attention.scaled & pm.engagement.scaled VS betaH.avg, betaH.avg_all, betaL.avg, betaL.avg_all, beta.avg, beta.avg_all, ei.avg, ei.avg_all, btr.avg, btr.avg_all -----
            # =========================================================================
            pm_att_scaled_col = get_required_col(
                df_norm_merged,
                ['pm.attention.scaled', 'PM.Attention.Scaled'],
                'pm.attention.scaled', rec, task
            )

            pm_eng_scaled_col = get_required_col(
                df_norm_merged,
                ['pm.engagement.scaled', 'PM.Engagement.Scaled'],
                'pm.engagement.scaled', rec, task
            )

            att_eng_targets = [pm_att_scaled_col, pm_eng_scaled_col]

            att_eng_features = [
                ('band.betaH.avg', ['band.betaH.avg'], False),
                ('band.betaH.avg_all', ['band.betaH.avg_all', 'band.betaH.all'], False),
                ('band.betaL.avg', ['band.betaL.avg'], False),
                ('band.betaL.avg_all', ['band.betaL.avg_all', 'band.betaL.all'], False),
                ('band.beta.avg', ['band.beta.avg'], True), # Optional if available
                ('band.beta.avg_all', ['band.beta.avg_all', 'band.beta.all'], True), # Optional if available
                ('ratio.ei.avg', ['ratio.ei.avg'], False),
                ('ratio.ei.avg_all', ['ratio.ei.avg_all', 'ratio.ei.all'], False),
                ('ratio.btr.avg', ['ratio.btr.avg'], False),
                ('ratio.btr.avg_all', ['ratio.btr.avg_all', 'ratio.btr.all'], False),
            ]

            for target_col in att_eng_targets:
                target_series = df_norm_merged[target_col]
                for feat_name, options, is_optional in att_eng_features:
                    col_name = get_required_col(df_norm_merged, options, feat_name, rec, task, optional=is_optional)
                    if col_name is None and is_optional:
                        continue
                    coh = calculate_coherence_metrics(df_norm_merged[col_name], target_series)
                    results.append({
                        'Subject': rec, 'Task': task,
                        'band/ratio': col_name, 'pm/tsc': target_col,
                        **coh
                    })

    if results:
        df_res = pd.DataFrame(results)

        # Ranking locale per selezionare la metrica migliore per Subject/Target.
        df_res = _add_ranking_columns(df_res)

        # CSV esteso di audit/debug
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        debug_csv = VALIDATION_DIR / 'coherence_evaluation_results_debug_full.csv'
        df_res.to_csv(debug_csv, index=False)

        df_selection = _build_selection_ready_dataframe(df_res)

        # File per singola registrazione: debug_full.csv, best_metric.xlsx e top3_metric.xlsx in RESULTS/{REC}.
        per_recording_outputs = []
        for rec_name, df_rec_res in df_res.groupby('Subject', dropna=False):
            rec_dir = RESULTS_DIR / str(rec_name)
            rec_dir.mkdir(parents=True, exist_ok=True)

            rec_debug_csv = rec_dir / 'coherence_evaluation_results_debug_full.csv'
            df_rec_res.to_csv(rec_debug_csv, index=False)
            per_recording_outputs.append(rec_debug_csv)

            df_rec_selection = df_selection[df_selection['Subject'].astype(str) == str(rec_name)].copy()
            per_recording_outputs.extend(_save_local_selection_outputs(df_rec_selection, rec_dir))

        # File riepilogativo globale best_by_subject.xlsx con un foglio per ciascun soggetto + Legenda
        best_by_subject_xlsx = VALIDATION_DIR / 'best_by_subject.xlsx'
        df_legenda_local = _build_legenda_dataframe()
        with pd.ExcelWriter(best_by_subject_xlsx, engine='openpyxl') as writer:
            for rec_name, df_sub in df_selection.groupby('Subject', dropna=False):
                if 'Best_Selected' in df_sub.columns:
                    df_sub_best = df_sub[df_sub['Best_Selected'].astype(bool)].copy()
                elif 'Final_Rank' in df_sub.columns:
                    df_sub_best = df_sub[pd.to_numeric(df_sub['Final_Rank'], errors='coerce') == 1].copy()
                else:
                    df_sub_best = df_sub.copy()
                sheet_name = re.sub(r'[\\/*?:\[\]]', '_', str(rec_name))[:31]
                df_sub_best.to_excel(writer, sheet_name=sheet_name, index=False)
            df_legenda_local.to_excel(writer, sheet_name='Legenda', index=False)

        print(f"\n[OK] Riepilogo biomarcatori vincenti per soggetto salvato in: {best_by_subject_xlsx}")
        print(f"[OK] File esteso di audit salvato in: {debug_csv}")
        if per_recording_outputs:
            print("[OK] Output per registrazione salvati nelle rispettive cartelle RESULTS/{REC}:")
            print("     - coherence_evaluation_results_debug_full.csv")
            print("     - best_metric.xlsx (fogli: FINAL, spearman, euclidean, cosine, dwt, all, Legenda)")
            print("     - top3_metric.xlsx (fogli: spearman, euclidean, cosine, dwt, all, Legenda)")

        # Segnalazione correlazioni negative tra i biomarcatori vincenti locali
        if 'Best_Selected' in df_selection.columns:
            df_all_bests = df_selection[df_selection['Best_Selected'].astype(bool)].copy()
        else:
            df_all_bests = df_selection.copy()

        if 'Is_Negative_Correlation' in df_all_bests.columns:
            neg_bests = df_all_bests[df_all_bests['Is_Negative_Correlation'] == True]
            if not neg_bests.empty:
                print("\n" + "!" * 80)
                print("  [SEGNALAZIONE CORRELAZIONI NEGATIVE SUI BIOMARCATORI VINCENTI PER SOGGETTO]")
                print("!" * 80)
                for _, r in neg_bests[['Subject', 'Target', 'EEG_Metric', 'Spearman_rho']].iterrows():
                    print(f"  - Soggetto: {r['Subject']:<22} Target: {r['Target']:<22} Biomarcatore: {r['EEG_Metric']:<20} Spearman rho: {r['Spearman_rho']:+.4f} (Relazione Inversa)")
                print("!" * 80)
    else:
        print("\n[WARNING] Nessun risultato generato.")


# AGGREGAZIONE GLOBALE DELLE METRICHE (opzione 3)
# =============================================================================
def run_global_metric_ranking():
    """
    Esegue l'aggregazione globale (Opzione 3) caricando i risultati completi di coerenza.

    Procedura:
    1. Ricostruisce il DataFrame compatto di selezione dai risultati completi.
    2. Aggrega i coefficienti di correlazione mediante trasformata z di Fisher e calcola il tasso di significatività CI 95%.
    3. Assegna i rank globali deterministici per ciascuna metrica (Spearman, Distanza Euclidea, Cosine Similarity, All)
       secondo l'EVALUATION_MODE configurato.
    4. Esporta i file Excel global_ranking.xlsx e GLOBAL_BEST.xlsx.
    """
    print("================================================================================")
    print("      AGGREGAZIONE GLOBALE METRICHE EEG SU TUTTI I SOGGETTI")
    print("================================================================================")

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    debug_csv = VALIDATION_DIR / 'coherence_evaluation_results_debug_full.csv'
    if not debug_csv.exists():
        debug_csv = RESULTS_DIR / 'coherence_evaluation_results_debug_full.csv'

    df_selection = None
    if debug_csv.exists():
        try:
            df_debug = pd.read_csv(debug_csv)
            df_selection = _build_selection_ready_dataframe(df_debug)
        except Exception as e:
            print(f"[WARN] Impossibile ricostruire df_selection da debug_full: {e}")

    if df_selection is None or df_selection.empty:
        best_subj_xlsx = VALIDATION_DIR / 'best_by_subject.xlsx'
        if best_subj_xlsx.exists():
            try:
                xl = pd.ExcelFile(best_subj_xlsx)
                sheets = [s for s in xl.sheet_names if s.lower() != 'legenda']
                dfs = [xl.parse(s) for s in sheets]
                if dfs:
                    df_selection = pd.concat(dfs, ignore_index=True)
            except Exception:
                pass

    if df_selection is None or df_selection.empty:
        print("[ERRORE] Dati di coerenza non trovati. Esegui prima l'opzione 2 per generare i risultati.")
        return

    df_global = _build_global_subject_aggregate_dataframe(df_selection)
    if df_global is None or df_global.empty:
        print("[WARNING] Aggregazione globale non generata. Controlla i dati di input.")
        return

    df_legenda_global = _build_global_legenda_dataframe()
    _, eval_mode = _parse_evaluation_mode(getattr(cst, 'EVALUATION_MODE', 'spearman'))

    # 1. global_ranking.xlsx: un foglio per ciascun Target + foglio Legenda
    global_ranking_xlsx = VALIDATION_DIR / 'global_ranking.xlsx'
    with pd.ExcelWriter(global_ranking_xlsx, engine='openpyxl') as writer:
        for target_name, df_target in df_global.groupby('Target', dropna=False):
            sheet_name = re.sub(r'[\\/*?:\[\]]', '_', str(target_name))[:31]
            df_target.to_excel(writer, sheet_name=sheet_name, index=False)
        df_legenda_global.to_excel(writer, sheet_name='Legenda', index=False)

    # 2. GLOBAL_BEST.xlsx: fogli FINAL, spearman, euclidean, cosine, dwt, all, Legenda
    global_best_xlsx = VALIDATION_DIR / 'GLOBAL_BEST.xlsx'
    if 'PRIMARY_Best_Metric_Selected' in df_global.columns:
        df_final_global = df_global[df_global['PRIMARY_Best_Metric_Selected'].astype(bool)].copy()
    else:
        df_final_global = df_global.copy()
    df_final_global['Selection_Criterion'] = f'EVALUATION_MODE_{eval_mode}'
    df_final_global['Criterion_Rank'] = 1

    mask_sp = df_global['Spearman_Best_Metric_Selected'].astype(bool) if 'Spearman_Best_Metric_Selected' in df_global.columns else (df_global.get('Spearman_Global_Rank') == 1)
    df_sp_global = df_global.loc[mask_sp].copy()
    df_sp_global['Selection_Criterion'] = 'Spearman'
    df_sp_global['Criterion_Rank'] = 1

    mask_eucl = df_global['Euclidean_Best_Metric_Selected'].astype(bool) if 'Euclidean_Best_Metric_Selected' in df_global.columns else (df_global.get('Euclidean_Global_Rank') == 1)
    df_eucl_global = df_global.loc[mask_eucl].copy()
    df_eucl_global['Selection_Criterion'] = 'Euclidean_distance'
    df_eucl_global['Criterion_Rank'] = 1

    mask_cos = df_global['Cosine_Best_Metric_Selected'].astype(bool) if 'Cosine_Best_Metric_Selected' in df_global.columns else (df_global.get('Cosine_Global_Rank') == 1)
    df_cos_global = df_global.loc[mask_cos].copy()
    df_cos_global['Selection_Criterion'] = 'Cosine_similarity'
    df_cos_global['Criterion_Rank'] = 1

    mask_dwt = df_global['DWT_Best_Metric_Selected'].astype(bool) if 'DWT_Best_Metric_Selected' in df_global.columns else (df_global.get('DWT_Global_Rank') == 1)
    df_dwt_global = df_global.loc[mask_dwt].copy()
    df_dwt_global['Selection_Criterion'] = 'DWT_distance'
    df_dwt_global['Criterion_Rank'] = 1

    mask_all = df_global['All_Best_Metric_Selected'].astype(bool) if 'All_Best_Metric_Selected' in df_global.columns else (df_global.get('All_Global_Rank') == 1)
    df_all_global = df_global.loc[mask_all].copy()
    df_all_global['Selection_Criterion'] = 'Combined_All'
    df_all_global['Criterion_Rank'] = 1

    with pd.ExcelWriter(global_best_xlsx, engine='openpyxl') as writer:
        df_final_global.to_excel(writer, sheet_name='FINAL', index=False)
        df_sp_global.to_excel(writer, sheet_name='spearman', index=False)
        df_eucl_global.to_excel(writer, sheet_name='euclidean', index=False)
        df_cos_global.to_excel(writer, sheet_name='cosine', index=False)
        df_dwt_global.to_excel(writer, sheet_name='dwt', index=False)
        df_all_global.to_excel(writer, sheet_name='all', index=False)
        df_legenda_global.to_excel(writer, sheet_name='Legenda', index=False)

    print(f"\n[OK] Ranking globale per target salvato in: {global_ranking_xlsx}")
    print(f"[OK] Migliori biomarcatori globali salvati in: {global_best_xlsx}")
    print(f"     Modalità di valutazione/selezione utilizzata: '{eval_mode.upper()}' (configurata in CONSTANTS.py).")

    # Segnalazione correlazioni negative globali tra i biomarcatori vincenti
    if 'Is_Negative_Correlation' in df_final_global.columns:
        neg_global = df_final_global[df_final_global['Is_Negative_Correlation'] == True]
        if not neg_global.empty:
            print("\n" + "!" * 80)
            print("  [SEGNALAZIONE CORRELAZIONI NEGATIVE SUI BIOMARCATORI VINCENTI GLOBALI]")
            print("!" * 80)
            for _, r in neg_global[['Target', 'EEG_Metric', 'PRIMARY_Global_Spearman_rho_FisherZ']].iterrows():
                print(f"  - Target: {r['Target']:<25} Biomarcatore: {r['EEG_Metric']:<20} Fisher-z rho: {r['PRIMARY_Global_Spearman_rho_FisherZ']:+.4f} (Relazione Inversa)")
            print("!" * 80)


# TEST STATISTICI DI STAZIONARIETA' E AUTOCORRELAZIONE (opzione 3)
# =============================================================================
def run_durbin_watson_test():
    """
    Opzione 3 corretta.
    Mantiene ADF e Ljung-Box sul segnale raw, ma aggiunge anche:
    - trasformazione suggerita;
    - ADF dopo detrend/differenze;
    - ADF e Ljung-Box dopo la trasformazione scelta;
    - lag-1 autocorrelation e lag indicativo di memoria temporale.
    """
    print("================================================================================")
    print("      TEST STATISTICI DI STAZIONARIETA' (ADF) E AUTOCORRELAZIONE (LJUNG-BOX)")
    print("================================================================================")

    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return

    recordings = [d for d in os.listdir(RESULTS_DIR)
                  if os.path.isdir(RESULTS_DIR / d)
                  and d.startswith("Sub")
                  and d not in IGNORE_RECORDINGS]

    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return

    results = []

    metric_cols = [
        'ratio.tli.avg', 'band.theta.avg',
        'ratio.bar.avg', 'band.beta.avg', 'band.betaL.avg', 'band.betaH.avg',
        'ratio.ei.avg', 'ratio.btr.avg'
    ]

    def _append_series_diagnostics(subject, task, metric_name, series):
        diag = _diagnose_single_series(series, alpha=0.05)
        results.append({
            'Subject': subject,
            'Task': task,
            'Metric': metric_name,
            **diag,
        })

    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()

        if use_full_record:
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir,
                'inference_dir': full_record_dir / "INFERENCE"
            })]
        else:
            continue

        for task, task_info in tasks_to_process:
            task_path = task_info['analysis_res_dir']
            inference_dir = task_info['inference_dir']

            stew_inf_file = inference_dir / f"inference_results_stew_TSception_{task_info['inf_suffix']}.csv"
            msd_inf_file = inference_dir / f"inference_results_msd_TSception_{task_info['inf_suffix']}.csv"

            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)

            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)

            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)

            df_cl_load = pd.read_csv(cl_file) if (cl_file and os.path.exists(cl_file)) else None
            df_att_load = pd.read_csv(att_file) if (att_file and os.path.exists(att_file)) else None
            df_str_load = pd.read_csv(str_file) if (str_file and os.path.exists(str_file)) else None
            df_norm_merged = _merge_norm_dataframes([df_cl_load, df_att_load, df_str_load])

            if df_norm_merged is not None and not df_norm_merged.empty:
                dynamic_cols = metric_cols + [c for c in df_norm_merged.columns if c.startswith('pm.')]
                dynamic_cols = list(dict.fromkeys(dynamic_cols))

                for col in dynamic_cols:
                    if col in df_norm_merged.columns:
                        series = df_norm_merged[col].dropna().values
                        if len(series) > 5:
                            _append_series_diagnostics(rec, task, col, series)

            # Diagnostica anche sulle inferenze TSception.
            for ds, inf_file in [('stew', stew_inf_file), ('msd', msd_inf_file)]:
                if inf_file and inf_file.exists():
                    try:
                        df_inf = pd.read_csv(inf_file)
                        for col in ('PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED'):
                            if col in df_inf.columns:
                                series = df_inf[col].dropna().values
                                if len(series) > 5:
                                    _append_series_diagnostics(rec, task, f"tsc.{ds}.{col}", series)
                    except Exception as e:
                        print(f"  [WARNING] Errore nel calcolo stazionarietà per {inf_file.name}: {e}")

    if results:
        df_stat = pd.DataFrame(results)
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        output_csv = VALIDATION_DIR / "stationarity_autocorr_results.csv"
        df_stat.to_csv(output_csv, index=False)
        print(f"\n[OK] Risultati stazionarietà e autocorrelazione salvati in: {output_csv}")
        print("     Guarda Suggested_Transform e ADF_Stationary_after_transform per decidere come trattare ogni serie.")
    else:
        print("\n[WARNING] Nessun risultato generato.")


# GENERAZIONE ACF/PACF (opzione 5)
# =============================================================================
def run_acf_pacf_plots():
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    import matplotlib.pyplot as plt
    
    print("================================================================================")
    print("      GENERAZIONE E SALVATAGGIO DEI GRAFICI ACF/PACF")
    print("================================================================================")
    
    if not RESULTS_DIR.exists():
        print(f"Errore: Cartella RESULTS non trovata in {RESULTS_DIR}")
        return
        
    autocor_dir = VALIDATION_DIR / "AUTOCOR"
    autocor_dir.mkdir(parents=True, exist_ok=True)
    
    recordings = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(RESULTS_DIR / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS]
    
    if not recordings:
        print("Nessuna registrazione trovata in RESULTS.")
        return
        
    metric_cols = [
        'ratio.tli.avg', 'band.theta.avg',
        'ratio.bar.avg', 'band.beta.avg', 'band.betaL.avg', 'band.betaH.avg',
        'ratio.ei.avg', 'ratio.btr.avg'
    ]
    
    saved_count = 0
    
    for rec in sorted(recordings):
        rec_path = RESULTS_DIR / rec
        full_record_dir = rec_path / "FULL_RECORD"
        use_full_record = full_record_dir.is_dir()
        
        if use_full_record:
            subj = rec.split('_')[0].lower()
            tasks_to_process = [('full_record', {
                'inf_suffix': subj,
                'c_load_prefix': f'1_{subj}_cognitive_load',
                'att_prefix': f'2_{subj}_attention',
                'str_prefix': f'3_{subj}_stress',
                'analysis_res_dir': full_record_dir
            })]
        else:
            continue
                
        for task, task_info in tasks_to_process:
            task_path = task_info['analysis_res_dir']
            
            cl_files = glob.glob(str(task_path / "1_cognitive_load" / f"{task_info['c_load_prefix']}*.csv"))
            cl_file = next((f for f in cl_files if "_norm" in f), None) or (cl_files[0] if cl_files else None)
            
            str_files = glob.glob(str(task_path / "3_stress" / f"{task_info['str_prefix']}*.csv"))
            str_file = next((f for f in str_files if "_norm" in f), None) or (str_files[0] if str_files else None)
            
            att_files = glob.glob(str(task_path / "2_attention" / f"{task_info['att_prefix']}*.csv"))
            att_file = next((f for f in att_files if "_norm" in f), None) or (att_files[0] if att_files else None)
            
            df_norm_merged = None
            df_cl_load = pd.read_csv(cl_file) if (cl_file and os.path.exists(cl_file)) else None
            df_att_load = pd.read_csv(att_file) if (att_file and os.path.exists(att_file)) else None
            df_str_load = pd.read_csv(str_file) if (str_file and os.path.exists(str_file)) else None
            
            for df_curr in (df_cl_load, df_att_load, df_str_load):
                if df_curr is not None:
                    if df_norm_merged is None:
                        df_norm_merged = df_curr
                    else:
                        common = [c for c in df_norm_merged.columns if c in df_curr.columns]
                        df_norm_merged = pd.merge(df_norm_merged, df_curr, on=common)
                        
            if df_norm_merged is not None and not df_norm_merged.empty:
                for col in metric_cols:
                    if col in df_norm_merged.columns:
                        series = df_norm_merged[col].dropna().values
                        n_samples = len(series)
                        if n_samples > 5:
                            lags_acf = min(20, n_samples - 2)
                            lags_pacf = min(20, n_samples // 2 - 1)
                            
                            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                            fig.suptitle(f"Autocorrelation Analysis - {rec} | {task.upper()} | {col}", fontsize=12, fontweight='bold')
                            
                            try:
                                plot_acf(series, ax=axes[0], lags=lags_acf, title=f"ACF (lags={lags_acf})")
                                axes[0].grid(True, alpha=0.3)
                            except Exception as e:
                                axes[0].text(0.5, 0.5, f"Errore ACF: {e}", ha='center', va='center', color='red')
                                
                            try:
                                if lags_pacf >= 1:
                                    plot_pacf(series, ax=axes[1], lags=lags_pacf, title=f"PACF (lags={lags_pacf})")
                                else:
                                    axes[1].text(0.5, 0.5, "PACF: campioni insufficienti per il calcolo dei lag", ha='center', va='center')
                                axes[1].grid(True, alpha=0.3)
                            except Exception as e:
                                axes[1].text(0.5, 0.5, f"Errore PACF: {e}", ha='center', va='center', color='red')
                                
                            plt.tight_layout()
                            clean_col = col.replace('.', '_')
                            filename = f"acf_pacf_{rec}_{task}_{clean_col}.png"
                            save_path = autocor_dir / filename
                            plt.savefig(save_path, dpi=150)
                            plt.close(fig)
                            saved_count += 1
                            
    print(f"\n[OK] Generati e salvati {saved_count} grafici ACF/PACF in: {autocor_dir}")


# VISUALIZZAZIONE CURVE (opzione 5)
# =============================================================================

def _curve_metric_from_filename(filename):
    fname = os.path.basename(filename).lower()
    if 'load' in fname:   return 'tli'
    if 'stress' in fname: return 'bar'
    if 'attention' in fname: return 'ei'
    return None



import tkinter as tk
from tkinter import ttk

class InteractiveCurveComparisonApp:
    def __init__(self, base_dir, plotter, task_payloads):
        self.base_dir = base_dir
        self.plotter = plotter
        self.task_payloads = task_payloads
        
        order_pref = ['stroop', 'sart', 'arithmetic', 'baseline', 'nextmind', 'nextmind_calibration', 'vise_challenge']
        def _sort_key(t):
            t_low = t.lower()
            for i, p in enumerate(order_pref):
                if p in t_low: return i
            return 999
        self.tasks_ordered = sorted([p[0] for p in task_payloads], key=_sort_key)
        
        self.root = tk.Tk()
        self.root.title("Visualizzazione Curve di Confronto (Interactive)")
        
        try:
            self.root.state('zoomed')
        except tk.TclError:
            self.root.attributes('-zoomed', True)
        self.root.attributes('-topmost', True)
        self.root.attributes('-topmost', False)
        self.root.lift()
        self.root.focus_force()
            
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True)
        
        self.vars_map = {}
        self.canvas_map = {}
        self.fig_map = {}
        self.ax_map = {}
        self.cursors_map = {}
        self.metrics_label_map = {}
        self.trend_vars = {}
        self.show_original_bg_vars = {}
        self.ssa_components_vars = {}
        self.ssa_labels = {}
        self.ssa_sliders = {}
        self.cb_bg_widgets = {}
        self.show_stats_var = tk.BooleanVar(value=False)
        self.show_baseline_var = tk.BooleanVar(value=False)
        self.split_nextmind_var = tk.BooleanVar(value=not getattr(cst, 'PLOT_NEXTMIND_AS_SINGLE_PLOT', True))
        self.show_baseline_vars = {}
        self.trend_pm_vars = {}
        self.prob_class_1_vars = {}
        
        self._ignore_updates = False
        self._pending_after = {}
        
        self._build_discovery_map()
        
        self.task_tabs = {}
        for task in self.tasks_ordered:
            self._create_task_tab(task)
            
        self._create_settings_tab()
        self._update_notebook_tabs()
        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

    def _build_discovery_map(self):
        self.discovery = {}
        task_map = {task: (eeg_files, network_paths) for task, eeg_files, network_paths in self.task_payloads}
        for task in self.tasks_ordered:
            eeg_files, network_paths = task_map.get(task, ([], None))
            task_info = {'bands': {}, 'ratios': {}, 'pm_fields': {}, 'network': {}}
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                try:
                    df_head = pd.read_csv(fpath, nrows=1)
                    for col in df_head.columns:
                        col_str = str(col).lower()
                        if col_str.startswith('band.'):
                            task_info['bands'][col] = mk
                        elif col_str.startswith('ratio.'):
                            task_info['ratios'][col] = mk
                        elif col_str.startswith('pm.') and (col_str.endswith('.scaled') or col_str.endswith('.raw_norm')):
                            task_info['pm_fields'][col] = mk
                except Exception: pass
            
            if network_paths:
                if network_paths.get('sam40'): task_info['network']['sam40'] = 'bar'
                if network_paths.get('stew'):  task_info['network']['stew'] = 'tli'
                if network_paths.get('msd'):   task_info['network']['msd'] = 'bar'
            
            self.discovery[task] = task_info

    def _create_task_tab(self, task):
        task_tab = tk.Frame(self.notebook)
        self.notebook.add(task_tab, text=task.upper())
        self.task_tabs[task] = task_tab
        
        pw = ttk.PanedWindow(task_tab, orient='horizontal')
        pw.pack(fill='both', expand=True, padx=5, pady=5)
        
        # --- LEFT PANEL: scrollable wrapper ---
        left_outer = tk.Frame(pw, width=220)   # larghezza minima aumentata
        left_outer.pack_propagate(False)

        left_canvas = tk.Canvas(left_outer, width=210, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_outer, orient='vertical', command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        left_scrollbar.pack(side='right', fill='y')
        left_canvas.pack(side='left', fill='both', expand=True)

        # Frame interno che contiene effettivamente i checkbox
        left_panel = tk.Frame(left_canvas)
        left_canvas_window = left_canvas.create_window((0, 0), window=left_panel, anchor='nw')

        def _on_left_frame_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox('all'))

        def _on_canvas_configure(event):
            left_canvas.itemconfig(left_canvas_window, width=event.width)

        left_panel.bind('<Configure>', _on_left_frame_configure)
        left_canvas.bind('<Configure>', _on_canvas_configure)

        # Scroll con rotella del mouse
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        left_canvas.bind('<MouseWheel>', _on_mousewheel)
        left_panel.bind('<MouseWheel>', _on_mousewheel)

        def _bind_mousewheel_recursive(widget):
            widget.bind('<MouseWheel>', _on_mousewheel)
            for child in widget.winfo_children():
                _bind_mousewheel_recursive(child)

        left_panel.bind('<Map>', lambda e: _bind_mousewheel_recursive(left_panel))
        # ---------------------------------------

        right_panel = tk.Frame(pw)

        pw.add(left_outer, weight=1)   # era: pw.add(left_panel, weight=1)
        pw.add(right_panel, weight=4)
        
        discovery = self.discovery[task]
        
        lf_bands = tk.LabelFrame(left_panel, text="BANDS", padx=5, pady=5)
        lf_bands.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_bands, discovery['bands'], 'band', ['theta', 'alpha', 'betal', 'betah'])
        
        lf_ratios = tk.LabelFrame(left_panel, text="RATIOS", padx=5, pady=5)
        lf_ratios.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_ratios, discovery['ratios'], 'ratio', ['tli', 'bar', 'ei'])
        
        lf_pm = tk.LabelFrame(left_panel, text="EMOTIV PM", padx=5, pady=5)
        lf_pm.pack(fill='x', pady=2)
        for col, mk in sorted(discovery['pm_fields'].items()):
            self._add_checkbox(task, lf_pm, col, col, 'pm_fields', mk, indent=False)
            
        lf_inf = tk.LabelFrame(left_panel, text="INFERENCE", padx=5, pady=5)
        lf_inf.pack(fill='x', pady=2)
        for net_key, mk in sorted(discovery['network'].items()):
            label = f"SAM40 (Stress)" if net_key == 'sam40' else f"MSD (Stress)" if net_key == 'msd' else f"STEW (Load)" if net_key == 'stew' else net_key.upper()
            self._add_checkbox(task, lf_inf, label, net_key, 'network', mk, indent=False)
            
        lf_eq = tk.LabelFrame(left_panel, text="EEG QUALITY", padx=5, pady=5)
        lf_eq.pack(fill='x', pady=2)
        parent_eq_var = self._add_checkbox(task, lf_eq, 'EQ.OVERALL', 'EQ.OVERALL', 'eeg_quality', None, indent=False)
        child_eq_vars = []
        child_eq_frame = tk.Frame(lf_eq)
        child_eq_frame.pack(fill='x', padx=(20, 0))
        for col in ('EQ.AF3', 'EQ.AF4', 'EQ.F4', 'EQ.T7', 'EQ.Pz', 'EQ.T8'):
            short_text = col.split('.')[-1]
            c_var = self._add_checkbox(task, child_eq_frame, short_text, col, 'eeg_quality', None, indent=False, side='left')
            child_eq_vars.append(c_var)
            
        def make_eq_toggle(pv, cvs):
            def _toggle(*args):
                if not pv.get():
                    for cv in cvs: cv.set(False)
            return _toggle
        parent_eq_var.trace_add('write', make_eq_toggle(parent_eq_var, child_eq_vars))
            
        # Control Frame for Trend Method Dropdown
        ctrl_frame = tk.Frame(right_panel)
        ctrl_frame.pack(fill='x', pady=(0, 5))
        
        tk.Label(ctrl_frame, text="Trend Method:", font=("Arial", 10, "bold")).pack(side='left', padx=(5, 5))
        
        trend_methods = ["Originale", "Regressione", "Singular Spectrum Analysis (SSA)"]
        trend_var = tk.StringVar(value="Originale")
        self.trend_vars[task] = trend_var
        
        combo = ttk.Combobox(ctrl_frame, textvariable=trend_var, values=trend_methods, state="readonly", width=35)
        combo.pack(side='left', padx=5)
        combo.bind("<<ComboboxSelected>>", lambda event, t=task: self._on_trend_method_changed(t))

        show_bg_var = tk.BooleanVar(value=False)
        self.show_original_bg_vars[task] = show_bg_var
        cb_bg = tk.Checkbutton(ctrl_frame, text="Mostra originale in background", variable=show_bg_var, font=("Arial", 9),
                               command=lambda t=task: self._on_show_original_bg_changed(t))
        cb_bg.pack(side='left', padx=(15, 5))
        self.cb_bg_widgets[task] = cb_bg

        show_bl_var = tk.BooleanVar(value=True)
        self.show_baseline_vars[task] = show_bl_var
        tk.Checkbutton(ctrl_frame, text="Mostra baseline", variable=show_bl_var, font=("Arial", 9),
                       command=lambda t=task: self._on_show_baseline_changed(t)).pack(side='left', padx=(10, 5))

        trend_pm_var = tk.BooleanVar(value=False)
        self.trend_pm_vars[task] = trend_pm_var
        tk.Checkbutton(ctrl_frame, text="Trend per PM", variable=trend_pm_var, font=("Arial", 9),
                       command=lambda t=task: self._on_trend_pm_changed(t)).pack(side='left', padx=(10, 5))

        prob_class_1_var = tk.BooleanVar(value=False)
        self.prob_class_1_vars[task] = prob_class_1_var
        tk.Checkbutton(ctrl_frame, text="Predizioni come PROB_CLASS_1", variable=prob_class_1_var, font=("Arial", 9),
                       command=lambda t=task: self._on_prob_class_1_changed(t)).pack(side='left', padx=(10, 5))

        if 'nextmind' in task.lower() or 'vise' in task.lower() or 'calib' in task.lower():
            tk.Checkbutton(ctrl_frame, text="Separa Calibrazione / Vise", variable=self.split_nextmind_var, font=("Arial", 9),
                           command=self._on_split_nextmind_changed).pack(side='left', padx=(10, 5))

        # Slider per N_COMPONENTS SSA (nascosto di default)
        ssa_var = tk.IntVar(value=2)
        self.ssa_components_vars[task] = ssa_var
        
        ssa_label = tk.Label(ctrl_frame, text="SSA Components: 2", font=("Arial", 9))
        ssa_slider = tk.Scale(ctrl_frame, from_=1, to=10, resolution=1, orient='horizontal', variable=ssa_var, length=120, showvalue=False, command=lambda val, t=task: self._on_ssa_components_changed(t))
        
        self.ssa_labels[task] = ssa_label
        self.ssa_sliders[task] = ssa_slider
        
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        
        fig = Figure(figsize=(10, 5))
        fig.subplots_adjust(left=0.08, right=0.88, bottom=0.15, top=0.9)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=right_panel)
        toolbar = NavigationToolbar2Tk(canvas, right_panel)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        lbl_frame = tk.Frame(right_panel)
        lbl_frame.pack(fill='x', pady=5)
        lbl_metrics = tk.Text(lbl_frame, font=("Consolas", 9), height=6, wrap="word", bg="#f8f8f8")
        scrollbar = tk.Scrollbar(lbl_frame, command=lbl_metrics.yview)
        lbl_metrics.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        lbl_metrics.pack(side="left", fill="both", expand=True)
        lbl_metrics.insert("1.0", "Seleziona serie per visualizzare le info e calcolare le metriche.\n")
        lbl_metrics.config(state="disabled")
        
        self.fig_map[task] = fig
        self.ax_map[task] = ax
        self.canvas_map[task] = canvas
        self.metrics_label_map[task] = lbl_metrics
        
        self._set_empty_ax(task)

    def _populate_hierarchical(self, task, parent, item_dict, cat_prefix, order_keys):
        groups = {}
        for col, mk in item_dict.items():
            parts = str(col).split('.')
            if len(parts) >= 3:
                name = parts[1].lower()
                ch = parts[2].lower()
                if name not in groups: groups[name] = {}
                groups[name][ch] = (col, mk)
            elif len(parts) == 2:
                name = parts[1].lower()
                if name not in groups: groups[name] = {}
                groups[name]['avg'] = (col, mk)
        
        sorted_names = sorted(groups.keys(), key=lambda x: order_keys.index(x) if x in order_keys else 999)
        
        for name in sorted_names:
            grp = groups[name]
            if 'avg' in grp:
                col, mk = grp['avg']
                parent_var = self._add_checkbox(task, parent, col, col, cat_prefix, mk, indent=False)
                
                other_channels = [ch for ch in sorted(grp.keys()) if ch != 'avg']
                child_vars = []
                if other_channels:
                    child_frame = tk.Frame(parent)
                    child_frame.pack(fill='x', padx=(20, 0))
                    for ch in other_channels:
                        c_col, c_mk = grp[ch]
                        short_text = c_col.split('.')[-1].upper()
                        c_var = self._add_checkbox(task, child_frame, short_text, c_col, cat_prefix, c_mk, indent=False, side='left')
                        child_vars.append(c_var)
                
                def make_toggle(pv, cvs):
                    def _toggle(*args):
                        if not pv.get():
                            for cv in cvs: cv.set(False)
                    return _toggle
                parent_var.trace_add('write', make_toggle(parent_var, child_vars))
            else:
                for ch in sorted(grp.keys()):
                    c_col, c_mk = grp[ch]
                    self._add_checkbox(task, parent, c_col, c_col, cat_prefix, c_mk, indent=False)

    def _filter_by_task_bounds(self, df, time_col, task_bounds):
        if df is None or df.empty or not task_bounds or time_col not in df.columns:
            return df

        ts_abs = pd.to_numeric(df[time_col], errors='coerce')
        if hasattr(self.plotter, '_bounds_mask'):
            mask = self.plotter._bounds_mask(ts_abs, task_bounds)
        else:
            bounds = task_bounds or []
            if bounds:
                t_start = min(s for s, _ in bounds)
                t_end = max(e for _, e in bounds)
                mask = (ts_abs >= t_start) & (ts_abs <= t_end)
            else:
                mask = pd.Series(True, index=df.index)
        return df[mask].copy()

    def _get_task_x_limits(self, task):
        t0, t1 = 0, 100
        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, _ = task_data_info
            if eeg_files:
                try:
                    df = pd.read_csv(eeg_files[0])
                    task_bounds = None
                    if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds'):
                        task_bounds = self.plotter._get_task_marker_bounds(task)
                    df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                    if 'start_timestamp_rel' in df.columns:
                        mn = df['start_timestamp_rel'].min()
                        mx = df['start_timestamp_rel'].max()
                        if pd.notna(mn) and pd.notna(mx): return mn, mx
                    elif 'start_timestamp' in df.columns:
                        t_min = df['start_timestamp'].min()
                        t_max = df['start_timestamp'].max()
                        if pd.notna(t_min) and pd.notna(t_max): return 0, (t_max - t_min)
                except Exception:
                    pass
        return t0, t1

    def _apply_common_x_skeleton(self, task, ax):
        import matplotlib.ticker as ticker
        import numpy as np
        
        t0, t1 = self._get_task_x_limits(task)
        duration = t1 - t0
        if duration <= 0: duration = 100
        pad = duration * 0.05
        
        ax.set_xlim(t0 - pad, t1 + pad)
        ax.xaxis.set_major_locator(ticker.LinearLocator(numticks=5))
        
        def _time_formatter(val, pos):
            sign = "-" if val < 0 else ""
            v = abs(val)
            mins = int(v // 60)
            secs = int(v % 60)
            return f"{sign}{mins:02d}:{secs:02d}"
            
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_time_formatter))
        ax.set_xlabel("Time (MM:SS)")
        ax.set_title(f"{task.upper()}")
        ax.grid(True, alpha=0.2, axis='x')

    def _apply_common_y_skeleton(self, ax):
        import numpy as np
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_ylabel("")

    def _set_empty_ax(self, task):
        ax = self.ax_map[task]
        ax.clear()
        for twin in self.fig_map[task].axes:
            if twin is not ax:
                twin.remove()
                
        self._apply_common_x_skeleton(task, ax)
        self._apply_common_y_skeleton(ax)
        
        t0, t1 = self._get_task_x_limits(task)
        mid_x = (t0 + t1) / 2
        ax.text(mid_x, 0.5, "Nessuna curva selezionata", 
                ha='center', va='center', color='gray', fontsize=12, alpha=0.7)

    def _add_checkbox(self, task, parent, text, value_id, category, mk, indent=False, side='top'):
        var = tk.BooleanVar(value=False)
        padx = (20, 0) if indent else (0, 0)
        cb = tk.Checkbutton(parent, text=text, variable=var, anchor='w')
        cb.pack(side=side, fill='x', padx=padx)

        self.vars_map[(task, category, value_id)] = (var, mk)

        def _trace(*args):
            if self._ignore_updates:
                return
            self._ignore_updates = True
            new_val = var.get()

            # Propaga la selezione a tutti gli altri task
            for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                if ot != task and ocat == category and ovid == value_id:
                    ovar.set(new_val)

            # Mutua esclusione globale
            if new_val:
                if category == 'network':
                    for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                        if ocat == category and ovid != value_id:
                            ovar.set(False)
                elif category in ('band', 'ratio', 'pm_fields'):
                    parts = str(value_id).split('.')
                    if len(parts) >= 2:
                        base_name = parts[1]
                        for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                            if ocat == category and ovid != value_id:
                                oparts = str(ovid).split('.')
                                if len(oparts) >= 2 and oparts[1] != base_name:
                                    ovar.set(False)

            self._ignore_updates = False

            for t in self.tasks_ordered:
                self._schedule_update(t)

        var.trace_add('write', _trace)
        return var

    def _schedule_update(self, task):
        if self._ignore_updates:
            return
        if self._pending_after.get(task):
            self.root.after_cancel(self._pending_after[task])
        self._pending_after[task] = self.root.after(200, lambda t=task: self._update_plot(t))

    def _on_trend_method_changed(self, task):
        new_val = self.trend_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_vars:
                self.trend_vars[t].set(new_val)
            if t in self.ssa_sliders and t in self.ssa_labels:
                if new_val == "Singular Spectrum Analysis (SSA)":
                    self.ssa_labels[t].pack(side='left', padx=(10, 0), before=self.cb_bg_widgets[t])
                    self.ssa_sliders[t].pack(side='left', padx=(5, 5), before=self.cb_bg_widgets[t])
                else:
                    self.ssa_labels[t].pack_forget()
                    self.ssa_sliders[t].pack_forget()
        self._schedule_update(task)

    def _on_ssa_components_changed(self, task, val=None):
        if self._ignore_updates:
            return
        new_val = self.ssa_components_vars[task].get()
        self._ignore_updates = True
        for t in self.tasks_ordered:
            if t in self.ssa_components_vars:
                self.ssa_components_vars[t].set(new_val)
            if t in self.ssa_labels:
                self.ssa_labels[t].config(text=f"SSA Components: {new_val}")
        self._ignore_updates = False
        self._schedule_update(task)

    def _on_show_original_bg_changed(self, task):
        new_val = self.show_original_bg_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_original_bg_vars:
                self.show_original_bg_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_show_baseline_changed(self, task):
        new_val = self.show_baseline_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_baseline_vars:
                self.show_baseline_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_trend_pm_changed(self, task):
        new_val = self.trend_pm_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_pm_vars:
                self.trend_pm_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_prob_class_1_changed(self, task):
        new_val = self.prob_class_1_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.prob_class_1_vars:
                self.prob_class_1_vars[t].set(new_val)
        self._schedule_update(task)

    def _set_metrics_text(self, task, text):
        widget = self.metrics_label_map[task]
        widget.config(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.config(state="disabled")

    def _on_tab_changed(self, event):
        try:
            selected_tab = self.notebook.select()
            if not selected_tab:
                return
            for task, tab_frame in self.task_tabs.items():
                if str(tab_frame) == selected_tab:
                    self._schedule_update(task)
                    break
        except Exception as e:
            print(f"[UI] Errore in _on_tab_changed: {e}")

    def _update_plot(self, task):
        selection = {
            'tli': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'eeg_quality': [],
        }
        
        any_selected = False
        for (t, cat, val_id), (var, mk) in self.vars_map.items():
            if t == task and var.get():
                any_selected = True
                if cat == 'band': selection[mk]['bands'].append(val_id)
                elif cat == 'ratio': selection[mk]['ratios'].append(val_id)
                elif cat == 'pm_fields': selection[mk]['pm_fields'].append(val_id)
                elif cat == 'network': selection[mk]['network'].append(val_id)
                elif cat == 'eeg_quality': selection['eeg_quality'].append(val_id)
        
        ax = self.ax_map[task]
        fig = self.fig_map[task]
        canvas = self.canvas_map[task]
        
        # Rimuove il vecchio cursore se presente per evitare tooltip "nel vuoto"
        if task in self.cursors_map and self.cursors_map[task] is not None:
            try:
                self.cursors_map[task].remove()
            except Exception:
                pass
            self.cursors_map[task] = None
            
        ax.clear()
        for twin in fig.axes:
            if twin is not ax:
                twin.remove()
                
        if not any_selected:
            self._set_empty_ax(task)
            canvas.draw()
            self._set_metrics_text(task, "Seleziona due serie per calcolare le metriche.")
            return

        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, network_paths = task_data_info
            try:
                trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
                show_bg = self.show_original_bg_vars[task].get() if task in self.show_original_bg_vars else False
                ssa_comps = self.ssa_components_vars[task].get() if task in self.ssa_components_vars else 2
                show_bl = self.show_baseline_vars[task].get() if task in self.show_baseline_vars else True
                trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                self.cursors_map[task] = self.plotter.plot_curve_comparison(
                    eeg_norm_global_files=eeg_files,
                    network_path=network_paths,
                    selected_series=selection,
                    embedded_ax=ax,
                    embedded_fig=fig,
                    trend_method=trend_meth,
                    show_original_bg=show_bg,
                    ssa_components=ssa_comps,
                    show_baseline=show_bl,
                    trend_pm=trend_pm_val,
                    prob_class_1=prob_class_1_val,
                    task_name=task
                )
            except Exception as e:
                print(f"[UI] Errore nel plot: {e}")
                
        canvas.draw()
        self._update_metrics(task, selection, task_data_info)

    def _update_metrics(self, task, selection, task_data_info):
        if not task_data_info: return
        _, eeg_files, network_paths = task_data_info
        
        trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
        trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
        task_bounds = self.plotter._get_task_marker_bounds(task)
        
        # Calculate t_global_start
        t_global_start = None
        for fpath in eeg_files:
            try:
                df = pd.read_csv(fpath)
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                if not df.empty and 'start_timestamp' in df.columns and 'start_timestamp_rel' in df.columns:
                    t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]
                    break
            except Exception:
                pass

        series_data = []
        try:
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                df = pd.read_csv(fpath)
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                if df.empty or 'start_timestamp' not in df.columns: continue
                
                sel = selection.get(mk, {})
                for col in sel.get('ratios', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('bands', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('pm_fields', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        is_scaled = col.endswith('.scaled')
                        if not sub_df.empty and trend_meth != "Originale" and (trend_pm_val or not is_scaled):
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"PM {col}", 'data': sub_df})

            # EEG Quality
            selected_eq = selection.get('eeg_quality', [])
            if selected_eq:
                records_dir = self.base_dir
                raw_file = self.plotter._find_raw_eeg_file(records_dir) if hasattr(self, 'plotter') and hasattr(self.plotter, '_find_raw_eeg_file') else None
                if raw_file:
                    df_raw = self.plotter._load_raw_eeg_df(raw_file) if hasattr(self, 'plotter') and hasattr(self.plotter, '_load_raw_eeg_df') else None
                    if df_raw is not None and not df_raw.empty and 'Timestamp' in df_raw.columns:
                        task_bounds = self.plotter._get_task_marker_bounds(task) if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds') else None
                        if task_bounds:
                            df_task_raw = self._filter_by_task_bounds(df_raw, 'Timestamp', task_bounds)
                        else:
                            df_task_raw = df_raw

                        if not df_task_raw.empty:
                            for col in selected_eq:
                                matched_col = next((c for c in df_task_raw.columns if c.lower() == col.lower()), None)
                                if matched_col:
                                    vals = pd.to_numeric(df_task_raw[matched_col], errors='coerce')
                                    if col.upper() == 'EQ.OVERALL':
                                        y_vals = vals / 100.0
                                    else:
                                        y_vals = np.where(vals > 4.0, vals / 100.0, vals / 4.0)

                                    start_rel = df_task_raw['Timestamp'] - t_global_start if t_global_start is not None else None
                                    eq_cols = {
                                        col: y_vals,
                                        'start_timestamp': df_task_raw['Timestamp']
                                    }
                                    if start_rel is not None:
                                        eq_cols['start_timestamp_rel'] = start_rel
                                    eq_df = pd.DataFrame(eq_cols).dropna()
                                    series_data.append({
                                        'name': f"EEG {col}",
                                        'data': eq_df
                                    })
                        
            if network_paths:
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                for ds, mk_ref in [('stew', 'tli'), ('sam40', 'bar'), ('msd', 'bar')]:
                    sel = selection.get(mk_ref, {})
                    net_sel = sel.get('network')
                    if net_sel and ds in network_paths:
                        if isinstance(net_sel, list) and ds not in net_sel:
                            continue
                        df_net = pd.read_csv(network_paths[ds])
                        df_net = self._filter_by_task_bounds(df_net, 'timestamp', task_bounds)
                        target_col_name = 'PROB_CLASS_1' if (prob_class_1_val and 'PROB_CLASS_1' in df_net.columns) else ('PROB_CLASS_1_PROCESSED' if (prob_class_1_val and 'PROB_CLASS_1_PROCESSED' in df_net.columns) else 'PREDICTION')
                        pred_col = next((c for c in df_net.columns if c.upper() == target_col_name.upper()), None)
                        if not pred_col and prob_class_1_val:
                            pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            use_prob = prob_class_1_val and (pred_col.upper() in ('PROB_CLASS_1', 'PROB_CLASS_1_PROCESSED'))
                            
                            if not use_prob:
                                if label_col:
                                    df_pairs = df_net[[pred_col, label_col]].dropna().drop_duplicates()
                                    df_pairs[pred_col] = pd.to_numeric(df_pairs[pred_col], errors='coerce')
                                    df_pairs = df_pairs.dropna(subset=[pred_col]).sort_values(by=pred_col)
                                    unique_preds = df_pairs[pred_col].tolist()
                                    N = len(unique_preds)
                                    levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                    pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                                else:
                                    unique_preds = sorted(df_net[pred_col].dropna().unique())
                                    N = len(unique_preds)
                                    levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                    pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                                vals = pd.to_numeric(df_net[pred_col], errors='coerce').map(pred_to_y).fillna(0.0)
                            else:
                                vals = pd.to_numeric(df_net[pred_col], errors='coerce').fillna(0.0)
                            
                            if use_prob and trend_meth != "Originale" and ds in ('stew', 'msd'):
                                x_vals = pd.to_numeric(df_net['timestamp']).to_numpy()
                                y_vals = vals.to_numpy()
                                y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                                vals = pd.Series(y_trend)
                            
                            start_rel = df_net['timestamp'] - t_global_start if t_global_start is not None else None
                            net_cols = {
                                'val': vals.values,
                                'start_timestamp': df_net['timestamp'].values
                            }
                            if start_rel is not None:
                                net_cols['start_timestamp_rel'] = start_rel.values
                            series_data.append({'name': f"NN {ds.upper()}", 
                                                'data': pd.DataFrame(net_cols)})
        except Exception as e:
            self._set_metrics_text(task, f"Errore caricamento dati: {e}")
            return

        debug_log = "[DEBUG LOG - Loaded Data Series]\n"
        for s in series_data:
            s_name = s['name']
            s_df = s['data']
            n_epochs = len(s_df)
            debug_log += f"• {s_name}: {n_epochs} epoche/campioni\n"
            if n_epochs > 0:
                first_row = s_df.iloc[0]
                last_row = s_df.iloc[-1]
                
                t_start = first_row.get('start_timestamp')
                t_end = last_row.get('start_timestamp')
                rel_start = first_row.get('start_timestamp_rel')
                rel_end = last_row.get('start_timestamp_rel')
                
                t_start_str = f"{t_start:.3f}" if t_start is not None else "N/D"
                t_end_str = f"{t_end:.3f}" if t_end is not None else "N/D"
                rel_start_str = f"{rel_start:.3f}s" if rel_start is not None else "N/D"
                rel_end_str = f"{rel_end:.3f}s" if rel_end is not None else "N/D"
                
                debug_log += f"  - Inizio: abs={t_start_str}, rel={rel_start_str}\n"
                debug_log += f"  - Fine:   abs={t_end_str}, rel={rel_end_str}\n"
            debug_log += "\n"
            
        if len(series_data) != 2:
            debug_log += f"\n[METRICS COMPARISON]\nSelezionate {len(series_data)} serie. Selezionane esattamente 2 per calcolare le metriche.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        s1, s2 = series_data[0], series_data[1]
        df1, df2 = s1['data'].copy(), s2['data'].copy()
        
        c1 = [c for c in df1.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        c2 = [c for c in df2.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        df1 = df1.rename(columns={c1: 'val1', 'start_timestamp': 'ts'})
        df2 = df2.rename(columns={c2: 'val2', 'start_timestamp': 'ts'})
        
        merged = pd.merge_asof(df1.sort_values('ts'), df2.sort_values('ts'), on='ts', 
                               tolerance=1.0, direction='nearest').dropna()
        
        if len(merged) < 5:
            debug_log += f"\n[METRICS COMPARISON]\nPochi punti in comune (<5) per il calcolo delle metriche.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        if not self.show_stats_var.get():
            debug_log += f"\n[METRICS COMPARISON]\nConfronto: {s1['name']} vs {s2['name']} ({len(merged)} campioni)\n"
            self._set_metrics_text(task, debug_log)
            return
            
        v1, v2 = merged['val1'].values, merged['val2'].values
        
        try:
            spearman_val, _ = spearmanr(v1, v2)
            pearson_val, _  = pearsonr(v1, v2)
            rmse_val = np.sqrt(np.mean((v1 - v2)**2))
            
            z1 = (v1 - np.mean(v1)) / (np.std(v1) + 1e-8)
            z2 = (v2 - np.mean(v2)) / (np.std(v2) + 1e-8)
            dtw_val, _ = fastdtw(z1, z2, dist=lambda a, b: abs(a - b))
            
            res_text = (f"\n[METRICS COMPARISON]\n"
                        f"Confronto: {s1['name']} vs {s2['name']} ({len(merged)} campioni)\n"
                        f"Spearman (Prc): {spearman_val:.4f}  |  Pearson (Ind): {pearson_val:.4f}\n"
                        f"DTW (z-score): {dtw_val:.4f}  |  RMSE: {rmse_val:.4f}")
            debug_log += res_text
            self._set_metrics_text(task, debug_log)
        except Exception as e:
            debug_log += f"\n[METRICS COMPARISON]\nErrore nel calcolo: {e}\n"
            self._set_metrics_text(task, debug_log)

    def _on_show_stats_changed(self):
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _update_notebook_tabs(self):
        split_nm = self.split_nextmind_var.get()
        visible_tasks = []
        for task in self.tasks_ordered:
            t_low = task.lower()
            is_bl = 'baseline' in t_low
            if is_bl and not self.show_baseline_var.get():
                continue
            
            is_nm_unified = (t_low == 'nextmind')
            is_nm_split = ('calibration' in t_low or 'calibrazione' in t_low or 'vise' in t_low)
            
            if is_nm_unified and split_nm:
                continue
            if is_nm_split and not split_nm:
                continue
                
            visible_tasks.append(task)
        
        current_tabs = self.notebook.tabs()
        for tab in current_tabs:
            self.notebook.forget(tab)
            
        for task in visible_tasks:
            display_title = task.upper()
            if 'calibration' in task.lower():
                display_title = "CALIBRAZIONE"
            elif 'vise' in task.lower():
                display_title = "VISE CHALLENGE"
            self.notebook.add(self.task_tabs[task], text=display_title)
        self.notebook.add(self.settings_tab, text="SETTINGS")

    def _on_show_baseline_tab_changed(self):
        self._update_notebook_tabs()

    def _on_split_nextmind_changed(self):
        self._update_notebook_tabs()
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _create_settings_tab(self):
        self.settings_tab = tk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text="SETTINGS")
        settings_tab = self.settings_tab
        
        # Checkbox per attivare/disattivare visualizzazione statistiche
        stats_frame = tk.LabelFrame(settings_tab, text="Visualizzazione Curve & Metriche", padx=10, pady=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        cb_stats = tk.Checkbutton(stats_frame, text="Mostra statistiche di confronto (Spearman, Pearson, DTW, RMSE)", 
                                  variable=self.show_stats_var, command=self._on_show_stats_changed)
        cb_stats.pack(anchor='w')
        
        cb_baseline = tk.Checkbutton(stats_frame, text="Mostra scheda Baseline", 
                                     variable=self.show_baseline_var, command=self._on_show_baseline_tab_changed)
        cb_baseline.pack(anchor='w')

        cb_split_nm = tk.Checkbutton(stats_frame, text="Separa NextMind per singolo task (Calibrazione / Vise Challenge)",
                                     variable=self.split_nextmind_var, command=self._on_split_nextmind_changed)
        cb_split_nm.pack(anchor='w')

        # Box per le costanti in evidenza
        highlight_frame = tk.LabelFrame(settings_tab, text="Parametri Chiave in Evidenza", padx=10, pady=10, fg="darkblue", font=("Arial", 10, "bold"))
        highlight_frame.pack(fill='x', padx=10, pady=5)
        
        hl_text = ""
        hl_text += f"NORM_TYPE             : {cst.NORM_TYPE}\n"
        hl_text += f"USE_LOG_FOR_VARIATION : {cst.USE_LOG_FOR_VARIATION}\n"
        
        smooth_info = f"{cst.SMOOTH_TYPE}"
        if cst.SMOOTH_DATA:
            if cst.SMOOTH_TYPE == "filter":
                smooth_info += f" (Enabled, Mode: {cst.FILTER_TYPE}, Window: {cst.FILTER_WINLEN_SEC}s)"
            elif cst.SMOOTH_TYPE == "ssa":
                smooth_info += f" (Enabled, SSA Degree: {cst.SSA_DEGREE})"
            else:
                smooth_info += " (Enabled)"
        else:
            smooth_info += " (Disabled)"
        hl_text += f"SMOOTH_TYPE           : {smooth_info}\n"
        
        hl_text += f"ALPHA_WEIGHTS         : {cst.ALPHA_WEIGHTS}\n"
        
        winsor_info = f"{cst.WINSORIZE}"
        if cst.WINSORIZE:
            winsor_info += f" (Lower Q: {cst.WINSOR_LOWER_Q}, Upper Q: {cst.WINSOR_UPPER_Q})"
            if getattr(cst, "WINSOR_ON_BANDS", True):
                winsor_info += " [ON BANDS]"
            else:
                winsor_info += " [ON VARIATIONS]"
        hl_text += f"WINSORIZE             : {winsor_info}\n"
        hl_text += f"USE_BAND_AVG          : {cst.USE_BAND_AVG}\n"
        hl_text += f"FREQ_RANGE            : {cst.FREQ_RANGE} Hz\n"
        hl_text += f"BANDS                 : {cst.BANDS}\n"
        hl_text += f"EPOCH_SEC / SAMPLES   : {cst.EPOCH_SEC}s / {cst.EPOCH_SAMPLES} samples\n"
        hl_text += f"STEP_SEC / SAMPLES    : {cst.STEP_SEC}s / {cst.STEP_SAMPLES} samples\n"
        hl_text += f"OVERLAP_SEC / SAMPLES : {cst.OVERLAP_SEC}s / {cst.OVERLAP_SAMPLES} samples"
        
        hl_widget = tk.Text(highlight_frame, font=("Consolas", 10, "bold"), bg="#eef2fa", fg="#1a365d", wrap="none", height=12, relief="flat", padx=10, pady=10)
        hl_widget.pack(fill='x')
        hl_widget.insert("1.0", hl_text)
        hl_widget.config(state="disabled")
        
        st_frame = tk.LabelFrame(settings_tab, text="Configurazione Corrente (CONSTANTS.py)", padx=10, pady=10)
        st_frame.pack(fill='both', expand=True, padx=10, pady=5)
 
        groups = {
            "ACQUISITION & CHANNELS": {
                "Sampling Freq": f"{cst.SAMPLING_FREQ_HZ} Hz",
                "Channels":      ", ".join(cst.CHANS_ENUM.keys()),
            },
            "EPOCHING & ARTIFACTS": {
                "Use Emotiv Bands": cst.USE_EMOTIV_BANDS,
                "Epoch Length":     f"{cst.EPOCH_SEC} s",
                "Step Length":      f"{cst.STEP_SEC:.3f} s",
                "Artifact Reject":  f"{cst.REJECT_VOLT_V*1e6:.1f} uV",
                "Interp. Missing":  cst.INTERPOLATE_MISSING_EPOCHS,
            },
            "BASELINE CONFIG": {
                "Type":         cst.BASELINE_TYPE,
                "Start Offset": f"{cst.BASELINE_START_OFFSET} s",
                "End Offset":   f"{cst.BASELINE_END_OFFSET} s",
            },
            "PROCESSING & NORM": {
                "Norm Type":        cst.NORM_TYPE,
                "Include Baseline": cst.INCLUDE_BASELINE,
                "Use Band Avg":     cst.USE_BAND_AVG,
                "Relative Power":   cst.GET_RELATIVE_POWER,
                "Winsorize":        cst.WINSORIZE,
                "Winsor Limits":    f"[{cst.WINSOR_LOWER_Q}, {cst.WINSOR_UPPER_Q}]" if cst.WINSORIZE else "OFF",
                "Winsor On Bands":  getattr(cst, "WINSOR_ON_BANDS", True),
            },
            "SMOOTHING": {
                "Enabled": cst.SMOOTH_DATA,
                "Window":  f"{cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epoche)",
                "Mode":    cst.FILTER_TYPE,
            },
            "FILTERING": {
                "Highpass":    f"{cst.HIGHPASS_FREQ_HZ} Hz",
                "Lowpass":     f"{cst.LOWPASS_FREQ_HZ} Hz",
                "Notch":       f"{cst.NOTCH_FREQ_HZ} Hz",
                "Butter Order": cst.BUTTER_ORDER,
            },
        }

        cst_text = ""
        for gname, gdata in groups.items():
            cst_text += f"[{gname}]\n"
            for k, v in gdata.items():
                cst_text += f"  {k:20} : {v}\n"
            cst_text += "\n"

        # Carica le impostazioni di analisi salvate sul disco per questo soggetto (tramite plotter),
        # altrimenti fa fallback sulle costanti globali correnti.
        loaded_settings = ""
        try:
            loaded_settings = self.plotter.load_analysis_settings()
        except Exception as e:
            print(f"[UI] Errore caricamento settings: {e}")

        display_text = loaded_settings if loaded_settings else cst_text.strip()

        txt_frame  = tk.Frame(st_frame)
        txt_frame.pack(fill='both', expand=True)
        txt_widget = tk.Text(txt_frame, font=("Consolas", 10), bg="#f8f8f8", wrap="none", height=18)
        scrollbar  = tk.Scrollbar(txt_frame, command=txt_widget.yview)
        txt_widget.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        txt_widget.pack(side="left", fill="both", expand=True)
        txt_widget.insert("1.0", display_text)
        txt_widget.config(state="disabled")

def run_plot_curve_comparison(base_dir=None):
    if not base_dir:
        print("\n[1/1] Seleziona cartella sessione (RECORDS/<sessione>)...")
        base_dir = _select_folder("Seleziona cartella sessione (RECORDS/<sessione>)")
    if not base_dir:
        print("Annullato.")
        return

    plotter = ComparisonPlotter(base_dir=base_dir, reset_dir=True)
    results_session, task_payloads = _collect_task_plot_payloads(base_dir)

    if not task_payloads:
        print("[plotter] Nessun task valido trovato per il plot.")
        return

    app = InteractiveCurveComparisonApp(base_dir, plotter, task_payloads)
    app.root.mainloop()

# =============================================================================
# RIEPILOGO STATISTICO E TREND DELLE VARIAZIONI EEG (Opzione 4)
# =============================================================================

def summarize_variation_series(series, time_series):
    """
    Calcola le statistiche descrittive e il trend lineare per una serie di variazione di un biomarcatore.
    """
    from scipy.stats import linregress

    y = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
    x = pd.to_numeric(time_series, errors='coerce').to_numpy(dtype=float)

    valid_mask = np.isfinite(y) & np.isfinite(x)
    n_epochs = int(np.sum(valid_mask))

    if n_epochs < 3:
        return {
            'Biomarker': getattr(series, 'name', ''),
            'Mean': np.nan,
            'Median': np.nan,
            'STD': np.nan,
            'Slope': np.nan,
            'Intercept': np.nan,
            'R': np.nan,
            'P': np.nan,
            'N_epochs': n_epochs,
        }

    y_valid = y[valid_mask]
    x_valid = x[valid_mask]

    mean_val = float(np.mean(y_valid))
    median_val = float(np.median(y_valid))
    std_val = float(np.nanstd(y_valid))

    reg = linregress(x_valid, y_valid)

    return {
        'Biomarker': getattr(series, 'name', ''),
        'Mean': mean_val,
        'Median': median_val,
        'STD': std_val,
        'Slope': float(reg.slope),
        'Intercept': float(reg.intercept),
        'R': float(reg.rvalue),
        'P': float(reg.pvalue),
        'N_epochs': n_epochs,
    }


def run_variation_evaluation():
    """
    Genera due file Excel di riepilogo delle variazioni EEG rispetto alla baseline:
    1. BASE_DIR/coherence_variation_all_metrics.xlsx
    2. BASE_DIR/coherence_variation_selected_metrics.xlsx
    """
    import re

    print("================================================================================")
    print("      RIEPILOGO VARIAZIONI EEG RISPETTO ALLA BASELINE (EXCEL)")
    print("================================================================================")

    results_root = RESULTS_DIR if RESULTS_DIR.exists() and any(d.name.startswith("Sub") for d in RESULTS_DIR.iterdir() if d.is_dir()) else BASE_DIR

    recordings = sorted([
        d for d in os.listdir(results_root)
        if os.path.isdir(results_root / d) and d.startswith("Sub") and d not in IGNORE_RECORDINGS
    ])

    if not recordings:
        print("[WARNING] Nessun soggetto valido trovato.")
        return

    # Selezione autonoma delle metriche vincenti secondo la logica di validazione globale
    selected_metrics_set = set()
    best_csv_candidates = [
        VALIDATION_DIR / "GLOBAL_BEST.xlsx",
        RESULTS_DIR / "GLOBAL_BEST.xlsx",
        BASE_DIR / "GLOBAL_BEST.xlsx",
        VALIDATION_DIR / "coherence_global_best_metric_by_target.csv",
        RESULTS_DIR / "coherence_global_best_metric_by_target.csv",
        BASE_DIR / "coherence_global_best_metric_by_target.csv",
    ]
    for best_csv in best_csv_candidates:
        if best_csv.is_file():
            try:
                if str(best_csv).lower().endswith(('.xlsx', '.xls')):
                    df_best = pd.read_excel(best_csv, sheet_name='FINAL')
                else:
                    df_best = pd.read_csv(best_csv)
                if "EEG_Metric" in df_best.columns:
                    if "Is_Negative_Correlation" in df_best.columns:
                        df_best = df_best[df_best["Is_Negative_Correlation"].astype(str).str.lower() != "true"]

                    target_col = "Target" if "Target" in df_best.columns else ("pm/tsc" if "pm/tsc" in df_best.columns else None)
                    score_cols = [
                        "PRIMARY_Global_Spearman_rho_FisherZ",
                        "PRIMARY_Global_Pearson_r_FisherZ",
                        "Spearman_rho",
                        "Pearson_r",
                    ]
                    score_col = next((c for c in score_cols if c in df_best.columns), None)

                    filtered_metrics = []
                    stress_rows = []
                    for _, row in df_best.iterrows():
                        t_name = str(row[target_col]).strip().lower() if target_col else ""
                        if "msd" in t_name or "stress" in t_name:
                            stress_rows.append(row)
                        else:
                            filtered_metrics.append(str(row["EEG_Metric"]).strip())

                    if stress_rows:
                        if len(stress_rows) > 1 and score_col is not None:
                            best_stress = max(
                                stress_rows,
                                key=lambda r: float(pd.to_numeric(r.get(score_col, -np.inf), errors="coerce"))
                            )
                            filtered_metrics.append(str(best_stress["EEG_Metric"]).strip())
                        else:
                            for r in stress_rows:
                                filtered_metrics.append(str(r["EEG_Metric"]).strip())

                    selected_metrics_set = {m.lower() for m in filtered_metrics if m}
                    print(f"[INFO] Metriche selezionate calcolate autonomamente da VALIDATION: {sorted(selected_metrics_set)}")
                    break
            except Exception as exc:
                print(f"[WARNING] Errore lettura metriche da {best_csv.name}: {exc}")

    all_results_by_subj = {}
    selected_results_by_subj = {}

    def _task_sort_key(task_name):
        match = re.match(r"^(\d+)", str(task_name))
        return int(match.group(1)) if match else 10**9

    for subj in recordings:
        analysis_res_dir = results_root / subj / "TASK_RECORD" / "ANALYSIS_RES"
        if not analysis_res_dir.is_dir():
            continue

        raw_tasks = [
            d for d in os.listdir(analysis_res_dir)
            if os.path.isdir(analysis_res_dir / d) and not d.startswith("0_baseline") and d != "baseline"
        ]
        sorted_tasks = sorted(raw_tasks, key=_task_sort_key)

        subj_all_tasks = {}
        subj_selected_tasks = {}

        for task in sorted_tasks:
            task_dir = analysis_res_dir / task
            metric_subdirs = sorted([
                d for d in task_dir.iterdir()
                if d.is_dir() and d.name not in ("bp", "ratio", "variations")
            ])

            task_seen_biomarkers = set()
            all_rows = []
            sel_rows = []

            for md in metric_subdirs:
                csv_candidates = [
                    f for f in md.glob("*.csv")
                    if not f.stem.endswith("_norm") and "stats" not in f.stem
                ]
                if not csv_candidates:
                    raise FileNotFoundError(
                        f"File CSV non trovato per soggetto '{subj}', task '{task}', path atteso in: {md}"
                    )
                csv_file = csv_candidates[0]
                df_metric = pd.read_csv(csv_file)

                # Asse temporale X: SOLO start_timestamp_rel
                if "start_timestamp_rel" not in df_metric.columns or df_metric["start_timestamp_rel"].dropna().empty:
                    raise ValueError(f"Colonna 'start_timestamp_rel' mancante o non valida nel CSV: {csv_file}")
                t_series = df_metric["start_timestamp_rel"]

                metric_cols = [
                    c for c in df_metric.columns
                    if c.startswith("band.") or c.startswith("ratio.")
                ]

                for col in metric_cols:
                    if col in task_seen_biomarkers:
                        continue
                    task_seen_biomarkers.add(col)

                    series = df_metric[col]
                    series.name = col
                    stats = summarize_variation_series(series, t_series)
                    all_rows.append(stats)
                    if col.strip().lower() in selected_metrics_set:
                        sel_rows.append(stats)

            if all_rows:
                df_all = pd.DataFrame(all_rows).sort_values("Biomarker")
                subj_all_tasks[task] = df_all

            if sel_rows:
                df_sel = pd.DataFrame(sel_rows).sort_values("Biomarker")
                subj_selected_tasks[task] = df_sel

        if subj_all_tasks:
            all_results_by_subj[subj] = subj_all_tasks
        if subj_selected_tasks:
            selected_results_by_subj[subj] = subj_selected_tasks

    out_dir = RESULTS_DIR / "var_resume"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_excel_report(data_by_subj, file_path):
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            for subj in sorted(data_by_subj.keys()):
                tasks_dict = data_by_subj[subj]
                sheet_name = str(subj)[:31]
                start_row = 0
                for task_name, df_table in tasks_dict.items():
                    title_df = pd.DataFrame([[f"Task: {task_name}"]])
                    title_df.to_excel(
                        writer,
                        sheet_name=sheet_name,
                        startrow=start_row,
                        index=False,
                        header=False
                    )
                    start_row += 1
                    df_table.to_excel(
                        writer,
                        sheet_name=sheet_name,
                        startrow=start_row,
                        index=False,
                        header=True
                    )
                    start_row += len(df_table) + 2

    all_file = out_dir / "coherence_variation_all_metrics.xlsx"
    selected_file = out_dir / "coherence_variation_selected_metrics.xlsx"

    _write_excel_report(all_results_by_subj, all_file)
    _write_excel_report(selected_results_by_subj, selected_file)

    print(f"\n[OK] Report tutte le metriche salvato in: {all_file}")
    print(f"[OK] Report metriche selezionate salvato in: {selected_file}")


# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Analisi statistica singolo soggetto")
    parser.add_argument(
        "--mode", default=None,
        choices=["1","2","3","4","5"],
    )
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  ANALISI STATISTICA E VALIDAZIONE")
    print("=" * 60)

    mode_alias = {
        "exit": "0"
    }

    while True:
        if not args.non_interactive:
            print("\nOperazioni disponibili:")
            print("  1 -- Visualizza curve di confronto")
            print("  2 -- Valutazione di coerenza per soggetto")
            print("  3 -- Aggregazione globale e best-1 finali")
            print("  4 -- Riepilogo variazioni EEG (Excel all & selected)")
            print("  5 -- Esegui coerenza soggetto (2) + aggregazione globale (3)")
            print("  0 -- Esci\n")

        if args.mode:
            scelta = args.mode.strip().lower()
            args.mode = None
        else:
            if args.non_interactive: break
            scelta = input("Scegli operazione [default 1]: ").strip().lower() or "1"

        scelta = mode_alias.get(scelta, scelta)
        if scelta == '0':
            print("Uscita..."); break

        if scelta not in ('1', '2', '3', '4', '5'):
            print("Scelta non valida."); continue

        if scelta == '1':
            base_dir = args.base_dir
            if not base_dir:
                print("\n[OPZIONE 1] Seleziona la cartella di una sessione in RECORDS (es. RECORDS/Subject1)...")
                base_dir = _select_folder("Seleziona cartella sessione (RECORDS)")
            
            if not base_dir:
                print("Selezione annullata, ritorno al menu."); continue

            if args.non_interactive:
                print("  [SKIP] Opzione 1 non supportata in --non-interactive")
            else:
                run_plot_curve_comparison(base_dir)
        elif scelta == '2':
            run_coherence_evaluation()
        elif scelta == '3':
            run_global_metric_ranking()
        elif scelta == '4':
            run_variation_evaluation()
        elif scelta == '5':
            run_coherence_evaluation()
            run_global_metric_ranking()

        if args.non_interactive:
            break

    print("\nFatto.")


if __name__ == "__main__":
    main()
