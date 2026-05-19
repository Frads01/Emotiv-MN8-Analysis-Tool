"""
inference.py — Inferenza EEG su file EDF / CSV da Emotiv MN8.

Reti supportate: TSception, EEG-Deformer.

Flusso operativo:
1) seleziona il file EEG e il relativo *_intervalMarker.csv nella stessa cartella;
2) estrae i segmenti task dai marker (escludendo gli intervalli intermedi);
3) concatena i task, applica solo filtro (bandpass + notch),
   poi risplitta nei singoli task preprocessati;
4) esegue inferenza per task con checkpoint PyTorch (.pt);
5) salva i risultati per task in RESULTS/<registrazione>/INFERENCE.

I parametri (dataset, modello) vengono dedotti:
  - prima dal nome del file checkpoint;
  - poi (se mancanti) dal nome della cartella padre.

Formato atteso del segnale:
- Emotiv MN8 con due canali ear-EEG (T7/T8);
- fs target 128 Hz (ricampionamento automatico se necessario);
- EDF: cerca T7/T8 per nome, fallback ai primi due canali;
- CSV/TSV: cerca colonne T7/T8, fallback a prime due colonne numeriche.
"""

# ── Dipendenze standard ───────────────────────────────────────────────────────
import os
import sys
import glob
import argparse
import warnings
import re
import builtins
import traceback
from datetime import datetime, timezone

import scipy.signal
warnings.filterwarnings("ignore")

# ── tkinter (dialog always-on-top) ───────────────────────────────────────────
import tkinter as tk
from tkinter import filedialog, messagebox

# ── Numerica ─────────────────────────────────────────────────────────────────
import numpy as np
from scipy.signal import resample_poly, welch

# ── PyTorch ──────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

# ── Pandas
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# COSTANTI — configurabili
# ─────────────────────────────────────────────────────────────────────────────
FS_ORIGINAL    = 128
WINDOW_SEC     = 4.0
STEP_SEC       = 4.0
WINDOW_SAMPLES = int(WINDOW_SEC * FS_ORIGINAL)   # 512
STEP_SAMPLES   = int(STEP_SEC   * FS_ORIGINAL)   # 128
INPUT_SIZE     = (1, 2, WINDOW_SAMPLES)

def update_constants(win_sec):
    global WINDOW_SEC, WINDOW_SAMPLES, STEP_SAMPLES, INPUT_SIZE
    WINDOW_SEC     = float(win_sec)
    WINDOW_SAMPLES = int(WINDOW_SEC * FS_ORIGINAL)
    STEP_SAMPLES   = int(STEP_SEC   * FS_ORIGINAL)
    INPUT_SIZE     = (1, 2, WINDOW_SAMPLES)
    print(f"[CONFIG] Finestra impostata a {WINDOW_SEC}s ({WINDOW_SAMPLES} campioni)")

STEW_LABELS_2 = {0: 'Relaxed', 1: 'MWL'}
STEW_LABELS_3 = {0: 'Relaxed', 1: 'NormalWL', 2: 'HighWL'}
STEW_LABELS_4 = {0: 'Relaxed', 1: 'NormalWL', 2: 'ModerateWL', 3: 'HighWL'}
SAM40_LABELS = {0: 'Relax',   1: 'Stress'}

def get_label_map(dataset, num_classes):
    if dataset == 'sam40':
        return SAM40_LABELS
    if dataset == 'stew':
        if num_classes == 2:
            return STEW_LABELS_2
        elif num_classes == 4:
            return STEW_LABELS_4
        return STEW_LABELS_3
    return {i: f"Class_{i}" for i in range(num_classes)}

BANDS = {
    'theta': (4,   8),
    'alpha': (8,  12),
    'betaL': (12, 16),
    'betaH': (16, 25),
    'beta':  (12, 25),
}

CUDA = torch.cuda.is_available()

_ORIGINAL_PRINT = builtins.print


def configure_output():
    """Configura output console minimo: mostra solo save CSV e abort."""
    def _filtered_print(*args, **kwargs):
        msg = " ".join(str(a) for a in args)
        if "[SAVE]" in msg or "[ABORT]" in msg:
            _ORIGINAL_PRINT(*args, **kwargs)

    builtins.print = _filtered_print

# ─────────────────────────────────────────────────────────────────────────────
# MODELLI — fedeli al notebook (struttura invariata)
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()
    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def cnn_block(self, in_chan, kernel_size, dp):
        return nn.Sequential(
            nn.Dropout(p=dp),
            nn.Conv1d(in_channels=in_chan, out_channels=in_chan,
                      kernel_size=kernel_size, padding=self.get_padding_1D(kernel=kernel_size)),
            nn.BatchNorm1d(in_chan),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, in_chan, fine_grained_kernel=11, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for i in range(depth):
            dim = int(dim * 0.5)
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout),
                self.cnn_block(in_chan=in_chan, kernel_size=fine_grained_kernel, dp=dropout)
            ]))
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
    def forward(self, x):
        dense_feature = []
        for attn, ff, cnn in self.layers:
            x_cg = self.pool(x)
            x_cg = attn(x_cg) + x_cg
            x_fg = cnn(x)
            x_info = self.get_info(x_fg)
            dense_feature.append(x_info)
            x = ff(x_cg) + x_fg
        x_dense = torch.cat(dense_feature, dim=-1)
        x = x.view(x.size(0), -1)
        emd = torch.cat((x, x_dense), dim=-1)
        return emd
    def get_info(self, x):
        return torch.log(torch.mean(x.pow(2), dim=-1))
    def get_padding_1D(self, kernel):
        return int(0.5 * (kernel - 1))

class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)
    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super(Conv2dWithConstraint, self).forward(x)

class TSception(nn.Module):
    def conv_block(self, in_chan, out_chan, kernel, step, pool):
        return nn.Sequential(
            nn.Conv2d(in_channels=in_chan, out_channels=out_chan,
                      kernel_size=kernel, stride=step),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool), stride=(1, pool)))

    def __init__(self, num_classes, input_size, sampling_rate, num_T, num_S, hidden, dropout_rate):
        super(TSception, self).__init__()
        self.inception_window = [0.5, 0.25, 0.125]
        self.pool = 8
        self.Tception1 = self.conv_block(1, num_T, (1, int(self.inception_window[0] * sampling_rate)), 1, self.pool)
        self.Tception2 = self.conv_block(1, num_T, (1, int(self.inception_window[1] * sampling_rate)), 1, self.pool)
        self.Tception3 = self.conv_block(1, num_T, (1, int(self.inception_window[2] * sampling_rate)), 1, self.pool)
        self.Sception1 = self.conv_block(num_T, num_S, (int(input_size[1]), 1), 1, int(self.pool * 0.25))
        self.Sception2 = self.conv_block(num_T, num_S, (int(input_size[1] * 0.5), 1), (int(input_size[1] * 0.5), 1), int(self.pool * 0.25))
        self.fusion_layer = self.conv_block(num_S, num_S, (3, 1), 1, 4)
        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_s = nn.BatchNorm2d(num_S)
        self.BN_fusion = nn.BatchNorm2d(num_S)

        self.fc = nn.Sequential(
            nn.Linear(num_S, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)
        z = self.Sception1(out)
        out_ = z
        z = self.Sception2(out)
        out_ = torch.cat((out_, z), dim=2)
        out = self.BN_s(out_)
        out = self.fusion_layer(out)
        out = self.BN_fusion(out)
        out = torch.squeeze(torch.mean(out, dim=-1), dim=-1)
        out = self.fc(out)
        return out

class EEGDeformer(nn.Module):
    def cnn_block(self, out_chan, kernel_size, num_chan):
        return nn.Sequential(
            Conv2dWithConstraint(1, out_chan, kernel_size, padding=self.get_padding(kernel_size[-1]), max_norm=2),
            Conv2dWithConstraint(out_chan, out_chan, (num_chan, 1), padding=0, max_norm=2),
            nn.BatchNorm2d(out_chan),
            nn.ELU(),
            nn.MaxPool2d((1, 2), stride=(1, 2))
        )
    def __init__(self, *, num_chan, num_time, temporal_kernel, num_kernel=64, num_classes, depth=4, heads=16, mlp_dim=16, dim_head=16, dropout=0.):
        super().__init__()
        self.cnn_encoder = self.cnn_block(out_chan=num_kernel, kernel_size=(1, temporal_kernel), num_chan=num_chan)
        dim = int(0.5 * num_time)
        self.to_patch_embedding = Rearrange('b k c f -> b k (c f)')
        self.pos_embedding = nn.Parameter(torch.randn(1, num_kernel, dim))
        self.transformer = Transformer(dim=dim, depth=depth, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim, dropout=dropout, in_chan=num_kernel, fine_grained_kernel=temporal_kernel)
        L = self.get_hidden_size(input_size=dim, num_layer=depth)
        out_size = int(num_kernel * L[-1]) + int(num_kernel * depth)
        self.mlp_head = nn.Sequential(nn.Linear(out_size, num_classes))
    def forward(self, eeg):
        if eeg.dim() == 4:
            eeg = eeg.squeeze(1)
        eeg = torch.unsqueeze(eeg, dim=1)
        x = self.cnn_encoder(eeg)
        x = self.to_patch_embedding(x)
        b, n, _ = x.shape
        x += self.pos_embedding
        x = self.transformer(x)
        return self.mlp_head(x)
    def get_padding(self, kernel):
        return (0, int(0.5 * (kernel - 1)))
    def get_hidden_size(self, input_size, num_layer):
        return [int(input_size * (0.5 ** i)) for i in range(num_layer + 1)]


# ─────────────────────────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def standardize_raw_data(data: np.ndarray) -> np.ndarray:
    data = data.copy().astype(np.float32)
    for ch in range(data.shape[0]):
        mu = np.mean(data[ch])
        sd = np.std(data[ch])
        if sd < 1e-8:
            sd = 1.0
        data[ch] = (data[ch] - mu) / sd
    return data

def get_model(model_name: str, num_classes: int,
              input_size: tuple, hp: dict) -> nn.Module:
    if model_name in ('TSception', 'tsception'):
        return TSception(num_classes, input_size, FS_ORIGINAL,
                         hp.get('num_T', 15), hp.get('num_S', 6),
                         hp.get('hidden', 32), hp.get('dropout', 0.5))
    elif model_name in ('EEGDeformer', 'eegdeformer', 'eeg-deformer', 'Deformer'):
        return EEGDeformer(
            num_chan=input_size[1],
            num_time=input_size[2],
            temporal_kernel=hp.get('temporal_kernel', 13),
            num_kernel=hp.get('num_kernel', 16),
            num_classes=num_classes,
            depth=hp.get('depth', 2),
            heads=hp.get('heads', 4),
            mlp_dim=16,
            dim_head=16,
            dropout=hp.get('dropout', 0.5)
        )
    raise ValueError(f'Modello non riconosciuto: {model_name} '
                     f'(supportati: TSception, EEGDeformer)')


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING — identico al notebook
# ─────────────────────────────────────────────────────────────────────────────


def filter_signal(data: np.ndarray, fs: float = FS_ORIGINAL) -> np.ndarray:
    """
    Applica Bandpass (4-45 Hz) e Notch (50 & 60 Hz).
    data: (n_chan, n_samples)
    """
    nyquist = fs / 2
    # 1. Bandpass 4-45 Hz (Butterworth ordine 3 come da richiesta)
    b_bp, a_bp = scipy.signal.butter(3, [4 / nyquist, 45 / nyquist], btype='band')

    # 2. Notch 50 Hz e 60 Hz (Butterworth ordine 2 bandstop)
    b_notch50, a_notch50 = scipy.signal.butter(2, [49 / nyquist, 51 / nyquist], btype='bandstop')
    b_notch60, a_notch60 = scipy.signal.butter(2, [59 / nyquist, 61 / nyquist], btype='bandstop')

    filtered = np.zeros_like(data)
    for ch in range(data.shape[0]):
        # Notch 50
        temp = scipy.signal.filtfilt(b_notch50, a_notch50, data[ch])
        # Notch 60
        temp = scipy.signal.filtfilt(b_notch60, a_notch60, temp)
        # Bandpass
        filtered[ch] = scipy.signal.filtfilt(b_bp, a_bp, temp)

    return filtered


def sliding_window(data: np.ndarray, pad_last: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    data: (n_chan, n_samples) → (n_windows, 1, n_chan, WINDOW_SAMPLES)
    Ritorna anche una maschera booleana: True = finestra completa, False = paddato.
    """
    windows, start = [], 0
    while start + WINDOW_SAMPLES <= data.shape[1]:
        windows.append(data[:, start:start + WINDOW_SAMPLES])
        start += STEP_SAMPLES

    is_partial = []
    for _ in windows:
        is_partial.append(False)

    # ── Frammento finale parziale ──────────────────────────────────────────────
    if pad_last and start < data.shape[1]:
        partial = data[:, start:]
        n_pad   = WINDOW_SAMPLES - partial.shape[1]

        # 'reflect' se ho abbastanza campioni, altrimenti replica l'ultimo ('edge')
        mode   = 'reflect' if partial.shape[1] > 1 else 'edge'
        padded = np.pad(partial, ((0, 0), (0, n_pad)), mode=mode)

        windows.append(padded)
        is_partial.append(True)

    if not windows:
        empty_w    = np.empty((0, 1, 2, WINDOW_SAMPLES), dtype=np.float32)
        empty_mask = np.empty((0,), dtype=bool)
        return empty_w, empty_mask

    arr  = np.array(windows, dtype=np.float32)[:, np.newaxis, :, :]
    mask = np.array(is_partial, dtype=bool)
    return arr, mask


def extract_features(windows: np.ndarray, fs: int = FS_ORIGINAL) -> np.ndarray:
    """Feature bandpower + Hjorth + asimmetria — identiche al notebook."""
    N, _, n_chan, T = windows.shape
    n_bands = len(BANDS)
    n_features = (n_chan * (n_bands + 2)) + n_bands
    feats = np.zeros((N, n_features), dtype=np.float32)
    nperseg = min(T, fs)

    for i in range(N):
        ch_powers = []
        for ch in range(n_chan):
            sig = windows[i, 0, ch, :]
            freqs, psd = welch(sig, fs=fs, nperseg=nperseg)
            total_power = np.sum(psd[(freqs >= 4) & (freqs <= 45)])
            if total_power == 0:
                total_power = 1.0

            band_powers = []
            for lo, hi in BANDS.values():
                mask = (freqs >= lo) & (freqs < hi)
                rel_power = np.sum(psd[mask]) / total_power
                band_powers.append(rel_power)
            ch_powers.append(band_powers)

            dy  = np.diff(sig)
            ddy = np.diff(dy)
            var_y   = np.var(sig) or 1.0
            var_dy  = np.var(dy)  or 1.0
            var_ddy = np.var(ddy) or 1.0
            mobility   = np.sqrt(var_dy / var_y)
            complexity = np.sqrt(var_ddy / var_dy) / mobility

            base_idx = ch * (n_bands + 2)
            feats[i, base_idx:base_idx + n_bands] = np.log1p(band_powers)
            feats[i, base_idx + n_bands]     = mobility
            feats[i, base_idx + n_bands + 1] = complexity

        offset = n_chan * (n_bands + 2)
        for b in range(n_bands):
            feats[i, offset + b] = (np.log1p(ch_powers[0][b]) -
                                    np.log1p(ch_powers[1][b]))
    return feats


# ─────────────────────────────────────────────────────────────────────────────
# LETTURA FILE EDF / CSV
# ─────────────────────────────────────────────────────────────────────────────

def _resample_if_needed(data: np.ndarray, fs_in: float) -> np.ndarray:
    """Ricampiona a FS_ORIGINAL se necessario."""
    if abs(fs_in - FS_ORIGINAL) < 1:
        return data
    print(f"  [INFO] Ricampionamento {fs_in:.1f} Hz → {FS_ORIGINAL} Hz …")
    from math import gcd
    g = gcd(int(fs_in), FS_ORIGINAL)
    up   = FS_ORIGINAL // g
    down = int(fs_in)  // g
    resampled = np.zeros(
        (data.shape[0], int(data.shape[1] * up / down)), dtype=np.float32)
    for ch in range(data.shape[0]):
        resampled[ch] = resample_poly(data[ch], up, down).astype(np.float32)
    return resampled


def load_edf(path: str) -> np.ndarray:
    """
    Carica un file EDF da Emotiv MN8.
    Cerca i canali T7 / T8; altrimenti usa i primi due canali disponibili.
    Ritorna (2, n_samples) float32.
    """
    try:
        import mne
    except ImportError:
        sys.exit("Errore: 'mne' non installato. Esegui:  pip install mne")

    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    fs  = raw.info['sfreq']
    ch_names_lower = [c.lower() for c in raw.ch_names]

    # Cerca T7 / T8 (nomi Emotiv possono avere prefissi come "EEG T7" o "AF3")
    t7_idx = next((i for i, n in enumerate(ch_names_lower)
                   if 't7' in n), None)
    t8_idx = next((i for i, n in enumerate(ch_names_lower)
                   if 't8' in n), None)

    if t7_idx is None or t8_idx is None:
        print(f"  [WARN] Canali T7/T8 non trovati. "
              f"Canali disponibili: {raw.ch_names}")
        print("  [INFO] Uso i primi due canali.")
        t7_idx, t8_idx = 0, 1

    data = raw.get_data(picks=[t7_idx, t8_idx]).astype(np.float32)
    data = _resample_if_needed(data, fs)
    print(f"  [EDF] {os.path.basename(path)} | "
          f"canali: [{raw.ch_names[t7_idx]}, {raw.ch_names[t8_idx]}] | "
          f"campioni: {data.shape[1]} ({data.shape[1]/FS_ORIGINAL:.1f}s)")
    return data


def load_csv(path: str) -> np.ndarray:
    """
    Carica un file CSV da Emotiv MN8.
    Cerca colonne "T7" e "T8" (case-insensitive); altrimenti usa le prime
    due colonne numeriche.
    Ritorna (2, n_samples) float32.
    """
    import pandas as pd

    df = pd.read_csv(path, header=1)
    # Prova a trovare T7 / T8
    cols_lower = {c.lower(): c for c in df.columns}
    t7_col = next((cols_lower[k] for k in cols_lower if 't7' in k), None)
    t8_col = next((cols_lower[k] for k in cols_lower if 't8' in k), None)

    if t7_col and t8_col:
        data = df[[t7_col, t8_col]].to_numpy(dtype=np.float32).T
        print(f"  [CSV] Colonne usate: [{t7_col}, {t8_col}]")
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            sys.exit("Errore: CSV non contiene almeno 2 colonne numeriche.")
        print(f"  [WARN] Colonne T7/T8 non trovate. "
              f"Uso: [{numeric_cols[0]}, {numeric_cols[1]}]")
        data = df[numeric_cols[:2]].to_numpy(dtype=np.float32).T

    # Gestione frequenza: cerca colonna 'Timestamp' o 'time' per calcolarla
    fs_in = FS_ORIGINAL
    time_col = next((cols_lower[k] for k in cols_lower
                     if k in ('timestamp', 'time', 'times', 't')), None)
    if time_col is not None:
        times = df[time_col].to_numpy(dtype=np.float64)
        diffs = np.diff(times)
        med_dt = np.median(diffs)
        if med_dt > 0:
            fs_in = 1.0 / med_dt
            print(f"  [CSV] Frequenza stimata dalla colonna '{time_col}': "
                  f"{fs_in:.2f} Hz")

    data = _resample_if_needed(data, fs_in)
    print(f"  [CSV] {os.path.basename(path)} | campioni: {data.shape[1]} "
          f"({data.shape[1]/FS_ORIGINAL:.1f}s)")
    return data


def load_signal(path: str) -> np.ndarray:
    """Dispatcher EDF / CSV."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.edf':
        return load_edf(path)
    elif ext in ('.csv', '.tsv'):
        return load_csv(path)
    else:
        sys.exit(f"Formato non supportato: {ext}  (usare .edf o .csv)")


def find_interval_marker_file(eeg_path: str) -> str:
    """Trova il file *_intervalMarker.csv nella stessa cartella del file EEG."""
    base_dir = os.path.dirname(eeg_path)
    marker_files = sorted(glob.glob(os.path.join(base_dir, "*_intervalMarker.csv")))
    if not marker_files:
        return ""

    eeg_base = os.path.splitext(os.path.basename(eeg_path))[0].lower()
    for marker in marker_files:
        marker_name = os.path.basename(marker).lower()
        if eeg_base in marker_name:
            return marker

    if len(marker_files) > 1:
        print("  [WARN] Trovati più file _intervalMarker.csv. Uso il primo in ordine alfabetico.")
    return marker_files[0]


def _edf_start_unix(path: str):
    """Restituisce timestamp UNIX di inizio EDF, se disponibile."""
    try:
        import mne
        raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
        meas_date = raw.info.get('meas_date')
        if meas_date is None:
            return None
        if isinstance(meas_date, tuple):
            sec, usec = meas_date
            return float(sec) + (float(usec) / 1_000_000.0)
        if isinstance(meas_date, datetime):
            if meas_date.tzinfo is None:
                meas_date = meas_date.replace(tzinfo=timezone.utc)
            return meas_date.timestamp()
        return None
    except Exception:
        return None


def _recording_start_unix_from_marker(marker_path: str):
    """Stima l'inizio registrazione UNIX usando timestamp-latency del marker."""
    try:
        df = pd.read_csv(marker_path)
        if 'timestamp' not in df.columns or 'latency' not in df.columns:
            return None
        ts = np.asarray(pd.to_numeric(df['timestamp'], errors='coerce'), dtype=np.float64)
        lat = np.asarray(pd.to_numeric(df['latency'], errors='coerce'), dtype=np.float64)
        valid = np.isfinite(ts) & np.isfinite(lat)
        if not np.any(valid):
            return None
        return float(np.nanmedian(ts[valid] - lat[valid]))
    except Exception:
        return None


def load_valid_intervals(marker_path: str, eeg_path: str, total_samples: int, fs: int = FS_ORIGINAL):
    """
    Legge i task validi da *_intervalMarker.csv.

    Restituisce una lista di dict con:
    - task_index, task_label
    - start_sec, end_sec (clippati dentro la durata del segnale)

    Note:
    - richiede le colonne latency e duration;
    - se disponibile timestamp (EDF), applica riallineamento automatico
      quando rileva offset vicino a ~3600s;
    - se trova sovrapposizioni tra task, solleva ValueError.
    """
    if not os.path.exists(marker_path):
        return []

    df = pd.read_csv(marker_path)
    required = {'latency', 'duration'}
    if not required.issubset(set(df.columns)):
        print(f"  [WARN] Marker senza colonne richieste {required}: {marker_path}")
        return []

    lat = np.asarray(pd.to_numeric(df['latency'], errors='coerce'), dtype=np.float64)
    dur = np.asarray(pd.to_numeric(df['duration'], errors='coerce'), dtype=np.float64)

    starts = lat.copy()
    ext = os.path.splitext(eeg_path)[1].lower()

    # Per EDF, preferiamo latenza da timestamp assoluto se disponibile, con correzione timezone.
    if ext == '.edf' and 'timestamp' in df.columns:
        rec_start_unix = _edf_start_unix(eeg_path)
        ts = np.asarray(pd.to_numeric(df['timestamp'], errors='coerce'), dtype=np.float64)
        valid = np.isfinite(ts) & np.isfinite(lat)
        if rec_start_unix is not None and np.any(valid):
            ts_lat = ts - rec_start_unix
            delta = ts_lat - lat
            delta_med = np.nanmedian(delta[valid])
            if np.isfinite(delta_med) and abs(abs(delta_med) - 3600.0) <= 180.0:
                print(f"  [INFO] Riallineamento marker EDF applicato (offset ~{delta_med:.1f}s)")
                ts_lat = ts_lat - delta_med
            starts = np.where(np.isfinite(ts_lat), ts_lat, starts)

    total_sec = total_samples / float(fs)
    task_col = None
    for candidate in ("type", "task", "label", "name"):
        if candidate in df.columns:
            task_col = candidate
            break

    tasks = []
    for row_idx, (s, d) in enumerate(zip(starts, dur)):
        if not (np.isfinite(s) and np.isfinite(d)):
            continue
        if d <= 0:
            continue
        start_sec = max(0.0, float(s))
        end_sec = min(total_sec, float(s + d))
        if end_sec <= start_sec:
            continue
        raw_label = f"task{len(tasks) + 1}"
        if task_col is not None:
            val = str(df.iloc[row_idx][task_col]).strip()
            if val and val.lower() != 'nan':
                raw_label = val
        tasks.append({
            'task_index': len(tasks) + 1,
            'task_label': raw_label,
            'start_sec': start_sec,
            'end_sec': end_sec,
        })

    # Se i marker si sovrappongono, fermiamo il flusso (input non coerente).
    sorted_tasks = sorted(tasks, key=lambda t: t['start_sec'])
    for i in range(1, len(sorted_tasks)):
        prev = sorted_tasks[i - 1]
        cur = sorted_tasks[i]
        if cur['start_sec'] < prev['end_sec']:
            raise ValueError(
                "Marker sovrapposti rilevati: "
                f"task '{prev['task_label']}' ({prev['start_sec']:.3f}-{prev['end_sec']:.3f}s) "
                f"e task '{cur['task_label']}' ({cur['start_sec']:.3f}-{cur['end_sec']:.3f}s)."
            )

    print(f"  [INFO] Task validi dal marker: {len(tasks)}")
    return tasks


def extract_interval_segment(data: np.ndarray, start_sec: float, end_sec: float, fs: int = FS_ORIGINAL) -> np.ndarray:
    """Estrae un singolo segmento [start_sec, end_sec] dal segnale (n_chan, n_samples)."""
    n_samples = data.shape[1]
    i0 = max(0, int(round(start_sec * fs)))
    i1 = min(n_samples, int(round(end_sec * fs)))
    if i1 <= i0:
        return np.empty((data.shape[0], 0), dtype=np.float32)
    return data[:, i0:i1].astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# CARICAMENTO CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

def _dataset_from_path(ckpt_path: str) -> str:
    """
    Inferisce il dataset (sam40 / stew) dal percorso del checkpoint.
    Cerca le stringhe 'sam40' e 'stew' (case-insensitive) nella path.
    """
    p = ckpt_path.lower()
    if 'sam40' in p:
        return 'sam40'
    if 'stew' in p:
        return 'stew'
    return 'unknown'


def _model_from_path(ckpt_path: str) -> str:
    """Inferisce il nome del modello dal percorso del checkpoint."""
    p = ckpt_path.lower()
    if 'tsception' in p:
        return 'TSception'
    if 'eegdeformer' in p or 'eeg-deformer' in p or 'eeg_deformer' in p or 'deformer' in p:
        return 'EEGDeformer'
    return 'unknown'


def load_pytorch_checkpoint(ckpt_path: str):
    """
    Carica un checkpoint .pt e ricrea il modello.
    Il checkpoint è un dict con chiavi: model_state, model_name, hp, fold,
    accuracy, macro_f1, stopped_epoch  (formato salvato da train_fold).
    """
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model_name  = ckpt.get('model_name',  _model_from_path(ckpt_path))
    hp          = ckpt.get('hp',          {})
    dataset     = _dataset_from_path(ckpt_path)

    # Prova a dedurre num_classes dal peso dell'ultimo layer se presente
    state_dict = ckpt['state_dict']
    num_classes = 2 if dataset == 'sam40' else 3
    for k in reversed(list(state_dict.keys())):
        if 'weight' in k and state_dict[k].ndim == 2:
            num_classes = state_dict[k].shape[0]
            break

    model = get_model(model_name, num_classes, INPUT_SIZE, hp)
    model.load_state_dict(state_dict)
    model.eval()
    if CUDA:
        model = model.cuda()

    meta = {
        'model_name':  model_name,
        'dataset':     dataset,
        'num_classes': num_classes,
        'hp':          hp,
        'fold':        ckpt.get('fold', '?'),
        'accuracy':    ckpt.get('accuracy', None),
        'macro_f1':    ckpt.get('macro_f1', None),
    }
    return model, meta



# ─────────────────────────────────────────────────────────────────────────────
# INFERENZA
# ─────────────────────────────────────────────────────────────────────────────

def infer_pytorch(model: nn.Module, windows: np.ndarray, return_probs: bool = False) -> np.ndarray:
    """Esegue l'inferenza su tutti i windows e restituisce le predizioni o le probabilità."""
    model.eval()
    all_outputs = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            xb = torch.from_numpy(windows[i:i + batch_size]).float()
            if CUDA:
                xb = xb.cuda()
            out = model(xb)
            if return_probs:
                # Softmax per ottenere le probabilità
                probs = torch.softmax(out, dim=1).cpu().numpy()
                all_outputs.append(probs)
            else:
                pred = torch.argmax(out, dim=1).cpu().numpy()
                all_outputs.append(pred)
    return np.concatenate(all_outputs)



def majority_vote(preds: np.ndarray) -> int:
    """Restituisce la classe con il maggior numero di voti."""
    counts = np.bincount(preds)
    return int(np.argmax(counts))


def print_result(meta: dict, preds: np.ndarray):
    """Stampa il risultato dell'inferenza in modo leggibile."""
    num_classes = meta['num_classes']
    label_map = get_label_map(meta['dataset'], num_classes)

    # Distribuzione predizioni
    counts = np.bincount(preds, minlength=num_classes)
    total  = len(preds)
    vote   = majority_vote(preds)
    label  = label_map.get(vote, str(vote))

    border = "─" * 60
    print(f"\n{border}")
    print(f"  Modello  : {meta['model_name']}")
    print(f"  Dataset  : {meta['dataset'].upper()}  "
          f"({num_classes} classi)")
    if meta['accuracy'] is not None:
        acc_str = f"{meta['accuracy']:.3f}" if meta['accuracy'] is not None else "N/A"
        f1_str = f"{meta['macro_f1']:.3f}" if meta['macro_f1'] is not None else "N/A"
        print(f"  Acc training: {acc_str}   F1: {f1_str}")
    print(f"  Finestre processate: {total}")
    print(f"  Distribuzione voti:")
    for cls_idx, cls_name in label_map.items():
        bar = "█" * int(30 * counts[cls_idx] / max(total, 1))
        print(f"    [{cls_idx}] {cls_name:<10} : {counts[cls_idx]:4d}  {bar}")
    print(f"\n  ► Predizione finale (majority vote): "
          f"[{vote}] {label.upper()}")
    print(border)


# ─────────────────────────────────────────────────────────────────────────────
# RACCOLTA CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────

import ast

def _get_best_hparams(ckpt_dir: str):
    """
    Legge loso_results_*.csv dalla cartella dei pesi
    e restituisce un dizionario {(dataset, model): hparams_dict}.
    """
    best_hp = {}
    csv_files = glob.glob(os.path.join(ckpt_dir, '**', 'loso_results_*.csv'), recursive=True)
    
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            if 'model' not in df.columns or 'acc_mean' not in df.columns:
                continue
            
            for model_name in df['model'].unique():
                model_df = df[df['model'] == model_name]
                if model_df.empty:
                    continue
                    
                best_idx = model_df['acc_mean'].idxmax()
                row = model_df.loc[best_idx]
                
                ds = str(row.get('dataset', 'unknown')).lower()
                if ds == 'unknown':
                    ds_match = _dataset_from_path(csv_path)
                    ds = ds_match if ds_match != 'unknown' else 'sam40'
                    
                mod_norm = model_name.replace('tsception', 'TSception') \
                                     .replace('eegdeformer', 'EEGDeformer') \
                                     .replace('eeg-deformer', 'EEGDeformer') \
                                     .replace('eeg_deformer', 'EEGDeformer') \
                                     .replace('Deformer', 'EEGDeformer')
                
                if mod_norm not in ('TSception', 'EEGDeformer'):
                    continue
                    
                hp = {}
                if 'best_hp' in row and pd.notna(row['best_hp']):
                    try:
                        hp = ast.literal_eval(str(row['best_hp']))
                    except:
                        pass
                
                if not hp:
                    hp = {k: v for k, v in row.to_dict().items() if k not in [
                        'model', 'dataset', 'acc_mean', 'acc_std', 'f1_mean', 'f1_std', 'eval_scheme', 'n_folds_done', 'n_subjects',
                        'run_id', 'fold1_acc', 'fold2_acc', 'fold3_acc', 'fold4_acc',
                        'fold5_acc', 'fold6_acc', 'fold7_acc', 'fold8_acc', 'fold1_f1',
                        'fold2_f1', 'fold3_f1', 'fold4_f1', 'fold5_f1', 'fold6_f1',
                        'fold7_f1', 'fold8_f1', 'best_hp', 'cm_global'
                    ] and pd.notna(v)}
                
                best_hp[(ds, mod_norm)] = hp
        except Exception as e:
            _ORIGINAL_PRINT(f"  [ERROR] Errore lettura {csv_path}: {e}")
            traceback.print_exc(file=sys.stdout)
    return best_hp


def _matches_hparams(model_meta: dict, best_hp_dict: dict) -> bool:
    """Verifica se i parametri del modello corrispondono a quelli 'best'."""
    ds = model_meta['dataset']
    mod = model_meta['model_name']
    target_hp = best_hp_dict.get((ds, mod))
    if target_hp is None:
        return True # Se non abbiamo info, teniamo tutto

    current_hp = model_meta.get('hp', {})

    # Confronto tollerante (molti hparam nei CSV sono float .0)
    for k, v_target in target_hp.items():
        if k in current_hp:
            v_curr = current_hp[k]
            try:
                if float(v_target) != float(v_curr):
                    return False
            except:
                if str(v_target) != str(v_curr):
                    return False
    return True


def _extract_ds_model(text: str):
    """
    Estrae (dataset, model) da una stringa (nome file o cartella).
    Ritorna (None, None) se non trovati.
    """
    t = text.lower()
    dataset = 'sam40' if 'sam40' in t else ('stew' if 'stew' in t else None)
    model = None
    if 'tsception' in t:
        model = 'TSception'
    elif 'eegdeformer' in t or 'eeg-deformer' in t or 'eeg_deformer' in t or 'deformer' in t:
        model = 'EEGDeformer'
    return dataset, model


def deduce_params_from_path(path: str):
    """
    Deduce dataset e modello dal percorso del checkpoint/cartella.
    Strategia:
      1) Prova dal nome del file (basename senza estensione);
      2) Se mancano valori, prova dal nome della cartella padre immediata.
    Ritorna (dataset, model).
    """
    # 1 — Nome file
    basename = os.path.splitext(os.path.basename(path))[0]
    ds, mod = _extract_ds_model(basename)

    # 2 — Cartella padre (solo per i valori ancora mancanti)
    if not ds or not mod:
        parent_name = os.path.basename(os.path.normpath(path))
        ds2, mod2 = _extract_ds_model(parent_name)
        ds  = ds  or ds2
        mod = mod or mod2

    return ds, mod


def ask_missing_params(dataset, model):
    """Chiede all'utente i parametri mancanti tramite GUI o console."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    if not dataset:
        dataset = messagebox.askquestion("Parametri mancanti", "Il dataset è SAM40?", parent=root)
        dataset = 'sam40' if dataset == 'yes' else 'stew'

    if not model:
        print("\n[?] Modello non rilevato automaticamente.")
        m_idx = input("Scegli modello (1: TSception, 2: EEGDeformer): ")
        model = {'1': 'TSception', '2': 'EEGDeformer'}.get(m_idx, 'TSception')

    root.destroy()
    return dataset, model


def collect_checkpoints(ckpt_dir: str):
    """
    Raccoglie tutti i .pt nella cartella (ricorsiva).
    Filtra i checkpoint mantenendo solo quelli con gli iperparametri migliori
    definiti nei file sweep_results_*.csv.
    Solo TSception e EEGDeformer sono supportati.
    """
    pt_all = sorted(glob.glob(os.path.join(ckpt_dir, '**', '*.pt'), recursive=True))
    # Filtra solo modelli supportati
    pt_all = [p for p in pt_all
              if _model_from_path(p) in ('TSception', 'EEGDeformer')]

    best_hp = _get_best_hparams(ckpt_dir)
    if not best_hp:
        print("  [INFO] Nessun file sweep_results trovato. Uso tutti i checkpoint.")
        return pt_all, []

    print(f"  [INFO] Filtro checkpoint basato su sweep_results...")
    pt_filtered = []
    for p in pt_all:
        try:
            ckpt = torch.load(p, map_location='cpu')
            meta = {
                'model_name': ckpt.get('model_name', _model_from_path(p)),
                'dataset':    _dataset_from_path(p),
                'hp':         ckpt.get('hp', {})
            }
            if _matches_hparams(meta, best_hp):
                pt_filtered.append(p)
        except Exception as e:
            _ORIGINAL_PRINT(f"[ERROR] Errore caricamento .pt {p}:")
            traceback.print_exc(file=sys.stdout)
            pt_filtered.append(p)

    print(f"  [INFO] Checkpoint filtrati: {len(pt_filtered)}/{len(pt_all)} .pt")
    return pt_filtered, []


# ─────────────────────────────────────────────────────────────────────────────
# UI TKINTER
# ─────────────────────────────────────────────────────────────────────────────

def _make_root() -> tk.Tk:
    """Crea una finestra Tk invisibile sempre-in-primo-piano."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    root.lift()
    root.focus_force()
    return root


def ask_eeg_file() -> str:
    """Dialogo di selezione file EEG (EDF o CSV)."""
    root = _make_root()
    path = filedialog.askopenfilename(
        parent=root,
        title="Seleziona il file EEG (Emotiv MN8)",
        filetypes=[
            ("File EEG", "*.edf *.csv *.tsv"),
            ("EDF",      "*.edf"),
            ("CSV",      "*.csv *.tsv"),
            ("Tutti",    "*.*"),
        ])
    root.destroy()
    return path


def ask_checkpoint_dir() -> str:
    """Dialogo di selezione cartella checkpoint."""
    root = _make_root()
    path = filedialog.askdirectory(
        parent=root,
        title="Seleziona la cartella dei checkpoint (checkpoints/)")
    root.destroy()
    return path



# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def save_inference_csv(results, eeg_path):
    """
    Salva un CSV per risultato task/modello in RESULTS/<registrazione>/INFERENCE.

    Filename: inference_results_<dataset>_<model>_<task_label>.csv
    """
    if not results:
        return

    # Ricaviamo la directory di base del file EEG
    session_dir = os.path.dirname(eeg_path)

    # Sostituiamo RECORDS con RESULTS se presente nel path
    norm_path = os.path.normpath(session_dir)
    drive, tail = os.path.splitdrive(norm_path)
    has_root = tail.startswith(os.sep)
    parts = [p for p in tail.split(os.sep) if p]

    base_results_dir = None
    for i, part in enumerate(parts):
        if part.lower() == 'records':
            parts[i] = 'RESULTS'
            mapped_tail = os.path.join(*parts) if parts else ''
            if has_root:
                mapped_tail = os.sep + mapped_tail if mapped_tail else os.sep
            base_results_dir = f"{drive}{mapped_tail}" if drive else mapped_tail
            break

    if base_results_dir is None:
        # Fallback
        record_name = os.path.basename(session_dir)
        base_results_dir = os.path.join(os.getcwd(), "RESULTS", record_name)

    out_dir = os.path.join(base_results_dir, "INFERENCE")

    # Non puliamo la cartella: eventuali file con lo stesso nome verranno sovrascritti.
    os.makedirs(out_dir, exist_ok=True)

    for entry in results:
        dataset = entry['dataset']
        model   = entry['model_name']
        num_classes = entry['num_classes']
        task_idx = entry.get('task_index', 'na')
        task_label_raw = str(entry.get('task_label', f'task{task_idx}')).strip()
        task_label = re.sub(r'[^A-Za-z0-9_-]+', '_', task_label_raw).strip('_') or 'task'

        filename = f"inference_results_{dataset}_{model}_{task_label}.csv"
        out_path = os.path.join(out_dir, filename)

        # Preparazione dati
        preds = entry['preds']
        label_map = get_label_map(dataset, num_classes)
        pred_labels = [label_map.get(int(p), str(p)) for p in preds]
        local_ts = np.arange(len(preds), dtype=np.float64) * STEP_SEC
        timestamp_rel = np.asarray(entry.get('timestamp_sec_global', local_ts), dtype=np.float64)
        # start/end sono riferiti alla timeline locale del task
        start_ts = local_ts
        end_ts = local_ts + WINDOW_SEC
        rec_start_unix = float(entry.get('recording_start_unix', np.nan))
        if np.isfinite(rec_start_unix):
            timestamp_unix = rec_start_unix + timestamp_rel
        else:
            timestamp_unix = np.full(len(preds), np.nan, dtype=np.float64)

        df = pd.DataFrame({
            'window_idx': np.arange(len(preds)),
            'timestamp': timestamp_unix,
            'timestamp_rel': timestamp_rel,
            'start': start_ts,
            'end': end_ts,
            'PREDICTION': preds,
            'LABEL': pred_labels,
        })

        # Formatta solo `timestamp` evitando notazione scientifica; le altre colonne restano numeriche native.
        df_out = df.copy()
        df_out['timestamp'] = df_out['timestamp'].map(
            lambda x: '' if (x is None or not np.isfinite(x)) else f"{float(x):.6f}"
        )
        df_out.to_csv(out_path, index=False)
        print(f"  [SAVE] Risultati salvati in: {os.path.relpath(out_path, os.getcwd())}")

def main():
    """
    Funzione principale per l'inferenza EEG tramite modelli di rete neurale o SVM.
    Esegue il caricamento del file EEG, il preprocessing, l'estrazione delle finestre
    e l'inferenza utilizzando i checkpoint migliori.
    """
    _ORIGINAL_PRINT("[DEBUG] === INIZIO main() ===")
    parser = argparse.ArgumentParser(description="Inferenza EEG — Emotiv MN8")
    parser.add_argument("--window", type=float, default=4.0, help="Durata finestra in secondi (es. 2.0, 3.0)")
    parser.add_argument("--eeg-path", type=str, default=None, help="Percorso file EEG (.edf/.csv/.tsv)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Cartella checkpoint")
    parser.add_argument("--dataset", type=str, default=None, choices=["sam40", "stew"], help="Dataset forzato")
    parser.add_argument("--model", type=str, default=None, choices=["TSception", "EEGDeformer"], help="Modello forzato")
    parser.add_argument("--non-interactive", action="store_true", help="Disabilita richieste GUI/input")
    args, unknown = parser.parse_known_args()
    _ORIGINAL_PRINT(f"[DEBUG] args parsed: non_interactive={args.non_interactive}, eeg_path={args.eeg_path}, checkpoint_dir={args.checkpoint_dir}")

    configure_output()
    _ORIGINAL_PRINT("[DEBUG] configure_output() completato")

    if args.window != 4.0:
        update_constants(args.window)
        _ORIGINAL_PRINT(f"[DEBUG] update_constants({args.window}) completato")

    print("=" * 70)
    print("  Inferenza EEG — Emotiv MN8  |  SAM40 + STEW")
    print("=" * 70)

    # 1 — Selezione file EEG
    _ORIGINAL_PRINT("[DEBUG] [STEP 1] inizio caricamento EEG")
    eeg_path = args.eeg_path if args.eeg_path else ask_eeg_file()
    if not eeg_path:
        _ORIGINAL_PRINT("[DEBUG] [STEP 1] eeg_path vuoto, ritorno")
        print("[ABORT] Nessun file selezionato.")
        return
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] eeg_path={eeg_path}")
    print(f"\n[FILE] {eeg_path}")

    # 2 — Caricamento segnale
    print("\n[STEP 1] Caricamento segnale …")
    _ORIGINAL_PRINT("[DEBUG] [STEP 1] chiamata load_signal()")
    try:
        data = load_signal(eeg_path)            # (2, n_samples)
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] load_signal() completato, data.shape={data.shape}")
    except Exception as e:
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] ERROR in load_signal(): {e}")
        traceback.print_exc(file=sys.__stdout__)
        return

    _ORIGINAL_PRINT("[DEBUG] [STEP 1] ricerca marker")
    marker_path = find_interval_marker_file(eeg_path)
    if not marker_path:
        _ORIGINAL_PRINT("[DEBUG] [STEP 1] marker_path vuoto, ritorno")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Marker non trovato",
                "Nessun file *_intervalMarker.csv trovato nella cartella della registrazione.",
                parent=root)
            root.destroy()
        print("[ABORT] File _intervalMarker.csv non trovato.")
        return

    print(f"  [MARKER] {marker_path}")
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] marker_path={marker_path}")
    rec_start_unix = _edf_start_unix(eeg_path)
    if rec_start_unix is None:
        rec_start_unix = _recording_start_unix_from_marker(marker_path)
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] rec_start_unix={rec_start_unix}")

    try:
        _ORIGINAL_PRINT("[DEBUG] [STEP 1] load_valid_intervals() in corso")
        tasks = load_valid_intervals(marker_path, eeg_path, total_samples=data.shape[1], fs=FS_ORIGINAL)
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] load_valid_intervals() completato, tasks={len(tasks)}")
    except ValueError as exc:
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] ValueError in load_valid_intervals(): {exc}")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror("Marker non validi", str(exc), parent=root)
            root.destroy()
        print(f"[ABORT] {exc}")
        return
    if not tasks:
        _ORIGINAL_PRINT("[DEBUG] [STEP 1] tasks vuoto, ritorno")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Dati insufficienti",
                "Nessun task valido trovato nel file _intervalMarker.csv.",
                parent=root)
            root.destroy()
        print("[ABORT] Nessun task valido per l'inferenza.")
        return

    _ORIGINAL_PRINT("[DEBUG] [STEP 1] estrazione raw_tasks")
    raw_tasks = []
    for task in sorted(tasks, key=lambda t: t['start_sec']):
        seg = extract_interval_segment(data, task['start_sec'], task['end_sec'], fs=FS_ORIGINAL)
        if seg.shape[1] == 0:
            print(
                f"  [WARN] Task {task['task_index']} ({task['task_label']}) vuoto dopo il ritaglio. Skippato."
            )
            continue
        raw_tasks.append({**task, 'segment': seg, 'n_samples': seg.shape[1]})
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 1] raw_tasks={len(raw_tasks)}")

    if not raw_tasks:
        _ORIGINAL_PRINT("[DEBUG] [STEP 1] raw_tasks vuoto, ritorno")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Dati insufficienti",
                "Nessun segmento valido estratto dal file _intervalMarker.csv.",
                parent=root)
            root.destroy()
        print("[ABORT] Nessun segmento valido per l'inferenza.")
        return

    # 3 — Selezione cartella checkpoint
    print("\n[STEP 2] Selezione cartella checkpoint …")
    _ORIGINAL_PRINT("[DEBUG] [STEP 2] inizio selezione checkpoint")
    ckpt_dir = args.checkpoint_dir if args.checkpoint_dir else ask_checkpoint_dir()
    if not ckpt_dir:
        _ORIGINAL_PRINT("[DEBUG] [STEP 2] ckpt_dir vuoto, ritorno")
        print("[ABORT] Nessuna cartella selezionata.")
        return
    print(f"  Cartella: {ckpt_dir}")
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 2] ckpt_dir={ckpt_dir}")

    # --- DEDUZIONE PARAMETRI dal nome file, poi dalla cartella padre ---
    _ORIGINAL_PRINT("[DEBUG] [STEP 2] deduzione parametri")
    ds, mod = deduce_params_from_path(ckpt_dir)
    if args.dataset:
        ds = args.dataset
    if args.model:
        mod = args.model
    if not all([ds, mod]):
        if args.non_interactive:
            ds  = ds  or 'sam40'
            mod = mod or 'TSception'
            print(f"[INFO] Parametri non deducibili completamente: uso default automatici ds={ds}, model={mod}")
        else:
            ds, mod = ask_missing_params(ds, mod)
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 2] parametri: ds={ds}, mod={mod}")

    print(f"\n[CONFIG] Dataset: {ds.upper()} | Modello: {mod} | Finestra: {WINDOW_SEC}s")

    # 4 — Preprocessing su concatenazione dei soli task (esclude gli intervalli intermedi)
    print("\n[STEP 3] Preprocessing …")
    _ORIGINAL_PRINT("[DEBUG] [STEP 3] inizio preprocessing")
    concat_raw = np.concatenate([t['segment'] for t in raw_tasks], axis=1)
    print(
        f"  [PRE] Concatenazione task: {concat_raw.shape[1]} campioni "
        f"({concat_raw.shape[1] / FS_ORIGINAL:.2f}s)"
    )
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 3] concat_raw.shape={concat_raw.shape}")
    print("  [PRE] Applicazione Bandpass (4-45Hz) e Notch (50/60Hz) sulla concatenazione …")
    try:
        concat_pre = filter_signal(concat_raw)
        concat_pre = standardize_raw_data(concat_pre)
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 3] filter_signal() completato, concat_pre.shape={concat_pre.shape}")
    except Exception as e:
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 3] ERROR in filter_signal(): {e}")
        traceback.print_exc(file=sys.__stdout__)
        return

    valid_tasks = []
    cursor = 0
    for task in raw_tasks:
        n = task['n_samples']
        seg_pre = concat_pre[:, cursor:cursor + n]
        cursor += n

        if seg_pre.shape[1] < WINDOW_SAMPLES:
            print(
                f"  [WARN] Task {task['task_index']} ({task['task_label']}) troppo corto: "
                f"{seg_pre.shape[1] / FS_ORIGINAL:.2f}s < finestra {WINDOW_SEC:.2f}s. Skippato."
            )
            continue

        valid_tasks.append({**task, 'segment': seg_pre})
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 3] valid_tasks={len(valid_tasks)}")

    if not valid_tasks:
        _ORIGINAL_PRINT("[DEBUG] [STEP 3] valid_tasks vuoto, ritorno")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Dati insufficienti",
                "Nessun task ha durata sufficiente per creare almeno una finestra.",
                parent=root)
            root.destroy()
        print("[ABORT] Tutti i task sono troppo corti per l'inferenza.")
        return

    # 5 — Raccolta file
    print("\n[STEP 4] Raccolta checkpoint …")
    _ORIGINAL_PRINT("[DEBUG] [STEP 4] collect_checkpoints() in corso")
    pt_files, _ = collect_checkpoints(ckpt_dir)
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 4] collect_checkpoints() completato: pt_files={len(pt_files)}")
    if not pt_files:
        _ORIGINAL_PRINT("[DEBUG] [STEP 4] nessun checkpoint trovato, ritorno")
        if not args.non_interactive:
            root = _make_root()
            messagebox.showerror(
                "Nessun checkpoint",
                f"Nessun file .pt trovato in:\n{ckpt_dir}",
                parent=root)
            root.destroy()
        return
    print(f"  Trovati: {len(pt_files)} .pt")

    # 6 — Usa sempre tutti i checkpoint trovati nella cartella selezionata
    pt_sel = pt_files

    if not pt_sel:
        _ORIGINAL_PRINT("[DEBUG] [STEP 4] nessun modello selezionato, ritorno")
        print("[ABORT] Nessun modello selezionato.")
        return

    # 5 — Inferenza (Ensemble dei Folds), task per task
    print(f"\n[STEP 5] Inferenza su {len(pt_sel)} reti …")
    print(f"  Finestra: {WINDOW_SEC}s | Step: {STEP_SEC}s")
    print(f"  Task validi: {len(valid_tasks)}\n")
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] inizio inferenza, {len(pt_sel)} reti, {len(valid_tasks)} task")

    results_sam40 = []
    results_stew  = []

    # Raggruppiamo i checkpoint per (dataset, model)
    from collections import defaultdict
    pt_groups = defaultdict(list)

    for p in pt_sel:
        pt_groups[(_dataset_from_path(p), _model_from_path(p))].append(p)
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] pt_groups={dict(pt_groups)}")

    def build_entry(ensemble_meta, ds_name, ensemble_preds, task_info):
        num_classes = ensemble_meta['num_classes']
        label_map = get_label_map(ds_name, num_classes)
        vote = majority_vote(ensemble_preds)
        local_ts = np.arange(len(ensemble_preds), dtype=np.float64) * STEP_SEC
        global_ts = task_info['start_sec'] + local_ts
        return {
            **ensemble_meta,
            'vote': vote,
            'label': label_map.get(vote, str(vote)),
            'preds': ensemble_preds,
            'task_index': task_info['task_index'],
            'task_label': task_info['task_label'],
            'task_start_sec': task_info['start_sec'],
            'task_end_sec': task_info['end_sec'],
            'timestamp_sec_local': local_ts,
            'timestamp_sec_global': global_ts,
            'recording_start_unix': rec_start_unix,
        }

    for task_idx, task in enumerate(valid_tasks):
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}/{len(valid_tasks)}: {task['task_label']}")
        print(
            f"\n[TASK {task['task_index']}] {task['task_label']} | "
            f"{task['start_sec']:.2f}s -> {task['end_sec']:.2f}s"
        )

        task_data = task['segment']
        windows, mask = sliding_window(task_data)

        if len(windows) == 0:
            _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}: nessuna finestra, skip")
            print("  [WARN] Nessuna finestra disponibile dopo il preprocessing. Task skippato.")
            continue

        print(f"  [INFO] Finestre task: {len(windows)}")
        _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}: {len(windows)} finestre")

        # — Processamento Reti Neurali —
        for (ds, mod), paths in pt_groups.items():
            _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}: processamento {mod} ({ds.upper()}), {len(paths)} checkpoint")
            print(f"  ▶ {mod} ({ds.upper()}) - {len(paths)} checkpoint")
            all_fold_probs = []
            last_meta = {}
            for fold_idx, ckpt_path in enumerate(paths):
                try:
                    model, meta = load_pytorch_checkpoint(ckpt_path)
                    _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}, {mod} fold {fold_idx+1}/{len(paths)}: caricamento OK")
                    probs = infer_pytorch(model, windows, return_probs=True)
                    all_fold_probs.append(probs)
                    last_meta = meta
                except Exception as exc:
                    _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}, {mod} fold {fold_idx+1}: ERROR")
                    print(f"    [ERROR] Caricamento fold {ckpt_path}: {exc}")
                    traceback.print_exc(file=sys.__stdout__)

            if all_fold_probs:
                _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}, {mod}: ensemble di {len(all_fold_probs)} fold")
                avg_probs = np.mean(all_fold_probs, axis=0)
                ensemble_preds = np.argmax(avg_probs, axis=1)

                ensemble_meta = last_meta.copy()
                print_result(ensemble_meta, ensemble_preds)

                entry = build_entry(ensemble_meta, ds, ensemble_preds, task)
                if ds == 'sam40':
                    results_sam40.append(entry)
                else:
                    results_stew.append(entry)
            else:
                _ORIGINAL_PRINT(f"[DEBUG] [STEP 5] task {task_idx+1}, {mod}: nessun fold caricato")

    # 8 — Riepilogo finale
    _ORIGINAL_PRINT(f"[DEBUG] [STEP 6] riepilogo finale, sam40={len(results_sam40)}, stew={len(results_stew)}")
    print("\n" + "═" * 70)
    print("  RIEPILOGO FINALE")
    print("═" * 70)

    def print_summary(results, dataset_name):
        if not results:
            return
        print(f"\n  [{dataset_name.upper()}]")
        task_ids = sorted(set(r.get('task_index') for r in results))
        for task_id in task_ids:
            task_rows = [r for r in results if r.get('task_index') == task_id]
            if not task_rows:
                continue
            task_label = task_rows[0].get('task_label', f'task{task_id}')
            all_preds = np.concatenate([r['preds'] for r in task_rows])
            ensemble_vote = majority_vote(all_preds)

            # Prendi la mappa dal primo modello del gruppo
            first_entry = task_rows[0]
            label_map = get_label_map(dataset_name, first_entry['num_classes'])

            ensemble_label = label_map.get(ensemble_vote, str(ensemble_vote))
            print(f"\n    Task {task_id} ({task_label}):")
            for r in task_rows:
                print(f"      {r['model_name']:<14}  → {r['label']}")
            print(f"      ★ Combinazione ({len(task_rows)} modelli): "
                  f"[{ensemble_vote}] {ensemble_label.upper()}")

    print_summary(results_sam40, 'sam40')
    print_summary(results_stew,  'stew')
    print("\n" + "═" * 70)

    # 9 — Salvataggio CSV
    print("\n[STEP 7] Salvataggio risultati …")
    _ORIGINAL_PRINT("[DEBUG] [STEP 7] inizio salvataggio CSV")
    save_inference_csv(results_sam40, eeg_path)
    save_inference_csv(results_stew,  eeg_path)
    _ORIGINAL_PRINT("[DEBUG] [STEP 7] salvataggio completato")
    print("\n" + "═" * 70)
    _ORIGINAL_PRINT("[DEBUG] === FINE main() ===")


if __name__ == '__main__':
    try:
        _ORIGINAL_PRINT("[DEBUG] Avvio dello script")
        main()
        _ORIGINAL_PRINT("[DEBUG] Script completato senza eccezioni")
    except SystemExit as e:
        _ORIGINAL_PRINT(f"[DEBUG] SystemExit con codice: {e.code}")
        raise
    except Exception as e:
        _ORIGINAL_PRINT(f"[DEBUG] ECCEZIONE NON GESTITA: {type(e).__name__}: {e}")
        traceback.print_exc(file=sys.__stdout__)
        sys.exit(1)