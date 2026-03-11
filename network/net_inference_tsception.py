"""
Inferenza TSception su file EDF con canali T7/T8.
File standalone — nessuna dipendenza da tsception.py o dataset.py.

Supporta:
    - SAM40: stress binario (Relax / Stress)
    - STEW:  workload 3-class (Relaxed / NormalWL / HighWL)
    - Singolo checkpoint o ensemble di fold LOSO
    - Ensemble uniforme o pesato (es. per macro-F1 di ogni fold)

Dipendenze esterne: mne, torch, numpy, scipy
"""

import os
import numpy as np
import torch
import torch.nn as nn
import mne
from scipy.signal import resample_poly
from math import gcd


# ── Costanti dataset e windowing ──────────────────────────────────────────────

FS_ORIGINAL    = 128
WINDOW_SEC     = 2.0
STEP_SEC       = 1.0
WINDOW_SAMPLES = int(WINDOW_SEC * FS_ORIGINAL)   # 256
STEP_SAMPLES   = int(STEP_SEC   * FS_ORIGINAL)   # 128

SAM40_LABELS = {'Relax': 0, 'Stress': 1}
STEW_LABELS  = {'Relaxed': 0, 'NormalWL': 1, 'HighWL': 2}

LABEL_MAPS = {
    'sam40': SAM40_LABELS,
    'stew':  STEW_LABELS,
}

IDX_TO_CLASS = {
    'sam40': {v: k for k, v in SAM40_LABELS.items()},
    'stew':  {v: k for k, v in STEW_LABELS.items()},
}


# ── Preprocessing segnale ─────────────────────────────────────────────────────

def zscore_per_channel(data):
    """Z-score per canale. data: (2, n_samples) -> (2, n_samples)."""
    mean = data.mean(axis=1, keepdims=True)
    std  = data.std(axis=1, keepdims=True)
    std  = np.where(std < 1e-12, 1.0, std)
    return (data - mean) / std


def sliding_window(data, window_samples=WINDOW_SAMPLES, step_samples=STEP_SAMPLES):
    """data: (2, n_samples) -> (n_windows, 2, window_samples)."""
    n_samples = data.shape[1]
    windows, start = [], 0
    while start + window_samples <= n_samples:
        windows.append(data[:, start:start + window_samples])
        start += step_samples
    return np.array(windows) if windows else np.empty((0, 2, window_samples))


# ── Architettura TSception ────────────────────────────────────────────────────

class TSception(nn.Module):
    """
    TSception adattato per 2 canali (T7=left, T8=right) a 128Hz.
    Ding et al. (2022) - IEEE Transactions on Affective Computing.
    """

    def __init__(self, num_classes, input_size, sampling_rate=128,
                 num_T=15, num_S=6, hidden=32, dropout_rate=0.5):
        super(TSception, self).__init__()
        self.num_channels, self.n_samples = input_size
        self.num_T = num_T
        self.num_S = num_S

        def _odd(x):
            return x if x % 2 == 1 else x + 1

        k1 = _odd(int(sampling_rate * 0.5))
        k2 = _odd(int(sampling_rate * 0.25))
        k3 = _odd(int(sampling_rate * 0.125))

        def _tconv(k):
            return nn.Sequential(
                nn.Conv2d(1, num_T, kernel_size=(1, k), padding=(0, k // 2)),
                nn.BatchNorm2d(num_T), nn.ELU(),
                nn.AvgPool2d(kernel_size=(1, 4)), nn.Dropout(dropout_rate),
            )

        self.temporal_conv1 = _tconv(k1)
        self.temporal_conv2 = _tconv(k2)
        self.temporal_conv3 = _tconv(k3)
        self.bn_temporal    = nn.BatchNorm2d(num_T * 3)

        def _sconv(in_ch, kh):
            return nn.Sequential(
                nn.Conv2d(in_ch, num_S, kernel_size=(kh, 1)),
                nn.BatchNorm2d(num_S), nn.ELU(),
                nn.AvgPool2d(kernel_size=(1, 4)), nn.Dropout(dropout_rate),
            )

        self.spatial_global = _sconv(num_T * 3, self.num_channels)
        self.spatial_left   = _sconv(num_T * 3, 1)
        self.spatial_right  = _sconv(num_T * 3, 1)

        self._fc_input_size = self._get_fc_input_size()
        self.classifier = nn.Sequential(
            nn.Linear(self._fc_input_size, hidden),
            nn.ELU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes),
        )

    def _get_fc_input_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 1, self.num_channels, self.n_samples)
            return self._forward_features(x).shape[1]

    def _forward_features(self, x):
        t1, t2, t3 = self.temporal_conv1(x), self.temporal_conv2(x), self.temporal_conv3(x)
        min_t = min(t1.shape[-1], t2.shape[-1], t3.shape[-1])
        t = self.bn_temporal(torch.cat([t1[..., :min_t], t2[..., :min_t], t3[..., :min_t]], dim=1))
        sg = self.spatial_global(t)
        sa = self.spatial_left(t[:, :, 0:1, :]) - self.spatial_right(t[:, :, 1:2, :])
        return torch.cat([sg.flatten(1), sa.flatten(1)], dim=1)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self._forward_features(x))


# ── Caricamento modello ───────────────────────────────────────────────────────

def load_model(ckpt_path, dataset_type, device=None):
    """Carica un checkpoint .pt e restituisce TSception in modalità eval."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg  = ckpt['config']
    num_classes = ckpt['model_state']['classifier.3.bias'].shape[0]
    print("NUM CLASSES: ", num_classes)

    model = TSception(
        num_classes=num_classes,
        input_size=(2, WINDOW_SAMPLES),
        sampling_rate=FS_ORIGINAL,
        num_T=cfg['num_T'],
        num_S=cfg['num_S'],
        hidden=cfg['hidden'],
        dropout_rate=cfg['dropout'],
    ).to(device)

    model.load_state_dict({k: v.to(device) for k, v in ckpt['model_state'].items()})
    model.eval()
    return model, cfg


def load_ensemble(ckpt_dir, dataset_type, device=None, weights=None):
    """
    Carica tutti i checkpoint .pt in ckpt_dir come ensemble.
    Filtra per dataset_type nel nome file; se nessun match, carica tutti.

    Args:
        weights: lista di pesi (es. macro-F1 di ogni fold). None = uniforme.
                 Vengono normalizzati automaticamente.

    Returns:
        models:       lista di TSception in eval
        weights_norm: lista di float normalizzati (somma = 1)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if not os.path.isdir(ckpt_dir):
        raise NotADirectoryError(f"Directory non trovata: {ckpt_dir}")

    pts = sorted([f for f in os.listdir(ckpt_dir) if f.endswith('.pt')])
    filtered = [f for f in pts if dataset_type in f.lower()] or pts

    if not filtered:
        raise FileNotFoundError(f"Nessun .pt in {ckpt_dir}")

    models = []
    for fname in filtered:
        m, _ = load_model(os.path.join(ckpt_dir, fname), dataset_type, device)
        models.append(m)
        print(f"[INFO] Ensemble {dataset_type}: {fname}")

    print(f"[INFO] Ensemble {dataset_type}: {len(models)} modelli totali")

    w = np.array(weights, dtype=np.float32) if weights is not None \
        else np.ones(len(models), dtype=np.float32)

    if len(w) != len(models):
        raise ValueError(f"weights ha {len(w)} elementi, caricati {len(models)} modelli.")

    return models, (w / w.sum()).tolist()


# ── Preprocessing EDF ─────────────────────────────────────────────────────────

def _resample(data, fs_in, fs_out):
    g = gcd(fs_in, fs_out)
    return resample_poly(data, fs_out // g, fs_in // g, axis=1).astype(np.float32)


def load_and_preprocess_edf(edf_path, target_fs=FS_ORIGINAL,
                             highpass=1.0, lowpass=45.0, notch=50.0):
    """
    Carica EDF, seleziona T7/T8, filtra, rimuove DC, ricampiona se necessario.

    Returns:
        data: (2, n_samples) float32 — T7 riga 0, T8 riga 1
        fs:   frequenza di campionamento effettiva
    """
    if not os.path.exists(edf_path):
        raise FileNotFoundError(f"File non trovato: {edf_path}")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

    available = [ch.upper() for ch in raw.ch_names]
    for ch in ['T7', 'T8']:
        if ch not in available:
            raise ValueError(f"Canale {ch} non trovato. Disponibili: {raw.ch_names}")

    raw.pick(['T7', 'T8'])
    raw.set_channel_types({'T7': 'eeg', 'T8': 'eeg'})
    raw.filter(l_freq=highpass, h_freq=lowpass, verbose=False)
    raw.notch_filter(freqs=[notch], verbose=False)

    data    = raw.get_data()
    data   -= data.mean(axis=1, keepdims=True)
    fs_src  = raw.info['sfreq']

    if int(fs_src) != target_fs:
        data = _resample(data, int(fs_src), target_fs)
        return data.astype(np.float32), float(target_fs)

    return data.astype(np.float32), fs_src


# ── Classe principale ─────────────────────────────────────────────────────────

class TSceptionInference:
    """
    Inferenza TSception su file EDF o array numpy.
    File standalone: non richiede tsception.py o dataset.py.

    ── Singolo checkpoint ──
        inf = TSceptionInference(
            sam40_ckpt='checkpoints/fold1_sam40.pt',
            stew_ckpt='checkpoints/fold1_stew.pt',
        )

    ── Ensemble uniforme (tutti i fold LOSO) ──
        inf = TSceptionInference(
            sam40_ckpt_dir='checkpoints/sam40/',
            stew_ckpt_dir='checkpoints/stew/',
        )

    ── Ensemble pesato per macro-F1 ──
        inf = TSceptionInference(
            sam40_ckpt_dir='checkpoints/sam40/',
            sam40_weights=[0.65, 0.61, 0.58, ...],
        )

    ── Inferenza ──
        results = inf.predict_edf('recording.edf')
        inf.print_summary(results)

        results = inf.predict_edf('recording.edf', tmin=60.0, tmax=180.0)
        seg     = inf.predict_segments('recording.edf', segment_duration=30.0)
    """

    def __init__(
        self,
        sam40_ckpt=None, stew_ckpt=None,
        sam40_ckpt_dir=None, stew_ckpt_dir=None,
        sam40_weights=None, stew_weights=None,
        device=None,
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.ensemble_models  = {}
        self.ensemble_weights = {}

        for dt, ckpt, ckpt_dir, w in [
            ('sam40', sam40_ckpt, sam40_ckpt_dir, sam40_weights),
            ('stew',  stew_ckpt,  stew_ckpt_dir,  stew_weights),
        ]:
            if ckpt is not None and ckpt_dir is not None:
                raise ValueError(f"Fornire {dt}_ckpt OPPURE {dt}_ckpt_dir, non entrambi.")

            if ckpt is not None:
                m, _ = load_model(ckpt, dt, self.device)
                self.ensemble_models[dt]  = [m]
                self.ensemble_weights[dt] = [1.0]
                print(f"[INFO] {dt.upper()}: singolo checkpoint — {ckpt}")

            elif ckpt_dir is not None:
                ms, ws = load_ensemble(ckpt_dir, dt, self.device, w)
                self.ensemble_models[dt]  = ms
                self.ensemble_weights[dt] = ws

        if not self.ensemble_models:
            raise ValueError("Fornire almeno un checkpoint o directory.")

    # ── Metodi pubblici ───────────────────────────────────────────────────────

    def predict_edf(self, edf_path, tmin=None, tmax=None, normalize=True):
        """
        Inferenza su file EDF.

        Args:
            edf_path:  path al file .edf
            tmin:      inizio segmento in secondi (None = inizio file)
            tmax:      fine segmento in secondi   (None = fine file)
            normalize: Z-score per canale prima dell'inferenza

        Returns:
            dict per 'sam40' e/o 'stew':
                'predictions':   list[str]           classe per finestra
                'probabilities': ndarray(N, n_class) softmax ensemble
                'timestamps':    ndarray(N,)          secondi dal crop
                'summary':       dict                 statistiche aggregate
                'n_models':      int                  modelli nell'ensemble
        """
        data, fs = load_and_preprocess_edf(edf_path)
        if tmin is not None or tmax is not None:
            s = int(tmin * fs) if tmin is not None else 0
            e = int(tmax * fs) if tmax is not None else data.shape[1]
            data = data[:, s:e]
        return self.predict_array(data, fs=fs, normalize=normalize)

    def predict_array(self, data, fs=FS_ORIGINAL, normalize=True):
        """
        Inferenza su array numpy (2, n_samples).

        Ensemble: P_ensemble(c|x) = sum_k [ w_k * P_k(c|x) ]
        La classe predetta e' argmax di P_ensemble.
        """
        if data.ndim != 2 or data.shape[0] != 2:
            raise ValueError(f"Atteso (2, n_samples), ricevuto {data.shape}")

        if int(fs) != FS_ORIGINAL:
            data = _resample(data, int(fs), FS_ORIGINAL)
        if normalize:
            data = zscore_per_channel(data)

        windows   = sliding_window(data)
        n_windows = windows.shape[0]

        if n_windows == 0:
            raise ValueError(
                f"Segnale troppo corto: {data.shape[1]} campioni, "
                f"minimo {WINDOW_SAMPLES} ({WINDOW_SEC}s)"
            )

        timestamps = np.array([
            (i * STEP_SAMPLES + WINDOW_SAMPLES / 2) / FS_ORIGINAL
            for i in range(n_windows)
        ])

        X = torch.from_numpy(windows).float().to(self.device)
        results = {}

        for dt in self.ensemble_models:
            n_classes = len(LABEL_MAPS[dt])
            probs_ens = np.zeros((n_windows, n_classes), dtype=np.float32)

            for model, w in zip(self.ensemble_models[dt], self.ensemble_weights[dt]):
                with torch.no_grad():
                    probs_ens += w * torch.softmax(model(X), dim=1).cpu().numpy()

            preds = [IDX_TO_CLASS[dt][i] for i in probs_ens.argmax(axis=1)]
            results[dt] = {
                'predictions':   preds,
                'probabilities': probs_ens,
                'timestamps':    timestamps,
                'summary':       self._summarize(preds, probs_ens, dt),
                'n_models':      len(self.ensemble_models[dt]),
            }

        return results

    def predict_segments(self, edf_path, segment_duration=30.0, normalize=True):
        """
        Divide il file EDF in segmenti contigui e produce predizioni per ognuno.

        Returns:
            dict per 'sam40' e/o 'stew':
                lista di summary dict con 'segment_start_sec' e 'segment_end_sec'
        """
        data, fs        = load_and_preprocess_edf(edf_path)
        seg_samples     = int(segment_duration * FS_ORIGINAL)
        n_seg           = data.shape[1] // seg_samples

        if n_seg == 0:
            raise ValueError(
                f"Segnale troppo corto per segmenti da {segment_duration}s. "
                f"Disponibile: {data.shape[1]/FS_ORIGINAL:.1f}s"
            )

        out = {dt: [] for dt in self.ensemble_models}
        for i in range(n_seg):
            res = self.predict_array(
                data[:, i * seg_samples:(i + 1) * seg_samples],
                fs=fs, normalize=normalize
            )
            for dt, r in res.items():
                e = r['summary'].copy()
                e['segment_start_sec'] = i * segment_duration
                e['segment_end_sec']   = (i + 1) * segment_duration
                e['n_models']          = r['n_models']
                out[dt].append(e)

        return out

    # ── Statistiche e stampa ──────────────────────────────────────────────────

    @staticmethod
    def _summarize(predictions, probs, dataset_type):
        idx_to_class = IDX_TO_CLASS[dataset_type]
        n_classes    = len(idx_to_class)
        n_windows    = len(predictions)
        counts       = {idx_to_class[i]: 0 for i in range(n_classes)}
        for p in predictions:
            counts[p] += 1
        return {
            'class_counts':    counts,
            'class_fractions': {k: v / n_windows for k, v in counts.items()},
            'dominant_class':  max(counts, key=counts.get),
            'mean_confidence': float(probs.max(axis=1).mean()),
            'mean_probs':      {idx_to_class[i]: float(probs[:, i].mean())
                                for i in range(n_classes)},
            'n_windows':       n_windows,
            'duration_sec':    n_windows * STEP_SAMPLES / FS_ORIGINAL,
        }

    @staticmethod
    def print_summary(results):
        """Stampa riepilogo leggibile di predict_edf / predict_array."""
        for dt, res in results.items():
            s = res['summary']
            n = res.get('n_models', 1)
            print(f"\n{'='*50}")
            print(f"Modello: {dt.upper()}  (ensemble: {n} fold)")
            print(f"{'='*50}")
            print(f"Finestre: {s['n_windows']} ({s['duration_sec']:.1f}s)")
            print(f"Classe dominante:  {s['dominant_class']}")
            print(f"Confidenza media:  {s['mean_confidence']:.3f}")
            print("\nDistribuzione classi:")
            for cls, frac in s['class_fractions'].items():
                print(f"  {cls:12s} {frac*100:5.1f}%  {'|' * int(frac * 40)}")
            print("\nProbabilita medie (ensemble):")
            for cls, prob in s['mean_probs'].items():
                print(f"  {cls:12s} {prob:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import csv
    import tkinter as tk
    from tkinter import filedialog, messagebox

    CKPT_DIRS = {
        "1": ("sam40", "TSception/SAM40_WEIGHTS_TSC"),
        "2": ("stew",  "TSception/STEW_WEIGHTS_TSC"),
    }

    CSV_PROB_COLS = {
        "sam40": ["prob_relax", "prob_stress"],
        "stew":  ["prob_relax", "prob_normal", "prob_high"],
    }

    root = tk.Tk()
    root.withdraw()
    root.call('wm', 'attributes', '.', '-topmost', True)

    # Scelta dataset
    choice = ""
    while choice not in ("1", "2"):
        choice = input("Seleziona modello — 1: SAM40 (stress)  2: STEW (mental workload): ").strip()
    dataset_type, ckpt_dir = CKPT_DIRS[choice]
    print(f"[INFO] Modello: {dataset_type.upper()}  —  {ckpt_dir}")

    # Selezione file EDF
    edf_path = filedialog.askopenfilename(
        title="Seleziona file EDF",
        filetypes=[("EDF", "*.edf"), ("Tutti i file", "*.*")],
    )
    if not edf_path:
        print("Nessun file selezionato.")
        raise SystemExit

    # Inferenza
    inf = TSceptionInference(**{f"{dataset_type}_ckpt_dir": ckpt_dir})
    results = inf.predict_edf(edf_path)
    TSceptionInference.print_summary(results)

    # Cartella output
    out_dir = os.path.join(os.path.dirname(edf_path), "INFERENCE")
    os.makedirs(out_dir, exist_ok=True)

    # CSV
    edf_name = os.path.splitext(os.path.basename(edf_path))[0]
    csv_path = os.path.join(out_dir, f"{edf_name}_{dataset_type}.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        res = results[dataset_type]
        prob_cols = CSV_PROB_COLS[dataset_type]
        writer.writerow(["start_t", "end_t", "label"] + prob_cols)
        for ts, pred, prob in zip(res["timestamps"], res["predictions"], res["probabilities"]):
            start_t = round(float(ts) - WINDOW_SEC / 2, 3)
            end_t   = round(float(ts) + WINDOW_SEC / 2, 3)
            writer.writerow([start_t, end_t, pred] + [f"{p:.4f}" for p in prob])

    print(f"\n[INFO] CSV salvato in: {csv_path}")
    messagebox.showinfo("Completato", f"CSV salvato in:\n{csv_path}")