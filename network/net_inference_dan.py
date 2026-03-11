import os
import math
import types
import json
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from torch import nn
from scipy import signal
import mne
import tkinter as tk
from tkinter import filedialog

# =============================================================================
# COPIA ESATTA DEL FILE Deep4Net.py (Deep4AttNet.py)
# =============================================================================

HP_DEFAULT2 = types.SimpleNamespace(
    in_chans=2,
    epoch_time=60,
    sampling_rate=125,
    n_signal=1,
    n_classes=2,
    n_filters_time=40,
    n_filters_spat=40,
    filter_time_length=1,
    pool_time_length=0.04,
    pool_time_stride=0.04,
    n_filters2=30,
    filter_length2=20,
    n_filters3=40,
    filter_length3=10,
    n_filters4=50,
    filter_length4=5,
    hidden=32,
    drop_prob=0.5,
    init_xavier=0,
)


class CrossAttention(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.query_layer = nn.Linear(embed_dim, embed_dim)
        self.key_layer = nn.Linear(embed_dim, embed_dim)
        self.value_layer = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query, key, value):
        q = self.query_layer(query)
        k = self.key_layer(key)
        v = self.value_layer(value)
        attn_scores = torch.matmul(q, k.transpose(-2, -1))
        attn_weights = self.softmax(attn_scores)
        out = torch.matmul(attn_weights, v)
        return out, attn_weights


class SelfAttBlock(nn.Module):
    def __init__(self, d_model=32, nhead=1, dropout=0.1, ffn_hidden=128):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model)
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self.ln1(x + a)
        y = self.ffn(x)
        x = self.ln2(x + y)
        return x


class SinePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        L = x.size(1)
        return x + self.pe[:, :L, :]


class Deep4AttNet(nn.Module):
    def __init__(self, hp: types.SimpleNamespace = None):
        super().__init__()
        self.hp = hp if hp is not None else HP_DEFAULT2
        hp = self.hp

        self.in_chans = hp.in_chans
        self.n_signal = hp.n_signal
        self.input_time_length = int(hp.epoch_time * hp.sampling_rate)

        self.n_filters_time = hp.n_filters_time
        self.filter_time_length = round(hp.filter_time_length * hp.sampling_rate)
        self.n_filters_spat = hp.n_filters_spat
        self.pool_time_length = round(hp.pool_time_length * hp.sampling_rate)
        self.pool_time_stride = round(hp.pool_time_stride * hp.sampling_rate)
        self.n_filters2 = hp.n_filters2
        self.filter_length2 = hp.filter_length2
        self.n_filters3 = hp.n_filters3
        self.filter_length3 = hp.filter_length3
        self.n_filters4 = hp.n_filters4
        self.filter_length4 = hp.filter_length4

        self.hidden = hp.hidden
        self.drop_prob = hp.drop_prob
        self.n_classes = hp.n_classes

        self.input_foo = torch.zeros([32, self.n_signal, 1, self.input_time_length])

        self.encoder_l = nn.Sequential(
            nn.Conv2d(self.n_signal, self.n_filters_time, (1, self.filter_time_length), stride=1, bias=True),
            nn.BatchNorm2d(self.n_filters_time, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters_time, self.n_filters2, (1, self.filter_length2), stride=1, bias=False),
            nn.BatchNorm2d(self.n_filters2, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters2, self.n_filters3, (1, self.filter_length3), stride=1, bias=False),
            nn.BatchNorm2d(self.n_filters3, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters3, 1, (1, self.filter_length4), stride=1, bias=False),
            nn.BatchNorm2d(1, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
        )
        self.encoder_r = nn.Sequential(
            nn.Conv2d(self.n_signal, self.n_filters_time, (1, self.filter_time_length), stride=1, bias=True),
            nn.BatchNorm2d(self.n_filters_time, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters_time, self.n_filters2, (1, self.filter_length2), stride=1, bias=False),
            nn.BatchNorm2d(self.n_filters2, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters2, self.n_filters3, (1, self.filter_length3), stride=1, bias=False),
            nn.BatchNorm2d(self.n_filters3, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, self.pool_time_length), stride=(1, self.pool_time_stride)),

            nn.Conv2d(self.n_filters3, 1, (1, self.filter_length4), stride=1, bias=False),
            nn.BatchNorm2d(1, momentum=0.1, affine=True, eps=1e-5),
            nn.ELU(),
        )

        self.len_encoding = self._len_encoding()

        self.cross_Att_lr = CrossAttention(embed_dim=1)
        self.cross_Att_rl = CrossAttention(embed_dim=1)

        self.classifier = nn.Sequential(
            nn.Linear(self.len_encoding * 2, self.hidden, bias=False),
            nn.BatchNorm1d(self.hidden, momentum=0.01, affine=True, eps=1e-3),
            nn.ELU(),
            nn.Dropout(self.drop_prob),
            nn.Linear(self.hidden, self.n_classes)
        )

        if getattr(hp, 'init_xavier', 0):
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.xavier_uniform_(m.weight)
                    if getattr(m, 'bias', None) is not None and m.bias is not False:
                        nn.init.zeros_(m.bias)

    def _len_encoding(self):
        self.eval()
        with torch.no_grad():
            out = self.encoder_l(self.input_foo)
            out = out.view(out.size(0), -1)
        return out.shape[-1]

    def forward(self, x):
        xl = x[:, :, 0, :].unsqueeze(1)
        xr = x[:, :, 1, :].unsqueeze(1)

        out_l = self.encoder_l(xl).view(x.size(0), -1)
        out_r = self.encoder_r(xr).view(x.size(0), -1)
        assert out_l.shape[1] == self.len_encoding and out_r.shape[1] == self.len_encoding

        q_l = out_l.unsqueeze(-1)
        k_r = out_r.unsqueeze(-1)
        out_lr, att_lr = self.cross_Att_lr(q_l, k_r, k_r)

        q_r = out_r.unsqueeze(-1)
        k_l = out_l.unsqueeze(-1)
        out_rl, att_rl = self.cross_Att_rl(q_r, k_l, k_l)

        self.last_att_lr = att_lr
        self.last_att_rl = att_rl

        feat = torch.cat([out_lr.squeeze(-1), out_rl.squeeze(-1)], dim=1)
        y = self.classifier(feat)
        return y


class Deep4SelfAttNet(nn.Module):
    # Omitted for brevity, non in uso per inferenza base
    pass


class Deep4LiteTransNet(nn.Module):
    # Omitted for brevity, non in uso per inferenza base
    pass


# =============================================================================
# LOGICA DI PREPROCESSING E INFERENZA
# =============================================================================

def hp_from_config(config_dict, n_classes_override):
    import copy
    hp = copy.deepcopy(HP_DEFAULT2)
    for k, v in config_dict.items():
        if k in ["in_chans", "epoch_time", "sampling_rate", "n_signal", "n_classes"]:
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        setattr(hp, k, v)
    hp.n_classes = n_classes_override
    hp.sampling_rate = 128
    return hp


def preprocess_edf(raw_path, hp):
    raw = mne.io.read_raw_edf(raw_path, preload=True, verbose=False)
    possible_channels = ['T7', 'T8']
    found_chans = [ch for ch in possible_channels if ch in raw.ch_names]

    if len(found_chans) >= 2:
        raw.pick(found_chans[:2])
    else:
        raw.pick(raw.ch_names[:2])

    raw_data = raw.get_data()
    if raw_data.shape[0] > raw_data.shape[1]:
        raw_data = raw_data.T

    BP_FREQ = [4.0, 45.0]
    NOTCH_FREQ = [50.0, 60.0]
    sampling_rate = hp.sampling_rate

    b_notch50, a_notch50 = signal.butter(2, [NOTCH_FREQ[0] - 1, NOTCH_FREQ[0] + 1], btype='bandstop', fs=sampling_rate)
    b_notch60, a_notch60 = signal.butter(2, [NOTCH_FREQ[1] - 1, NOTCH_FREQ[1] + 1], btype='bandstop', fs=sampling_rate)
    b_bp, a_bp = signal.butter(3, BP_FREQ, btype='bandpass', fs=sampling_rate)

    filtered_data = np.zeros_like(raw_data)
    for ch in range(raw_data.shape[0]):
        temp = signal.filtfilt(b_bp, a_bp, raw_data[ch, :])
        temp = signal.filtfilt(b_notch50, a_notch50, temp)
        temp = signal.filtfilt(b_notch60, a_notch60, temp)
        filtered_data[ch, :] = temp

    window_sec = getattr(hp, 'epoch_time', 60)
    window_samples = int(window_sec * sampling_rate)
    step_samples = int(5 * sampling_rate)

    epochs_list = []
    meta_info = []
    _, total_samples = filtered_data.shape

    if total_samples < window_samples:
        n_repeats = int(np.ceil(window_samples / total_samples))
        raw_repeated = np.tile(filtered_data, (1, n_repeats))[:, :window_samples]
        mu = np.mean(raw_repeated, axis=1, keepdims=True)
        sigma = np.std(raw_repeated, axis=1, keepdims=True)
        norm_segment = (raw_repeated - mu) / (sigma + 1e-8)
        epochs_list.append(norm_segment)
        meta_info.append((0.0, float(window_sec)))
    else:
        for start in range(0, total_samples - window_samples + 1, step_samples):
            end = start + window_samples
            segment = filtered_data[:, start:end]
            mu = np.mean(segment, axis=1, keepdims=True)
            sigma = np.std(segment, axis=1, keepdims=True)
            norm_segment = (segment - mu) / (sigma + 1e-8)
            epochs_list.append(norm_segment)
            t_start_sec = start / sampling_rate
            meta_info.append((t_start_sec, t_start_sec + window_sec))

    return epochs_list, meta_info


def load_ensemble(weights_folder, hp, device):
    models = []
    for fname in os.listdir(weights_folder):
        if fname.endswith('.pth'):
            ckpt_path = os.path.join(weights_folder, fname)
            m = Deep4AttNet(hp=hp).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device))
            m.eval()
            models.append(m)
    return models


def inferenza_sam40(epochs_list, meta_info, device, weights_folder, out_path):
    parent_dir = os.path.dirname(os.path.abspath(weights_folder))
    config_path = os.path.join(parent_dir, "best_config_SAM40.json")
    csv_path = os.path.join(parent_dir, "grid_results_SAM40.csv")

    print(f"Avvio inferenza SAM40. Validazione configurazione da {parent_dir}...")
    if not os.path.exists(config_path) or not os.path.exists(csv_path):
        raise FileNotFoundError(f"File di configurazione o CSV mancanti nella cartella {parent_dir}")

    with open(config_path, 'r') as f:
        best_config_data = json.load(f)
        hp_dict = best_config_data.get('hp', best_config_data)

    df = pd.read_csv(csv_path)
    best_row_idx = df['test_acc'].idxmax()
    best_row = df.iloc[best_row_idx]

    keys_to_check = [
        "n_filters_time", "filter_time_length", "pool_time_length", "pool_time_stride",
        "n_filters2", "filter_length2", "n_filters3", "filter_length3",
        "n_filters4", "filter_length4", "hidden", "drop_prob"
    ]

    for k in keys_to_check:
        if k in hp_dict and k in best_row:
            val_json = float(hp_dict[k])
            val_csv = float(best_row[k])
            if not math.isclose(val_json, val_csv, rel_tol=1e-5):
                raise ValueError(f"Incoerenza iperparametri SAM40 per {k}: JSON={val_json}, CSV={val_csv}")

    if "filter_length2" not in hp_dict: hp_dict["filter_length2"] = 20
    if "filter_length3" not in hp_dict: hp_dict["filter_length3"] = 20
    if "filter_length4" not in hp_dict: hp_dict["filter_length4"] = 20

    hp = hp_from_config(hp_dict, n_classes_override=2)

    print(f"Caricamento ensemble da {weights_folder}...")
    models = load_ensemble(weights_folder, hp, device)
    if not models:
        raise FileNotFoundError(f"Nessun modello SAM40 trovato in {weights_folder}")
    print(f"Modelli caricati: {len(models)}. Esecuzione forward pass...")

    inputs_t = torch.tensor(np.array(epochs_list), dtype=torch.float32).unsqueeze(1).to(device)

    all_probs = []
    with torch.no_grad():
        for m in models:
            outputs = m(inputs_t)
            all_probs.append(F.softmax(outputs, dim=1).cpu().numpy())

    print("Calcolo probabilità medie e salvataggio file CSV...")
    avg_probs = np.mean(all_probs, axis=0)
    preds = np.argmax(avg_probs, axis=1)

    labels_map = {0: "Relax", 1: "Stress"}
    csv_rows = []
    for i, (start_t, end_t) in enumerate(meta_info):
        csv_rows.append({
            'start_t': round(start_t, 2),
            'end_t': round(end_t, 2),
            'label': labels_map[preds[i]],
            'relax': f"{avg_probs[i][0]:.4f}",
            'stress': f"{avg_probs[i][1]:.4f}"
        })

    pd.DataFrame(csv_rows).to_csv(out_path, index=False)
    print(f"Inferenza SAM40 completata. Risultati salvati.")


def inferenza_stew(epochs_list, meta_info, device, weights_folder, out_path):
    parent_dir = os.path.dirname(os.path.abspath(weights_folder))
    config_path = os.path.join(parent_dir, "best_config_STEW.json")
    csv_path = os.path.join(parent_dir, "grid_results_STEW.csv")

    print(f"\nAvvio inferenza STEW. Validazione configurazione da {parent_dir}...")
    if not os.path.exists(config_path) or not os.path.exists(csv_path):
        raise FileNotFoundError(f"File di configurazione o CSV mancanti nella cartella {parent_dir}")

    with open(config_path, 'r') as f:
        best_config_data = json.load(f)
        hp_dict = best_config_data.get('hp', best_config_data)

    df = pd.read_csv(csv_path)
    best_row_idx = df['test_acc'].idxmax()
    best_row = df.iloc[best_row_idx]

    keys_to_check = [
        "n_filters_time", "filter_time_length", "pool_time_length", "pool_time_stride",
        "n_filters2", "filter_length2", "n_filters3", "filter_length3",
        "n_filters4", "filter_length4", "hidden", "drop_prob"
    ]

    for k in keys_to_check:
        if k in hp_dict and k in best_row:
            val_json = float(hp_dict[k])
            val_csv = float(best_row[k])
            if not math.isclose(val_json, val_csv, rel_tol=1e-5):
                raise ValueError(f"Incoerenza iperparametri STEW per {k}: JSON={val_json}, CSV={val_csv}")

    if "filter_length2" not in hp_dict: hp_dict["filter_length2"] = 20
    if "filter_length3" not in hp_dict: hp_dict["filter_length3"] = 20
    if "filter_length4" not in hp_dict: hp_dict["filter_length4"] = 20

    hp = hp_from_config(hp_dict, n_classes_override=3)

    print(f"Caricamento ensemble da {weights_folder}...")
    models = load_ensemble(weights_folder, hp, device)
    if not models:
        raise FileNotFoundError(f"Nessun modello STEW trovato in {weights_folder}")
    print(f"Modelli caricati: {len(models)}. Esecuzione forward pass...")

    inputs_t = torch.tensor(np.array(epochs_list), dtype=torch.float32).unsqueeze(1).to(device)

    all_probs = []
    with torch.no_grad():
        for m in models:
            outputs = m(inputs_t)
            all_probs.append(F.softmax(outputs, dim=1).cpu().numpy())

    print("Calcolo probabilità medie e salvataggio file CSV...")
    avg_probs = np.mean(all_probs, axis=0)
    preds = np.argmax(avg_probs, axis=1)

    labels_map = {0: "Relaxed", 1: "NormalWL", 2: "HighWL"}
    csv_rows = []
    for i, (start_t, end_t) in enumerate(meta_info):
        csv_rows.append({
            'start_t': round(start_t, 2),
            'end_t': round(end_t, 2),
            'label': labels_map[preds[i]],
            'prob_relax': f"{avg_probs[i][0]:.4f}",
            'prob_normal': f"{avg_probs[i][1]:.4f}",
            'prob_high': f"{avg_probs[i][2]:.4f}"
        })

    pd.DataFrame(csv_rows).to_csv(out_path, index=False)
    print(f"Inferenza STEW completata. Risultati salvati.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device in uso: {device}")

    root = tk.Tk()
    root.withdraw()
    print("In attesa di selezione del file EDF...")
    edf_path = filedialog.askopenfilename(
        title="Seleziona file EDF",
        filetypes=[("EDF Files", "*.edf")]
    )

    if not edf_path:
        print("Nessun file selezionato. Esecuzione interrotta.")
        exit(0)

    print(f"File selezionato: {edf_path}")

    base_dir = os.path.dirname(edf_path)
    inference_dir = os.path.join(base_dir, "INFERENCE")
    os.makedirs(inference_dir, exist_ok=True)
    print(f"Cartella di output configurata: {inference_dir}")

    sam40_weights_dir = "DeepAttNet/SAM40_WEIGHTS"
    stew_weights_dir = "DeepAttNet/STEW_WEIGHTS"

    tmp_hp = hp_from_config({}, n_classes_override=2)

    print("\nAvvio preprocessing del segnale (filtraggio, normalizzazione, segmentazione)...")
    epochs_list, meta_info = preprocess_edf(edf_path, tmp_hp)

    if not epochs_list:
        print("Errore: nessuna epoca estratta dal file EDF.")
        exit(1)

    print(
        f"Preprocessing terminato. Estratte {len(epochs_list)} epoche da {getattr(tmp_hp, 'epoch_time', 60)} secondi.")

    sam40_out = os.path.join(inference_dir, "SAM40.csv")
    inferenza_sam40(epochs_list, meta_info, device, sam40_weights_dir, sam40_out)

    stew_out = os.path.join(inference_dir, "STEW.csv")
    inferenza_stew(epochs_list, meta_info, device, stew_weights_dir, stew_out)

    print("\nEsecuzione dello script completata.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Selezione file tramite interfaccia grafica
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    edf_path = filedialog.askopenfilename(
        title="Seleziona file EDF",
        filetypes=[("EDF Files", "*.edf")]
    )

    if not edf_path:
        print("Nessun file selezionato. Uscita.")
        exit(0)

    # Definizione percorsi direttori
    base_dir = os.path.dirname(edf_path)
    inference_dir = os.path.join(base_dir, "INFERENCE")
    os.makedirs(inference_dir, exist_ok=True)

    sam40_weights_dir = "network/SAM40_WEIGHTS"
    stew_weights_dir = "network/STEW_WEIGHTS"

    # Ricava parametri standard temporanei per il preprocessing
    tmp_hp = hp_from_config({}, n_classes_override=2)

    # Esecuzione Preprocessing (comune)
    epochs_list, meta_info = preprocess_edf(edf_path, tmp_hp)

    if not epochs_list:
        print("Errore: nessuna epoca estratta dal file EDF.")
        exit(1)

    # Esecuzione e salvataggio SAM40
    sam40_out = os.path.join(inference_dir, "SAM40.csv")
    inferenza_sam40(epochs_list, meta_info, device, sam40_weights_dir, sam40_out)

    # Esecuzione e salvataggio STEW
    stew_out = os.path.join(inference_dir, "STEW.csv")
    inferenza_stew(epochs_list, meta_info, device, stew_weights_dir, stew_out)