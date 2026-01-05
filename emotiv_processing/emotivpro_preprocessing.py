"""
Reference Links

https://web.archive.org/web/20250811020127/https://www.emotiv.com/tools/knowledge-base/technical-research-information/how-are-band-powers-calculated
https://emotiv.gitbook.io/emotivpro-analyzer/understanding-analyzer-outputs/band-power-calculation
"""


import os
import numpy as np
import pandas as pd
import pyedflib
import json
from scipy.signal import lfilter
import constants
import matplotlib.pyplot as plt


class EmotivAnalyzer:
    def __init__(self):
        self.b = np.array([0.96588528974407006000, -1.93177057948814010000, 0.96588528974407006000])
        self.a = np.array([1.00000000000000000000, -1.93060642721966810000, 0.93293473175661223000])

    def load_edf_data(self, file_path, target_channels=('T7', 'T8')):
        f = pyedflib.EdfReader(file_path)
        n_samples = f.getNSamples()[0]
        all_labels = f.getSignalLabels()

        selected_indices, selected_labels = [], []
        for i, label in enumerate(all_labels):
            for target in target_channels:
                if target == label:
                    selected_indices.append(i)
                    selected_labels.append(target)
                    break

        if len(selected_indices) == 0:
            f.close()
            raise ValueError(f"Nessun canale trovato tra {target_channels}. Canali disponibili: {all_labels}")

        signals = np.zeros((len(selected_indices), n_samples))
        for new_idx, orig_idx in enumerate(selected_indices):
            signals[new_idx, :] = f.readSignal(orig_idx)
        f.close()
        return signals.T, selected_labels

    def load_csv_data(self, file_path, header_row=0, target_channels=('T7', 'T8')):
        df = pd.read_csv(file_path, header=header_row)
        selected_columns, selected_labels = [], []
        for col in df.columns:
            for target in target_channels:
                if target in col:
                    selected_columns.append(col)
                    selected_labels.append(target)
                    break

        if len(selected_columns) == 0:
            raise ValueError(f"Nessuna colonna trovata tra {target_channels}. Colonne disponibili: {df.columns.tolist()}")

        signals = df[selected_columns].values
        return signals, selected_labels

    def limit_slew_rate(self, data, limit_uv=30):
        data_out = data.copy()
        for i in range(1, len(data_out)):
            delta = data_out[i] - data_out[i - 1]
            delta = np.clip(delta, -limit_uv, limit_uv)
            data_out[i] = data_out[i - 1] + delta
        return data_out

    def high_pass_filter(self, data):
        return lfilter(self.b, self.a, data, axis=0)

    def rereference(self, data, method='from_mean'):
        if method == 'from_mean':
            ref = np.mean(data, axis=1, keepdims=True)
        elif method == 'median':
            ref = np.median(data, axis=1, keepdims=True)
        elif method == 'iqm':
            q25, q75 = np.percentile(data, [25, 75], axis=1)
            ref = np.zeros((data.shape[0], 1))
            for i in range(data.shape[0]):
                row = data[i, :]
                mask = (row >= q25[i]) & (row <= q75[i])
                ref[i] = np.mean(row[mask]) if np.any(mask) else np.mean(row)
        else:
            return data
        return data - ref

    def trim_edges(self, data, sample_rate=128, trim_start_sec=1.5, trim_end_sec=0):
        """
        Rimuove i primi N secondi e gli ultimi M secondi dai dati EEG.

        Args:
            data: array numpy (n_samples, n_channels)
            sample_rate: frequenza di campionamento in Hz
            trim_start_sec: secondi da rimuovere all'inizio (default 1.5)
            trim_end_sec: secondi da rimuovere alla fine (default 0)

        Returns:
            array numpy con i dati trimmati
        """
        n_samples = data.shape[0]

        start_idx = int(trim_start_sec * sample_rate)
        end_idx = n_samples - int(trim_end_sec * sample_rate) if trim_end_sec > 0 else n_samples

        # Controllo validità indici
        start_idx = max(0, start_idx)
        end_idx = min(n_samples, end_idx)

        if start_idx >= end_idx:
            raise ValueError(f"Trim troppo aggressivo: start_idx={start_idx}, end_idx={end_idx}, n_samples={n_samples}")

        return data[start_idx:end_idx, :]

    def get_hanning_window(self, N):
        hanning_window = []
        for i in range(N):
            val = 0.5 * (1 - np.cos((2.0 * np.pi * (i + 1)) / (N + 1)))
            hanning_window.append(val)
        return np.array(hanning_window)

    def compute_band_power(self, eeg_epoch, sample_rate=128):
        N = eeg_epoch.shape[0]
        # hanning_window = self.get_hanning_window(N) * 2
        hanning_window = np.hanning(N) * 2
        eeg_norm = eeg_epoch - np.mean(eeg_epoch, axis=0)
        eeg_fft = (eeg_norm.T * hanning_window).T

        fourier_transform = np.fft.fft(eeg_fft, axis=0) / eeg_fft.shape[0]
        fourier_transform_norm = (2 * fourier_transform) / hanning_window.shape[0]
        eeg_fft_square = np.absolute(fourier_transform_norm) ** 2

        band_powers_db = {}
        for band_name, (freq_low, freq_high) in constants.BANDS.items():

            idx_low = int(np.round(freq_low / (sample_rate / N)))
            idx_high = int(np.round(freq_high / (sample_rate / N)))
            # idx_low = freq_low
            # idx_high = freq_high

            band_indices = list(range(idx_low, idx_high))
            if len(band_indices) > 0:
                band_power = np.sum(eeg_fft_square[band_indices, :], axis=0) / len(band_indices)
                # band_power_db = 10 * np.log10(band_power)
            else:
                band_power_db = np.full(eeg_epoch.shape[1], np.nan)
            band_powers_db[band_name] = band_power
        return band_powers_db

    def compute_band_power_windows(self, eeg_data, sample_rate=128, window_size_sec=2):
        """
        Suddivide i dati in finestre di 2s e calcola le bande per finestra.
        Restituisce:
        - meta: dizionario con info generali
        - values: dizionario {channel_label: {band_name: [valori_per_finestra]}}
        """
        n_samples, n_channels = eeg_data.shape
        window_len = int(sample_rate * window_size_sec)
        num_windows = n_samples // window_len

        # Preallocazione struttura valori per canali e bande
        values = {}
        for ch in ['T7', 'T8']:
            values[ch] = {band: [] for band in constants.BANDS.keys()}

        for w in range(num_windows):
            start = w * window_len
            end = start + window_len
            epoch = eeg_data[start:end, :]  # (window_len, n_channels)

            band_powers = self.compute_band_power(epoch, sample_rate=sample_rate)
            # Append per canale e banda
            for band_name, power_arr in band_powers.items():
                for ch_idx, ch_name in enumerate(['T7', 'T8']):
                    if ch_idx < n_channels:
                        values[ch_name][band_name].append(float(power_arr[ch_idx]))

        meta = {
            "start_time": 0,
            "end_time": n_samples - 1,
            "lenght": (n_samples - 1) - 0,  # come richiesto: frame_finale - frame_iniziale
            "sampling_freq": sample_rate,
            "window_size": window_size_sec,
            "num_windows": num_windows
        }
        return meta, values

    def save_windows_to_json(self, meta, values, output_path='emotiv_preprocessing/band_powers_windows.json'):
        """
        Salva il JSON con la struttura richiesta:
        {
          "start_time": ...,
          "end_time": ...,
          "lenght": ...,
          "sampling_freq": ...,
          "window_size": ...,
          "num_windows": ...,
          "values": {
            "T7": {"theta": [...], "alpha": [...], "betaL": [...], "betaH": [...], "gamma": [...]},
            "T8": {...}
          }
        }
        """
        data = dict(meta)
        data["values"] = values

        # Crea la cartella se non esiste
        folder = os.path.dirname(output_path)
        if folder and not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)

        if os.path.exists(output_path):
            os.remove(output_path)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        print(f"Salvato: {output_path}")
        return output_path

    def plot_step(self, data, step_name, sample_rate=128, channel_labels=None,
                  output_folder='emotiv_preprocessing/plots', max_print_samples=10):
        """
        Stampa un riepilogo sintetico dei dati (non tutto) e salva + mostra un singolo grafico
        contenente entrambi i canali (T7 e T8) per lo step corrente. Nessun padding ai bordi
        dei dati nel grafico (asse X e Y limitati esattamente ai min/max dei dati).
        """
        if data is None:
            print(f"[{step_name}] Dati None")
            return None

        os.makedirs(output_folder, exist_ok=True)

        n_samples, n_channels = data.shape
        if channel_labels is None:
            # default esplicito a T7 e T8
            channel_labels = ['T7', 'T8'][:n_channels]
        else:
            channel_labels = channel_labels[:n_channels]

        # Stampa sintetica: shape e primi valori per canale
        print(f"[{step_name}] shape: {data.shape}")
        for ch_idx in range(n_channels):
            vals = data[:max_print_samples, ch_idx]
            label = channel_labels[ch_idx] if ch_idx < len(channel_labels) else f"Ch{ch_idx}"
            print(f"[{step_name}] {label} first_{len(vals)}: {vals.tolist()}")

        # Tempo relativo
        t = np.arange(n_samples) / sample_rate

        # Plot unico con entrambi i canali
        fig, ax = plt.subplots(figsize=(12, 4))
        colors = ['C0', 'C1', 'C2', 'C3']
        for ch_idx in range(n_channels):
            lbl = channel_labels[ch_idx] if ch_idx < len(channel_labels) else f"Ch{ch_idx}"
            ax.plot(t, data[:, ch_idx], color=colors[ch_idx % len(colors)], label=lbl)

        ax.set_title(f"{step_name}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("uV")

        # Impostare i limiti esatti sui dati (nessun padding ai bordi)
        if n_samples > 0:
            ax.set_xlim(t[0], t[-1])
        data_min = float(np.min(data))
        data_max = float(np.max(data))
        if data_min == data_max:
            # se tutti i valori uguali, creare piccolo range per visualizzazione
            delta = abs(data_min) * 0.001 if data_min != 0 else 1e-6
            ax.set_ylim(data_min - delta, data_max + delta)
        else:
            ax.set_ylim(data_min, data_max)

        ax.margins(x=0, y=0)  # rimuove eventuali margini automatici
        ax.legend(loc='upper right')

        out_path = os.path.join(output_folder, f"plot_{step_name}.png")
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.show()
        # plt.close(fig)

        return out_path


if __name__ == "__main__":
    analyzer = EmotivAnalyzer()
    input_file = constants.STROOP_PATH
    if not os.path.exists(input_file):
        print(f"Errore: Il file {input_file} non esiste.")
        exit()

    file_ext = os.path.splitext(input_file)[1].lower()
    if file_ext == '.edf':
        print(f"Caricamento file EDF: {input_file}")
        eeg_data, channel_labels = analyzer.load_edf_data(input_file)
    elif file_ext == '.csv':
        print(f"Caricamento file CSV: {input_file}")
        eeg_data, channel_labels = analyzer.load_csv_data(input_file)
    else:
        print(f"Errore: Formato file non supportato ({file_ext}). Usa .edf o .csv")
        exit()

    print(f"Dati caricati: {eeg_data.shape[0]} campioni, {eeg_data.shape[1]} canali")
    print(f"Canali: {channel_labels}")

    sample_rate = getattr(constants, "SAMPLE_RATE", 128)

    # analyzer.plot_and_print_step(eeg_data, "eegdata", sample_rate=sample_rate, channel_labels=channel_labels)

    step1_data = analyzer.limit_slew_rate(eeg_data)
    # analyzer.plot_step(step1_data, "step1_limit_slew", sample_rate=sample_rate, channel_labels=channel_labels)

    step2_data = analyzer.high_pass_filter(step1_data)
    # analyzer.plot_step(step2_data, "step2_high_pass", sample_rate=sample_rate, channel_labels=channel_labels)

    # step3_data = analyzer.rereference(step2_data, method='from_mean')
    step3_data = analyzer.trim_edges(step2_data, sample_rate=sample_rate)
    # analyzer.plot_step(step3_data, "step3_trim", sample_rate=sample_rate, channel_labels=channel_labels)

    meta, values = analyzer.compute_band_power_windows(step3_data, sample_rate=sample_rate, window_size_sec=2)
    save_path = analyzer.save_windows_to_json(meta, values, output_path=f'emotiv_preprocessing/band_powers_windows.json')
