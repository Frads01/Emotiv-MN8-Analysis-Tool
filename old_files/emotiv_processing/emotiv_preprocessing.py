import numpy as np
import pandas as pd
import scipy.signal as signal
import pyedflib
import json
import matplotlib.pyplot as plt
import CONSTANTS as C


class EmotivPipeline:
    def __init__(self):
        self.fs = C.SAMPLING_FREQ_HZ
        self.n_samples = C.EPOCH_SAMPLES
        self.window = np.hanning(self.n_samples)

    def load_data(self, file_path):
        """ Carica i dati raw da EDF o CSV. """
        print(f"Caricamento file: {file_path}")
        if file_path.endswith('.edf'):
            return self._read_edf(file_path)
        elif file_path.endswith('.csv'):
            return self._read_csv(file_path)
        else:
            raise ValueError("Formato file non supportato. Usa .edf o .csv")

    def _read_edf(self, path):
        f = pyedflib.EdfReader(path)
        labels = f.getSignalLabels()
        data = []
        for i in range(len(labels)):
            data.append(f.readSignal(i))
        f.close()
        df = pd.DataFrame(np.array(data).T, columns=labels)
        return df

    def _read_csv(self, path):
        try:
            df = pd.read_csv(path, skiprows=1)
        except:
            df = pd.read_csv(path)
        return df

    def apply_filter(self, data_array):
        """ Applica il filtro IIR (3dB a 0.5Hz) """
        b = C.FILTER_COEFFS["b"]
        a = C.FILTER_COEFFS["a"]
        return signal.lfilter(b, a, data_array)

    def calculate_bands(self, raw_channel_data):
        """ Esegue la pipeline completa su un singolo canale. """
        step_samples = int(C.SAMPLING_FREQ_HZ * C.STEP_SEC)
        total_samples = len(raw_channel_data)
        results = []

        # Loop a finestra scorrevole
        for start in range(0, total_samples - self.n_samples, step_samples):
            end = start + self.n_samples
            segment = raw_channel_data[start:end]

            # 2. Windowing (Hanning)
            hanning_segment = segment * self.window

            # 3. FFT
            fft_vals = np.fft.rfft(hanning_segment)
            mag_sq = np.abs(fft_vals) ** 2

            # Calcolo PSD
            psd = mag_sq / (self.fs * np.sum(self.window ** 2))
            # psd[1:-1] *= 2

            freqs = np.fft.rfftfreq(self.n_samples, 1 / self.fs)

            # 4. Estrazione Bande
            epoch_bands = {'time_start': start / self.fs}
            for band_name, (low_f, high_f) in C.BANDS.items():
                idx_min = np.argmax(freqs >= low_f)
                idx_max = np.argmax(freqs >= high_f)
                if idx_max == 0: idx_max = len(psd)
                epoch_bands[band_name] = np.mean(psd[idx_min:idx_max])

            results.append(epoch_bands)

        return pd.DataFrame(results)

    def calculate_bands_welch(self, raw_channel_data):
        """
        Calcola le bande usando il metodo di Welch (standard scientifico).
        È più robusto della FFT semplice e gestisce meglio la normalizzazione.
        """
        step_samples = int(C.SAMPLING_FREQ_HZ * C.STEP_SEC)
        total_samples = len(raw_channel_data)
        results = []

        # Loop a finestra scorrevole
        # Nota: range parte da 0 per non saltare i primi 2 secondi
        for start in range(0, total_samples - self.n_samples, step_samples):
            end = start + self.n_samples
            segment = raw_channel_data[start:end]

            # Calcolo PSD con metodo Welch
            freqs, psd = signal.welch(
                x=segment,
                fs=float(self.fs),  # Casting esplicito a float
                window='hann',  # Usa 'hann', è lo standard moderno
                nperseg=n_per_seg,  # Casting esplicito a int
                scaling='density',
                detrend='linear'  # Rimuove il drift. Se crasha ancora, metti 'constant'
            )
            # Estrazione Bande
            epoch_bands = {'time_start': end / self.fs}  # Time stamp alla fine della finestra

            for band_name, (low_f, high_f) in C.BANDS.items():
                mask = (freqs >= low_f) & (freqs <= high_f)

                if np.sum(mask) > 0:
                    epoch_bands[band_name] = np.mean(psd[mask])
                else:
                    epoch_bands[band_name] = 0.0

            results.append(epoch_bands)

        df = pd.DataFrame(results)

        # Opzionale: Applicare un leggero smoothing finale per matchare l'estetica Emotiv
        # Emotiv usa molto smoothing visivo
        df_smoothed = df.rolling(window=4, min_periods=1).mean()
        # Rimettiamo la colonna time_start originale perché il rolling la sfalsa/cancella se non attento
        df_smoothed['time_start'] = df['time_start']

        return df_smoothed

    def run(self, file_path):
        # 1. Carica Dati
        df_raw = self.load_data(file_path)

        # Filtro canali
        eeg_channels = [col for col in df_raw.columns if col == 'T7' or col == 'T8']
        all_results = {}

        print(f"Elaborazione canali: {eeg_channels}")

        for channel in eeg_channels:
            data = df_raw[channel].values
            # universal_plot(pd.DataFrame({channel: data}), title="Raw EEG Signal")

            data_filtered = self.apply_filter(data)[int(self.fs):]
            # universal_plot(pd.DataFrame({channel: data_filtered}), title="Raw EEG Signal")

            df_bands = self.calculate_bands_welch(data_filtered)

            df_bands_smoothed = df_bands.rolling(window=3, min_periods=1).mean()
            df_bands_smoothed['channel'] = channel
            all_results[channel] = df_bands_smoothed

        return all_results, df_raw  # Ritorno anche df_raw per poterlo graficare


# --- FUNZIONI DI SUPPORTO (JSON & PLOT) ---

def save_results_to_json(results_dict, output_filename="results.json"):
    """
    Salva il dizionario dei risultati (contiene DataFrame) in un file JSON.
    """
    json_ready_dict = {}

    for channel, df in results_dict.items():
        # Convertiamo il DataFrame in una lista di dizionari (records)
        json_ready_dict[channel] = df.to_dict(orient='records')

    with open(output_filename, 'w') as f:
        json.dump(json_ready_dict, f, indent=4)

    print(f"Risultati salvati correttamente in: {output_filename}")


def universal_plot(data, title="Data Plot", show=True):
    """
    Funzione universale per graficare sia segnali EEG Raw che Bande di Potenza.
    Rileva automaticamente il tipo di dato in base alle colonne.
    """
    plt.figure(figsize=(12, 6))

    # CASO 1: È un DataFrame di Bande di Potenza (contiene colonne come 'alpha', 'theta')
    # Verifica se una delle chiavi delle bande è presente nelle colonne
    if isinstance(data, pd.DataFrame) and any(b in data.columns for b in C.BANDS.keys()):
        # Asse X: Tempo
        x = data['time_start']

        # Plot di ogni banda definita in constants
        for band in C.BANDS.keys():
            if band in data.columns:
                plt.plot(x, data[band], label=band)

        plt.ylabel(r'Power Spectral Density ($\mu V^2 / Hz$)')
        plt.xlabel('Time (s)')
        plt.legend(loc='upper right')

        # Aggiungi info canale se presente
        if 'channel' in data.columns:
            title = f"{title} - Channel {data['channel'].iloc[0]}"

    # CASO 2: È un DataFrame di EEG Raw (contiene colonne T7, T8, o Time)
    elif isinstance(data, pd.DataFrame):
        # Cerchiamo di capire qual è l'asse temporale
        if 'Time' in data.columns:
            x = data['Time']
        else:
            # Creiamo un asse temporale basato sull'indice e FS
            x = np.arange(len(data)) / C.SAMPLING_FREQ_HZ

        # Plot dei canali EEG (T7, T8)
        channels_to_plot = [c for c in data.columns if c in ['T7', 'T8']]
        if not channels_to_plot:
            channels_to_plot = data.columns[:2]  # Fallback: plotta i primi 2 canali se non trova T7/T8

        for col in channels_to_plot:
            # Rimuoviamo l'offset DC per visualizzare meglio il segnale nel grafico
            sig = data[col] - data[col].mean()
            plt.plot(x, sig, label=col, alpha=0.8, linewidth=0.8)

        plt.ylabel(r'Amplitude ($\mu V$)')
        plt.xlabel('Time (s)')
        plt.legend(loc='upper right')

    # CASO 3: Fallback (Array numpy semplice)
    else:
        plt.plot(data)
        plt.ylabel('Value')

    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if show:
        plt.show()


# --- MAIN ---
if __name__ == "__main__":
    pipeline = EmotivPipeline()

    # Seleziona il file target dalle costanti
    target_file = C.BLCLOSED_PATH
    output_json = "analysis_results.json"

    try:
        # Esecuzione Pipeline
        # Nota: ho modificato run() per ritornare anche i dati raw per il grafico
        results_bands, raw_data = pipeline.run(target_file)

        # 1. Salvataggio JSON
        save_results_to_json(results_bands, output_json)

        # 2. Visualizzazione Grafici

        # Grafico A: Segnale EEG Grezzo (Primi 10 secondi per chiarezza)
        print("Generazione grafico segnale grezzo...")
        universal_plot(raw_data, title="Raw EEG Signal")

        # Grafico B: Bande di Potenza (Per ogni canale elaborato)
        print("Generazione grafico bande di potenza...")
        for ch, df_res in results_bands.items():
            universal_plot(df_res, title=f"Power Bands Analysis")

    except FileNotFoundError:
        print(f"Errore: Il file {target_file} non è stato trovato. Verifica i percorsi in constants.py")
    except Exception as e:
        print(f"Errore durante l'elaborazione: {e}")
        import traceback

        traceback.print_exc()