import os
import matplotlib.pyplot as plt
import numpy as np
import CONSTANTS as cst


class AdvancedFeatures:
    """Calcola metriche avanzate per analisi con 2 canali (T7/T8)."""

    def calculate_hemispheric_asymmetry(self, task_bp):
        """
        Calcola asimmetria emisferica: log(T8) - log(T7) per tutte le bande.
        """
        print(f"Computing hemispheric asymmetry...")

        asym_res = []

        # Per ogni epoca
        for epoch in task_bp:
            epoch_data = {
                'epoch_idx': epoch['epoch_idx'],
                'start_timestamp': epoch['start_timestamp'],
                'start_timestamp_rel': epoch['start_timestamp_rel'],
                'tmin': epoch['tmin'],
                'tmax': epoch['tmax'],
                'asymmetry': {},
                'dominance': {}
            }

            # Calcola asimmetria per ogni banda
            for band in cst.BANDS.keys():
                t7_val = epoch['bandpower']['T7'][band]
                t8_val = epoch['bandpower']['T8'][band]

                # Asimmetria logaritmica
                asym = np.log(t8_val + 1e-10) - np.log(t7_val + 1e-10)

                # Determina dominanza
                if asym > 0.1:
                    dominance = 'right'
                elif asym < -0.1:
                    dominance = 'left'
                else:
                    dominance = 'balanced'

                epoch_data['asymmetry'][band] = float(asym)
                epoch_data['dominance'][band] = dominance

            asym_res.append(epoch_data)

        # Calcola statistiche aggregate per banda
        asym_stats = {}

        for band in cst.BANDS.keys():
            timeline = [e['asymmetry'][band] for e in asym_res]
            dominance_timeline = [e['dominance'][band] for e in asym_res]

            timeline = np.array(timeline)
            mean_asym = float(np.mean(timeline))

            # Determina emisfero dominante globale
            if mean_asym > 0.1:
                dominant = 'right'
            elif mean_asym < -0.1:
                dominant = 'left'
            else:
                dominant = 'balanced'

            asym_stats[band] = {
                'mean': mean_asym,
                'std': float(np.std(timeline)),
                'median': float(np.median(timeline)),
                'min': float(np.min(timeline)),
                'max': float(np.max(timeline)),
                'dominant_hemisphere': dominant,
                'percent_left': float(dominance_timeline.count('left') / len(dominance_timeline) * 100),
                'percent_right': float(dominance_timeline.count('right') / len(dominance_timeline) * 100),
                'percent_balanced': float(dominance_timeline.count('balanced') / len(dominance_timeline) * 100)
            }

        print(f"  Asymmetry computed: {len(asym_res)} epochs, {len(asym_stats)} bands")

        return asym_res, asym_stats


    def calculate_temporal_metrics(self, task_bp, window_size=10):
        """
        Calcola evoluzione temporale di entropia e varianza per ogni banda e canale.
        """
        from scipy.stats import entropy as scipy_entropy


        # Raccogli timeline per banda e canale
        timelines = {}
        for band in cst.BANDS.keys():
            timelines[band] = {
                'T7': [],
                'T8': []
            }

        for epoch in task_bp:
            for band in cst.BANDS.keys():
                timelines[band]['T7'].append(epoch['bandpower']['T7'][band])
                timelines[band]['T8'].append(epoch['bandpower']['T8'][band])

        # Converti in numpy arrays
        for band in cst.BANDS.keys():
            for ch in ['T7', 'T8']:
                timelines[band][ch] = np.array(timelines[band][ch])

        # Calcola metriche per ogni epoca (con finestra mobile)
        temporal_res = []

        for i, epoch in enumerate(task_bp):
            epoch_data = {
                'epoch_idx': epoch['epoch_idx'],
                'start_timestamp': epoch['start_timestamp'],
                'start_timestamp_rel': epoch['start_timestamp_rel'],
                'tmin': epoch['tmin'],
                'tmax': epoch['tmax'],
                'variance': {},
                'entropy': {}
            }

            # Per ogni banda e canale
            for band in cst.BANDS.keys():
                epoch_data['variance'][band] = {}
                epoch_data['entropy'][band] = {}

                for ch in ['T7', 'T8']:
                    # Definisci finestra centrata sull'epoca corrente
                    start_idx = max(0, i - window_size // 2)
                    end_idx = min(len(timelines[band][ch]), i + window_size // 2 + 1)

                    window = timelines[band][ch][start_idx:end_idx]

                    # Varianza nella finestra
                    variance = float(np.var(window))

                    # Entropia nella finestra
                    if len(window) > 5:
                        hist, _ = np.histogram(window, bins=10, density=True)
                        hist = hist[hist > 0]
                        entr = float(scipy_entropy(hist))
                    else:
                        entr = 0.0

                    epoch_data['variance'][band][ch] = variance
                    epoch_data['entropy'][band][ch] = entr

            temporal_res.append(epoch_data)

        # Calcola statistiche aggregate (su tutta la timeline)
        temporal_stats = {}

        for band in cst.BANDS.keys():
            temporal_stats[band] = {}

            for ch in ['T7', 'T8']:
                # Estrai le timeline di varianza ed entropia
                variance_timeline = np.array([e['variance'][band][ch] for e in temporal_res])
                entropy_timeline = np.array([e['entropy'][band][ch] for e in temporal_res])

                # Statistiche sulla varianza nel tempo
                temporal_stats[band][ch] = {
                    'variance': {
                        'mean': float(np.mean(variance_timeline)),
                        'std': float(np.std(variance_timeline)),
                        'median': float(np.median(variance_timeline)),
                        'min': float(np.min(variance_timeline)),
                        'max': float(np.max(variance_timeline))
                    },
                    'entropy': {
                        'mean': float(np.mean(entropy_timeline)),
                        'std': float(np.std(entropy_timeline)),
                        'median': float(np.median(entropy_timeline)),
                        'min': float(np.min(entropy_timeline)),
                        'max': float(np.max(entropy_timeline))
                    }
                }

        print(f"  Temporal metrics computed: {len(temporal_res)} epochs, {len(temporal_stats)} bands")

        return temporal_res, temporal_stats


class TFR:
    # In features.py, nella classe TFR
    def calculate_tfr(self, raw_segment, baseline_tfr=None, mode='percent'):
            """
            Calcola TFR continuo da raw segment.
            Se baseline_tfr è fornito, normalizza. Altrimenti restituisce TFR grezzo.

            Parameters:
            -----------
            raw_segment : mne.io.Raw
                Segmento raw (baseline o task)
            baseline_tfr : dict or None
                TFR del baseline per normalizzazione. Se None, restituisce TFR raw.
            mode : str
                Modalità normalizzazione: 'percent', 'ratio', 'logratio', 'zscore', 'db'

            Returns:
            --------
            tfr_dict : dict
                Dizionario con 'data', 'times', 'freqs', 'ch_names'
            """
            from mne.time_frequency import tfr_array_morlet

            # Configurazione
            freqs = np.arange(4, 46, 0.5)
            n_cycles = freqs / 2.0

            print(f"Computing TFR...")
            print(f"  Duration: {raw_segment.times[-1]:.2f}s")
            print(f"  Frequencies: {freqs[0]}-{freqs[-1]} Hz ({len(freqs)} bins)")

            # Estrai dati
            data = raw_segment.get_data(picks=['T7', 'T8'])
            sfreq = raw_segment.info['sfreq']

            # Calcola TFR
            tfr_data = tfr_array_morlet(
                data[np.newaxis, :, :],  # (1, n_channels, n_times)
                sfreq=sfreq,
                freqs=freqs,
                n_cycles=n_cycles,
                use_fft=True,
                decim=2,
                output='power',
                n_jobs=-1,
                verbose=False
            )[0]  # (n_channels, n_freqs, n_times)

            times = np.arange(tfr_data.shape[-1]) / (sfreq / 2)

            print(f"  TFR computed: {tfr_data.shape}")

            # Normalizzazione (se baseline fornito)
            if baseline_tfr is not None:
                print(f"  Applying normalization (mode={mode})...")

                # Baseline power: media temporale
                baseline_power = baseline_tfr['data'].mean(axis=-1, keepdims=True)

                if mode == 'percent':
                    tfr_data = ((tfr_data - baseline_power) / (baseline_power + 1e-10)) * 100
                elif mode == 'ratio':
                    tfr_data = tfr_data / (baseline_power + 1e-10)
                elif mode == 'logratio':
                    tfr_data = np.log(tfr_data / (baseline_power + 1e-10))
                elif mode == 'zscore':
                    baseline_std = baseline_tfr['data'].std(axis=-1, keepdims=True)
                    tfr_data = (tfr_data - baseline_power) / (baseline_std + 1e-10)
                elif mode == 'db':
                    tfr_data = 10 * np.log10(tfr_data / (baseline_power + 1e-10))
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                print(f"  Normalization complete")

            return {
                'data': tfr_data,
                'times': times,
                'freqs': freqs,
                'ch_names': ['T7', 'T8']
            }


class AFPlot:
    def plot_asymmetry_evolution(self, asym_res, asym_stats, task_name):
        """
        Plotta evoluzione temporale dell'asimmetria emisferica per tutte le bande.

        Parameters:
        -----------
        asym_res : list of dict
            Array con asimmetria per ogni epoca
        asym_stats : dict
            Statistiche aggregate per banda
        task_name : str
            Nome del task
        """
        if not cst.PLOT_ASYM:
            return

        print(f"Plotting asymmetry evolution for {task_name}...")

        # Estrai timeline temporale
        times = np.array([e['start_timestamp_rel'] for e in asym_res])

        # Crea subplot per ogni banda
        n_bands = len(cst.BANDS)
        fig, axes = plt.subplots(n_bands, 1, figsize=(16, 3 * n_bands), sharex=True)

        if n_bands == 1:
            axes = [axes]

        for idx, (band, (fmin, fmax)) in enumerate(cst.BANDS.items()):
            ax = axes[idx]

            # Estrai asimmetria per questa banda
            asymmetry = np.array([e['asymmetry'][band] for e in asym_res])
            dominance = [e['dominance'][band] for e in asym_res]

            # Riempi background in base a dominanza
            for i in range(len(times) - 1):
                if dominance[i] == 'right':
                    ax.axvspan(times[i], times[i + 1], alpha=0.2, color='red')
                elif dominance[i] == 'left':
                    ax.axvspan(times[i], times[i + 1], alpha=0.2, color='blue')
                else:
                    ax.axvspan(times[i], times[i + 1], alpha=0.1, color='gray')

            # Plot linea asimmetria
            ax.plot(times, asymmetry, linewidth=1.5, color='black', label='Asymmetry')

            # Linea zero tratteggiata
            ax.axhline(0, color='black', linestyle='--', alpha=0.7)

            # Soglie dominanza
            ax.axhline(0.1, color='red', linestyle=':', alpha=0.4)
            ax.axhline(-0.1, color='blue', linestyle=':', alpha=0.4)

            # Styling
            ax.set_ylabel(f'{band.upper()}\n({fmin}-{fmax} Hz)\nAsymmetry Index (a.u.)', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.2, linewidth=0.5)

            # Info dominanza
            dominant = asym_stats[band]['dominant_hemisphere']
            percent_left = asym_stats[band]['percent_left']
            percent_right = asym_stats[band]['percent_right']

            info_text = f"Dominant: {dominant.upper()} | L:{percent_left:.1f}% R:{percent_right:.1f}%"
            ax.text(0.02, 0.95, info_text, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

        # Formattazione asse X
        axes[-1].set_xlabel('Time (MM:SS)', fontsize=11, fontweight='bold')

        # Tick ogni 10 secondi in formato MM:SS
        from matplotlib.ticker import FuncFormatter, MultipleLocator

        def time_formatter(x, pos):
            mins = int(x // 60)
            secs = int(x % 60)
            return f"{mins:02d}:{secs:02d}"

        axes[-1].xaxis.set_major_locator(MultipleLocator(10))  # Tick ogni 10s
        axes[-1].xaxis.set_major_formatter(FuncFormatter(time_formatter))
        axes[-1].set_xlim(times[0], times[-1])

        # Titolo
        fig.suptitle(f'{task_name} - Hemispheric Asymmetry Evolution [log(T8) - log(T7)]',
                     fontsize=14, fontweight='bold')

        plt.tight_layout()

        # Salva
        save_path = os.path.join(self.save_dir, f"asymmetry_{task_name}.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved asymmetry plot to: {save_path}")

        plt.show()

    def plot_temporal_metrics_evolution(self, temporal_res, temporal_stats, task_name):
        """
        Plotta evoluzione di varianza ed entropia per tutte le bande.

        Parameters:
        -----------
        temporal_res : list of dict
            Array con varianza/entropia per ogni epoca
        temporal_stats : dict
            Statistiche aggregate
        task_name : str
            Nome del task
        """
        if not cst.PLOT_TEMP:
            return

        print(f"Plotting temporal metrics evolution for {task_name}...")

        # Estrai timeline temporale
        times = np.array([e['start_timestamp_rel'] for e in temporal_res])

        # Crea figura con 2 colonne: Variance | Entropy
        n_bands = len(cst.BANDS)
        fig, axes = plt.subplots(n_bands, 2, figsize=(18, 3 * n_bands), sharex=True)

        if n_bands == 1:
            axes = axes.reshape(1, -1)

        for idx, (band, (fmin, fmax)) in enumerate(cst.BANDS.items()):
            ax_var = axes[idx, 0]
            ax_entr = axes[idx, 1]

            # Estrai dati per T7 e T8
            variance_t7 = np.array([e['variance'][band]['T7'] for e in temporal_res])
            variance_t8 = np.array([e['variance'][band]['T8'] for e in temporal_res])

            entropy_t7 = np.array([e['entropy'][band]['T7'] for e in temporal_res])
            entropy_t8 = np.array([e['entropy'][band]['T8'] for e in temporal_res])

            # --- VARIANCE SUBPLOT ---
            ax_var.plot(times, variance_t7, linewidth=1.5, color='blue', label='T7 (Left)')
            ax_var.plot(times, variance_t8, linewidth=1.5, color='red', label='T8 (Right)')

            # Linea zero tratteggiata
            ax_var.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)

            ax_var.set_ylabel(f'{band.upper()}\n({fmin}-{fmax} Hz)\nVariance (µV²)', fontsize=10, fontweight='bold')
            ax_var.grid(True, alpha=0.2, linewidth=0.5)
            ax_var.legend(loc='upper right', fontsize=8, framealpha=0.9)
            ax_var.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

            # --- ENTROPY SUBPLOT ---
            ax_entr.plot(times, entropy_t7, linewidth=1.5, color='blue', label='T7 (Left)')
            ax_entr.plot(times, entropy_t8, linewidth=1.5, color='red', label='T8 (Right)')

            # Linea zero tratteggiata
            ax_entr.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.7)

            ax_entr.set_ylabel(f'{band.upper()}\n({fmin}-{fmax} Hz)\nEntropy (nats)', fontsize=10, fontweight='bold')
            ax_entr.grid(True, alpha=0.2, linewidth=0.5)
            ax_entr.legend(loc='upper right', fontsize=8, framealpha=0.9)

        # Formattazione asse X
        from matplotlib.ticker import FuncFormatter, MultipleLocator

        def time_formatter(x, pos):
            mins = int(x // 60)
            secs = int(x % 60)
            return f"{mins:02d}:{secs:02d}"

        for ax in [axes[-1, 0], axes[-1, 1]]:
            ax.set_xlabel('Time (MM:SS)', fontsize=11, fontweight='bold')
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.xaxis.set_major_formatter(FuncFormatter(time_formatter))
            ax.set_xlim(times[0], times[-1])

        # Titoli colonne
        axes[0, 0].set_title('Variance (Local Window)', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Entropy (Local Window)', fontsize=12, fontweight='bold')

        # Titolo generale
        fig.suptitle(f'{task_name} - Temporal Stability Metrics Evolution',
                     fontsize=14, fontweight='bold', y=0.995)

        plt.tight_layout()

        # Salva
        save_path = os.path.join(self.save_dir, f"temporal_metrics_{task_name}.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved temporal metrics plot to: {save_path}")

        plt.show()

    def plot_tfr(self, tfr_data, task_name, show_erd_ers_labels=True):
        """
        Plotta Time-Frequency Representation per entrambi i canali con asimmetria.

        Parameters:
        -----------
        tfr_data : dict
            Dizionario con 'data', 'times', 'freqs', 'ch_names'
        task_name : str
            Nome del task
        show_erd_ers_labels : bool
            Se True, mostra labels ERD/ERS per interpretazione
        """
        if not cst.PLOT_TFR:
            return

        print(f"Plotting TFR for {task_name}...")

        # Estrai da dict
        times = tfr_data['times']
        freqs = tfr_data['freqs']
        ch_names = tfr_data['ch_names']
        data = tfr_data['data']

        t7_idx = ch_names.index('T7')
        t8_idx = ch_names.index('T8')
        data_t7 = data[t7_idx]
        data_t8 = data[t8_idx]

        # Crea figura con 3 subplot: T7, T8, Asymmetry
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], width_ratios=[20, 1],
                              hspace=0.25, wspace=0.05)

        # Determina limiti colormap simmetrici
        vmax = np.percentile(np.abs(np.concatenate([data_t7.flatten(), data_t8.flatten()])), 98)
        vmin = -vmax

        # --- SUBPLOT 1: T7 ---
        ax1 = fig.add_subplot(gs[0, 0])

        im1 = ax1.pcolormesh(times, freqs, data_t7,
                             cmap='RdBu_r', shading='auto',
                             vmin=float(vmin), vmax=float(vmax))

        ax1.set_ylabel('Frequency (Hz)', fontsize=11)
        ax1.set_title(f'T7 (Left Hemisphere)', fontsize=12, fontweight='bold')

        # Aggiungi linee per le bande (solo quelle TFR)
        self._add_band_annotations(ax1, times, freqs)

        # Labels ERD/ERS
        if show_erd_ers_labels:
            ax1.text(0.02, 0.98, 'ERS (↑ power)', transform=ax1.transAxes,
                     va='top', ha='left', color='darkred', fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))
            ax1.text(0.02, 0.02, 'ERD (↓ power)', transform=ax1.transAxes,
                     va='bottom', ha='left', color='darkblue', fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

        ax1.set_xlim(times[0], times[-1])
        ax1.set_ylim(freqs[0], freqs[-1])

        # Formatta asse X in MM:SS
        self._format_time_axis(ax1)

        # Colorbar per T7
        cax1 = fig.add_subplot(gs[0, 1])
        cbar1 = plt.colorbar(im1, cax=cax1, label='Power Change (%)')
        cbar1.ax.axhline(y=0, color='black', linewidth=1.5, linestyle='--')

        # --- SUBPLOT 2: T8 ---
        ax2 = fig.add_subplot(gs[1, 0], sharex=ax1, sharey=ax1)

        im2 = ax2.pcolormesh(times, freqs, data_t8,
                             cmap='RdBu_r', shading='auto',
                             vmin=float(vmin), vmax=float(vmax))

        ax2.set_ylabel('Frequency (Hz)', fontsize=11)
        ax2.set_title(f'T8 (Right Hemisphere)', fontsize=12, fontweight='bold')

        self._add_band_annotations(ax2, times, freqs)

        if show_erd_ers_labels:
            ax2.text(0.02, 0.98, 'ERS (↑ power)', transform=ax2.transAxes,
                     va='top', ha='left', color='darkred', fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))
            ax2.text(0.02, 0.02, 'ERD (↓ power)', transform=ax2.transAxes,
                     va='bottom', ha='left', color='darkblue', fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

        self._format_time_axis(ax2)

        # Colorbar per T8
        cax2 = fig.add_subplot(gs[1, 1])
        cbar2 = plt.colorbar(im2, cax=cax2, label='Power Change (%)')
        cbar2.ax.axhline(y=0, color='black', linewidth=1.5, linestyle='--')

        # --- SUBPLOT 3: Asymmetry ---
        ax3 = fig.add_subplot(gs[2, 0], sharex=ax1, sharey=ax1)

        # Calcola asimmetria
        power_rel_t7 = 1 + (data_t7 / 100.0)
        power_rel_t8 = 1 + (data_t8 / 100.0)

        epsilon = 1e-10
        asymmetry = np.log(power_rel_t8 + epsilon) - np.log(power_rel_t7 + epsilon)

        asym_max = np.percentile(np.abs(asymmetry), 95)

        im3 = ax3.pcolormesh(times, freqs, asymmetry,
                             cmap='RdBu_r', shading='auto',
                             vmin=-float(asym_max), vmax=float(asym_max))

        ax3.set_xlabel('Time (MM:SS)', fontsize=11)
        ax3.set_ylabel('Frequency (Hz)', fontsize=11)
        ax3.set_title(f'Hemispheric Asymmetry [log(T8/baseline) - log(T7/baseline)]',
                      fontsize=12, fontweight='bold')

        # Bande per asymmetry (stile diverso)
        for band_name, (fmin, fmax) in cst.BANDS.items():
            ax3.axhline(fmin, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
            ax3.axhline(fmax, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
            ax3.text(times[-1] * 0.98, (fmin + fmax) / 2,
                     band_name.upper(), color='black',
                     va='center', ha='right', fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Annotazioni asimmetria
        ax3.text(0.02, 0.98, '← Left Dominance', transform=ax3.transAxes,
                 va='top', ha='left', color='blue', fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9))
        ax3.text(0.98, 0.98, 'Right Dominance →', transform=ax3.transAxes,
                 va='top', ha='right', color='red', fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9))

        self._format_time_axis(ax3)

        # Colorbar per asymmetry
        cax3 = fig.add_subplot(gs[2, 1])
        cbar3 = plt.colorbar(im3, cax=cax3, label='Asymmetry Index')
        cbar3.ax.axhline(y=0, color='black', linewidth=2)

        # Titolo generale
        duration_mins = int(times[-1] // 60)
        duration_secs = int(times[-1] % 60)
        fig.suptitle(
            f'{task_name} - Time-Frequency Representation (Duration: {duration_mins:02d}:{duration_secs:02d})\nNormalized to Resting State',
            fontsize=16, fontweight='bold', y=0.995)

        plt.tight_layout()

        # Salva
        save_path = os.path.join(self.save_dir, f"tfr_{task_name}.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved TFR plot to: {save_path}")

        plt.show()