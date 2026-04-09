from . import *
from .utils import *
import shutil


class ComparisonPlotter:
    def __init__(self, save_dir=None, analysis_corr_dir=None, base_dir=None, reset_dir=False):
        self.analysis_corr_dir = analysis_corr_dir
        self.base_dir = base_dir

        if save_dir:
            self.save_dir = save_dir
            self.plots_root = os.path.dirname(save_dir)
        elif base_dir:
            results_base = self._resolve_results_session_dir(base_dir) or base_dir
            self.plots_root = os.path.join(results_base, 'PLOTS')
            self.save_dir = os.path.join(self.plots_root, 'statistic_plots')
        else:
            self.plots_root = 'PLOTS'
            self.save_dir = os.path.join(self.plots_root, 'statistic_plots')

        if reset_dir and self.plots_root and os.path.isdir(self.plots_root):
            shutil.rmtree(self.plots_root)

        os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def _resolve_results_session_dir(records_session_dir: str | None) -> str | None:
        if not records_session_dir:
            return records_session_dir

        norm_path = os.path.normpath(records_session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]

        for i, part in enumerate(parts):
            if part.lower() == 'records':
                parts[i] = 'results'
                mapped_tail = os.path.join(*parts) if parts else ''
                if has_root:
                    mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
                return f"{drive}{mapped_tail}" if drive else mapped_tail

        return records_session_dir

    def _resolve_analysis_corr_dir(self):
        if self.analysis_corr_dir and os.path.isdir(self.analysis_corr_dir):
            return self.analysis_corr_dir

        cwd_candidate = os.path.join(os.getcwd(), 'ANALYSIS_CORR')
        if os.path.isdir(cwd_candidate):
            return cwd_candidate

        return None

    def _load_comparison_csv(self, filename):
        base_dir = self._resolve_analysis_corr_dir()
        if not base_dir:
            return None

        fpath = os.path.join(base_dir, filename)
        if not os.path.isfile(fpath):
            return None

        try:
            return pd.read_csv(fpath)
        except Exception as e:
            print(f"[plotter] Errore lettura {filename}: {e}")
            return None

    def plot_curve_comparison(self, eeg_norm_global_files, emotiv_path, network_path=None):
        """
        Crea una finestra con subplot per i rapporti global normalizzati (tli, bar, ei)
        confrontandoli con le metriche Emotiv e i dati di inferenza (se disponibili).
        """
        import pandas as pd
        import matplotlib.pyplot as plt
        import numpy as np

        # 1. Caricamento EEG _norm_global
        eeg_dfs = {}
        t0, t1 = None, None
        t_global_start = None
        task_name = "Task"

        for fpath in eeg_norm_global_files:
            fname = os.path.basename(fpath).lower()
            df = pd.read_csv(fpath)
            if df.empty or 'start_timestamp' not in df.columns:
                continue
            
            # Estrae il nome del task dal percorso (la cartella selezionata dall'utente)
            # In CORRELATIONS.py l'utente seleziona task_dir, e i file sono cercati lì.
            # Il nome del task è solitamente il basename di task_dir.
            # Cerchiamo di risalire dal percorso del file norm_global.
            if task_name == "Task":
                # Se il file è in .../ANALYSIS_RES/arithmetic/1_cognitive_load/file.csv
                # Risaliamo finché non troviamo la cartella che non è numerata o è specifica.
                # Ma basandoci sulla richiesta "prima cartella selezionata", 
                # e sapendo che in run_plot_curve_comparison l'utente seleziona task_dir:
                path_parts = fpath.split(os.sep)
                if "ANALYSIS_RES" in path_parts:
                    idx = path_parts.index("ANALYSIS_RES")
                    if idx + 1 < len(path_parts):
                        task_name = path_parts[idx + 1]
                else:
                    # Fallback: basename della cartella superiore
                    task_name = os.path.basename(os.path.dirname(fpath))

            # Identifica la metrica (tli, bar, ei) dal nome file
            metric_key = None
            if 'load' in fname: metric_key = 'tli'
            elif 'stress' in fname: metric_key = 'bar'
            elif 'attention' in fname: metric_key = 'ei'
            
            if metric_key:
                eeg_dfs[metric_key] = df
                
                # Calcola il riferimento globale solo se non ancora impostato
                if t_global_start is None and 'start_timestamp' in df.columns and 'start_timestamp_rel' in df.columns:
                    t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]

                cur_t0 = df['start_timestamp'].min()
                cur_t1 = df['start_timestamp'].max()
                if t0 is None or cur_t0 < t0: t0 = cur_t0
                if t1 is None or cur_t1 > t1: t1 = cur_t1

        if not eeg_dfs or t0 is None or t_global_start is None:
            print("[plotter] Nessun dato EEG valido trovato per il plot.")
            return

        # 2. Caricamento Emotiv
        df_em = pd.read_csv(emotiv_path, header=1)
        # Ritaglio Emotiv sull'intervallo EEG [t0, t1]
        df_em = df_em[(df_em['Timestamp'] >= t0) & (df_em['Timestamp'] <= t1)].copy()

        # Interpoliamo linearmente le colonne di interesse per riempire i buchi
        cols_to_fix = ['PM.Attention.Scaled', 'PM.CognitiveStress.Scaled',
                       'PM.Attention.Raw', 'PM.CognitiveStress.Raw']
        for col in cols_to_fix:
            if col in df_em.columns:
                # 'limit_direction' assicura che vengano riempiti i buchi interni
                df_em[col] = df_em[col].interpolate(method='linear', limit_direction='both')

        # Normalizzazione Emotiv RAW [0,1]
        raw_cols = ['PM.Attention.Raw', 'PM.CognitiveStress.Raw']
        for col in raw_cols:
            if col in df_em.columns:
                vmin = df_em[col].min()
                vmax = df_em[col].max()
                if not pd.isna(vmin) and not pd.isna(vmax) and (vmax - vmin > 1e-12):
                    df_em[f"{col}_norm"] = (df_em[col] - vmin) / (vmax - vmin)

        # 3. Caricamento Inferenza (se disponibile), separata per dataset
        net_frames = {}
        if isinstance(network_path, dict):
            for ds_key in ('sam40', 'stew'):
                ds_path = network_path.get(ds_key)
                if ds_path and os.path.isfile(ds_path):
                    net_frames[ds_key] = pd.read_csv(ds_path)
        elif isinstance(network_path, str) and os.path.isfile(network_path):
            # Fallback legacy: singolo file passato dall'esterno
            ds_key = 'sam40' if 'sam40' in os.path.basename(network_path).lower() else 'stew'
            net_frames[ds_key] = pd.read_csv(network_path)

        def _time_formatter(val, pos):
            mins = int(val // 60)
            secs = int(val % 60)
            return f"{mins:02d}:{secs:02d}"

        # 4. Plotting
        metrics_to_plot = ['tli', 'bar', 'ei']
        fig, axes = plt.subplots(3, 3, figsize=(18, 14), sharex=True, sharey=True)

        for i, m_key in enumerate(metrics_to_plot):
            # axes[i, 0]: EEG vs Emotiv Scaled
            # axes[i, 1]: EEG vs Emotiv Raw Norm
            # axes[i, 2]: EEG vs Neural Net Inference
            
            # --- 1. EEG (Comune a tutte le colonne della riga) ---
            eeg_x = None
            eeg_y = None
            if m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                val_col = f'variations.ratio.{m_key}.avg'
                if val_col in df_m.columns:
                    eeg_x = df_m['start_timestamp_rel']
                    eeg_y = df_m[val_col]

            # --- 2. Emotiv ---
            base_name = 'PM.CognitiveStress' if m_key in ('tli', 'bar') else 'PM.Attention'
            em_scaled_col = f"{base_name}.Scaled"
            em_raw_norm_col = f"{base_name}.Raw_norm"
            em_x_rel = df_em['Timestamp'] - t_global_start

            # --- 3. Inferenza Rete ---
            net_x_rel = None
            net_y = None
            net_level_x = None
            net_level_codes = None
            net_level_labels = None
            ds_for_metric = 'sam40' if m_key == 'bar' else ('stew' if m_key == 'tli' else None)
            df_net = net_frames.get(ds_for_metric) if ds_for_metric else None
            if df_net is not None and not df_net.empty:
                pred_col = None
                for candidate in ('PREDICTION', 'prediction', 'value'):
                    if candidate in df_net.columns:
                        pred_col = candidate
                        break
                if not pred_col:
                    num_cols = [
                        c for c in df_net.columns
                        if c not in ('timestamp', 'start_timestamp', 'timestamp_rel', 'start', 'end')
                        and pd.api.types.is_numeric_dtype(df_net[c])
                    ]
                    if num_cols:
                        pred_col = num_cols[0]

                if pred_col:
                    level_source_col = None
                    if 'LABEL' in df_net.columns:
                        level_source_col = 'LABEL'
                    elif 'label' in df_net.columns:
                        level_source_col = 'label'
                    elif 'PREDICTION' in df_net.columns:
                        level_source_col = 'PREDICTION'
                    elif 'prediction' in df_net.columns:
                        level_source_col = 'prediction'

                    if 'timestamp_rel' in df_net.columns:
                        net_x_raw = pd.to_numeric(df_net['timestamp_rel'], errors='coerce')
                        mask = net_x_raw.notna()
                        net_x_rel = net_x_raw[mask]
                        net_y = pd.to_numeric(df_net.loc[mask, pred_col], errors='coerce')

                        if level_source_col is not None:
                            level_vals = df_net.loc[mask, level_source_col]
                            level_cat = pd.Categorical(level_vals.astype(str).str.strip())
                            net_level_x = net_x_rel
                            net_level_codes = pd.Series(level_cat.codes, index=level_vals.index).astype(float)
                            net_level_codes[net_level_codes < 0] = np.nan
                            net_level_labels = [str(v) for v in level_cat.categories]
                    else:
                        net_t_col = 'timestamp' if 'timestamp' in df_net.columns else (
                            'start_timestamp' if 'start_timestamp' in df_net.columns else None)
                        if net_t_col:
                            net_t_raw = pd.to_numeric(df_net[net_t_col], errors='coerce')
                            net_y_raw = pd.to_numeric(df_net[pred_col], errors='coerce')
                            mask = net_t_raw.notna() & net_y_raw.notna()
                            net_x_rel = net_t_raw[mask] - t_global_start
                            net_y = net_y_raw[mask]

                            if level_source_col is not None:
                                level_vals = df_net.loc[mask, level_source_col]
                                level_cat = pd.Categorical(level_vals.astype(str).str.strip())
                                net_level_x = net_x_rel
                                net_level_codes = pd.Series(level_cat.codes, index=level_vals.index).astype(float)
                                net_level_codes[net_level_codes < 0] = np.nan
                                net_level_labels = [str(v) for v in level_cat.categories]

                    if net_x_rel is not None and net_y is not None:
                        mask_range = (net_x_rel >= 0) & (net_x_rel <= (t1 - t_global_start))
                        net_x_rel = net_x_rel[mask_range]
                        net_y = net_y[mask_range]

                    if net_level_x is not None and net_level_codes is not None:
                        mask_levels = (net_level_x >= 0) & (net_level_x <= (t1 - t_global_start))
                        net_level_x = net_level_x[mask_levels]
                        net_level_codes = net_level_codes[mask_levels]

            # Colonna 0: EEG vs Emotiv Scaled
            ax0 = axes[i, 0]
            if eeg_x is not None:
                ax0.plot(eeg_x, eeg_y, label=f'EEG {m_key.upper()}', color='blue', linewidth=1.5)
            if em_scaled_col in df_em.columns:
                ax0.plot(em_x_rel, df_em[em_scaled_col], label=f'Emotiv {em_scaled_col}', color='green', alpha=0.6, linestyle='--')
            ax0.set_title(f"{m_key.upper()}: EEG vs Scaled")
            ax0.legend(loc='upper right', fontsize='xx-small')

            # Colonna 1: EEG vs Emotiv Raw Norm
            ax1 = axes[i, 1]
            if eeg_x is not None:
                ax1.plot(eeg_x, eeg_y, label=f'EEG {m_key.upper()}', color='blue', linewidth=1.5)
            if em_raw_norm_col in df_em.columns:
                ax1.plot(em_x_rel, df_em[em_raw_norm_col], label=f'Emotiv {em_raw_norm_col}', color='darkcyan', alpha=0.6, linestyle=':')
            ax1.set_title(f"{m_key.upper()}: EEG vs Raw Norm")
            ax1.legend(loc='upper right', fontsize='xx-small')

            # Colonna 2: EEG vs Neural Net
            ax2 = axes[i, 2]
            if eeg_x is not None:
                ax2.plot(eeg_x, eeg_y, label=f'EEG {m_key.upper()}', color='blue', linewidth=1.5)

            if net_level_x is not None and net_level_codes is not None and len(net_level_x) > 0:
                nn_label = 'NN-Stress' if ds_for_metric == 'sam40' else ('NN-MWL' if ds_for_metric == 'stew' else 'NN-Class')
                ax2_levels = ax2.twinx()
                ax2_levels.step(net_level_x, net_level_codes, where='post',
                                color='gray', linewidth=1.2, alpha=0.9,
                                label=nn_label)
                if net_level_labels:
                    ax2_levels.set_yticks(range(len(net_level_labels)))
                    ax2_levels.set_yticklabels(net_level_labels, fontsize=8)
                    ax2_levels.set_ylim(-0.5, len(net_level_labels) - 0.5)
                ax2_levels.set_ylabel('Rete Neurale — Classe')

                h1, l1 = ax2.get_legend_handles_labels()
                h2, l2 = ax2_levels.get_legend_handles_labels()
                ax2_levels.legend(h1 + h2, l1 + l2, loc='upper right', fontsize='xx-small')
            else:
                ax2.legend(loc='upper right', fontsize='xx-small')
            ax2.set_title(f"{m_key.upper()}: EEG vs Rete")

            for ax in axes[i, :]:
                ax.set_ylabel("Variation [0-1]")
                ax.grid(True, alpha=0.2, linestyle='--')
                ax.set_ylim(-0.3, 1.3)
                ax.set_yticks(np.linspace(0.0, 1.0, 6))
                ax.tick_params(axis='y', labelleft=True)

        for ax in axes[-1, :]:
            ax.set_xlabel("Time (MM:SS)")

        for row_axes in axes:
            for ax in row_axes:
                ax.xaxis.set_major_formatter(ticker.FuncFormatter(_time_formatter))

        fig.suptitle(f"{task_name} - Confronto", fontsize=14)
        plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.97])
        plt.subplots_adjust(hspace=0.24, wspace=0.15)
        plt.show()

    @staticmethod
    def _plot_text_center(ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes,
                color=color, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    def plot_correlations(self,
                         emotiv_scaled_df=None,
                         emotiv_raw_df=None,
                         network_df=None,
                         show=True):
        """Dashboard confronti: Emotiv scaled/raw e inferenza di rete."""
        if emotiv_scaled_df is None:
            emotiv_scaled_df = self._load_comparison_csv('comparison_emotiv.csv')
        if emotiv_raw_df is None:
            emotiv_raw_df = self._load_comparison_csv('comparison_emotiv_raw.csv')
        if network_df is None:
            network_df = self._load_comparison_csv('comparison_network.csv')

        fig, axes = plt.subplots(3, 1, figsize=(16, 14))

        self._plot_metric_and_emotiv(
            axes[0],
            emotiv_scaled_df,
            title='Metriche vs Emotiv Scaled (Pearson)',
        )
        self._plot_metric_and_emotiv(
            axes[1],
            emotiv_raw_df,
            title='Metriche vs Emotiv Raw normalizzato [0,1] (Pearson)',
        )
        self._plot_metric_and_inference(
            axes[2],
            network_df,
            title='Metriche vs Inference (AUC)',
        )

        fig.suptitle('Comparison Dashboard', fontsize=16)
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])

        out_path = os.path.join(self.save_dir, 'comparison_dashboard.png')
        plt.savefig(out_path, dpi=300)

        if show:
            plt.show()
        else:
            plt.close(fig)

        return out_path

    def _plot_metric_and_emotiv(self, ax, df, title):
        if df is None or df.empty:
            self._plot_text_center(ax, 'Nessun dato confronto Emotiv disponibile.')
            ax.set_title(title)
            return

        required = {'Task', 'Metric', 'pearson_r'}
        if not required.issubset(df.columns):
            self._plot_text_center(ax, 'Formato CSV Emotiv non valido.')
            ax.set_title(title)
            return

        grouped = (
            df.groupby(['Task', 'Metric'], as_index=False)['pearson_r']
            .mean()
            .sort_values(['Task', 'Metric'])
        )
        grouped['TaskMetric'] = grouped['Task'].astype(str) + ' | ' + grouped['Metric'].astype(str)

        colors = grouped['pearson_r'].apply(lambda v: '#2e7d32' if v >= 0 else '#c62828').tolist()
        ax.bar(grouped['TaskMetric'], grouped['pearson_r'], color=colors, alpha=0.85)
        ax.axhline(0.0, color='gray', linestyle='--', linewidth=1)
        ax.set_title(title)
        ax.set_ylabel('Mean Pearson r')
        ax.grid(True, axis='y', alpha=0.25)
        ax.tick_params(axis='x', labelrotation=30)

    def _plot_metric_and_inference(self, ax, df, title):
        if df is None or df.empty:
            self._plot_text_center(ax, 'Nessun dato confronto rete disponibile.')
            ax.set_title(title)
            return

        required = {'Task', 'Metric', 'AUC'}
        if not required.issubset(df.columns):
            self._plot_text_center(ax, 'Formato CSV rete non valido.')
            ax.set_title(title)
            return

        grouped = (
            df.groupby(['Task', 'Metric'], as_index=False)['AUC']
            .mean()
            .sort_values(['Task', 'Metric'])
        )
        grouped['TaskMetric'] = grouped['Task'].astype(str) + ' | ' + grouped['Metric'].astype(str)

        colors = grouped['AUC'].apply(lambda v: '#1565c0' if v >= 0.5 else '#ef6c00').tolist()
        ax.bar(grouped['TaskMetric'], grouped['AUC'], color=colors, alpha=0.85)
        ax.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Chance (0.5)')
        ax.set_title(title)
        ax.set_ylabel('Mean AUC')
        ax.grid(True, axis='y', alpha=0.25)
        ax.tick_params(axis='x', labelrotation=30)
        ax.legend(loc='upper right', fontsize='small')
