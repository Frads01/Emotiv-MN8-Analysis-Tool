from . import *
from .utils import *
import shutil
import re


class ComparisonPlotter:
    def __init__(self, save_dir=None, analysis_corr_dir=None, base_dir=None, reset_dir=False):
        self.analysis_corr_dir = analysis_corr_dir
        self.base_dir = base_dir
        self._last_curve_fig = None
        self._last_window_geometry = None
        self._task_result_cache = {}
        self._warned_missing_task_results = set()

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
        self._baseline_reference_stats = self._load_baseline_reference_stats()

    def _capture_window_geometry(self, fig):
        if fig is None:
            return
        try:
            manager = getattr(fig.canvas, 'manager', None)
            window = getattr(manager, 'window', None)
            if window is not None and hasattr(window, 'wm_geometry'):
                self._last_window_geometry = window.wm_geometry()
        except Exception:
            pass

    def _apply_window_geometry(self, fig):
        if fig is None or not self._last_window_geometry:
            return
        try:
            manager = getattr(fig.canvas, 'manager', None)
            window = getattr(manager, 'window', None)
            if window is not None and hasattr(window, 'wm_geometry'):
                window.wm_geometry(self._last_window_geometry)
        except Exception:
            pass

    def _bind_window_geometry_tracking(self, fig):
        if fig is None:
            return
        try:
            fig.canvas.mpl_connect('close_event', lambda event: self._capture_window_geometry(event.canvas.figure))
        except Exception:
            pass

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

    @staticmethod
    def _resolve_records_session_dir(results_session_dir: str | None) -> str | None:
        if not results_session_dir:
            return results_session_dir

        norm_path = os.path.normpath(results_session_dir)
        drive, tail = os.path.splitdrive(norm_path)
        has_root = tail.startswith(os.sep)
        parts = [p for p in tail.split(os.sep) if p]

        for i, part in enumerate(parts):
            if part.lower() == 'results':
                parts[i] = 'records'
                mapped_tail = os.path.join(*parts) if parts else ''
                if has_root:
                    mapped_tail = (os.sep + mapped_tail) if mapped_tail else os.sep
                return f"{drive}{mapped_tail}" if drive else mapped_tail

        return results_session_dir

    @staticmethod
    def _normalize_task_name(task_name: str | None) -> str:
        if not task_name:
            return ''
        token = ''.join(ch if ch.isalnum() else '_' for ch in task_name.strip().lower()).strip('_')
        if 'stroop' in token:
            return 'stroop'
        if 'sart' in token:
            return 'sart'
        if 'arith' in token:
            return 'arithmetic'
        return token

    @staticmethod
    def _task_from_curve_metric(metric_key: str) -> str:
        return {
            'bar': 'stroop',
            'ei': 'sart',
            'tli': 'arithmetic',
        }.get(metric_key, '')

    def _load_baseline_reference_stats(self):
        if not self.base_dir:
            return None

        results_base = self._resolve_results_session_dir(self.base_dir) or self.base_dir
        baseline_ref_path = os.path.join(
            results_base,
            'ANALYSIS_RES',
            'baseline_reference',
            'baseline_reference_norm.csv'
        )

        if not os.path.isfile(baseline_ref_path):
            print(f"[WARNING] Baseline reference not found: {baseline_ref_path}")
            return None

        try:
            df_ref = pd.read_csv(baseline_ref_path)
            if df_ref.empty:
                print(f"[WARNING] Baseline reference is empty: {baseline_ref_path}")
                return None

            row = df_ref.iloc[0].to_dict()
            return {
                'tli': pd.to_numeric(row.get('ratio.load.tli.avg.baseline_norm'), errors='coerce'),
                'bar': pd.to_numeric(row.get('ratio.stress.bar.avg.baseline_norm'), errors='coerce'),
                'ei': pd.to_numeric(row.get('ratio.att.ei.avg.baseline_norm'), errors='coerce'),
            }
        except Exception as e:
            print(f"[WARNING] Could not load baseline reference stats: {e}")
            return None

    def _get_baseline_value(self, metric_key: str) -> float | None:
        baseline_ref = self._baseline_reference_stats or {}
        value = baseline_ref.get(metric_key)
        if value is None or not np.isfinite(float(value)):
            return None
        return float(value)

    def _load_task_results(self, task_name: str):
        task_norm = self._normalize_task_name(task_name)
        if task_norm in self._task_result_cache:
            return self._task_result_cache[task_norm]

        records_base = self._resolve_records_session_dir(self.base_dir) if self.base_dir else None
        if not records_base:
            self._task_result_cache[task_norm] = None
            return None

        path = os.path.join(records_base, f'{task_norm}_results.csv')
        if not os.path.isfile(path):
            if task_norm not in self._warned_missing_task_results:
                print(f"[WARNING] Task results not found: {path}")
                self._warned_missing_task_results.add(task_norm)
            self._task_result_cache[task_norm] = None
            return None

        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[WARNING] Could not load task results {os.path.basename(path)}: {e}")
            df = None

        self._task_result_cache[task_norm] = df
        return df

    @staticmethod
    def _plot_task_results_errors(ax, df, t_offset):
        if df is None or df.empty:
            return

        for _, row in df.iterrows():
            is_correct = bool(row.get('isCorrect', False))
            is_timeout = bool(row.get('isTimeout', False))
            if is_correct:
                continue

            onset_raw = row.get('onsetTime', row.get('responseTime'))
            response_raw = row.get('responseTime')
            onset = pd.to_numeric(onset_raw, errors='coerce')
            response = pd.to_numeric(response_raw, errors='coerce')
            if not np.isfinite(onset) or not np.isfinite(response):
                continue

            color = 'blue' if is_timeout else 'red'
            ax.axvspan(float(onset - t_offset), float(response - t_offset), alpha=0.1, color=color, zorder=0)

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

    @staticmethod
    def _resolve_metric_col(df, preferred_col):
        return preferred_col if preferred_col in df.columns else None

    @staticmethod
    def _curve_metric_from_filename(filename):
        fname = os.path.basename(filename).lower()
        if 'load' in fname:
            return 'tli'
        if 'stress' in fname:
            return 'bar'
        if 'attention' in fname:
            return 'ei'
        return None

    def plot_curve_comparison(self, eeg_norm_global_files, emotiv_path=None, network_path=None, selected_series=None):
        """
        Mostra un unico plot con le sole curve selezionate dall'utente.
        Le serie sono filtrate per metrica coerente (tli/bar/ei) per evitare mix non validi.
        """
        import pandas as pd
        import matplotlib.pyplot as plt
        import numpy as np

        eeg_dfs = {}
        t0, t1 = None, None
        t_global_start = None
        task_name = "Task"

        for fpath in eeg_norm_global_files:
            try:
                df = pd.read_csv(fpath)
            except Exception as e:
                print(f"[plotter] Errore lettura EEG {os.path.basename(fpath)}: {e}")
                continue

            if df.empty or 'start_timestamp' not in df.columns:
                continue

            if task_name == "Task":
                path_parts = fpath.split(os.sep)
                if "ANALYSIS_RES" in path_parts:
                    idx = path_parts.index("ANALYSIS_RES")
                    if idx + 1 < len(path_parts):
                        task_name = path_parts[idx + 1]
                else:
                    task_name = os.path.basename(os.path.dirname(fpath))

            metric_key = self._curve_metric_from_filename(fpath)
            if not metric_key:
                continue

            eeg_dfs[metric_key] = df

            if t_global_start is None and 'start_timestamp_rel' in df.columns:
                t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]

            cur_t0 = pd.to_numeric(df['start_timestamp'], errors='coerce').min()
            cur_t1 = pd.to_numeric(df['start_timestamp'], errors='coerce').max()
            if pd.notna(cur_t0) and (t0 is None or cur_t0 < t0):
                t0 = cur_t0
            if pd.notna(cur_t1) and (t1 is None or cur_t1 > t1):
                t1 = cur_t1

        if not eeg_dfs or t0 is None or t_global_start is None:
            print("[plotter] Nessun dato EEG valido trovato per il plot.")
            return

        net_frames = {}
        if isinstance(network_path, dict):
            for ds_key in ('sam40', 'stew'):
                ds_path = network_path.get(ds_key)
                if ds_path and os.path.isfile(ds_path):
                    try:
                        net_frames[ds_key] = pd.read_csv(ds_path)
                    except Exception as e:
                        print(f"[plotter] Errore lettura rete {os.path.basename(ds_path)}: {e}")

        selection_default = {
            'tli': {'network': True, 'bands': [], 'ratios': ['ratio.tli.avg'], 'pm_fields': []},
            'bar': {'network': True, 'bands': [], 'ratios': ['ratio.bar.avg'], 'pm_fields': ['pm.stress.emo_scaled']},
            'ei': {'network': False, 'bands': [], 'ratios': ['ratio.ei.avg'], 'pm_fields': ['pm.attention.emo_scaled']},
        }
        selection = selected_series if isinstance(selected_series, dict) else selection_default

        def _time_formatter(val, pos):
            mins = int(val // 60)
            secs = int(val % 60)
            return f"{mins:02d}:{secs:02d}"

        fig = None
        if self._last_curve_fig is not None:
            try:
                if plt.fignum_exists(self._last_curve_fig.number):
                    fig = self._last_curve_fig
            except Exception:
                fig = None

        if fig is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 5))
            self._last_curve_fig = fig
            self._apply_window_geometry(fig)
            self._bind_window_geometry_tracking(fig)
        else:
            fig.clf()
            ax = fig.add_subplot(1, 1, 1)
        task_start_rel = float(t0 - t_global_start)
        task_end_rel = float(t1 - t_global_start)

        plotted = 0
        all_x = []
        ax_levels = None
        discrete_levels_y = []
        discrete_levels_labels = []

        has_any_selection_for_task = False
        for mk in ('tli', 'bar', 'ei'):
            metric_selection = selection.get(mk, {})
            metric_has_data = bool(metric_selection.get('network', False))
            metric_has_data = metric_has_data or bool(metric_selection.get('bands', []))
            metric_has_data = metric_has_data or bool(metric_selection.get('ratios', []))
            metric_has_data = metric_has_data or bool(metric_selection.get('pm_fields', []))
            if metric_has_data:
                has_any_selection_for_task = True

        for m_key in ('tli', 'bar', 'ei'):
            metric_selection = selection.get(m_key, {})
            plot_network = bool(metric_selection.get('network', False))
            selected_bands = metric_selection.get('bands', []) if isinstance(metric_selection, dict) else []
            selected_ratios = metric_selection.get('ratios', []) if isinstance(metric_selection, dict) else []
            selected_pm_fields = metric_selection.get('pm_fields', []) if isinstance(metric_selection, dict) else []
            if not isinstance(selected_bands, list):
                selected_bands = []
            if not isinstance(selected_ratios, list):
                selected_ratios = []
            if not isinstance(selected_pm_fields, list):
                selected_pm_fields = []

            if selected_ratios and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                ratio_cols_to_plot = [c for c in selected_ratios if c in df_m.columns]
                if ratio_cols_to_plot and 'start_timestamp_rel' in df_m.columns:
                    eeg_x = pd.to_numeric(df_m['start_timestamp_rel'], errors='coerce').to_numpy()
                    for ratio_col in ratio_cols_to_plot:
                        eeg_y = pd.to_numeric(df_m[ratio_col], errors='coerce').to_numpy()
                        mask = np.isfinite(eeg_x) & np.isfinite(eeg_y)
                        if mask.any():
                            xv = eeg_x[mask]
                            yv = eeg_y[mask]
                            ax.plot(xv, yv, linewidth=1.0, label=f'EEG {ratio_col}')
                            all_x.append(xv)
                            plotted += 1

            if selected_bands and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                if 'start_timestamp_rel' in df_m.columns:
                    band_x = pd.to_numeric(df_m['start_timestamp_rel'], errors='coerce').to_numpy()
                    for band_col in selected_bands:
                        if band_col not in df_m.columns:
                            continue
                        band_y = pd.to_numeric(df_m[band_col], errors='coerce').to_numpy()
                        mask = np.isfinite(band_x) & np.isfinite(band_y)
                        if mask.any():
                            xv = band_x[mask]
                            yv = band_y[mask]
                            ax.plot(xv, yv, linewidth=1.2, alpha=0.9, label=f'EEG {band_col}')
                            all_x.append(xv)
                            plotted += 1

            if selected_pm_fields and m_key in eeg_dfs and m_key in ('bar', 'ei'):
                df_m = eeg_dfs[m_key]
                if 'start_timestamp_rel' in df_m.columns:
                    pm_x = pd.to_numeric(df_m['start_timestamp_rel'], errors='coerce').to_numpy()
                    for pm_col in selected_pm_fields:
                        if pm_col not in df_m.columns:
                            continue
                        pm_y = pd.to_numeric(df_m[pm_col], errors='coerce').to_numpy()
                        mask = np.isfinite(pm_x) & np.isfinite(pm_y)
                        if mask.any():
                            xv = pm_x[mask]
                            yv = pm_y[mask]
                            ax.plot(xv, yv, linestyle='--', alpha=0.8, linewidth=1.2,
                                    label=f'PM {pm_col}')
                            all_x.append(xv)
                            plotted += 1

            if plot_network:
                ds_for_metric = 'sam40' if m_key == 'bar' else ('stew' if m_key == 'tli' else None)
                df_net = net_frames.get(ds_for_metric) if ds_for_metric else None
                y_scale = 0.25
                if df_net is not None and not df_net.empty:
                    level_source_col = None
                    for candidate in ('PREDICTION', 'LABEL'):
                        if candidate in df_net.columns:
                            level_source_col = candidate
                            break

                    if level_source_col:
                        if 'timestamp_rel' in df_net.columns:
                            net_x_rel = pd.to_numeric(df_net['timestamp_rel'], errors='coerce')
                        else:
                            net_t_col = 'timestamp' if 'timestamp' in df_net.columns else (
                                'start_timestamp' if 'start_timestamp' in df_net.columns else None
                            )
                            net_x_rel = pd.to_numeric(df_net[net_t_col], errors='coerce') - t_global_start if net_t_col else None

                        if net_x_rel is not None:
                            level_vals = df_net[level_source_col].astype(str).str.strip()
                            mask = net_x_rel.notna() & level_vals.notna() & (level_vals != '')
                            xv = net_x_rel[mask].to_numpy(dtype=float)
                            lv = level_vals[mask].to_numpy(dtype=str)
                            if len(xv) > 0:
                                range_mask = (xv >= task_start_rel) & (xv <= task_end_rel)
                                xv = xv[range_mask]
                                lv = lv[range_mask]
                                if len(xv) > 0:
                                    if ds_for_metric == 'stew':
                                        # Ordine dal basso verso l'alto: Relaxed, NormalWL, HighWL.
                                        level_order = [
                                            (0.0 + y_scale, {'0', 'relaxed', 'relax'}),
                                            (0.5, {'1', 'normalwl', 'normal'}),
                                            (1.0 - y_scale, {'2', 'highwl', 'high'}),
                                        ]
                                        discrete_levels_y = [0.0 + y_scale, 0.5, 1.0 - y_scale]
                                        discrete_levels_labels = ['Relaxed', 'NormalWL', 'HighWL']
                                    else:
                                        # Ordine dal basso verso l'alto: Relax, Stress.
                                        level_order = [
                                            (0.0 + y_scale, {'0', 'relax'}),
                                            (1.0 - y_scale, {'1', 'stress'}),
                                        ]
                                        discrete_levels_y = [0.0 + y_scale, 1.0 - y_scale]
                                        discrete_levels_labels = ['Relax', 'Stress']

                                    yv_list = []
                                    xv_list = []
                                    for x_i, label_i in zip(xv, lv):
                                        token = str(label_i).strip().lower().replace(' ', '')
                                        mapped_y = None
                                        for y_level, accepted_values in level_order:
                                            if token in accepted_values:
                                                mapped_y = y_level
                                                break
                                        if mapped_y is None:
                                            continue
                                        xv_list.append(x_i)
                                        yv_list.append(mapped_y)

                                    if len(xv_list) == 0:
                                        continue

                                    xv = np.asarray(xv_list, dtype=float)
                                    yv = np.asarray(yv_list, dtype=float)

                                    if ax_levels is None:
                                        ax_levels = ax.twinx()

                                    nn_label = 'NN-Stress' if ds_for_metric == 'sam40' else 'NN-MWL'
                                    ax_levels.step(xv, yv, where='post', linewidth=1.0, alpha=0.6,
                                                   color='black', linestyle=':',
                                                   label=f'{nn_label} ({m_key.upper()})')
                                    all_x.append(xv)
                                    plotted += 1

            # Baseline norm visibile solo se è selezionata la ratio associata.
            baseline_ratio_col = f'ratio.{m_key}.avg'
            if baseline_ratio_col in selected_ratios:
                baseline_y = self._get_baseline_value(m_key)
                if baseline_y is not None:
                    ax.axhline(
                        baseline_y,
                        color='#6a1b9a',
                        linestyle='dotted',
                        linewidth=0.5,
                        alpha=0.95,
                        label=f'Baseline {m_key.upper()}'
                    )

        if plotted == 0:
            fig.clf()
            print("[plotter] Nessuna curva selezionata o disponibile per il task.")
            return

        if all_x:
            x_concat = np.concatenate(all_x)
            x_concat = x_concat[np.isfinite(x_concat)]
            if len(x_concat) > 0:
                x_min = float(np.min(x_concat))
                x_max = float(np.max(x_concat))
                x_span = x_max - x_min
                x_pad = (x_span * 0.05) if x_span > 0 else 1.0
                ax.set_xlim(x_min - x_pad, x_max + x_pad)

        ax.set_xlabel("Time (MM:SS)")
        ax.set_ylabel("Valore continuo [0-1]")
        y_pad = 0.2
        ax.set_ylim(0.0 - y_pad, 1.0 + y_pad)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))

        if ax_levels is not None and discrete_levels_labels:
            ax_levels.set_ylabel('Livelli inferenza')
            ax_levels.set_yticks(discrete_levels_y)
            ax_levels.set_yticklabels(discrete_levels_labels, fontsize=8)
            ax_levels.set_ylim(0.0 - y_pad, 1.0 + y_pad)

        task_tokens = re.split(r'[^A-Za-z0-9]+', str(task_name))
        task_title = ''.join(token[:1].upper() + token[1:].lower() for token in task_tokens if token)

        current_task_norm = self._normalize_task_name(task_name)
        if current_task_norm and has_any_selection_for_task:
            df_task_res = self._load_task_results(current_task_norm)
            self._plot_task_results_errors(ax, df_task_res, t_global_start)

        ax.set_title(task_title or str(task_name))
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_time_formatter))

        h1, l1 = ax.get_legend_handles_labels()
        if ax_levels is not None:
            h2, l2 = ax_levels.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='best', fontsize='small')
        else:
            ax.legend(loc='best', fontsize='small')

        plt.tight_layout(pad=1.2)
        fig.canvas.draw_idle()
        try:
            fig.canvas.flush_events()
        except Exception:
            pass
        plt.show(block=False)
        plt.pause(0.001)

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

