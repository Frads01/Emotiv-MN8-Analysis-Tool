from . import *
from .utils import *
import shutil
import re

from .utils import _extend_step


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
            self.save_dir = os.path.join(self.plots_root, 'comparison')
        else:
            self.plots_root = 'PLOTS'
            self.save_dir = os.path.join(self.plots_root, 'comparison')

        if reset_dir and self.plots_root and os.path.isdir(self.plots_root):
            # Only remove comparison and old statistic_plots, keep metrics and other dirs
            for sub in ('comparison', 'statistic_plots'):
                p = os.path.join(self.plots_root, sub)
                if os.path.isdir(p):
                    shutil.rmtree(p)

        os.makedirs(self.save_dir, exist_ok=True)
        self._baseline_reference_stats = self._load_baseline_reference_stats()
        

    def _scale_semantically(self, values, thresholds):
        """
        Mappa i valori reali in uno spazio semantico equidistante [0.0..1.0] per N soglie.
        """
        if not thresholds or not isinstance(thresholds, dict):
            return values
            
        items = sorted([(k, float(v)) for k, v in thresholds.items()], key=lambda x: x[1])
        if not items:
            return values
            
        xp = [it[1] for it in items]
        fp = np.linspace(0.0, 1.0, len(items))
        from scipy.interpolate import interp1d
        f = interp1d(xp, fp, fill_value="extrapolate")
        return f(values)

    def _metric_display_name(self, metric_key: str) -> str:
        mapping = {
            'bar': 'Stress',
            'ei': 'Attention',
            'tli': 'Load',
            'stress': 'Stress',
            'att': 'Attention',
            'load': 'Load'
        }
        return mapping.get(metric_key, metric_key.upper())

    def _discretize_semantically(self, values, thresholds):
        """
        Discretizza i valori in livelli [0.0, 0.33, 0.66, 1.0] basandosi sulle soglie.
        """
        if not thresholds or not isinstance(thresholds, dict):
            return values
        items = sorted([(k, float(v)) for k, v in thresholds.items()], key=lambda x: x[1])
        if not items:
            return values
        xp = [it[1] for it in items]
        fp = np.linspace(0.0, 1.0, len(items))
        d_vals = np.full_like(values, fp[0])
        for val_threshold, level in zip(xp, fp):
            d_vals[values >= val_threshold] = level
        return d_vals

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
            # Carichiamo tutte le colonne che finiscono per .baseline_norm
            return {k: pd.to_numeric(v, errors='coerce') for k, v in row.items() if k.endswith('.baseline_norm')}
        except Exception as e:
            print(f"[WARNING] Could not load baseline reference stats: {e}")
            return None

    def _get_baseline_value(self, key: str) -> float | None:
        """Recupera il valore di baseline per una data chiave (es. 'ratio.load.tli.avg.baseline_norm')."""
        baseline_ref = self._baseline_reference_stats or {}
        value = baseline_ref.get(key)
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
    def _plot_task_results_errors(ax, df, t_global_start):
        """
        Overlay errori Task Results usando timestamp assoluti.
        """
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

            if t_global_start is not None:
                onset -= t_global_start
                response -= t_global_start

            color = 'blue' if is_timeout else 'red'
            ax.axvspan(float(onset), float(response), alpha=0.1, color=color, zorder=0)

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

    def plot_curve_comparison(self, eeg_norm_global_files, emotiv_path=None, network_path=None, selected_series=None, embedded_ax=None, embedded_fig=None):
        """
        Mostra un unico plot con le sole curve selezionate dall'utente.
        Sincronizzazione tramite timestamp globali assoluti (start_timestamp per EEG, timestamp per rete).
        Label asse X in formato MM:SS calcolato tramite t_global_start.
        """
        import pandas as pd
        import matplotlib.pyplot as plt
        import numpy as np

        eeg_dfs = {}
        t0, t1 = None, None
        t_global_start = None
        task_name = "Task"

        # Caricamento EEG (algo_df)
        for fpath in eeg_norm_global_files:
            try:
                df = pd.read_csv(fpath)
            except Exception as e:
                print(f"[plotter] Errore lettura EEG {os.path.basename(fpath)}: {e}")
                continue

            if df.empty or 'start_timestamp' not in df.columns:
                continue

            # Identificazione Task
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

            # Timestamp globale di riferimento
            if t_global_start is None and 'start_timestamp_rel' in df.columns:
                t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]

            cur_t0 = pd.to_numeric(df['start_timestamp'], errors='coerce').min()
            cur_t1 = pd.to_numeric(df['start_timestamp'], errors='coerce').max()
            if t_global_start is not None:
                cur_t0 -= t_global_start
                cur_t1 -= t_global_start
            if pd.notna(cur_t0) and (t0 is None or cur_t0 < t0):
                t0 = cur_t0
            if pd.notna(cur_t1) and (t1 is None or cur_t1 > t1):
                t1 = cur_t1

        if not eeg_dfs or t0 is None or t_global_start is None:
            print("[plotter] Nessun dato EEG valido trovato per il plot.")
            return

        # Caricamento Rete (net_df)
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
            sign = "-" if val < 0 else ""
            v = abs(val)
            mins = int(v // 60)
            secs = int(v % 60)
            return f"{sign}{mins:02d}:{secs:02d}"

        if embedded_ax is not None and embedded_fig is not None:
            fig = embedded_fig
            ax = embedded_ax
            ax.clear()
        else:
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

        plotted = 0
        all_x = []
        ax_secondary = None
        ax_secondary_mode = None
        discrete_levels_y = [0.0, 0.33, 0.66, 1.0]
        discrete_levels_labels = ['Low', 'Normal', 'Moderate', 'High']
        last_discrete_thr = None
        last_m_key = None

        m_key_to_cat = {'tli': 'load', 'bar': 'stress', 'ei': 'att'}
        lines_for_tooltips = []

        for m_key in ('tli', 'bar', 'ei'):
            metric_selection = selection.get(m_key, {})
            plot_network = bool(metric_selection.get('network', False))
            selected_bands = metric_selection.get('bands', [])
            selected_ratios = metric_selection.get('ratios', [])
            selected_pm_fields = metric_selection.get('pm_fields', [])
            cat = m_key_to_cat.get(m_key, m_key)

            # EEG Ratios
            if selected_ratios and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                ratio_cols = [c for c in selected_ratios if c in df_m.columns]
                if ratio_cols and 'start_timestamp' in df_m.columns:
                    eeg_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                    if t_global_start is not None:
                        eeg_x = eeg_x - t_global_start
                    for col in ratio_cols:
                        eeg_y = pd.to_numeric(df_m[col], errors='coerce').to_numpy()
                        mask = np.isfinite(eeg_x) & np.isfinite(eeg_y)
                        if mask.any():
                            # Suffix BL per i grafici

                            
                            parts = col.split('.')
                            bl_val = None
                            if len(parts) >= 3:
                                bl_key = f"ratio.{cat}.{parts[1]}.{parts[2]}.baseline_norm"
                                bl_val = self._get_baseline_value(bl_key)

                            bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                            line, = ax.plot(eeg_x[mask], eeg_y[mask], linewidth=1.5, label=f'EEG {col}{bl_suffix}')
                            lines_for_tooltips.append(line)
                            all_x.append(eeg_x[mask]); plotted += 1
                            
                            if bl_val is not None:
                                ax.axhline(bl_val, color=line.get_color(), linestyle='--', linewidth=0.8, alpha=0.6)

            # EEG Bands
            if selected_bands and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                if 'start_timestamp' in df_m.columns:
                    band_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                    if t_global_start is not None:
                        band_x = band_x - t_global_start
                    for col in selected_bands:
                        if col not in df_m.columns: continue
                        band_y = pd.to_numeric(df_m[col], errors='coerce').to_numpy()
                        mask = np.isfinite(band_x) & np.isfinite(band_y)
                        if mask.any():
                            parts = col.split('.')
                            bl_val = None
                            if len(parts) >= 3:
                                bl_key = f"bp.{cat}.{parts[1]}.{parts[2]}.baseline_norm"
                                bl_val = self._get_baseline_value(bl_key)

                            bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                            line, = ax.plot(band_x[mask], band_y[mask], linewidth=1.0, alpha=0.8, label=f'EEG {col}{bl_suffix}')
                            lines_for_tooltips.append(line)
                            all_x.append(band_x[mask]); plotted += 1
                            
                            if bl_val is not None:
                                ax.axhline(bl_val, color=line.get_color(), linestyle=':', linewidth=0.8, alpha=0.6)

            # Emotiv PM
            if selected_pm_fields and m_key in eeg_dfs:
                df_m = eeg_dfs[m_key]
                pm_x = pd.to_numeric(df_m['start_timestamp'], errors='coerce').to_numpy(copy=True)
                if t_global_start is not None:
                    pm_x = pm_x - t_global_start
                for col in selected_pm_fields:
                    if col not in df_m.columns: continue
                    pm_y = pd.to_numeric(df_m[col], errors='coerce').to_numpy()
                    mask = np.isfinite(pm_x) & np.isfinite(pm_y)
                    if mask.any():
                        if ax_secondary is None: ax_secondary = ax.twinx()
                        ax_secondary_mode = 'pm'

                        bl_val = None
                        if 'emo_scaled' not in col:
                            pm_key = 'attention' if 'attention' in col else ('stress' if 'stress' in col else None)
                            if pm_key:
                                bl_key = f"pm.{pm_key}.baseline_norm"
                                bl_val = self._get_baseline_value(bl_key)

                        bl_suffix = f" (BL: {bl_val:.2f})" if bl_val is not None else ""
                        line, = ax_secondary.plot(pm_x[mask], pm_y[mask], linestyle='--', alpha=0.7, 
                                         linewidth=1.0, label=f'PM {col}{bl_suffix}', color='darkgreen')

                        if bl_val is not None:
                            ax_secondary.axhline(bl_val, color='darkgreen', linestyle=':', linewidth=0.8, alpha=0.6)

                        lines_for_tooltips.append(line)
                        all_x.append(pm_x[mask]); plotted += 1

            # Neural Network Prediction
            if plot_network:
                ds_key = 'sam40' if m_key == 'bar' else ('stew' if m_key == 'tli' else None)
                df_net = net_frames.get(ds_key)
                if df_net is not None and not df_net.empty:
                    level_col = next((c for c in ('PREDICTION', 'LABEL') if c in df_net.columns), None)
                    if level_col and 'timestamp' in df_net.columns:
                        net_x = pd.to_numeric(df_net['timestamp'], errors='coerce')
                        if t_global_start is not None:
                            net_x = net_x - t_global_start

                        if net_x is not None:
                            xv = net_x.to_numpy(dtype=float)
                            lv = df_net[level_col].astype(str).str.strip().to_numpy()
                        if "baseline" in task_name.lower():
                            range_mask = (xv >= t0) & (xv <= t1)
                            xv, lv = xv[range_mask], lv[range_mask]

                        if len(xv) > 0:
                            if ds_key == 'stew':
                                unique_labels = set([str(x).lower().replace(' ', '') for x in lv])
                                has_class_3 = any(x in {'3', 'highwl'} for x in unique_labels)
                                has_class_2 = any(x in {'2', 'moderatewl', 'highwl'} for x in unique_labels)

                                if has_class_3:
                                    discrete_levels_y = np.linspace(0.0, 1.0, 4)
                                    discrete_levels_labels = ['Relaxed', 'Normal', 'Moderate', 'High']
                                    level_order = [
                                        (discrete_levels_y[0], {'0', 'relaxed'}), 
                                        (discrete_levels_y[1], {'1', 'normalwl'}), 
                                        (discrete_levels_y[2], {'2', 'moderatewl'}), 
                                        (discrete_levels_y[3], {'3', 'highwl'})
                                    ]
                                elif has_class_2:
                                    discrete_levels_y = np.linspace(0.0, 1.0, 3)
                                    discrete_levels_labels = ['Relaxed', 'Normal', 'High']
                                    level_order = [
                                        (discrete_levels_y[0], {'0', 'relaxed'}), 
                                        (discrete_levels_y[1], {'1', 'normalwl'}), 
                                        (discrete_levels_y[2], {'2', 'highwl'})
                                    ]
                                else:
                                    discrete_levels_y = np.linspace(0.0, 1.0, 2)
                                    discrete_levels_labels = ['Relaxed', 'MWL']
                                    level_order = [
                                        (discrete_levels_y[0], {'0', 'relaxed'}), 
                                        (discrete_levels_y[1], {'1', 'mwl', 'normalwl'})
                                    ]
                            else:
                                discrete_levels_y = np.linspace(0.0, 1.0, 2)
                                discrete_levels_labels = ['Relax', 'Stress']
                                level_order = [
                                    (discrete_levels_y[0], {'0', 'relax'}), 
                                    (discrete_levels_y[1], {'1', 'stress'})
                                ]

                            yv_list = []
                            xv_list = []
                            for xi, li in zip(xv, lv):
                                token = li.lower().replace(' ', '')
                                mapped_y = next((yl for yl, acc in level_order if token in acc), None)
                                if mapped_y is not None: xv_list.append(xi); yv_list.append(mapped_y)

                            if xv_list:
                                if ax_secondary is None: ax_secondary = ax.twinx()
                                ax_secondary_mode = 'nn'
                                xv_arr, yv_arr = _extend_step(np.array(xv_list), np.array(yv_list))
                                line, = ax_secondary.step(xv_arr, yv_arr, where='post', linewidth=1.0, alpha=0.5,
                                                 color='black', label=f'TSCeption-{ds_key.upper()}')
                                lines_for_tooltips.append(line)
                                all_x.append(np.array(xv_list)); plotted += 1

        if plotted == 0:
            print("[plotter] Nessuna curva selezionata o disponibile."); return

        add_plot_tooltips(lines_for_tooltips, t_global_start=0)

        # Configurazione assi
        if last_discrete_thr:
            it = sorted(last_discrete_thr.items(), key=lambda x: x[1])
            ticks = np.linspace(0.0, 1.0, len(it))
            ax.set_yticks(ticks)
            ax.set_yticklabels([f'{k.capitalize()} {self._metric_display_name(last_m_key)}' for k, _ in it], fontsize=8)
        else:
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
            
        ax.set_ylabel("")
        ax.set_ylim(-0.1, 1.1)

        if ax_secondary is not None:
            ax_secondary.set_ylabel("")
            if ax_secondary_mode == 'nn':
                ax_secondary.set_yticks(discrete_levels_y)
                ax_secondary.set_yticklabels(discrete_levels_labels, fontsize=8, color='blue')
            else:
                ax_secondary.set_yticks(np.linspace(0.0, 1.0, 6))
            ax_secondary.set_ylim(-0.1, 1.1)

        duration = t1 - t0
        if duration <= 0: duration = 100
        pad = duration * 0.05
        ax.set_xlim(t0 - pad, t1 + pad)
        ax.set_xticks(np.linspace(t0, t1, 7))
        
        ax.set_xlabel("Time (MM:SS)")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_time_formatter))
        current_task_norm = self._normalize_task_name(task_name)
        if current_task_norm:
            df_res = self._load_task_results(current_task_norm)
            self._plot_task_results_errors(ax, df_res, t_global_start)

        ax.set_title(f"{task_name.upper()}")
        ax.grid(True, alpha=0.2, axis='x')
        
        h1, l1 = ax.get_legend_handles_labels()
        if ax_secondary:
            h2, l2 = ax_secondary.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='lower left', fontsize='x-small', ncol=3, framealpha=0.5)
        else:
            ax.legend(loc='lower left', fontsize='x-small', ncol=2, framealpha=0.5)

        if embedded_ax is None:
            plt.tight_layout()
            plt.show(block=False)
            plt.pause(0.1)
        else:
            embedded_fig.tight_layout()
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
        """Dashboard confronti: Emotiv (scaled/raw) e inferenza di rete."""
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
