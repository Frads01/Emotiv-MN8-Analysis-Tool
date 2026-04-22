from . import *
import shutil
from typing import cast
from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids
from matplotlib.axes import Axes

#Y_LIM_MIN, Y_LIM_MAX = -0.3, 1.3


class MetricPlotter:
    Y_LABEL = 'Variazione [0-1]'
    Y_LIM_MIN, Y_LIM_MAX = -0.1, 1.1
    _locked_task_name = ''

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
                    mapped_tail = os.sep + str(mapped_tail) if mapped_tail else os.sep
                return str(drive) + str(mapped_tail) if drive else str(mapped_tail)

        return records_session_dir

    @staticmethod
    def _infer_task_name(base_dir: str | None) -> str:
        if not base_dir:
            return 'task'

        norm_path = os.path.normpath(base_dir)
        parts = [p for p in norm_path.split(os.sep) if p]

        for idx, part in enumerate(parts):
            if part.upper() == 'ANALYSIS_RES' and idx + 1 < len(parts):
                return parts[idx + 1]

        return os.path.basename(norm_path) or 'task'

    def __init__(self, save_dir=None, base_dir=None, reset_dir=False):
        self.base_dir = base_dir
        self._use_task_scoped_dir = True
        self._task_dir_reset_done = False
        self._locked_task_name = ''
        self._global_thresholds = None
        self._baseline_reference_stats = None

        if save_dir and os.path.basename(os.path.normpath(save_dir)).lower() != 'metric_plots':
            self._use_task_scoped_dir = False
            self.save_dir = save_dir
            self.plots_root = os.path.dirname(save_dir)
        elif base_dir:
            results_base = self._resolve_results_session_dir(base_dir) or base_dir
            self.plots_root = os.path.join(results_base, 'PLOTS')
            self.save_dir = self.plots_root
        else:
            self.plots_root = 'PLOTS'
            self.save_dir = self.plots_root

        if reset_dir and os.path.isdir(self.save_dir):
            shutil.rmtree(self.save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        self._baseline_reference_stats = self._load_baseline_reference_stats()
        self._global_thresholds = self._load_global_thresholds()

    def _load_global_thresholds(self):
        if not self.base_dir:
            return None

        results_base = self._resolve_results_session_dir(self.base_dir) or self.base_dir
        thresholds_path = os.path.join(results_base, 'ANALYSIS_RES', 'thresholds.json')

        if not os.path.isfile(thresholds_path):
            return None

        try:
            with open(thresholds_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARNING] Could not load global thresholds: {e}")
            return None

    def _load_baseline_reference_stats(self):
        if not self.base_dir:
            return None

        results_base = self._resolve_results_session_dir(self.base_dir) or self.base_dir
        baseline_ref_path = os.path.join(
            results_base,
            'ANALYSIS_RES',
            'baseline_reference',
            'baseline_reference_norm.json'
        )

        if not os.path.isfile(baseline_ref_path):
            return None

        try:
            with open(baseline_ref_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARNING] Could not load baseline reference stats: {e}")
            return None

    @staticmethod
    def _metric_type_to_metric_key(metric_type: str) -> str | None:
        mapping = {
            'att': 'att',
            'attention': 'att',
            'stress': 'stress',
            'load': 'load',
            'cognitive_load': 'load',
        }
        return mapping.get((metric_type or '').strip().lower())

    @staticmethod
    def _is_percentage_variation_mode() -> bool:
        return not bool(cst.USE_STD_FOR_VARIATION) and not bool(cst.USE_LOG_FOR_VARIATION)

    def _resolve_baseline_norm_value(self, metric_type: str) -> float | None:
        # Regola 1: center normalization -> baseline fissata a 0.5
        if cst.NORM_TYPE == 'center':
            return 0.5

        # Regola 2: variazione percentuale con clipping -> baseline a 0
        if self._is_percentage_variation_mode() and cst.CLIP_DATA:
            return 0.0

        metric_key = self._metric_type_to_metric_key(metric_type)
        if not metric_key:
            print(f"[WARNING] Baseline norm not plotted: unsupported metric_type '{metric_type}'")
            return None

        ratios_cfg = cst.METRICS_CONFIG.get(metric_key, {}).get('ratios', [])
        if not ratios_cfg:
            print(f"[WARNING] Baseline norm not plotted: no ratio config for metric '{metric_key}'")
            return None

        ratio_name = ratios_cfg[0]
        baseline_ref = self._baseline_reference_stats or {}
        baseline_norm = (
            baseline_ref
            .get('ratio', {})
            .get(metric_key, {})
            .get(ratio_name, {})
            .get('avg', {})
            .get('baseline_norm')
        )

        if baseline_norm is None:
            print(
                f"[WARNING] Baseline norm not found for metric '{metric_key}' "
                f"(ratio '{ratio_name}.avg')."
            )
            return None

        baseline_norm = float(baseline_norm)
        if not np.isfinite(baseline_norm):
            print(
                f"[WARNING] Baseline norm is not finite for metric '{metric_key}' "
                f"(ratio '{ratio_name}.avg')."
            )
            return None

        return baseline_norm

    def _plot_baseline_norm_line(self, ax, metric_type: str, has_ratio_avg: bool = True):
        if not has_ratio_avg:
            print(f"[WARNING] Baseline norm not plotted: ratio avg column missing for '{metric_type}'")
            return

        baseline_norm_val = self._resolve_baseline_norm_value(metric_type)
        if baseline_norm_val is None:
            return

        metric_label = self._metric_display_name(metric_type)
        ax.axhline(
            baseline_norm_val,
            color='#6a1b9a',
            linestyle='dotted',
            linewidth=1.5,
            alpha=0.95,
            label=f"Baseline norm {metric_label}"
        )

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

    def _set_task_save_dir(self, metric_type: str, task_name: str | None = None):
        if not self._use_task_scoped_dir:
            return

        locked_task_name = self.__dict__.get('_locked_task_name', '')
        if locked_task_name:
            self.save_dir = os.path.join(self.plots_root, f"{locked_task_name}_plots")
            os.makedirs(self.save_dir, exist_ok=True)
            return

        selected_task = self._normalize_task_name(task_name)
        if not selected_task:
            selected_task = self._normalize_task_name(self._infer_task_name(self.base_dir))
        if not selected_task:
            selected_task = self._task_from_metric(metric_type)

        self._locked_task_name = selected_task
        self.save_dir = os.path.join(self.plots_root, f"{selected_task}_plots")

        # Pulisce solo la cartella del task corrente (una sola volta per run).
        if not self._task_dir_reset_done and os.path.isdir(self.save_dir):
            shutil.rmtree(self.save_dir)
        self._task_dir_reset_done = True

        os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def _task_from_metric(metric_type: str) -> str:
        task_map = {
            'stress': 'stroop',
            'att': 'sart',
            'load': 'arithmetic',
        }
        return task_map.get(metric_type, '')

    @staticmethod
    def _ratio_col(ratio_name: str) -> str:
        return f"ratio.{ratio_name}.avg"

    @staticmethod
    def _ratio_channel_col(ratio_name: str, channel: str) -> str:
        return f"ratio.{ratio_name}.{channel}"

    @staticmethod
    def _bp_col(band_name: str, channel: str) -> str:
        return f"band.{band_name}.{channel}"

    @staticmethod
    def _resolve_col(df, preferred_col: str) -> str | None:
        return preferred_col if preferred_col in df.columns else None

    @staticmethod
    def _compute_kmeans_thresholds(series) -> tuple[float, float] | None:
        """Calcola le due soglie tra cluster Low/Medium/High usando K-means (k=3)."""
        values = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
        values = values[np.isfinite(values)]

        if values.size < 3:
            return None

        unique_vals = np.unique(values)
        if unique_vals.size < 3:
            return None

        value_span = float(np.max(values)) - float(np.min(values))
        if value_span <= np.finfo(float).eps:
            return None

        try:
            km = KMeans(n_clusters=3, random_state=42, n_init=20)
            km.fit(values.reshape(-1, 1))
            centers = np.sort(km.cluster_centers_.ravel())
            thr_low_med = float((centers[0] + centers[1]) / 2.0)
            thr_med_high = float((centers[1] + centers[2]) / 2.0)
            return thr_low_med, thr_med_high
        except Exception:
            return None

    def set_global_ratio_thresholds(self, thresholds_or_series) -> None:
        """Imposta soglie globali già calcolate oppure le stima da una serie."""
        if thresholds_or_series is None:
            self._global_ratio_thresholds = None
            return

        if isinstance(thresholds_or_series, dict):
            low_medium = thresholds_or_series.get('low_medium')
            medium_high = thresholds_or_series.get('medium_high')
            if low_medium is not None and medium_high is not None:
                self._global_ratio_thresholds = (float(low_medium), float(medium_high))
                return

        if isinstance(thresholds_or_series, (tuple, list)) and len(thresholds_or_series) == 2:
            low_medium, medium_high = thresholds_or_series
            if low_medium is not None and medium_high is not None:
                self._global_ratio_thresholds = (float(low_medium), float(medium_high))
                return

        self._global_ratio_thresholds = self._compute_kmeans_thresholds(thresholds_or_series)

    @staticmethod
    def _metric_display_name(metric_type: str) -> str:
        metric_labels = {
            'stress': 'Stress',
            'att': 'Attention',
            'attention': 'Attention',
            'load': 'Cognitive Load',
            'cognitive_load': 'Cognitive Load',
        }
        return metric_labels.get(metric_type, metric_type.upper())

    def _plot_ratio_thresholds(self, ax, metric_type: str, ratio_name: str, channel: str = 'avg'):
        if not self._global_thresholds:
            return

        thr_map = self._global_thresholds.get('ratio', {}).get(ratio_name, {}).get(channel)
        if not thr_map:
            return

        low = thr_map.get('low')
        normal = thr_map.get('normal')
        medium = thr_map.get('medium')

        metric_label = self._metric_display_name(metric_type)
        ratio_label = ratio_name.upper()

        if low is not None:
            ax.axhline(low, color='red', linestyle='--', linewidth=0.8, alpha=0.4,
                       label=f"Low/Normal {ratio_label}")
        if normal is not None:
            ax.axhline(normal, color='red', linestyle='--', linewidth=1.0, alpha=0.6,
                       label=f"Normal/Medium {ratio_label}")
        if medium is not None:
            ax.axhline(medium, color='red', linestyle='--', linewidth=1.2, alpha=0.8,
                       label=f"Medium/High {ratio_label}")

    def _plot_ratio_level_overlay(self, ax, x, series, metric_type: str, ratio_name: str,
                                  channel: str = 'avg', show_levels: bool = False):
        if not show_levels or not self._global_thresholds:
            return None

        thr_map = self._global_thresholds.get('ratio', {}).get(ratio_name, {}).get(channel)
        if not thr_map:
            return None

        values = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
        valid_mask = np.isfinite(values)
        if not valid_mask.any():
            return None

        low = thr_map.get('low')
        normal = thr_map.get('normal')
        medium = thr_map.get('medium')

        level_values = np.full(values.shape, np.nan, dtype=float)
        # 0: Low, 1: Normal, 2: Medium, 3: High
        level_values[valid_mask & (values <= low)] = 0.0
        level_values[valid_mask & (values > low) & (values <= normal)] = 1.0
        level_values[valid_mask & (values > normal) & (values <= medium)] = 2.0
        level_values[valid_mask & (values > medium)] = 3.0

        ax_levels = ax.twinx()
        ax_levels.patch.set_alpha(0)
        ax_levels.set_zorder(ax.get_zorder() + 1)

        metric_label = self._metric_display_name(metric_type)
        ratio_label = ratio_name.upper()

        ax_levels.step(
            x,
            level_values,
            where='post',
            color='#2f2f2f',
            linewidth=1.2,
            alpha=0.9,
            label=f"{ratio_label} levels ({metric_label})"
        )
        ax_levels.set_xlim(ax.get_xlim())
        ax_levels.set_ylim(-0.5, 3.5)
        ax_levels.set_yticks([0, 1, 2, 3])
        ax_levels.set_yticklabels(['Low', 'Normal', 'Medium', 'High'])
        ax_levels.set_ylabel(f"{metric_label} levels")
        ax_levels.tick_params(axis='y', colors='#2f2f2f', labelsize=9)
        ax_levels.grid(False)
        return ax_levels

    @staticmethod
    def _nn_series_label(metric_type: str) -> str:
        if metric_type == 'stress':
            return 'NN-Stress'
        if metric_type == 'load':
            return 'NN-MWL'
        return 'NN-Class'

    @staticmethod
    def _use_unit_emotiv_scale(metric_type: str, col_emo: str | None) -> bool:
        # Attention e Stress sono entrambi score scalati [0..1].
        return bool(col_emo) and metric_type in {'att', 'stress'}


    def _get_metric_config(self, metric_type, task_name=None):
        metric_labels = {
            'stress': 'Stress',
            'att':    'Attention',
            'load':   'Cognitive Load',
        }
        base_label = metric_labels.get(metric_type, metric_type.upper())
        full_label = f"{base_label} ({task_name.capitalize()} Task)" if task_name else base_label

        metrics_setup = {
            'stress': {'label': full_label, 'bands': ['betaH', 'alpha'], 'ratios': ['bar'], 'fname': 'stress'},
            'att':    {'label': full_label, 'bands': ['betaL', 'betaH'], 'ratios': ['ei'],  'fname': 'attention'},
            'load':   {'label': full_label, 'bands': ['theta'],          'ratios': ['tli'], 'fname': 'cognitive_load'},
        }
        emo_cols = {
            'att':    'PM.Attention.Scaled',
            'stress': 'PM.CognitiveStress.Scaled',
            'load':   None,
        }
        cfg = metrics_setup.get(metric_type, {})
        return {
            'title':   cfg.get('label', metric_type.upper()),
            'bands':   cfg.get('bands', []),
            'ratios':  cfg.get('ratios', []),
            'col_emo': emo_cols.get(metric_type),
            'fname':   cfg.get('fname'),
        }

    # ------------------------------------------------------------------
    # Metodo principale
    # ------------------------------------------------------------------

    def plot_metrics(self, algo_df, emo_df, metric_type,
                     deepattnet_df=None, prob_map=None, test_res=None,
                     classifications=None, task_name=None, show_eq=False,
                     show_levels: bool = False):
        """
        Args:
            show_eq: Se True, mostra le box di qualità EEG. Default: False
        """
        self._set_task_save_dir(metric_type, task_name=task_name)
        cfg = self._get_metric_config(metric_type, task_name=task_name)
        if not cfg or algo_df.empty:
            return

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
        t_min = algo_df['start_timestamp'].min()
        t_max = algo_df['start_timestamp'].max()
        t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]
        x_calc = algo_df['start_timestamp_rel']

        # FIX #8/#9 — guard su emo_df prima di passarlo agli overlay
        if emo_df is not None and not emo_df.empty:
            self._apply_overlays([ax1, ax2, ax3], emo_df, test_res, t_min, t_max, t_offset, show_eq=show_eq)

        self._plot_ratio_variations(ax1, algo_df, x_calc, cfg,
                                    metric_type=metric_type, show_levels=show_levels)
        self._plot_band_variations(ax2, algo_df, x_calc, cfg)
        ratio_name = cfg['ratios'][0] if cfg.get('ratios') else ""
        col_ratio_avg = self._resolve_col(algo_df, self._ratio_col(ratio_name)) if ratio_name else None
        self._plot_baseline_norm_line(ax1, metric_type, has_ratio_avg=bool(col_ratio_avg))
        ax1.legend(loc='upper right', ncol=2, fontsize='small')
        ax2.legend(loc='upper right', ncol=2, fontsize='small')

        ax1.set_title("Ratio Variations", loc='left')
        ax2.set_title("Band Variations", loc='left')

        if classifications is not None:
            self._plot_cognitive_levels(ax3, classifications, metric_type)
            if (emo_df is not None and cfg['col_emo'] and
                    cfg['col_emo'] in emo_df.columns):
                ax3_twin = ax3.twinx()
                self._plot_emotiv_pred(ax3_twin, emo_df, cfg['col_emo'], t_min, t_max, t_offset)
                ax3_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
        else:
            self._populate_validation_axis(
                ax3, deepattnet_df, emo_df, prob_map,
                cfg.get('col_emo'), x_calc, t_min, t_max, t_offset,
                metric_type=metric_type)

        ax3.set_title("Emotiv / Rete Neurale", loc='left')

        self._finalize_and_save(fig, ax1, ax2, ax3, cfg['title'], metric_type)

    # ------------------------------------------------------------------
    # Livelli cognitivi (ax4)
    # ------------------------------------------------------------------

    def _plot_cognitive_levels(self, ax, classifications, metric_type):
        """Placeholder — sistema classifications non attivo nella pipeline corrente."""
        self._plot_text_center(ax, "Livelli cognitivi non disponibili.")

    # ------------------------------------------------------------------
    # Ratio variations (ax1)
    # ------------------------------------------------------------------

    def _plot_ratio_variations(self, ax, df, x, cfg, metric_type='', show_levels: bool = False):
        ratios = cfg.get('ratios', [])
        colors = ['seagreen', 'deepskyblue', 'coral', 'dodgerblue',
                  'mediumpurple', 'darkorange']
        channel_colors = {'T7': '#1f77b4', 'T8': '#ff7f0e'}

        for i, ratio in enumerate(ratios):
            color = colors[i % len(colors)]
            col_avg = self._resolve_col(df, self._ratio_col(ratio))
            if col_avg:
                avg_alpha = 0.35 if show_levels else 0.9
                utils.plot_line(ax, x, df[col_avg], label=f"AVG {ratio.upper()}",
                                color=color, alpha=avg_alpha)
                if not show_levels:
                    self._plot_ratio_thresholds(ax, metric_type, ratio, channel='avg')
                level_ax = self._plot_ratio_level_overlay(
                    ax, x, df[col_avg], metric_type, ratio, channel='avg', show_levels=show_levels)
                if level_ax is not None:
                    level_ax.legend(loc='lower right', fontsize='small')

            # Rapporti per singola banda/canale
            for ch in ['T7', 'T8']:
                col_ch = self._resolve_col(df, self._ratio_channel_col(ratio, ch))
                if col_ch:
                    utils.plot_line(ax, x, df[col_ch], label=f"{ratio.upper()} {ch}",
                                    color=channel_colors[ch], style='--', alpha=0.2)

        ax.set_ylabel(self.Y_LABEL)
        ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)
        ax.legend(loc='upper right', ncol=2, fontsize='small')

    # ------------------------------------------------------------------
    # Band power variations (ax2)
    # ------------------------------------------------------------------

    def _plot_band_variations(self, ax, df, x, cfg):
        bands = cfg.get('bands', [])
        colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71',
                  '#9b59b6', '#f39c12', '#1abc9c', '#e91e63']

        for i, band in enumerate(bands):
            for j, ch in enumerate(['T7', 'T8']):
                col_name = self._resolve_col(df, self._bp_col(band, ch))
                if col_name:
                    color = colors[(i * 2 + j) % len(colors)]
                    utils.plot_line(ax, x, df[col_name], label=f"{band.upper()} {ch}",
                               color=color, alpha=0.8)

        ax.set_ylabel(self.Y_LABEL)
        ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)
        ax.legend(loc='upper right', ncol=2, fontsize='small')


    # ------------------------------------------------------------------
    # Summary dashboard
    # ------------------------------------------------------------------

    def plot_summary_dashboard(self, task_data_dict, emo_df, test_res=None, show_eq=False,
                               show_levels: bool = False):
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        title_pad = 8

        summary_cfg = {
            'stroop': {'color': 'red', 'type': 'stress', 'title': 'Stress'},
            'sart': {'color': 'blue', 'type': 'att', 'title': 'Attention'},
            'arithmetic': {'color': 'green', 'type': 'load', 'title': 'Cognitive Load'},
        }

        deepattnet_axes: list[tuple[object, int]] = []
        for i, (task, info) in enumerate(summary_cfg.items()):
            data = task_data_dict.get(task)
            if data is None or data['algo_df'].empty:
                continue

            algo_df = data['algo_df']
            x = algo_df['start_timestamp_rel']
            cfg = self._get_metric_config(info['type'])
            ax_left, ax_right = axes[i, 0], axes[i, 1]

            t_min = algo_df['start_timestamp'].min()
            t_max = algo_df['start_timestamp'].max()
            t_offset = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]

            x_min_rel = x.min()
            x_max_rel = x.max()

            ax_left_t = cast(Axes, ax_left)
            ax_right_t = cast(Axes, ax_right)

            self._plot_summary_ratios(ax_left_t, algo_df, x, cfg, info['color'], info['title'],
                                      show_levels=show_levels)

            if emo_df is not None and not emo_df.empty:
                self._apply_overlays([ax_left_t, ax_right_t], emo_df, test_res,
                                     t_min, t_max, t_offset, show_eq=show_eq)

            ax_left_t.set_xlim(x_min_rel, x_max_rel)

            classifications = data.get('classifications')
            if classifications:
                self._plot_cognitive_levels(ax_right_t, classifications, info['type'])

                if emo_df is not None and not emo_df.empty:
                    col_emo = cfg.get('col_emo')
                    if col_emo and col_emo in emo_df.columns:
                        ax_right_twin = ax_right_t.twinx()
                        self._plot_emotiv_pred(ax_right_twin, emo_df, col_emo,
                                               t_min, t_max, t_offset)
                        ax_right_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
                        ax_right_twin.set_xlim(x_min_rel, x_max_rel)
            else:
                self._populate_validation_axis(
                    ax_right_t, data.get('network_df'), emo_df, data.get('prob_map'),
                    cfg.get('col_emo'), x, t_min, t_max, t_offset,
                    metric_type=info['type'])

                if data.get('network_df') is not None:
                    deepattnet_axes.append((ax_right_t, len(data.get('prob_map', {})) or 3))

            ax_right_t.set_xlim(x_min_rel, x_max_rel)

            # Titoli
            ax_left_t.set_title(f"{info['title']} — Ratio & Band Variations",
                                loc='left', fontsize=10, pad=title_pad)
            ax_right_t.set_title(f"{info['title']} — Emotiv / Rete Neurale",
                                 loc='left', fontsize=10, pad=title_pad)

            # ============================================================
            # FORMATTAZIONE ASSI X: 8 tick
            # Label SOLO per riga in basso (i == 2 = Cognitive Load)
            # ============================================================
            show_label = (i == 2)  # True solo per ultima riga

            for ax in (ax_left_t, ax_right_t):
                ax = cast(Axes, ax)
                self._format_xaxis(ax, num_ticks=8, show_label=show_label)
                ax.grid(True, alpha=0.1, linestyle='--')

                # Range fisso per asse metriche algoritmiche; padding solo per validazione
                if ax is ax_left_t:
                    ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)  # type: ignore[attr-defined]
                else:
                    y_min, y_max = ax.get_ylim()  # type: ignore[attr-defined]
                    y_range = y_max - y_min
                    if y_range > 0:
                        y_margin = y_range * 0.1
                        ax.set_ylim(y_min - y_margin, y_max + y_margin)  # type: ignore[attr-defined]

                x_min, x_max = ax.get_xlim()
                x_range = x_max - x_min
                if x_range > 0:
                    x_margin = x_range * 0.01
                    ax.set_xlim(x_min - x_margin, x_max + x_margin)

        plt.suptitle("Multi-Task Performance Summary", fontsize=20)
        plt.tight_layout(rect=(0.015, 0.03, 0.985, 0.97), h_pad=1.5)
        fig.subplots_adjust(hspace=0.3)

        # Fix ylim Rete Neurale
        for ax, n_levels in deepattnet_axes:
            y_min_fixed = -0.5
            y_max_fixed = n_levels - 0.5
            ax.set_ylim(y_min_fixed, y_max_fixed)  # type: ignore[attr-defined]
            ax.autoscale(enable=False, axis='y')  # type: ignore[attr-defined]
            ax.margins(y=0)  # type: ignore[attr-defined]

        plt.savefig(os.path.join(self.save_dir, "summary.png"), dpi=300)
        plt.show()

    def _plot_summary_ratios(self, ax, df, x, cfg, main_color, metric_title,
                             show_levels: bool = False):
        """
        FIX #2 — ylabel con unità corretta, label bande visibili in legenda,
        titolo descrittivo con nome metrica.
        I dati mostrati sono quelli del file metrica base, già scalati da
        std_metrics.py secondo la configurazione corrente.
        """

        ratio_name = cfg['ratios'][0] if cfg['ratios'] else ""
        col_ratio = self._resolve_col(df, self._ratio_col(ratio_name))

        if col_ratio:
            avg_alpha = 0.35 if show_levels else 1.0
            utils.plot_line(ax, x, df[col_ratio], label=f"{ratio_name.upper()} avg",
                       color=main_color, alpha=avg_alpha)
            if not show_levels:
                self._plot_ratio_thresholds(
                    ax,
                    cfg.get('fname', ''),
                    ratio_name,
                    channel='avg'
                )
            level_ax = self._plot_ratio_level_overlay(
                ax, x, df[col_ratio], cfg.get('fname', ''), ratio_name, channel='avg', show_levels=show_levels)
            if level_ax is not None:
                level_ax.legend(loc='lower right', fontsize='small')

        # Bande: visibili con label e colori distinti
        band_colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']
        for bi, band in enumerate(cfg.get('bands', [])):
            for ci, ch in enumerate(['T7', 'T8']):
                col_band = self._resolve_col(df, self._bp_col(band, ch))
                if col_band:
                    color = band_colors[(bi * 2 + ci) % len(band_colors)]
                    utils.plot_line(ax, x, df[col_band], label=f"{band.upper()} {ch}",
                               color=color, style='--', alpha=0.5)

        self._plot_baseline_norm_line(ax, cfg.get('fname', ''), has_ratio_avg=bool(col_ratio))


        ax.set_ylabel(self.Y_LABEL)
        ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)
        ax.set_title(f"{metric_title} — Ratio & Band Variations", loc='left', pad=12)
        ax.legend(loc='upper right', fontsize='x-small', ncol=2)

    # ------------------------------------------------------------------
    # Metodi invariati
    # ------------------------------------------------------------------

    def _apply_overlays(self, axes, emo_df, test_res, t_min, t_max, t_offset, show_eq=False):
        """
        Applica overlay ai grafici.

        Args:
            show_eq: Se True, mostra le box di qualità EEG. Default: False
        """
        for ax in axes:
            self._plot_eeg_quality_overlay(ax, emo_df, t_min, t_max, t_offset)
            if test_res is not None:
                self._plot_test_results(ax, test_res, t_offset)

    def _populate_validation_axis(self, ax, deepattnet_df, emo_df, prob_map,
                                  col_emo, x_calc, t_min, t_max, t_offset,
                                  metric_type=''):
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        has_emo = (emo_df is not None and not emo_df.empty and
                   col_emo and col_emo in emo_df.columns)

        if not has_deep and not has_emo:
            self._plot_text_center(ax, "No data loaded.")
            return

        # Calcola limiti comuni
        x_min_rel = x_calc.min()
        x_max_rel = x_calc.max()

        # Layout dedicato stress:
        # - asse sinistro: Emotiv [0..1]
        # - asse destro: classi NN (Relax/Stress)
        if metric_type == 'stress' and has_deep and has_emo:
            class_ax = ax.twinx()
            prob_ax = self._plot_network_pred(
                class_ax, deepattnet_df, prob_map, x_calc, metric_type=metric_type)
            self._plot_emotiv_pred(
                ax, emo_df, col_emo, t_min, t_max, t_offset, metric_type=metric_type)

            ax.set_ylabel("Emotiv Stress Scaled [0-1]")
            ax.set_ylim(0.0, 1.0)

            ax.set_xlim(x_min_rel, x_max_rel)
            class_ax.set_xlim(x_min_rel, x_max_rel)
            if prob_ax is not None:
                prob_ax.set_xlim(x_min_rel, x_max_rel)

            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = class_ax.get_legend_handles_labels()
            handles = h1 + h2
            labels = l1 + l2
            if prob_ax is not None:
                h3, l3 = prob_ax.get_legend_handles_labels()
                handles += h3
                labels += l3

            class_ax.legend(handles, labels, loc='upper left', fontsize='small', ncol=2)
            return

        ax_twin = None
        if has_deep:
            ax_twin = self._plot_network_pred(
                ax, deepattnet_df, prob_map, x_calc, metric_type=metric_type)
            if ax_twin:
                ax_twin.set_xlim(x_min_rel, x_max_rel)  # FIX: Twin axis

        if has_emo:
            target_ax = ax_twin if ax_twin else ax
            self._plot_emotiv_pred(
                target_ax, emo_df, col_emo, t_min, t_max, t_offset,
                metric_type=metric_type)
            target_ax.set_xlim(x_min_rel, x_max_rel)  # FIX: Emotiv axis

        # FIX: Forza xlim anche sull'asse principale
        ax.set_xlim(x_min_rel, x_max_rel)

        if ax_twin is not None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_twin.get_legend_handles_labels()
            ax_twin.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small', ncol=2)
        else:
            ax.legend(loc='upper left', fontsize='small')

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference, metric_type=''):
        rel_min, rel_max = x_reference.min(), x_reference.max()
        prob_map = prob_map or {}
        level_order = list(prob_map.keys())
        if not level_order:
            print("[plotter] prob_map non disponibile: skip rete")
            return None

        required_cols = {'timestamp_rel', 'start', 'end', 'PREDICTION', 'LABEL'}
        missing = [c for c in required_cols if c not in deep_df.columns]
        if missing:
            print(f"[plotter] CSV inferenza non conforme, colonne mancanti: {missing}")
            return None

        prob_cols = list(prob_map.values())
        has_prob_cols = bool(prob_cols) and all(col in deep_df.columns for col in prob_cols)

        # ============================================================
        # COSTRUISCI TIMELINE CON RISOLUZIONE ALTA (0.1s o 0.01s)
        # ============================================================
        RESOLUTION = 0.01  # 100ms di risoluzione (o usa 0.01 per 10ms)

        # Calcola numero di bin
        duration = rel_max - rel_min
        num_bins = max(1, int(np.ceil(duration / RESOLUTION)))

        timeline_probs = np.zeros((num_bins, len(level_order)), dtype=np.float64)
        class_votes = np.zeros((num_bins, len(level_order)), dtype=np.float64)
        counts = np.zeros(num_bins, dtype=np.float64)

        # Riempi timeline
        label_to_idx = {lbl.lower(): i for i, lbl in enumerate(level_order)}
        for _, row in deep_df.iterrows():
            start_local = float(row['start'])
            s_raw = float(row['timestamp_rel'])
            e_raw = float(row['timestamp_rel']) + (float(row['end']) - start_local)

            if not np.isfinite(s_raw) or not np.isfinite(e_raw) or e_raw <= s_raw:
                continue

            # Skippa finestre completamente fuori dal range
            if e_raw < rel_min or s_raw > rel_max:
                continue

            # Taglia agli estremi
            s_abs = max(s_raw, rel_min)
            e_abs = min(e_raw, rel_max)

            # Converti in indici bin (relativi a rel_min)
            s_idx = int(np.floor((s_abs - rel_min) / RESOLUTION))
            e_idx = int(np.ceil((e_abs - rel_min) / RESOLUTION))

            # Clamp agli estremi dell'array
            s_idx = max(0, s_idx)
            e_idx = min(num_bins, e_idx)

            if s_idx >= num_bins or e_idx <= 0:
                continue

            pred_idx = None
            if has_prob_cols:
                row_probs = np.array([
                    float(row.get(col_name, 0.0)) for col_name in prob_cols
                ], dtype=np.float64)
                timeline_probs[s_idx:e_idx, :] += row_probs
                counts[s_idx:e_idx] += 1
                pred_idx = int(np.argmax(row_probs))
            elif pd.notna(row.get('PREDICTION')):
                try:
                    pred_idx = int(row.get('PREDICTION'))
                except (TypeError, ValueError):
                    pred_idx = None
            elif pd.notna(row.get('LABEL')):
                pred_idx = label_to_idx.get(str(row.get('LABEL')).strip().lower())

            if pred_idx is not None and 0 <= pred_idx < len(level_order):
                class_votes[s_idx:e_idx, pred_idx] += 1

        if has_prob_cols:
            valid_counts = counts.copy()
            valid_counts[valid_counts == 0] = 1
            avg_probs = timeline_probs / valid_counts[:, np.newaxis]
            winning_class_idx = np.argmax(avg_probs, axis=1).astype(float)
            winning_class_idx[counts == 0] = np.nan
        else:
            vote_tot = class_votes.sum(axis=1)
            winning_class_idx = np.argmax(class_votes, axis=1).astype(float)
            winning_class_idx[vote_tot == 0] = np.nan
            avg_probs = None

        # ============================================================
        # ASSE TEMPORALE (parte da rel_min con step RESOLUTION)
        # ============================================================
        t_axis = np.linspace(rel_min, rel_min + num_bins * RESOLUTION, num_bins)

        # ============================================================
        # PLOT
        # ============================================================
        ax_probs = None
        colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']

        if has_prob_cols and avg_probs is not None:
            ax_probs = ax.twinx()
            for i, level in enumerate(level_order):
                utils.plot_line(ax_probs, t_axis, avg_probs[:, i],
                           label=f'NN-{level}', color=colors[i % len(colors)],
                           alpha=0.3, style='--')

        ax.step(t_axis, winning_class_idx,
                where='post', color='gray',
                label=self._nn_series_label(metric_type),
                zorder=1, linewidth=1.5)

        # ============================================================
        # LIMITI ESATTI
        # ============================================================
        ax.set_xlim(rel_min, rel_max)
        if ax_probs is not None:
            ax_probs.set_xlim(rel_min, rel_max)

        ax.set_yticks(range(len(level_order)))
        ax.set_yticklabels(level_order, fontsize=8)
        ax.set_ylabel('Rete Neurale — Classe')
        ax.set_ylim(-0.5, len(level_order) - 0.5)
        if ax_probs is not None:
            ax_probs.set_ylabel('Rete Neurale — Prob.', color='gray')

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset, metric_type=''):
        raw_crop = raw_df.loc[
            (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
            ].copy()

        if raw_crop.empty:
            print(f"[plotter] Emotiv crop vuoto per intervallo [{t_min}, {t_max}]")
            return

        # Patch bordi per interpolazione
        if not raw_crop.empty:
            last_before = raw_df[raw_df['Timestamp'] < t_min].tail(1)
            first_after = raw_df[raw_df['Timestamp'] > t_max].head(1)

            if not last_before.empty and pd.isna(raw_crop[col_emo].iloc[0]):
                raw_crop.iloc[0, raw_crop.columns.get_loc(col_emo)] = \
                    last_before[col_emo].values[0]
            if not first_after.empty and pd.isna(raw_crop[col_emo].iloc[-1]):
                raw_crop.iloc[-1, raw_crop.columns.get_loc(col_emo)] = \
                    first_after[col_emo].values[0]

            raw_crop[col_emo] = raw_crop[col_emo].interpolate(method='linear')

            # Plot
            t_rel = raw_crop['Timestamp'] - t_offset
            utils.plot_line(ax, t_rel, raw_crop[col_emo],
                       label=f"Emotiv: {col_emo}", color='black', alpha=1.0)

            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled [0–1]")

        if self._use_unit_emotiv_scale(metric_type, col_emo):
            ax.set_ylim(0.0, 1.0)
        else:
            ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)

    def _plot_eeg_quality_overlay(self, ax, raw_df, t_min, t_max, t_offset, show_eq=False):
        """
        Mostra intervalli di qualità EEG scadente.

        Args:
            show_eq: Se True, mostra le box grigie con alpha=0.5. Default: False
        """
        if not show_eq:
            return

        col_eq = 'EQ.OVERALL'
        if col_eq not in raw_df.columns: return
        df_crop = raw_df.loc[
            (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
        ].copy()
        if df_crop.empty: return
        df_crop['t_rel'] = df_crop['Timestamp'] - t_offset
        df_bad = df_crop[df_crop[col_eq].notna() & (df_crop[col_eq] < 100)]
        if df_bad.empty: return

        intervals: list[tuple[float, float, float]] = []
        prev_t = None
        current_start = None
        current_end = None
        min_quality = None
        sample_interval = 0.5
        for _, row in df_bad.iterrows():
            t_rel, quality = row['t_rel'], row[col_eq]
            if prev_t is None or (t_rel - prev_t) > sample_interval * 1.5:
                if current_start is not None and current_end is not None and min_quality is not None:
                    intervals.append((current_start, current_end, min_quality))
                current_start = t_rel - sample_interval / 2
                current_end   = t_rel + sample_interval / 2
                min_quality   = quality
            else:
                current_end = t_rel + sample_interval / 2
                min_quality = quality if min_quality is None else min(min_quality, quality)
            prev_t = t_rel
        if current_start is not None and current_end is not None and min_quality is not None:
            intervals.append((current_start, current_end, min_quality))

        for t_start, t_end, quality in intervals:
            ax.axvspan(t_start, t_end, alpha=0.1, color='gray', zorder=0)

    def _plot_test_results(self, ax, df, t_offset):
        """
        Mostra solo i test sbagliati o missati (timeout) come box colorate.

        - Rosso (alpha=0.1): risposta sbagliata
        - Blu (alpha=0.1): timeout/missato
        - Box dall'onsetTime al responseTime
        """
        if df.empty:
            return

        for _, row in df.iterrows():

            # Determina il colore in base al tipo di errore
            if row.get('isCorrect', False):
                color = 'white' # Corretto
            elif row.get('isTimeout', False):
                color = 'blue'  # Missato/Timeout
            else:
                color = 'red'   # Sbagliato

            # Calcola l'intervallo temporale dell'evento
            onset_time = row.get('onsetTime', row.get('responseTime')) - t_offset
            response_time = row['responseTime'] - t_offset

            # Corretto: span vuoto (solo contorno). Errori/timeout: span pieno.
            # if color == 'green':
            #     ax.axvspan(onset_time, response_time,
            #                facecolor='none', edgecolor='green', linewidth=1.2, zorder=0, alpha=0.3)
            # else:
            ax.axvspan(onset_time, response_time, alpha=0.1, color=color, zorder=0)

    def _plot_text_center(self, ax, text, color='black'):
        ax.text(0.5, 0.5, text, ha='center', va='center',
                transform=ax.transAxes, color=color, fontsize=12)

    def _format_xaxis(self, ax, num_ticks=12, show_label=True):
        """
        Formatta asse X con tick MM:SS uniformemente spaziati.

        Args:
            num_ticks: Numero di tick (default 12)
            show_label: Se True mostra "Time (MM:SS)"
        """

        def time_formatter(val, pos):
            mins = int(val // 60)
            secs = int(val % 60)
            return f"{mins:02d}:{secs:02d}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))

        # Genera tick uniformi
        x_min, x_max = ax.get_xlim()
        all_ticks = np.linspace(x_min, x_max, num_ticks)
        ax.set_xticks(all_ticks)

        if show_label:
            ax.set_xlabel("Time (MM:SS)", fontsize=10)
        else:
            ax.set_xlabel("")

        # Mostra le tick label X solo quando richiesto (es. ultima riga nel summary).
        ax.tick_params(axis='x', which='both', labelbottom=show_label)

        # Callback per zoom
        def on_xlims_change(event_ax):
            if event_ax != ax:
                return
            new_x_min, new_x_max = ax.get_xlim()
            new_ticks = np.linspace(new_x_min, new_x_max, num_ticks)
            ax.set_xticks(new_ticks)
            ax.figure.canvas.draw_idle()

        # Disconnetti vecchi callback
        try:
            cid_list = list(ax.callbacks.callbacks.get('xlim_changed', {}).keys())
            for cid in cid_list:
                ax.callbacks.disconnect(cid)
        except:
            pass

        ax.callbacks.connect('xlim_changed', on_xlims_change)

    def _finalize_and_save(self, fig, ax1: Axes, ax2: Axes, ax3: Axes, title, metric_type):
        # ============================================================
        # FORMATTAZIONE ASSI X: 12 tick, label solo su ax3
        # ============================================================
        self._format_xaxis(ax1, num_ticks=12, show_label=False)
        self._format_xaxis(ax2, num_ticks=12, show_label=False)
        self._format_xaxis(ax3, num_ticks=12, show_label=True)  # ← Solo questo

        # ============================================================
        # PADDING
        # ============================================================
        for ax in [ax1, ax2]:
            ax.set_ylim(self.Y_LIM_MIN, self.Y_LIM_MAX)

            x_min, x_max = ax.get_xlim()
            x_range = x_max - x_min
            if x_range > 0:
                x_margin = x_range * 0.01
                ax.set_xlim(x_min - x_margin, x_max + x_margin)

            ax.grid(True, alpha=0.2, linestyle='--')

        # ax3: solo padding X
        x_min, x_max = ax3.get_xlim()
        x_range = x_max - x_min
        if x_range > 0:
            x_margin = x_range * 0.01
            ax3.set_xlim(x_min - x_margin, x_max + x_margin)

        ax3.grid(True, alpha=0.2, linestyle='--')

        # ============================================================
        # TIGHT_LAYOUT
        # ============================================================
        plt.suptitle(f"{title} Analysis", fontsize=16)
        plt.tight_layout(rect=(0, 0.03, 1, 0.97))
        plt.subplots_adjust(hspace=0.25)

        # ============================================================
        # FIX YLIM DEEPATTNET
        # ============================================================
        has_deepattnet = any('NN-' in line.get_label() for line in ax3.get_lines())

        if has_deepattnet:
            n_levels = len(ax3.get_yticklabels())
            y_min_fixed = -0.5
            y_max_fixed = n_levels - 0.5
            ax3.set_ylim(y_min_fixed, y_max_fixed)
            ax3.autoscale(enable=False, axis='y')
            ax3.margins(y=0)
        else:
            y_min, y_max = ax3.get_ylim()
            y_range = y_max - y_min
            if y_range > 0:
                y_margin = y_range * 0.12
                ax3.set_ylim(y_min - y_margin, y_max + y_margin)

        metric_file = 'attention' if metric_type == 'att' else metric_type
        plt.savefig(os.path.join(self.save_dir, f"{metric_file}.png"), dpi=300)
        plt.show()

