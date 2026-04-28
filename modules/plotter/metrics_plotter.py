from . import *
from .utils import add_plot_tooltips, _extend_step
import shutil
from typing import cast
from matplotlib.axes import Axes
import modules.CONSTANTS as cst
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import json

class MetricPlotter:
    Y_LABEL = 'Variation [0-1]'
    Y_LIM_MIN, Y_LIM_MAX = -0.1, 1.1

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
                    mapped_tail = os.sep + mapped_tail if mapped_tail else os.sep
                return f"{drive}{mapped_tail}" if drive else mapped_tail
                
        return records_session_dir

    def __init__(self, save_dir=None, base_dir=None, reset_dir=False):
        self.base_dir = base_dir
        self.plots_root = 'PLOTS'
        if base_dir:
            res_base = self._resolve_results_session_dir(base_dir) or base_dir
            self.plots_root = os.path.join(res_base, 'PLOTS')
        
        self.save_dir = save_dir or os.path.join(self.plots_root, 'metric_plots')
        os.makedirs(self.save_dir, exist_ok=True)
        
        res_base = self._resolve_results_session_dir(base_dir) or base_dir
        thr_p = os.path.join(res_base, 'ANALYSIS_RES', 'thresholds.json')
        self._global_thresholds = None
        if os.path.isfile(thr_p):
            try:
                with open(thr_p, 'r') as f:
                    self._global_thresholds = json.load(f)
            except:
                pass
            
        bs_p = os.path.join(res_base, 'ANALYSIS_RES', 'baseline_reference', 'baseline_reference_norm.json')
        self._baseline_stats = None
        if os.path.isfile(bs_p):
            try:
                with open(bs_p, 'r') as f:
                    self._baseline_stats = json.load(f)
            except:
                pass

    def _scale_semantically(self, values, thresholds):
        """Mappa i valori reali in uno spazio semantico equidistante [0..1] per N soglie."""
        if not thresholds or not isinstance(thresholds, dict):
            return values
            
        items = sorted([(k, float(v)) for k, v in thresholds.items()], key=lambda x: x[1])
        if not items:
            return values
            
        xp = [it[1] for it in items]
        fp = np.linspace(0.0, 1.0, len(items))
        return np.interp(values, xp, fp)

    def _get_band_thresholds(self, band_name, channel='avg'):
        if not self._global_thresholds:
            return None
        return self._global_thresholds.get('bp', {}).get(band_name, {}).get(channel)

    def _metric_display_name(self, metric_type: str) -> str:
        mapping = {
            'stress': 'Stress',
            'att': 'Attention',
            'load': 'Load'
        }
        return mapping.get(metric_type, metric_type.upper())

    def _plot_ratio_variations(self, ax, df, x, cfg, metric_type='', y_range=None, t_global_start=None):
        ratios = cfg.get('ratios', [])
        mode = y_range or cst.Y_PLOT_RANGE

        thr = None
        if self._global_thresholds and ratios:
            thr = self._global_thresholds.get('ratio', {}).get(ratios[0], {}).get('avg')

        use_sem = (mode in ("threshold", "discrete") and thr)
        colors = ['seagreen', 'deepskyblue', 'coral', 'dodgerblue']

        for i, ratio in enumerate(ratios):
            main_lines = []
            col = f"ratio.{ratio}.avg"

            # Recupero baseline solo per AVG
            bl_val = (self._baseline_stats or {}).get('ratio', {}).get(metric_type, {}).get(ratio, {}).get('avg', {}).get('baseline_norm')
            bl_suffix = f" (BL: {bl_val:.2f})" if (not use_sem and bl_val is not None) else ""

            if col in df.columns:
                y = df[col].to_numpy()
                if use_sem:
                    y = self._scale_semantically(y, thr)
                if mode == "discrete":
                    x_ext, y_ext = _extend_step(np.asarray(x), y)
                    l = ax.step(x_ext, y_ext, where='post', label=f"AVG {ratio.upper()}{bl_suffix}", color=colors[i%4])[0]
                else:
                    l = ax.plot(x, y, label=f"AVG {ratio.upper()}{bl_suffix}", color=colors[i%4], linewidth=1.5)[0]
                main_lines.append(l)

                # Linea orizzontale solo per AVG
                if not use_sem and bl_val is not None:
                    ax.axhline(bl_val, color=colors[i%4], linestyle=':', linewidth=0.8, alpha=0.4)

            add_plot_tooltips(main_lines, t_global_start=0)
        
        if use_sem:
            it = sorted(thr.items(), key=lambda x: x[1])
            ticks = np.linspace(0.0, 1.0, len(it))
            ax.set_yticks(ticks)
            ax.set_yticklabels([f'{k.capitalize()} {self._metric_display_name(metric_type)}' for k, _ in it], fontsize=8)
            ax.set_ylabel("")
            for v in ticks:
                ax.axhline(v, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
        else:
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
            ax.set_ylabel(self.Y_LABEL)
            
        ax.set_ylim(-0.1, 1.1)
        ax.legend(loc='upper right', fontsize='x-small', ncol=2)

    def _plot_band_variations(self, ax, df, x, cfg, metric_type='', y_range=None, t_global_start=None):
        bands = cfg.get('bands', [])
        mode = y_range or cst.Y_PLOT_RANGE
        colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']

        for i, band in enumerate(bands):
            lines = []
            thr = self._get_band_thresholds(band)
            use_sem = (mode in ("threshold", "discrete") and thr)
            for j, ch in enumerate(['T7', 'T8']):
                col = f"band.{band}.{ch}"
                if col in df.columns:
                    y = df[col].to_numpy()
                    if use_sem:
                        y = self._scale_semantically(y, thr)
                    l = ax.plot(x, y,
                            label=f"{band.upper()} {ch}",
                            color=colors[(i*2+j)%4],
                            alpha=0.7)[0]
                    lines.append(l)
            add_plot_tooltips(lines, t_global_start=0)
            
            if use_sem:
                it = sorted(thr.items(), key=lambda x: x[1])
                ticks = np.linspace(0.0, 1.0, len(it))
                ax.set_yticks(ticks)
                ax.set_yticklabels([f'{k.capitalize()}' for k, _ in it], fontsize=8)
                ax.set_ylabel("")
                for v in ticks:
                    ax.axhline(v, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
            else:
                ax.set_yticks(np.linspace(0.0, 1.0, 6))
                ax.set_ylabel(self.Y_LABEL)
                
        ax.set_ylim(-0.1, 1.1)
        ax.legend(loc='upper right', fontsize='x-small', ncol=2)

    def _get_metric_config(self, metric_type):
        m_s = {
            'stress': {'bands': ['betaH', 'alpha'], 'ratios': ['bar'], 'fname': 'stress', 'pm': 'Stress'},
            'att':    {'bands': ['betaL', 'betaH'], 'ratios': ['ei'],  'fname': 'attention', 'pm': 'Attention'},
            'load':   {'bands': ['theta', 'alpha'], 'ratios': ['tli'], 'fname': 'cognitive_load', 'pm': 'Load'},
        }
        cfg = m_s.get(metric_type, {'bands':[],'ratios':[], 'pm': 'Metric'})
        emo_cols = {'att': 'pm.attention.emo_scaled', 'stress': 'pm.stress.emo_scaled', 'load': None}
        return {
            'bands': cfg['bands'],
            'ratios': cfg['ratios'],
            'col_emo': emo_cols.get(metric_type),
            'fname': cfg.get('fname'),
            'pm_name': cfg['pm']
        }

    def plot_metrics(self, algo_df, metric_type, net_df=None, test_res=None, task_name=None, y_range=None, show_levels: bool = False, parent_frame=None):
        cfg = self._get_metric_config(metric_type)
        if algo_df.empty:
            return

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), sharex=True)

        # Calcola t_global_start per label MM:SS, usa asse X relativo
        t_global_start = algo_df['start_timestamp'].iloc[0] - algo_df['start_timestamp_rel'].iloc[0]
        x = algo_df['start_timestamp'] - t_global_start

        self._apply_overlays([ax1, ax2, ax3], algo_df, test_res, t_global_start)
        self._plot_ratio_variations(ax1, algo_df, x, cfg, metric_type=metric_type, y_range=y_range, t_global_start=t_global_start)
        self._plot_band_variations(ax2, algo_df, x, cfg, metric_type=metric_type, y_range=y_range, t_global_start=t_global_start)

        self._plot_baseline_norm_line(ax1, metric_type, y_range=y_range)

        ax1.set_title("Ratio Variations", loc='left')
        ax2.set_title("Band Variations", loc='left')

        self._populate_validation_axis(ax3, net_df, algo_df, x, t_global_start, metric_type, test_res=test_res)
        ax3.set_title(f"Emotiv PM & Neural Network ({cfg['pm_name']})", loc='left')

        self._finalize_and_save(fig, ax1, ax2, ax3,
                               f"{task_name.upper()} - {cfg['pm_name'].upper()}" if task_name else metric_type.upper(),
                               metric_type,
                               t_global_start=t_global_start,
                               parent_frame=parent_frame)

    def _plot_baseline_norm_line(self, ax, metric_type, y_range=None):
        cfg = self._get_metric_config(metric_type)
        ratios = cfg.get('ratios', [])
        r_n = ratios[0] if ratios else None
        if not r_n:
            return
            
        val = (self._baseline_stats or {}).get('ratio', {}).get(metric_type, {}).get(r_n, {}).get('avg', {}).get('baseline_norm')
        if val is not None:
            mode = y_range or cst.Y_PLOT_RANGE
            if mode in ("threshold", "discrete"):
                thr = self._global_thresholds.get('ratio', {}).get(r_n, {}).get('avg')
                if thr:
                    val = self._scale_semantically(np.array([val]), thr)[0]
            ax.axhline(val, color='#6a1b9a', linestyle='dotted', linewidth=1.2, alpha=0.8, label=f"Baseline {r_n.upper()}")

    def _populate_validation_axis(self, ax, net_df, eeg_df, x_calc, t_global_start, metric_type, test_res=None):
        cfg = self._get_metric_config(metric_type)
        col_emo = cfg['col_emo']
        has_net = (net_df is not None and not net_df.empty)
        has_emo = (eeg_df is not None and col_emo in eeg_df.columns)
        
        if not has_net and not has_emo:
            return
            
        # Aggiunta Task Results in background (overlay errori)
        if test_res is not None:
            self._plot_test_results(ax, test_res, t_global_start)

        if has_emo:
            # Nessuna baseline stampata per Emotiv PM come richiesto
            l_emo = ax.plot(x_calc, eeg_df[col_emo].to_numpy(),
                            label=f"Emotiv PM {cfg['pm_name']}",
                            color='black', linewidth=1.2, alpha=0.8)[0]
            add_plot_tooltips([l_emo], t_global_start=0)
            ax.set_ylim(-0.1, 1.1)
            ax.set_ylabel(self.Y_LABEL)
            
        if has_net:
            target_ax = ax.twinx() if has_emo else ax
            self._plot_network_pred(target_ax, net_df, x_calc, metric_type, t_global_start)
            if has_emo:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = target_ax.get_legend_handles_labels()
                target_ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='x-small', ncol=2)
            else:
                ax.legend(loc='upper left', fontsize='x-small')
        else:
            ax.legend(loc='upper left', fontsize='x-small')
        
        ax.grid(True, alpha=0.2, linestyle='--')

    def _plot_network_pred(self, ax, net_df, x_ref, metric_type, t_global_start):
        """
        Plotta le predizioni della rete neurale usando timestamp assoluti.
        x_ref contiene i timestamp assoluti dall'algo_df.
        """
        col = 'LABEL' if 'LABEL' in net_df.columns else ('PREDICTION' if 'PREDICTION' in net_df.columns else None)
        if not col or ('timestamp' not in net_df.columns and 'timestamp_rel' not in net_df.columns):
            return

        hierarchies = {
            'load': ['relaxed', 'normalwl', 'moderatewl', 'highwl'],
            'stress': ['relax', 'stress']
        }
        ref_h = hierarchies.get(metric_type, [])
        if not ref_h:
            return

        n_l = len(ref_h)
        if metric_type == 'load':
            display_labels = ['Low', 'Normal', 'Moderate', 'High']
        else:
            display_labels = ['Relax', 'Stress']

        RESOLUTION = 0.01
        abs_min, abs_max = x_ref.min(), x_ref.max()
        bins = max(1, int(np.ceil((abs_max - abs_min) / RESOLUTION)))
        votes = np.zeros((bins, n_l))

        l_to_i = {lbl: i for i, lbl in enumerate(ref_h)}
        p_to_i = {str(i): i for i in range(n_l)}

        for _, r in net_df.iterrows():
            s = float(r['timestamp'])
            if t_global_start is not None:
                s -= t_global_start
                
            e = s + (float(r['end']) - float(r['start']))
            if e < abs_min or s > abs_max:
                continue
            s_i = max(0, int((max(s, abs_min) - abs_min) / RESOLUTION))
            e_i = min(bins, int((min(e, abs_max) - abs_min) / RESOLUTION))
            
            val = str(r[col]).strip().lower()
            idx = l_to_i.get(val)
            if idx is None:
                try:
                    p_str = str(int(float(val)))
                    idx = p_to_i.get(p_str)
                except:
                    idx = None
                    
            if idx is not None and 0 <= idx < n_l:
                votes[s_i:e_i, idx] += 1
                
        y_steps = np.linspace(0.0, 1.0, n_l)
        winning = np.argmax(votes, axis=1).astype(float)
        winning[votes.sum(axis=1) == 0] = np.nan
        y_vals = np.array([y_steps[int(idx)] if np.isfinite(idx) else np.nan for idx in winning])

        t_axis = np.linspace(abs_min, abs_min + bins * RESOLUTION, bins)
        t_axis_ext = np.append(t_axis, t_axis[-1] + RESOLUTION)
        y_vals_ext = np.append(y_vals, y_vals[-1] if np.isfinite(y_vals[-1]) else np.nan)
        l_net = ax.step(t_axis_ext, y_vals_ext,
                where='post',
                color='black',
                alpha=0.7,
                linewidth=1.0,
                linestyle='--',
                label='Neural Network Prediction')[0]
        add_plot_tooltips([l_net], t_global_start=0)
                
        # Forzatura tick per mostrare tutti i livelli anche se non presenti nei dati
        ax.set_yticks(y_steps)
        ax.set_yticklabels(display_labels, fontsize=8, color='blue')
        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel("") # Rimosso label asse Y
        ax.set_ylim(-0.1, 1.1)

    def _apply_overlays(self, axes, df, test_res, t_global_start):
        for ax in axes:
            if test_res is not None:
                self._plot_test_results(ax, test_res, t_global_start)

    def _plot_test_results(self, ax, df, t_global_start):
        """
        Visualizza gli errori dei task results come overlay.
        Usa timestamp assoluti direttamente (onsetTime, responseTime).
        """
        if df is None or df.empty:
            return
        for _, r in df.iterrows():
            c = 'white' if r.get('isCorrect') else ('blue' if r.get('isTimeout') else 'red')
            t_onset = pd.to_numeric(r.get('onsetTime', r.get('responseTime')), errors='coerce')
            t_resp = pd.to_numeric(r['responseTime'], errors='coerce')
            
            if not np.isfinite(t_onset) or not np.isfinite(t_resp):
                continue
                
            if t_global_start is not None:
                t_onset -= t_global_start
                t_resp -= t_global_start
            ax.axvspan(float(t_onset), float(t_resp),
                       color=c,
                       alpha=0.1,
                       zorder=0)

    def _format_xaxis(self, ax, t_global_start, num_ticks=12, show_label=True):
        """
        Formatta l'asse X per mostrare timestamp assoluti come label MM:SS relativi.
        """
        def time_formatter(val, pos):
            rel_time = val
            mins = int(rel_time // 60)
            secs = int(rel_time % 60)
            return f"{mins:02d}:{secs:02d}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))
        if show_label:
            ax.set_xlabel("Time (MM:SS)")
        ax.grid(True, alpha=0.2, linestyle='--')

        def on_xlims_change(e_ax):
            if e_ax != ax:
                return
            ax.set_xticks(np.linspace(*ax.get_xlim(), num_ticks))
            ax.figure.canvas.draw_idle()

        ax.callbacks.connect('xlim_changed', on_xlims_change)

    def _finalize_and_save(self, fig, ax1, ax2, ax3, title, metric_type, t_global_start, parent_frame=None):
        for ax in [ax1, ax2, ax3]:
            self._format_xaxis(ax, t_global_start, show_label=(ax==ax3))
            x_min, x_max = ax.get_xlim()
            x_pad = (x_max - x_min) * 0.01
            if x_pad > 0:
                ax.set_xlim(x_min - x_pad, x_max + x_pad)
            ax.set_ylim(-0.1, 1.1)
            
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout(rect=(0, 0.03, 1, 0.97))
        plt.subplots_adjust(hspace=0.25)
        
        # Salvataggio su file
        save_path = os.path.join(self.save_dir, f"{metric_type}.png")
        fig.savefig(save_path, dpi=300)
        
        if parent_frame:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, parent_frame)
            toolbar.update()
            canvas.get_tk_widget().pack(fill='both', expand=True)
        else:
            plt.show()

    def plot_summary_dashboard(self, task_data, task_name=None, test_res=None, y_range=None, show_levels: bool = False, parent_frame=None):
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        tasks = [('stress','red','Stress'), ('att','blue','Attention'), ('load','green','Cognitive Load')]

        for i, (m_key, color, label) in enumerate(tasks):
            d = task_data.get(m_key)
            if not d:
                # Se mancano i dati per una metrica, puliamo gli assi corrispondenti
                axes[i,0].set_visible(False)
                axes[i,1].set_visible(False)
                continue

            algo = d['algo_df']
            t_global_start = algo['start_timestamp'].iloc[0] - algo['start_timestamp_rel'].iloc[0]
            x = algo['start_timestamp'] - t_global_start  # Usa timestamp relativo

            # Subplot Sinistro: Rapporto + Bande
            self._plot_summary_ratios(axes[i,0], algo, x, m_key, color, label, y_range=y_range, test_res=test_res, t_global_start=t_global_start)

            # Subplot Destro: Emotiv + Rete
            self._populate_validation_axis(axes[i,1], d.get('net_df'), algo, x, t_global_start, m_key, test_res=test_res)
            # Formattazione asse X per subplot destro
            self._format_xaxis(axes[i,1], t_global_start, show_label=True)
            
        title = f"{task_name.upper()} - SUMMARY" if task_name else "Task Performance Summary"
        plt.suptitle(title, fontsize=18, fontweight='bold')
        plt.tight_layout(rect=(0, 0.03, 1, 0.97))
        fig.subplots_adjust(wspace=0.2, hspace=0.3)
        
        # Salvataggio su file
        save_path = os.path.join(self.save_dir, "summary.png")
        fig.savefig(save_path, dpi=300)
        
        if parent_frame:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, parent_frame)
            toolbar.update()
            canvas.get_tk_widget().pack(fill='both', expand=True)
        else:
            plt.show()

    def _plot_summary_ratios(self, ax, df, x, m_type, color, title, y_range=None, test_res=None, t_global_start=None):
        cfg = self._get_metric_config(m_type)
        r_n = cfg['ratios'][0]
        mode = y_range or cst.Y_PLOT_RANGE
        thr = self._global_thresholds.get('ratio', {}).get(r_n, {}).get('avg') if self._global_thresholds and r_n else None
        band_colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']
        use_sem = (mode in ("threshold", "discrete") and thr)

        # Overlay task results
        if test_res is not None and t_global_start is not None:
            self._plot_test_results(ax, test_res, t_global_start)

        band_lines = []
        for i, band in enumerate(cfg.get('bands', [])):
            t_b = self._get_band_thresholds(band)
            for j, ch in enumerate(['T7', 'T8']):
                c_b = f"band.{band}.{ch}"
                if c_b in df.columns:
                    y_b = df[c_b].to_numpy()
                    if mode in ("threshold", "discrete") and t_b:
                        y_b = self._scale_semantically(y_b, t_b)
                    
                    l_b = ax.plot(x, y_b, color=band_colors[(i*2+j)%4], alpha=0.15, linewidth=0.8, label=f"{band.upper()} {ch}")[0]
                    band_lines.append(l_b)
        add_plot_tooltips(band_lines, t_global_start=0)

        self._plot_baseline_norm_line(ax, m_type, y_range=y_range)
        col = f"ratio.{r_n}.avg"

        if col in df.columns:
            y = df[col].to_numpy()
            if mode in ("threshold", "discrete") and thr:
                y = self._scale_semantically(y, thr)

            l_main = ax.plot(x, y, color=color, label=f"{r_n.upper()} avg", linewidth=1.5, zorder=5)[0]
            add_plot_tooltips([l_main], t_global_start=0)
            
            if mode in ("threshold", "discrete") and thr:
                it = sorted(thr.items(), key=lambda x: x[1])
                ax.set_yticks(np.linspace(0, 1, len(it)))
                ax.set_yticklabels([f'{k.capitalize()}' for k, _ in it], fontsize=7)
                
        if t_global_start is not None:
            self._format_xaxis(ax, t_global_start, show_label=True)
        ax.set_ylim(-0.1, 1.1)
        ax.set_title(title, loc='left')
        ax.legend(fontsize='x-small', ncol=2)
        ax.grid(True, alpha=0.2, linestyle='--')
