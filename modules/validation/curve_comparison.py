"""
curve_comparison.py
===================
Interactive curve visualization and multi-modal comparison module (Option 1).
Provides interactive Tkinter UI for inspecting EEG feature curves, Emotiv Performance
Metrics, and neural network predictions across experimental tasks.
"""

import os
import glob
import re
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.ticker as ticker
from scipy.stats import pearsonr, spearmanr
from fastdtw import fastdtw

from modules.plotter.comparison_plotter import ComparisonPlotter
from modules.plotter.results_paths import time_formatter
from .. import CONSTANTS as cst
from .utils import (
    ALL_TASKS_ORDERED,
    _resolve_results_root_dir,
    _find_subject_records_dir,
    _select_folder,
)
from ..logging_utils import debug, warning
from modules.plotter.utils import close_tk_window

# Shared with ComparisonPlotter: a single implementation.
_curve_metric_from_filename = ComparisonPlotter._curve_metric_from_filename

def _get_active_files_for_scale(eeg_files, show_norm=True):
    """
    Returns files corresponding to the requested scale (norm or raw).
    If show_norm is True, converts raw files to _norm.csv if available.
    If show_norm is False, converts _norm.csv files to raw .csv if available.
    """
    result = []
    for f in eeg_files:
        if show_norm:
            if not f.lower().endswith('_norm.csv'):
                cand = re.sub(r'\.csv$', '_norm.csv', f, flags=re.IGNORECASE)
                result.append(cand if os.path.isfile(cand) else f)
            else:
                result.append(f)
        else:
            if f.lower().endswith('_norm.csv'):
                cand = re.sub(r'_norm\.csv$', '.csv', f, flags=re.IGNORECASE)
                result.append(cand if os.path.isfile(cand) else f)
            else:
                result.append(f)
    return result

def _collect_task_plot_payloads(base_dir, show_norm=True):
    """
    Collect and prepare plotting data payloads across all ordered tasks.
    """
    results_session = _resolve_results_root_dir(base_dir)
    if not results_session or not os.path.isdir(results_session):
        return None, []

    # Resolve corresponding records directories
    norm_base = os.path.normpath(base_dir)
    drive, tail = os.path.splitdrive(norm_base)
    parts = [p for p in tail.split(os.sep) if p]
    low_parts = [p.lower() for p in parts]
    records_dir = base_dir
    if 'results' in low_parts:
        r_idx = low_parts.index('results')
        s_name = parts[r_idx + 1] if r_idx + 1 < len(parts) else os.path.basename(results_session)
        candidate = _find_subject_records_dir(s_name, Path(results_session))
        records_dir = str(candidate) if candidate else None
        if not records_dir:
            m = re.search(r'Sub(\d+)', s_name, re.I)
            if m:
                s_id = m.group(1)
                rec_parent = os.path.join(os.getcwd(), 'RECORDS')
                if os.path.isdir(rec_parent):
                    for entry in os.listdir(rec_parent):
                        if re.search(rf'^Sub{s_id}(__|$)', entry, re.I):
                            records_dir = os.path.join(rec_parent, entry)
                            break

    from modules.processing.data_loader import DataManager
    folders, _ = DataManager.get_subject_recording_folders(records_dir) if records_dir else ([base_dir], {})

    records_markers = []
    for r_idx, fld in enumerate(folders):
        m_files = glob.glob(os.path.join(fld, '*_intervalMarker.csv'))
        if not m_files:
            m_files = glob.glob(os.path.join(fld, '**', '*_intervalMarker.csv'), recursive=True)
        if not m_files:
            continue
        try:
            df_cur = pd.read_csv(m_files[0])
            s_ts = float(df_cur.iloc[0]['timestamp']) if not df_cur.empty and 'timestamp' in df_cur.columns else None
            cur_valid = []
            for _, row in df_cur.iterrows():
                ok, _ = DataManager.is_marker_valid(row.to_dict(), session_start_ts=s_ts, record_dir=fld)
                if ok:
                    cur_valid.append(row.to_dict())
            records_markers.append((r_idx, fld, cur_valid))
        except Exception as e:
            warning(f"could not read the metric CSV for the start timestamp: {e}")

    n_calib = 0
    n_vise = 0
    if records_markers:
        bl_tuple, sel_tasks = DataManager.filter_and_select_subject_markers(records_markers)
        n_calib = sum(1 for _, t in sel_tasks if 'calibration' in str(t.get('type', '')).lower())
        n_vise = sum(1 for _, t in sel_tasks if 'vise' in str(t.get('type', '')).lower())

    parent = 'FULL_RECORD'
    pattern = os.path.join(results_session, parent, '**', '*_norm.csv')
    norm_files = [p for p in glob.glob(pattern, recursive=True) if not p.lower().endswith('_norm_global.csv') and _curve_metric_from_filename(p) is not None]
    if not norm_files:
        pattern_multi = os.path.join(results_session, 'FULL_RECORD_*', '**', '*_norm.csv')
        norm_files = [p for p in glob.glob(pattern_multi, recursive=True) if not p.lower().endswith('_norm_global.csv') and _curve_metric_from_filename(p) is not None]

    if not norm_files:
        pattern_raw = os.path.join(results_session, parent, '**', '*.csv')
        raw_candidates = [
            p for p in glob.glob(pattern_raw, recursive=True)
            if not any(p.lower().endswith(s) for s in ['_norm.csv', '_norm_global.csv', '_stats.csv', '_intervalmarker.csv', '_results.csv', '_result.csv', '_info.csv', '_settings.csv'])
        ]
        norm_files = [p for p in raw_candidates if _curve_metric_from_filename(p) is not None]
        if not norm_files:
            pattern_raw_multi = os.path.join(results_session, 'FULL_RECORD_*', '**', '*.csv')
            raw_candidates_multi = [
                p for p in glob.glob(pattern_raw_multi, recursive=True)
                if not any(p.lower().endswith(s) for s in ['_norm.csv', '_norm_global.csv', '_stats.csv', '_intervalmarker.csv', '_results.csv', '_result.csv', '_info.csv', '_settings.csv'])
            ]
            norm_files = [p for p in raw_candidates_multi if _curve_metric_from_filename(p) is not None]

    task_payloads = []
    tasks_ordered = ALL_TASKS_ORDERED

    for task in tasks_ordered:
        if not norm_files:
            continue
        initial_files = _get_active_files_for_scale(norm_files, show_norm=show_norm)
        network_paths = {'stew': 'preprocessed', 'msd': 'preprocessed'}
        for ds in ('sam40',):
            task_inf_dir = os.path.join(results_session, 'TASK_RECORD', 'INFERENCE')
            found_task_inf = None
            if os.path.isdir(task_inf_dir):
                t_token = task.replace('_', '').lower()
                for fp in glob.glob(os.path.join(task_inf_dir, f"*{ds}*.csv")):
                    fp_tok = os.path.basename(fp).replace('_', '').lower()
                    if t_token in fp_tok or (task == 'baseline' and 'baseline' in fp_tok):
                        found_task_inf = fp
                        break
            if found_task_inf:
                network_paths[ds] = found_task_inf
            else:
                candidates = []
                for s_dir in glob.glob(os.path.join(results_session, 'FULL_RECORD*', 'INFERENCE')):
                    for fp in glob.glob(os.path.join(s_dir, f"*{ds}*.csv")):
                        candidates.append(fp)
                if candidates:
                    network_paths[ds] = max(candidates, key=os.path.getmtime)

        task_payloads.append((task, initial_files, network_paths or None))

    has_nextmind = any(t == 'nextmind' for t, _, _ in task_payloads)
    if has_nextmind:
        nm_entry = next((item for item in task_payloads if item[0] == 'nextmind'), None)
        if nm_entry:
            if n_calib > 1:
                for i in range(1, n_calib + 1):
                    cal_net = {}
                    for ds in ('sam40', 'stew', 'msd'):
                        task_inf_dir = os.path.join(results_session, 'TASK_RECORD', 'INFERENCE')
                        cand = os.path.join(task_inf_dir, f"inference_results_{ds}_TSception_NextmindCalibration{i}.csv")
                        if os.path.isfile(cand):
                            cal_net[ds] = cand
                        elif nm_entry[2] and ds in nm_entry[2]:
                            cal_net[ds] = nm_entry[2][ds]
                    task_payloads.append((f'nextmind_calibration_{i}', nm_entry[1], cal_net or None))
            elif n_calib == 1:
                task_payloads.append(('nextmind_calibration_1', nm_entry[1], nm_entry[2]))
            else:
                task_payloads.append(('nextmind_calibration', nm_entry[1], nm_entry[2]))

            if n_vise > 1:
                for i in range(1, n_vise + 1):
                    vise_net = {}
                    for ds in ('sam40', 'stew', 'msd'):
                        task_inf_dir = os.path.join(results_session, 'TASK_RECORD', 'INFERENCE')
                        cand = os.path.join(task_inf_dir, f"inference_results_{ds}_TSception_ViseChallenge{i}.csv")
                        if os.path.isfile(cand):
                            vise_net[ds] = cand
                        elif nm_entry[2] and ds in nm_entry[2]:
                            vise_net[ds] = nm_entry[2][ds]
                    task_payloads.append((f'vise_challenge_{i}', nm_entry[1], vise_net or None))
            elif n_vise == 1:
                task_payloads.append(('vise_challenge_1', nm_entry[1], nm_entry[2]))
            else:
                task_payloads.append(('vise_challenge', nm_entry[1], nm_entry[2]))

    return results_session, task_payloads


class InteractiveCurveComparisonApp:
    """
    Interactive Tkinter application for multi-modal EEG, Emotiv, and TSception curve inspection.
    """
    def __init__(self, base_dir, plotter, task_payloads, show_norm=True):
        """
        Args:
            base_dir: session folder.
            plotter: the ``ComparisonPlotter`` that draws the curves.
            task_payloads: list of ``(task, eeg_files, network_paths)``.
            show_norm: start with the normalized curves selected.
        """
        self.base_dir = base_dir
        self.plotter = plotter
        self.task_payloads = task_payloads
        self.default_show_norm = show_norm
        self.show_norm_vars = {}
        
        order_pref = ['stroop', 'sart', 'arithmetic', 'baseline', 'nextmind', 'nextmind_calibration', 'vise_challenge']
        def _sort_key(t):
            t_low = t.lower()
            for i, p in enumerate(order_pref):
                if p in t_low: return i
            return 999
        self.tasks_ordered = sorted([p[0] for p in task_payloads], key=_sort_key)
        
        self.root = tk.Tk()
        self.root.title("Interactive Comparison Curves Viewer")
        
        try:
            self.root.state('zoomed')
        except Exception:
            try:
                self.root.attributes('-zoomed', True)
            except Exception as e:
                debug(f"window maximization not supported by the window manager: {e}")
        try:
            self.root.attributes('-topmost', True)
            self.root.attributes('-topmost', False)
            self.root.lift()
            self.root.focus_force()
        except Exception as e:
            debug(f"could not bring the window to the front: {e}")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

            
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True)
        
        self.vars_map = {}
        self.canvas_map = {}
        self.fig_map = {}
        self.ax_map = {}
        self.cursors_map = {}
        self.metrics_label_map = {}
        self.trend_vars = {}
        self.show_original_bg_vars = {}
        self.ssa_components_vars = {}
        self.ssa_labels = {}
        self.ssa_sliders = {}
        self.cb_bg_widgets = {}
        self.show_norm_var = tk.BooleanVar(value=show_norm)
        self.show_stats_var = tk.BooleanVar(value=False)
        self.show_baseline_var = tk.BooleanVar(value=False)
        self.split_nextmind_var = tk.BooleanVar(value=not getattr(cst, 'PLOT_NEXTMIND_AS_SINGLE_PLOT', True))
        self.show_baseline_vars = {}
        self.trend_pm_vars = {}
        self.prob_class_1_vars = {}
        
        self._ignore_updates = False
        self._pending_after = {}
        
        self._build_discovery_map()
        
        self.task_tabs = {}
        for task in self.tasks_ordered:
            self._create_task_tab(task)
            
        self._create_settings_tab()
        self._update_notebook_tabs()
        self.notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

    def _build_discovery_map(self):
        """Scan the files of every task and record which bands, ratios, PM fields and network series exist."""
        self.discovery = {}
        task_map = {task: (eeg_files, network_paths) for task, eeg_files, network_paths in self.task_payloads}
        for task in self.tasks_ordered:
            eeg_files, network_paths = task_map.get(task, ([], None))
            task_info = {'bands': {}, 'ratios': {}, 'pm_fields': {}, 'network': {}}
            
            # Inspect both norm and raw counterparts so all series are discoverable
            inspect_files = list(eeg_files)
            for fpath in eeg_files:
                raw_cand = re.sub(r'_norm\.csv$', '.csv', fpath, flags=re.IGNORECASE)
                if raw_cand != fpath and os.path.isfile(raw_cand) and raw_cand not in inspect_files:
                    inspect_files.append(raw_cand)
                norm_cand = re.sub(r'\.csv$', '_norm.csv', fpath, flags=re.IGNORECASE)
                if norm_cand != fpath and os.path.isfile(norm_cand) and norm_cand not in inspect_files:
                    inspect_files.append(norm_cand)

            for fpath in inspect_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                try:
                    df_head = pd.read_csv(fpath, nrows=1)
                    for col in df_head.columns:
                        col_str = str(col).lower()
                        if col_str.startswith('band.'):
                            task_info['bands'][col] = mk
                        elif col_str.startswith('ratio.'):
                            task_info['ratios'][col] = mk
                        elif col_str.startswith('pm.') and (col_str.endswith('.scaled') or col_str.endswith('.smoothed') or col_str.endswith('.raw')):
                            task_info['pm_fields'][col] = mk
                        elif col_str.startswith('tsc.') and (col_str.endswith('.scaled') or col_str.endswith('.smoothed') or col_str.endswith('.raw')):
                            task_info['network'][col] = mk
                except Exception as e:
                    warning(f"could not read the CSV header for the metric map: {e}")
            
            if network_paths:
                if network_paths.get('sam40'): task_info['network']['sam40'] = 'bar'
                if not any(k in task_info['network'] for k in ('tsc.stew.scaled', 'tsc.stew.smoothed', 'tsc.stew.raw')) and network_paths.get('stew'):
                    task_info['network']['stew'] = 'tli'
                if not any(k in task_info['network'] for k in ('tsc.msd.scaled', 'tsc.msd.smoothed', 'tsc.msd.raw')) and network_paths.get('msd'):
                    task_info['network']['msd'] = 'bar'
            
            self.discovery[task] = task_info

    def _create_task_tab(self, task):
        """Build the tab of a task: series checkboxes on the left, plot and comparison metrics on the right."""
        task_tab = tk.Frame(self.notebook)
        self.notebook.add(task_tab, text=task.upper())
        self.task_tabs[task] = task_tab
        
        pw = ttk.PanedWindow(task_tab, orient='horizontal')
        pw.pack(fill='both', expand=True, padx=5, pady=5)
        
        # --- LEFT PANEL: scrollable wrapper ---
        left_outer = tk.Frame(pw, width=220)   # larghezza minima aumentata
        left_outer.pack_propagate(False)

        left_canvas = tk.Canvas(left_outer, width=210, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_outer, orient='vertical', command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        left_scrollbar.pack(side='right', fill='y')
        left_canvas.pack(side='left', fill='both', expand=True)

        # Inner frame containing checkboxes
        left_panel = tk.Frame(left_canvas)
        left_canvas_window = left_canvas.create_window((0, 0), window=left_panel, anchor='nw')

        def _on_left_frame_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox('all'))

        def _on_canvas_configure(event):
            left_canvas.itemconfig(left_canvas_window, width=event.width)

        left_panel.bind('<Configure>', _on_left_frame_configure)
        left_canvas.bind('<Configure>', _on_canvas_configure)

        # Mouse wheel scrolling
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

        left_canvas.bind('<MouseWheel>', _on_mousewheel)
        left_panel.bind('<MouseWheel>', _on_mousewheel)

        def _bind_mousewheel_recursive(widget):
            widget.bind('<MouseWheel>', _on_mousewheel)
            for child in widget.winfo_children():
                _bind_mousewheel_recursive(child)

        left_panel.bind('<Map>', lambda e: _bind_mousewheel_recursive(left_panel))
        # ---------------------------------------

        right_panel = tk.Frame(pw)

        pw.add(left_outer, weight=1)   # era: pw.add(left_panel, weight=1)
        pw.add(right_panel, weight=4)
        
        discovery = self.discovery[task]
        
        lf_bands = tk.LabelFrame(left_panel, text="BANDS", padx=5, pady=5)
        lf_bands.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_bands, discovery['bands'], 'band', ['theta', 'alpha', 'betal', 'betah'])
        
        lf_ratios = tk.LabelFrame(left_panel, text="RATIOS", padx=5, pady=5)
        lf_ratios.pack(fill='x', pady=2)
        self._populate_hierarchical(task, lf_ratios, discovery['ratios'], 'ratio', ['tli', 'bar', 'ei'])
        
        lf_pm = tk.LabelFrame(left_panel, text="EMOTIV PM", padx=5, pady=5)
        lf_pm.pack(fill='x', pady=2)
        for col, mk in sorted(discovery['pm_fields'].items()):
            label = col
            self._add_checkbox(task, lf_pm, label, col, 'pm_fields', mk, indent=False)
            
        lf_inf = tk.LabelFrame(left_panel, text="INFERENCE", padx=5, pady=5)
        lf_inf.pack(fill='x', pady=2)
        for net_key, mk in sorted(discovery['network'].items()):
            if net_key.startswith('tsc.'):
                parts = net_key.split('.')
                ds_name = parts[1].upper()
                kind = parts[2].capitalize()
                metric_desc = "(Load)" if parts[1] == 'stew' else "(Stress)"
                label = f"{ds_name} {kind} {metric_desc}"
            else:
                label = "SAM40 (Stress)" if net_key == 'sam40' else "MSD (Stress)" if net_key == 'msd' else "STEW (Load)" if net_key == 'stew' else net_key.upper()
            self._add_checkbox(task, lf_inf, label, net_key, 'network', mk, indent=False)
            
        lf_eq = tk.LabelFrame(left_panel, text="EEG QUALITY", padx=5, pady=5)
        lf_eq.pack(fill='x', pady=2)
        parent_eq_var = self._add_checkbox(task, lf_eq, 'EQ.OVERALL', 'EQ.OVERALL', 'eeg_quality', None, indent=False)
        child_eq_vars = []
        child_eq_frame = tk.Frame(lf_eq)
        child_eq_frame.pack(fill='x', padx=(20, 0))
        for col in ('EQ.T7', 'EQ.T8'):
            short_text = col.split('.')[-1]
            c_var = self._add_checkbox(task, child_eq_frame, short_text, col, 'eeg_quality', None, indent=False, side='left')
            child_eq_vars.append(c_var)
            
        def make_eq_toggle(pv, cvs):
            def _toggle(*args):
                if not pv.get():
                    for cv in cvs: cv.set(False)
            return _toggle
        parent_eq_var.trace_add('write', make_eq_toggle(parent_eq_var, child_eq_vars))
            
        # Control frame for trend method dropdown
        ctrl_frame = tk.Frame(right_panel)
        ctrl_frame.pack(fill='x', pady=(0, 5))
        
        tk.Label(ctrl_frame, text="Trend Method:", font=("Arial", 10, "bold")).pack(side='left', padx=(5, 5))
        
        trend_methods = ["Originale", "Regressione", "Singular Spectrum Analysis (SSA)"]
        trend_var = tk.StringVar(value="Originale")
        self.trend_vars[task] = trend_var
        
        combo = ttk.Combobox(ctrl_frame, textvariable=trend_var, values=trend_methods, state="readonly", width=35)
        combo.pack(side='left', padx=5)
        combo.bind("<<ComboboxSelected>>", lambda event, t=task: self._on_trend_method_changed(t))

        show_norm_var = tk.BooleanVar(value=self.default_show_norm)
        self.show_norm_vars[task] = show_norm_var
        cb_norm = tk.Checkbutton(ctrl_frame, text="Mostra NORM", variable=show_norm_var, font=("Arial", 9, "bold"),
                                 command=lambda t=task: self._on_show_norm_changed(t))
        cb_norm.pack(side='left', padx=(10, 5))

        show_bg_var = tk.BooleanVar(value=False)
        self.show_original_bg_vars[task] = show_bg_var
        cb_bg = tk.Checkbutton(ctrl_frame, text="Mostra originale in background", variable=show_bg_var, font=("Arial", 9),
                               command=lambda t=task: self._on_show_original_bg_changed(t))
        cb_bg.pack(side='left', padx=(10, 5))
        self.cb_bg_widgets[task] = cb_bg

        show_bl_var = tk.BooleanVar(value=True)
        self.show_baseline_vars[task] = show_bl_var
        tk.Checkbutton(ctrl_frame, text="Mostra baseline", variable=show_bl_var, font=("Arial", 9),
                       command=lambda t=task: self._on_show_baseline_changed(t)).pack(side='left', padx=(10, 5))

        trend_pm_var = tk.BooleanVar(value=False)
        self.trend_pm_vars[task] = trend_pm_var
        tk.Checkbutton(ctrl_frame, text="Trend per PM", variable=trend_pm_var, font=("Arial", 9),
                       command=lambda t=task: self._on_trend_pm_changed(t)).pack(side='left', padx=(10, 5))

        prob_class_1_var = tk.BooleanVar(value=False)
        self.prob_class_1_vars[task] = prob_class_1_var
        tk.Checkbutton(ctrl_frame, text="Predizioni come PROB_CLASS_1", variable=prob_class_1_var, font=("Arial", 9),
                       command=lambda t=task: self._on_prob_class_1_changed(t)).pack(side='left', padx=(10, 5))

        if 'nextmind' in task.lower() or 'vise' in task.lower() or 'calib' in task.lower():
            tk.Checkbutton(ctrl_frame, text="Separa Calibrazione / Vise", variable=self.split_nextmind_var, font=("Arial", 9),
                           command=self._on_split_nextmind_changed).pack(side='left', padx=(10, 5))

        # SSA N_COMPONENTS slider (hidden by default)
        ssa_var = tk.IntVar(value=2)
        self.ssa_components_vars[task] = ssa_var
        
        ssa_label = tk.Label(ctrl_frame, text="SSA Components: 2", font=("Arial", 9))
        ssa_slider = tk.Scale(ctrl_frame, from_=1, to=10, resolution=1, orient='horizontal', variable=ssa_var, length=120, showvalue=False, command=lambda val, t=task: self._on_ssa_components_changed(t))
        
        self.ssa_labels[task] = ssa_label
        self.ssa_sliders[task] = ssa_slider
        
        
        fig = Figure(figsize=(10, 5))
        fig.subplots_adjust(left=0.08, right=0.88, bottom=0.15, top=0.9)
        ax = fig.add_subplot(1, 1, 1)
        canvas = FigureCanvasTkAgg(fig, master=right_panel)
        toolbar = NavigationToolbar2Tk(canvas, right_panel)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        lbl_frame = tk.Frame(right_panel)
        lbl_frame.pack(fill='x', pady=5)
        lbl_metrics = tk.Text(lbl_frame, font=("Consolas", 9), height=6, wrap="word", bg="#f8f8f8")
        scrollbar = tk.Scrollbar(lbl_frame, command=lbl_metrics.yview)
        lbl_metrics.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        lbl_metrics.pack(side="left", fill="both", expand=True)
        lbl_metrics.insert("1.0", "Select series to view info and compute metrics.\n")
        lbl_metrics.config(state="disabled")
        
        self.fig_map[task] = fig
        self.ax_map[task] = ax
        self.canvas_map[task] = canvas
        self.metrics_label_map[task] = lbl_metrics
        
        self._set_empty_ax(task)

    def _populate_hierarchical(self, task, parent, item_dict, cat_prefix, order_keys):
        """Add the checkboxes of a category grouped by metric name, with one toggle per group."""
        groups = {}
        for col, mk in item_dict.items():
            parts = str(col).split('.')
            if len(parts) >= 3:
                name = parts[1].lower()
                ch = parts[2].lower()
                if name not in groups: groups[name] = {}
                groups[name][ch] = (col, mk)
            elif len(parts) == 2:
                name = parts[1].lower()
                if name not in groups: groups[name] = {}
                groups[name]['avg'] = (col, mk)
        
        sorted_names = sorted(groups.keys(), key=lambda x: order_keys.index(x) if x in order_keys else 999)
        
        for name in sorted_names:
            grp = groups[name]
            if 'avg' in grp:
                col, mk = grp['avg']
                parent_var = self._add_checkbox(task, parent, col, col, cat_prefix, mk, indent=False)
                
                other_channels = [ch for ch in sorted(grp.keys()) if ch != 'avg']
                child_vars = []
                if other_channels:
                    child_frame = tk.Frame(parent)
                    child_frame.pack(fill='x', padx=(20, 0))
                    for ch in other_channels:
                        c_col, c_mk = grp[ch]
                        short_text = c_col.split('.')[-1].upper()
                        c_var = self._add_checkbox(task, child_frame, short_text, c_col, cat_prefix, c_mk, indent=False, side='left')
                        child_vars.append(c_var)
                
                def make_toggle(pv, cvs):
                    def _toggle(*args):
                        if not pv.get():
                            for cv in cvs: cv.set(False)
                    return _toggle
                parent_var.trace_add('write', make_toggle(parent_var, child_vars))
            else:
                for ch in sorted(grp.keys()):
                    c_col, c_mk = grp[ch]
                    self._add_checkbox(task, parent, c_col, c_col, cat_prefix, c_mk, indent=False)

    def _filter_by_task_bounds(self, df, time_col, task_bounds):
        """Keep the rows of ``df`` whose time falls inside the task bounds."""
        if df is None or df.empty or not task_bounds or time_col not in df.columns:
            return df

        ts_abs = pd.to_numeric(df[time_col], errors='coerce')
        if hasattr(self.plotter, '_bounds_mask'):
            mask = self.plotter._bounds_mask(ts_abs, task_bounds)
        else:
            bounds = task_bounds or []
            if bounds:
                t_start = min(s for s, _ in bounds)
                t_end = max(e for _, e in bounds)
                mask = (ts_abs >= t_start) & (ts_abs <= t_end)
            else:
                mask = pd.Series(True, index=df.index)
        return df[mask].copy()

    def _get_task_x_limits(self, task):
        """Start and end of the task on the relative time axis (marker bounds, else the data)."""
        t0, t1 = 0, 100
        task_bounds = None
        if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds'):
            task_bounds = self.plotter._get_task_marker_bounds(task)
        if task_bounds:
            t_start = min(s for s, _ in task_bounds)
            t_end = max(e for _, e in task_bounds)
            if t_end > t_start:
                return 0, (t_end - t_start)

        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        if task_data_info:
            _, eeg_files, _ = task_data_info
            if eeg_files:
                for fpath in eeg_files:
                    try:
                        df = pd.read_csv(fpath)
                        df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                        if df.empty or 'start_timestamp' not in df.columns:
                            continue
                        if 'start_timestamp_rel' in df.columns:
                            mn = df['start_timestamp_rel'].min()
                            mx = df['start_timestamp_rel'].max()
                            if pd.notna(mn) and pd.notna(mx) and mx > mn:
                                return mn, mx
                        elif 'start_timestamp' in df.columns:
                            t_min = df['start_timestamp'].min()
                            t_max = df['start_timestamp'].max()
                            if pd.notna(t_min) and pd.notna(t_max) and t_max > t_min:
                                return 0, (t_max - t_min)
                    except Exception as e:
                        warning(f"could not read the CSV for the time-axis limits: {e}")
        return t0, t1

    def _apply_common_x_skeleton(self, task, ax):
        """Set the X limits, ticks and MM:SS format shared by every plot of the task."""
        
        t0, t1 = self._get_task_x_limits(task)
        duration = t1 - t0
        if duration <= 0: duration = 100
        pad = duration * 0.05
        
        ax.set_xlim(t0 - pad, t1 + pad)
        ax.xaxis.set_major_locator(ticker.LinearLocator(numticks=5))
        
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(time_formatter))
        ax.set_xlabel("Time (MM:SS)")
        ax.set_title(f"{task.upper()}")
        ax.grid(True, alpha=0.2, axis='x')

    def _apply_common_y_skeleton(self, ax, show_norm=True):
        """Set the [0, 1] Y axis used for the normalized curves."""
        if show_norm:
            ax.set_ylim(-0.1, 1.1)
            ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_ylabel("")

    def _set_empty_ax(self, task):
        """Clear the plot of a task, keeping the common axis layout."""
        ax = self.ax_map[task]
        ax.clear()
        for twin in self.fig_map[task].axes:
            if twin is not ax:
                twin.remove()
                
        self._apply_common_x_skeleton(task, ax)
        show_norm = self.show_norm_vars[task].get() if hasattr(self, 'show_norm_vars') and task in self.show_norm_vars else True
        self._apply_common_y_skeleton(ax, show_norm=show_norm)
        
        t0, t1 = self._get_task_x_limits(task)
        mid_x = (t0 + t1) / 2
        ax.text(mid_x, 0.5, "Nessuna curva selezionata", 
                ha='center', va='center', color='gray', fontsize=12, alpha=0.7)

    def _add_checkbox(self, task, parent, text, value_id, category, mk, indent=False, side='top'):
        """Add a series checkbox and register its variable; toggling it redraws the plot."""
        var = tk.BooleanVar(value=False)
        padx = (20, 0) if indent else (0, 0)
        cb = tk.Checkbutton(parent, text=text, variable=var, anchor='w')
        cb.pack(side=side, fill='x', padx=padx)

        self.vars_map[(task, category, value_id)] = (var, mk)

        def _trace(*args):
            if self._ignore_updates:
                return
            self._ignore_updates = True
            new_val = var.get()

            # Propagate selection to all other tasks
            for (ot, ocat, ovid), (ovar, _) in self.vars_map.items():
                if ot != task and ocat == category and ovid == value_id:
                    ovar.set(new_val)

            self._ignore_updates = False

            for t in self.tasks_ordered:
                self._schedule_update(t)

        var.trace_add('write', _trace)
        return var

    def _schedule_update(self, task):
        """Redraw the task plot after 200 ms, collapsing rapid successive changes."""
        if self._ignore_updates:
            return
        if self._pending_after.get(task):
            self.root.after_cancel(self._pending_after[task])
        self._pending_after[task] = self.root.after(200, lambda t=task: self._update_plot(t))

    def _on_trend_method_changed(self, task):
        """Propagate the trend method to every tab and show the SSA controls when needed."""
        new_val = self.trend_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_vars:
                self.trend_vars[t].set(new_val)
            if t in self.ssa_sliders and t in self.ssa_labels:
                if new_val == "Singular Spectrum Analysis (SSA)":
                    self.ssa_labels[t].pack(side='left', padx=(10, 0), before=self.cb_bg_widgets[t])
                    self.ssa_sliders[t].pack(side='left', padx=(5, 5), before=self.cb_bg_widgets[t])
                else:
                    self.ssa_labels[t].pack_forget()
                    self.ssa_sliders[t].pack_forget()
        self._schedule_update(task)

    def _on_ssa_components_changed(self, task, val=None):
        """Propagate the number of SSA components to every tab and redraw."""
        if self._ignore_updates:
            return
        new_val = self.ssa_components_vars[task].get()
        self._ignore_updates = True
        for t in self.tasks_ordered:
            if t in self.ssa_components_vars:
                self.ssa_components_vars[t].set(new_val)
            if t in self.ssa_labels:
                self.ssa_labels[t].config(text=f"SSA Components: {new_val}")
        self._ignore_updates = False
        self._schedule_update(task)

    def _on_show_original_bg_changed(self, task):
        """Propagate the 'show original curve' option to every tab and redraw."""
        new_val = self.show_original_bg_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_original_bg_vars:
                self.show_original_bg_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_show_baseline_changed(self, task):
        """Propagate the 'show baseline' option to every tab and redraw."""
        new_val = self.show_baseline_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.show_baseline_vars:
                self.show_baseline_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_trend_pm_changed(self, task):
        """Propagate the 'trend on PM' option to every tab and redraw."""
        new_val = self.trend_pm_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.trend_pm_vars:
                self.trend_pm_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_prob_class_1_changed(self, task):
        """Propagate the 'network probability' option to every tab and redraw."""
        new_val = self.prob_class_1_vars[task].get()
        for t in self.tasks_ordered:
            if t in self.prob_class_1_vars:
                self.prob_class_1_vars[t].set(new_val)
        self._schedule_update(task)

    def _on_show_norm_changed(self, task):
        """Propagate the normalized/raw choice to every tab and redraw."""
        new_val = self.show_norm_vars[task].get()
        if hasattr(self, 'show_norm_var'):
            self.show_norm_var.set(new_val)
        for t in self.tasks_ordered:
            if t in self.show_norm_vars:
                self.show_norm_vars[t].set(new_val)
            self._schedule_update(t)

    def _on_global_show_norm_changed(self):
        """Apply the normalized/raw choice of the settings tab to every tab."""
        new_val = self.show_norm_var.get()
        for t in self.tasks_ordered:
            if t in self.show_norm_vars:
                self.show_norm_vars[t].set(new_val)
            self._schedule_update(t)

    def _set_metrics_text(self, task, text):
        """Replace the text of the read-only comparison metrics box of a task."""
        widget = self.metrics_label_map[task]
        widget.config(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.config(state="disabled")

    def _on_tab_changed(self, event):
        """Redraw the plot of the tab that has just been selected."""
        try:
            selected_tab = self.notebook.select()
            if not selected_tab:
                return
            for task, tab_frame in self.task_tabs.items():
                if str(tab_frame) == selected_tab:
                    self._schedule_update(task)
                    break
        except Exception as e:
            print(f"[UI] Error in _on_tab_changed: {e}")

    def _update_plot(self, task):
        """Collect the checked series of a task and redraw its comparison plot and metrics."""
        selection = {
            'tli': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'bar': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'ei': {'network': [], 'bands': [], 'ratios': [], 'pm_fields': []},
            'eeg_quality': [],
        }
        
        any_selected = False
        for (t, cat, val_id), (var, mk) in self.vars_map.items():
            if t == task and var.get():
                any_selected = True
                if cat == 'band': selection[mk]['bands'].append(val_id)
                elif cat == 'ratio': selection[mk]['ratios'].append(val_id)
                elif cat == 'pm_fields': selection[mk]['pm_fields'].append(val_id)
                elif cat == 'network': selection[mk]['network'].append(val_id)
                elif cat == 'eeg_quality': selection['eeg_quality'].append(val_id)
        
        ax = self.ax_map[task]
        fig = self.fig_map[task]
        canvas = self.canvas_map[task]
        
        # Remove stale cursor to avoid detached hover tooltips
        if task in self.cursors_map and self.cursors_map[task] is not None:
            try:
                self.cursors_map[task].remove()
            except Exception as e:
                debug(f"could not remove the cursor of the previous plot: {e}")
            self.cursors_map[task] = None
            
        ax.clear()
        for twin in fig.axes:
            if twin is not ax:
                twin.remove()
                
        if not any_selected:
            self._set_empty_ax(task)
            canvas.draw()
            self._set_metrics_text(task, "Select two series to compute metrics.")
            return

        task_data_info = next((p for p in self.task_payloads if p[0] == task), None)
        active_files = []
        if task_data_info:
            _, eeg_files, network_paths = task_data_info
            show_norm_val = self.show_norm_vars[task].get() if task in self.show_norm_vars else True
            active_files = _get_active_files_for_scale(eeg_files, show_norm=show_norm_val)
            try:
                trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
                show_bg = self.show_original_bg_vars[task].get() if task in self.show_original_bg_vars else False
                ssa_comps = self.ssa_components_vars[task].get() if task in self.ssa_components_vars else 2
                show_bl = self.show_baseline_vars[task].get() if task in self.show_baseline_vars else True
                trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                self.cursors_map[task] = self.plotter.plot_curve_comparison(
                    eeg_norm_global_files=active_files,
                    network_path=network_paths,
                    selected_series=selection,
                    embedded_ax=ax,
                    embedded_fig=fig,
                    trend_method=trend_meth,
                    show_original_bg=show_bg,
                    ssa_components=ssa_comps,
                    show_baseline=show_bl,
                    trend_pm=trend_pm_val,
                    prob_class_1=prob_class_1_val,
                    task_name=task,
                    show_norm=show_norm_val
                )
            except Exception as e:
                print(f"[UI] Error in plot: {e}")
                
        canvas.draw()
        self._update_metrics(task, selection, (task_data_info[0], active_files, task_data_info[2]) if task_data_info else None)

    def _update_metrics(self, task, selection, task_data_info):
        """Compute and show the agreement metrics between the selected series of a task.

        The selected EEG, PM and network series are aligned on time and
        compared pairwise (Spearman, distances), with the same trend and
        normalization settings as the plot.
        """
        if not task_data_info: return
        _, eeg_files, network_paths = task_data_info
        show_norm_val = self.show_norm_vars[task].get() if task in self.show_norm_vars else True
        eeg_files = _get_active_files_for_scale(eeg_files, show_norm=show_norm_val)
        
        trend_meth = self.trend_vars[task].get() if task in self.trend_vars else "Originale"
        trend_pm_val = self.trend_pm_vars[task].get() if task in self.trend_pm_vars else False
        task_bounds = self.plotter._get_task_marker_bounds(task)
        
        # Calculate t_global_start
        t_global_start = None
        for fpath in eeg_files:
            try:
                df = pd.read_csv(fpath)
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                if not df.empty and 'start_timestamp' in df.columns and 'start_timestamp_rel' in df.columns:
                    t_global_start = (df['start_timestamp'] - df['start_timestamp_rel']).iloc[0]
                    break
            except Exception as e:
                warning(f"could not read the metric CSV: {e}")

        series_data = []
        # Map metric -> DataFrame of its file, built inside the loop and used
        # later by the network predictions block, which takes the tsc.*
        # columns from the metric files.
        eeg_frames = {}
        try:
            for fpath in eeg_files:
                mk = _curve_metric_from_filename(fpath)
                if not mk: continue
                df = pd.read_csv(fpath)
                df = self._filter_by_task_bounds(df, 'start_timestamp', task_bounds)
                if df.empty or 'start_timestamp' not in df.columns: continue

                eeg_frames.setdefault(mk, []).append(df)

                sel = selection.get(mk, {})
                for col in sel.get('ratios', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('bands', []):
                    if col in df.columns:
                        cols = [col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        if not sub_df.empty and trend_meth != "Originale":
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"EEG {col}", 'data': sub_df})
                for col in sel.get('pm_fields', []):
                    actual_col = col
                    if actual_col not in df.columns:
                        if not show_norm_val and (col.endswith('.scaled') or col.endswith('.smoothed')):
                            alt = col.rsplit('.', 1)[0] + '.raw'
                            if alt in df.columns: actual_col = alt
                        elif show_norm_val and col.endswith('.raw'):
                            alt = col.rsplit('.', 1)[0] + '.scaled'
                            if alt in df.columns: actual_col = alt
                    if actual_col in df.columns:
                        cols = [actual_col, 'start_timestamp']
                        if 'start_timestamp_rel' in df.columns:
                            cols.append('start_timestamp_rel')
                        sub_df = df[cols].dropna()
                        is_scaled = actual_col.endswith('.scaled')
                        if not sub_df.empty and trend_meth != "Originale" and (trend_pm_val or not is_scaled):
                            x_vals = pd.to_numeric(sub_df['start_timestamp']).to_numpy()
                            y_vals = pd.to_numeric(sub_df[actual_col]).to_numpy()
                            y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                            new_cols = {actual_col: y_trend, 'start_timestamp': sub_df['start_timestamp']}
                            if 'start_timestamp_rel' in sub_df.columns:
                                new_cols['start_timestamp_rel'] = sub_df['start_timestamp_rel']
                            sub_df = pd.DataFrame(new_cols)
                        series_data.append({'name': f"PM {actual_col}", 'data': sub_df})

            # EEG Quality
            selected_eq = selection.get('eeg_quality', [])
            if selected_eq:
                records_dir = self.base_dir
                raw_file = self.plotter._find_raw_eeg_file(records_dir) if hasattr(self, 'plotter') and hasattr(self.plotter, '_find_raw_eeg_file') else None
                if raw_file:
                    df_raw = self.plotter._load_raw_eeg_df(raw_file) if hasattr(self, 'plotter') and hasattr(self.plotter, '_load_raw_eeg_df') else None
                    if df_raw is not None and not df_raw.empty and 'Timestamp' in df_raw.columns:
                        task_bounds = self.plotter._get_task_marker_bounds(task) if hasattr(self, 'plotter') and hasattr(self.plotter, '_get_task_marker_bounds') else None
                        if task_bounds:
                            df_task_raw = self._filter_by_task_bounds(df_raw, 'Timestamp', task_bounds)
                        else:
                            df_task_raw = df_raw

                        if not df_task_raw.empty:
                            for col in selected_eq:
                                matched_col = next((c for c in df_task_raw.columns if c.lower() == col.lower()), None)
                                if matched_col:
                                    vals = pd.to_numeric(df_task_raw[matched_col], errors='coerce')
                                    if col.upper() == 'EQ.OVERALL':
                                        y_vals = vals / 100.0
                                    else:
                                        y_vals = np.where(vals > 4.0, vals / 100.0, vals / 4.0)

                                    start_rel = df_task_raw['Timestamp'] - t_global_start if t_global_start is not None else None
                                    eq_cols = {
                                        col: y_vals,
                                        'start_timestamp': df_task_raw['Timestamp']
                                    }
                                    if start_rel is not None:
                                        eq_cols['start_timestamp_rel'] = start_rel
                                    eq_df = pd.DataFrame(eq_cols).dropna()
                                    series_data.append({
                                        'name': f"EEG {col}",
                                        'data': eq_df
                                    })
                        
            # A single concat per metric, outside the reading loop.
            eeg_dfs = {
                mk: (frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True))
                for mk, frames in eeg_frames.items()
            }

            if network_paths:
                prob_class_1_val = self.prob_class_1_vars[task].get() if task in self.prob_class_1_vars else False
                for ds, mk_ref in [('stew', 'tli'), ('sam40', 'bar'), ('msd', 'bar')]:
                    sel = selection.get(mk_ref, {})
                    net_sel = sel.get('network')
                    if net_sel and ds in network_paths:
                        if isinstance(net_sel, list) and ds not in net_sel:
                            continue
                        df_net = None
                        if ds in ('stew', 'msd') and mk_ref in eeg_dfs and isinstance(eeg_dfs[mk_ref], pd.DataFrame):
                            df_src = eeg_dfs[mk_ref]
                            col_tsc = next((c for c in [f"tsc.{ds}.scaled", f"tsc.{ds}.smoothed", f"tsc.{ds}.raw"] if c in df_src.columns), None)
                            if col_tsc:
                                ts_col = 'start_timestamp' if 'start_timestamp' in df_src.columns else ('Timestamp' if 'Timestamp' in df_src.columns else None)
                                if ts_col:
                                    vals_tsc = pd.to_numeric(df_src[col_tsc], errors='coerce')
                                    ts_vals = pd.to_numeric(df_src[ts_col], errors='coerce')
                                    preds = (vals_tsc >= 0.5).astype(int)
                                    labels = preds.map({1: 'HighMWL' if ds == 'stew' else 'Stress', 0: 'LowMWL' if ds == 'stew' else 'Relax'})
                                    df_net = pd.DataFrame({
                                        'timestamp': ts_vals,
                                        'PROB_CLASS_1': vals_tsc,
                                        'PREDICTION': preds,
                                        'LABEL': labels,
                                    })
                        if df_net is None:
                            if network_paths.get(ds) != 'preprocessed' and os.path.isfile(str(network_paths.get(ds))):
                                df_net = pd.read_csv(network_paths[ds])
                            else:
                                continue
                        df_net = self._filter_by_task_bounds(df_net, 'timestamp', task_bounds)
                        target_col_name = 'PROB_CLASS_1' if (prob_class_1_val and 'PROB_CLASS_1' in df_net.columns) else 'PREDICTION'
                        pred_col = next((c for c in df_net.columns if c.upper() == target_col_name.upper()), None)
                        if not pred_col and prob_class_1_val:
                            pred_col = next((c for c in df_net.columns if c.upper() == 'PREDICTION'), None)
                        
                        label_col = next((c for c in df_net.columns if c.upper() == 'LABEL'), None)
                        if pred_col and 'timestamp' in df_net.columns:
                            use_prob = prob_class_1_val and (pred_col.upper() == 'PROB_CLASS_1')
                            
                            if not use_prob:
                                if label_col:
                                    df_pairs = df_net[[pred_col, label_col]].dropna().drop_duplicates()
                                    df_pairs[pred_col] = pd.to_numeric(df_pairs[pred_col], errors='coerce')
                                    df_pairs = df_pairs.dropna(subset=[pred_col]).sort_values(by=pred_col)
                                    unique_preds = df_pairs[pred_col].tolist()
                                    N = len(unique_preds)
                                    levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                    pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                                else:
                                    unique_preds = sorted(df_net[pred_col].dropna().unique())
                                    N = len(unique_preds)
                                    levels = np.linspace(0.0, 1.0, N).tolist() if N > 1 else [1.0]
                                    pred_to_y = {pred: y for pred, y in zip(unique_preds, levels)}
                                vals = pd.to_numeric(df_net[pred_col], errors='coerce').map(pred_to_y).fillna(0.0)
                            else:
                                vals = pd.to_numeric(df_net[pred_col], errors='coerce').fillna(0.0)
                            
                            if use_prob and trend_meth != "Originale" and ds in ('stew', 'msd'):
                                x_vals = pd.to_numeric(df_net['timestamp']).to_numpy()
                                y_vals = vals.to_numpy()
                                y_trend = self.plotter._apply_trend(x_vals, y_vals, trend_meth)
                                vals = pd.Series(y_trend)
                            
                            start_rel = df_net['timestamp'] - t_global_start if t_global_start is not None else None
                            net_cols = {
                                'val': vals.values,
                                'start_timestamp': df_net['timestamp'].values
                            }
                            if start_rel is not None:
                                net_cols['start_timestamp_rel'] = start_rel.values
                            series_data.append({'name': f"NN {ds.upper()}", 
                                                'data': pd.DataFrame(net_cols)})
        except Exception as e:
            warning(f"could not load the data of task {task}: {e}")
            self._set_metrics_text(task, f"Error loading data: {e}")
            return

        debug_log = "[DEBUG LOG - Loaded Data Series]\n"
        for s in series_data:
            s_name = s['name']
            s_df = s['data']
            n_epochs = len(s_df)
            debug_log += f"• {s_name}: {n_epochs} epochs/samples\n"
            if n_epochs > 0:
                first_row = s_df.iloc[0]
                last_row = s_df.iloc[-1]
                
                t_start = first_row.get('start_timestamp')
                t_end = last_row.get('start_timestamp')
                rel_start = first_row.get('start_timestamp_rel')
                rel_end = last_row.get('start_timestamp_rel')
                
                t_start_str = f"{t_start:.3f}" if t_start is not None else "N/A"
                t_end_str = f"{t_end:.3f}" if t_end is not None else "N/A"
                rel_start_str = f"{rel_start:.3f}s" if rel_start is not None else "N/A"
                rel_end_str = f"{rel_end:.3f}s" if rel_end is not None else "N/A"
                
                debug_log += f"  - Start: abs={t_start_str}, rel={rel_start_str}\n"
                debug_log += f"  - End:   abs={t_end_str}, rel={rel_end_str}\n"
            debug_log += "\n"
            
        if len(series_data) != 2:
            debug_log += f"\n[METRICS COMPARISON]\nSelected {len(series_data)} series. Please select exactly 2 to compute comparison metrics.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        s1, s2 = series_data[0], series_data[1]
        df1, df2 = s1['data'].copy(), s2['data'].copy()
        
        c1 = [c for c in df1.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        c2 = [c for c in df2.columns if c not in ('start_timestamp', 'start_timestamp_rel')][0]
        df1 = df1.rename(columns={c1: 'val1', 'start_timestamp': 'ts'})
        df2 = df2.rename(columns={c2: 'val2', 'start_timestamp': 'ts'})
        
        merged = pd.merge_asof(df1.sort_values('ts'), df2.sort_values('ts'), on='ts', 
                               tolerance=1.0, direction='nearest').dropna()
        
        if len(merged) < 5:
            debug_log += "\n[METRICS COMPARISON]\nToo few overlapping points (<5) to compute metrics.\n"
            self._set_metrics_text(task, debug_log)
            return
            
        if not self.show_stats_var.get():
            debug_log += f"\n[METRICS COMPARISON]\nComparison: {s1['name']} vs {s2['name']} ({len(merged)} samples)\n"
            self._set_metrics_text(task, debug_log)
            return
            
        v1, v2 = merged['val1'].values, merged['val2'].values
        
        try:
            spearman_val, _ = spearmanr(v1, v2)
            pearson_val, _  = pearsonr(v1, v2)
            rmse_val = np.sqrt(np.mean((v1 - v2)**2))
            
            z1 = (v1 - np.mean(v1)) / (np.std(v1) + 1e-8)
            z2 = (v2 - np.mean(v2)) / (np.std(v2) + 1e-8)
            dtw_val, _ = fastdtw(z1, z2, dist=lambda a, b: abs(a - b))
            
            res_text = (f"\n[METRICS COMPARISON]\n"
                        f"Comparison: {s1['name']} vs {s2['name']} ({len(merged)} samples)\n"
                        f"Spearman (Prc): {spearman_val:.4f}  |  Pearson (Ind): {pearson_val:.4f}\n"
                        f"DTW (z-score): {dtw_val:.4f}  |  RMSE: {rmse_val:.4f}")
            debug_log += res_text
            self._set_metrics_text(task, debug_log)
        except Exception as e:
            warning(f"could not compute the comparison metrics of task {task}: {e}")
            debug_log += f"\n[METRICS COMPARISON]\nCalculation error: {e}\n"
            self._set_metrics_text(task, debug_log)

    def _on_show_stats_changed(self):
        """Redraw every tab after the statistics display option changes."""
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _update_notebook_tabs(self):
        """Show or hide the task tabs according to the baseline and NextMind split options."""
        split_nm = self.split_nextmind_var.get()
        visible_tasks = []
        for task in self.tasks_ordered:
            t_low = task.lower()
            is_bl = 'baseline' in t_low
            if is_bl and not self.show_baseline_var.get():
                continue
            
            is_nm_unified = (t_low == 'nextmind')
            is_nm_split = ('calibration' in t_low or 'calibrazione' in t_low or 'vise' in t_low)
            
            if is_nm_unified and split_nm:
                continue
            if is_nm_split and not split_nm:
                continue
                
            visible_tasks.append(task)
        
        current_tabs = self.notebook.tabs()
        for tab in current_tabs:
            self.notebook.forget(tab)
            
        for task in visible_tasks:
            display_title = task.upper()
            m_tr = re.search(r"_(\d+)$", task)
            trial_suffix = f" {m_tr.group(1)}" if m_tr else ""
            if 'calibration' in task.lower():
                display_title = f"CALIBRAZIONE{trial_suffix}"
            elif 'vise' in task.lower():
                display_title = f"VISE CHALLENGE{trial_suffix}"
            self.notebook.add(self.task_tabs[task], text=display_title)
        self.notebook.add(self.settings_tab, text="SETTINGS")

    def _on_show_baseline_tab_changed(self):
        """Show or hide the baseline tab."""
        self._update_notebook_tabs()

    def _on_split_nextmind_changed(self):
        """Switch between one NextMind tab and separate calibration/Vise tabs."""
        self._update_notebook_tabs()
        for task in self.tasks_ordered:
            self._schedule_update(task)

    def _create_settings_tab(self):
        """Build the SETTINGS tab with the display options shared by all the tasks."""
        self.settings_tab = tk.Frame(self.notebook)
        self.notebook.add(self.settings_tab, text="SETTINGS")
        settings_tab = self.settings_tab
        
        # Statistics display toggle checkbox
        stats_frame = tk.LabelFrame(settings_tab, text="Curves & Metrics Visualization", padx=10, pady=10)
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        cb_norm = tk.Checkbutton(stats_frame, text="Mostra NORM (attivo: file _norm.csv, disattivo: file raw)", 
                                 variable=self.show_norm_var, font=("Arial", 9, "bold"), command=self._on_global_show_norm_changed)
        cb_norm.pack(anchor='w')

        cb_stats = tk.Checkbutton(stats_frame, text="Show comparison statistics (Spearman, Pearson, DTW, RMSE)", 
                                  variable=self.show_stats_var, command=self._on_show_stats_changed)
        cb_stats.pack(anchor='w')
        
        cb_baseline = tk.Checkbutton(stats_frame, text="Show Baseline tab", 
                                     variable=self.show_baseline_var, command=self._on_show_baseline_tab_changed)
        cb_baseline.pack(anchor='w')

        cb_split_nm = tk.Checkbutton(stats_frame, text="Separate NextMind per single task (Calibration / Vise Challenge)",
                                     variable=self.split_nextmind_var, command=self._on_split_nextmind_changed)
        cb_split_nm.pack(anchor='w')

        # Summary constants highlight box
        highlight_frame = tk.LabelFrame(settings_tab, text="Key Highlighted Parameters", padx=10, pady=10, fg="darkblue", font=("Arial", 10, "bold"))
        highlight_frame.pack(fill='x', padx=10, pady=5)
        
        hl_text = ""
        hl_text += f"NORM_TYPE             : {cst.NORM_TYPE}\n"
        hl_text += f"USE_LOG_FOR_VARIATION : {cst.USE_LOG_FOR_VARIATION}\n"
        
        smooth_info = f"{cst.SMOOTH_TYPE}"
        if cst.SMOOTH_DATA:
            if cst.SMOOTH_TYPE == "filter":
                smooth_info += f" (Enabled, Mode: {cst.FILTER_TYPE}, Window: {cst.FILTER_WINLEN_SEC}s)"
            elif cst.SMOOTH_TYPE == "ssa":
                smooth_info += f" (Enabled, SSA Degree: {cst.SSA_DEGREE})"
            else:
                smooth_info += " (Enabled)"
        else:
            smooth_info += " (Disabled)"
        hl_text += f"SMOOTH_TYPE           : {smooth_info}\n"
        
        hl_text += f"ALPHA_WEIGHTS         : {cst.ALPHA_WEIGHTS}\n"
        
        winsor_info = f"{cst.WINSORIZE}"
        if cst.WINSORIZE:
            winsor_info += f" (Lower Q: {cst.WINSOR_LOWER_Q}, Upper Q: {cst.WINSOR_UPPER_Q})"
            if getattr(cst, "WINSOR_ON_BANDS", True):
                winsor_info += " [ON BANDS]"
            else:
                winsor_info += " [ON VARIATIONS]"
        hl_text += f"WINSORIZE             : {winsor_info}\n"
        hl_text += f"USE_BAND_AVG          : {cst.USE_BAND_AVG}\n"
        hl_text += f"FREQ_RANGE            : {cst.FREQ_RANGE} Hz\n"
        hl_text += f"BANDS                 : {cst.BANDS}\n"
        hl_text += f"EPOCH_SEC / SAMPLES   : {cst.EPOCH_SEC}s / {cst.EPOCH_SAMPLES} samples\n"
        hl_text += f"STEP_SEC / SAMPLES    : {cst.STEP_SEC}s / {cst.STEP_SAMPLES} samples\n"
        hl_text += f"OVERLAP_SEC / SAMPLES : {cst.OVERLAP_SEC}s / {cst.OVERLAP_SAMPLES} samples"
        
        hl_widget = tk.Text(highlight_frame, font=("Consolas", 10, "bold"), bg="#eef2fa", fg="#1a365d", wrap="none", height=12, relief="flat", padx=10, pady=10)
        hl_widget.pack(fill='x')
        hl_widget.insert("1.0", hl_text)
        hl_widget.config(state="disabled")
        
        st_frame = tk.LabelFrame(settings_tab, text="Current Configuration (CONSTANTS.py)", padx=10, pady=10)
        st_frame.pack(fill='both', expand=True, padx=10, pady=5)
 
        groups = {
            "ACQUISITION & CHANNELS": {
                "Sampling Freq": f"{cst.SAMPLING_FREQ_HZ} Hz",
                "Channels":      ", ".join(cst.CHANS_ENUM.keys()),
            },
            "EPOCHING & ARTIFACTS": {
                "Use Emotiv Bands": cst.USE_EMOTIV_BANDS,
                "Epoch Length":     f"{cst.EPOCH_SEC} s",
                "Step Length":      f"{cst.STEP_SEC:.3f} s",
                "Artifact Reject":  f"{cst.REJECT_VOLT_V*1e6:.1f} uV",
                "Interp. Missing":  cst.INTERPOLATE_MISSING_EPOCHS,
            },
            "BASELINE CONFIG": {
                "Type":         cst.BASELINE_TYPE,
                "Start Offset": f"{cst.BASELINE_START_OFFSET} s",
                "End Offset":   f"{cst.BASELINE_END_OFFSET} s",
            },
            "PROCESSING & NORM": {
                "Norm Type":        cst.NORM_TYPE,
                "Include Baseline": cst.INCLUDE_BASELINE,
                "Use Band Avg":     cst.USE_BAND_AVG,
                "Relative Power":   cst.GET_RELATIVE_POWER,
                "Winsorize":        cst.WINSORIZE,
                "Winsor Limits":    f"[{cst.WINSOR_LOWER_Q}, {cst.WINSOR_UPPER_Q}]" if cst.WINSORIZE else "OFF",
                "Winsor On Bands":  getattr(cst, "WINSOR_ON_BANDS", True),
            },
            "SMOOTHING": {
                "Enabled": cst.SMOOTH_DATA,
                "Window":  f"{cst.FILTER_WINLEN_SEC} s ({cst.FILTER_WINLEN_EPOCH} epochs)",
                "Mode":    cst.FILTER_TYPE,
            },
            "FILTERING": {
                "Highpass":    f"{cst.HIGHPASS_FREQ_HZ} Hz",
                "Lowpass":     f"{cst.LOWPASS_FREQ_HZ} Hz",
                "Notch":       f"{cst.NOTCH_FREQ_HZ} Hz",
                "Butter Order": cst.BUTTER_ORDER,
            },
        }

        cst_text = ""
        for gname, gdata in groups.items():
            cst_text += f"[{gname}]\n"
            for k, v in gdata.items():
                cst_text += f"  {k:20} : {v}\n"
            cst_text += "\n"

        # Load persisted analysis settings from disk, falling back to current global constants.
        loaded_settings = ""
        try:
            loaded_settings = self.plotter.load_analysis_settings()
        except Exception as e:
            print(f"[UI] Error loading settings: {e}")

        display_text = loaded_settings if loaded_settings else cst_text.strip()

        txt_frame  = tk.Frame(st_frame)
        txt_frame.pack(fill='both', expand=True)
        txt_widget = tk.Text(txt_frame, font=("Consolas", 10), bg="#f8f8f8", wrap="none", height=18)
        scrollbar  = tk.Scrollbar(txt_frame, command=txt_widget.yview)
        txt_widget.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        txt_widget.pack(side="left", fill="both", expand=True)
        txt_widget.insert("1.0", display_text)
        txt_widget.config(state="disabled")

    def _on_close(self):
        """Close the window (shared implementation in plotter/utils.py)."""
        close_tk_window(self.root)


def run_plot_curve_comparison(base_dir=None, show_norm=True):
    """
    Launch interactive curve comparison UI for a selected session.
    """
    if not base_dir:
        print("\n[1/1] Select session folder (RECORDS/<session> or RESULTS/<session>)...")
        base_dir = _select_folder("Select session folder (RECORDS or RESULTS)")
    if not base_dir:
        print("Canceled.")
        return

    norm_b = os.path.abspath(base_dir)
    if os.path.basename(norm_b).lower() in ('records', 'results'):
        subdirs = [
            d for d in sorted(os.listdir(norm_b))
            if os.path.isdir(os.path.join(norm_b, d)) and not d.startswith('.') and not d.startswith('__') and d.lower() != 'validation'
        ]
        if subdirs:
            print("\nYou selected the root directory. Available sessions:")
            for idx, sd in enumerate(subdirs, 1):
                print(f"  {idx:>2} -- {sd}")
            sub_ch = input("Choose session [1]: ").strip() or "1"
            try:
                idx_ch = int(sub_ch) - 1
                if 0 <= idx_ch < len(subdirs):
                    norm_b = os.path.join(norm_b, subdirs[idx_ch])
                else:
                    warning(f"choice {sub_ch} out of range, using the root folder")
            except ValueError:
                warning(f"choice '{sub_ch}' is not a number, using the root folder")

    results_session = _resolve_results_root_dir(norm_b)
    target_dir = results_session or norm_b
    plotter = ComparisonPlotter(base_dir=target_dir, reset_dir=True, show_norm=show_norm)
    results_session, task_payloads = _collect_task_plot_payloads(target_dir, show_norm=show_norm)

    if not task_payloads:
        print(f"[plotter] No valid tasks found for plotting in {target_dir}.")
        return

    print(f"\n[plotter] Opening graphical interface for: {os.path.basename(target_dir)} ...")
    app = InteractiveCurveComparisonApp(target_dir, plotter, task_payloads, show_norm=show_norm)
    app.root.mainloop()


