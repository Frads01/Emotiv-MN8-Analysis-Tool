from . import *
from .utils import *
import os
import re
import glob
from datetime import datetime
from pathlib import Path
import openpyxl
import numpy as np
import pandas as pd
from tkinter import ttk, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


class SummaryPlotter:
    """
    Data aggregator and renderer for group-level summary bar plots.
    Computes mean ± std of percentage variations relative to baseline and behavioural metrics.
    """

    @staticmethod
    def load_summary_data(results_root=None, validation_dir=None):
        """
        Load and aggregate data across all subjects in RESULTS/.
        Ensures report.xlsx exists for each subject, building it dynamically if needed.
        """
        if results_root is None:
            results_root = Path(os.getcwd()) / "RESULTS"
        else:
            results_root = Path(results_root)

        if validation_dir is None:
            validation_dir = results_root / "validation"
        else:
            validation_dir = Path(validation_dir)

        ignore_recordings = getattr(cst, 'IGNORE_RECORDINGS', set())
        recordings = sorted([
            d for d in os.listdir(results_root)
            if (results_root / d).is_dir() and d.startswith("Sub") and d not in ignore_recordings
        ])

        if not recordings:
            print("[WARNING] Nessuna cartella soggetto trovata in RESULTS.")
            return None

        # Determine winning B* biomarkers for CL, CS, AT
        global_file = validation_dir / "global.xlsx"
        cl_bm, cs_bm, at_bm = "ratio.tli.avg", "band.beta.avg", "ratio.btr.avg"
        if global_file.is_file():
            try:
                df_closest = pd.read_excel(global_file, sheet_name="closest")
                b_col = "b_star_rank" if "b_star_rank" in df_closest.columns else "b_star"
                cl_row = df_closest[df_closest["target"] == "tsc.stew"]
                cs_row = df_closest[df_closest["target"] == "stress_combined"]
                at_row = df_closest[df_closest["target"] == "pm.attention.scaled"]
                if not cl_row.empty: cl_bm = str(cl_row[b_col].iloc[0]).strip()
                if not cs_row.empty: cs_bm = str(cs_row[b_col].iloc[0]).strip()
                if not at_row.empty: at_bm = str(at_row[b_col].iloc[0]).strip()
            except Exception:
                pass

        closest_bms = list(dict.fromkeys([cl_bm, cs_bm, at_bm]))

        # Ensure report.xlsx exists for each subject
        for subj in recordings:
            rep_file = results_root / subj / "report.xlsx"
            if not rep_file.is_file():
                try:
                    import VALIDATION
                    rec_rec_dir = VALIDATION._find_subject_records_dir(subj, results_root)
                    wb_sub = VALIDATION._build_subject_workbook(subj, results_root / subj, rec_rec_dir, closest_bms)
                    if wb_sub:
                        wb_sub.save(rep_file)
                except Exception as e:
                    print(f"[WARNING] Impossibile creare report.xlsx per {subj}: {e}")

        summary_data = {
            "subjects": recordings,
            "biomarkers": {"CL": cl_bm, "CS": cs_bm, "AT": at_bm},
            "cognitive_tasks": {},
            "calibration": {"cl": [], "cs": [], "at": [], "time": [], "succ": []},
            "visechallenge": {},
        }

        # 1. Cognitive Tasks: stroop, sart, arithmetic
        for t_name in ["stroop", "sart", "arithmetic"]:
            t_dict = {"cl": [], "cs": [], "at": [], "rt": [], "corr": [], "err": [], "timeout": []}
            for subj in recordings:
                rep_file = results_root / subj / "report.xlsx"
                if not rep_file.is_file():
                    continue
                try:
                    wb = openpyxl.load_workbook(rep_file, data_only=True)
                    if t_name not in wb.sheetnames or "baseline" not in wb.sheetnames:
                        continue
                    df_t = pd.DataFrame(list(wb[t_name].iter_rows(values_only=True))[1:], columns=["Metric", "Mean", "Std", "N"])
                    df_bl = pd.DataFrame(list(wb["baseline"].iter_rows(values_only=True))[1:], columns=["Metric", "Mean", "Std", "N"])

                    for bm, k in [(cl_bm, "cl"), (cs_bm, "cs"), (at_bm, "at")]:
                        v_t = df_t[df_t["Metric"] == bm]["Mean"].values
                        v_bl = df_bl[df_bl["Metric"] == bm]["Mean"].values
                        if len(v_t) > 0 and len(v_bl) > 0 and pd.notna(v_t[0]) and pd.notna(v_bl[0]):
                            t_dict[k].append(float(v_t[0]) - float(v_bl[0]))

                    for m_id, k in [("reactionTime", "rt"), ("correct_responses_count", "corr"),
                                    ("error_responses_count", "err"), ("timeout_responses_count", "timeout")]:
                        v = df_t[df_t["Metric"] == m_id]["Mean"].values
                        if len(v) > 0 and pd.notna(v[0]):
                            t_dict[k].append(float(v[0]))
                except Exception:
                    pass
            summary_data["cognitive_tasks"][t_name] = t_dict

        # 2. Calibration (last session per subject)
        for subj in recordings:
            rep_file = results_root / subj / "report.xlsx"
            if not rep_file.is_file():
                continue
            try:
                wb = openpyxl.load_workbook(rep_file, data_only=True)
                cal_sheets = [s for s in wb.sheetnames if s.startswith("calibration_")]
                if not cal_sheets or "baseline" not in wb.sheetnames:
                    continue
                def _cal_idx(s):
                    m = re.match(r"^calibration_(\d+)$", s)
                    return int(m.group(1)) if m else 1
                last_cal = max(cal_sheets, key=_cal_idx)
                df_c = pd.DataFrame(list(wb[last_cal].iter_rows(values_only=True))[1:], columns=["Metric", "Mean", "Std", "N"])
                df_bl = pd.DataFrame(list(wb["baseline"].iter_rows(values_only=True))[1:], columns=["Metric", "Mean", "Std", "N"])

                for bm, k in [(cl_bm, "cl"), (cs_bm, "cs"), (at_bm, "at")]:
                    v_c = df_c[df_c["Metric"] == bm]["Mean"].values
                    v_bl = df_bl[df_bl["Metric"] == bm]["Mean"].values
                    if len(v_c) > 0 and len(v_bl) > 0 and pd.notna(v_c[0]) and pd.notna(v_bl[0]):
                        summary_data["calibration"][k].append(float(v_c[0]) - float(v_bl[0]))

                v_time = df_c[df_c["Metric"] == "diff_onset_maxconf_sec"]["Mean"].values
                if len(v_time) > 0 and pd.notna(v_time[0]):
                    summary_data["calibration"]["time"].append(float(v_time[0]))

                v_succ = df_c[df_c["Metric"] == "maxConfidence_success_count"]["Mean"].values
                if len(v_succ) > 0 and pd.notna(v_succ[0]):
                    summary_data["calibration"]["succ"].append(float(v_succ[0]))
            except Exception:
                pass

        # 3. ViseChallenge conditions & actions
        all_vise_conds = []
        for subj in recordings:
            rep_file = results_root / subj / "report.xlsx"
            if not rep_file.is_file():
                continue
            try:
                wb = openpyxl.load_workbook(rep_file, data_only=True)
                for s in wb.sheetnames:
                    if s.startswith("visechallenge_") and s not in all_vise_conds:
                        all_vise_conds.append(s)
            except Exception:
                pass

        def _v_sort_key(s):
            m = re.match(r"^visechallenge_(\d+)$", s)
            return int(m.group(1)) if m else 1

        all_vise_conds = sorted(all_vise_conds, key=_v_sort_key)

        for cond in all_vise_conds:
            cond_dict = {
                "global": {"cl": [], "cs": [], "at": [], "corr": [], "wrong": [], "dur": [], "int": []},
                "actions": {},
            }
            for subj in recordings:
                rep_file = results_root / subj / "report.xlsx"
                if not rep_file.is_file():
                    continue
                try:
                    wb = openpyxl.load_workbook(rep_file, data_only=True)
                    if cond not in wb.sheetnames or "baseline" not in wb.sheetnames:
                        continue
                    ws = wb[cond]
                    rows = list(ws.iter_rows(values_only=True))
                    df_bl = pd.DataFrame(list(wb["baseline"].iter_rows(values_only=True))[1:], columns=["Metric", "Mean", "Std", "N"])

                    current_section = None
                    current_rows = []
                    for r in rows:
                        if not r[0]:
                            continue
                        if r[0] == "Global":
                            current_section = "Global"
                            current_rows = []
                            continue
                        elif str(r[0]).startswith("Action:"):
                            if current_section == "Global":
                                df_glob = pd.DataFrame(current_rows[1:], columns=["Metric", "Mean", "Std", "N"])
                                for bm, k in [(cl_bm, "cl"), (cs_bm, "cs"), (at_bm, "at")]:
                                    v_g = df_glob[df_glob["Metric"] == bm]["Mean"].values
                                    v_bl = df_bl[df_bl["Metric"] == bm]["Mean"].values
                                    if len(v_g) > 0 and len(v_bl) > 0 and pd.notna(v_g[0]) and pd.notna(v_bl[0]):
                                        cond_dict["global"][k].append(float(v_g[0]) - float(v_bl[0]))
                                for m_id, k in [("correct_selections_sum", "corr"), ("wrong_selections_sum", "wrong"),
                                                ("action_duration", "dur"), ("correct_selection_interval", "int")]:
                                    v = df_glob[df_glob["Metric"] == m_id]["Mean"].values
                                    if len(v) > 0 and pd.notna(v[0]):
                                        cond_dict["global"][k].append(float(v[0]))
                            elif current_section and current_section.startswith("Action:"):
                                aname = current_section.replace("Action:", "").strip()
                                df_act = pd.DataFrame(current_rows[1:], columns=["Metric", "Mean", "Std", "N"])
                                if aname not in cond_dict["actions"]:
                                    cond_dict["actions"][aname] = {"cl": [], "cs": [], "at": [], "int": []}
                                for bm, k in [(cl_bm, "cl"), (cs_bm, "cs"), (at_bm, "at")]:
                                    v_a = df_act[df_act["Metric"] == bm]["Mean"].values
                                    v_bl = df_bl[df_bl["Metric"] == bm]["Mean"].values
                                    if len(v_a) > 0 and len(v_bl) > 0 and pd.notna(v_a[0]) and pd.notna(v_bl[0]):
                                        cond_dict["actions"][aname][k].append(float(v_a[0]) - float(v_bl[0]))
                                v_i = df_act[df_act["Metric"] == "correct_selection_interval"]["Mean"].values
                                if len(v_i) > 0 and pd.notna(v_i[0]):
                                    cond_dict["actions"][aname]["int"].append(float(v_i[0]))

                            current_section = str(r[0])
                            current_rows = []
                            continue
                        current_rows.append(r)

                    if current_section and current_section.startswith("Action:"):
                        aname = current_section.replace("Action:", "").strip()
                        df_act = pd.DataFrame(current_rows[1:], columns=["Metric", "Mean", "Std", "N"])
                        if aname not in cond_dict["actions"]:
                            cond_dict["actions"][aname] = {"cl": [], "cs": [], "at": [], "int": []}
                        for bm, k in [(cl_bm, "cl"), (cs_bm, "cs"), (at_bm, "at")]:
                            v_a = df_act[df_act["Metric"] == bm]["Mean"].values
                            v_bl = df_bl[df_bl["Metric"] == bm]["Mean"].values
                            if len(v_a) > 0 and len(v_bl) > 0 and pd.notna(v_a[0]) and pd.notna(v_bl[0]):
                                cond_dict["actions"][aname][k].append(float(v_a[0]) - float(v_bl[0]))
                        v_i = df_act[df_act["Metric"] == "correct_selection_interval"]["Mean"].values
                        if len(v_i) > 0 and pd.notna(v_i[0]):
                            cond_dict["actions"][aname]["int"].append(float(v_i[0]))
                except Exception:
                    pass
            summary_data["visechallenge"][cond] = cond_dict

        return summary_data


class SummaryPlotsApp:
    """
    Interactive UI for group-level summary bar plots organized by tabs
    with customizable labels and vector PDF export.
    """
    def __init__(self, data):
        self.data = data
        self.root = tk.Tk()
        self.root.title("Plot Riassuntivi Globali - Validazione")
        self.root.geometry("1240x840")

        try:
            self.root.state('zoomed')
        except Exception:
            try:
                self.root.attributes('-zoomed', True)
            except Exception:
                pass

        try:
            self.root.attributes('-topmost', True)
            self.root.attributes('-topmost', False)
            self.root.lift()
            self.root.focus_force()
        except Exception:
            pass

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=8, pady=8)

        # Tabs
        self.tab_tasks = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_tasks, text="TASK COGNITIVI")
        self._init_tasks_tab()

        self.tab_calib = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_calib, text="CALIBRAZIONE")
        self._init_calib_tab()

        self.tab_vise = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_vise, text="VISE CHALLENGE")
        self._init_vise_tab()

    def _on_close(self):
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # TAB 1: TASK COGNITIVI
    # -------------------------------------------------------------------------
    def _init_tasks_tab(self):
        ctrl_frame = ttk.Frame(self.tab_tasks)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Visualizzazione:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_tasks_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=42, font=("Arial", 10),
            values=[
                "Variazioni Cognitive % (CL, CS, AT)",
                "Tempi di Risposta Medi (s)",
                "Accuratezza / Risposte (Corrette, Sbagliate, Timeout)"
            ]
        )
        self.combo_tasks_view.current(0)
        self.combo_tasks_view.pack(side='left', padx=6)
        self.combo_tasks_view.bind("<<ComboboxSelected>>", lambda e: self._render_tasks_plot())

        plot_frame = ttk.Frame(self.tab_tasks)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_tasks = Figure(figsize=(10, 5), dpi=100)
        self.ax_tasks = self.fig_tasks.add_subplot(1, 1, 1)
        self.canvas_tasks = FigureCanvasTkAgg(self.fig_tasks, master=plot_frame)
        self.toolbar_tasks = NavigationToolbar2Tk(self.canvas_tasks, plot_frame)
        self.toolbar_tasks.update()
        self.canvas_tasks.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_tasks, text="Personalizzazione Testi ed Esportazione")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Titolo:").pack(side='left', padx=(0, 4))
        self.entry_tasks_title = ttk.Entry(row1, width=52)
        self.entry_tasks_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse X:").pack(side='left', padx=(0, 4))
        self.entry_tasks_xlabel = ttk.Entry(row1, width=22)
        self.entry_tasks_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse Y:").pack(side='left', padx=(0, 4))
        self.entry_tasks_ylabel = ttk.Entry(row1, width=25)
        self.entry_tasks_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Aggiorna Testi", command=self._apply_tasks_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Esporta PDF", command=lambda: self._export_pdf(self.fig_tasks, "task_cognitivi")).pack(side='right', padx=6)

        self.lbl_tasks_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_tasks_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_tasks_plot()

    def _render_tasks_plot(self):
        self.ax_tasks.clear()
        view_idx = self.combo_tasks_view.current()
        t_data = self.data["cognitive_tasks"]
        valid_tasks = [t for t in ["stroop", "sart", "arithmetic"] if t in t_data]
        task_labels = [t.upper() for t in valid_tasks]

        if not valid_tasks:
            self.ax_tasks.text(0.5, 0.5, "Dati non disponibili per i task cognitivi", ha='center', va='center')
            self.canvas_tasks.draw()
            return

        if view_idx == 0:
            cl_m = [np.mean(t_data[t]["cl"]) if t_data[t]["cl"] else 0 for t in valid_tasks]
            cl_s = [np.std(t_data[t]["cl"], ddof=1) if len(t_data[t]["cl"]) > 1 else 0 for t in valid_tasks]
            cs_m = [np.mean(t_data[t]["cs"]) if t_data[t]["cs"] else 0 for t in valid_tasks]
            cs_s = [np.std(t_data[t]["cs"], ddof=1) if len(t_data[t]["cs"]) > 1 else 0 for t in valid_tasks]
            at_m = [np.mean(t_data[t]["at"]) if t_data[t]["at"] else 0 for t in valid_tasks]
            at_s = [np.std(t_data[t]["at"], ddof=1) if len(t_data[t]["at"]) > 1 else 0 for t in valid_tasks]

            x = np.arange(len(valid_tasks))
            w = 0.25
            b1 = self.ax_tasks.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label="Cognitive Load", color="#2b5c8f", edgecolor="#1a365d", alpha=0.88)
            b2 = self.ax_tasks.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label="Cognitive Stress", color="#c0392b", edgecolor="#78281f", alpha=0.88)
            b3 = self.ax_tasks.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label="Attention", color="#27ae60", edgecolor="#196f3d", alpha=0.88)

            for b_list, m_list, s_list in [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)]:
                for rect, val, sval in zip(b_list, m_list, s_list):
                    offset = sval + 4 if val >= 0 else -(sval + 6)
                    va = 'bottom' if val >= 0 else 'top'
                    self.ax_tasks.text(rect.get_x() + rect.get_width() / 2, val + offset, f"{val:+.1f}±{sval:.1f}%", ha='center', va=va, fontsize=8, fontweight='bold')

            all_vals = cl_m + cs_m + at_m
            all_stds = cl_s + cs_s + at_s
            y_min = min(0, np.nanmin(np.array(all_vals) - np.array(all_stds)))
            y_max = max(0, np.nanmax(np.array(all_vals) + np.array(all_stds)))
            pad = max(12, (y_max - y_min) * 0.18)
            self.ax_tasks.set_ylim(y_min - pad, y_max + pad)
            self.ax_tasks.set_xticks(x)
            self.ax_tasks.set_xticklabels(task_labels, fontsize=10, fontweight='bold')
            self.ax_tasks.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            self.ax_tasks.legend(loc="upper right", framealpha=0.9)

            def_title = "Variazioni % Medie di Cognitive Load, Stress e Attention rispetto alla Baseline (μ ± σ)"
            def_xl = "Task Cognitivo"
            def_yl = "Variazione % Media ± STD (%)"

        elif view_idx == 1:
            rt_m = [np.mean(t_data[t]["rt"]) if t_data[t]["rt"] else 0 for t in valid_tasks]
            rt_s = [np.std(t_data[t]["rt"], ddof=1) if len(t_data[t]["rt"]) > 1 else 0 for t in valid_tasks]

            x = np.arange(len(valid_tasks))
            bars = self.ax_tasks.bar(x, rt_m, yerr=rt_s, width=0.45, capsize=4, color="#34495e", edgecolor="#1c2833", alpha=0.88)
            for rect, val, sval in zip(bars, rt_m, rt_s):
                self.ax_tasks.text(rect.get_x() + rect.get_width() / 2, val + sval + 0.1, f"{val:.2f} ± {sval:.2f} s", ha='center', va='bottom', fontsize=9, fontweight='bold')

            y_max = max(rt_m) + max(rt_s)
            self.ax_tasks.set_ylim(0, y_max * 1.25)
            self.ax_tasks.set_xticks(x)
            self.ax_tasks.set_xticklabels(task_labels, fontsize=10, fontweight='bold')

            def_title = "Tempi di Risposta Medi per Task Cognitivo (μ ± σ)"
            def_xl = "Task Cognitivo"
            def_yl = "Tempo di Risposta (s)"

        else:
            c_m = [np.mean(t_data[t]["corr"]) if t_data[t]["corr"] else 0 for t in valid_tasks]
            c_s = [np.std(t_data[t]["corr"], ddof=1) if len(t_data[t]["corr"]) > 1 else 0 for t in valid_tasks]
            e_m = [np.mean(t_data[t]["err"]) if t_data[t]["err"] else 0 for t in valid_tasks]
            e_s = [np.std(t_data[t]["err"], ddof=1) if len(t_data[t]["err"]) > 1 else 0 for t in valid_tasks]
            to_m = [np.mean(t_data[t]["timeout"]) if t_data[t]["timeout"] else 0 for t in valid_tasks]
            to_s = [np.std(t_data[t]["timeout"], ddof=1) if len(t_data[t]["timeout"]) > 1 else 0 for t in valid_tasks]

            x = np.arange(len(valid_tasks))
            w = 0.25
            b1 = self.ax_tasks.bar(x - w, c_m, yerr=c_s, width=w, capsize=4, label="Corrette", color="#27ae60", edgecolor="#196f3d", alpha=0.88)
            b2 = self.ax_tasks.bar(x, e_m, yerr=e_s, width=w, capsize=4, label="Sbagliate", color="#c0392b", edgecolor="#78281f", alpha=0.88)
            b3 = self.ax_tasks.bar(x + w, to_m, yerr=to_s, width=w, capsize=4, label="Mancate (Timeout)", color="#e67e22", edgecolor="#a04000", alpha=0.88)

            for b_list, m_list, s_list in [(b1, c_m, c_s), (b2, e_m, e_s), (b3, to_m, to_s)]:
                for rect, val, sval in zip(b_list, m_list, s_list):
                    self.ax_tasks.text(rect.get_x() + rect.get_width() / 2, val + sval + 0.5, f"{val:.1f}±{sval:.1f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

            all_high = [v + s for v, s in zip(c_m + e_m + to_m, c_s + e_s + to_s)]
            self.ax_tasks.set_ylim(0, max(all_high) * 1.2 if all_high else 10)
            self.ax_tasks.set_xticks(x)
            self.ax_tasks.set_xticklabels(task_labels, fontsize=10, fontweight='bold')
            self.ax_tasks.legend(loc="upper right", framealpha=0.9)

            def_title = "Numero Medio di Risposte Corrette, Sbagliate e Mancate (μ ± σ)"
            def_xl = "Task Cognitivo"
            def_yl = "Numero di Risposte"

        self.ax_tasks.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        self.ax_tasks.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        self.ax_tasks.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        self.ax_tasks.grid(axis='y', linestyle=':', alpha=0.6)

        self.entry_tasks_title.delete(0, 'end')
        self.entry_tasks_title.insert(0, def_title)
        self.entry_tasks_xlabel.delete(0, 'end')
        self.entry_tasks_xlabel.insert(0, def_xl)
        self.entry_tasks_ylabel.delete(0, 'end')
        self.entry_tasks_ylabel.insert(0, def_yl)

        self.fig_tasks.tight_layout()
        self.canvas_tasks.draw()

    def _apply_tasks_labels(self):
        self.ax_tasks.set_title(self.entry_tasks_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_tasks.set_xlabel(self.entry_tasks_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_tasks.set_ylabel(self.entry_tasks_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_tasks.tight_layout()
        self.canvas_tasks.draw()
        self.lbl_tasks_status.config(text="✓ Testi del grafico aggiornati!")
        self.root.after(3000, lambda: self.lbl_tasks_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 2: CALIBRAZIONE
    # -------------------------------------------------------------------------
    def _init_calib_tab(self):
        ctrl_frame = ttk.Frame(self.tab_calib)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        ttk.Label(ctrl_frame, text="Visualizzazione:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 6))
        self.combo_calib_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=42, font=("Arial", 10),
            values=[
                "Variazioni Cognitive % (CL, CS, AT)",
                "Tempo medio per maxConfidence == 1 (s)",
                "Conteggio maxConfidence == 1"
            ]
        )
        self.combo_calib_view.current(0)
        self.combo_calib_view.pack(side='left', padx=6)
        self.combo_calib_view.bind("<<ComboboxSelected>>", lambda e: self._render_calib_plot())

        plot_frame = ttk.Frame(self.tab_calib)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_calib = Figure(figsize=(10, 5), dpi=100)
        self.ax_calib = self.fig_calib.add_subplot(1, 1, 1)
        self.canvas_calib = FigureCanvasTkAgg(self.fig_calib, master=plot_frame)
        self.toolbar_calib = NavigationToolbar2Tk(self.canvas_calib, plot_frame)
        self.toolbar_calib.update()
        self.canvas_calib.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_calib, text="Personalizzazione Testi ed Esportazione")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Titolo:").pack(side='left', padx=(0, 4))
        self.entry_calib_title = ttk.Entry(row1, width=52)
        self.entry_calib_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse X:").pack(side='left', padx=(0, 4))
        self.entry_calib_xlabel = ttk.Entry(row1, width=22)
        self.entry_calib_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse Y:").pack(side='left', padx=(0, 4))
        self.entry_calib_ylabel = ttk.Entry(row1, width=25)
        self.entry_calib_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Aggiorna Testi", command=self._apply_calib_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Esporta PDF", command=lambda: self._export_pdf(self.fig_calib, "calibrazione")).pack(side='right', padx=6)

        self.lbl_calib_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_calib_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_calib_plot()

    def _render_calib_plot(self):
        self.ax_calib.clear()
        view_idx = self.combo_calib_view.current()
        c_data = self.data["calibration"]

        if view_idx == 0:
            cats = ["Cognitive Load", "Cognitive Stress", "Attention"]
            cl_m = np.mean(c_data["cl"]) if c_data["cl"] else 0
            cl_s = np.std(c_data["cl"], ddof=1) if len(c_data["cl"]) > 1 else 0
            cs_m = np.mean(c_data["cs"]) if c_data["cs"] else 0
            cs_s = np.std(c_data["cs"], ddof=1) if len(c_data["cs"]) > 1 else 0
            at_m = np.mean(c_data["at"]) if c_data["at"] else 0
            at_s = np.std(c_data["at"], ddof=1) if len(c_data["at"]) > 1 else 0

            vals = [cl_m, cs_m, at_m]
            stds = [cl_s, cs_s, at_s]
            colors = ["#2b5c8f", "#c0392b", "#27ae60"]

            bars = self.ax_calib.bar(cats, vals, yerr=stds, capsize=5, width=0.45, color=colors, edgecolor="#1c2833", alpha=0.88)
            for rect, val, sval in zip(bars, vals, stds):
                offset = sval + 4 if val >= 0 else -(sval + 6)
                va = 'bottom' if val >= 0 else 'top'
                self.ax_calib.text(rect.get_x() + rect.get_width() / 2, val + offset, f"{val:+.1f}±{sval:.1f}%", ha='center', va=va, fontsize=9, fontweight='bold')

            y_min = min(0, np.nanmin(np.array(vals) - np.array(stds)))
            y_max = max(0, np.nanmax(np.array(vals) + np.array(stds)))
            pad = max(12, (y_max - y_min) * 0.18)
            self.ax_calib.set_ylim(y_min - pad, y_max + pad)
            self.ax_calib.axhline(0, color='gray', linestyle='--', linewidth=0.8)

            def_title = "Calibrazione: Variazioni % Medie rispetto alla Baseline (μ ± σ)"
            def_xl = "Dimensione Cognitiva"
            def_yl = "Variazione % Media ± STD (%)"

        elif view_idx == 1:
            t_m = np.mean(c_data["time"]) if c_data["time"] else 0
            t_s = np.std(c_data["time"], ddof=1) if len(c_data["time"]) > 1 else 0

            bars = self.ax_calib.bar(["Tempo a maxConfidence == 1"], [t_m], yerr=[t_s], capsize=5, width=0.35, color="#8e44ad", edgecolor="#512e5f", alpha=0.88)
            self.ax_calib.text(bars[0].get_x() + bars[0].get_width() / 2, t_m + t_s + 0.1, f"{t_m:.2f} ± {t_s:.2f} s", ha='center', va='bottom', fontsize=9, fontweight='bold')
            self.ax_calib.set_ylim(0, (t_m + t_s) * 1.3 if (t_m + t_s) > 0 else 5)

            def_title = "Calibrazione: Tempo Medio per Ottenere maxConfidence == 1 (μ ± σ)"
            def_xl = "Evento"
            def_yl = "Tempo di Latenza (s)"

        else:
            s_m = np.mean(c_data["succ"]) if c_data["succ"] else 0
            s_s = np.std(c_data["succ"], ddof=1) if len(c_data["succ"]) > 1 else 0

            bars = self.ax_calib.bar(["Prove con maxConfidence == 1"], [s_m], yerr=[s_s], capsize=5, width=0.35, color="#2980b9", edgecolor="#1b4f72", alpha=0.88)
            self.ax_calib.text(bars[0].get_x() + bars[0].get_width() / 2, s_m + s_s + 0.2, f"{s_m:.1f} ± {s_s:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
            self.ax_calib.set_ylim(0, (s_m + s_s) * 1.3 if (s_m + s_s) > 0 else 10)

            def_title = "Calibrazione: Numero Medio di Prove con maxConfidence == 1 (μ ± σ)"
            def_xl = "Esito Calibrazione"
            def_yl = "Numero di Prove Riuscite"

        self.ax_calib.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        self.ax_calib.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        self.ax_calib.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        self.ax_calib.grid(axis='y', linestyle=':', alpha=0.6)

        self.entry_calib_title.delete(0, 'end')
        self.entry_calib_title.insert(0, def_title)
        self.entry_calib_xlabel.delete(0, 'end')
        self.entry_calib_xlabel.insert(0, def_xl)
        self.entry_calib_ylabel.delete(0, 'end')
        self.entry_calib_ylabel.insert(0, def_yl)

        self.fig_calib.tight_layout()
        self.canvas_calib.draw()

    def _apply_calib_labels(self):
        self.ax_calib.set_title(self.entry_calib_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_calib.set_xlabel(self.entry_calib_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_calib.set_ylabel(self.entry_calib_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_calib.tight_layout()
        self.canvas_calib.draw()
        self.lbl_calib_status.config(text="✓ Testi del grafico aggiornati!")
        self.root.after(3000, lambda: self.lbl_calib_status.config(text=""))

    # -------------------------------------------------------------------------
    # TAB 3: VISE CHALLENGE
    # -------------------------------------------------------------------------
    def _init_vise_tab(self):
        ctrl_frame = ttk.Frame(self.tab_vise)
        ctrl_frame.pack(fill='x', padx=10, pady=6)

        cond_list = list(self.data["visechallenge"].keys())
        disp_conds = [c.replace("visechallenge_", "Vise Challenge ").title() for c in cond_list] if cond_list else ["Nessuna Condizione"]

        ttk.Label(ctrl_frame, text="Condizione:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_vise_cond = ttk.Combobox(ctrl_frame, state="readonly", width=18, font=("Arial", 10), values=disp_conds)
        self.combo_vise_cond.current(0)
        self.combo_vise_cond.pack(side='left', padx=(0, 16))
        self.combo_vise_cond.bind("<<ComboboxSelected>>", lambda e: self._render_vise_plot())

        ttk.Label(ctrl_frame, text="Visualizzazione:", font=("Arial", 10, "bold")).pack(side='left', padx=(0, 4))
        self.combo_vise_view = ttk.Combobox(
            ctrl_frame, state="readonly", width=46, font=("Arial", 10),
            values=[
                "Globale: Variazioni Cognitive % (CL, CS, AT)",
                "Globale: Selezioni (Corrette vs Sbagliate)",
                "Globale: Tempo Medio Azioni (s)",
                "Globale: Intervallo tra 2 Selezioni Corrette (s)",
                "Per Azione: Variazioni Cognitive % (Barre Verticali)",
                "Per Azione: Intervallo tra 2 Selezioni Corrette (s) (Barre Verticali)"
            ]
        )
        self.combo_vise_view.current(0)
        self.combo_vise_view.pack(side='left', padx=6)
        self.combo_vise_view.bind("<<ComboboxSelected>>", lambda e: self._render_vise_plot())

        plot_frame = ttk.Frame(self.tab_vise)
        plot_frame.pack(fill='both', expand=True, padx=10, pady=4)

        self.fig_vise = Figure(figsize=(10, 5), dpi=100)
        self.ax_vise = self.fig_vise.add_subplot(1, 1, 1)
        self.canvas_vise = FigureCanvasTkAgg(self.fig_vise, master=plot_frame)
        self.toolbar_vise = NavigationToolbar2Tk(self.canvas_vise, plot_frame)
        self.toolbar_vise.update()
        self.canvas_vise.get_tk_widget().pack(fill='both', expand=True)

        edit_frame = ttk.LabelFrame(self.tab_vise, text="Personalizzazione Testi ed Esportazione")
        edit_frame.pack(fill='x', padx=10, pady=6)

        row1 = ttk.Frame(edit_frame)
        row1.pack(fill='x', padx=6, pady=4)
        ttk.Label(row1, text="Titolo:").pack(side='left', padx=(0, 4))
        self.entry_vise_title = ttk.Entry(row1, width=52)
        self.entry_vise_title.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse X:").pack(side='left', padx=(0, 4))
        self.entry_vise_xlabel = ttk.Entry(row1, width=22)
        self.entry_vise_xlabel.pack(side='left', padx=(0, 12))

        ttk.Label(row1, text="Asse Y:").pack(side='left', padx=(0, 4))
        self.entry_vise_ylabel = ttk.Entry(row1, width=25)
        self.entry_vise_ylabel.pack(side='left', padx=(0, 12))

        ttk.Button(row1, text="Aggiorna Testi", command=self._apply_vise_labels).pack(side='left', padx=6)
        ttk.Button(row1, text="Esporta PDF", command=lambda: self._export_pdf(self.fig_vise, "vise_challenge")).pack(side='right', padx=6)

        self.lbl_vise_status = ttk.Label(edit_frame, text="", foreground="#27ae60", font=("Arial", 9))
        self.lbl_vise_status.pack(anchor='w', padx=8, pady=(0, 4))

        self._render_vise_plot()

    def _render_vise_plot(self):
        self.ax_vise.clear()
        cond_keys = list(self.data["visechallenge"].keys())
        if not cond_keys:
            self.ax_vise.text(0.5, 0.5, "Dati Vise Challenge non disponibili", ha='center', va='center')
            self.canvas_vise.draw()
            return

        cond_idx = self.combo_vise_cond.current()
        cond_key = cond_keys[cond_idx if 0 <= cond_idx < len(cond_keys) else 0]
        cond_label = cond_key.replace("visechallenge_", "Vise Challenge ").title()
        c_dict = self.data["visechallenge"][cond_key]

        view_idx = self.combo_vise_view.current()

        if view_idx == 0:
            cats = ["Cognitive Load", "Cognitive Stress", "Attention"]
            g = c_dict["global"]
            cl_m, cl_s = (np.mean(g["cl"]), np.std(g["cl"], ddof=1)) if len(g["cl"]) > 1 else (np.mean(g["cl"]) if g["cl"] else 0, 0)
            cs_m, cs_s = (np.mean(g["cs"]), np.std(g["cs"], ddof=1)) if len(g["cs"]) > 1 else (np.mean(g["cs"]) if g["cs"] else 0, 0)
            at_m, at_s = (np.mean(g["at"]), np.std(g["at"], ddof=1)) if len(g["at"]) > 1 else (np.mean(g["at"]) if g["at"] else 0, 0)

            vals = [cl_m, cs_m, at_m]
            stds = [cl_s, cs_s, at_s]
            colors = ["#2b5c8f", "#c0392b", "#27ae60"]

            bars = self.ax_vise.bar(cats, vals, yerr=stds, capsize=5, width=0.45, color=colors, edgecolor="#1c2833", alpha=0.88)
            for rect, val, sval in zip(bars, vals, stds):
                offset = sval + 4 if val >= 0 else -(sval + 6)
                va = 'bottom' if val >= 0 else 'top'
                self.ax_vise.text(rect.get_x() + rect.get_width() / 2, val + offset, f"{val:+.1f}±{sval:.1f}%", ha='center', va=va, fontsize=9, fontweight='bold')

            y_min = min(0, np.nanmin(np.array(vals) - np.array(stds)))
            y_max = max(0, np.nanmax(np.array(vals) + np.array(stds)))
            pad = max(12, (y_max - y_min) * 0.18)
            self.ax_vise.set_ylim(y_min - pad, y_max + pad)
            self.ax_vise.axhline(0, color='gray', linestyle='--', linewidth=0.8)

            def_title = f"{cond_label} (Globale): Variazioni % Medie rispetto alla Baseline (μ ± σ)"
            def_xl = "Dimensione Cognitiva"
            def_yl = "Variazione % Media ± STD (%)"

        elif view_idx == 1:
            g = c_dict["global"]
            c_m, c_s = (np.mean(g["corr"]), np.std(g["corr"], ddof=1)) if len(g["corr"]) > 1 else (np.mean(g["corr"]) if g["corr"] else 0, 0)
            w_m, w_s = (np.mean(g["wrong"]), np.std(g["wrong"], ddof=1)) if len(g["wrong"]) > 1 else (np.mean(g["wrong"]) if g["wrong"] else 0, 0)

            cats = ["Selezioni Corrette", "Selezioni Sbagliate"]
            vals = [c_m, w_m]
            stds = [c_s, w_s]
            bars = self.ax_vise.bar(cats, vals, yerr=stds, capsize=5, width=0.45, color=["#27ae60", "#c0392b"], edgecolor="#1c2833", alpha=0.88)
            for rect, val, sval in zip(bars, vals, stds):
                self.ax_vise.text(rect.get_x() + rect.get_width() / 2, val + sval + 0.3, f"{val:.1f} ± {sval:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
            self.ax_vise.set_ylim(0, max(vals) * 1.35 if max(vals) > 0 else 10)

            def_title = f"{cond_label} (Globale): Numero Medio di Selezioni Corrette vs Sbagliate (μ ± σ)"
            def_xl = "Tipo Selezione"
            def_yl = "Numero Selezioni"

        elif view_idx == 2:
            g = c_dict["global"]
            d_m, d_s = (np.mean(g["dur"]), np.std(g["dur"], ddof=1)) if len(g["dur"]) > 1 else (np.mean(g["dur"]) if g["dur"] else 0, 0)

            bars = self.ax_vise.bar(["Durata Media Azioni"], [d_m], yerr=[d_s], capsize=5, width=0.35, color="#34495e", edgecolor="#1c2833", alpha=0.88)
            self.ax_vise.text(bars[0].get_x() + bars[0].get_width() / 2, d_m + d_s + 0.3, f"{d_m:.2f} ± {d_s:.2f} s", ha='center', va='bottom', fontsize=9, fontweight='bold')
            self.ax_vise.set_ylim(0, (d_m + d_s) * 1.3 if (d_m + d_s) > 0 else 20)

            def_title = f"{cond_label} (Globale): Tempo Medio di Completamento Azioni (μ ± σ)"
            def_xl = "Parametro"
            def_yl = "Tempo (s)"

        elif view_idx == 3:
            g = c_dict["global"]
            i_m, i_s = (np.mean(g["int"]), np.std(g["int"], ddof=1)) if len(g["int"]) > 1 else (np.mean(g["int"]) if g["int"] else 0, 0)

            bars = self.ax_vise.bar(["Intervallo tra Selezioni Corrette"], [i_m], yerr=[i_s], capsize=5, width=0.35, color="#16a085", edgecolor="#0e6251", alpha=0.88)
            self.ax_vise.text(bars[0].get_x() + bars[0].get_width() / 2, i_m + i_s + 0.1, f"{i_m:.2f} ± {i_s:.2f} s", ha='center', va='bottom', fontsize=9, fontweight='bold')
            self.ax_vise.set_ylim(0, (i_m + i_s) * 1.3 if (i_m + i_s) > 0 else 10)

            def_title = f"{cond_label} (Globale): Tempo Medio tra 2 Selezioni Corrette (μ ± σ)"
            def_xl = "Parametro"
            def_yl = "Intervallo di Tempo (s)"

        elif view_idx == 4:
            act_names = list(c_dict["actions"].keys())
            if not act_names:
                self.ax_vise.text(0.5, 0.5, "Nessuna azione trovata per questa condizione", ha='center', va='center')
                self.canvas_vise.draw()
                return

            cl_m = [np.mean(c_dict["actions"][a]["cl"]) if c_dict["actions"][a]["cl"] else 0 for a in act_names]
            cl_s = [np.std(c_dict["actions"][a]["cl"], ddof=1) if len(c_dict["actions"][a]["cl"]) > 1 else 0 for a in act_names]
            cs_m = [np.mean(c_dict["actions"][a]["cs"]) if c_dict["actions"][a]["cs"] else 0 for a in act_names]
            cs_s = [np.std(c_dict["actions"][a]["cs"], ddof=1) if len(c_dict["actions"][a]["cs"]) > 1 else 0 for a in act_names]
            at_m = [np.mean(c_dict["actions"][a]["at"]) if c_dict["actions"][a]["at"] else 0 for a in act_names]
            at_s = [np.std(c_dict["actions"][a]["at"], ddof=1) if len(c_dict["actions"][a]["at"]) > 1 else 0 for a in act_names]

            x = np.arange(len(act_names))
            w = 0.25
            b1 = self.ax_vise.bar(x - w, cl_m, yerr=cl_s, width=w, capsize=4, label="Cognitive Load", color="#2b5c8f", edgecolor="#1a365d", alpha=0.88)
            b2 = self.ax_vise.bar(x, cs_m, yerr=cs_s, width=w, capsize=4, label="Cognitive Stress", color="#c0392b", edgecolor="#78281f", alpha=0.88)
            b3 = self.ax_vise.bar(x + w, at_m, yerr=at_s, width=w, capsize=4, label="Attention", color="#27ae60", edgecolor="#196f3d", alpha=0.88)

            for b_list, m_list, s_list in [(b1, cl_m, cl_s), (b2, cs_m, cs_s), (b3, at_m, at_s)]:
                for rect, val, sval in zip(b_list, m_list, s_list):
                    offset = sval + 4 if val >= 0 else -(sval + 6)
                    va = 'bottom' if val >= 0 else 'top'
                    self.ax_vise.text(rect.get_x() + rect.get_width() / 2, val + offset, f"{val:+.1f}±{sval:.1f}%", ha='center', va=va, fontsize=8, fontweight='bold')

            all_vals = cl_m + cs_m + at_m
            all_stds = cl_s + cs_s + at_s
            y_min = min(0, np.nanmin(np.array(all_vals) - np.array(all_stds)))
            y_max = max(0, np.nanmax(np.array(all_vals) + np.array(all_stds)))
            pad = max(12, (y_max - y_min) * 0.18)
            self.ax_vise.set_ylim(y_min - pad, y_max + pad)
            self.ax_vise.set_xticks(x)
            self.ax_vise.set_xticklabels(act_names, fontsize=9, fontweight='bold')
            self.ax_vise.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            self.ax_vise.legend(loc="upper right", framealpha=0.9)

            def_title = f"{cond_label} (Per Azione): Variazioni % Medie di Cognitive Load, Stress e Attention (μ ± σ)"
            def_xl = "Azione"
            def_yl = "Variazione % Media ± STD (%)"

        else:
            act_names = list(c_dict["actions"].keys())
            if not act_names:
                self.ax_vise.text(0.5, 0.5, "Nessuna azione trovata per questa condizione", ha='center', va='center')
                self.canvas_vise.draw()
                return

            int_m = [np.mean(c_dict["actions"][a]["int"]) if c_dict["actions"][a]["int"] else 0 for a in act_names]
            int_s = [np.std(c_dict["actions"][a]["int"], ddof=1) if len(c_dict["actions"][a]["int"]) > 1 else 0 for a in act_names]

            action_palette = ["#2980b9", "#8e44ad", "#d35400", "#16a085", "#2c3e50", "#e74c3c", "#f39c12"]
            colors = [action_palette[i % len(action_palette)] for i in range(len(act_names))]

            x = np.arange(len(act_names))
            bars = self.ax_vise.bar(x, int_m, yerr=int_s, width=0.5, capsize=5, color=colors, edgecolor="#1c2833", alpha=0.9)
            for rect, val, sval in zip(bars, int_m, int_s):
                self.ax_vise.text(rect.get_x() + rect.get_width() / 2, val + sval + 0.1, f"{val:.2f} ± {sval:.2f} s", ha='center', va='bottom', fontsize=9, fontweight='bold')

            all_high = [v + s for v, s in zip(int_m, int_s)]
            self.ax_vise.set_ylim(0, max(all_high) * 1.3 if all_high else 10)
            self.ax_vise.set_xticks(x)
            self.ax_vise.set_xticklabels(act_names, fontsize=9, fontweight='bold')

            def_title = f"{cond_label} (Per Azione): Intervallo Medio tra Selezioni Corrette (μ ± σ)"
            def_xl = "Azione"
            def_yl = "Intervallo di Tempo (s)"

        self.ax_vise.set_title(def_title, fontsize=11, fontweight="bold", pad=12)
        self.ax_vise.set_xlabel(def_xl, fontsize=10, fontweight="bold")
        self.ax_vise.set_ylabel(def_yl, fontsize=10, fontweight="bold")
        self.ax_vise.grid(axis='y', linestyle=':', alpha=0.6)

        self.entry_vise_title.delete(0, 'end')
        self.entry_vise_title.insert(0, def_title)
        self.entry_vise_xlabel.delete(0, 'end')
        self.entry_vise_xlabel.insert(0, def_xl)
        self.entry_vise_ylabel.delete(0, 'end')
        self.entry_vise_ylabel.insert(0, def_yl)

        self.fig_vise.tight_layout()
        self.canvas_vise.draw()

    def _apply_vise_labels(self):
        self.ax_vise.set_title(self.entry_vise_title.get(), fontsize=11, fontweight="bold", pad=12)
        self.ax_vise.set_xlabel(self.entry_vise_xlabel.get(), fontsize=10, fontweight="bold")
        self.ax_vise.set_ylabel(self.entry_vise_ylabel.get(), fontsize=10, fontweight="bold")
        self.fig_vise.tight_layout()
        self.canvas_vise.draw()
        self.lbl_vise_status.config(text="✓ Testi del grafico aggiornati!")
        self.root.after(3000, lambda: self.lbl_vise_status.config(text=""))

    def _export_pdf(self, fig, prefix):
        default_name = f"plot_summary_{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_dir = Path(os.getcwd()) / "RESULTS" / "plots_summary"
        out_dir.mkdir(parents=True, exist_ok=True)
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Salva Grafico come PDF",
            initialdir=str(out_dir),
            initialfile=default_name,
            filetypes=[("PDF Document", "*.pdf"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                fig.savefig(file_path, format="pdf", bbox_inches="tight")
                print(f"[OK] Grafico PDF salvato con successo in: {file_path}")
                if prefix == "task_cognitivi":
                    self.lbl_tasks_status.config(text=f"✓ Esportato in: {os.path.basename(file_path)}")
                elif prefix == "calibrazione":
                    self.lbl_calib_status.config(text=f"✓ Esportato in: {os.path.basename(file_path)}")
                else:
                    self.lbl_vise_status.config(text=f"✓ Esportato in: {os.path.basename(file_path)}")
            except Exception as e:
                print(f"[ERROR] Impossibile salvare PDF: {e}")


def run_summary_plots():
    """
    Entrypoint to load group-level summary data and launch SummaryPlotsApp.
    """
    print("\n[INFO] Caricamento ed elaborazione dati riassuntivi per i plot globali...")
    data = SummaryPlotter.load_summary_data()
    if not data or not data["subjects"]:
        print("[WARNING] Nessun dato disponibile per generare i plot riassuntivi.")
        return

    print(f"[INFO] Trovati {len(data['subjects'])} soggetti. Apertura interfaccia grafica...")
    app = SummaryPlotsApp(data)
    app.root.mainloop()
