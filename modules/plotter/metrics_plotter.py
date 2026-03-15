from . import *
from .utils import *
from .utils import _draw_threshold_lines, _annotate_stat, _variation_unit_label


class MetricPlotter:
    def __init__(self, save_dir=None, base_dir=None, bl_bp_stats=None, bl_ratio_stats=None):
        self.save_dir      = save_dir if save_dir else os.path.join('PLOTS', 'metric_plots')
        self.base_dir      = base_dir
        self.bl_bp_stats   = bl_bp_stats   or {}
        self.bl_ratio_stats = bl_ratio_stats or {}
        os.makedirs(self.save_dir, exist_ok=True)

    def _get_metric_config(self, metric_type, task_name=None):
        metric_labels = {
            'stress': 'Stress',
            'att':    'Attention',
            'load':   'Cognitive Load',
        }
        base_label = metric_labels.get(metric_type, metric_type.upper())
        full_label = f"{base_label} ({task_name.capitalize()} Task)" if task_name else base_label

        metrics_setup = {
            'stress': {'label': full_label, 'bands': ['betaH', 'alpha'], 'ratios': ['bar']},
            'att':    {'label': full_label, 'bands': ['betaL'],          'ratios': ['ei']},
            'load':   {'label': full_label, 'bands': ['theta'],          'ratios': ['tli']},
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
        }

    # ------------------------------------------------------------------
    # Metodo principale
    # ------------------------------------------------------------------

    def plot_metrics(self, algo_df, emo_df, metric_type,
                     deepattnet_df=None, prob_map=None, test_res=None,
                     classifications=None, task_name=None, show_eq=False):
        """
        Args:
            show_eq: Se True, mostra le box di qualità EEG. Default: False
        """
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

        self._plot_ratio_variations(ax1, algo_df, x_calc, cfg)
        self._plot_band_variations(ax2, algo_df, x_calc, cfg)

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
                cfg.get('col_emo'), x_calc, t_min, t_max, t_offset)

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

    def _plot_ratio_variations(self, ax, df, x, cfg, metric_stats=None):
        ratios          = cfg.get('ratios', [])
        colors          = ['seagreen', 'deepskyblue', 'coral', 'dodgerblue',
                           'mediumpurple', 'darkorange']
        # IQR baseline: usato come unità di scala per le soglie threshold
        first_ratio       = ratios[0] if ratios else None

        plot_scale = getattr(cst, 'PLOT_SCALE', 'percent')
        col_suffix = '_robust' if plot_scale == 'rscale' else ''

        for i, ratio in enumerate(ratios):
            col_avg = f"variations.ratio.{ratio}.avg{col_suffix}"
            if col_avg in df.columns:
                ax.plot(x, df[col_avg], label=f"AVG {ratio.upper()}",
                        color=colors[i % len(colors)], alpha=0.9, linewidth=2.0)

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.6,
                   label='Baseline (mediana)')
        # rscale: soglie = LEVEL_THRESHOLDS diretti (già in unità IQR)
        # percent: soglie = LEVEL_THRESHOLDS × IQR_baseline (conversione in _draw_threshold_lines)
        col_avg = f"variations.ratio.{first_ratio}.avg" if first_ratio else None
        series = df[col_avg] if col_avg and col_avg in df.columns else None
        _draw_threshold_lines(ax, metric_key=first_ratio, series=series)
        # Annotazioni statistiche (avg — canale rappresentativo per i ratio)
        if metric_stats:
            for y_off, ratio in enumerate(ratios):
                res = metric_stats.get('ratio', {}).get(ratio, {}).get('avg', {})
                if res and res.get('stars'):
                    _annotate_stat(ax, stars=res['stars'], cohens_d=res.get('cohens_d'),
                                   n_eff=res.get('n_effective', 0),
                                   label=f"{ratio.upper()} avg",
                                   y_frac=0.97 - y_off * 0.10)

        ax.set_ylabel(_variation_unit_label('ratio'))
        ax.legend(loc='upper right', ncol=2, fontsize='small')

    # ------------------------------------------------------------------
    # Band power variations (ax2)
    # ------------------------------------------------------------------

    def _plot_band_variations(self, ax, df, x, cfg, metric_stats=None):
        bands            = cfg.get('bands', [])
        colors           = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71',
                            '#9b59b6', '#f39c12', '#1abc9c', '#e91e63']
        # IQR baseline: usato come unità di scala per le soglie threshold
        first_band        = bands[0] if bands else None

        plot_scale = getattr(cst, 'PLOT_SCALE', 'percent')
        col_suffix = '_robust' if plot_scale == 'rscale' else ''

        for i, band in enumerate(bands):
            for j, ch in enumerate(['T7', 'T8']):
                col_name = f"variations.bp.{band}.{ch}{col_suffix}"
                if col_name in df.columns:
                    color = colors[(i * 2 + j) % len(colors)]
                    ax.plot(x, df[col_name], label=f"{band.upper()} {ch}",
                            color=color, alpha=0.8)

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.6,
                   label='Baseline (mediana)')
        # Media T7+T8 per la banda principale come serie rappresentativa
        col_t7 = f"variations.bp.{first_band}.T7" if first_band else None
        col_t8 = f"variations.bp.{first_band}.T8" if first_band else None
        if col_t7 and col_t7 in df.columns and col_t8 and col_t8 in df.columns:
            series = (df[col_t7] + df[col_t8]) / 2
        elif col_t7 and col_t7 in df.columns:
            series = df[col_t7]
        else:
            series = None
        _draw_threshold_lines(ax, metric_key=first_band, series=series)

        # Annotazioni statistiche per ogni banda (T7 e T8)
        if metric_stats:
            y_off = 0
            for band in bands:
                for ch in ['T7', 'T8']:
                    res = metric_stats.get('bp', {}).get(band, {}).get(ch, {})
                    if res and res.get('stars'):
                        _annotate_stat(ax, stars=res['stars'], cohens_d=res.get('cohens_d'),
                                       n_eff=res.get('n_effective', 0),
                                       label=f"{band.upper()} {ch}",
                                       y_frac=0.97 - y_off * 0.10)
                        y_off += 1

        ax.set_ylabel(_variation_unit_label('bp'))
        ax.legend(loc='upper right', ncol=2, fontsize='small')


    # ------------------------------------------------------------------
    # Summary dashboard
    # ------------------------------------------------------------------

    def plot_summary_dashboard(self, task_data_dict, emo_df, test_res=None, show_eq=False):
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))

        summary_cfg = {
            'stroop': {'color': 'red', 'type': 'stress', 'title': 'Stress'},
            'sart': {'color': 'blue', 'type': 'att', 'title': 'Attention'},
            'arithmetic': {'color': 'green', 'type': 'load', 'title': 'Cognitive Load'},
        }

        deepattnet_axes = []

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

            self._plot_summary_ratios(ax_left, algo_df, x, cfg, info['color'], info['title'])

            if emo_df is not None and not emo_df.empty:
                self._apply_overlays([ax_left, ax_right], emo_df, test_res,
                                     t_min, t_max, t_offset, show_eq=show_eq)

            ax_left.set_xlim(x_min_rel, x_max_rel)

            classifications = data.get('classifications')
            if classifications:
                self._plot_cognitive_levels(ax_right, classifications, info['type'])

                if emo_df is not None and not emo_df.empty:
                    col_emo = cfg.get('col_emo')
                    if col_emo and col_emo in emo_df.columns:
                        ax_right_twin = ax_right.twinx()
                        self._plot_emotiv_pred(ax_right_twin, emo_df, col_emo,
                                               t_min, t_max, t_offset)
                        ax_right_twin.set_ylabel("Emotiv Scaled [0–1]", color='black')
                        ax_right_twin.set_xlim(x_min_rel, x_max_rel)
            else:
                self._populate_validation_axis(
                    ax_right, data.get('network_df'), emo_df, data.get('prob_map'),
                    cfg.get('col_emo'), x, t_min, t_max, t_offset)

                if data.get('network_df') is not None:
                    deepattnet_axes.append((ax_right, len(data.get('prob_map', {})) or 3))

            if emo_df is not None and not emo_df.empty:
                self._apply_overlays([ax_right], emo_df, test_res,
                                     t_min, t_max, t_offset, show_eq=show_eq)

            ax_right.set_xlim(x_min_rel, x_max_rel)

            # Titoli
            ax_left.set_title(f"{info['title']} — Ratio & Band Variations",
                              loc='left', fontsize=10)
            ax_right.set_title(f"{info['title']} — Emotiv / Rete Neurale",
                               loc='left', fontsize=10)

            # ============================================================
            # FORMATTAZIONE ASSI X: 8 tick
            # Label SOLO per riga in basso (i == 2 = Cognitive Load)
            # ============================================================
            show_label = (i == 2)  # True solo per ultima riga

            for ax in [ax_left, ax_right]:
                self._format_xaxis(ax, num_ticks=8, show_label=show_label)

                # Padding
                y_min, y_max = ax.get_ylim()
                y_range = y_max - y_min
                if y_range > 0:
                    y_margin = y_range * 0.1
                    ax.set_ylim(y_min - y_margin, y_max + y_margin)

                x_min, x_max = ax.get_xlim()
                x_range = x_max - x_min
                if x_range > 0:
                    x_margin = x_range * 0.01
                    ax.set_xlim(x_min - x_margin, x_max + x_margin)

        plt.suptitle("Multi-Task Performance Summary", fontsize=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])

        # Fix ylim Rete Neurale
        for ax, n_levels in deepattnet_axes:
            y_min_fixed = -0.5
            y_max_fixed = n_levels - 0.5
            ax.set_ylim(y_min_fixed, y_max_fixed)
            ax.autoscale(enable=False, axis='y')
            ax.margins(y=0)

        plt.savefig(os.path.join(self.save_dir, "summary_dashboard.png"), dpi=300)
        plt.show()

    def _plot_summary_ratios(self, ax, df, x, cfg, main_color, metric_title):
        """
        FIX #2 — ylabel con unità corretta, label bande visibili in legenda,
        titolo descrittivo con nome metrica.
        Rispetta PLOT_SCALE per la scelta delle colonne (% change vs robust IQR).
        """

        ratio_name = cfg['ratios'][0] if cfg['ratios'] else ""
        col_ratio  = f"variations.ratio.{ratio_name}"

        if col_ratio in df.columns:
            ax.plot(x, df[col_ratio], color=main_color, linewidth=2,
                    label=f"{ratio_name.upper()} avg")

        # Bande: visibili con label e colori distinti
        band_colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']
        for bi, band in enumerate(cfg.get('bands', [])):
            for ci, ch in enumerate(['T7', 'T8']):
                col_band = f"variations.bp.{band}.{ch}"
                if col_band in df.columns:
                    color = band_colors[(bi * 2 + ci) % len(band_colors)]
                    ax.plot(x, df[col_band], color=color, linestyle='--',
                            alpha=0.5, linewidth=0.9,
                            label=f"{band.upper()} {ch}")

        ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
        # FIX #2 — unità corretta per tipo dato misto (ratio + bp)
        # Il ratio principale è sull'asse sinistro → usa unità ratio
        ax.set_ylabel(_variation_unit_label('ratio'))
        ax.set_title(f"{metric_title} — Ratio & Band Variations", loc='left')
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
                                  col_emo, x_calc, t_min, t_max, t_offset):
        has_deep = deepattnet_df is not None and not deepattnet_df.empty
        has_emo = (emo_df is not None and not emo_df.empty and
                   col_emo and col_emo in emo_df.columns)

        if not has_deep and not has_emo:
            self._plot_text_center(ax, "No data loaded.")
            return

        # Calcola limiti comuni
        x_min_rel = x_calc.min()
        x_max_rel = x_calc.max()

        ax_twin = None
        if has_deep:
            ax_twin = self._plot_network_pred(ax, deepattnet_df, prob_map, x_calc)
            if ax_twin:
                ax_twin.set_xlim(x_min_rel, x_max_rel)  # FIX: Twin axis

        if has_emo:
            target_ax = ax_twin if ax_twin else ax
            self._plot_emotiv_pred(target_ax, emo_df, col_emo, t_min, t_max, t_offset)
            target_ax.set_xlim(x_min_rel, x_max_rel)  # FIX: Emotiv axis

        # FIX: Forza xlim anche sull'asse principale
        ax.set_xlim(x_min_rel, x_max_rel)

        if ax_twin is not None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_twin.get_legend_handles_labels()
            ax_twin.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small', ncol=2)
        else:
            ax.legend(loc='upper left', fontsize='small')

    def _plot_network_pred(self, ax, deep_df, prob_map, x_reference):
        rel_min, rel_max = x_reference.min(), x_reference.max()

        level_order = list(prob_map.keys())

        # ============================================================
        # COSTRUISCI TIMELINE CON RISOLUZIONE ALTA (0.1s o 0.01s)
        # ============================================================
        RESOLUTION = 0.01  # 100ms di risoluzione (o usa 0.01 per 10ms)

        # Calcola numero di bin
        duration = rel_max - rel_min
        num_bins = int(np.ceil(duration / RESOLUTION))

        timeline_probs = np.zeros((num_bins, len(level_order)))
        counts = np.zeros(num_bins)

        # Riempi timeline
        for _, row in deep_df.iterrows():
            # Skippa finestre completamente fuori dal range
            if row['end_t'] < rel_min or row['start_t'] > rel_max:
                continue

            # Taglia agli estremi
            s_abs = max(row['start_t'], rel_min)
            e_abs = min(row['end_t'], rel_max)

            # Converti in indici bin (relativi a rel_min)
            s_idx = int(np.floor((s_abs - rel_min) / RESOLUTION))
            e_idx = int(np.ceil((e_abs - rel_min) / RESOLUTION))

            # Clamp agli estremi dell'array
            s_idx = max(0, s_idx)
            e_idx = min(num_bins, e_idx)

            if s_idx >= num_bins or e_idx <= 0:
                continue

            for i, col_name in enumerate(prob_map.values()):
                timeline_probs[s_idx:e_idx, i] += row.get(col_name, 0)
            counts[s_idx:e_idx] += 1

        counts[counts == 0] = 1
        avg_probs = timeline_probs / counts[:, np.newaxis]
        winning_class_idx = np.argmax(avg_probs, axis=1)

        # ============================================================
        # ASSE TEMPORALE (parte da rel_min con step RESOLUTION)
        # ============================================================
        t_axis = np.linspace(rel_min, rel_min + num_bins * RESOLUTION, num_bins)

        # ============================================================
        # PLOT
        # ============================================================
        ax_probs = ax.twinx()
        colors = ['#1f77b4', '#ff7f0e', '#d62728', '#2ca02c', '#9467bd']

        for i, level in enumerate(level_order):
            ax_probs.plot(t_axis, avg_probs[:, i],
                          label=f'NN-{level}', color=colors[i % len(colors)],
                          linewidth=1, alpha=0.3, linestyle='--')

        ax.step(t_axis, winning_class_idx,
                where='post', color='gray', label='NN-Class', zorder=1, linewidth=1.5)

        # ============================================================
        # LIMITI ESATTI
        # ============================================================
        ax.set_xlim(rel_min, rel_max)
        ax_probs.set_xlim(rel_min, rel_max)

        ax.set_yticks(range(len(level_order)))
        ax.set_yticklabels(level_order, fontsize=8)
        ax.set_ylabel('Rete Neurale — Classe')
        ax.set_ylim(-0.5, len(level_order) - 0.5)
        ax_probs.set_ylabel('Rete Neurale — Prob.', color='gray')

        # ============================================================
        # DEBUG
        # ============================================================
        print(f"\n[ReteNeurale] Range: [{rel_min:.2f}, {rel_max:.2f}]s")
        print(f"[ReteNeurale] Resolution: {RESOLUTION}s, Bins: {num_bins}")
        print(f"[ReteNeurale] t_axis: [{t_axis[0]:.2f}, {t_axis[-1]:.2f}]s")
        print(f"[ReteNeurale] Primo dato: t={t_axis[0]:.2f}s, classe={level_order[winning_class_idx[0]]}")
        print(f"[ReteNeurale] Ultimo dato: t={t_axis[-1]:.2f}s, classe={level_order[winning_class_idx[-1]]}\n")

        return ax_probs

    def _plot_emotiv_pred(self, ax, raw_df, col_emo, t_min, t_max, t_offset):
        raw_crop = raw_df.loc[
            (raw_df['Timestamp'] >= t_min) & (raw_df['Timestamp'] <= t_max)
            ].copy()

        if raw_crop.empty:
            print(f"  ⚠️  WARNING: Emotiv crop empty for [{t_min}, {t_max}]")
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
            ax.plot(t_rel, raw_crop[col_emo],
                    label=f"Emotiv: {col_emo}", color='black', linewidth=1.5)

            # VERIFICA: Check range temporale
            print(f"  Emotiv plotted range: [{t_rel.min():.2f}, {t_rel.max():.2f}]")

            if not ax.get_ylabel():
                ax.set_ylabel("Emotiv Scaled [0–1]")

        ax.set_ylim(0, 1)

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

        intervals, prev_t, current_start = [], None, None
        sample_interval = 0.5
        for _, row in df_bad.iterrows():
            t_rel, quality = row['t_rel'], row[col_eq]
            if prev_t is None or (t_rel - prev_t) > sample_interval * 1.5:
                if current_start is not None:
                    intervals.append((current_start, current_end, min_quality))
                current_start = t_rel - sample_interval / 2
                current_end   = t_rel + sample_interval / 2
                min_quality   = quality
            else:
                current_end = t_rel + sample_interval / 2
                min_quality = min(min_quality, quality)
            prev_t = t_rel
        if current_start is not None:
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
            # Skippa le risposte corrette
            if row.get('isCorrect', False):
                continue

            # Determina il colore in base al tipo di errore
            if row.get('isTimeout', False):
                color = 'blue'  # Missato/Timeout
            else:
                color = 'red'   # Sbagliato

            # Calcola l'intervallo temporale dell'evento
            onset_time = row.get('onsetTime', row.get('responseTime')) - t_offset
            response_time = row['responseTime'] - t_offset

            # Disegna la box dall'onset al response
            ax.axvspan(onset_time, response_time, alpha=0.2, color=color, zorder=0)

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

    def _finalize_and_save(self, fig, ax1, ax2, ax3, title, metric_type):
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
            y_min, y_max = ax.get_ylim()
            y_range = y_max - y_min
            if y_range > 0:
                y_margin = y_range * 0.1
                ax.set_ylim(y_min - y_margin, y_max + y_margin)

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
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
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

        plt.savefig(os.path.join(self.save_dir, f"{metric_type}_full.png"), dpi=300)
        plt.show()

    def _export_single_plots_as_image(self, ax1, ax2, ax3, fig, metric_type):
        pass