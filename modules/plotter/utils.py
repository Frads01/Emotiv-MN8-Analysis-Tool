from . import *
import glob


def _load_adaptive_thresholds(base_dir=None, task_name=None, metric_name=None) -> dict | None:
    """
    Carica il file soglie adattive.

    Modalita task-specific (preferita):
      <base_dir>/THRESHOLDS/<task>/adaptive_thresholds_<task>_<metric>.json

    Modalita legacy (fallback, solo se task/metric non specificati):
      <base_dir>/ANALYSIS_CORR/adaptive_thresholds_*.json

    Priorità file:
      1) adaptive_thresholds_quartile.json
      2) adaptive_thresholds_tukey.json
      3) qualsiasi altro adaptive_thresholds_*.json

    Se il file non esiste, ritorna None e il plotter userà i percentili
    della serie corrente come fallback.
    """
    if not base_dir:
        return None

    # 1) Task/metric specifico in THRESHOLDS
    if task_name and metric_name:
        t_name = str(task_name).strip().lower()
        m_name = str(metric_name).strip().lower()
        fpath = os.path.join(
            base_dir,
            'THRESHOLDS',
            t_name,
            f'adaptive_thresholds_{t_name}_{m_name}.json',
        )
        if os.path.isfile(fpath):
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print(f"[plotter] Soglie task-specific caricate: {os.path.basename(fpath)}")
                return data
            except Exception as e:
                print(f"[plotter] Errore caricamento {fpath}: {e}")
                return None
        return None

    # 2) Fallback legacy in ANALYSIS_CORR
    corr_dir = os.path.join(base_dir, 'ANALYSIS_CORR')
    if not os.path.isdir(corr_dir):
        return None

    candidates = [
        os.path.join(corr_dir, 'adaptive_thresholds_quartile.json'),
        os.path.join(corr_dir, 'adaptive_thresholds_tukey.json'),
    ]
    for p in glob.glob(os.path.join(corr_dir, 'adaptive_thresholds_*.json')):
        if p not in candidates:
            candidates.append(p)

    for full_path in candidates:
        if not os.path.isfile(full_path):
            continue
        try:
            with open(full_path, 'r') as f:
                data = json.load(f)
            print(f"[plotter] Soglie adattive caricate: {os.path.basename(full_path)} ({len(data)} metriche)")
            return data
        except Exception as e:
            print(f"[plotter] Errore caricamento {full_path}: {e}")

    return None


# ---------------------------------------------------------------------------
# Label contestuali per metrica
# ---------------------------------------------------------------------------
_METRIC_LEVEL_LABELS = {
    "tli":   ("Sotto baseline",       "Lieve riduzione",     "Baseline (neutro)", "Carico moderato",     "Carico elevato"),
    "ei":    ("Disengagement",        "Engagement ridotto",  "Baseline (neutro)", "Engagement moderato", "Alto engagement"),
    "bar":   ("Rilassamento marcato", "Sotto baseline",      "Baseline (neutro)", "Arousal moderato",    "Stress/Arousal alto"),
    "btr":   ("Fatica elevata",       "Fatica moderata",     "Baseline (neutro)", "Vigilanza moderata",  "Alta vigilanza"),
    "alpha": ("ERD marcato",          "ERD moderato",        "Baseline (neutro)", "ERS moderato",        "ERS marcato"),
    "theta": ("Sotto baseline",       "Lieve riduzione",     "Baseline (neutro)", "Attivazione moderata","Attivazione elevata"),
    "betah": ("Sotto baseline",       "Lieve riduzione",     "Baseline (neutro)", "Arousal moderato",    "Stress/Arousal alto"),
    "betal": ("Sotto baseline",       "Lieve riduzione",     "Baseline (neutro)", "Attenzione moderata", "Attenzione elevata"),
}
_DEFAULT_LEVEL_LABELS = ("Molto sotto BL", "Sotto baseline", "Baseline (neutro)", "Sopra baseline", "Molto sopra BL")


def _get_metric_labels(metric_key):
    if metric_key is None:
        return _DEFAULT_LEVEL_LABELS
    return _METRIC_LEVEL_LABELS.get(metric_key.lower(), _DEFAULT_LEVEL_LABELS)


def _entry_to_thresholds(entry: dict) -> list[float] | None:
    """Estrae le 4 soglie standard da una entry JSON già nella scala del grafico."""
    if not isinstance(entry, dict):
        return None
    required = ('low', 'mid_low', 'mid_high', 'high')
    if any(k not in entry for k in required):
        return None
    return [float(entry[k]) for k in required]


def _get_adaptive_thresh_vals(adaptive_thresholds: dict, metric_key: str) -> list[float] | None:
    """
    Cerca il metric_key nel dizionario delle soglie adattive e restituisce
    [low, mid_low, mid_high, high] nella stessa scala del file metrica.

    Strategia di lookup (in ordine):
      1. Chiave diretta  (es. 'bar', 'tli')
      2. Media T7+T8     (es. 'betaH' → 'betaH_T7' + 'betaH_T8')
      3. Solo T7 o T8 se l'altra manca
    """
    if not adaptive_thresholds or not metric_key:
        return None

    key_lower = metric_key.lower()

    # 1. Chiave diretta (es. ratio avg: 'bar', 'tli', 'ei')
    if key_lower in adaptive_thresholds:
        return _entry_to_thresholds(adaptive_thresholds[key_lower])

    # 2. Cerca versioni case-sensitive (la chiave JSON potrebbe essere 'betaH' vs 'betah')
    for k in adaptive_thresholds:
        if k.lower() == key_lower:
            return _entry_to_thresholds(adaptive_thresholds[k])

    # 3. Cerca {key}_T7 e {key}_T8 (per le bande per canale)
    t7_entry, t8_entry = None, None
    for k, v in adaptive_thresholds.items():
        kl = k.lower()
        if kl == f'{key_lower}_t7':
            t7_entry = v
        elif kl == f'{key_lower}_t8':
            t8_entry = v

    if t7_entry and t8_entry:
        t7_vals = _entry_to_thresholds(t7_entry)
        t8_vals = _entry_to_thresholds(t8_entry)
        if t7_vals is not None and t8_vals is not None:
            return [float((a + b) / 2.0) for a, b in zip(t7_vals, t8_vals)]
    elif t7_entry:
        return _entry_to_thresholds(t7_entry)
    elif t8_entry:
        return _entry_to_thresholds(t8_entry)

    return None


def _draw_threshold_lines(ax, metric_key=None, series=None, adaptive_thresholds=None, data_type='ratio'):
    """
    Disegna soglie di threshold sull'asse Y e aggiunge label contestuali
    sull'asse Y secondario (destra).

    Priorità soglie:
      1. adaptive_thresholds dict (da adaptive_thresholds_*.json del soggetto)
      2. Percentili P10/P25/P75/P90 della serie corrente (fallback)

    Label (asse destro):
      Letti da LEVEL_LABELS in CONSTANTS.py se definiti, altrimenti da
      _METRIC_LEVEL_LABELS per metrica specifica, altrimenti _DEFAULT_LEVEL_LABELS.
      Numero label deve essere len(soglie) + 1.
    """
    # --- Soglie ---
    thresh_vals = None

    # 1. Tenta soglie adattive da JSON soggetto
    if adaptive_thresholds is not None and metric_key:
        thresh_vals = _get_adaptive_thresh_vals(adaptive_thresholds, metric_key)

    # 2. Fallback: percentili della serie corrente
    if thresh_vals is None:
        if series is None or len(series.dropna()) < 4:
            return
        thresh_vals = [
            float(np.percentile(series.dropna(), 10)),
            float(np.percentile(series.dropna(), 25)),
            float(np.percentile(series.dropna(), 75)),
            float(np.percentile(series.dropna(), 90)),
        ]

    # Guard: non dovrebbe mai essere None qui, ma per sicurezza
    if thresh_vals is None:
        return
    thresh_vals_f: list[float] = [float(v) for v in thresh_vals]

    n_thresh = len(thresh_vals_f)

    # --- Label ---
    # Priorità: CONSTANTS.LEVEL_LABELS → _METRIC_LEVEL_LABELS → _DEFAULT_LEVEL_LABELS
    cst_labels = getattr(cst, 'LEVEL_LABELS', None)
    if cst_labels is not None and len(cst_labels) == n_thresh + 1:
        labels = list(cst_labels)
    else:
        fallback = _get_metric_labels(metric_key)
        if len(fallback) == n_thresh + 1:
            labels = list(fallback)
        else:
            # Genera label generici se il numero non torna
            labels = [f"L{i}" for i in range(n_thresh + 1)]

    # --- Colori (scala da blu a rosso, adattiva al numero di soglie) ---
    _palette = ["#2980b9", "#85c1e9", "#95a5a6", "#f39c12", "#e74c3c",
                "#8e44ad", "#16a085", "#d35400"]
    thresh_colors = _palette[:n_thresh]
    label_colors  = _palette[:n_thresh + 1]

    # --- Disegno linee soglia ---
    for y_val, color in zip(thresh_vals_f, thresh_colors):
        ax.axhline(y_val, color=color, linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)

    # --- Asse Y secondario con label posizionati al centro di ogni zona ---
    # Zona i = [thresh_vals[i-1], thresh_vals[i]]  (con bordi estesi per prima/ultima)
    extended = ([thresh_vals_f[0] - abs(thresh_vals_f[1] - thresh_vals_f[0]) * 0.6]
                + list(thresh_vals_f)
                + [thresh_vals_f[-1] + abs(thresh_vals_f[-1] - thresh_vals_f[-2]) * 0.6])
    tick_positions = [(extended[i] + extended[i + 1]) / 2 for i in range(len(extended) - 1)]

    ax_r = ax.secondary_yaxis("right")
    ax_r.set_yticks(tick_positions)
    ax_r.set_yticklabels(labels, fontsize=7.5)
    for tick, color in zip(ax_r.get_yticklabels(), label_colors):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax_r.set_ylim(ax.get_ylim())

    def _sync(_):
        ax_r.set_ylim(ax.get_ylim())
        try:
            ax.figure.canvas.draw_idle()
        except Exception:
            pass
    ax.callbacks.connect("ylim_changed", _sync)


def _annotate_stat(ax, stars, cohens_d, n_eff, label, y_frac=0.97):
    """Annotazione statistica compatta: 'TLI avg: * | d=+0.62 (medium) | N=45'"""
    if stars == "ns" and (cohens_d is None or (isinstance(cohens_d, float) and (np.isnan(cohens_d) or abs(cohens_d) < 0.2))):
        return
    d_label = ""
    if cohens_d is not None and isinstance(cohens_d, float) and not np.isnan(cohens_d):
        for thr, lbl in [(0.2,"negligible"),(0.5,"small"),(0.8,"medium"),(float("inf"),"large")]:
            if abs(cohens_d) < thr:
                d_label = lbl
                break
        d_label = f"d={cohens_d:+.2f} ({d_label})"
    parts = [p for p in [stars, d_label, f"N={n_eff}"] if p]
    text  = f"{label}: {chr(124).join(parts)}"
    is_sig = stars != "ns"
    ax.text(0.01, y_frac, text,
            transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
            color="#c0392b" if is_sig else "#7f8c8d",
            fontweight="bold" if is_sig else "normal",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.75, edgecolor="none"),
            zorder=5)


def _setup_ax(ax, title, ylabel, xlabel='Time (s)', x_data=None, y_data=None):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if y_data is not None:
        y_min, y_max = np.nanmin(y_data), np.nanmax(y_data)
        y_range = y_max - y_min
        margin = y_range * 0.2
        ax.set_ylim(y_min - margin, y_max + margin)

    if x_data is not None:
        x_min, x_max = np.nanmin(x_data), np.nanmax(x_data)
        x_range = x_max - x_min
        margin = x_range * 0.2
        ax.set_xlim(x_min - margin, x_max + margin)


def _plot_line(ax, x, y, label, color=None, style='-', alpha=1.0, interp=cst.INTERPOLATE_GRAPHS):
    if interp and len(x) > 3:
        try:
            xs = np.linspace(x.min(), x.max(), 256)
            spline = make_interp_spline(x, y, k=2)
            ys = spline(xs)
            line, = ax.plot(xs, ys, label=label, color=color, linestyle=style, alpha=alpha)
            return line
        except Exception:
            pass
    line, = ax.plot(x, y, label=label, color=color, linestyle=style, alpha=alpha)
    return line

# ---------------------------------------------------------------------------
# Helpers unità di misura — modulo-level per uso condiviso tra classi
# ---------------------------------------------------------------------------

def _variation_unit_label(data_type='bp'):
    """
    Etichetta asse Y coerente con la scala effettivamente usata in std_metrics.py.

    Priorità:
      1. USE_LOG_FOR_VARIATION (solo bp)  → 'Variation (dB)'
      2. USE_STD_FOR_VARIATION             → 'Variation (Z-score vs baseline)'
      3. IS_ROBUST_SCALING=True            → 'Robust scale (IQR units, task)'
         con annotazione clip se CLIP_OUTLIERS=True
      4. Fallback                          → 'Variation (% vs baseline)'
    """
    if getattr(cst, 'USE_LOG_FOR_VARIATION', False) and data_type == 'bp':
        return 'Variation (dB)'
    if getattr(cst, 'USE_STD_FOR_VARIATION', False):
        return 'Variation (Z-score vs baseline)'
    if getattr(cst, 'IS_ROBUST_SCALING', False):
        if getattr(cst, 'CLIP_OUTLIERS', False):
            clip_val = getattr(cst, 'ROBUST_CLIP_IQR', 3.0)
            return f'Robust scale [+-{clip_val:.0f} IQR task]'
        return 'Robust scale (IQR units, task)'
    return 'Variation (% vs baseline)'