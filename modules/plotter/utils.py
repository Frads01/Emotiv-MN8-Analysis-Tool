from . import *

# ---------------------------------------------------------------------------
# Configurazione livelli cognitivi
# ---------------------------------------------------------------------------
_LEVEL_COLORS = {
    'very_low':  '#2980b9',
    'low':       '#85c1e9',
    'neutral':   '#95a5a6',
    'high':      '#f39c12',
    'very_high': '#e74c3c',
}
_LEVEL_LABELS = {
    'very_low':  'Molto basso',
    'low':       'Basso',
    'neutral':   'Neutro',
    'high':      'Elevato',
    'very_high': 'Molto elevato',
}
_LEVEL_ORDER = ['very_low', 'low', 'neutral', 'high', 'very_high']


# ---------------------------------------------------------------------------
# Cache soglie adattive
# ---------------------------------------------------------------------------
_ADAPTIVE_THRESHOLDS_CACHE: dict | None = None


def _load_adaptive_thresholds(base_dir=None) -> dict | None:
    """
    Carica soglie adattive con fallback progressivo:
      1. ADAPTIVE_THRESHOLDS_PATH da CONSTANTS (metodo quartile, default)
      2. Stesso path con 'quartile' sostituito da 'tukey'
      3. None → _draw_threshold_lines userà IQR_baseline × LEVEL_THRESHOLDS
    """
    global _ADAPTIVE_THRESHOLDS_CACHE
    if _ADAPTIVE_THRESHOLDS_CACHE is not None:
        return _ADAPTIVE_THRESHOLDS_CACHE

    base_path = getattr(cst, "ADAPTIVE_THRESHOLDS_PATH", None)
    if base_path is None:
        return None

    # Candidati in ordine di priorità
    candidates = [base_path]
    if 'quartile' in base_path:
        candidates.append(base_path.replace('quartile', 'tukey'))
    elif 'tukey' in base_path:
        candidates.append(base_path.replace('tukey', 'quartile'))

    for path in candidates:
        full_path = os.path.join(base_dir, path) if base_dir else path
        if not os.path.isfile(full_path):
            continue
        try:
            with open(full_path, "r") as f:
                _ADAPTIVE_THRESHOLDS_CACHE = json.load(f)
            print(f"[plotter] Soglie adattive caricate ({os.path.basename(full_path)}): "
                  f"{len(_ADAPTIVE_THRESHOLDS_CACHE)} metriche")
            return _ADAPTIVE_THRESHOLDS_CACHE
        except Exception as e:
            print(f"[plotter] Errore caricamento {full_path}: {e}")

    print(f"[plotter] Nessun file soglie adattive trovato — fallback IQR baseline")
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


def _draw_threshold_lines(ax, metric_key=None, series=None):
    """
    Disegna soglie di threshold sull'asse Y e aggiunge label contestuali
    sull'asse Y secondario (destra).

    Priorità soglie:
      1. JSON adattivo (compute_adaptive_thresholds) — solo metriche significative
      2. IQR baseline × LEVEL_THRESHOLDS — fallback se iqr_baseline noto
      3. LEVEL_THRESHOLDS fissi in unità % change — se IQR non disponibile
      4. Niente — se LEVEL_THRESHOLDS non definito in CONSTANTS

    Label (asse destro):
      Letti da LEVEL_LABELS in CONSTANTS.py se definiti, altrimenti da
      _METRIC_LEVEL_LABELS per metrica specifica, altrimenti _DEFAULT_LEVEL_LABELS.
      Numero label deve essere len(soglie) + 1.
    """
    # --- Soglie ---
    if series is None or len(series.dropna()) < 4:
        return

    thresh_vals = [
        float(np.percentile(series.dropna(), 10)),
        float(np.percentile(series.dropna(), 25)),
        float(np.percentile(series.dropna(), 75)),
        float(np.percentile(series.dropna(), 90)),
    ]

    n_thresh = len(thresh_vals)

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
    for y_val, color in zip(thresh_vals, thresh_colors):
        ax.axhline(y_val, color=color, linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)

    # --- Asse Y secondario con label posizionati al centro di ogni zona ---
    # Zona i = [thresh_vals[i-1], thresh_vals[i]]  (con bordi estesi per prima/ultima)
    extended = ([thresh_vals[0] - abs(thresh_vals[1] - thresh_vals[0]) * 0.6]
                + list(thresh_vals)
                + [thresh_vals[-1] + abs(thresh_vals[-1] - thresh_vals[-2]) * 0.6])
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
    """Etichetta asse Y coerente con PLOT_SCALE e le costanti correnti."""
    plot_scale = getattr(cst, 'PLOT_SCALE', 'percent')
    if getattr(cst, 'IS_LOG', False) and data_type == 'bp':
        return 'Variation (dB)'
    if getattr(cst, 'USE_STD_FOR_VARIATION', False):
        return 'Variation (Z-score vs baseline)'
    if plot_scale == 'rscale':
        return 'Robust scale (IQR units vs baseline)'
    return 'Variation (% vs baseline)'