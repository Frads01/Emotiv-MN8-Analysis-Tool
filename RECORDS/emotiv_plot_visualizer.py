"""Stand-alone Dash app to inspect a raw Emotiv recording, its markers, task results and inferences.

Run it with ``python RECORDS/emotiv_plot_visualizer.py`` and open the address it prints.
"""

import os
import tempfile
import uuid
import time
import numpy as np
import pandas as pd
import mne
import plotly.express as px
import plotly.graph_objects as go
import dash
import dash_uploader as du
from dash import dcc, html, Input, Output, State
import modules.CONSTANTS as cst



# ── Constants ────────────────────────────────────────────────────────────────
MAX_DISPLAY_PTS = 5000

# Same font as the Matplotlib figures (see modules/plot_style.py). Plotly is
# rendered by the browser, which only finds Latin Modern Roman if the font is
# installed in the operating system; otherwise it falls back to Arial.
PLOT_FONT_FAMILY = "'Latin Modern Roman', Arial, sans-serif"

UPLOAD_FOLDER_ROOT = os.path.join(tempfile.gettempdir(), "dash_uploads_app")
CACHE_DIR = os.path.join(tempfile.gettempdir(), "dash_parquet_cache_app")
os.makedirs(UPLOAD_FOLDER_ROOT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

KNOWN_EEG_CHANNELS = ['AF3', 'AF4', 'Pz', 'T7', 'T8']
POWER_BANDS = ['Theta', 'Alpha', 'BetaL', 'BetaH', 'Gamma']

PM_METRICS = {
    'Attention': ['Attention'], 'Engagement': ['Engagement'],
    'Interest': ['Interest'], 'Excitement': ['Excitement'],
    'Stress': ['Stress', 'CognitiveStress'], 'Relaxation': ['Relaxation'],
    'Focus': ['Focus'],
}

CATEGORY_LABELS = {
    'eeg': 'EEG Signals', 'bp': 'Power Bands',
    'pmr': 'Performance Indexes (Raw)', 'pms': 'Performance Indexes (Normalized)',
    'eq': 'EEG Quality',
    'inf': 'Model Inference',
}

Y_AXIS_UNITS = {
    'eeg': 'Amplitude (μV)',
    'bp': 'Spectral Power (μV²/Hz)',
    'pmr': 'Raw Performance Index',
    'pms': 'Normalized Score (0 – 1)',
    'eq': 'Signal Quality Score (0 – 4)',
    'inf': 'Probability (0 – 1)',
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def find_task_result_files(record_csv_name: str) -> dict:
    """Find the behavioral results files (``*_results.csv``) of the recording, keyed by task."""
    if not record_csv_name:
        return {}
    import re
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    records_dir = os.path.join(project_root, "RECORDS")

    filename = os.path.basename(record_csv_name)
    sub_match = re.search(r'(sub\d+)', filename, re.IGNORECASE)
    sub_id = sub_match.group(1).lower() if sub_match else ''

    target_dirs = []

    # 1. Folder of the loaded file (if it is on the local disk)
    parent_dir = os.path.dirname(os.path.abspath(record_csv_name))
    if os.path.exists(parent_dir):
        target_dirs.append(parent_dir)

    # 2. Look in the subject's subfolder of RECORDS (e.g. Sub72__114522_26lug16)
    if sub_id and os.path.exists(records_dir):
        for item in os.listdir(records_dir):
            item_path = os.path.join(records_dir, item)
            if os.path.isdir(item_path):
                if item.lower().startswith(sub_id + "_") or item.lower() == sub_id or f"_{sub_id}_" in item.lower():
                    target_dirs.append(item_path)

    result_files = {}
    for d in target_dirs:
        if not os.path.exists(d):
            continue
        for f in sorted(os.listdir(d)):
            if (f.endswith('_results.csv') or f.endswith('_result.csv')) and not f.startswith('.'):
                name_part = f.replace('_results.csv', '').replace('_result.csv', '')
                label = " ".join([p.capitalize() for p in name_part.split('_')])
                result_files[label or f] = os.path.join(d, f)

    return result_files

def find_inference_files(record_csv_name: str) -> dict:
    """Find the inference CSVs of the recording in RESULTS, keyed by dataset/model."""
    if not record_csv_name:
        return {}
    import re
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))
    results_dir = os.path.join(project_root, "RESULTS")

    if not os.path.exists(results_dir):
        return {}

    filename = os.path.basename(record_csv_name)
    parent_dir_name = os.path.basename(os.path.dirname(record_csv_name))
    
    sub_match = re.search(r'(sub\d+)', filename, re.IGNORECASE)
    sub_id = sub_match.group(1).lower() if sub_match else ''

    record_folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]
    target_folder = None

    # Strategy 1: Check if parent folder matches a folder in RESULTS
    if parent_dir_name in record_folders:
        target_folder = parent_dir_name

    # Strategy 2: Match by Subject Tag (e.g., sub72 -> Sub72__114522_26lug16)
    if not target_folder and sub_id:
        for folder in record_folders:
            folder_lower = folder.lower()
            if folder_lower.startswith(sub_id + "_") or folder_lower == sub_id or f"_{sub_id}_" in folder_lower:
                target_folder = folder
                break

    # Strategy 3: Substring fallback
    if not target_folder:
        clean_name = filename.split('.')[0]
        for folder in record_folders:
            if folder.lower() in clean_name.lower() or clean_name.lower() in folder.lower():
                target_folder = folder
                break

    if not target_folder:
        return {}

    inf_dir = os.path.join(results_dir, target_folder, "FULL_RECORD", "INFERENCE")
    if not os.path.exists(inf_dir):
        return {}

    inf_files = {}
    for f in sorted(os.listdir(inf_dir)):
        if f.startswith("inference_results_") and f.endswith(".csv"):
            parts = f.replace("inference_results_", "").replace(".csv", "").split("_")
            label = " ".join([p.upper() if len(p) <= 4 else p.capitalize() for p in parts if not p.lower().startswith("sub")])
            inf_files[label or f] = os.path.join(inf_dir, f)

    return inf_files

def apply_ssa_trend(y: np.ndarray, ssa_components: int = 3) -> np.ndarray:
    """Trend of ``y`` reconstructed from its first SSA components (``y`` unchanged on failure)."""
    if len(y) < 3:
        return y
    try:
        N = len(y)
        L = max(2, min(N // 6, 8))
        K = N - L + 1
        X = np.column_stack([y[i:i+L] for i in range(K)])
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        recon = np.zeros((L, K))
        for i in range(min(ssa_components, len(s))):
            recon += s[i] * np.outer(U[:, i], Vt[i, :])
        X0 = recon
        g = np.zeros(N)
        count = np.zeros(N)
        for i in range(L):
            for j in range(K):
                g[i + j] += X0[i, j]
                count[i + j] += 1
        smoothed = g / count
        return np.clip(smoothed, 0.0, 1.0)
    except Exception:
        return y

def csv_to_parquet_cache(csv_path: str, header_row: int, prefix: str) -> str:
    """Convert an uploaded CSV to a cached Parquet file and return its path."""
    if not csv_path or not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path, header=header_row, engine='c', low_memory=False)
    for col in ['Timestamp', 'timestamp']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    out_path = os.path.join(CACHE_DIR, f"{prefix}_{uuid.uuid4().hex}.parquet")
    df.to_parquet(out_path, compression='snappy', index=False)
    return out_path


def process_upload_to_cache(filenames, header_row, prefix):
    """Wait (up to 5 s) for the uploaded file, then convert it to the Parquet cache; None on failure."""
    if not filenames:
        return None

    raw_path = filenames[0] if isinstance(filenames, list) else filenames
    filename_only = os.path.basename(raw_path)
    file_path = os.path.join(UPLOAD_FOLDER_ROOT, filename_only)

    for _ in range(10):
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            break
        time.sleep(0.5)

    if not os.path.exists(file_path):
        return None

    try:
        return csv_to_parquet_cache(file_path, header_row=header_row, prefix=prefix)
    except Exception as e:
        print(f"--> Conversion ERROR [{prefix}]: {e}")
        return None


def downsample(df: pd.DataFrame, max_pts: int) -> pd.DataFrame:
    """Keep one row every ``len(df) // max_pts`` so that at most about ``max_pts`` points are drawn."""
    n = len(df)
    if n <= max_pts:
        return df
    step = max(1, n // max_pts)
    return df.iloc[::step].reset_index(drop=True)


def detect_config(df: pd.DataFrame) -> dict:
    """Detect which EEG, power band, PM and quality columns the recording contains."""
    cols = set(df.columns)
    pm_raw = {k: f'PM.{v[0]}.Raw' for k, v in PM_METRICS.items() if f'PM.{v[0]}.Raw' in cols}
    pm_scaled = {k: f'PM.{v[0]}.Scaled' for k, v in PM_METRICS.items() if f'PM.{v[0]}.Scaled' in cols}
    return {
        'eeg_channels': [ch for ch in KNOWN_EEG_CHANNELS if f'EEG.{ch}' in cols],
        'pow_channels': [ch for ch in KNOWN_EEG_CHANNELS if any(f'POW.{ch}.{b}' in cols for b in POWER_BANDS)],
        'eq_channels': [ch for ch in KNOWN_EEG_CHANNELS if f'EQ.{ch}' in cols],
        'pm_raw': pm_raw,
        'pm_scaled': pm_scaled,
    }


def compute_series_y_limits(df_full: pd.DataFrame, heads: list, mode: str, plot_type: str):
    """
    Computes common Y-axis limits across the full recording for the specified series/heads.
    Modes:
      - 'global_std3': Mean ± 3 Standard Deviations across the full recording.
      - 'global_std2': Mean ± 2 Standard Deviations across the full recording.
      - 'global_minmax': Global Min and Max across the full recording.
      - 'local': None (allows Plotly to autoscale locally per interval).
    """
    if mode == 'local':
        return None

    if plot_type in ['pms', 'inf']:
        return [0.0, 1.0]
    if plot_type == 'eq':
        return [0.0, 4.0]

    valid_heads = [c for c in heads if c in df_full.columns]
    if not valid_heads:
        return None

    if mode in ['global_std3', 'global_std2', 'global_std']:
        k = 2.0 if mode == 'global_std2' else 3.0
        mins_std = []
        maxs_std = []
        for col in valid_heads:
            s = pd.to_numeric(df_full[col], errors='coerce').dropna()
            if not s.empty:
                m = float(s.mean())
                sd = float(s.std())
                if np.isfinite(m) and np.isfinite(sd):
                    mins_std.append(m - k * sd)
                    maxs_std.append(m + k * sd)
        if not mins_std:
            return None
        y_min = float(min(mins_std))
        y_max = float(max(maxs_std))
    elif mode == 'global_minmax':
        mins = []
        maxs = []
        for col in valid_heads:
            s = pd.to_numeric(df_full[col], errors='coerce').dropna()
            if not s.empty:
                mn = float(s.min())
                mx = float(s.max())
                if np.isfinite(mn) and np.isfinite(mx):
                    mins.append(mn)
                    maxs.append(mx)
        if not mins:
            return None
        y_min = float(min(mins))
        y_max = float(max(maxs))
    else:
        return None

    if plot_type == 'bp':
        y_min = max(0.0, y_min)

    if y_max <= y_min:
        y_max = y_min + 1.0

    span = y_max - y_min
    pad = 0.05 * span
    y_min -= pad
    y_max += pad
    if plot_type == 'bp':
        y_min = max(0.0, y_min)

    return [round(y_min, 3), round(y_max, 3)]


# ── App Init ─────────────────────────────────────────────────────────────────

app = dash.Dash(__name__)
du.configure_upload(app, UPLOAD_FOLDER_ROOT, use_upload_id=False)


def make_uploader(comp_id, text):
    """Build a styled drag-and-drop CSV upload component."""
    return du.Upload(
        id=comp_id, text=text, filetypes=['csv'], max_file_size=4000, max_files=1,
        default_style={
            'width': '220px', 'height': '46px', 'lineHeight': '46px',
            'display': 'inline-block', 'textAlign': 'center',
            'border': '1px dashed #999', 'borderRadius': '6px', 'fontSize': '0.85em',
        },
    )


# ── Layout ───────────────────────────────────────────────────────────────────

app.layout = html.Div([
    dcc.Store(id='store-record', storage_type='session'),
    dcc.Store(id='store-marker', storage_type='session'),
    dcc.Store(id='store-config', storage_type='session'),
    dcc.Store(id='keyboard-nav-store', storage_type='memory'),

    # Single top bar: data upload and controls on the same row
    html.Div([
        html.Div([
            html.H4('Data Upload', style={'margin': '0 0 8px 0'}),
            html.Div([
                make_uploader('upload-record', 'Record CSV'),
                make_uploader('upload-marker', 'Marker CSV'),
            ], style={'display': 'flex', 'alignItems': 'center', 'gap': '12px'}),
        ], style={'borderRight': '1px solid #ccc', 'paddingRight': '20px'}),

        html.Div([
            html.H4('Controls', style={'margin': '0 0 8px 0'}),
            html.Div([
                # Interval dropdown
                html.Div([
                    html.Label('Interval:', style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px',
                                                   'fontSize': '0.85em'}),
                    dcc.Dropdown(
                        id='interval-selector',
                        options=[],
                        value=None,
                        clearable=False,
                        placeholder="Select Interval...",
                        style={'width': '280px'}
                    ),
                ]),
                # Data type dropdown
                html.Div([
                    html.Label('Data Type:', style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px',
                                                    'fontSize': '0.85em'}),
                    dcc.Dropdown(
                        id='plot-selector',
                        options=[],
                        value=None,
                        clearable=False,
                        placeholder="Select Data Type...",
                        style={'width': '240px'}
                    ),
                ]),
                # Channel dropdown (for the power bands)
                html.Div([
                    html.Label('Channel:', style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px',
                                                  'fontSize': '0.85em'}),
                    dcc.Dropdown(
                        id='channel-selector',
                        options=[],
                        value=None,
                        clearable=False,
                        style={'width': '120px'}
                    ),
                ], id='channel-selector-wrap', style={'display': 'none'}),
                # Y-axis scale dropdown (common limits)
                html.Div([
                    html.Label('Y-Scale:', style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px',
                                                  'fontSize': '0.85em'}),
                    dcc.Dropdown(
                        id='y-scale-selector',
                        options=[
                            {'label': 'Common (Mean ± 3 STD)', 'value': 'global_std3'},
                            {'label': 'Common (Mean ± 2 STD)', 'value': 'global_std2'},
                            {'label': 'Common (Global Min/Max)', 'value': 'global_minmax'},
                            {'label': 'Local (Interval Auto)', 'value': 'local'},
                        ],
                        value='global_std3',
                        clearable=False,
                        style={'width': '220px'}
                    ),
                ]),
                # Task events overlay checkbox
                html.Div([
                    dcc.Checklist(
                        id='toggle-task-events',
                        options=[{'label': ' Show Task Events', 'value': 'show'}],
                        value=[],
                        style={'fontSize': '0.85em', 'fontWeight': 'bold', 'cursor': 'pointer'}
                    ),
                ], style={'paddingTop': '18px'}),
                # Split NextMind checkbox (calibration / Vise)
                html.Div([
                    dcc.Checklist(
                        id='toggle-split-nextmind',
                        options=[{'label': ' Separa Calibrazione / Vise', 'value': 'split'}],
                        value=['split'] if not getattr(cst, 'PLOT_NEXTMIND_AS_SINGLE_PLOT', True) else [],
                        style={'fontSize': '0.85em', 'fontWeight': 'bold', 'cursor': 'pointer'}
                    ),
                ], style={'paddingTop': '18px'}),
            ], style={'display': 'flex', 'alignItems': 'center', 'gap': '16px', 'flexWrap': 'wrap'}),
        ], style={'paddingLeft': '4px'}),
    ], style={
        'display': 'flex',
        'alignItems': 'flex-start',
        'gap': '20px',
        'padding': '12px 16px',
        'backgroundColor': '#f9f9f9',
        'borderBottom': '1px solid #ddd'
    }),

    html.Div(id='config-status', style={'fontSize': '0.85em', 'color': '#555', 'padding': '6px 16px'}),

    dcc.Graph(
        id='graph-output',
        config={'displayModeBar': True, 'scrollZoom': True},
        style={'display': 'flex', 'margin': 'auto', 'width': '90vw', 'height': '74vh'}
    )
])


# ── Callbacks ────────────────────────────────────────────────────────────────

@du.callback(output=Output('store-record', 'data'), id='upload-record')
def cache_record(filenames):
    """Cache the uploaded recording CSV (header on the second line)."""
    res = process_upload_to_cache(filenames, header_row=1, prefix='record')
    raw_path = filenames[0] if isinstance(filenames, list) else filenames
    return {'parquet_path': res, 'original_name': raw_path}


@du.callback(output=Output('store-marker', 'data'), id='upload-marker')
def cache_marker(filenames):
    """Cache the uploaded interval marker CSV."""
    res = process_upload_to_cache(filenames, header_row=0, prefix='marker')
    raw_path = filenames[0] if isinstance(filenames, list) else filenames
    return {'parquet_path': res, 'original_name': raw_path}


@app.callback(Output('store-config', 'data'), Input('store-record', 'data'))
def compute_config(record_data):
    """Build the plot configuration of the cached recording, including results and inference files."""
    if not record_data:
        return None
    if isinstance(record_data, dict):
        record_path = record_data.get('parquet_path')
        original_name = record_data.get('original_name', '')
    else:
        record_path = record_data
        original_name = record_data

    if not record_path or not os.path.exists(record_path):
        return None
    cfg = detect_config(pd.read_parquet(record_path))
    cfg['inference_files'] = find_inference_files(original_name)
    cfg['task_result_files'] = find_task_result_files(original_name)
    return cfg


@app.callback(Output('config-status', 'children'), Input('store-config', 'data'))
def update_status(cfg):
    """Status line with the channels and the number of results/inference files found."""
    if not cfg:
        return 'No record file loaded.'
    inf_count = len(cfg.get('inference_files', {}))
    inf_info = f" | Inference models loaded: {inf_count}" if inf_count > 0 else ""
    task_count = len(cfg.get('task_result_files', {}))
    task_info = f" | Task result files loaded: {task_count}" if task_count > 0 else ""
    return f"EEG Channels: {', '.join(cfg['eeg_channels'])}{inf_info}{task_info}"


# Fill the interval dropdown from the markers
@app.callback(
    Output('interval-selector', 'options'),
    Output('interval-selector', 'value'),
    Input('store-marker', 'data'),
    Input('store-record', 'data'),
    Input('toggle-split-nextmind', 'value'),
    State('interval-selector', 'value'),
)
def populate_interval_dropdown(marker_data, record_data, split_toggle, current_val):
    """Fill the interval dropdown with the whole recording and the task intervals from the markers."""
    if not marker_data or not record_data:
        return [], None

    marker_path = marker_data.get('parquet_path') if isinstance(marker_data, dict) else marker_data
    record_path = record_data.get('parquet_path') if isinstance(record_data, dict) else record_data

    if not marker_path or not os.path.exists(marker_path) or not record_path or not os.path.exists(record_path):
        return [], None

    marker_df = pd.read_parquet(marker_path)
    record_df = pd.read_parquet(record_path, columns=['Timestamp'])

    if 'timestamp' not in marker_df.columns or 'Timestamp' not in record_df.columns:
        return [], None

    ts0_num = float(record_df['Timestamp'].iloc[0])
    recording_start = ts0_num

    if 'latency' in marker_df.columns:
        try:
            recording_start = float(marker_df['timestamp'].iloc[0]) - float(marker_df['latency'].iloc[0])
        except (ValueError, TypeError, IndexError):
            pass

    options = []
    do_split = 'split' in (split_toggle or [])

    marker_items = []
    for idx, row in marker_df.iterrows():
        try:
            m_start = float(row['timestamp'])
            dur = float(row.get('duration', 0))
            m_type = str(row.get('type', f'Interval_{idx + 1}'))
            marker_items.append((m_start, dur, m_type))
        except (ValueError, TypeError):
            continue

    if not do_split:
        # Unified mode: show only the whole task intervals from the marker file
        seen_nm = False
        for m_start, dur, m_type in marker_items:
            is_nm = ('nextmind' in m_type.lower() or 'calib' in m_type.lower() or 'vise' in m_type.lower())
            if is_nm:
                if not seen_nm:
                    seen_nm = True
                    nm_items = [it for it in marker_items if ('nextmind' in it[2].lower() or 'calib' in it[2].lower() or 'vise' in it[2].lower())]
                    nm_min = min(it[0] for it in nm_items)
                    nm_max = max(it[0] + it[1] for it in nm_items)
                    r_s = max(0.0, nm_min - recording_start)
                    r_e = max(0.0, nm_max - recording_start)
                    m1, s1 = divmod(int(r_s), 60)
                    m2, s2 = divmod(int(r_e), 60)
                    options.append({
                        'label': f"NextMind ({m1:02d}:{s1:02d} - {m2:02d}:{s2:02d})",
                        'value': f"{nm_min}:{nm_max}:NextMind"
                    })
            else:
                rel_start = max(0.0, m_start - recording_start)
                rel_end = rel_start + dur
                m1, s1 = divmod(int(rel_start), 60)
                m2, s2 = divmod(int(rel_end), 60)
                label = f"{m_type} ({m1:02d}:{s1:02d} - {m2:02d}:{s2:02d})"
                value = f"{m_start}:{m_start + dur}:{m_type}"
                options.append({'label': label, 'value': value})
    else:
        # Split mode: one entry per trial / task
        cal_count = 0
        vise_count = 0
        for m_start, dur, m_type in marker_items:
            rel_start = max(0.0, m_start - recording_start)
            rel_end = rel_start + dur
            m1, s1 = divmod(int(rel_start), 60)
            m2, s2 = divmod(int(rel_end), 60)
            t_start_str = f"{m1:02d}:{s1:02d}"
            t_end_str = f"{m2:02d}:{s2:02d}"

            display_type = m_type
            if 'calib' in m_type.lower():
                cal_count += 1
                display_type = f"NextmindCalibration (Trial {cal_count})"
            elif 'vise' in m_type.lower():
                vise_count += 1
                display_type = f"ViseChallenge (Trial {vise_count})"

            label = f"{display_type} ({t_start_str} - {t_end_str})"
            value = f"{m_start}:{m_start + dur}:{m_type}"
            options.append({'label': label, 'value': value})

    if not options:
        return [], None

    val_candidates = [opt['value'] for opt in options]
    selected_val = current_val if current_val in val_candidates else options[0]['value']

    return options, selected_val


# Fill the data type dropdown
@app.callback(
    Output('plot-selector', 'options'),
    Output('plot-selector', 'value'),
    Input('store-config', 'data')
)
def update_data_type_dropdown(cfg):
    """Fill the data type dropdown with the categories present in the recording."""
    if not cfg:
        return [], None
    opts = []
    if cfg['eeg_channels']: opts.append({'label': CATEGORY_LABELS['eeg'], 'value': 'eeg'})
    if cfg['pow_channels']: opts.append({'label': CATEGORY_LABELS['bp'], 'value': 'bp'})
    if cfg['pm_raw']:       opts.append({'label': CATEGORY_LABELS['pmr'], 'value': 'pmr'})
    if cfg['pm_scaled']:    opts.append({'label': CATEGORY_LABELS['pms'], 'value': 'pms'})
    if cfg['eq_channels']:  opts.append({'label': CATEGORY_LABELS['eq'], 'value': 'eq'})
    if cfg.get('inference_files'): opts.append({'label': CATEGORY_LABELS['inf'], 'value': 'inf'})
    val = opts[0]['value'] if opts else None
    return opts, val


@app.callback(
    Output('channel-selector', 'options'),
    Output('channel-selector', 'value'),
    Output('channel-selector-wrap', 'style'),
    Input('plot-selector', 'value'),
    Input('store-config', 'data')
)
def update_channel_selector(selected_plot, cfg):
    """Show the channel selector only for the power band plots."""
    if not cfg or selected_plot != 'bp' or not cfg['pow_channels']:
        return [], None, {'display': 'none'}
    chs = cfg['pow_channels']
    return [{'label': ch, 'value': ch} for ch in chs], chs[0], {'display': 'block'}


# Update the plot
@app.callback(
    Output('graph-output', 'figure'),
    Input('interval-selector', 'value'),
    Input('plot-selector', 'value'),
    Input('channel-selector', 'value'),
    Input('y-scale-selector', 'value'),
    Input('toggle-task-events', 'value'),
    Input('store-record', 'data'),
    Input('store-config', 'data'),
)
def update_graph(selected_interval, selected_plot, selected_channel, y_scale_mode, toggle_events, record_data, cfg):
    """Draw the selected data type over the selected interval, with task events and dirty epochs."""
    if not record_data or not cfg or not selected_plot or not selected_interval:
        return {'data': []}

    record_path = record_data.get('parquet_path') if isinstance(record_data, dict) else record_data
    if not record_path or not os.path.exists(record_path):
        return {'data': []}

    try:
        start_e, end_e, interval_name = selected_interval.split(':')
        start_e, end_e = float(start_e), float(end_e)
    except ValueError:
        return {'data': []}

    df_full = pd.read_parquet(record_path)
    recording_start = float(df_full['Timestamp'].iloc[0])

    if selected_plot == 'eeg':
        heads, title_category = [f'EEG.{ch}' for ch in cfg['eeg_channels']], 'EEG Signals'
    elif selected_plot == 'bp':
        ch = selected_channel or cfg['pow_channels'][0]
        heads, title_category = [f'POW.{ch}.{b}' for b in POWER_BANDS], f'Power Bands ({ch})'
    elif selected_plot == 'pmr':
        heads, title_category = list(cfg['pm_raw'].values()), 'Performance Indexes (Raw)'
    elif selected_plot == 'pms':
        heads, title_category = list(cfg['pm_scaled'].values()), 'Performance Indexes (Normalized)'
    elif selected_plot == 'eq':
        heads, title_category = [f'EQ.{ch}' for ch in cfg['eq_channels']], 'EEG Signal Quality'
    elif selected_plot == 'inf':
        title_category = 'Model Inference'
        inf_dfs = []
        for model_label, inf_path in cfg.get('inference_files', {}).items():
            if os.path.exists(inf_path):
                idf = pd.read_csv(inf_path)
                prob_col = 'PROB_CLASS_1' if 'PROB_CLASS_1' in idf.columns else ('PROB_CLASS_1_PROCESSED' if 'PROB_CLASS_1_PROCESSED' in idf.columns else None)
                if prob_col and 'timestamp' in idf.columns:
                    idf_sub = idf[['timestamp', prob_col]].copy()
                    idf_sub.rename(columns={prob_col: f"Inference ({model_label})", 'timestamp': 'Timestamp'}, inplace=True)
                    inf_dfs.append(idf_sub)

        if inf_dfs:
            df_inf = inf_dfs[0]
            for next_idf in inf_dfs[1:]:
                df_inf = pd.merge_asof(df_inf.sort_values('Timestamp'), next_idf.sort_values('Timestamp'), on='Timestamp', direction='nearest', tolerance=2.0)
            df_full = df_inf
            heads = [c for c in df_full.columns if c != 'Timestamp']
        else:
            heads = []
    else:
        heads, title_category = [], ''

    heads = [h for h in heads if h in df_full.columns]
    if not heads:
        return {'data': []}

    seg = df_full[(df_full['Timestamp'] >= start_e) & (df_full['Timestamp'] <= end_e)].copy()
    if seg.empty:
        return {'data': [], 'layout': {'title': 'Nessun dato trovato per questo intervallo'}}

    # Interpolation and smoothing of the low-rate secondary data
    if selected_plot not in ['eeg', 'inf']:
        seg[heads] = seg[heads].interpolate(method='linear').ffill().bfill()
        seg[heads] = seg[heads].rolling(window=15, min_periods=1, center=True).mean()
    elif selected_plot == 'inf':
        for col in heads:
            vals = pd.to_numeric(seg[col], errors='coerce').to_numpy(dtype=float)
            mask = np.isfinite(vals)
            if mask.sum() >= 3:
                seg.loc[mask, col] = apply_ssa_trend(vals[mask], ssa_components=3)

    seg['time_sec'] = seg['Timestamp'] - recording_start

    plot_df = downsample(seg, MAX_DISPLAY_PTS).copy()
    if plot_df.empty:
        return {'data': [], 'layout': {'title': 'Nessun dato disponibile'}}

    plot_df['time_dt'] = pd.to_datetime(plot_df['time_sec'], unit='s')

    y_label = Y_AXIS_UNITS.get(selected_plot, 'Value')

    # Y-axis scale setup
    extra_args = {}
    y_limits = compute_series_y_limits(df_full, heads, y_scale_mode or 'global_std3', selected_plot)
    if y_limits is not None:
        extra_args['range_y'] = y_limits

    tf = '%H:%M:%S' if plot_df['time_sec'].max() >= 3600 else '%M:%S'

    fig = px.line(
        plot_df,
        x='time_dt',
        y=heads,
        render_mode='svg' if selected_plot not in ['eeg', 'inf'] else 'auto',
        labels={
            'time_dt': 'Time in Recording (mm:ss)',
            'value': y_label,
            'variable': 'Channel / Metric'
        },
        title=f"{title_category} — {interval_name}",
        **extra_args
    )

    fig.update_traces(
        line_shape='spline' if selected_plot not in ['eeg', 'inf'] else 'linear',
        connectgaps=True if selected_plot not in ['eeg', 'inf'] else False
    )

    fig.update_xaxes(
        tickformat=tf,
        hoverformat=tf
    )

    # Task events overlay, if enabled
    if 'show' in (toggle_events or []) and cfg.get('task_result_files'):
        for task_name, rpath in cfg['task_result_files'].items():
            if not os.path.exists(rpath):
                continue
            try:
                rdf = pd.read_csv(rpath)
                
                # Trial start column
                start_col = None
                for candidate in ['onsetTime', 'effectiveOnsetTime', 'timestampUnix', 'timestamp', 'Timestamp']:
                    if candidate in rdf.columns:
                        start_col = candidate
                        break

                if not start_col:
                    continue

                # Trial end column (optional)
                end_col = None
                for candidate in ['responseTime', 'endTime', 'end']:
                    if candidate in rdf.columns:
                        end_col = candidate
                        break

                rdf[start_col] = pd.to_numeric(rdf[start_col], errors='coerce')
                if end_col:
                    rdf[end_col] = pd.to_numeric(rdf[end_col], errors='coerce')

                # Keep the selected interval only
                rdf_seg = rdf[(rdf[start_col] >= start_e) & (rdf[start_col] <= end_e)].copy()
                if rdf_seg.empty:
                    continue

                correct_mask = pd.Series(True, index=rdf_seg.index)
                if 'isCorrect' in rdf_seg.columns:
                    correct_mask = rdf_seg['isCorrect'].astype(str).str.lower().isin(['true', '1'])
                elif 'completionStatus' in rdf_seg.columns:
                    correct_mask = rdf_seg['completionStatus'].astype(str).str.lower() == 'success'

                is_calibration = 'calibration' in task_name.lower() or 'calib' in task_name.lower()

                for idx, r in rdf_seg.iterrows():
                    is_correct = correct_mask.loc[idx]
                    t_start_s = r[start_col] - recording_start
                    
                    if end_col and pd.notna(r[end_col]):
                        t_end_s = r[end_col] - recording_start
                    elif 'reactionTime' in r and pd.notna(r['reactionTime']) and float(r['reactionTime']) > 0:
                        t_end_s = t_start_s + float(r['reactionTime'])
                    else:
                        t_end_s = t_start_s + 1.0

                    if t_end_s <= t_start_s:
                        t_end_s = t_start_s + 0.5

                    dt_start = pd.to_datetime(t_start_s, unit='s')
                    dt_end = pd.to_datetime(t_end_s, unit='s')

                    if is_calibration:
                        fill_clr = 'rgba(158, 158, 158, 0.3)'
                        line_clr = 'rgba(128, 128, 128, 0.2)'
                    else:
                        fill_clr = 'rgba(76, 175, 80, 0.3)' if is_correct else 'rgba(244, 67, 54, 0.3)'
                        line_clr = 'rgba(76, 175, 80, 0.2)' if is_correct else 'rgba(244, 67, 54, 0.2)'

                    fig.add_vrect(
                        x0=dt_start,
                        x1=dt_end,
                        fillcolor=fill_clr,
                        opacity=0.2,
                        line_width=1.0,
                        line_dash='dash',
                        line_color=line_clr,
                        layer='below'
                    )
            except Exception as e:
                print(f"--> Error parsing task results [{rpath}]: {e}")

    # Highlight dirty epochs (uVpp > 350 uV) using an MNE filter and drop_log
    eeg_cols = [c for c in ['EEG.AF3', 'EEG.AF4', 'EEG.T7', 'EEG.T8', 'EEG.Pz'] if c in df_full.columns]
    if not eeg_cols:
        eeg_cols = [c for c in df_full.columns if c.startswith('EEG.') and not any(c.endswith(s) for s in ['.RawCq', '.Battery', '.BatteryPercent', '.Counter', '.Interpolated'])]

    if eeg_cols and not plot_df.empty:
        try:
            timestamps = df_full['Timestamp'].to_numpy(dtype=float)
            ch_types = ['eeg'] * len(eeg_cols)
            sfreq = float(getattr(cst, 'SAMPLING_FREQ_HZ', 128.0))
            l_freq = float(getattr(cst, 'HIGHPASS_FREQ_HZ', 2.0))
            h_freq = float(getattr(cst, 'LOWPASS_FREQ_HZ', 35.0))
            epoch_sec = float(getattr(cst, 'EPOCH_SEC', 4.0))
            step_sec = float(getattr(cst, 'STEP_SEC', 1.0))
            reject_v = float(getattr(cst, 'REJECT_VOLT_V', 350e-6))
            do_reject = bool(getattr(cst, 'DO_REJECT', True))

            info = mne.create_info(ch_names=eeg_cols, sfreq=sfreq, ch_types=ch_types)

            data_volts = df_full[eeg_cols].fillna(0).to_numpy().T / 1e6
            raw_mne = mne.io.RawArray(data_volts, info, verbose=False)
            raw_mne.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

            events = mne.make_fixed_length_events(raw_mne, duration=step_sec)
            epochs = mne.Epochs(
                raw_mne, events, tmin=0, tmax=epoch_sec,
                baseline=None, reject=dict(eeg=reject_v) if do_reject else None,
                preload=True, verbose=False
            )


            dirty_intervals = []
            for idx, log in enumerate(epochs.drop_log):
                if len(log) > 0:
                    sample_idx = events[idx, 0]
                    if sample_idx < len(timestamps) and not np.isnan(timestamps[sample_idx]):
                        start_t = float(timestamps[sample_idx])
                        end_t = start_t + epoch_sec
                        dirty_intervals.append((start_t, end_t))

            if dirty_intervals:
                # Boolean mask of the points shown in plot_df
                ts_plot = plot_df['Timestamp'].to_numpy(dtype=float)
                is_dirty_plot = np.zeros(len(ts_plot), dtype=bool)
                for s_ts, e_ts in dirty_intervals:
                    is_dirty_plot |= (ts_plot >= s_ts) & (ts_plot <= e_ts)



                if is_dirty_plot.any():
                    existing_traces = list(fig.data)
                    fig.data = ()  # Clear the current traces to add them back as linked clean/dirty pairs

                    for trace in existing_traces:
                        col_name = trace.name
                        if col_name not in plot_df.columns:
                            fig.add_trace(trace)
                            continue
                        
                        y_orig = plot_df[col_name].to_numpy(dtype=float)
                        y_clean = np.where(~is_dirty_plot, y_orig, np.nan)
                        y_dirty = np.where(is_dirty_plot, y_orig, np.nan)

                        # Junction points between clean and dirty segments, for visual continuity
                        for i in range(1, len(is_dirty_plot)):
                            if is_dirty_plot[i] != is_dirty_plot[i - 1]:
                                y_clean[i] = y_orig[i]
                                y_dirty[i] = y_orig[i]

                        color = trace.line.color if (trace.line and trace.line.color) else None
                        line_shape = trace.line.shape if (trace.line and trace.line.shape) else 'linear'

                        # Clean trace (solid line, shown in the legend)
                        fig.add_trace(
                            go.Scatter(
                                x=plot_df['time_dt'],
                                y=y_clean,
                                name=col_name,
                                legendgroup=col_name,
                                showlegend=True,
                                mode='lines',
                                line=dict(dash='solid', color=color, width=2, shape=line_shape),
                                connectgaps=False
                            )
                        )
                        # Dirty trace (dotted line, in the same legendgroup)
                        fig.add_trace(
                            go.Scatter(
                                x=plot_df['time_dt'],
                                y=y_dirty,
                                name=col_name,
                                legendgroup=col_name,
                                showlegend=False,
                                mode='lines',
                                line=dict(dash='dot', color=color, width=2.5, shape=line_shape),
                                connectgaps=False
                            )
                        )
        except Exception as e:
            print(f"--> Error splitting dirty dotted lines in visualizer: {e}")

    scale_key = str(y_scale_mode or 'global_std3')
    uirev = f"{selected_plot}_{selected_channel}_{scale_key}" if selected_plot == 'bp' else f"{selected_plot}_{scale_key}"

    fig.update_layout(
        uirevision=uirev,
        font_family=PLOT_FONT_FAMILY,
        margin_autoexpand=True,
        legend=dict(
            title="Channels/Metrics",
            x=1.02, y=1,
            xanchor='left', yanchor='top',
            itemclick="toggle", itemdoubleclick="toggleothers"
        )
    )

    if y_limits is not None:
        fig.update_yaxes(range=y_limits)
    else:
        fig.update_yaxes(autorange=True)

    return fig


# ── Keyboard Navigation Callbacks ──────────────────────────────────────────────

app.clientside_callback(
    """
    function(id) {
        if (!window._emotiv_key_listener_attached) {
            window._emotiv_key_listener_attached = true;
            document.addEventListener('keydown', function(e) {
                if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
                    const active = document.activeElement;
                    if (active && (active.tagName === 'TEXTAREA' || (active.tagName === 'INPUT' && active.type === 'text' && !active.closest('.Select')))) {
                        return;
                    }
                    if (window.dash_clientside && window.dash_clientside.set_props) {
                        window.dash_clientside.set_props('keyboard-nav-store', {
                            data: { key: e.key, ts: Date.now() }
                        });
                        e.preventDefault();
                    }
                }
            });
        }
        return window.dash_clientside.no_update;
    }
    """,
    Output('keyboard-nav-store', 'id'),
    Input('keyboard-nav-store', 'id'),
    prevent_initial_call=False
)


@app.callback(
    Output('interval-selector', 'value', allow_duplicate=True),
    Output('plot-selector', 'value', allow_duplicate=True),
    Input('keyboard-nav-store', 'data'),
    State('interval-selector', 'options'),
    State('interval-selector', 'value'),
    State('plot-selector', 'options'),
    State('plot-selector', 'value'),
    prevent_initial_call=True
)
def handle_keyboard_navigation(nav_data, int_options, int_val, plot_options, plot_val):
    """Move through intervals (left/right) and data types (up/down) with the arrow keys."""
    if not nav_data or not isinstance(nav_data, dict):
        return dash.no_update, dash.no_update

    key = nav_data.get('key')
    if not key:
        return dash.no_update, dash.no_update

    new_int_val = dash.no_update
    new_plot_val = dash.no_update

    # Right / Left -> interval
    if key in ['ArrowLeft', 'ArrowRight'] and int_options:
        int_values = [opt['value'] for opt in int_options if isinstance(opt, dict) and 'value' in opt]
        if int_values:
            curr_idx = int_values.index(int_val) if int_val in int_values else 0
            if key == 'ArrowLeft':
                new_idx = max(0, curr_idx - 1)
            else:
                new_idx = min(len(int_values) - 1, curr_idx + 1)
            new_int_val = int_values[new_idx]

    # Up / Down -> data type
    elif key in ['ArrowUp', 'ArrowDown'] and plot_options:
        plot_values = [opt['value'] for opt in plot_options if isinstance(opt, dict) and 'value' in opt]
        if plot_values:
            curr_idx = plot_values.index(plot_val) if plot_val in plot_values else 0
            if key == 'ArrowUp':
                new_idx = max(0, curr_idx - 1)
            else:
                new_idx = min(len(plot_values) - 1, curr_idx + 1)
            new_plot_val = plot_values[new_idx]

    return new_int_val, new_plot_val


if __name__ == '__main__':
    app.run(debug=True, dev_tools_hot_reload=False)