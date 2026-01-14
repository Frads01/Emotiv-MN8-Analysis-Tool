import base64
import io
import pandas as pd
import plotly.express as px
import dash
from dash import dcc, html, Input, Output

# Column definitions for variations file
cognitive_load_cols = ['erd_ers_theta_T7','erd_ers_theta_T8',
                       'erd_ers_alpha_T7','erd_ers_alpha_T8',
                       'tlis_T7','tlis_T8','tlis_avg']

stress_cols = ['erd_ers_beta_T7','erd_ers_beta_T8',
               'erd_ers_theta_T7','erd_ers_theta_T8',
               'tbrs_T7','tbrs_T8','tbrs_avg']

attention_cols = ['erd_ers_beta_T7','erd_ers_beta_T8',
                  'erd_ers_alpha_T7','erd_ers_alpha_T8',
                  'eis_T7','eis_T8','eis_avg']

all_vars_cols = list(set(cognitive_load_cols + stress_cols + attention_cols))

def parse_csv(contents, header_row=0):
    if contents is None:
        return None
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        s = io.StringIO(decoded.decode('utf-8', errors='ignore'))
        return pd.read_csv(s, header=header_row)
    except Exception as e:
        print(f"Parsing error: {e}")
        return None

def detect_plot_type(filename, columns):
    """Detect plot type based on filename or columns."""
    # First, try to detect from filename
    if filename:
        filename_lower = filename.lower()
        if 'cognitive' in filename_lower or 'load' in filename_lower:
            return 'cognitive_load'
        elif 'attention' in filename_lower:
            return 'attention'
        elif 'stress' in filename_lower:
            return 'stress'

    # If filename doesn't help, detect from columns
    if columns is not None:
        cols_set = set(columns)
        # Check for unique columns in each category
        if 'tlis_T7' in cols_set or 'tlis_T8' in cols_set or 'tlis_avg' in cols_set:
            return 'cognitive_load'
        elif 'eis_T7' in cols_set or 'eis_T8' in cols_set or 'eis_avg' in cols_set:
            return 'attention'
        elif 'tbrs_T7' in cols_set or 'tbrs_T8' in cols_set or 'tbrs_avg' in cols_set:
            return 'stress'

    # Default to cognitive_load if unable to detect
    return 'cognitive_load'

# Dash App Setup
app = dash.Dash(__name__)
app.layout = html.Div([
    html.Div([
        html.Div([
            dcc.Upload(
                id='upload-infos',
                children=html.Button('Load Info CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display': 'inline-block', 'margin': '10px'}
        ),
        html.Div([
            dcc.Upload(
                id='upload-variations',
                children=html.Button('Load Variations CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display': 'inline-block', 'margin': '10px'}
        ),
    ]),

    dcc.Graph(id='graph-output',
              style={'display': 'flex', 'margin': 'auto', 'width': '90vw', 'height':  '80vh'})
])

@app.callback(
    Output('graph-output', 'figure'),
    Input('upload-infos', 'contents'),
    Input('upload-variations', 'contents'),
    Input('upload-variations', 'filename')
)
def update_graph(info_contents, variations_contents, variations_filename):
    info = parse_csv(info_contents, header_row=0)
    data = parse_csv(variations_contents, header_row=0)

    if data is None or info is None:
        return {'data': []}

    # Detect plot type from filename or columns
    selected_plot = detect_plot_type(variations_filename, data.columns)

    start_time = info['tmin'].iloc[0]
    data['time_sec'] = data['tmax'] + start_time

    # Interpolate missing values linearly for all variation columns
    for col in all_vars_cols:
        if col in data.columns:
            data[col] = data[col].interpolate(method='linear')

    # Create the plot based on selection
    plot_configs = {
        'cognitive_load': {
            'y_cols': cognitive_load_cols,
            'title': 'Cognitive Load',
            'y_label': 'Variation',
        },
        'stress': {
            'y_cols': stress_cols,
            'title': 'Stress',
            'y_label': 'Variation',
        },
        'attention': {
            'y_cols': attention_cols,
            'title': 'Attention',
            'y_label': 'Variation',
        }
    }

    config = plot_configs[selected_plot]

    data_plot = data.copy()

    fig = px.line(data_plot,
                  x='time_sec',
                  y=config['y_cols'],
                  labels={'time_sec': 'Time (s)', 'value': config['y_label']},
                  title=config['title'],
                  render_mode='svg')

    fig.update_traces(line_shape='spline', line_smoothing=0.5)

    fig.update_xaxes(
        dtick=5,
        title_text='Time (s)'
    )

    # Configure y-axis
    fig.update_yaxes(
        title_text=config['y_label'],
    )

    # Add horizontal line at y=0 for reference
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        margin_autoexpand=True,
        legend=dict(
            title=None,
            x=0.98, y=0.98,
            bgcolor='rgba(255, 255, 255, 0.5)',
            bordercolor='rgba(0, 0, 0, 0.2)',
            borderwidth=1,
            xanchor='right',
            yanchor='top'
        ),
    )

    for trace in fig.data:
        trace_name = trace.name
        if 'erd_ers' in trace_name:
            unit_suffix = '%'
        else:
            unit_suffix = ''

        trace.hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Time = %{x:.3f} s<br>"
            f"Value = " + "%{y:.2f}" + f"{unit_suffix}<br>"
            "<extra></extra>"
        )
        trace.customdata = [[trace_name] for _ in range(len(trace.x))]

    return fig


if __name__ == '__main__':
    app.run(debug=True)
