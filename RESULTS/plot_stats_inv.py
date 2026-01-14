import base64
import io
import pandas as pd
import plotly.express as px
import dash
from dash import dcc, html, Input, Output

# Column definitions
ch_theta_cols = ['bandpowers_T7_theta', 'bandpowers_T8_theta', 'bandpowers_avg_theta']
ch_alpha_cols = ['bandpowers_T7_alpha', 'bandpowers_T8_alpha', 'bandpowers_avg_alpha']
ch_betaL_cols = ['bandpowers_T7_betaL', 'bandpowers_T8_betaL', 'bandpowers_avg_betaL']
ch_betaH_cols = ['bandpowers_T7_betaH', 'bandpowers_T8_betaH', 'bandpowers_avg_betaH']
ch_beta_cols = ['bandpowers_T7_beta', 'bandpowers_T8_beta', 'bandpowers_avg_beta']
ch_gamma_cols = ['bandpowers_T7_gamma', 'bandpowers_T8_gamma', 'bandpowers_avg_gamma']

ch_tbr_cols = ['ratios_T7_tbr', 'ratios_T8_tbr', 'ratios_avg_tbr']
ch_tli_cols = ['ratios_T7_tli', 'ratios_T8_tli', 'ratios_avg_tli']
ch_ei_cols = ['ratios_T7_ei', 'ratios_T8_ei', 'ratios_avg_ei']

all_cols = list(set(
    ch_theta_cols + ch_alpha_cols + ch_betaL_cols + ch_betaH_cols + ch_beta_cols + ch_gamma_cols +
    ch_tbr_cols + ch_tli_cols + ch_ei_cols
))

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

# Dash App Setup
app = dash.Dash(__name__)
app.layout = html.Div([
    html. Div([
        html.Div([
            dcc.Upload(
                id='upload-infos',
                children=html. Button('Load Info CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display':  'inline-block', 'margin': '10px'}
        ),
        html.Div([
            dcc.Upload(
                id='upload-bp-ratios',
                children=html. Button('Load Bandpowers and Ratios CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display':  'inline-block', 'margin': '10px'}
        ),
    ]),

    dcc.RadioItems(
        id='plot-selector',
        options=[
            {'label': ' Theta', 'value': 'theta'},
            {'label': ' Alpha', 'value': 'alpha'},
            {'label': ' Beta Low', 'value': 'betaL'},
            {'label': ' Beta High', 'value': 'betaH'},
            {'label': ' Beta', 'value': 'beta'},
            {'label': ' Gamma', 'value': 'gamma'},
            {'label': ' Task Load Index (TLI)', 'value': 'tli'},
            {'label': ' Theta Beta Ratio (TBR)', 'value': 'tbr'},
            {'label': ' Engagement Index (EI)', 'value': 'ei'},
        ],
        value='theta',
        labelStyle={'display': 'inline-block', 'margin': '10px'}
    ),

    dcc.Graph(id='graph-output',
              style={'display':  'flex', 'margin':  'auto', 'width':  '90vw', 'height': '80vh'})
])

@app.callback(
    Output('graph-output', 'figure'),
    Input('plot-selector', 'value'),
    Input('upload-infos', 'contents'),
    Input('upload-bp-ratios', 'contents')
)

def update_graph(selected_plot, info_contents, data_contents):
    info = parse_csv(info_contents, header_row=0)
    data = parse_csv(data_contents, header_row=0)

    if data is None or info is None:
        return {'data': []}

    start_time = info['tmin'].iloc[0]
    data['time_sec'] = data['tmax'] + start_time

    # Interpolate missing values
    for col in all_cols:
        if col in data.columns:
            data[col] = data[col].interpolate(method='linear')

    # Create the plot based on selection
    plot_configs = {
        'theta': {
            'y_cols': ch_theta_cols,
            'title': 'Theta Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'alpha': {
            'y_cols': ch_alpha_cols,
            'title': 'Alpha Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'betaL': {
            'y_cols': ch_betaL_cols,
            'title': 'Beta Low Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'betaH': {
            'y_cols': ch_betaH_cols,
            'title': 'Beta High Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'beta': {
            'y_cols': ch_beta_cols,
            'title': 'Beta Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'gamma': {
            'y_cols': ch_gamma_cols,
            'title': 'Gamma Bandpower',
            'y_label': 'Power (μV²/Hz)',
            'scale_factor': 1e12,
        },
        'tli': {
            'y_cols': ch_tli_cols,
            'title': 'Task Load Index (TLI)',
            'y_label': 'Ratio',
            'scale_factor': 1,
        },
        'tbr': {
            'y_cols': ch_tbr_cols,
            'title': 'Theta Beta Ratio (TBR)',
            'y_label': 'Ratio',
            'scale_factor': 1,
        },
        'ei': {
            'y_cols': ch_ei_cols,
            'title': 'Engagement Index (EI)',
            'y_label': 'Ratio',
            'scale_factor': 1,
        }
    }

    config = plot_configs[selected_plot]

    data_plot = data.copy()

    for col in config['y_cols']:
        if col in data_plot.columns:
            data_plot[col] = data_plot[col] * config['scale_factor']

    # Filtra le colonne y in modo da passare a px.line solo quelle presenti
    y_cols_present = [c for c in config['y_cols'] if c in data_plot.columns]
    if not y_cols_present:
        return {'data': []}

    fig = px.line(data_plot,
                  x='time_sec',
                  y=y_cols_present,
                  labels={'time_sec': 'Time (s)', 'value': config['y_label']},
                  title=config['title'])

    fig.update_traces(line_shape='spline', line_smoothing=0.5)

    fig.update_xaxes(
        dtick=5,
        title_text='Time (s)'
    )

    # Configure y-axis
    fig.update_yaxes(
        title_text=config['y_label'],
    )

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

    unit_label = config['y_label']
    for trace in fig.data:
        trace_name = trace.name
        trace.hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                "Time = %{x:.3f} s<br>"
                f"{unit_label} = " + "%{y}<br>" 
                                     "<extra></extra>"
        )
        trace.customdata = [[trace_name] for _ in range(len(trace.x))]

    return fig


if __name__ == '__main__':
    app.run(debug=True)