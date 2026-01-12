import base64
import io
import pandas as pd
import plotly.express as px
import dash
from dash import dcc, html, Input, Output

# Column definitions for variations file
bp_t7_vars_cols = ['bandpower_vars_T7_theta', 'bandpower_vars_T7_alpha', 'bandpower_vars_T7_beta', 'bandpower_vars_T7_gamma']
bp_t8_vars_cols = ['bandpower_vars_T8_theta', 'bandpower_vars_T8_alpha', 'bandpower_vars_T8_beta', 'bandpower_vars_T8_gamma']
ratio_t7_vars_cols = ['ratio_vars_T7_tbr', 'ratio_vars_T7_tli', 'ratio_vars_T7_ei']
ratio_t8_vars_cols = ['ratio_vars_T8_tbr', 'ratio_vars_T8_tli', 'ratio_vars_T8_ei']
ratio_avg_vars_cols = ['ratio_vars_avg_tbr', 'ratio_vars_avg_tli', 'ratio_vars_avg_ei']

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
app = dash. Dash(__name__)
app.layout = html.Div([
    html. Div([
        html. Div([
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
                id='upload-variations',
                children=html.Button('Load Variations CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display': 'inline-block', 'margin': '10px'}
        ),
    ]),

    dcc.RadioItems(
        id='plot-selector',
        options=[
            {'label': ' T7 Bandpowers Variations', 'value': 'bpt7'},
            {'label': ' T8 Bandpowers Variations', 'value':  'bpt8'},
            {'label': ' T7 Ratios Variations', 'value': 'rt7'},
            {'label':  ' T8 Ratios Variations', 'value': 'rt8'},
            {'label':  ' Average Ratios Variations', 'value': 'ravg'},
        ],
        value='bpt7',
        labelStyle={'display': 'inline-block', 'margin': '10px'}
    ),

    dcc.Graph(id='graph-output',
              style={'display': 'flex', 'margin': 'auto', 'width': '90vw', 'height':  '80vh'})
])

@app.callback(
    Output('graph-output', 'figure'),
    Input('plot-selector', 'value'),
    Input('upload-infos', 'contents'),
    Input('upload-variations', 'contents')
)
def update_graph(selected_plot, info_contents, variations_contents):
    info = parse_csv(info_contents, header_row=0)
    data = parse_csv(variations_contents, header_row=0)

    if data is None or info is None:
        return {'data':  []}

    start_time = info['tmin'].iloc[0]
    data['time_sec'] = data['tmax'] + start_time

    # Interpolate missing values linearly for all variation columns
    all_vars_cols = bp_t7_vars_cols + bp_t8_vars_cols + ratio_t7_vars_cols + ratio_t8_vars_cols + ratio_avg_vars_cols
    for col in all_vars_cols:
        if col in data. columns:
            data[col] = data[col].interpolate(method='linear')

    # Create the plot based on selection
    plot_configs = {
        'bpt7': {
            'y_cols': bp_t7_vars_cols,
            'title': 'T7 Bandpowers Variations',
            'y_label': 'Variation (%)',
            'scale_factor': 1,
        },
        'bpt8': {
            'y_cols': bp_t8_vars_cols,
            'title':  'T8 Bandpowers Variations',
            'y_label': 'Variation (%)',
            'scale_factor': 1,
        },
        'rt7': {
            'y_cols': ratio_t7_vars_cols,
            'title': 'T7 Ratios Variations',
            'y_label': 'Variation (%)',
            'scale_factor': 1,
        },
        'rt8': {
            'y_cols': ratio_t8_vars_cols,
            'title': 'T8 Ratios Variations',
            'y_label': 'Variation (%)',
            'scale_factor': 1,
        },
        'ravg': {
            'y_cols': ratio_avg_vars_cols,
            'title': 'Average Ratios Variations',
            'y_label': 'Variation (%)',
            'scale_factor': 1,
        }
    }

    config = plot_configs[selected_plot]

    data_plot = data.copy()
    for col in config['y_cols']:
        if col in data_plot.columns:
            data_plot[col] = data_plot[col] * config['scale_factor']

    fig = px.line(data_plot, x='time_sec', y=config['y_cols'],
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

    # Configure hover template
    unit_label = config['y_label']
    for trace in fig.data:
        trace_name = trace.name
        trace. hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Time = %{x:.3f} s<br>"
            f"{unit_label} = " + "%{y:.2f}<br>"
            "<extra></extra>"
        )
        trace.customdata = [[trace_name] for _ in range(len(trace.x))]

    return fig


if __name__ == '__main__':
    app. run(debug=True)