import base64
import io

import pandas as pd
import plotly.express as px
import dash
from dash import dcc, html, Input, Output

eeg_heads = ['EEG.T7', 'EEG.T8']
pbt7_heads = ['POW.T7.Theta', 'POW.T7.Alpha', 'POW.T7.BetaL', 'POW.T7.BetaH', 'POW.T7.Gamma']
pbt8_heads = ['POW.T8.Theta', 'POW.T8.Alpha', 'POW.T8.BetaL', 'POW.T8.BetaH', 'POW.T8.Gamma']
motion_heads = ['MOT.Q0', 'MOT.Q1', 'MOT.Q2', 'MOT.Q3']
pm_scaled_heads = ['PM.Attention.Scaled', 'PM.CognitiveStress.Scaled']
pm_raw_heads = ['PM.Attention.Raw', 'PM.CognitiveStress.Raw']
eq_heads = ['EQ.T7', 'EQ.T8']

def parse_csv(contents, header_row=1):
    if contents is None:
        return None
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        s = io.StringIO(decoded.decode('utf-8', errors='ignore'))
        return pd.read_csv(s, header=header_row)
    except Exception as e:
        print(f"Errore nel parsing: {e}")
        return None

# Dash App Setup

app = dash.Dash(__name__)
app.layout = html.Div([
    html.Div([
        html.Div([
            dcc.Upload(
                id='upload-record',
                children=html.Button('Load Record CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display': 'inline-block', 'margin': '10px'}
        ),
        html.Div([
            dcc.Upload(
                id='upload-marker',
                children=html.Button('Load Marker CSV'),
                multiple=False,
                accept='.csv',
            )],
            style={'display': 'inline-block', 'margin': '10px'}
        ),
        dcc.Checklist(
            id='show-markers',
            options=[{'label': 'Show Markers', 'value': 'enabled'}],
            value=['enabled'],
            style={'display': 'inline-block', 'margin': '10px'}
        )
    ]),

    dcc.RadioItems(
        id='plot-selector',
        options=[
            {'label': ' EEG Signals', 'value': 'eeg'},
            {'label': ' T7 Power Bands', 'value': 'bpt7'},
            {'label': ' T8 Power Bands', 'value': 'bpt8'},
            {'label': ' Motion', 'value': 'mot'},
            {'label': ' Performance Indexes (Raw)', 'value': 'pmr'},
            {'label': ' Performance Indexes (Normalized)', 'value': 'pms'},
            {'label': ' EEG Quality', 'value': 'eq'},
        ],
        value='eeg',
        labelStyle={'display': 'inline-block', 'margin': '10px'}
    ),

    dcc.Graph(id='graph-output',
              style={'display': 'flex', 'margin': 'auto', 'width': '90vw', 'height': '80vh'})
])

@app.callback(
    Output('graph-output', 'figure'),
    Input('plot-selector', 'value'),
    Input('upload-record', 'contents'),
    Input('upload-marker', 'contents'),
    Input('show-markers', 'value')
)

def update_graph(selected_plot, record_contents, marker_contents, show_markers):
    record_data = parse_csv(record_contents, header_row=1)
    marker_data = parse_csv(marker_contents, header_row=0)

    if record_data is None:
        return { 'data': [] }

    start_time = record_data['Timestamp'].iloc[0]
    record_data['time_sec'] = record_data['Timestamp'] - start_time

    # Interpolate missing data

    for band in pbt7_heads + pbt8_heads:
        if band in record_data.columns:
            record_data[band] = record_data[band].interpolate(method='linear')

    for quaternion in motion_heads:
        if quaternion in record_data.columns:
            record_data[quaternion] = record_data[quaternion].interpolate(method='linear')

    for metric in pm_scaled_heads + pm_raw_heads:
        if metric in record_data.columns:
            record_data[metric] = record_data[metric].interpolate(method='linear')

    for qual in eq_heads:
        if qual in record_data.columns:
            record_data[qual] = record_data[qual].interpolate(method='linear')

    # Print plots based on selection

    if selected_plot == 'eeg':
        fig = px.line(record_data, x='time_sec', y=eeg_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Amplitude (μV)'},
                      title='EEG Signals')
    elif selected_plot == 'bpt7':
        fig = px.line(record_data, x='time_sec', y=pbt7_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Power (μV²/Hz)'},
                      title='T7 Power Band')
    elif selected_plot == 'bpt8':
        fig = px.line(record_data, x='time_sec', y=pbt8_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Power (μV²/Hz)'},
                      title='T8 Power Band')
    elif selected_plot == 'mot':
        fig = px.line(record_data, x='time_sec', y=motion_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Quaternions (1)'},
                      title='Spatial Location',
                      range_y=[-1, 1])
    elif selected_plot == 'pmr':
        fig = px.line(record_data, x='time_sec', y=pm_raw_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Att/CS (1)'},
                      title='Performance Indexes (Raw)')
    elif selected_plot == 'pms':
        fig = px.line(record_data, x='time_sec', y=pm_scaled_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Att/CS (1)'},
                      title='Performance Indexes (Normalized)',
                      range_y=[0, 1])
    elif selected_plot == 'eq':
        fig = px.line(record_data, x='time_sec', y=eq_heads,
                      labels={'time_sec': 'Time (s)', 'value': 'Quality (0-4)'},
                      title='EEG Quality',
                      range_y=[-0.1, 4.1])

    if marker_data is not None and show_markers:
        for row in marker_data.iterrows():
            marker_start_timestamp = row[1].get('timestamp')
            marker_duration = row[1].get('duration', 0)
            marker_type = row[1].get('type', '')
            marker_value = row[1].get('marker_value', '')

            if pd.isna(marker_start_timestamp):
                continue

            x0 = marker_start_timestamp - start_time
            if marker_duration == 0:
                fig.add_vline(x=x0, line_width=1, line_dash="dash", line_color="red",
                              annotation_text=f"Marker: {marker_type}<br>Value: {marker_value}",
                              annotation_position="top right",
                              annotation_align="left")
            else:
                x1 = marker_start_timestamp + marker_duration - start_time
                fig.add_vrect(x0=x0, x1=x1, fillcolor="LightSalmon", opacity=0.5,
                              layer="below", line_width=0,
                              annotation_text=f"Marker: {marker_type}<br>Value: {marker_value}",
                              annotation_position="top left",
                              annotation_align="left")

    fig.update_layout(
        margin_autoexpand=True,
        legend=dict(
            title=None,
            x=0.98, y=0.98,
            bgcolor='rgba(255, 255, 255, 0.5)',
            bordercolor='rgba(0, 0, 0, 0.2)',
            borderwidth=1,
            xanchor='right',
            yanchor='top'),
    )

    units_dict = {"eeg": "μV", "bpt7": "μV²/Hz", "bpt8": "μV²/Hz", "mot": "", "pmr": "","pms": "", "eq": ""}
    unit_label = units_dict.get(selected_plot, "")

    for trace in fig.data:
        trace_name = trace.name
        trace.hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Time = %{x:.3f} s<br>"
            "Amplitude = %{y:.3f} " + f"{unit_label}<br>"
            "<extra></extra>"
        )
        trace.customdata = [[trace_name] for _ in range(len(trace.x))]

    return fig

if __name__ == '__main__':
    app.run(debug=True)
