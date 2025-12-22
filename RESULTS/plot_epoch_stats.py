import json

# Load data
with open("RESULTS/epoch_stats.json", "r") as f:
    data = json.load(f)

# Convert data to JSON string for embedding
data_json = json.dumps(data, indent=None)

html_template = '''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>EEG Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    
    <style>
        body { margin: 20px; }
        .controls { margin-bottom: 10px; }
        #chart { width: 90vw; height: 80vh; margin: auto; } 
    </style>

    <!-- <style>
        body { margin: 20px; }
        .controls { margin-bottom: 10px; }
        select, button { padding: 8px 16px; margin-right: 10px; font-size: 14px; }
        button.active { background: #4CAF50; color: white; }
        #chart { width: 100%; height: 600px; } 
    </style>  -->
    
</head>
<body>
    <div class="controls">
        <label>Category: </label>
        <select id="categorySelect" onchange="updateChart()">
            <option value="bandpowers">Bandpowers</option>
            <option value="ratios">Ratios</option>
            <option value="ratios_scaled">Ratios (Normalized)</option>
        </select>
        <label style="margin-left:20px">Channel: </label>
        <button class="active" data-channel="T7" onclick="selectChannel('T7')">T7</button>
        <button data-channel="T8" onclick="selectChannel('T8')">T8</button>
        <button data-channel="avg" onclick="selectChannel('avg')">Average</button>
    </div>
    <div id="chart"></div>
    <p id="info" style="color:#666; margin-top:10px;"></p>
    <script>
        const epochData = ''' + data_json + ''';
        const SCALE = 1e12;
        let currentChannel = 'T7';
        function selectChannel(ch) {
            currentChannel = ch;
            document.querySelectorAll('button').forEach(b => b.classList.toggle('active', b.dataset.channel === ch));
            updateChart();
        }
        function updateChart() {
            const cat = document.getElementById('categorySelect').value;
            const avgBtn = document.querySelector('[data-channel="avg"]');
            avgBtn.style.display = cat === 'bandpowers' ? 'none' : 'inline';
            if (cat === 'bandpowers' && currentChannel === 'avg') { selectChannel('T7'); return; }
            const ts = epochData.map(e => e.end_timestamp);
            let traces = [], yTitle = '', title = '';
            if (cat === 'bandpowers') {
                title = currentChannel + ' Bandpowers'; yTitle = 'Power (µV²/Hz)';
                traces = [
                    { y: epochData.map(e => e.bandpowers[currentChannel].theta * SCALE), name: 'Theta' },
                    { y: epochData.map(e => e.bandpowers[currentChannel].alpha * SCALE), name: 'Alpha' },
                    { y: epochData.map(e => e.bandpowers[currentChannel].betaL * SCALE), name: 'Beta Low' },
                    { y: epochData.map(e => e.bandpowers[currentChannel].betaH * SCALE), name: 'Beta High' },
                    { y: epochData.map(e => e.bandpowers[currentChannel].gamma * SCALE), name: 'Gamma' }
                ];
            } else if (cat === 'ratios') {
                title = (currentChannel === 'avg' ? 'Average' : currentChannel.toUpperCase()) + ' Ratios'; yTitle = 'Ratio';
                traces = [
                    { y: epochData.map(e => e.ratios[currentChannel].tbr), name: 'Theta Beta Ratio' },
                    { y: epochData.map(e => e.ratios[currentChannel].bar), name: 'Beta Alpha Ratio' },
                    { y: epochData.map(e => e.ratios[currentChannel].tli), name: 'Task Load Index (Theta Alpha Ratio)' },
                    { y: epochData.map(e => e.ratios[currentChannel].ei), name: 'Engangement Index (Beta / (Alpha + Theta))' }
                ];
            } else {
                title = (currentChannel === 'avg' ? 'Average' : currentChannel.toUpperCase()) + ' Ratios (Emotiv Scaled)'; yTitle = 'Ratio (0-1)';
                traces = [
                    { y: epochData.map(e => e.ratios_scaled[currentChannel].tbr), name: 'Theta Beta Ratio' },
                    { y: epochData.map(e => e.ratios_scaled[currentChannel].bar), name: 'Beta Alpha Ratio' },
                    { y: epochData.map(e => e.ratios_scaled[currentChannel].tli), name: 'Task Load Index (Theta Alpha Ratio)' },
                    { y: epochData.map(e => e.ratios_scaled[currentChannel].ei), name: 'Engangement Index (Beta / (Alpha + Theta))' }
                ];
            }
            traces.forEach(t => { 
                t.x = ts; 
                t.mode = 'lines';
                t.line = { shape: 'linear' };
            });
            Plotly.newPlot('chart', traces, {
                title: title, 
                xaxis: { title: 'Time (s)' }, 
                yaxis: { title: yTitle },
                hovermode: 'x unified',
                legend: { orientation: 'h', y: 1.12, x: 0.5, xanchor: 'center' }
            }, { responsive: true, scrollZoom: true });
        }
        updateChart();
    </script>
</body>
</html>'''

# Save the HTML file
with open("RESULTS/plots.html", "w", encoding="utf-8") as f:
    f.write(html_template)

print("Dashboard saved to RESULTS/plots.html")
print(f"Contains {len(data)} data points")
