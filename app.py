"""
Flask Web App for Fabric Defect Detection
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_file, render_template_string
import cv2
import numpy as np
import base64
import io
import os
import tempfile
from detector import FabricDefectDetector

app = Flask(__name__)
detector = FabricDefectDetector()

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fabric Defect Detection</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');

  :root {
    --bg: #0a0c10;
    --surface: #111318;
    --border: #1e2330;
    --accent: #00d4aa;
    --accent2: #ff4d6d;
    --text: #c8d6e5;
    --muted: #4a5568;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Rajdhani', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Grid overlay */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(0,212,170,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,212,170,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  header {
    position: relative;
    z-index: 10;
    padding: 32px 48px 24px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 16px;
  }

  .logo-icon {
    width: 44px;
    height: 44px;
    background: linear-gradient(135deg, var(--accent), #0099ff);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
  }

  h1 {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #fff;
  }
  h1 span { color: var(--accent); }

  .badge {
    margin-left: auto;
    font-family: 'Share Tech Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    border: 1px solid var(--accent);
    padding: 4px 12px;
    border-radius: 20px;
    letter-spacing: 2px;
  }

  main {
    position: relative;
    z-index: 5;
    max-width: 1200px;
    margin: 0 auto;
    padding: 40px 48px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 32px;
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 28px;
    position: relative;
    overflow: hidden;
  }

  .panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
  }

  .panel-title {
    font-size: 13px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent);
    font-weight: 600;
    margin-bottom: 20px;
    font-family: 'Share Tech Mono', monospace;
  }

  /* Upload zone */
  .upload-zone {
    border: 2px dashed var(--border);
    border-radius: 8px;
    padding: 48px 24px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s;
    position: relative;
  }

  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    background: rgba(0, 212, 170, 0.04);
  }

  .upload-zone input {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }

  .upload-icon { font-size: 48px; margin-bottom: 12px; }

  .upload-text {
    font-size: 16px;
    color: var(--text);
    margin-bottom: 6px;
    font-weight: 600;
  }

  .upload-sub {
    font-size: 13px;
    color: var(--muted);
    font-family: 'Share Tech Mono', monospace;
  }

  .btn {
    width: 100%;
    margin-top: 20px;
    padding: 14px;
    background: linear-gradient(135deg, var(--accent), #0099ff);
    color: #000;
    border: none;
    border-radius: 8px;
    font-family: 'Rajdhani', sans-serif;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.1s;
  }

  .btn:hover { opacity: 0.9; transform: translateY(-1px); }
  .btn:active { transform: translateY(0); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

  /* Preview */
  #preview-img {
    width: 100%;
    border-radius: 8px;
    display: none;
    margin-top: 16px;
    border: 1px solid var(--border);
  }

  /* Result panel */
  .result-box {
    display: none;
    animation: fadeIn 0.4s ease;
  }

  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .verdict {
    text-align: center;
    padding: 28px;
    border-radius: 10px;
    margin-bottom: 20px;
    border: 2px solid;
  }

  .verdict.defective {
    background: rgba(255, 77, 109, 0.08);
    border-color: var(--accent2);
  }

  .verdict.ok {
    background: rgba(0, 212, 170, 0.08);
    border-color: var(--accent);
  }

  .verdict-icon { font-size: 52px; margin-bottom: 8px; }

  .verdict-label {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 4px;
    text-transform: uppercase;
  }

  .verdict.defective .verdict-label { color: var(--accent2); }
  .verdict.ok .verdict-label { color: var(--accent); }

  .verdict-conf {
    font-family: 'Share Tech Mono', monospace;
    font-size: 14px;
    color: var(--muted);
    margin-top: 6px;
  }

  /* Metric bars */
  .metric {
    margin-bottom: 14px;
  }

  .metric-header {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-family: 'Share Tech Mono', monospace;
    margin-bottom: 5px;
    color: var(--muted);
  }

  .metric-bar {
    height: 6px;
    background: var(--border);
    border-radius: 3px;
    overflow: hidden;
  }

  .metric-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--accent), #0099ff);
    transition: width 0.8s cubic-bezier(0.16, 1, 0.3, 1);
  }

  /* Reasons */
  .reasons {
    margin-top: 16px;
  }

  .reason-item {
    padding: 10px 14px;
    background: rgba(255,77,109,0.07);
    border-left: 3px solid var(--accent2);
    border-radius: 0 6px 6px 0;
    margin-bottom: 8px;
    font-size: 13px;
    font-family: 'Share Tech Mono', monospace;
    color: #e2a8b2;
    line-height: 1.5;
  }

  .reason-item.ok {
    background: rgba(0,212,170,0.07);
    border-color: var(--accent);
    color: #7ecfc3;
  }

  /* Defect map */
  #defect-map-img {
    width: 100%;
    border-radius: 8px;
    display: none;
    border: 1px solid var(--border);
    margin-top: 12px;
  }

  /* Loading */
  .spinner {
    display: none;
    text-align: center;
    padding: 40px;
    font-family: 'Share Tech Mono', monospace;
    color: var(--accent);
    font-size: 14px;
    letter-spacing: 2px;
  }

  .spinner::before {
    content: '';
    display: block;
    width: 40px; height: 40px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    margin: 0 auto 16px;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  @media (max-width: 768px) {
    main { grid-template-columns: 1fr; padding: 20px; }
    header { padding: 20px; }
  }
</style>
</head>
<body>

<header>
  <div class="logo-icon">🔬</div>
  <h1>Fabric <span>Defect</span> Detection</h1>
  <div class="badge">AI POWERED</div>
</header>

<main>
  <!-- Upload Panel -->
  <div class="panel">
    <div class="panel-title">// Input Image</div>
    <div class="upload-zone" id="dropzone">
      <input type="file" id="file-input" accept="image/*">
      <div class="upload-icon">🖼️</div>
      <div class="upload-text">Drop fabric image here</div>
      <div class="upload-sub">PNG · JPG · BMP · TIFF</div>
    </div>
    <img id="preview-img" alt="Preview">
    <button class="btn" id="analyze-btn" disabled>⚡ Analyze Fabric</button>
  </div>

  <!-- Results Panel -->
  <div class="panel">
    <div class="panel-title">// Analysis Results</div>

    <div class="spinner" id="spinner">SCANNING FABRIC...</div>

    <div class="result-box" id="result-box">
      <div class="verdict" id="verdict-box">
        <div class="verdict-icon" id="verdict-icon"></div>
        <div class="verdict-label" id="verdict-label"></div>
        <div class="verdict-conf" id="verdict-conf"></div>
      </div>

      <div class="panel-title" style="margin-top:20px;">// Defect Metrics</div>
      <div id="metrics-container"></div>

      <div class="panel-title" style="margin-top:20px;">// Detection Log</div>
      <div id="reasons-container"></div>

      <div class="panel-title" style="margin-top:20px;">// Defect Heat Map</div>
      <img id="defect-map-img" alt="Defect Map">
    </div>

    <div id="idle-msg" style="text-align:center; padding:60px 20px; color:var(--muted); font-family:'Share Tech Mono',monospace; font-size:13px; letter-spacing:1px;">
      Upload a fabric image to begin analysis
    </div>
  </div>
</main>

<script>
const fileInput = document.getElementById('file-input');
const analyzeBtn = document.getElementById('analyze-btn');
const previewImg = document.getElementById('preview-img');
const dropzone = document.getElementById('dropzone');
const spinner = document.getElementById('spinner');
const resultBox = document.getElementById('result-box');
const idleMsg = document.getElementById('idle-msg');

let selectedFile = null;

fileInput.addEventListener('change', e => {
  selectedFile = e.target.files[0];
  if (!selectedFile) return;
  previewImg.src = URL.createObjectURL(selectedFile);
  previewImg.style.display = 'block';
  analyzeBtn.disabled = false;
});

['dragenter','dragover'].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.add('drag-over');
}));
['dragleave','drop'].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.remove('drag-over');
}));
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) {
    selectedFile = file;
    previewImg.src = URL.createObjectURL(file);
    previewImg.style.display = 'block';
    analyzeBtn.disabled = false;
  }
});

analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  spinner.style.display = 'block';
  resultBox.style.display = 'none';
  idleMsg.style.display = 'none';

  const formData = new FormData();
  formData.append('image', selectedFile);

  try {
    const res = await fetch('/analyze', { method: 'POST', body: formData });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderResult(data);
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    spinner.style.display = 'none';
    analyzeBtn.disabled = false;
  }
});

function renderResult(data) {
  // Verdict
  const vBox = document.getElementById('verdict-box');
  const vIcon = document.getElementById('verdict-icon');
  const vLabel = document.getElementById('verdict-label');
  const vConf = document.getElementById('verdict-conf');

  vBox.className = 'verdict ' + (data.is_defective ? 'defective' : 'ok');
  vIcon.textContent = data.is_defective ? '⚠️' : '✅';
  vLabel.textContent = data.label;
  vConf.textContent = `Confidence: ${data.confidence}%  ·  Score: ${data.defect_score}`;

  // Metrics
  const m = data.metrics;
  const metricDefs = [
    { label: 'Texture Irregularity', value: Math.min(m.texture_score / 30, 1) },
    { label: 'Edge Anomaly Ratio', value: Math.min(m.edge_ratio / 0.15, 1) },
    { label: 'Color Anomaly Ratio', value: Math.min(m.color_anomaly_ratio / 0.1, 1) },
    { label: 'Pattern Disruption',  value: Math.max(0, 1 - m.pattern_score / 0.3) },
  ];
  const mc = document.getElementById('metrics-container');
  mc.innerHTML = metricDefs.map(m => `
    <div class="metric">
      <div class="metric-header">
        <span>${m.label}</span>
        <span>${(m.value * 100).toFixed(1)}%</span>
      </div>
      <div class="metric-bar">
        <div class="metric-fill" style="width:${m.value * 100}%"></div>
      </div>
    </div>
  `).join('');

  // Reasons
  const rc = document.getElementById('reasons-container');
  rc.innerHTML = data.reasons.map(r => `
    <div class="reason-item ${data.is_defective ? '' : 'ok'}">▸ ${r}</div>
  `).join('');

  // Defect map
  if (data.defect_map_b64) {
    const mapImg = document.getElementById('defect-map-img');
    mapImg.src = 'data:image/png;base64,' + data.defect_map_b64;
    mapImg.style.display = 'block';
  }

  resultBox.style.display = 'block';
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save temp file
    suffix = os.path.splitext(file.filename)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = detector.analyze(tmp_path)

        # Convert defect map to base64
        defect_map_colored = cv2.applyColorMap(result["defect_map"], cv2.COLORMAP_JET)
        _, buf = cv2.imencode(".png", defect_map_colored)
        defect_map_b64 = base64.b64encode(buf).decode("utf-8")

        return jsonify({
            "is_defective": result["is_defective"],
            "label": result["label"],
            "confidence": result["confidence"],
            "defect_score": result["defect_score"],
            "reasons": result["reasons"],
            "metrics": result["metrics"],
            "defect_map_b64": defect_map_b64,
            "image_size": result["image_size"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  🔬 Fabric Defect Detection System")
    print("  Open: http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
