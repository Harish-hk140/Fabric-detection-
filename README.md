# 🔬 Fabric Defect Detection System

Detect defects in fabric images using computer vision and image processing techniques.

## Features
- Detects **tears, holes, stains, and weave pattern breaks**
- Web UI with drag-and-drop image upload
- CLI tool for single image or batch folder analysis
- Defect **heat map visualization**
- Confidence score and detailed detection log

## How It Works

The system uses a multi-stage analysis pipeline:

| Stage | Technique | Detects |
|---|---|---|
| Texture Analysis | Local standard deviation | Weave irregularities |
| Edge Detection | Canny edge detector | Tears, holes |
| Color Analysis | HSV color space anomalies | Stains, discoloration |
| Pattern Analysis | 2D FFT frequency analysis | Weave pattern breaks |

Results are fused into a single **defect score (0–1)** and a **color heat map**.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 🌐 Web Application
```bash
python app.py
# Open http://localhost:5000
```

### 💻 Command Line
```bash
# Single image
python cli.py fabric_sample.jpg

# Batch folder
python cli.py images/

# Save defect heat map
python cli.py fabric_sample.jpg --save-map
```

### 🧪 Generate Test Images
```bash
python generate_test_images.py
python cli.py test_images/
```

### 🐍 Python API
```python
from detector import FabricDefectDetector

detector = FabricDefectDetector()
result = detector.analyze("fabric.jpg")

print(result["label"])       # "DEFECTIVE" or "NON-DEFECTIVE"
print(result["confidence"])  # e.g. 87.3
print(result["reasons"])     # list of detected issues
```

## Project Structure
```
fabric_defect_detection/
├── detector.py              # Core detection engine
├── app.py                   # Flask web application
├── cli.py                   # Command-line interface
├── generate_test_images.py  # Synthetic test image generator
├── requirements.txt
└── README.md
```

## Detection Thresholds (Tunable)

Edit `detector.py` to adjust sensitivity:

```python
self.defect_threshold = 0.035   # Color anomaly sensitivity
self.texture_threshold = 12.0   # Texture irregularity threshold
self.edge_threshold    = 0.06   # Edge/tear sensitivity
```
