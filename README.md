# Driver Monitoring Alert

A production-oriented computer vision demo for detecting distracted-driver behavior from photos, uploaded videos, or a live webcam stream.

The application combines:

- **YOLOv8** for person detection
- **ResNet18** as a CNN feature extractor
- **SVM classification** for driver behavior prediction
- **FastAPI** for the backend API
- A lightweight **HTML/JavaScript web UI** for photo, video, and live-camera inference

> This repository has been organized for GitHub portfolio presentation while preserving the original trained model artifacts and notebooks.

## Features

- Detects whether a person is present in each frame.
- Classifies driver behavior into:
  - `Normal Driving`
  - `Operating the Radio`
  - `Reaching Behind`
  - `Unknown Behavior` for low-confidence predictions
- Supports three demo modes in the browser:
  - Photo upload
  - Video upload with frame-by-frame processing
  - Live webcam tracking
- Plays an alert for distracted / non-normal behavior.
- Logs annotated frames and per-frame metrics to CSV.
- Exposes simple API endpoints for integration or testing.

## Demo Architecture

```text
Browser UI ──uploads frames──> FastAPI /predict/
                                  │
                                  ├── YOLOv8 person detection
                                  ├── ResNet18 feature extraction
                                  ├── SVM behavior classification
                                  ├── annotated frame + CSV logging
                                  └── JSON prediction response
```

## Project Structure

```text
DriverMonitoringAlert/
├── README.md
├── pyproject.toml
├── requirements.txt
├── scripts/
│   ├── run_api.py             # Local API/web demo launcher
│   └── check_setup.py         # Lightweight repository smoke check
├── src/
│   └── driver_monitoring_alert/
│       ├── __init__.py
│       └── api.py             # FastAPI app and inference pipeline
├── web/
│   ├── index.html             # Photo/video/live browser UI
│   └── alert.mp3              # Frontend alert sound
├── assets/
│   └── alert.mp3              # Backend/local alert sound
├── models/
│   ├── PretrainCNN_99.75.pth  # Trained ResNet18 feature extractor weights
│   ├── PretrainCNNSVM.pkl     # Trained SVM classifier
│   └── yolov8m.pt             # YOLOv8 person detector checkpoint
├── notebooks/
│   ├── CNN+SVM.ipynb          # Training workflow notebook
│   └── Data_Preprocessing.ipynb
└── docs/
    ├── PROJECT_AUDIT.md       # Cleanup audit and productionization notes
    └── legacy_run_commands.txt
```

Runtime outputs are generated under `runtime/logged_frames/` and are ignored by Git.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Junda10/DriverMonitoringAlert.git
cd DriverMonitoringAlert
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows PowerShell
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> PyTorch installation can vary by operating system, CUDA version, and hardware. If the command above fails for `torch` or `torchvision`, install the correct build from the official PyTorch instructions first, then rerun the requirements command.

### 4. Run the app

```bash
python scripts/run_api.py
```

Open the web UI:

```text
http://localhost:8000
```

For local development with auto-reload:

```bash
python scripts/run_api.py --reload
```

## API Endpoints

### `POST /predict/`

Upload one image/frame and receive a prediction.

Example:

```bash
curl -X POST "http://localhost:8000/predict/" \
  -F "file=@path/to/frame.jpg"
```

Example response:

```json
{
  "class": 0,
  "label": "Normal Driving",
  "score": 97.42,
  "persons": 1,
  "boxes": [[100.0, 50.0, 500.0, 420.0]],
  "timestamp": "20260519_070000_000000",
  "frame": "runtime/logged_frames/frame_...jpg",
  "alert_delay": 0.0,
  "latency_ms": 123.45
}
```

### `GET /latency/`

Returns average prediction latency for the current server process.

### `GET /start_video_session/`

Starts a new CSV tracking log session.

## Model and Data Notes

The included notebooks show the original preprocessing and training flow. They were developed in Google Colab and may require path updates before rerunning locally.

Current bundled model artifacts:

- `models/yolov8m.pt` — YOLOv8 medium checkpoint used for person detection.
- `models/PretrainCNN_99.75.pth` — trained CNN weights loaded into a ResNet18 backbone.
- `models/PretrainCNNSVM.pkl` — SVM classifier trained on CNN features.

If you plan to publish larger future model checkpoints, use **Git LFS** or **GitHub Releases** instead of normal Git blobs.

## Validation / Smoke Check

Run the lightweight repository checks:

```bash
python scripts/check_setup.py
```

This verifies the expected project layout, model artifact presence, README sections, and Python syntax without loading the heavy ML models.

## Limitations

- The current classifier supports a small behavior set: normal driving, operating the radio, and reaching behind.
- The API loads all models at startup, so first launch can be slow and memory usage depends on local hardware.
- Backend audio playback with `pygame` is best-effort and may be unavailable on headless servers. The browser UI also plays alerts.
- The training notebooks still reflect the original Colab workflow and are kept for reproducibility/reference rather than a fully automated training pipeline.
- This is a demo/portfolio project, not a certified driver-safety system.

## Roadmap

Potential future improvements:

- Split inference, model loading, and logging into separate modules.
- Add Docker packaging for consistent deployment.
- Add CI checks for formatting, linting, and smoke tests.
- Add screenshots/GIFs of the web demo.
- Expand behavior classes and evaluate on a held-out dataset.

## License

No explicit license file is currently included. Add a license before public reuse or distribution.
