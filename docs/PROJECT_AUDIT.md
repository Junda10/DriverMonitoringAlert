# Project Audit and Productionization Plan

## Current repository snapshot

```text
DriverMonitoringAlert/
├── CNN+SVM.ipynb                  # Colab training notebook for ResNet18 feature extractor + SVM
├── Data_Preprocessing.ipynb       # Colab preprocessing notebook for balanced/custom dataset creation
└── live_track/
    ├── app.py                     # FastAPI app serving prediction API + static frontend
    ├── requirements.txt           # Current runtime dependency list
    ├── frontend/index.html        # Browser UI for photo, video, and live camera inference
    ├── alert.mp3                  # Backend alert sound
    ├── frontend/alert.mp3         # Frontend alert sound copy
    ├── PretrainCNN_99.75.pth      # Trained CNN weights (~43 MB)
    ├── PretrainCNNSVM.pkl         # Trained SVM classifier (~432 KB)
    └── yolov8m.pt                 # YOLOv8 medium checkpoint (~50 MB)
```

## What the project does

The project is a distracted-driver monitoring demo. The runtime app accepts image frames from a browser UI, detects whether a person is present using YOLOv8, extracts visual features with a ResNet18 CNN, classifies driver behavior with an SVM, and triggers/logs alerts for non-normal behavior.

Current behavior classes in `live_track/app.py`:

- `Normal Driving`
- `Operating the Radio`
- `Reaching Behind`
- `Unknown Behavior` when confidence is below threshold
- `No person` when YOLO does not detect a person

Runtime endpoints:

- `POST /predict/` — classify one uploaded frame/image.
- `GET /latency/` — return average prediction latency for the active process.
- `GET /start_video_session/` — start a new CSV log file for video/live tracking.
- `/` — static browser UI from `frontend/index.html`.

## Production-readiness issues found

1. The runtime code is concentrated in one script with hard-coded relative paths, so it only runs correctly from the `live_track/` directory.
2. Training notebooks are stored at the repository root and still use Google Colab / Google Drive absolute paths.
3. Model artifacts are mixed with app source code.
4. Generated files are not ignored yet (`__pycache__`, future `logged_frames/`, CSV logs, notebook checkpoints, etc.).
5. Dependency list is minimal and missing at least `ultralytics`; versions are unpinned.
6. There is no top-level README, architecture explanation, or setup/run guide.
7. There are duplicate audio assets and a typo file `frontend/torun.txxt` that needs review before cleanup.
8. The backend plays audio with `pygame`, while the frontend also plays audio; this may be fragile on headless servers.

## Target professional layout

Recommended structure for the next iterations:

```text
DriverMonitoringAlert/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   └── driver_monitoring_alert/
│       ├── __init__.py
│       ├── api.py                 # FastAPI routes and app factory
│       ├── inference.py           # model loading + prediction pipeline
│       ├── config.py              # paths, thresholds, cooldowns
│       └── logging_utils.py       # CSV/frame logging helpers
├── web/
│   └── index.html                 # frontend app
├── models/
│   ├── PretrainCNN_99.75.pth
│   ├── PretrainCNNSVM.pkl
│   └── yolov8m.pt
├── assets/
│   └── alert.mp3
├── notebooks/
│   ├── CNN+SVM.ipynb
│   └── Data_Preprocessing.ipynb
├── docs/
│   └── PROJECT_AUDIT.md
└── scripts/
    └── run_api.py or run.sh       # simple local launch command
```

## Verification targets

- Import the package without loading model artifacts where possible.
- Start the API from the repository root with one documented command.
- Keep model files available locally but document that GitHub may require Git LFS or external release assets for larger checkpoints.
- Add a smoke check for app creation/config paths if full ML inference is too heavy for CI.

## Iteration 2 organization changes

The repository has been moved into the target production-oriented layout:

- Runtime API: `src/driver_monitoring_alert/api.py`
- Python package metadata: `src/driver_monitoring_alert/__init__.py`
- Browser UI: `web/index.html`
- Frontend audio asset: `web/alert.mp3`
- Backend/local audio asset: `assets/alert.mp3`
- Model artifacts: `models/PretrainCNN_99.75.pth`, `models/PretrainCNNSVM.pkl`, `models/yolov8m.pt`
- Training/preprocessing notebooks: `notebooks/`
- Legacy command note from the original typo file: `docs/legacy_run_commands.txt`
- Runtime dependencies: top-level `requirements.txt`
- Generated Python cache removed from source control.

`api.py` now resolves paths from the repository root instead of depending on the process working directory, and runtime logs/annotated frames are written under `runtime/logged_frames/`.

## Iteration 3 production polish

Added production-facing repository support files:

- `scripts/run_api.py` starts the FastAPI application from the repository root and sets `PYTHONPATH` for the `src/` layout, including reload mode support.
- `scripts/check_setup.py` performs a lightweight smoke check without importing the heavy inference module or loading model weights.
- `pyproject.toml` defines package metadata for the `src/` layout.
- `README.md` now documents features, architecture, setup, usage, API endpoints, model/data notes, validation, limitations, and roadmap.

Verification completed:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/check_setup.py
python3 scripts/run_api.py --help
PYTHONPATH=src python3 -c 'import driver_monitoring_alert; print(driver_monitoring_alert.__version__)'
```

All three commands succeeded. A separate Python `tomllib` metadata check was attempted but the local `python3` runtime does not include `tomllib` (Python <3.11); `scripts/check_setup.py` now performs lightweight metadata checks without requiring that module.
