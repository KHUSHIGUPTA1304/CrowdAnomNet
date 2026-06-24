# 🧠 CrowdAnomNet — AI-Powered Crowd Anomaly Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![NIELIT A-Level](https://img.shields.io/badge/NIELIT-A--Level%20Project-4A90D9)](https://nielit.gov.in/)

> A production-ready, enterprise-grade crowd intelligence system built for NIELIT A-Level submission.  
> Real-time person detection, multi-feature analytics, Streamlit dashboard, and one-click reporting — all in one pipeline.

---

## 🚀 Features at a Glance

| Feature | Technology | Status |
|:--------|:-----------|:------:|
| 👤 Person Detection | YOLOv8n (COCO 80-class) | ✅ |
| 🔁 Multi-Object Tracking | ByteTrack | ✅ |
| 🌡️ Crowd Heatmap | OpenCV + supervision HeatMapAnnotator | ✅ |
| 📏 Social Distancing Alerts | Euclidean Distance Math | ✅ |
| 🏷️ Mask / PPE Detection | YOLOv8 Classification | ✅ |
| 🗺️ Zone Counting | supervision PolygonZone | ✅ |
| 🧬 Face Re-ID | DeepFace (Facenet embeddings) + SQLite | ✅ |
| 🧑 Age & Gender Analysis | DeepFace (background thread) | ✅ |
| 🤸 Action Recognition | VideoMAE (3D CNN, 16-frame deque buffer) | ✅ (GPU only) |
| 🔮 Crowd Flow Prediction | Scikit-Learn Linear Regression | ✅ |
| 🤼 Violence / Aggression Detection | VideoMAE Kinetics-400 | ✅ (GPU only) |
| 🚨 Fall Detection | Bounding Box Aspect Ratio Heuristic | ✅ |
| 🔔 Alert System | Rule Engine + SMTP Email + SQLite | ✅ |
| 📊 Live Analytics Dashboard | Streamlit | ✅ |
| 📤 Excel Export | openpyxl (with embedded face thumbnails) | ✅ |
| 📄 PDF Report Export | ReportLab | ✅ |
| 📁 CSV Raw Data Export | Python csv module | ✅ |
| 🔄 Database Auto-Cleanup | 7-day retention policy | ✅ |
| 🎥 Multi-Camera Support | Python multiprocessing | ✅ |
| 📧 Email Alerts | SMTP (Gmail-compatible) | ✅ |

---

## 📸 System Architecture

```
Video Feed (Webcam / RTSP / File)
        │
        ▼
┌─────────────────┐
│  YOLOv8 Detect  │  ← Person bounding boxes (COCO class 0)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   ByteTrack     │  ← Persistent ID assignment per person
└────────┬────────┘
         │
    ┌────┴────────────────────────────────────────────┐
    │              Feature Module Pipeline            │
    │  ┌──────────┐  ┌──────────┐  ┌─────────────┐  │
    │  │ Heatmap  │  │  Zones   │  │  FaceReID   │  │
    │  └──────────┘  └──────────┘  └─────────────┘  │
    │  ┌──────────┐  ┌──────────┐  ┌─────────────┐  │
    │  │SocialDist│  │  Alerts  │  │ Fall/Age/Msk│  │
    │  └──────────┘  └──────────┘  └─────────────┘  │
    │  ┌──────────────────────────────────────────┐  │
    │  │    VideoMAE Action Recognizer (optional) │  │
    │  └──────────────────────────────────────────┘  │
    └─────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│   SQLite DB     │  ← WAL-mode async telemetry logging
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Streamlit     │  ← Live dashboard + PDF / Excel / CSV exports
└─────────────────┘
```

---

## 📦 Installation

### Option 1 — CPU Mode (Recommended for most users)

```bash
git clone https://github.com/muskangupta1304/CrowdAnomNet.git
cd CrowdAnomNet
pip install -r requirements-cpu.txt
```

### Option 2 — GPU Mode (CUDA required, for Action Recognition)

```bash
pip install -r requirements.txt
```

### Download Model Weights

| File | Notes |
|:-----|:------|
| `yolov8n.pt` | Auto-downloaded on first run by Ultralytics |
| `mask_yolov8n.pt` | Place manually in project root for mask detection |

---

## ▶️ Quick Start

### 1. Populate the database with test data (no camera needed)

```bash
python mock_db.py
```

### 2. Launch the Streamlit Dashboard

```bash
streamlit run dashboard.py
```

Open `http://localhost:8501` in your browser.

### 3. Run the Full Live Pipeline (OpenCV window)

```bash
python main.py
```

### 4. Windows One-Click Start

```bat
Start_System.bat
```

---

## ⚙️ Configuration

Edit `config.py` to customize for your deployment:

```python
# Camera sources — 0 = webcam, or use RTSP URL / video file path
VIDEO_SOURCES = [
    {"cam_id": 1, "name": "Entrance", "src": 0},
    # {"cam_id": 2, "name": "Center Hall", "src": "rtsp://..."},
]

# Zone polygon coordinates (pixel coordinates for your camera resolution)
ZONES = [
    {"name": "Entrance", "polygon": np.array([[50,300],[300,300],[300,480],[50,480]]), "max_capacity": 20},
    {"name": "Main Area", "polygon": np.array([[320,50],[600,50],[600,400],[320,400]]),  "max_capacity": 40},
]

# Global alert thresholds
MAX_CAPACITY = 50              # Triggers CRITICAL alert when exceeded
SOCIAL_DISTANCE_MIN_PX = 100   # Minimum pixel distance between persons

# Enable/disable individual features
FEATURES = {
    "heatmap": True,
    "social_distancing": True,
    "zone_counting": True,
    "mask_detection": True,       # Requires mask_yolov8n.pt
    "fall_detection": True,
    "age_gender": True,           # DeepFace — runs in background thread
    "face_reid": True,            # Persistent cross-session Re-ID
    "action_recognition": False,  # GPU + transformers required
    "flow_prediction": True,
    "line_crossing": True,
    "cctv_recording": True,
}

# Email alerts — set credentials via environment variables (never hardcode)
# Windows: $env:CROWDSENSE_SMTP_PASSWORD = "your_app_password"
# Linux:   export CROWDSENSE_SMTP_PASSWORD="your_app_password"
ENABLE_EMAIL_ALERTS = False
```

---

## 📁 Project Structure

```
CrowdAnomNet/
├── main.py                  # Core pipeline orchestrator
├── dashboard.py             # Streamlit live analytics dashboard
├── database.py              # SQLite engine (WAL mode, parameterized queries)
├── config.py                # All system configuration & feature flags
├── utils.py                 # Image cropping, Haar cascade (singleton)
├── mock_db.py               # Test data injector (camera-suffixed keys)
│
├── modules/
│   ├── alert_system.py      # Rule-based alert engine with email dispatch
│   ├── heatmap.py           # supervision HeatMapAnnotator wrapper
│   ├── line_counter.py      # sv.LineZone IN/OUT crossing counter
│   ├── social_distance.py   # Euclidean distance violation checker
│   └── zone_counter.py      # sv.PolygonZone occupancy counter
│
├── detectors/
│   └── person_detector.py   # YOLOv8 person-only detection wrapper
│
├── trackers/
│   └── byte_tracker.py      # ByteTrack wrapper
│
├── analyzers/
│   ├── face_reid.py         # DeepFace Re-ID (thread-safe, locked cache)
│   ├── age_gender.py        # DeepFace age/gender (background thread)
│   ├── mask_detector.py     # YOLOv8 mask classification
│   ├── fall_detector.py     # Aspect-ratio fall heuristic
│   ├── flow_predictor.py    # Sklearn linear regression flow forecast
│   └── action_recognizer.py # VideoMAE 16-frame action classification
│
├── export_to_excel.py       # openpyxl Excel export (thread-safe write lock)
├── export_to_pdf.py         # ReportLab PDF report (multi-camera aggregation)
├── export_data.py           # CSV raw data export (table whitelist validated)
├── cleanup.py               # Temp file and process cleanup (cross-platform)
│
├── requirements.txt         # GPU dependencies
├── requirements-cpu.txt     # CPU-only dependencies
├── system_features.md       # Detailed feature & model documentation
└── Start_System.bat         # Windows one-click launcher
```

---

## 📊 Dashboard Panels

| Panel | What it shows |
|:------|:-------------|
| 📡 Live Feed | Real-time annotated camera stream (normal / heatmap / zones) |
| 👥 People Counter | Current occupancy with trend graph across all cameras |
| 🚦 Crowd State | Normal / Getting Crowded / Overcrowded / Critical badge |
| 🗺️ Zone Analytics | Per-zone occupancy breakdown with overflow warnings |
| 🔔 Alert Log | Timestamped CRITICAL / WARNING event history |
| 📤 Export Panel | One-click **PDF Report**, **CSV Export**, **Excel Export** with face photos |

---

## 🛡️ Key Technical Fixes & Robustness

This system has been hardened with the following production-grade fixes:

- **Thread-safe Re-ID** — `threading.Lock()` prevents duplicate person records under concurrent face processing
- **Thread-safe Excel writes** — Module-level lock prevents `.xlsx` corruption from simultaneous threads
- **Parameterized SQL** — All database queries use `?` placeholders (no f-string SQL)
- **SQLite WAL mode** — Write-Ahead Logging enabled for multi-process camera concurrency
- **Memory leak prevention** — Stale ByteTrack IDs pruned every 300 frames
- **Cross-platform cleanup** — `proc.terminate()` instead of `signal.SIGTERM` (Windows-safe)
- **Exponential back-off** — Camera reconnect retries at 2s → 4s → 8s → 30s
- **Storage creep prevention** — One face crop saved per tracker ID session
- **Dashboard connection caching** — `@st.cache_resource` prevents per-rerun connection leaks
- **Mock data alignment** — `mock_db.py` uses camera-suffixed state keys matching dashboard queries

---

## 🛠️ Tech Stack

| Layer | Technology |
|:------|:-----------|
| Detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| Tracking | [ByteTrack via Supervision](https://github.com/roboflow/supervision) |
| Face Analysis | [DeepFace](https://github.com/serengil/deepface) (Facenet backend) |
| Action Recognition | [VideoMAE — HuggingFace Transformers](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) |
| Computer Vision | [OpenCV](https://opencv.org/) |
| Dashboard | [Streamlit](https://streamlit.io/) |
| Database | SQLite (WAL mode, thread-safe) |
| ML / Statistics | [Scikit-Learn](https://scikit-learn.org/) |
| Reporting | [ReportLab](https://www.reportlab.com/), [openpyxl](https://openpyxl.readthedocs.io/) |
| Deep Learning | [PyTorch](https://pytorch.org/) |

---

## 🎓 Academic Context

This project was developed as the **NIELIT A-Level** final year submission.

> **Course**: A-Level — Advanced Diploma in IT / Computer Science  
> **Institute**: National Institute of Electronics & Information Technology (NIELIT)  
> **Topic**: AI-Based Smart Crowd Anomaly Detection System using Computer Vision

Pre-trained models are used ethically — all weights sourced from their respective open-source repositories with proper attribution.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLOv8 detection model
- [Roboflow Supervision](https://github.com/roboflow/supervision) — ByteTrack & annotation tools
- [HuggingFace](https://huggingface.co/) — VideoMAE model weights
- [DeepFace (Serengil)](https://github.com/serengil/deepface) — Face analysis library
- [Streamlit](https://streamlit.io/) — Dashboard framework

---

<div align="center">
  Made with ❤️ for NIELIT A-Level | © 2026
</div>