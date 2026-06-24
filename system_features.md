# System Architecture & Feature Models

This document intricately outlines all 18 requested smart-tracking behaviors, detailing exactly which machine learning models, geometric heuristics, and frameworks were implemented in our [main.py](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/main.py) tracking pipeline.

## 1. Feature Mapping Table

| #  | Feature                 | Model/Tech Running in Your System               | Status Overview |
|:---|:------------------------|:------------------------------------------------|:----------------|
| 1  | Social distancing       | YOLOv8 + Pixel-Distance Math                    | **✅ Present** - Evaluates pixel radius between centers. |
| 2  | Heatmap                 | OpenCV (Cumulative arrays)                      | **✅ Present** - Generates physical traffic hotspots. |
| 3  | Age/Gender              | DeepFace (Facenet backend)                      | **✅ Present** - Runs in background thread via `AgeGenderAnalyzer`. Estimates age (int) and gender (Male/Female) per face crop. Enabled via `FEATURES["age_gender"] = True`. |
| 4  | Emotion                 | *None* (Previously DeepFace FER)                | **❌ Removed** - Never enabled at your request. |
| 5  | Mask detection          | YOLOv8 Classification Model                     | **✅ Present** - Uses YOLO structure (not MobileNetV2). |
| 6  | Object tracking         | ByteTrack                                       | **✅ Present** - Much faster and more modern than DeepSORT. |
| 7  | Zone counting           | Polygon geometry (Point-in-polygon)             | **✅ Present** - Calculates if trackers overlap predefined regions. |
| 8  | Historical analytics    | Streamlit + Excel Export (`openpyxl`)           | **✅ Present** - Live dashboard & physical Excel output with embedded face thumbnails. CSV export also available via `export_data.py`. |
| 9  | Alert system            | Python Rule Engine + SQLite logs                | **✅ Present** - Evaluates capacities & logs severity. |
| 10 | Multi-camera            | Python `multiprocessing` Array Engine           | **✅ Present** - Scalable to multiple RTSP cameras by isolating each tracking pipeline onto its own CPU thread. |
| 11 | Face database           | Haar Cascade Face Cropper + SQLite              | **✅ Present** - Saves isolated faces and embeds directly into `.xlsx`. |
| 12 | Universal object labels | YOLOv8 COCO (80 classes)                        | **✅ Present** - YOLOv8 natively analyzes 80 classes, we filter for "person". |
| 13 | Fall detection          | Geometric Aspect Ratio Heuristics               | **✅ Present** - Uses bounding-box math (width > height). |
| 14 | Loitering detection     | VideoMAE (3D CNN Action Recognition)            | **✅ Present** - Handled natively by our advanced video classification module. |
| 15 | Crowd state classifier  | VideoMAE (3D CNN Action Recognition)            | **✅ Present** - Identifies Running, Falling, Tripping via GPU (not optical flow). |
| 16 | Crowd flow prediction   | Scikit-Learn (Linear Regression)                | **✅ Present** - Mathematically predicts +5 mins ahead based on db timestamps. |
| 17 | Violence/aggression     | VideoMAE (3D CNN Action Recognition)            | **✅ Present** - Evaluates 16-frame buffers to classify Fighting/Wrestling. |
| 18 | Behavior timeline replay| SQLite event log ([tracking_logs](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/export_to_excel.py#6-58), [alerts](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/database.py#187-196))    | **✅ Present** - All history is saved to the `.db` permanently. |

---

## 2. Minor to Major Pipeline Details

### Major Modules (The Brains)
- **PersonDetector ([yolov8n.pt](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/yolov8n.pt))**: The very first step of the pipeline. Loads ultralytics logic onto the GPU/CPU to draw rapid bounding boxes around anything matching the [person](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/utils.py#10-44) class in the COCO dataset.
- **PeopleTracker (`ByteTrack`)**: Takes the bounding boxes from YOLO and assigns a persistent numerical ID to each person. This stops the people from being "double-counted" when they overlap.
- **ActionRecognizer (`VideoMAE`)**: A massive `transformers` deep-learning model (`MCG-NJU/videomae-base-finetuned-kinetics`). Every frame is scaled to 224x224 and dumped into a 16-frame memory array. Every half second, the array is pushed onto the GPU, which structurally assesses whether the people inside it are fighting, running, or loitering.

### Minor Analytics (The Mathematics)
- **ZoneCounter (`Shapely` Geometry)**: Every time the Tracker assigns coordinates to an ID, this module uses simple high-school geometry (`is_point_inside_polygon`) to check if their foot falls inside the `Entrance`, `Center`, or `Exit` polygons.
- **SocialDistance**: Mathematically iterates through all detected bounding boxes on screen and uses `math.hypot(x2-x1, y2-y1)` to gauge if they are fewer than ~50 pixels apart, triggering a warning if so.
- **FlowPrediction (`Scikit-Learn`)**: Queries the last 500 rows of the `SQLite` Database to map a continuous `X, Y` axis of time vs. occupancy, drawing a line of best fit to guess where the crowd will be in `T + 5` minutes.

### The Connector Frameworks
- **Database Engine ([database.py](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/database.py))**: An asynchronous SQLite wrapper that securely dumps thousands of telemetry entries per second to `crowd.db`. **Garbage Collection** is fully integrated, continuously deleting rows older than 7 days to permanently prevent memory bloat over months of continuous operation.
- **Telemetry State ([system_state](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/database.py#90-100))**: A hyper-fast key-value table inside SQLite. Streamlit seamlessly queries this to display PyTorch outputs live, decoupled entirely from the heavy object-detection Python threads.

### Enterprise Safeguards & Scaling
- **Anti-Stutter Multithreading**: The massive PyTorch matrices (like `VideoMAE` and SciKit-Learn Flow Prediction) are pushed entirely into asynchronous Python `threading.Thread` blocks. This ensures the 30-fps camera feed *never* drops frames waiting for the AI to calculate.
- **Camera Reconnect Logic**: Natively wrapped OpenCV in an exponential back-off loop. Instead of cleanly shutting down when an RTSP packet drops, the system will aggressively ping the IP camera at 2s, 4s, 8s, 16s, up to 30s intervals to rebuild the connection without losing tracker context.
- **Process Clustering (Multi-Camera)**: The [main.py](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/main.py) loop does not execute directly anymore. Instead, it operates inside a `Multiprocessing` queue that spins up an exact, isolated clone of the entire tracking suite for every camera defined inside [config.py](file:///c:/Users/Admin/.gemini/antigravity/scratch/crowd_tracker/config.py). They run simultaneously outside the Python Global Interpreter Lock (GIL).
