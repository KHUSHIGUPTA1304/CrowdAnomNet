"""
Centralized configuration for the Smart Crowd Tracking System.
All thresholds, paths, feature toggles, and zone definitions live here.
"""
import os
import numpy as np

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL = os.path.join(BASE_DIR, "yolov8n.pt")
DATABASE_NAME = os.path.join(BASE_DIR, "crowd.db")
SAVED_FACES_DIR = os.path.join(BASE_DIR, "saved_faces")
HEATMAP_SNAPSHOT_PATH = os.path.join(BASE_DIR, "heatmap_snapshot.jpg")
EXCEL_LOG_PATH = os.path.join(BASE_DIR, "Tracking_Logs_With_Images.xlsx")

# ============================================================
# FEATURE FLAGS  —  toggle modules on/off
# ============================================================
FEATURES = {
    "heatmap": True,
    "social_distancing": True,
    "zone_counting": True,
    "mask_detection": True,        # Enabled; requires mask_yolov8n.pt
    "fall_detection": True,        # Geometric: CPU/GPU safe
    "action_recognition": False,   # Disabled for CPU stability (needs GPU + transformers)
    "flow_prediction": True,       # Sklearn: lightweight
    "age_gender": True,            # DeepFace: runs in background thread
    "line_crossing": True,         # sv.LineZone IN/OUT counter
    "face_reid": True,             # Persistent Re-ID via face embeddings
    "cctv_recording": True,        # Continuous recording in 1-hour chunks
}

# ============================================================
# DETECTION & TRACKING
# ============================================================
CONFIDENCE_THRESHOLD = 0.3         # Minimum YOLO detection confidence
FRAMES_BEFORE_COUNT = 10           # Consecutive frames before ID is "confirmed"
LOST_TRACK_BUFFER = 60             # ByteTrack: frames to remember a lost ID

# ============================================================
# MULTI-CAMERA SOURCES
# ============================================================
VIDEO_SOURCES = [
    {"cam_id": 1, "name": "Entrance", "src": 0},
    # {"cam_id": 2, "name": "Center Hall", "src": "video2.mp4"},  # Add more cameras here
]

# ============================================================
# SOCIAL DISTANCING
# ============================================================
SOCIAL_DISTANCE_MIN_PX = 100       # Minimum pixel distance between centers
VIOLATION_COLOR = (0, 0, 255)      # Red (BGR)

# ============================================================
# ZONE COUNTING  —  hardcoded polygon coordinates
# ============================================================
ZONES = [
    {
        "name": "Entrance",
        "polygon": np.array([[50, 300], [300, 300], [300, 480], [50, 480]]),
        "color": (0, 255, 0),        # Green
        "max_capacity": 20,
    },
    {
        "name": "Main Area",
        "polygon": np.array([[320, 50], [600, 50], [600, 400], [320, 400]]),
        "color": (255, 165, 0),      # Orange
        "max_capacity": 40,
    },
]

# ============================================================
# ALERT SYSTEM
# ============================================================
MAX_CAPACITY = 50                  # Global room capacity
ALERT_COOLDOWN_SEC = 30            # Don't repeat the same alert within this window

ALERT_RULES = {
    "capacity_exceeded": True,
    "zone_overflow": True,
    "social_distance_violations": True,
}

# ============================================================
# CROWD STATUS THRESHOLDS  (% of MAX_CAPACITY)
# ============================================================
CROWD_STATUS_THRESHOLDS = {
    "normal":      0.50,   # 0–50%   → 🟢 Normal
    "crowded":     0.75,   # 50–75%  → 🟡 Getting Crowded
    "overcrowded": 1.00,   # 75–100% → 🟠 Overcrowded
    # > 100%              → 🔴 Critical
}

def get_crowd_status(count: int) -> dict:
    """Return crowd status label, emoji, and color given current count."""
    ratio = count / MAX_CAPACITY if MAX_CAPACITY > 0 else 0
    if ratio >= 1.0:
        return {"label": "Critical",        "emoji": "🔴", "color": "#c5221f", "ratio": ratio}
    elif ratio >= CROWD_STATUS_THRESHOLDS["crowded"]:
        return {"label": "Overcrowded",     "emoji": "🟠", "color": "#b06000", "ratio": ratio}
    elif ratio >= CROWD_STATUS_THRESHOLDS["normal"]:
        return {"label": "Getting Crowded", "emoji": "🟡", "color": "#d4a017", "ratio": ratio}
    else:
        return {"label": "Normal",          "emoji": "🟢", "color": "#1e8e3e", "ratio": ratio}

# ============================================================
# MASK DETECTION
# ============================================================
MASK_MODEL_PATH = os.path.join(BASE_DIR, "mask_yolov8n.pt")

# ============================================================
# FALL DETECTION
# ============================================================
FALL_ASPECT_RATIO_THRESHOLD = 1.5  # width/height > this ⇒ possible fall
FALL_CONSECUTIVE_FRAMES = 5        # Must persist this many frames to confirm

# ============================================================
# LINE CROSSING  (IN / OUT counter)
# ============================================================
# Y position as a ratio of frame height (0.5 = middle of frame)
LINE_CROSSING_Y_RATIO = 0.5

# ============================================================
# FACE RE-ID
# ============================================================
REID_SIMILARITY_THRESHOLD = 0.6   # Cosine similarity: above this = same person
REID_MODEL = "Facenet"             # DeepFace model for embeddings (fast + accurate)

# ============================================================
# ENTERPRISE FEATURES: EMAIL ALERTS & DATA RETENTION
# ============================================================
# Database Cleanup
RETENTION_DAYS = 7                 # Automatically delete logs older than this to save space

# SMTP Email Alerts for Critical Events
ENABLE_EMAIL_ALERTS = False        # Set True to toggle email alerts on
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = os.getenv("CROWDSENSE_SMTP_EMAIL", "your.email@gmail.com")
# NEVER hardcode passwords in source. Set the environment variable instead:
#   Windows: $env:CROWDSENSE_SMTP_PASSWORD = "your_app_password"
#   Linux:   export CROWDSENSE_SMTP_PASSWORD="your_app_password"
SENDER_PASSWORD = os.getenv("CROWDSENSE_SMTP_PASSWORD", "")
RECEIVER_EMAILS = ["admin@example.com", "security@example.com"]
