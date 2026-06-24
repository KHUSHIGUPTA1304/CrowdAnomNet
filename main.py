"""
Smart Crowd Tracking System — Main Pipeline Orchestrator
=========================================================
Pipeline: PersonDetector → PeopleTracker → [Feature Modules] → Annotate → Display

Key upgrades:
  - Face Re-ID: stable person_id across ByteTrack sessions
  - Age/Gender: DeepFace in background thread
  - Line Crossing: IN/OUT counter (sv.LineZone)
  - 3 frame variants saved per cam: normal / heatmap / zones
  - All modules activated by FEATURES flags in config.py

Bug fixes applied:
  - Helper functions moved above run_pipeline (fixes NameError in multiprocessing)
  - cctv_writer cleanup uses 'is not None' instead of broken 'in locals()'
  - Line-crossing events logged immediately (not gated by frame interval)
  - Face crop saved only ONCE per tracker_id (prevents storage creep)
  - Dashboard frames written every 4 frames, JPEG quality 80 (reduces disk I/O)
  - Camera reconnect uses exponential back-off
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import time
import datetime
import argparse
import threading
from collections import defaultdict
import multiprocessing

import torch
import numpy as np
import supervision as sv

from config import (
    VIDEO_SOURCES, ZONES, FEATURES,
    FRAMES_BEFORE_COUNT, MAX_CAPACITY,
    HEATMAP_SNAPSHOT_PATH, SAVED_FACES_DIR,
)
from database import (
    init_db, log_event, log_zone_counts,
    log_social_distance_violations, log_alert,
    log_line_crossing, update_system_state,
)
from utils import crop_and_save_person
from detectors.person_detector import PersonDetector
from trackers.byte_tracker import PeopleTracker


# ============================================================
# ANNOTATION HELPERS  (defined ABOVE run_pipeline so they are
# resolvable at call-time in multiprocessing spawn mode)
# ============================================================
def _annotate_falls(frame, detections, falls):
    tracker_ids = detections.tracker_id if detections.tracker_id is not None else []
    for i, tid in enumerate(tracker_ids):
        if int(tid) in falls:
            x1, y1, x2, y2 = map(int, detections.xyxy[i])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, "FALL!", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return frame


def _draw_hud(frame, total_count, fps, violations, modules, cam_id):
    from config import get_crowd_status
    status = get_crowd_status(total_count)
    h, w = frame.shape[:2]

    pill_y = h - 50
    pill_h = 35
    overlay = frame.copy()

    density_str = "HIGH" if status["ratio"] > 0.8 else ("MODERATE" if status["ratio"] > 0.5 else "LOW")
    state_str   = status["label"].upper()

    pills = [
        f"People: {total_count}",
        f"Density: {density_str}",
        f"State: {state_str}",
        f"FPS: {int(fps)}"
    ]

    x_offset = 15
    for text in pills:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        pill_w = tw + 20
        cv2.rectangle(overlay, (x_offset, pill_y), (x_offset + pill_w, pill_y + pill_h), (0, 0, 0), -1)
        cv2.putText(overlay, text, (x_offset + 10, pill_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        x_offset += pill_w + 15

    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    y_off = 30
    if violations:
        cv2.putText(frame, f"ALERT: {len(violations)} Distancing violations",
                    (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        y_off += 30

    if "alert_system" in modules:
        for alert in modules["alert_system"].displayed_alerts:   # persisted, not single-frame
            color = (0, 0, 255) if alert["severity"] == "CRITICAL" else (0, 165, 255)
            cv2.putText(frame,
                        f'[{alert["severity"]}] {alert["message"][:60]}',
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_off += 25

    return frame



# ============================================================
# BUILD PIPELINE — instantiate all enabled modules
# ============================================================
def build_pipeline(cam_id, frame_width=1280, frame_height=720):
    modules = {}

    # Always-on annotators
    modules["box_annotator"]   = sv.BoxAnnotator()
    modules["label_annotator"] = sv.LabelAnnotator(text_scale=0.5, text_padding=2)

    if FEATURES.get("heatmap"):
        from modules.heatmap import HeatmapGenerator
        modules["heatmap"] = HeatmapGenerator()
        print(f"[Pipeline CAM {cam_id}] ✅ Heatmap enabled")

    if FEATURES.get("social_distancing"):
        from modules.social_distance import SocialDistanceChecker
        modules["social_distance"] = SocialDistanceChecker()
        print(f"[Pipeline CAM {cam_id}] ✅ Social distancing enabled")

    if FEATURES.get("zone_counting"):
        from modules.zone_counter import ZoneCounter
        cam_zones = ZONES if isinstance(ZONES, list) else ZONES.get(cam_id, [])
        modules["zone_counter"] = ZoneCounter(cam_zones)
        print(f"[Pipeline CAM {cam_id}] ✅ Zone counting enabled")

    if FEATURES.get("line_crossing"):
        from modules.line_counter import LineCounter
        modules["line_counter"] = LineCounter(frame_width, frame_height, cam_id)
        print(f"[Pipeline CAM {cam_id}] ✅ Line crossing (IN/OUT) enabled")

    # Alert system (always loaded)
    from modules.alert_system import AlertSystem
    modules["alert_system"] = AlertSystem()
    print(f"[Pipeline CAM {cam_id}] ✅ Alert system enabled")

    if FEATURES.get("mask_detection"):
        try:
            from analyzers.mask_detector import MaskDetector
            modules["mask_detector"] = MaskDetector()
            print(f"[Pipeline CAM {cam_id}] ✅ Mask detection enabled")
        except FileNotFoundError as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Mask detection skipped: {e}")

    if FEATURES.get("age_gender"):
        try:
            from analyzers.age_gender import AgeGenderAnalyzer
            modules["age_gender"] = AgeGenderAnalyzer()
            print(f"[Pipeline CAM {cam_id}] ✅ Age/Gender analysis enabled")
        except Exception as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Age/Gender skipped: {e}")

    if FEATURES.get("face_reid"):
        try:
            from analyzers.face_reid import FaceReID
            modules["face_reid"] = FaceReID()
            print(f"[Pipeline CAM {cam_id}] ✅ Face Re-ID enabled")
        except Exception as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Face Re-ID skipped: {e}")

    if FEATURES.get("action_recognition"):
        try:
            from analyzers.action_recognizer import ActionRecognizer
            modules["action_recognizer"] = ActionRecognizer()
            print(f"[Pipeline CAM {cam_id}] ✅ Action Recognition (GPU) enabled")
        except Exception as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Action Recognition skipped: {e}")

    if FEATURES.get("flow_prediction"):
        try:
            from analyzers.flow_predictor import FlowPredictor
            modules["flow_predictor"] = FlowPredictor()
            print(f"[Pipeline CAM {cam_id}] ✅ Flow Prediction enabled")
        except Exception as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Flow Prediction skipped: {e}")

    if FEATURES.get("fall_detection"):
        try:
            from analyzers.fall_detector import FallDetector
            modules["fall_detector"] = FallDetector()
            print(f"[Pipeline CAM {cam_id}] ✅ Fall detection enabled")
        except Exception as e:
            print(f"[Pipeline CAM {cam_id}] ⚠️ Fall detection skipped: {e}")

    return modules


# ============================================================
# OPEN VIDEO SOURCE (with Windows DirectShow support)
# ============================================================
def _open_capture(source):
    if isinstance(source, int) and os.name == 'nt':
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    return cap


# ============================================================
# MAIN PIPELINE LOOP
# ============================================================
def run_pipeline(camera_config):
    init_db()

    cam_id = camera_config["cam_id"]
    source = camera_config["src"]

    print(f"\n[Pipeline CAM {cam_id}] Initializing Smart Crowd Tracker...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[Pipeline CAM {cam_id}] Device: {device}")

    detector = PersonDetector()
    tracker  = PeopleTracker()

    # Open source to get frame dimensions for line counter
    cap = _open_capture(source)
    if not cap.isOpened():
        print(f"[ERROR CAM {cam_id}] Could not open source: {source}")
        return

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1280
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    try:
        modules = build_pipeline(cam_id, frame_width, frame_height)
    except ImportError as e:
        print(f"[WARNING CAM {cam_id}] Module load failed: {e}. Continuing with core only.")
        modules = {}

    print(f"\n{'='*55}")
    print(f"  CROWDSENSE — Camera {cam_id} | Source: {source}")
    print(f"  Features: {[k for k, v in FEATURES.items() if v]}")
    print(f"  Press 'q' to quit")
    print(f"{'='*55}\n")

    # -----------------------------------------------------------
    # Per-session state & CCTV variables
    # -----------------------------------------------------------
    from config import BASE_DIR
    cctv_writer    = None
    cctv_start_time = 0
    CCTV_DIR = os.path.join(BASE_DIR, "cctv_recordings")
    if FEATURES.get("cctv_recording"):
        os.makedirs(CCTV_DIR, exist_ok=True)
        print(f"[Pipeline CAM {cam_id}] ✅ CCTV Video Recording (1-Hour DVR) enabled")

    frame_count_per_id      = defaultdict(int)   # {tracker_id: consecutive_frames}
    counted_ids             = set()              # ByteTrack IDs confirmed this session
    saved_face_ids          = set()              # track which IDs already have a crop saved
    tracker_to_person       = {}                 # {tracker_id: person_id}  stable mapping
    person_label_cache      = {}                 # {person_id: "P:X Age:Y Male"}
    frame_number            = 0
    fps_timer               = time.time()        # 10-frame batch timer (for displayed FPS)
    frame_timer             = time.time()        # per-frame timer (for FPS throttle sleep)
    fps                     = 0.0
    retry_count             = 0
    ZONE_LOG_INTERVAL       = 30

    is_analyzing_action = False

    # -----------------------------------------------------------
    # Background: Action Recognition
    # -----------------------------------------------------------
    def background_action_analysis(action_module):
        nonlocal is_analyzing_action
        try:
            action, conf, is_violence, is_anomaly = action_module.analyze()
            if action:
                label = f"{action.upper()} ({conf*100:.1f}%)"
                update_system_state(f"active_action_cam{cam_id}", label)
                if is_violence:
                    log_alert(f"violence_cam{cam_id}",
                              f"Violence: {action} on cam {cam_id}", "CRITICAL")
                elif is_anomaly:
                    log_alert(f"anomaly_cam{cam_id}",
                              f"Anomaly: {action} on cam {cam_id}", "WARNING")
        except Exception as e:
            print(f"[Thread Error CAM {cam_id}] {e}")
        finally:
            is_analyzing_action = False

    # -----------------------------------------------------------
    # Background: Re-ID + Age/Gender per new person
    # -----------------------------------------------------------
    def background_identify_person(tracker_id, img_path, confidence=None, mask_status=None):
        """
        Run in a thread: compute embedding → Re-ID → Age/Gender → DB → Excel.
        mask_status is pre-computed in the main thread (fast YOLO inference).
        """
        # Age/Gender (DeepFace — runs in this background thread)
        age, gender = None, None
        if "age_gender" in modules:
            age, gender = modules["age_gender"].analyze(img_path)

        # Face Re-ID → persistent person_id
        is_new_person = True
        if "face_reid" in modules:
            person_id, is_new_person = modules["face_reid"].identify(
                img_path,
                face_path=img_path,
                age=age,
                gender=gender,
                mask_status=mask_status,
            )
        else:
            from database import create_person
            person_id = create_person([], face_path=img_path, age=age,
                                      gender=gender, mask_status=mask_status)

        tracker_to_person[tracker_id] = person_id

        # Build display label: P:42 25y M
        parts = [f"P:{person_id}"]
        if age:
            parts.append(f"{age}y")
        if gender:
            parts.append(gender[:1])   # M / F
        if mask_status:
            parts.append("✓" if mask_status == "MASK" else "✗")
        person_label_cache[person_id] = " ".join(parts)

        # Log tracking event (only store image path in log if it's the first time tracking it)
        log_event(tracker_id, "SEEN", img_path if is_new_person else None,
                  confidence=confidence, person_id=person_id)

        # Live-append/update to Excel
        try:
            from export_to_excel import append_person_to_excel
            from database import get_person_by_id
            p = get_person_by_id(person_id)
            if p:
                append_person_to_excel(
                    person_id=person_id,
                    face_path=img_path if is_new_person else None,
                    age=p["age"],
                    gender=p["gender"],
                    mask_status=p["mask_status"],
                    first_seen=p["first_seen"],
                    last_seen=p["last_seen"],
                    appearances=p["appearances"],
                )
        except Exception as e:
            print(f"[Excel Thread CAM {cam_id}] {e}")

        count = len(set(tracker_to_person.values()))
        update_system_state(f"total_count_cam{cam_id}", str(count))
        print(f"[CAM {cam_id}] ✅ Person P:{person_id} confirmed (tracker {tracker_id}) | Age:{age} Gender:{gender} Mask:{mask_status}")

    # -----------------------------------------------------------
    # MAIN LOOP
    # -----------------------------------------------------------
    while True:
        ret, frame = cap.read()

        if not ret:
            print(f"[Warning CAM {cam_id}] Signal lost. Reconnecting... (attempt {retry_count + 1}/10)")
            # FIX: exponential back-off (2s, 4s, 8s … capped at 30s) instead of flat 2s
            backoff = min(30, 2 ** (retry_count + 1))
            time.sleep(backoff)
            cap.release()
            cap = _open_capture(source)
            retry_count += 1
            if retry_count >= 10:
                print(f"[CRITICAL CAM {cam_id}] Permanently offline. Exiting pipeline.")
                break
            continue

        retry_count = 0
        frame_number += 1

        # FPS calculation (every 10 frames)
        if frame_number % 10 == 0:
            now = time.time()
            fps = 10.0 / max(now - fps_timer, 0.001)
            fps_timer = now

        # ==========================================
        # STAGE 1 & 2: Detect + Track
        # ==========================================
        detections = detector.detect(frame)
        detections = tracker.update(detections)

        current_ids = set()
        if detections.tracker_id is not None:
            current_ids = set(detections.tracker_id.tolist())

        # Update consecutive frame counters
        for tid in list(frame_count_per_id.keys()):
            frame_count_per_id[tid] = frame_count_per_id[tid] + 1 if tid in current_ids else 0
        for tid in current_ids:
            if tid not in frame_count_per_id:
                frame_count_per_id[tid] = 1

        # Memory leak fix: prune tracker IDs that have been absent (count=0) for
        # a full prune cycle. ByteTrack assigns monotonically-increasing IDs, so
        # without pruning this dict grows forever in long deployments.
        if frame_number % 300 == 0 and frame_number > 0:
            stale_ids = [tid for tid, cnt in frame_count_per_id.items()
                         if cnt == 0 and tid not in current_ids]
            for tid in stale_ids:
                del frame_count_per_id[tid]
            if stale_ids:
                print(f"[CAM {cam_id}] Pruned {len(stale_ids)} stale tracker IDs from memory")


        # ==========================================
        # STAGE 3: Confirm new persons & launch Re-ID
        # ==========================================
        num_detections = len(detections.tracker_id) if detections.tracker_id is not None else 0
        for i in range(num_detections):
            tracker_id = int(detections.tracker_id[i])
            bbox       = detections.xyxy[i]
            frames_seen = frame_count_per_id[tracker_id]

            # Confirmed new tracker ID — launch Re-ID + Age/Gender in background
            # FIX (storage creep): only save ONE face crop per tracker_id session.
            # saved_face_ids prevents re-crops when the same ID re-appears in frame
            # after a brief disappearance (before it hits counted_ids again).
            if frames_seen >= FRAMES_BEFORE_COUNT and tracker_id not in counted_ids:
                counted_ids.add(tracker_id)

                # Only crop & save if we haven't already for this tracker_id
                img_path = None
                if tracker_id not in saved_face_ids:
                    img_path = crop_and_save_person(frame, bbox, tracker_id)
                    if img_path:
                        saved_face_ids.add(tracker_id)

                confidence = float(detections.confidence[i])

                # Mask detection runs in main thread (fast single YOLO call)
                mask_status = None
                if FEATURES.get("mask_detection") and "mask_detector" in modules and img_path:
                    has_mask, mask_conf = modules["mask_detector"].analyze(img_path)
                    if has_mask is True:
                        mask_status = "MASK"
                    elif has_mask is False:
                        mask_status = "NO MASK"

                # Re-ID + Age/Gender + DB log + Excel append → background thread
                t = threading.Thread(
                    target=background_identify_person,
                    args=(tracker_id, img_path, confidence, mask_status),
                    daemon=True,
                )
                t.start()

        # ==========================================
        # STAGE 4: Feature Modules
        # ==========================================
        violations       = []
        overflowing_zones = []
        zone_counts       = {}

        if "social_distance" in modules:
            violations = modules["social_distance"].check(detections)
            if violations:
                log_social_distance_violations(violations)

        if "zone_counter" in modules:
            zone_counts       = modules["zone_counter"].update(detections)
            overflowing_zones = modules["zone_counter"].get_overflowing_zones()
            if frame_number % ZONE_LOG_INTERVAL == 0 and zone_counts:
                log_zone_counts(zone_counts)

        if "line_counter" in modules:
            crossed_in, crossed_out = modules["line_counter"].update(detections)
            # FIX: log crossing events immediately when they happen, not gated
            # by ZONE_LOG_INTERVAL (which caused many crossings to be silently dropped)
            if crossed_in or crossed_out:
                log_line_crossing(cam_id, "update",
                                  modules["line_counter"].total_in,
                                  modules["line_counter"].total_out)
                update_system_state(
                    f"line_in_cam{cam_id}",
                    str(modules["line_counter"].total_in)
                )
                update_system_state(
                    f"line_out_cam{cam_id}",
                    str(modules["line_counter"].total_out)
                )

        if "action_recognizer" in modules:
            modules["action_recognizer"].update(frame)
            if frame_number % 16 == 0 and not is_analyzing_action:
                is_analyzing_action = True
                t = threading.Thread(
                    target=background_action_analysis,
                    args=(modules["action_recognizer"],),
                    daemon=True,
                )
                t.start()

        if "flow_predictor" in modules and frame_number % (ZONE_LOG_INTERVAL * 5) == 0:
            def _bg_flow():
                pred = modules["flow_predictor"].predict_next_interval(minutes_ahead=5)
                update_system_state(f"predicted_flow_cam{cam_id}", pred)
            threading.Thread(target=_bg_flow, daemon=True).start()

        if "fall_detector" in modules:
            falls = modules["fall_detector"].update(detections)
            for fall_id in falls:
                print(f"[FALL CAM {cam_id}] Tracker ID {fall_id}")
                log_alert(f"fall_cam{cam_id}",
                          f"Person ID {fall_id} may have fallen on cam {cam_id}!", "CRITICAL")

        # Unique person count (from Re-ID map)
        unique_person_count = len(set(tracker_to_person.values())) if tracker_to_person else len(counted_ids)

        # Push crowd state to DB every 30 frames
        if frame_number % 30 == 0:
            from config import get_crowd_status
            status = get_crowd_status(unique_person_count)
            update_system_state(f"crowd_status_cam{cam_id}", status["label"])
            update_system_state(f"total_count_cam{cam_id}", str(unique_person_count))

        if "alert_system" in modules:
            triggered = modules["alert_system"].evaluate(
                total_count=unique_person_count,
                violations=violations,
                overflowing_zones=overflowing_zones,
            )
            for alert in triggered:
                log_alert(alert["type"], alert["message"], alert["severity"])

        # ==========================================
        # STAGE 5: Build labels using person_id
        # ==========================================
        labels = []
        if detections.tracker_id is not None:
            for i in range(num_detections):
                tid = int(detections.tracker_id[i])
                pid = tracker_to_person.get(tid)
                if pid and pid in person_label_cache:
                    label = person_label_cache[pid]
                else:
                    label = f"TRK:{tid} ({frame_count_per_id[tid]}f)"
                labels.append(label)

        # ==========================================
        # STAGE 6: Annotate frames
        # ==========================================

        # --- NORMAL frame (always saved) ---
        normal_frame = frame.copy()
        if "zone_counter" in modules:
            normal_frame = modules["zone_counter"].annotate(normal_frame)
        if "social_distance" in modules and violations:
            normal_frame = modules["social_distance"].annotate(normal_frame, violations)
        normal_frame = modules["box_annotator"].annotate(
            scene=normal_frame, detections=detections)
        normal_frame = modules["label_annotator"].annotate(
            scene=normal_frame, detections=detections, labels=labels)
        if "fall_detector" in modules and modules["fall_detector"].falls:
            normal_frame = _annotate_falls(normal_frame, detections, modules["fall_detector"].falls)
        if "line_counter" in modules:
            normal_frame = modules["line_counter"].annotate(normal_frame, detections)
        normal_frame = _draw_hud(normal_frame, unique_person_count, fps,
                                 violations, modules, cam_id)

        # --- HEATMAP frame ---
        if "heatmap" in modules:
            heatmap_frame = modules["heatmap"].annotate(frame, detections)
            heatmap_frame = modules["box_annotator"].annotate(
                scene=heatmap_frame, detections=detections)
            heatmap_frame = modules["label_annotator"].annotate(
                scene=heatmap_frame, detections=detections, labels=labels)
            heatmap_frame = _draw_hud(heatmap_frame, unique_person_count, fps,
                                      violations, modules, cam_id)
        else:
            heatmap_frame = normal_frame

        # --- ZONES frame ---
        zones_frame = frame.copy()
        if "zone_counter" in modules:
            zones_frame = modules["zone_counter"].annotate(zones_frame)
        zones_frame = modules["box_annotator"].annotate(
            scene=zones_frame, detections=detections)
        zones_frame = modules["label_annotator"].annotate(
            scene=zones_frame, detections=detections, labels=labels)
        zones_frame = _draw_hud(zones_frame, unique_person_count, fps,
                                violations, modules, cam_id)

        # ==========================================
        # STAGE 7: Save frames for dashboard
        # FIX: Write every 4th frame at quality 80 (was every 2nd at default 95)
        # Reduces disk writes from ~22/sec to ~11/sec and file size by ~40%
        # ==========================================
        base_dir = os.path.dirname(__file__)
        if frame_number % 4 == 0:
            jpg_params = [cv2.IMWRITE_JPEG_QUALITY, 80]
            cv2.imwrite(os.path.join(base_dir, f"latest_frame_cam{cam_id}.jpg"),        normal_frame,  jpg_params)
            cv2.imwrite(os.path.join(base_dir, f"latest_frame_cam{cam_id}_heatmap.jpg"), heatmap_frame, jpg_params)
            cv2.imwrite(os.path.join(base_dir, f"latest_frame_cam{cam_id}_zones.jpg"),   zones_frame,   jpg_params)

        # Heatmap snapshot (for dashboard display)
        if "heatmap" in modules and frame_number % 60 == 0:
            try:
                modules["heatmap"].save_snapshot(heatmap_frame, cam_id)
            except Exception as e:
                print(f"[Heatmap CAM {cam_id}] Snapshot error: {e}")

        # ------------------------------------------
        # CCTV Video Chunking (DVR)
        # ------------------------------------------
        if FEATURES.get("cctv_recording"):
            now = time.time()
            if cctv_writer is None or (now - cctv_start_time) >= 3600.0:
                if cctv_writer is not None:
                    cctv_writer.release()
                timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path = os.path.join(CCTV_DIR, f"cam_{cam_id}_{timestamp_str}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                # Try to extract actual frame dimensions or fallback to 1280x720
                h, w = normal_frame.shape[:2]
                cctv_writer = cv2.VideoWriter(save_path, fourcc, 15.0, (w, h))
                cctv_start_time = now
                print(f"[CCTV CAM {cam_id}] 🔴 Started new recording chunk: {save_path}")
                
            cctv_writer.write(normal_frame)

        # ==========================================
        # STAGE 8: Display
        # ==========================================
        display_frame = cv2.resize(normal_frame, (1024, 768))
        cv2.imshow(f"CrowdSense — Cam {cam_id}", display_frame)

        # Single waitKey — quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # FPS throttle — uses dedicated per-frame timer, not the 10-frame FPS batch timer.
        # The old code used fps_timer which is only refreshed every 10 frames, causing
        # the sleep to be completely wrong (too long or zero) for 9 out of every 10 frames.
        elapsed = time.time() - frame_timer
        time.sleep(max(0, (1.0 / 15) - elapsed))
        frame_timer = time.time()

    # Cleanup
    cap.release()
    # FIX: check 'is not None' instead of 'in locals()' — the latter always
    # returns True because cctv_writer is defined in this scope regardless
    if cctv_writer is not None:
        cctv_writer.release()
    cv2.destroyAllWindows()
    print(f"\n[CAM {cam_id}] Pipeline ended. Unique persons tracked: "
          f"{len(set(tracker_to_person.values()))}")


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CrowdSense Smart Tracking System")
    parser.add_argument("--source",  type=str, default=None,
                        help="Override video source (file path or integer index)")
    parser.add_argument("--name",    type=str, default="Uploaded")
    parser.add_argument("--cam_id",  type=int, default=99)
    args = parser.parse_args()

    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source
        cam_config = {"cam_id": args.cam_id, "name": args.name, "src": source}
        print(f"[Main] Single source override: {source} (Cam {args.cam_id})")
        run_pipeline(cam_config)
    else:
        processes = []
        for cam in VIDEO_SOURCES:
            p = multiprocessing.Process(target=run_pipeline, args=(cam,))
            processes.append(p)
            p.start()
        for p in processes:
            p.join()
