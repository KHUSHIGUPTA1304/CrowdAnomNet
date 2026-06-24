"""
Mock Data Injector — populates the SQLite database with realistic test data
so the Streamlit dashboard can be previewed without a live camera feed.

KEY FIX: All system_state keys now match the camera-suffixed format that
dashboard.py's _agg_state() and _state() functions expect:
  - "total_count_cam{N}"    ← replaces bare "total_count"
  - "active_action_cam{N}"  ← replaces bare "active_action"
  - "predicted_flow_cam{N}" ← replaces bare "predicted_flow"
  - "crowd_status_cam{N}"   ← also injected so status banner works
  - "line_in_cam{N}"        ← for IN/OUT counters
  - "line_out_cam{N}"       ← for IN/OUT counters
"""
import sqlite3
import random
from datetime import datetime, timedelta
import os

from config import DATABASE_NAME, VIDEO_SOURCES


def inject_mock_data():
    """
    Inject realistic test data into the CrowdSense database.
    Camera-specific keys are derived from VIDEO_SOURCES in config.py so
    mock data always matches the actual camera config.
    """
    conn = sqlite3.connect(DATABASE_NAME)
    c = conn.cursor()
    now = datetime.utcnow()

    # ── Zone Logs (60 minutes of history) ───────────────────────────────────
    print("Injecting historical zone data...")
    c.execute('DELETE FROM zone_logs')
    for i in range(60):
        t = (now - timedelta(minutes=60 - i)).strftime('%Y-%m-%d %H:%M:00')
        for z in ['Entrance', 'Main Area']:
            count = max(0, int(random.gauss(5 if z == 'Main Area' else 2, 2))
                        + (i // 10 if i > 40 else 0))
            c.execute(
                'INSERT INTO zone_logs (timestamp, zone_name, count) VALUES (?, ?, ?)',
                (t, z, count)
            )

    # ── System State — camera-suffixed keys (matches dashboard _agg_state) ──
    print("Injecting live AI system states (camera-suffixed keys)...")
    c.execute('DELETE FROM system_state')

    for cam in VIDEO_SOURCES:
        cam_id = cam["cam_id"]
        total = random.randint(8, 20)
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"total_count_cam{cam_id}", str(total))
        )
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"crowd_status_cam{cam_id}", "Normal")
        )
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"active_action_cam{cam_id}", "WALKING (87.2%)")
        )
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"predicted_flow_cam{cam_id}", "~18 people")
        )
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"line_in_cam{cam_id}", str(random.randint(20, 50)))
        )
        c.execute(
            "INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)",
            (f"line_out_cam{cam_id}", str(random.randint(10, 30)))
        )

    # ── Persons Registry ─────────────────────────────────────────────────────
    print("Injecting persons registry...")
    c.execute('DELETE FROM persons')
    genders = ['Male', 'Female']
    mask_choices = ['MASK', 'NO MASK', None]
    for i in range(12):
        first = (now - timedelta(minutes=random.randint(5, 60))).strftime('%Y-%m-%d %H:%M:%S')
        last  = (now - timedelta(seconds=random.randint(0, 60))).strftime('%Y-%m-%d %H:%M:%S')
        c.execute(
            """INSERT INTO persons
               (embedding, first_seen, last_seen, appearances, age, gender, mask_status, face_path)
               VALUES (NULL, ?, ?, ?, ?, ?, ?, NULL)""",
            (first, last, random.randint(1, 5),
             random.randint(18, 65),
             random.choice(genders),
             random.choice(mask_choices))
        )

    # ── Tracking Logs ────────────────────────────────────────────────────────
    print("Injecting people tracking instances...")
    c.execute('DELETE FROM tracking_logs')
    for i in range(12):
        t = (now - timedelta(seconds=random.randint(1, 30))).strftime('%Y-%m-%d %H:%M:%S')
        c.execute(
            "INSERT INTO tracking_logs (tracker_id, event_type, timestamp, mask_status) "
            "VALUES (?, 'SEEN', ?, ?)",
            (i + 1, t, random.choice(['MASK', 'NO MASK']))
        )

    # ── Alerts ───────────────────────────────────────────────────────────────
    print("Injecting critical alerts...")
    c.execute('DELETE FROM alerts')
    c.execute(
        "INSERT INTO alerts (timestamp, alert_type, message, severity) VALUES (?, ?, ?, ?)",
        ((now - timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S'),
         'Social Distancing', 'Violation — IDs 12, 14', 'WARNING')
    )
    c.execute(
        "INSERT INTO alerts (timestamp, alert_type, message, severity) VALUES (?, ?, ?, ?)",
        ((now - timedelta(minutes=5)).strftime('%Y-%m-%d %H:%M:%S'),
         'Anomaly', 'LOITERING detected — ID 08 (4min)', 'CRITICAL')
    )
    c.execute(
        "INSERT INTO alerts (timestamp, alert_type, message, severity) VALUES (?, ?, ?, ?)",
        ((now - timedelta(minutes=12)).strftime('%Y-%m-%d %H:%M:%S'),
         'Flow', 'Density HIGH — Center zone', 'WARNING')
    )

    # ── Line Crossing Logs ───────────────────────────────────────────────────
    print("Injecting line crossing data...")
    c.execute('DELETE FROM line_crossing_logs')
    for cam in VIDEO_SOURCES:
        cam_id = cam["cam_id"]
        c.execute(
            "INSERT INTO line_crossing_logs (cam_id, direction, total_in, total_out) VALUES (?, ?, ?, ?)",
            (cam_id, 'update', random.randint(20, 50), random.randint(10, 30))
        )

    # ── Social Distance Violations ────────────────────────────────────────────
    print("Injecting social distance violations...")
    c.execute('DELETE FROM social_distance_logs')
    for _ in range(5):
        c.execute(
            "INSERT INTO social_distance_logs (id1, id2, distance) VALUES (?, ?, ?)",
            (random.randint(1, 10), random.randint(1, 10), round(random.uniform(30, 90), 1))
        )

    conn.commit()
    conn.close()
    print("\n✅ Mock Data Injection Complete! Dashboard should now be fully populated.")
    print("   → All system_state keys are camera-suffixed (e.g. total_count_cam1)")
    print("   → Run: streamlit run dashboard.py")


if __name__ == "__main__":
    inject_mock_data()
