"""
Database module — SQLite schema, logging, and query functions.

Tables:
  tracking_logs       — raw per-frame events
  persons             — persistent person registry (Re-ID)
  zone_logs           — zone occupancy snapshots
  social_distance_logs — social distancing violations
  line_crossing_logs  — IN/OUT crossing counts
  alerts              — system alert log
  system_state        — live key-value state for dashboard
"""
import sqlite3
import pickle
import numpy as np
from datetime import datetime

from config import DATABASE_NAME


def _connect():
    """Open a new SQLite connection with WAL-friendly settings."""
    conn = sqlite3.connect(DATABASE_NAME, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


# ============================================================
# SCHEMA INITIALIZATION
# ============================================================
def init_db():
    """Create all tables if they don't exist. WAL/synchronous are set in _connect()."""
    conn = _connect()
    c = conn.cursor()

    # Raw event log (one row per detection event)
    c.execute('''
        CREATE TABLE IF NOT EXISTS tracking_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            tracker_id  INTEGER NOT NULL,
            person_id   INTEGER,
            event_type  TEXT NOT NULL,
            timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP,
            image_path  TEXT,
            confidence  REAL,
            mask_status TEXT
        )
    ''')

    # Persistent person registry — one row per unique real person
    c.execute('''
        CREATE TABLE IF NOT EXISTS persons (
            person_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            embedding   BLOB,
            first_seen  DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_seen   DATETIME DEFAULT CURRENT_TIMESTAMP,
            appearances INTEGER DEFAULT 1,
            age         INTEGER,
            gender      TEXT,
            mask_status TEXT,
            face_path   TEXT
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS zone_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            zone_name TEXT NOT NULL,
            count     INTEGER NOT NULL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS social_distance_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            id1       INTEGER,
            id2       INTEGER,
            distance  REAL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS line_crossing_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            cam_id    INTEGER,
            direction TEXT,
            total_in  INTEGER DEFAULT 0,
            total_out INTEGER DEFAULT 0
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  DATETIME DEFAULT CURRENT_TIMESTAMP,
            alert_type TEXT NOT NULL,
            message    TEXT,
            severity   TEXT DEFAULT 'WARNING'
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS system_state (
            key       TEXT PRIMARY KEY,
            value     TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

    # Run cleanup automatically on boot using config settings
    try:
        from config import RETENTION_DAYS
        cleanup_old_data(RETENTION_DAYS)
    except ImportError:
        pass


# ============================================================
# DATA RETENTION & CLEANUP
# ============================================================
def cleanup_old_data(days=7):
    """
    Delete database logs and saved face images older than `days` days.

    FIX: Uses SQLite parameterized date modifier instead of f-string SQL to
    prevent SQL injection and avoid crashes when `days` is a float or string.
    The modifier string is built safely from a validated integer.
    """
    # Validate: ensure days is a plain integer to build the modifier string safely
    days = max(1, int(days))
    cutoff_modifier = f"-{days} days"   # e.g. "-7 days" — used as a parameter, not raw SQL

    conn = _connect()
    c = conn.cursor()

    # All deletions use the parameterized modifier (? placeholder)
    c.execute("DELETE FROM tracking_logs       WHERE timestamp < datetime('now', ?)", (cutoff_modifier,))
    c.execute("DELETE FROM zone_logs           WHERE timestamp < datetime('now', ?)", (cutoff_modifier,))
    c.execute("DELETE FROM alerts              WHERE timestamp < datetime('now', ?)", (cutoff_modifier,))
    c.execute("DELETE FROM social_distance_logs WHERE timestamp < datetime('now', ?)", (cutoff_modifier,))
    c.execute("DELETE FROM line_crossing_logs  WHERE timestamp < datetime('now', ?)", (cutoff_modifier,))

    # Clean up old persons and their face image files
    from config import SAVED_FACES_DIR
    import os
    rows = c.execute(
        "SELECT face_path FROM persons WHERE last_seen < datetime('now', ?)",
        (cutoff_modifier,)
    ).fetchall()
    for row in rows:
        face_path = row[0]
        if face_path and os.path.exists(face_path):
            try:
                os.remove(face_path)
            except OSError:
                pass

    c.execute("DELETE FROM persons WHERE last_seen < datetime('now', ?)", (cutoff_modifier,))

    conn.commit()
    conn.close()
    print(f"[Database] Retention cleanup complete (removed data older than {days} days)")


# ============================================================
# SYSTEM STATE
# ============================================================
def update_system_state(key: str, value: str):
    """Upsert a key-value pair for live dashboard syncing."""
    conn = _connect()
    conn.execute('''
        INSERT INTO system_state (key, value, timestamp)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, timestamp=CURRENT_TIMESTAMP
    ''', (key, str(value)))
    conn.commit()
    conn.close()


# ============================================================
# TRACKING LOGS
# ============================================================
def log_event(tracker_id, event_type, image_path=None, confidence=None,
              mask_status=None, person_id=None):
    """Log a tracking event."""
    conn = _connect()
    conn.execute(
        '''INSERT INTO tracking_logs
           (tracker_id, person_id, event_type, image_path, confidence, mask_status)
           VALUES (?, ?, ?, ?, ?, ?)''',
        (tracker_id, person_id, event_type, image_path, confidence, mask_status),
    )
    conn.commit()
    conn.close()


# ============================================================
# PERSON REGISTRY (Re-ID)
# ============================================================
def get_all_embeddings():
    """Return list of (person_id, embedding_array) for all persons."""
    conn = _connect()
    rows = conn.execute(
        "SELECT person_id, embedding FROM persons WHERE embedding IS NOT NULL"
    ).fetchall()
    conn.close()
    result = []
    for pid, blob in rows:
        try:
            emb = pickle.loads(blob)
            result.append((pid, emb))
        except Exception:
            pass
    return result


def create_person(embedding_array, face_path=None, age=None, gender=None, mask_status=None):
    """Insert a new person into the registry. Returns new person_id."""
    blob = pickle.dumps(np.array(embedding_array))
    conn = _connect()
    cur = conn.execute(
        '''INSERT INTO persons (embedding, face_path, age, gender, mask_status)
           VALUES (?, ?, ?, ?, ?)''',
        (blob, face_path, age, gender, mask_status)
    )
    pid = cur.lastrowid
    conn.commit()
    conn.close()
    return pid


def update_person(person_id, face_path=None, age=None, gender=None, mask_status=None):
    """Update returning person's metadata and increment appearances."""
    conn = _connect()
    sets = ["last_seen=CURRENT_TIMESTAMP", "appearances=appearances+1"]
    vals = []
    if face_path is not None:
        sets.append("face_path=?"); vals.append(face_path)
    if age is not None:
        sets.append("age=?"); vals.append(age)
    if gender is not None:
        sets.append("gender=?"); vals.append(gender)
    if mask_status is not None:
        sets.append("mask_status=?"); vals.append(mask_status)
    vals.append(person_id)
    conn.execute(f"UPDATE persons SET {', '.join(sets)} WHERE person_id=?", vals)
    conn.commit()
    conn.close()


def get_person_by_id(person_id: int):
    """Fetch all info for a specific person_id. Returns dict or None."""
    conn = _connect()
    row = conn.execute(
        '''SELECT person_id, first_seen, last_seen, appearances,
                  age, gender, mask_status, face_path
           FROM persons WHERE person_id=?''',
        (person_id,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "person_id":   row[0],
        "first_seen":  row[1],
        "last_seen":   row[2],
        "appearances": row[3],
        "age":         row[4],
        "gender":      row[5],
        "mask_status": row[6],
        "face_path":   row[7],
    }


def get_all_persons(limit=100):
    """Fetch all persons ordered by last seen."""
    conn = _connect()
    rows = conn.execute(
        '''SELECT person_id, first_seen, last_seen, appearances, age, gender, mask_status, face_path
           FROM persons ORDER BY last_seen DESC LIMIT ?''',
        (limit,)
    ).fetchall()
    conn.close()
    return rows


# ============================================================
# ZONE / SOCIAL / LINE LOGS
# ============================================================
def log_zone_counts(zone_counts: dict):
    """Log zone occupancy snapshot. zone_counts = {zone_name: count}"""
    conn = _connect()
    for zone_name, count in zone_counts.items():
        conn.execute(
            'INSERT INTO zone_logs (zone_name, count) VALUES (?, ?)',
            (zone_name, count),
        )
    conn.commit()
    conn.close()


def log_social_distance_violations(violations: list):
    """Log social distancing violations."""
    conn = _connect()
    for v in violations:
        conn.execute(
            'INSERT INTO social_distance_logs (id1, id2, distance) VALUES (?, ?, ?)',
            (v["id1"], v["id2"], v["distance"]),
        )
    conn.commit()
    conn.close()


def log_line_crossing(cam_id: int, direction: str, total_in: int, total_out: int):
    """Log a line crossing event."""
    conn = _connect()
    conn.execute(
        'INSERT INTO line_crossing_logs (cam_id, direction, total_in, total_out) VALUES (?, ?, ?, ?)',
        (cam_id, direction, total_in, total_out)
    )
    conn.commit()
    conn.close()


def log_alert(alert_type: str, message: str, severity: str = "WARNING"):
    """Log an alert event."""
    conn = _connect()
    conn.execute(
        'INSERT INTO alerts (alert_type, message, severity) VALUES (?, ?, ?)',
        (alert_type, message, severity),
    )
    conn.commit()
    conn.close()


# ============================================================
# DASHBOARD QUERY FUNCTIONS
# ============================================================
def get_recent_logs(limit=20):
    """Fetch the most recent tracking logs."""
    conn = _connect()
    rows = conn.execute(
        '''SELECT tracker_id, person_id, event_type, timestamp, image_path, confidence, mask_status
           FROM tracking_logs ORDER BY timestamp DESC LIMIT ?''',
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def get_zone_history(limit=100):
    conn = _connect()
    rows = conn.execute(
        'SELECT timestamp, zone_name, count FROM zone_logs ORDER BY timestamp DESC LIMIT ?',
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def get_violation_stats():
    conn = _connect()
    date_str = datetime.now().strftime('%Y-%m-%d')
    rows = conn.execute('''
        SELECT strftime('%H', timestamp) as hour, COUNT(*) as violations
        FROM social_distance_logs
        WHERE date(timestamp) = ?
        GROUP BY hour ORDER BY hour
    ''', (date_str,)).fetchall()
    conn.close()
    return rows


def get_alerts(limit=50):
    conn = _connect()
    rows = conn.execute(
        'SELECT timestamp, alert_type, message, severity FROM alerts ORDER BY timestamp DESC LIMIT ?',
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def get_latest_line_crossing(cam_id=None):
    """Get the most recent IN/OUT totals."""
    conn = _connect()
    if cam_id:
        row = conn.execute(
            'SELECT total_in, total_out FROM line_crossing_logs WHERE cam_id=? ORDER BY timestamp DESC LIMIT 1',
            (cam_id,)
        ).fetchone()
    else:
        row = conn.execute(
            'SELECT SUM(total_in), SUM(total_out) FROM (SELECT total_in, total_out FROM line_crossing_logs GROUP BY cam_id ORDER BY timestamp DESC LIMIT 1000)'
        ).fetchone()
    conn.close()
    return (row[0] or 0, row[1] or 0) if row else (0, 0)


def get_system_state(key, default="--"):
    conn = _connect()
    row = conn.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()
    conn.close()
    return row[0] if row else default


if __name__ == '__main__':
    init_db()
    print(f"Database initialized at {DATABASE_NAME}")
