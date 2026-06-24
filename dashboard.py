"""
CrowdSense — Streamlit Dashboard
==================================
Live Monitor + Video Analyzer tabs.

Fixed:
  - system_state key mismatch (now reads cam-specific keys)
  - zone bar uses config max_capacity, not hardcoded 10
  - UPLOAD_PROC uses st.session_state
  - Feature overlay toggle (Normal / Heatmap / Zones)
  - Crowd Status card (color-coded)
  - IN/OUT counter
  - ID Search (enter person_id → see face + details)
  - Age/Gender in detections panel
"""
import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import datetime
import time
import subprocess
import sys

import importlib
import config
importlib.reload(config)
from config import (
    DATABASE_NAME, VIDEO_SOURCES, ZONES, MAX_CAPACITY, get_crowd_status
)

st.set_page_config(
    page_title="CrowdSense — Live Monitor",
    page_icon="📡",
    layout="wide",
)

# ============================================================
# GLOBAL CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1rem; background-color: #0f1117; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1a1d2e 0%, #16192a 100%);
    border-radius: 14px; padding: 18px 22px;
    border: 1px solid #2a2d3e;
    margin-bottom: 16px; min-height: 110px;
}
.metric-title { font-size: 12px; color: #8892a4; font-weight: 600;
                letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }
.metric-value { font-size: 36px; color: #e8eaf6; font-weight: 800; line-height: 1.1; }
.metric-sub   { font-size: 12px; color: #6b778d; margin-top: 5px; }

/* Status card */
.status-card {
    border-radius: 14px; padding: 18px 22px; margin-bottom: 16px;
    border: 1px solid; min-height: 110px;
}

/* Panel card */
.panel-card {
    background: #1a1d2e; border-radius: 14px; padding: 18px;
    border: 1px solid #2a2d3e; margin-bottom: 16px;
}
.panel-title { font-size: 14px; font-weight: 700; color: #c8cfe0 !important;
               margin-bottom: 14px; display: flex; justify-content: space-between; }

/* Badges */
.badge-green  { background:#0d3321; color:#34d86b; padding:3px 10px;
                border-radius:10px; font-size:11px; font-weight:700; }
.badge-red    { background:#3d1515; color:#f87171; padding:3px 10px;
                border-radius:10px; font-size:11px; font-weight:700; }
.badge-blue   { background:#0d2340; color:#60a5fa; padding:3px 10px;
                border-radius:10px; font-size:11px; font-weight:700; }
.badge-yellow { background:#2d2200; color:#fbbf24; padding:3px 10px;
                border-radius:10px; font-size:11px; font-weight:700; }

/* Alert rows */
.alert-row { padding: 10px 0; border-bottom: 1px solid #232638; }
.alert-time { font-size: 11px; color: #6b778d; margin-bottom: 2px; }
.alert-msg  { font-size: 13px; font-weight: 600; }
.alert-crit { color: #f87171 !important; }
.alert-warn { color: #fbbf24 !important; }

/* Detections */
.det-card { background:#13162b; border:1px solid #2a2d3e; border-radius:10px;
            padding:10px 14px; margin-bottom:8px; display:flex;
            justify-content:space-between; align-items:center; }
.det-id  { font-weight:800; font-size:14px; color:#e8eaf6 !important; }
.det-sub { font-size:12px; color:#8892a4 !important; margin-top:2px; }
.pill-ok    { background:#0d3321; color:#34d86b; padding:3px 9px; border-radius:8px;
              font-size:11px; font-weight:700; }
.pill-alert { background:#3d1515; color:#f87171; padding:3px 9px; border-radius:8px;
              font-size:11px; font-weight:700; }
.pill-watch { background:#2d2200; color:#fbbf24; padding:3px 9px; border-radius:8px;
              font-size:11px; font-weight:700; }

/* Zone bars */
.zone-row  { display:flex; align-items:center; margin-bottom:12px; }
.zone-name { width:90px; font-size:13px; color:#8892a4; }
.zone-track{ flex-grow:1; height:8px; background:#232638;
             border-radius:4px; margin:0 14px; overflow:hidden; }
.zone-fill { height:100%; border-radius:4px; }
.zone-num  { width:24px; font-size:14px; font-weight:700;
             color:#e8eaf6; text-align:right; }

/* Person search card */
.person-card { background:#13162b; border:1px solid #2a2d3e; border-radius:14px;
               padding:20px; margin-top:10px; }
.person-head { font-size:20px; font-weight:800; color:#60a5fa; }
.person-row  { display:flex; gap:30px; flex-wrap:wrap; margin-top:12px; }
.person-field{ font-size:13px; color:#8892a4; }
.person-value{ font-size:15px; font-weight:600; color:#e8eaf6; }

/* IN/OUT */
.inout-box { display:inline-flex; gap:20px; }
.inout-item{ text-align:center; }
.inout-num { font-size:28px; font-weight:800; }
.inout-lbl { font-size:12px; font-weight:600; text-transform:uppercase;
             letter-spacing:0.06em; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DB CONNECTION
# ============================================================
def get_conn():
    if not os.path.exists(DATABASE_NAME):
        return None
    # check_same_thread=False is safe here: Streamlit runs callbacks in the
    # same thread as the main script on each rerun.
    conn = sqlite3.connect(DATABASE_NAME, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@st.cache_resource
def _get_cached_conn():
    """Return a single cached connection that survives Streamlit reruns.

    st.cache_resource is the correct Streamlit pattern for shared resources
    (DB connections, ML models). It creates the connection once and reuses it
    across reruns instead of leaking a new connection every rerun.
    """
    if not os.path.exists(DATABASE_NAME):
        return None
    conn = sqlite3.connect(DATABASE_NAME, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


conn = _get_cached_conn()
if not conn:
    st.warning("\u26a0\ufe0f Database not found. Run `python main.py` or `python mock_db.py` first.")
    st.stop()


# ============================================================
# DATA HELPERS
# ============================================================
def _state(key, default="--"):
    row = conn.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def _agg_state(prefix, default="0"):
    """Aggregate numeric state across all cameras."""
    rows = conn.execute(
        "SELECT value FROM system_state WHERE key LIKE ?", (f"{prefix}%",)
    ).fetchall()
    if not rows:
        return default
    try:
        return str(sum(int(r[0]) for r in rows if r[0].isdigit()))
    except Exception:
        return rows[0][0]


def get_total_people():
    return _agg_state("total_count_cam")


def get_crowd_status_label():
    rows = conn.execute(
        "SELECT value FROM system_state WHERE key LIKE 'crowd_status_cam%'"
    ).fetchall()
    if not rows:
        return "Normal"
    # Return worst status
    priority = {"Critical": 4, "Overcrowded": 3, "Getting Crowded": 2, "Normal": 1}
    return max((r[0] for r in rows), key=lambda s: priority.get(s, 0), default="Normal")


def get_violations_count():
    return conn.execute("SELECT COUNT(*) FROM social_distance_logs").fetchone()[0]


def get_recent_alerts(limit=5):
    return pd.read_sql_query(
        "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", conn, params=(limit,))


def get_zone_counts():
    df = pd.read_sql_query(
        "SELECT zone_name, count FROM zone_logs ORDER BY timestamp DESC LIMIT 20", conn)
    if df.empty:
        return {}
    return df.drop_duplicates("zone_name", keep="first").set_index("zone_name")["count"].to_dict()


def get_inout_totals():
    row = conn.execute(
        "SELECT SUM(total_in), SUM(total_out) FROM "
        "(SELECT cam_id, MAX(timestamp) as mt FROM line_crossing_logs GROUP BY cam_id) lc "
        "JOIN line_crossing_logs l ON l.cam_id=lc.cam_id AND l.timestamp=lc.mt"
    ).fetchone()
    return (row[0] or 0, row[1] or 0) if row else (0, 0)


def get_recent_persons(limit=8):
    return pd.read_sql_query(
        """SELECT person_id, first_seen, last_seen, appearances, age, gender, mask_status
           FROM persons ORDER BY last_seen DESC LIMIT ?""",
        conn, params=(limit,))


def get_person_by_id(pid: int):
    row = conn.execute(
        """SELECT person_id, first_seen, last_seen, appearances, age, gender, mask_status, face_path
           FROM persons WHERE person_id=?""", (pid,)).fetchone()
    if not row:
        return None
    return dict(zip(["person_id","first_seen","last_seen","appearances",
                     "age","gender","mask_status","face_path"], row))


# Load once per rerun
total_people   = get_total_people()
crowd_lbl      = get_crowd_status_label()
crowd_status   = get_crowd_status(int(total_people) if total_people.isdigit() else 0)
violations_num = get_violations_count()
forecast_val   = _agg_state("predicted_flow_cam", "Gathering data...")
total_in, total_out = get_inout_totals()
recently_seen  = conn.execute(
    "SELECT COUNT(*) FROM tracking_logs WHERE timestamp > datetime('now','-30 seconds')"
).fetchone()[0]


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("## ⚙️ Controls")
auto_refresh = st.sidebar.checkbox("🔄 Live Auto-Refresh (3s)", value=True)

st.sidebar.markdown("---")
nav = st.sidebar.radio("Navigation", ["🔴 Live Monitor", "📂 Video Analyzer"])

# Feature overlay selector (only for Live Monitor)
overlay_mode = "Normal"
if nav == "🔴 Live Monitor":
    st.sidebar.markdown("---")
    st.sidebar.markdown("**📺 Live Feed Overlay**")
    overlay_mode = st.sidebar.radio(
        "Select display mode",
        ["Normal", "Heatmap", "Zones"],
        index=0,
        help="Normal = bounding boxes + IDs only | Heatmap = density overlay | Zones = zone polygons"
    )

# ID Search
st.sidebar.markdown("---")
st.sidebar.markdown("**🔍 Person ID Search**")
search_id = st.sidebar.number_input("Enter Person ID", min_value=1, step=1, value=1)
do_search = st.sidebar.button("Search", key="search_btn")


# ============================================================
# LIVE MONITOR
# ============================================================
if nav == "🔴 Live Monitor":
    top_col1, top_col2 = st.columns([4, 1])
    with top_col1:
        st.markdown("## 📡 CrowdSense — Live Monitor")
    with top_col2:
        st.markdown(f'<div style="text-align:right; margin-top:15px;">'
                    f'<span style="background:#3d1515; color:#f87171; padding:4px 12px; border-radius:12px; font-weight:800; font-size:12px; margin-right:15px;">🔴 LIVE</span>'
                    f'<span style="color:#8892a4; font-size:14px; font-weight:600;">{len(VIDEO_SOURCES)} cameras active</span>'
                    f'</div>', unsafe_allow_html=True)

    # --- Crowd Status Banner ---
    status_bg  = {"Normal":"#0d3321","Getting Crowded":"#2d2200",
                  "Overcrowded":"#2d1a00","Critical":"#3d1515"}
    status_clr = {"Normal":"#34d86b","Getting Crowded":"#fbbf24",
                  "Overcrowded":"#f97316","Critical":"#f87171"}
    bg  = status_bg.get(crowd_lbl, "#1a1d2e")
    clr = status_clr.get(crowd_lbl, "#e8eaf6")
    bar_pct = min(100, crowd_status["ratio"] * 100)
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {clr}33;border-radius:14px;
                padding:16px 24px;margin-bottom:16px;display:flex;
                align-items:center;gap:20px;">
        <div style="font-size:40px;">{crowd_status['emoji']}</div>
        <div style="flex:1;">
            <div style="font-size:11px;color:#8892a4;letter-spacing:0.08em;
                        text-transform:uppercase;font-weight:600;">Crowd Status</div>
            <div style="font-size:26px;font-weight:800;color:{clr};">{crowd_lbl}</div>
            <div style="background:#232638;border-radius:6px;height:6px;
                        margin-top:8px;overflow:hidden;">
                <div style="width:{bar_pct:.1f}%;background:{clr};height:100%;
                             border-radius:6px;"></div>
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:42px;font-weight:800;color:{clr};">{total_people}</div>
            <div style="font-size:12px;color:#8892a4;">/ {MAX_CAPACITY} capacity</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Metrics Row ---
    m1, m2, m3, m4, m5 = st.columns(5)

    m1.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Total People</div>
        <div class="metric-value">{total_people}</div>
        <div class="metric-sub">+{recently_seen} last 30s</div>
    </div>""", unsafe_allow_html=True)

    m2.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Violations</div>
        <div class="metric-value" style="color:#f87171;">{violations_num}</div>
        <div class="metric-sub">Social distancing</div>
    </div>""", unsafe_allow_html=True)

    f_display = forecast_val.replace('~','').replace(' people','') if forecast_val else '--'
    m3.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">5min Forecast</div>
        <div class="metric-value">{f_display}</div>
        <div class="metric-sub">Flow prediction</div>
    </div>""", unsafe_allow_html=True)

    m4.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Entered (IN)</div>
        <div class="metric-value" style="color:#34d86b;">{total_in}</div>
        <div class="metric-sub">Line crossing</div>
    </div>""", unsafe_allow_html=True)

    m5.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Left (OUT)</div>
        <div class="metric-value" style="color:#60a5fa;">{total_out}</div>
        <div class="metric-sub">Line crossing</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # --- Live Feed + Detections ---
    v_col, d_col = st.columns([2.5, 1])

    with v_col:
        if VIDEO_SOURCES:
            tab_names = [f"CAM {c['cam_id']:02d} — {c['name']}" for c in VIDEO_SOURCES]
            tabs = st.tabs(tab_names)
            for i, tab in enumerate(tabs):
                with tab:
                    cam_id = VIDEO_SOURCES[i]['cam_id']
                    # Select frame file based on overlay toggle
                    suffix_map = {
                        "Normal":  f"latest_frame_cam{cam_id}.jpg",
                        "Heatmap": f"latest_frame_cam{cam_id}_heatmap.jpg",
                        "Zones":   f"latest_frame_cam{cam_id}_zones.jpg",
                    }
                    frame_path = os.path.join(
                        os.path.dirname(__file__),
                        suffix_map.get(overlay_mode, f"latest_frame_cam{cam_id}.jpg")
                    )
                    stale = not os.path.exists(frame_path) or \
                            (time.time() - os.path.getmtime(frame_path) > 15)
                    if not stale:
                        st.image(frame_path, use_container_width=True,
                                 caption=f"Overlay: {overlay_mode}")
                    else:
                        st.markdown("""
                        <div style="background:#111;height:350px;border-radius:10px;
                                    display:flex;align-items:center;justify-content:center;">
                            <p style="color:#444;font-size:16px;text-align:center;">
                                📷 CAMERA OFFLINE<br>
                                <span style="font-size:12px;">Run python main.py to stream live feed</span>
                            </p>
                        </div>""", unsafe_allow_html=True)

    with d_col:
        st.markdown("#### Recent Persons")
        persons_df = get_recent_persons(6)
        if not persons_df.empty:
            for _, row in persons_df.iterrows():
                age_lbl    = f"{row['age']}y" if row['age'] else "?"
                gender_lbl = row['gender'] if row['gender'] else "?"
                mask       = str(row['mask_status']).replace("nan","?")
                pill = 'pill-ok' if mask == 'MASK' else ('pill-alert' if mask == 'NO MASK' else 'pill-watch')
                pill_txt = mask if mask in ("MASK","NO MASK") else "?"
                apps = row['appearances']
                st.markdown(f"""
                <div class="det-card">
                    <div>
                        <div class="det-id">P:{int(row['person_id']):04d}</div>
                        <div class="det-sub">{age_lbl} · {gender_lbl}
                            {'· 🔁 ' + str(apps) + 'x seen' if apps > 1 else ''}</div>
                    </div>
                    <div class="{pill}">{pill_txt}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#6b778d;font-size:13px;">No persons logged yet.</p>',
                        unsafe_allow_html=True)

    st.markdown("---")

    # --- Bottom Analytics Row ---
    col1, col2, col3 = st.columns([1.2, 1, 1.2])

    with col1:
        zones = get_zone_counts()
        if not zones:
            zones = {z["name"]: 0 for z in ZONES}

        zone_max = {z["name"]: z.get("max_capacity", 10) for z in ZONES}
        colors = ["#4385f5", "#ea4335", "#34a853", "#fbbc04"]
        zone_html = '<div class="panel-card"><div class="panel-title">Zone Occupancy <span class="badge-blue">Live</span></div>'
        for idx, (z_name, z_count) in enumerate(zones.items()):
            cap = zone_max.get(z_name, 10)
            pct = min(100, (z_count / cap) * 100) if cap > 0 else 0
            bar_color = colors[idx % len(colors)]
            if pct > 90:
                bar_color = "#f87171"
            zone_html += f"""
            <div class="zone-row">
                <div class="zone-name">{z_name}</div>
                <div class="zone-track"><div class="zone-fill" style="width:{pct:.0f}%;background:{bar_color};"></div></div>
                <div class="zone-num">{z_count}</div>
            </div>
            <div style="font-size:10px;color:#6b778d;margin:-8px 0 8px 90px;">
                {z_count}/{cap} ({pct:.0f}%)
            </div>"""
        zone_html += "</div>"
        st.markdown(zone_html, unsafe_allow_html=True)

    with col2:
        # Objects in frame summary
        st.markdown(f"""
        <div class="panel-card">
            <div class="panel-title">In Frame Now</div>
            <div style="display:flex;flex-wrap:wrap;gap:8px;">
                <span class="badge-green">🟢 Person ×{total_people}</span>
                <span class="badge-blue">🔵 IN: {total_in}</span>
                <span class="badge-yellow">🟡 OUT: {total_out}</span>
            </div>
            <div style="margin-top:18px;font-size:11px;color:#6b778d;">
                YOLOv8n · ByteTrack Re-ID
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        alerts_df = get_recent_alerts(4)
        alert_count = len(alerts_df)
        alert_badge = 'badge-red' if alert_count > 0 else 'badge-green'
        alert_html = f'<div class="panel-card"><div class="panel-title">Alerts <span class="{alert_badge}">{alert_count} new</span></div>'
        if alerts_df.empty:
            alert_html += '<div class="alert-row"><div class="alert-msg" style="color:#34d86b;">✅ All clear</div></div>'
        else:
            for _, r in alerts_df.iterrows():
                t_str = str(r.get("timestamp","")).split(" ")[-1] if r.get("timestamp") else ""
                sev_cls = "alert-crit" if r.get("severity") == "CRITICAL" else "alert-warn"
                alert_html += f"""
                <div class="alert-row">
                    <div class="alert-time">{t_str} · {r.get('severity','')}</div>
                    <div class="alert-msg {sev_cls}">{r.get('alert_type','')}: {str(r.get('message',''))[:55]}</div>
                </div>"""
        alert_html += "</div>"
        st.markdown(alert_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📈 Crowd Count History (1h)")
    hst = pd.read_sql_query(
        "SELECT timestamp, SUM(count) as c FROM zone_logs GROUP BY timestamp "
        "ORDER BY timestamp DESC LIMIT 60", conn)
    if not hst.empty:
        hst['timestamp'] = pd.to_datetime(hst['timestamp'])
        hst.set_index('timestamp', inplace=True)
        st.line_chart(hst['c'])
    else:
        st.info("⏳ Awaiting crowd history data...")

    st.markdown("---")

    st.markdown("#### 📄 End-of-Day Reports")

    col_pdf, col_csv, col_excel, col_space = st.columns([1, 1, 1, 2])

    # ── PDF Report ──────────────────────────────────────────────
    with col_pdf:
        if st.button("📄 PDF Report", help="Generate a branded PDF summary of today's activity", use_container_width=True):
            try:
                import export_to_pdf
                pdf_path = export_to_pdf.generate_pdf_report()
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="⬇️ Download PDF",
                        data=pdf_file,
                        file_name=f"CrowdSense_Report_{datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                st.success("✅ Generated!")
            except Exception as e:
                st.error(f"Failed: {e}")

    # ── CSV Export ───────────────────────────────────────────────
    with col_csv:
        if st.button("📊 CSV Export", help="Export tracking_logs, zone_logs, social_distance_logs and alerts as flat CSV files", use_container_width=True):
            try:
                import export_data
                export_data.export_to_csv()
                st.success("✅ CSVs saved to project folder!")
                st.caption("Files: tracking_logs.csv, zone_logs.csv, alerts.csv, social_distance_logs.csv")
            except Exception as e:
                st.error(f"CSV export failed: {e}")

    # ── Excel Full Export ────────────────────────────────────────
    with col_excel:
        if st.button("📋 Excel Export", help="Rebuild the full persons registry Excel file with embedded face photos", use_container_width=True):
            try:
                import export_to_excel
                export_to_excel.full_export_from_db()
                if os.path.exists(export_to_excel.EXCEL_LOG_PATH):
                    with open(export_to_excel.EXCEL_LOG_PATH, "rb") as xl_file:
                        st.download_button(
                            label="⬇️ Download Excel",
                            data=xl_file,
                            file_name=f"CrowdSense_Persons_{datetime.now().strftime('%Y%m%d')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        )
                st.success("✅ Excel rebuilt!")
            except Exception as e:
                st.error(f"Excel export failed: {e}")



# ============================================================
# PERSON ID SEARCH (shown in any tab when search triggered)
# ============================================================
if do_search:
    st.markdown("---")
    st.markdown(f"### 🔍 Search Result — Person ID: {search_id}")
    person = get_person_by_id(search_id)
    if person:
        c1, c2 = st.columns([1, 3])
        with c1:
            fp = person.get("face_path")
            if fp and os.path.exists(fp):
                st.image(fp, width=120, caption=f"P:{person['person_id']}")
            else:
                st.markdown("""
                <div style="width:120px;height:120px;background:#232638;border-radius:10px;
                display:flex;align-items:center;justify-content:center;color:#6b778d;font-size:11px;">
                No Photo</div>""", unsafe_allow_html=True)
        with c2:
            age = person.get("age") or "Unknown"
            gender = person.get("gender") or "Unknown"
            mask = person.get("mask_status") or "Unknown"
            apps = person.get("appearances", 1)
            first = str(person.get("first_seen","?"))
            last  = str(person.get("last_seen","?"))

            appeal_badge = f'<span class="badge-blue">🔁 Seen {apps}x</span>' if apps > 1 else ''
            mask_badge   = ('<span class="badge-green">✅ MASK</span>' if mask == "MASK"
                            else '<span class="badge-red">⚠️ NO MASK</span>' if mask == "NO MASK"
                            else '<span class="badge-yellow">? Unknown</span>')
            st.markdown(f"""
            <div class="person-card">
                <div class="person-head">P:{person['person_id']:04d}
                    &nbsp;{appeal_badge}&nbsp;{mask_badge}
                </div>
                <div class="person-row">
                    <div><div class="person-field">Age</div><div class="person-value">{age}</div></div>
                    <div><div class="person-field">Gender</div><div class="person-value">{gender}</div></div>
                    <div><div class="person-field">First Seen</div><div class="person-value">{first}</div></div>
                    <div><div class="person-field">Last Seen</div><div class="person-value">{last}</div></div>
                    <div><div class="person-field">Appearances</div><div class="person-value">{apps}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Event history for this person
        history = pd.read_sql_query(
            "SELECT timestamp, event_type, confidence FROM tracking_logs WHERE person_id=? ORDER BY timestamp DESC LIMIT 20",
            conn, params=(search_id,))
        if not history.empty:
            st.dataframe(history, use_container_width=True)
    else:
        st.warning(f"❌ No person found with ID {search_id}.")


# ============================================================
# VIDEO ANALYZER TAB
# ============================================================
if nav == "📂 Video Analyzer":
    st.markdown("### 📂 Uploaded Video Analysis")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📂 Analyze Custom Video")
    uploaded_file = st.sidebar.file_uploader(
        "Upload video", type=["mp4", "avi", "mov"])

    # Use session_state instead of global for process tracking
    if "upload_proc" not in st.session_state:
        st.session_state.upload_proc = None

    if uploaded_file is not None:
        if st.sidebar.button("▶ Process Video", key="proc_btn"):
            save_path = os.path.join(os.path.dirname(__file__), "uploaded_video.mp4")
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.sidebar.success("✅ Video saved. Starting analysis...")

            # Kill previous process if running
            if st.session_state.upload_proc and st.session_state.upload_proc.poll() is None:
                st.session_state.upload_proc.terminate()

            st.session_state.upload_proc = subprocess.Popen(
                [sys.executable, "main.py",
                 "--source", save_path,
                 "--name",   "Uploaded_Video",
                 "--cam_id", "99"],
                cwd=os.path.dirname(__file__)
            )
            st.sidebar.info(f"PID: {st.session_state.upload_proc.pid}")

    if st.sidebar.button("⏹ Stop Process", key="stop_btn"):
        proc = st.session_state.get("upload_proc")
        if proc and proc.poll() is None:
            proc.terminate()
            st.session_state.upload_proc = None
            st.sidebar.success("Process stopped.")
        else:
            st.sidebar.info("No active process.")

    # Show processed video frame
    upload_frame = os.path.join(os.path.dirname(__file__), "latest_frame_cam99.jpg")
    if os.path.exists(upload_frame) and (time.time() - os.path.getmtime(upload_frame) < 15):
        st.image(upload_frame, use_container_width=True,
                 caption="Processed Uploaded Video")
        st.success("✅ Video is being analyzed.")
    else:
        st.info("Upload a video file in the sidebar and click Process Video to begin.")


# ============================================================
# DB CLOSE + AUTO REFRESH
# ============================================================
conn.close()

if auto_refresh:
    time.sleep(3)
    st.rerun()
