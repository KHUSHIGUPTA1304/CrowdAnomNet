#!/usr/bin/env python3
"""
Cleanup Helper — kill zombie upload processes and remove temp files.

FIX (Windows): proc.send_signal(signal.SIGTERM) is not reliably supported on
Windows. Replaced with proc.terminate() which is cross-platform (SIGTERM on
POSIX, TerminateProcess on Windows).
"""
import os
import sys
from pathlib import Path

try:
    import psutil
except ImportError:
    print("[Cleanup] psutil not installed. Run: pip install psutil")
    psutil = None


def kill_upload_procs():
    """Kill any running main.py upload processes (cam_id 99)."""
    if psutil is None:
        print("[Cleanup] psutil unavailable — cannot kill processes.")
        return

    killed = 0
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        cmdline = ' '.join(proc.info['cmdline'] or [])
        if 'main.py' in cmdline and '--cam_id' in cmdline and '99' in cmdline:
            try:
                proc.terminate()   # Cross-platform: SIGTERM on POSIX, TerminateProcess on Windows
                killed += 1
                print(f"[Cleanup] Terminated PID {proc.info['pid']}")
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                print(f"[Cleanup] Could not terminate PID {proc.info['pid']}: {e}")
    print(f"[Cleanup] Terminated {killed} upload process(es).")


def clean_temp():
    """Remove generated temp files from the working directory."""
    temps = [
        'uploaded_video.mp4',
        'latest_frame_cam99.jpg',
        'latest_frame_cam99_heatmap.jpg',
        'latest_frame_cam99_zones.jpg',
        'upload_debug*.txt',
        'upload_log.txt',
    ]
    cleaned = 0
    for pattern in temps:
        for f in Path('.').glob(pattern):
            try:
                f.unlink()
                print(f"[Cleanup] Removed {f}")
                cleaned += 1
            except OSError as e:
                print(f"[Cleanup] Could not remove {f}: {e}")
    print(f"[Cleanup] Removed {cleaned} temp file(s).")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'kill':
        kill_upload_procs()
    elif len(sys.argv) > 1 and sys.argv[1] == 'clean':
        clean_temp()
    else:
        kill_upload_procs()
        clean_temp()
    print("[Cleanup] Done.")
