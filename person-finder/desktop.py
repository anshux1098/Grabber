#!/usr/bin/env python3
"""
Desktop Gallery — native window wrapper for the gallery Flask app.
Runs the Flask server on 5051 in a background thread and opens
a pywebview native window.

Usage:
    python desktop.py
"""

import os
import sys
import threading
import time
import socket
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("desktop")

# Ensure we can import gallery
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def _port_open(host, port, timeout=2):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        result = s.connect_ex((host, port))
        s.close()
        return result == 0
    except Exception:
        return False


def _wait_for_server(host, port, timeout=15):
    start = time.time()
    while time.time() - start < timeout:
        if _port_open(host, port):
            return True
        time.sleep(0.3)
    return False


def main():
    # ── Import here so Flask init happens in this thread ──
    from gallery import app

    port = 5051
    host = "127.0.0.1"

    logger.info("Starting gallery server...")

    # Start Flask in a background thread
    _flask_thread = threading.Thread(
        target=app.run,
        args=(host, port),
        kwargs={"debug": False, "use_reloader": False},
        daemon=True,
    )
    _flask_thread.start()

    # Wait for the server to be ready
    if not _wait_for_server(host, port):
        logger.error("Gallery server failed to start within 15s")
        sys.exit(1)

    logger.info("Gallery server ready on http://%s:%d", host, port)

    # ── Start pywebview (blocking) ──
    import webview

    logger.info("Opening desktop window...")

    # Try to set DPI awareness for sharper rendering on high-DPI displays
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    # Create window
    window = webview.create_window(
        title="Gallery",
        url="http://%s:%d" % (host, port),
        width=1200,
        height=800,
        min_size=(900, 600),
        resizable=True,
        fullscreen=False,
        text_select=True,
        confirm_close=True,
        easy_drag=False,
    )

    webview.start(debug=False, http_server=False)


if __name__ == "__main__":
    main()
