#!/usr/bin/env python3
"""
Gallery App — standalone desktop-style browser for person-finder output.
Runs on port 5051, independent from the scan app on 5050.
Supports real-time file watching via watchdog + SSE and native window via pywebview.
"""

import json
import os
import webbrowser
import shutil
import logging
import threading
import time

from flask import Flask, jsonify, request, send_from_directory, send_file, Response

import sys as _sys

if getattr(_sys, 'frozen', False):
    # Running as PyInstaller exe
    _exe_dir = os.path.dirname(_sys.executable)
    _data_dir = _sys._MEIPASS
    OUTPUT_DIR = os.path.join(_exe_dir, "output")
    THUMBS_DIR = os.path.join(_exe_dir, ".thumbs_cache")
    FRONTEND_DIR = os.path.join(_data_dir, "frontend", "dist")
    # If no output/ next to exe, check parent (portable mode)
    if not os.path.isdir(OUTPUT_DIR):
        _parent = os.path.join(_exe_dir, "..", "output")
        if os.path.isdir(_parent):
            OUTPUT_DIR = os.path.abspath(_parent)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    THUMBS_DIR = os.path.join(BASE_DIR, ".thumbs_cache")
    FRONTEND_DIR = os.path.join(BASE_DIR, "frontend", "dist")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gallery")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# File watcher (watchdog)
# ---------------------------------------------------------------------------

_change_event = threading.Event()
_watcher_started = False
_watcher_lock = threading.Lock()


def _start_watcher():
    global _watcher_started
    with _watcher_lock:
        if _watcher_started:
            return
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            class _GalleryHandler(FileSystemEventHandler):
                def on_created(self, event):
                    if event.is_directory:
                        return
                    if event.src_path.lower().endswith(".jpg"):
                        _change_event.set()

                def on_modified(self, event):
                    if event.is_directory:
                        return
                    if event.src_path.lower().endswith(".jpg"):
                        _change_event.set()

            os.makedirs(OUTPUT_DIR, exist_ok=True)
            _handler = _GalleryHandler()
            _observer = Observer()
            _observer.schedule(_handler, OUTPUT_DIR, recursive=True)
            _observer.start()
            _watcher_started = True
            logger.info("File watcher started on %s", OUTPUT_DIR)
        except Exception as e:
            logger.warning("File watcher not available (watchdog missing?): %s", e)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/assets/<path:filename>")
def serve_assets(filename):
    return send_from_directory(os.path.join(FRONTEND_DIR, "assets"), filename)


@app.route("/<path:path>")
def fallback(path):
    if path.startswith("api/") or path.startswith("frames/"):
        return jsonify({"error": "Not found"}), 404
    try:
        return send_from_directory(FRONTEND_DIR, "index.html")
    except Exception:
        return jsonify({"error": "Not found"}), 404


@app.route("/api/status")
def api_status():
    return jsonify({"ok": True})


@app.route("/api/events")
def sse_events():
    _start_watcher()

    def generate():
        while True:
            if _change_event.wait(timeout=2):
                _change_event.clear()
                yield "data: refresh\n\n"
            yield "data: heartbeat\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive",
                             "Access-Control-Allow-Origin": "*"})


# ---------------------------------------------------------------------------
# Video data & actions
# ---------------------------------------------------------------------------

def _safe_join(base, *paths):
    result = os.path.normpath(os.path.join(base, *paths))
    if not result.startswith(os.path.normpath(base)):
        raise ValueError("Path traversal")
    return result


@app.route("/api/videos")
def api_videos():
    if not os.path.isdir(OUTPUT_DIR):
        return jsonify({"videos": []})
    videos = []
    for vid in sorted(os.listdir(OUTPUT_DIR)):
        vdir = os.path.join(OUTPUT_DIR, vid)
        if not os.path.isdir(vdir):
            continue
        frames = sorted(f for f in os.listdir(vdir) if f.endswith(".jpg"))
        review_dir = os.path.join(vdir, "review")
        review_frames = []
        if os.path.isdir(review_dir):
            review_frames = sorted(f for f in os.listdir(review_dir) if f.endswith(".jpg"))
        if frames or review_frames:
            videos.append({
                "video_id": vid,
                "frame_count": len(frames),
                "review_count": len(review_frames),
                "frames": frames,
                "review_frames": review_frames,
            })
    return jsonify({"videos": videos})


@app.route("/api/meta/<video_id>")
def api_meta(video_id):
    vdir = _safe_join(OUTPUT_DIR, video_id)
    meta_path = os.path.join(vdir, "review", "review_meta.json")
    if not os.path.isfile(meta_path):
        return jsonify({})
    try:
        with open(meta_path) as f:
            return jsonify(json.load(f))
    except Exception:
        return jsonify({})


@app.route("/api/restore/<video_id>/<filename>", methods=["POST"])
def api_restore(video_id, filename):
    vdir = _safe_join(OUTPUT_DIR, video_id)
    safe = os.path.normpath(filename)
    src = os.path.join(vdir, "review", safe)
    dst = os.path.join(vdir, safe)
    if not os.path.isfile(src):
        return jsonify({"error": "File not found in review"}), 404
    try:
        os.rename(src, dst)
        src_json = src.replace(".jpg", ".json")
        dst_json = dst.replace(".jpg", ".json")
        if os.path.isfile(src_json):
            os.rename(src_json, dst_json)
        meta_path = os.path.join(vdir, "review", "review_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                meta.pop(safe, None)
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
            except Exception:
                pass
        logger.info("Restored %s from review/", safe)
        return jsonify({"ok": True})
    except OSError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/restore-all/<video_id>", methods=["POST"])
def api_restore_all(video_id):
    vdir = _safe_join(OUTPUT_DIR, video_id)
    review_dir = os.path.join(vdir, "review")
    if not os.path.isdir(review_dir):
        return jsonify({"error": "No review folder"}), 404
    restored = 0
    failed = 0
    for fname in sorted(os.listdir(review_dir)):
        if not fname.endswith(".jpg"):
            continue
        try:
            resp = api_restore(video_id, fname)
            if resp.status_code == 200:
                restored += 1
            else:
                failed += 1
        except Exception:
            failed += 1
    return jsonify({"restored": restored, "failed": failed})


@app.route("/api/clear-review/<video_id>", methods=["POST"])
def api_clear_review(video_id):
    vdir = _safe_join(OUTPUT_DIR, video_id)
    review_dir = os.path.join(vdir, "review")
    if not os.path.isdir(review_dir):
        return jsonify({"error": "No review folder"}), 404
    deleted = 0
    for fname in os.listdir(review_dir):
        fpath = os.path.join(review_dir, fname)
        try:
            os.remove(fpath)
            deleted += 1
        except OSError:
            pass
    try:
        if not os.listdir(review_dir):
            shutil.rmtree(review_dir, ignore_errors=True)
    except Exception:
        pass
    logger.info("Cleared review/ (%d files removed)", deleted)
    return jsonify({"deleted": deleted})


@app.route("/api/delete-frame/<video_id>/<filename>", methods=["POST"])
def api_delete_frame(video_id, filename):
    vdir = _safe_join(OUTPUT_DIR, video_id)
    safe = os.path.normpath(filename)
    fpath = os.path.join(vdir, safe)
    if not os.path.isfile(fpath):
        return jsonify({"error": "File not found"}), 404
    try:
        os.remove(fpath)
        json_path = fpath.replace(".jpg", ".json")
        if os.path.isfile(json_path):
            os.remove(json_path)
        logger.info("Deleted %s", safe)
        return jsonify({"ok": True})
    except OSError as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Bulk actions (multi-select)
# ---------------------------------------------------------------------------

@app.route("/api/recycle", methods=["POST"])
def api_recycle():
    """Move frames from a video dir into its review/ folder (recycle bin)."""
    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id")
    files = data.get("files") or []
    if not video_id or not files:
        return jsonify({"error": "video_id and files required"}), 400
    vdir = _safe_join(OUTPUT_DIR, video_id)
    review_dir = os.path.join(vdir, "review")
    os.makedirs(review_dir, exist_ok=True)
    moved = 0
    for fname in files:
        safe = os.path.basename(fname)
        src = os.path.join(vdir, safe)
        dst = os.path.join(review_dir, safe)
        if not os.path.isfile(src) or os.path.exists(dst):
            continue
        try:
            os.rename(src, dst)
            src_json = src.replace(".jpg", ".json")
            dst_json = dst.replace(".jpg", ".json")
            if os.path.isfile(src_json):
                os.rename(src_json, dst_json)
            moved += 1
        except OSError:
            pass
    logger.info("Recycled %d frame(s) in %s", moved, video_id)
    return jsonify({"moved": moved})


@app.route("/api/restore-files", methods=["POST"])
def api_restore_files():
    """Restore frames from review/ back into the video dir."""
    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id")
    files = data.get("files") or []
    if not video_id or not files:
        return jsonify({"error": "video_id and files required"}), 400
    vdir = _safe_join(OUTPUT_DIR, video_id)
    review_dir = os.path.join(vdir, "review")
    restored = 0
    for fname in files:
        safe = os.path.basename(fname)
        src = os.path.join(review_dir, safe)
        dst = os.path.join(vdir, safe)
        if not os.path.isfile(src) or os.path.exists(dst):
            continue
        try:
            os.rename(src, dst)
            src_json = src.replace(".jpg", ".json")
            dst_json = dst.replace(".jpg", ".json")
            if os.path.isfile(src_json):
                os.rename(src_json, dst_json)
            restored += 1
        except OSError:
            pass
    logger.info("Restored %d frame(s) in %s", restored, video_id)
    return jsonify({"restored": restored})


@app.route("/api/delete-files", methods=["POST"])
def api_delete_files():
    """Permanently delete frames (from review/ recycle bin or the video dir)."""
    data = request.get_json(silent=True) or {}
    video_id = data.get("video_id")
    files = data.get("files") or []
    if not video_id or not files:
        return jsonify({"error": "video_id and files required"}), 400
    vdir = _safe_join(OUTPUT_DIR, video_id)
    review_dir = os.path.join(vdir, "review")
    deleted = 0
    for fname in files:
        safe = os.path.basename(fname)
        for base in (review_dir, vdir):
            fpath = os.path.join(base, safe)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                    jpath = fpath.replace(".jpg", ".json")
                    if os.path.isfile(jpath):
                        os.remove(jpath)
                    deleted += 1
                except OSError:
                    pass
    logger.info("Permanently deleted %d frame(s) in %s", deleted, video_id)
    return jsonify({"deleted": deleted})


@app.route("/frames/<path:subpath>")
def serve_frames(subpath):
    safe = subpath.replace("\\", "/")
    full = os.path.normpath(os.path.join(OUTPUT_DIR, safe))
    if not full.startswith(os.path.normpath(OUTPUT_DIR)):
        return "Forbidden", 403
    if not os.path.exists(full):
        return "Not found", 404
    resp = send_from_directory(OUTPUT_DIR, safe)
    # Filenames are unique + immutable → safe to cache forever
    resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp


# ---------------------------------------------------------------------------
# Thumbnails (on-demand WebP, cached on disk)
# ---------------------------------------------------------------------------

THUMB_MAX_WIDTH = 320
_thumb_lock = threading.Lock()


def _thumb_rel(video_id, filename):
    """Relative cache path for a frame, mirroring its folder (review/ preserved)."""
    safe_vid = os.path.basename(video_id)
    safe = filename.replace("\\", "/")
    parts = [os.path.basename(p) for p in safe.split("/") if p]
    if not parts:
        return None
    stem, _ext = os.path.splitext(parts[-1])
    parts[-1] = stem + ".webp"
    return os.path.join(safe_vid, *parts)


def _generate_thumb(video_id, filename):
    """Create a WebP thumbnail for a frame. Returns cache-rel path or None."""
    vdir = _safe_join(OUTPUT_DIR, video_id)
    src = os.path.join(vdir, filename.replace("\\", "/"))
    if not os.path.isfile(src):
        return None
    rel = _thumb_rel(video_id, filename)
    if not rel:
        return None
    dst = os.path.join(THUMBS_DIR, rel)
    with _thumb_lock:
        if os.path.isfile(dst):
            return rel
        try:
            import cv2 as _cv2
            img = _cv2.imread(src)
            if img is None:
                return None
            h, w = img.shape[:2]
            if w > THUMB_MAX_WIDTH:
                nh = max(1, int(round(h * THUMB_MAX_WIDTH / w)))
                img = _cv2.resize(img, (THUMB_MAX_WIDTH, nh), interpolation=_cv2.INTER_AREA)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            _tmp = dst + ".tmp"
            ok, buf = _cv2.imencode(".webp", img, [int(_cv2.IMWRITE_WEBP_QUALITY), 75])
            if not ok:
                return None
            with open(_tmp, "wb") as f:
                f.write(buf.tobytes())
            os.replace(_tmp, dst)
            return rel
        except Exception as e:
            logger.warning("Thumbnail generation failed for %s/%s: %s", video_id, filename, e)
            return None


@app.route("/thumbs/<video_id>/<path:filename>")
def serve_thumbs(video_id, filename):
    safe_vid = os.path.basename(video_id)
    safe = filename.replace("\\", "/")
    vdir = _safe_join(OUTPUT_DIR, safe_vid)
    src = os.path.join(vdir, safe)
    if not os.path.isfile(src):
        return "Not found", 404

    rel = _generate_thumb(safe_vid, safe)
    if rel and os.path.isfile(os.path.join(THUMBS_DIR, rel)):
        resp = send_file(os.path.join(THUMBS_DIR, rel), mimetype="image/webp")
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    # Fallback: serve the original file
    resp = send_file(os.path.join(OUTPUT_DIR, os.path.join(safe_vid, safe)))
    resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_server(port=5051, debug=False):
    logger.info("Starting gallery server on port %d", port)
    app.run(host="127.0.0.1", port=port, debug=debug)


if __name__ == "__main__":
    port = 5051
    print("=" * 60)
    print("  Person Finder — Gallery")
    print("  Open http://localhost:%d in your browser" % port)
    print("=" * 60)
    webbrowser.open("http://localhost:%d" % port)
    app.run(host="127.0.0.1", port=port, debug=False)
