#!/usr/bin/env python3
"""
Person Finder — Web Dashboard
Start with:  python app.py
Then open http://localhost:5050
"""

import glob as _glob
import json
import logging
import os
import threading
import time
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

try:
    import psutil as _psutil
    _HAVE_PSUTIL = True
except Exception:
    _HAVE_PSUTIL = False

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, render_template

_NOTIFIER = None
try:
    from plyer import notification as _plyer_notify
    _NOTIFIER = "plyer"
except Exception:
    try:
        import winsound as _ws
        _NOTIFIER = "winsound"
    except Exception:
        _NOTIFIER = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from downloader import resolve_video, delete_video, expand_playlist, is_playlist_url
from face_matcher import (
    load_reference_encodings,
    process_frame,
    spatial_cleanup_video,
    cluster_cleanup_frames,
    draw_boxes,
    is_duplicate_face,
    init_worker,
    process_frame_worker,
    HAS_FACE_RECOGNITION,
)
from main import make_summary, print_summary

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

logger = logging.getLogger("person-finder")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

state_lock = threading.Lock()
stop_event = threading.Event()
app_state = {
    "running": False,
    "phase": "idle",
    "current_idx": 0,
    "total": 0,
    "current_url": "",
    "video_id": "",
    "video_title": "",
    "frames_scanned": 0,
    "frames_matched": 0,
    "frames_skipped_side": 0,
    "frames_skipped_small": 0,
    "frames_skipped_dup": 0,
    "frames_skipped_nomatch": 0,
    "frames_skipped_body": 0,
    "frames_skipped_spatial": 0,
    "frames_skipped_blurry": 0,
    "frames_skipped_eyes": 0,
    "frames_skipped_gap": 0,
    "frame_progress": "",
    "log": [],
    "results": {},
    "error": None,
    "interval": 1.0,
    "tolerance": 0.4,
    "high_confidence": 0.4,
    "frontal_only": True,
    "frontal_threshold": 0.15,
    "dedup_threshold": 0.15,
    "min_face_size": 60,
    "require_body": True,
    "body_type": "half",
    "spatial_iou": 0.6,
    "min_sharpness": 20,
    "min_eye_openness": 0.2,
    "min_save_gap": 3.0,
    "workers": None,
    "summary": None,
    "eta_seconds": None,
    "completed_count": 0,
    "stopped_by_user": False,
}


def update_state(**kwargs):
    with state_lock:
        for k, v in kwargs.items():
            app_state[k] = v


def get_state():
    with state_lock:
        return dict(app_state)


# ---------------------------------------------------------------------------
# Log handler
# ---------------------------------------------------------------------------

MAX_LOG_LINES = 200


class StateLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        with state_lock:
            app_state["log"].append(msg)
            if len(app_state["log"]) > MAX_LOG_LINES:
                app_state["log"] = app_state["log"][-MAX_LOG_LINES:]


_log_handler = StateLogHandler()
_log_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
_log_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_log_handler)

# ---------------------------------------------------------------------------
# File logging with rotation (keep last 5 run logs)
# ---------------------------------------------------------------------------

LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)


def _rotate_run_logs():
    log_files = sorted(
        _glob.glob(os.path.join(LOGS_DIR, "run_*.log")),
        key=os.path.getmtime, reverse=True,
    )
    for fpath in log_files[4:]:
        try:
            os.remove(fpath)
        except OSError:
            pass


_rotate_run_logs()
_run_log_path = os.path.join(LOGS_DIR, "run_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
_run_fh = logging.FileHandler(_run_log_path, encoding="utf-8")
_run_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
_run_fh.setLevel(logging.INFO)
logging.getLogger().addHandler(_run_fh)


def _safe_worker_count(requested=None):
    """Return a safe worker count respecting both CPU count and free memory.

    Each worker process uses ~370 MB after face_recognition model loading.
    We reserve 1 GB for the main process + OS breathing room.
    Returns at least 1, at most cpu_count - 1, capped by available memory.
    """
    cpu_limit = max(1, (os.cpu_count() or 4) - 1)
    if _HAVE_PSUTIL:
        try:
            free_mb = _psutil.virtual_memory().available / 1048576
            mem_max_workers = max(1, int((free_mb - 1024) / 370))
            result = cpu_limit
            if mem_max_workers < result:
                result = mem_max_workers
                logger.info(
                    "MEMORY-AWARE WORKER CAP: %d free MB → max %d workers "
                    "(requested=%s, cpu_limit=%d)",
                    int(free_mb), result, requested, cpu_limit,
                )
            if requested is not None and requested > 0:
                result = min(requested, result)
            return max(1, result)
        except Exception:
            pass
    return max(1, requested if (requested is not None and requested > 0) else cpu_limit)


def _notify_completion(title, message):
    try:
        if _NOTIFIER == "plyer":
            _plyer_notify.notify(title=title, message=message, timeout=10, app_name="Person Finder")
        elif _NOTIFIER == "winsound":
            for _ in range(3):
                _ws.Beep(800, 200)
                time.sleep(0.15)
        logger.info("NOTIFICATION: %s — %s", title, message)
    except Exception as _ne:
        logger.warning("Notification failed: %s", _ne)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

def _cleanup_one_video(video_out_dir, reference_encodings, tolerance, min_face_size,
                       spatial_iou, video_id, match_count):
    """Run spatial dedup + cluster cleanup in a background thread.
    Called by _worker() for each video after scanning completes.
    Safe to run in a background thread: operates only on its own video directory
    and updates app_state under state_lock.
    """
    try:
        _review_dir = os.path.join(video_out_dir, "review")

        # ── Spatial cleanup ──
        if match_count > 0 and spatial_iou > 0:
            dedup_deleted, dedup_kept = spatial_cleanup_video(
                video_out_dir, reference_encodings,
                tolerance=tolerance, iou_threshold=spatial_iou,
                min_face_size=min_face_size, review_dir=_review_dir,
            )
            if dedup_deleted > 0:
                logging.getLogger("person-finder").info(
                    "Spatial cleanup: %d spatial duplicates moved to review/", dedup_deleted,
                )
                remaining = sorted(f for f in os.listdir(video_out_dir) if f.endswith(".jpg"))
                with state_lock:
                    if video_id in app_state["results"]:
                        app_state["results"][video_id]["frames"] = remaining

        # ── Cluster cleanup (MediaPipe Pose) ──
        cluster_result = cluster_cleanup_frames(
            video_out_dir, reference_encodings,
            tolerance=tolerance, cluster_threshold=0.12,
            min_face_size=min_face_size, review_dir=_review_dir,
        )
        if cluster_result["deleted"] > 0:
            logging.getLogger("person-finder").info(
                "Cluster cleanup: %d before -> %d moved to review/ (%d clusters) -> %d remain",
                cluster_result["before"], cluster_result["deleted"],
                cluster_result["clusters_found"], cluster_result["after"],
            )
            remaining = sorted(f for f in os.listdir(video_out_dir) if f.endswith(".jpg"))
            with state_lock:
                if video_id in app_state["results"]:
                    app_state["results"][video_id]["frames"] = remaining

        # Update review frame list in app_state
        _review_frames = sorted(f for f in os.listdir(_review_dir) if f.endswith(".jpg")) if os.path.isdir(_review_dir) else []
        with state_lock:
            if video_id in app_state["results"]:
                app_state["results"][video_id]["review_frames"] = _review_frames
    except Exception as _cleanup_err:
        logging.getLogger("person-finder").warning(
            "Background cleanup failed for %s: %s", video_id, _cleanup_err,
        )


def _worker(urls, ref_dir, interval, tolerance, frontal_only, frontal_threshold,
            dedup_threshold, min_face_size, require_body, body_type, spatial_iou=0.6,
            workers=None, min_sharpness=20, min_eye_openness=0.2, min_save_gap=3.0,
            high_confidence=0.4, cookies_from_browser=None, cookies_file=None):
    stop_event.clear()
    update_state(
        running=True,
        phase="starting",
        current_idx=0, total=len(urls),
        current_url="", video_id="", video_title="",
        frames_scanned=0, frames_matched=0,
        frames_skipped_side=0, frames_skipped_small=0,
        frames_skipped_dup=0, frames_skipped_nomatch=0,
        frames_skipped_body=0,
        frames_skipped_spatial=0,
        frames_skipped_blurry=0,
        frames_skipped_eyes=0,
        frames_skipped_gap=0,
        frame_progress="", error=None,
        results={}, summary=None,
        stopped_by_user=False,
        eta_seconds=None, completed_count=0,
        interval=interval, tolerance=tolerance,
        high_confidence=high_confidence,
        frontal_only=frontal_only, frontal_threshold=frontal_threshold,
        dedup_threshold=dedup_threshold, min_face_size=min_face_size,
        require_body=require_body, body_type=body_type,
        spatial_iou=spatial_iou,
        min_sharpness=min_sharpness, min_eye_openness=min_eye_openness,
        min_save_gap=min_save_gap,
        workers=workers,
    )
    
    output_dir = os.path.join(BASE_DIR, "output")
    download_dir = os.path.join(BASE_DIR, "downloads")
    processed_log = os.path.join(BASE_DIR, "processed_urls.json")
    error_log = os.path.join(BASE_DIR, "error_log.txt")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)
    
    logger = logging.getLogger("person-finder")
    
    try:
        try:
            reference_encodings = load_reference_encodings(ref_dir)
        except Exception as e:
            update_state(phase="error", error=f"Reference loading failed: {e}", running=False)
            return
        
        logger.info("=" * 60)
        logger.info("HEARTBEAT: Reference summary done. Starting URL processing loop.")
        logger.info("=" * 60)
        
        logger.info("URLs received from frontend: %s", urls)
        logger.info("Number of URLs received: %d", len(urls))
        
        processed = set()
        if os.path.exists(processed_log):
            if os.path.getsize(processed_log) > 0:
                try:
                    with open(processed_log, encoding="utf-8-sig") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            processed = set(data)
                        elif isinstance(data, dict):
                            processed = set(data.keys())
                except (json.JSONDecodeError, ValueError):
                    logger.warning("processed_urls.json had invalid JSON, initializing fresh")
                    processed = set()
            else:
                logger.warning("processed_urls.json was empty, initializing fresh")
                processed = set()
        
        new_urls = [u for u in urls if u not in processed]
        logger.info("URLs already processed: %d, new after filtering: %d", len(processed), len(new_urls))
        
        if not new_urls:
            logger.info("All %d URL(s) already processed \u2014 nothing to do. Returning.", len(urls))
            update_state(phase="done", running=False)
            return
        
        logger.info("HEARTBEAT: %d URLs queued for processing: %s", len(new_urls), new_urls)
        
        logger.info("_worker received — cookies_from_browser=%s cookies_file=%s", cookies_from_browser, cookies_file)
        from concurrent.futures import ThreadPoolExecutor as _TEx
        from downloader import expand_playlist
        expanded = []
        logger.info("Expanding playlists for %d URL(s)...", len(new_urls))
        for u in new_urls:
            logger.info("  Checking playlist: %s", u)
            children = expand_playlist(u)
            if children is None:
                expanded.append(u)
            elif children:
                for vu, vt in children:
                    expanded.append(vu)
                logger.info("    -> %d items", len(children))
            else:
                logger.info("    -> empty/failed")
        new_urls = expanded
        logger.info("After playlist expansion: %d URL(s)", len(new_urls))
        
        if not new_urls:
            logger.info("No URL(s) remain after playlist expansion \u2014 nothing to do.")
            update_state(phase="done", running=False)
            return



        total = len(new_urls)
        run_start = time.time()
        per_video = []
        total_scanned = 0
        completed_video_times = []
        total_skip_reasons = {"no_match": 0, "side_profile": 0, "too_small": 0, "duplicate": 0, "no_body": 0, "no_spatial": 0, "blurry": 0, "eyes_closed": 0, "time_gap": 0}
        _prefetch_pool = _TEx(max_workers=1)
        _prefetch_next = None
        _cleanup_threads = []
        
        for idx, url in enumerate(new_urls, 1):
            if stop_event.is_set():
                logger.info("STOP requested — aborting before video %d/%d", idx, total)
                per_video.append({
                    "url": url, "video_id": "", "title": "",
                    "matches_saved": 0, "frames_scanned": 0,
                    "skipped_no_match": 0, "skipped_side": 0,
                    "skipped_small": 0, "skipped_dup": 0,
                    "skipped_body": 0, "skipped_spatial": 0,
                    "skipped_blurry": 0, "skipped_eyes": 0, "skipped_gap": 0,
                    "time_seconds": 0, "status": "cancelled",
                })
                break
            video_start = time.time()
            scanned = 0
            match_count = 0
            skipped_side = 0
            skipped_small = 0
            skipped_dup = 0
            skipped_nomatch = 0
            skipped_body = 0
            skipped_spatial = 0
            skipped_blurry = 0
            skipped_eyes = 0
            skipped_gap = 0
            last_saved_encoding = None
            last_save_time = None
            saved_locations = []
            video_id = ""
            title = ""
            video_status = "ok"
            video_completed_normally = False
            results_list = []

            update_state(
                phase="resolving", current_idx=idx, total=total,
                current_url=url, frames_scanned=0, frames_matched=0,
                frames_skipped_side=0, frames_skipped_small=0,
                frames_skipped_dup=0, frames_skipped_nomatch=0,
                frames_skipped_body=0,
                frames_skipped_spatial=0,
                frames_skipped_blurry=0, frames_skipped_eyes=0, frames_skipped_gap=0,
            )

            # Check if this URL was pre-downloaded by the background prefetcher
            _prefetch_hit = False
            if _prefetch_next is not None and _prefetch_next.done():
                try:
                    _vp, _vid, _vt = _prefetch_next.result()
                    if _vp is not None:
                        video_path, video_id, title = _vp, _vid, _vt
                        _prefetch_hit = True
                        logger.info("Using pre-downloaded video: %s", video_path)
                except Exception:
                    pass  # prefetch failed — will download normally

            if not _prefetch_hit:
                if _prefetch_next is not None and not _prefetch_next.done():
                    # Wait for ongoing prefetch instead of starting a second download
                    try:
                        _vp, _vid, _vt = _prefetch_next.result(timeout=120)
                        if _vp is not None:
                            video_path, video_id, title = _vp, _vid, _vt
                            _prefetch_hit = True
                            logger.info("Waited for pre-downloaded video: %s", video_path)
                    except Exception:
                        logger.warning("Prefetch timed out after 120s — downloading synchronously")

            if not _prefetch_hit:
                video_path, video_id, title = resolve_video(url, download_dir, cookies_from_browser=cookies_from_browser, cookies_file=cookies_file)
            if video_path is None:
                logger = logging.getLogger("person-finder")
                logger.warning("Skipping URL \u2014 could not obtain video.")
                video_status = "download_failed"
                per_video.append({
                    "url": url, "video_id": video_id, "title": title,
                    "matches_saved": 0, "frames_scanned": 0,
                    "skipped_no_match": 0, "skipped_side": 0,
                    "skipped_small": 0, "skipped_dup": 0,
                    "skipped_body": 0, "skipped_spatial": 0,
                    "time_seconds": round(time.time() - video_start, 1), "status": video_status,
                })
                continue

            # Kick off background download of the NEXT video
            if idx < total:
                _prefetch_next = _prefetch_pool.submit(
                    resolve_video, new_urls[idx], download_dir,
                    cookies_from_browser=cookies_from_browser,
                    cookies_file=cookies_file,
                )
            else:
                _prefetch_next = None

            update_state(
                phase="scanning", video_id=video_id, video_title=title,
                frames_scanned=0, frames_matched=0,
                frames_skipped_side=0, frames_skipped_small=0,
                frames_skipped_dup=0, frames_skipped_nomatch=0,
                frames_skipped_body=0,
                frames_skipped_spatial=0,
                frames_skipped_blurry=0, frames_skipped_eyes=0, frames_skipped_gap=0,
            )

            video_out_dir = os.path.join(output_dir, video_id)
            os.makedirs(video_out_dir, exist_ok=True)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                delete_video(video_path, reason="video file could not be opened")
                video_status = "other"
                per_video.append({
                    "url": url, "video_id": video_id, "title": title,
                    "matches_saved": 0, "frames_scanned": 0,
                    "skipped_no_match": 0, "skipped_side": 0,
                    "skipped_small": 0, "skipped_dup": 0,
                    "skipped_body": 0, "skipped_spatial": 0,
                    "time_seconds": round(time.time() - video_start, 1), "status": video_status,
                })
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_skip = max(1, int(round(fps * interval)))
            frame_idx = 0

            workers = _safe_worker_count(requested=workers)
            logger.info("Using %d parallel workers (bounded-queue=%d) for face detection...", workers, workers * 2)

            MAX_IN_FLIGHT = max(1, workers * 2)
            pending = []  # [(future, frame_copy, timestamp, frame_idx)]
            results_processed = 0
            files_written = 0
            last_heartbeat = time.time()
            pool_broken = False

            try:
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=init_worker,
                    initargs=(reference_encodings, tolerance, min_face_size,
                              require_body, body_type),
                ) as executor:
                    while not pool_broken:
                        # Fill pipeline up to MAX_IN_FLIGHT
                        while len(pending) < MAX_IN_FLIGHT:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            if frame_idx % frame_skip == 0:
                                scanned += 1
                                timestamp = frame_idx / fps
                                future = executor.submit(
                                    process_frame_worker, frame, frame_idx, timestamp,
                                )
                                pending.append((future, frame.copy(), timestamp, frame_idx))
                            frame_idx += 1

                        if scanned > 0:
                            update_state(frames_scanned=scanned, frames_matched=match_count)
                        if not pending:
                            break  # no more frames AND no in-flight work

                        # Mid-video stop check (between batches, not mid-frame-write)
                        if stop_event.is_set():
                            logger.info("STOP requested mid-video — draining remaining pending work")
                            video_completed_normally = False
                            video_status = "cancelled"
                            # Drain remaining futures (don't submit new frames)
                            for _fut, _frame, _ts, _fid in pending:
                                try:
                                    _fut.result(timeout=60)
                                except Exception:
                                    pass
                            pending.clear()
                            break

                        # Process OLDEST result (submission order = chronological)
                        future, orig_frame, timestamp, fid = pending.pop(0)
                        try:
                            result = future.result(timeout=60)
                        except TimeoutError:
                            logger.error("TIMEOUT on frame %d \u2014 worker hung >60s, skipping", fid)
                            continue
                        except BrokenProcessPool as bpe:
                            logger.critical("BROKEN POOL on frame %d: %s", fid, bpe, exc_info=True)
                            pool_broken = True
                            break
                        except Exception as e:
                            logger.error("Worker error on frame %d: %s", fid, e, exc_info=True)
                            continue

                        results_processed += 1
                        skipped_small += result.get("skipped_small", 0)
                        skipped_nomatch += result.get("skipped_nomatch", 0)
                        skipped_body += result.get("skipped_body", 0)

                        matches = result.get("matches", [])
                        if not matches:
                            continue

                        # Best match (lowest distance)
                        best = min(matches, key=lambda m: m[1])
                        loc, dist, encoding = best

                        logger.info(
                            "Frame %d at %.1fs: %d face(s), best dist=%.4f -> %s",
                            fid, timestamp, len(matches), dist,
                            "MATCH" if dist <= tolerance else "REJECT",
                        )

                        if dist > tolerance:
                            continue

                        # Save-gap check (main process, chronological ordering)
                        if min_save_gap > 0 and last_save_time is not None and (timestamp - last_save_time) < min_save_gap:
                            skipped_gap += 1
                            continue

                        # Dedup check (main process, against last saved encoding)
                        if dedup_threshold is not None and last_saved_encoding is not None:
                            if is_duplicate_face(encoding, last_saved_encoding, dedup_threshold):
                                skipped_dup += 1
                                continue

                        # Save!
                        match_count += 1
                        last_save_time = timestamp
                        last_saved_encoding = encoding

                        annotated = draw_boxes(orig_frame, [(loc, dist)])
                        success, jpeg_buf = cv2.imencode('.jpg', annotated)
                        if success:
                            out_name = f"frame_{match_count:04d}_t{timestamp:.1f}s_d{dist:.2f}.jpg"
                            out_path = os.path.join(video_out_dir, out_name)
                            with open(out_path, 'wb') as f:
                                f.write(jpeg_buf.tobytes())
                            meta_name = out_name.replace('.jpg', '.json')
                            meta_path = os.path.join(video_out_dir, meta_name)
                            with open(meta_path, 'w') as f:
                                json.dump({
                                    "bbox": list(loc),
                                    "encoding": [float(x) for x in encoding],
                                    "timestamp": round(timestamp, 1),
                                    "distance": round(dist, 4),
                                }, f)
                            results_list.append(out_name)
                            files_written += 1
                            logger.info(
                                "  SAVED #%d distance=%.4f t=%.1fs -> %s",
                                match_count, dist, timestamp, out_name,
                            )

                        # Heartbeat every 15s
                        now = time.time()
                        if now - last_heartbeat >= 15:
                            busy = len(pending)
                            pct = 100.0 * frame_idx / total_frames if total_frames else 0
                            logger.info(
                                "HEARTBEAT: pool=%d/%d busy  pending=%d  progress=%d/%d (%d%%)  "
                                "scanned=%d  processed=%d  matches=%d  small=%d  nomatch=%d  gap=%d  dup=%d  saved=%d",
                                busy, MAX_IN_FLIGHT, busy,
                                frame_idx, total_frames, int(pct),
                                scanned, results_processed, match_count,
                                skipped_small, skipped_nomatch, skipped_gap, skipped_dup,
                                files_written,
                            )
                            last_heartbeat = now

                        if scanned % 50 == 0:
                            pct = 100.0 * frame_idx / total_frames if total_frames else 0
                            logger.info(
                                "  progress: %d/%d (%d%%)  scanned=%d  matches=%d  small=%d  nomatch=%d  gap=%d  dup=%d  processed=%d  saved=%d",
                                frame_idx, total_frames, int(pct),
                                scanned, match_count, skipped_small, skipped_nomatch,
                                skipped_gap, skipped_dup,
                                results_processed, files_written,
                            )
                            update_state(
                                frames_scanned=scanned, frames_matched=match_count,
                                frames_skipped_small=skipped_small,
                                frames_skipped_nomatch=skipped_nomatch,
                                frames_skipped_gap=skipped_gap,
                                frames_skipped_dup=skipped_dup,
                            )

                # Video done — log verification counters
                video_completed_normally = True
                logger.info(
                    "VIDEO DONE: results_processed=%d, files_written=%d, match_count=%d",
                    results_processed, files_written, match_count,
                )
                if files_written > results_processed:
                    logger.error("!!! SAVE-AT-MOST-ONCE VIOLATION: files_written > results_processed !!!")

            except Exception as e:
                logger.error("Error processing video: %s", e, exc_info=True)
            finally:
                cap.release()

                video_time = round(time.time() - video_start, 1)
                total_scanned += scanned
                total_skip_reasons["no_match"] += skipped_nomatch
                total_skip_reasons["side_profile"] += skipped_side
                total_skip_reasons["too_small"] += skipped_small
                total_skip_reasons["duplicate"] += skipped_dup
                total_skip_reasons["no_body"] += skipped_body
                total_skip_reasons["no_spatial"] += skipped_spatial
                total_skip_reasons["blurry"] += skipped_blurry
                total_skip_reasons["eyes_closed"] += skipped_eyes
                total_skip_reasons["time_gap"] += skipped_gap
                per_video.append({
                    "url": url, "video_id": video_id, "title": title,
                    "matches_saved": match_count, "frames_scanned": scanned,
                    "skipped_no_match": skipped_nomatch, "skipped_side": skipped_side,
                    "skipped_small": skipped_small, "skipped_dup": skipped_dup,
                    "skipped_body": skipped_body, "skipped_spatial": skipped_spatial,
                    "skipped_blurry": skipped_blurry, "skipped_eyes": skipped_eyes, "skipped_gap": skipped_gap,
                    "time_seconds": video_time, "status": video_status,
                })

                # ETA: running average of time-per-completed video
                if video_status == "ok" and video_time > 0:
                    completed_video_times.append(video_time)
                    avg = sum(completed_video_times) / len(completed_video_times)
                    remaining = total - idx
                    eta = avg * remaining
                    update_state(
                        completed_count=len(completed_video_times),
                        eta_seconds=round(eta, 1),
                    )

                results_dict = {}
                if os.path.isdir(video_out_dir):
                    for root, dirs, files in os.walk(video_out_dir):
                        for f in sorted(files):
                            if f.endswith(".jpg"):
                                rel = os.path.relpath(os.path.join(root, f), video_out_dir)
                                results_dict.setdefault(os.path.dirname(rel) if os.path.dirname(rel) else ".", []).append(f)
                with state_lock:
                    app_state["results"][video_id] = {
                        "frames": results_list,
                        "all_frames": results_dict,
                        "dir": video_out_dir,
                    }

                if results_list:
                    if match_count > 300:
                        # Safety cap: run cleanup inline to avoid OOM
                        # when too many matches compete with the next scan
                        _cleanup_one_video(
                            video_out_dir, reference_encodings,
                            tolerance, min_face_size, spatial_iou,
                            video_id, match_count,
                        )
                    else:
                        t = threading.Thread(
                            target=_cleanup_one_video,
                            args=(
                                video_out_dir, reference_encodings,
                                tolerance, min_face_size, spatial_iou,
                                video_id, match_count,
                            ),
                            daemon=False,
                        )
                        t.start()
                        _cleanup_threads.append(t)

            delete_video(video_path, reason="post-scan cleanup of downloaded video")

            if video_completed_normally:
                processed.add(url)
            with open(processed_log, "w") as f:
                json.dump(sorted(processed), f, indent=2)

        # Wait for all background cleanups to finish
        for _ct in _cleanup_threads:
            _ct.join(timeout=60)
        _prefetch_pool.shutdown(wait=False)
        run_end = time.time()
        stopped = stop_event.is_set()
        summary = make_summary(run_start, run_end, per_video, total_scanned, total_skip_reasons)
        print_summary(summary)
        if stopped:
            update_state(phase="stopped", running=False, summary=summary, stopped_by_user=True)
            logger.info("BATCH STOPPED BY USER — %d video(s) completed", len(completed_video_times))
            _notify_completion("Person Finder — Stopped",
                               "Batch stopped by user. %d video(s) completed." % len(completed_video_times))
        else:
            update_state(phase="done", running=False, summary=summary)
            logger.info("BATCH COMPLETE — %d video(s) processed", len(completed_video_times))
            _notify_completion("Person Finder — Complete",
                               "All %d video(s) processed successfully." % len(completed_video_times))
        with open(processed_log, "w") as f:
            json.dump(sorted(processed), f, indent=2)
    except Exception as _worker_exc:
        import traceback as _tb
        _tb_str = "".join(_tb.format_exception(type(_worker_exc), _worker_exc, _worker_exc.__traceback__))
        logger.critical("UNHANDLED EXCEPTION in background worker thread:\n%s", _tb_str)
        try:
            with open(error_log, "a") as _elog:
                _elog.write("\n=== %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
                _elog.write(_tb_str)
                _elog.write("\n")
        except Exception:
            pass
        update_state(phase="error", error="Worker thread crashed: %s" % _worker_exc, running=False)

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start", methods=["POST"])
def start():
    try:
        st = get_state()
        if st["running"]:
            return jsonify({"error": "A run is already in progress"}), 409

        links_text = request.form.get("links", "").strip()
        if not links_text:
            return jsonify({"error": "No links provided"}), 400

        urls = [line.strip() for line in links_text.splitlines()
                if line.strip() and not line.strip().startswith("#")]

        interval = float(request.form.get("interval", 0.2))
        tolerance = float(request.form.get("tolerance", 0.4))
        frontal_only = request.form.get("frontal_only", "true").lower() == "true"
        frontal_threshold = float(request.form.get("frontal_threshold", 0.15))
        dedup_threshold = float(request.form.get("dedup_threshold", 0.15))
        min_face_size = int(request.form.get("min_face_size", 60))
        require_body = request.form.get("require_body", "true").lower() == "true"
        body_type = request.form.get("body_type", "half")
        spatial_iou = float(request.form.get("spatial_iou", 0.6))
        workers_raw = request.form.get("workers", "").strip()
        workers = int(workers_raw) if workers_raw and int(workers_raw) > 0 else None
        min_sharpness = float(request.form.get("min_sharpness", 20))
        min_eye_openness = float(request.form.get("min_eye_openness", 0.2))
        min_save_gap = float(request.form.get("min_save_gap", 3.0))
        cookies_browser = request.form.get("cookies_browser", "").strip() or None
        cookies_file = request.form.get("cookies_file", "").strip() or None
        logger.info("/start received — cookies_browser=%s cookies_file=%s", cookies_browser, cookies_file)

        # Save reference images
        ref_dir = os.path.join(BASE_DIR, "reference")
        os.makedirs(ref_dir, exist_ok=True)

        uploaded_files = request.files.getlist("reference_images")
        valid_files = []
        for f in uploaded_files:
            if f and f.filename and f.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                valid_files.append(f)

        if not valid_files:
            return jsonify({"error": "No reference images uploaded (need .jpg or .png)"}), 400

        # Only clear reference dir after confirming we have replacement images
        for f in os.listdir(ref_dir):
            p = os.path.join(ref_dir, f)
            if os.path.isfile(p):
                os.remove(p)

        saved_count = 0
        for f in valid_files:
            safe_name = os.path.basename(f.filename)
            f.save(os.path.join(ref_dir, safe_name))
            saved_count += 1

        links_path = os.path.join(BASE_DIR, "links.txt")
        with open(links_path, "w") as f:
            f.write("\n".join(urls) + "\n")

        t = threading.Thread(
            target=_worker,
            args=(urls, ref_dir, interval, tolerance, frontal_only, frontal_threshold,
                  dedup_threshold, min_face_size, require_body, body_type, spatial_iou,
                  workers, min_sharpness, min_eye_openness, min_save_gap),
            kwargs={"cookies_from_browser": cookies_browser, "cookies_file": cookies_file},
            daemon=True,
        )
        t.start()

        return jsonify({"status": "started", "urls": len(urls), "references": saved_count})
    except Exception as e:
        logger.error("/start failed: %s", e, exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/status")
def status():
    return jsonify(get_state())


@app.route("/summary")
def summary():
    st = get_state()
    return jsonify({"summary": st.get("summary")})


@app.route("/stop", methods=["POST"])
def stop():
    st = get_state()
    if not st["running"]:
        return jsonify({"error": "No run in progress"}), 409
    stop_event.set()
    logger.info("STOP requested via /stop endpoint")
    return jsonify({"status": "stopping"})


@app.route("/spatial-cleanup/<video_id>", methods=["POST"])
def spatial_cleanup_route(video_id):
    st = get_state()
    if st["running"]:
        return jsonify({"error": "A run is in progress"}), 409

    video_dir = os.path.join(BASE_DIR, "output", video_id)
    if not os.path.isdir(video_dir):
        return jsonify({"error": "Video output not found"}), 404

    ref_dir = os.path.join(BASE_DIR, "reference")
    try:
        reference_encodings = load_reference_encodings(ref_dir)
    except Exception as e:
        return jsonify({"error": f"Reference loading failed: {e}"}), 500

    deleted, kept = spatial_cleanup_video(
        video_dir, reference_encodings,
        tolerance=st.get("tolerance", 0.4),
        iou_threshold=st.get("spatial_iou", 0.6),
        min_face_size=st.get("min_face_size", 60),
    )

    remaining = sorted(
        f for f in os.listdir(video_dir)
        if f.endswith(".jpg")
    )
    with state_lock:
        if video_id in app_state["results"]:
            app_state["results"][video_id]["frames"] = remaining

    return jsonify({"deleted": deleted, "remaining": len(remaining)})


@app.route("/spatial-cleanup-preview/<video_id>", methods=["POST"])
def spatial_cleanup_preview_route(video_id):
    st = get_state()
    if st["running"]:
        return jsonify({"error": "A run is in progress"}), 409

    video_dir = os.path.join(BASE_DIR, "output", video_id)
    if not os.path.isdir(video_dir):
        return jsonify({"error": "Video output not found"}), 404

    ref_dir = os.path.join(BASE_DIR, "reference")
    try:
        reference_encodings = load_reference_encodings(ref_dir)
    except Exception as e:
        return jsonify({"error": f"Reference loading failed: {e}"}), 500

    _, kept, would_delete = spatial_cleanup_video(
        video_dir, reference_encodings,
        tolerance=st.get("tolerance", 0.4),
        iou_threshold=st.get("spatial_iou", 0.6),
        min_face_size=st.get("min_face_size", 60),
        dry_run=True,
    )

    return jsonify({"would_delete": would_delete, "would_keep": kept})





@app.route("/cleanup/<video_id>", methods=["POST"])
def cleanup_route(video_id):
    st = get_state()
    if st["running"]:
        return jsonify({"error": "A run is in progress"}), 409

    video_dir = os.path.join(BASE_DIR, "output", video_id)
    if not os.path.isdir(video_dir):
        return jsonify({"error": "Video output not found"}), 404

    ref_dir = os.path.join(BASE_DIR, "reference")
    try:
        reference_encodings = load_reference_encodings(ref_dir)
    except Exception as e:
        return jsonify({"error": f"Reference loading failed: {e}"}), 500

    cluster_threshold = float(request.form.get("cluster_threshold", 0.12))

    cluster_result = cluster_cleanup_frames(
        video_dir, reference_encodings,
        tolerance=st.get("tolerance", 0.4),
        cluster_threshold=cluster_threshold,
        min_face_size=st.get("min_face_size", 60),
    )

    remaining = sorted(f for f in os.listdir(video_dir) if f.endswith(".jpg"))
    with state_lock:
        if video_id in app_state["results"]:
            app_state["results"][video_id]["frames"] = remaining

    return jsonify(cluster_result)


@app.route("/cleanup-preview/<video_id>", methods=["POST"])
def cleanup_preview_route(video_id):
    st = get_state()
    if st["running"]:
        return jsonify({"error": "A run is in progress"}), 409

    video_dir = os.path.join(BASE_DIR, "output", video_id)
    if not os.path.isdir(video_dir):
        return jsonify({"error": "Video output not found"}), 404

    ref_dir = os.path.join(BASE_DIR, "reference")
    try:
        reference_encodings = load_reference_encodings(ref_dir)
    except Exception as e:
        return jsonify({"error": f"Reference loading failed: {e}"}), 500

    cluster_threshold = float(request.form.get("cluster_threshold", 0.12))
    posture_similarity_threshold = float(request.form.get("posture_similarity_threshold", 0.85))
    posture_identity_threshold = float(request.form.get("posture_identity_threshold", 0.40))

    # Review-time quality thresholds (separate from live-scan settings)
    review_qc = {
        "review_min_sharpness": float(request.form.get("review_min_sharpness", 20)),
        "review_min_ear": float(request.form.get("review_min_ear", 0.15)),
        "review_min_face_size": float(request.form.get("review_min_face_size", 60)),
        "quality_high_min": float(request.form.get("quality_high_min", 70)),
        "quality_medium_min": float(request.form.get("quality_medium_min", 40)),
    }

    from face_matcher import REVIEW_QUALITY_CONFIG
    merged_qc = dict(REVIEW_QUALITY_CONFIG)
    merged_qc.update(review_qc)

    result = cluster_cleanup_frames(
        video_dir, reference_encodings,
        tolerance=st.get("tolerance", 0.4),
        cluster_threshold=cluster_threshold,
        min_face_size=int(review_qc["review_min_face_size"]),
        dry_run=True,
        review_quality_config=merged_qc,
        posture_similarity_threshold=posture_similarity_threshold,
        posture_identity_threshold=posture_identity_threshold,
    )
    return jsonify(result)


@app.route("/cleanup-execute/<video_id>", methods=["POST"])
def cleanup_execute_route(video_id):
    st = get_state()
    if st["running"]:
        return jsonify({"error": "A run is in progress"}), 409

    video_dir = os.path.join(BASE_DIR, "output", video_id)
    if not os.path.isdir(video_dir):
        return jsonify({"error": "Video output not found"}), 404

    data = request.get_json(silent=True) or {}
    filenames = data.get("filenames", [])
    if not filenames:
        return jsonify({"error": "No filenames provided"}), 400

    deleted = 0
    not_found = 0
    for fname in filenames:
        safe = os.path.normpath(fname)
        full = os.path.join(video_dir, safe)
        if not (full.startswith(os.path.normpath(video_dir))):
            logging.getLogger("person-finder").warning(
                "SKIPPED (path traversal) %s", full,
            )
            continue
        if not os.path.isfile(full):
            logging.getLogger("person-finder").info(
                "SKIPPED (already gone) %s — reason: was in checked list but not found on disk", full,
            )
            not_found += 1
            continue
        try:
            os.remove(full)
            logging.getLogger("person-finder").info(
                "DELETED %s — reason: cluster cleanup (user-approved)", full,
            )
            deleted += 1
        except OSError as e:
            logging.getLogger("person-finder").warning(
                "FAILED to delete %s: %s", full, e,
            )

    remaining = sorted(f for f in os.listdir(video_dir) if f.endswith(".jpg"))
    with state_lock:
        if video_id in app_state["results"]:
            app_state["results"][video_id]["frames"] = remaining

    return jsonify({"deleted": deleted, "not_found": not_found, "remaining": len(remaining)})


@app.route("/delete-frame/<video_id>/<filename>", methods=["POST"])
def delete_frame_route(video_id, filename):
    video_dir = os.path.join(BASE_DIR, "output", video_id)
    safe = os.path.normpath(filename)
    full = os.path.join(video_dir, safe)
    review_full = os.path.join(video_dir, "review", safe)
    for path in [full, review_full]:
        if path.startswith(os.path.normpath(video_dir)) and os.path.exists(path):
            try:
                logging.getLogger("person-finder").info(
                    "DELETING %s — reason: manual delete from dashboard", path,
                )
                os.remove(path)
                # Update results
                with state_lock:
                    if video_id in app_state["results"]:
                        r = app_state["results"][video_id]
                        if safe in r.get("frames", []):
                            r["frames"] = [f for f in r["frames"] if f != safe]
                        if safe in r.get("review_frames", []):
                            r["review_frames"] = [f for f in r["review_frames"] if f != safe]
                return jsonify({"deleted": True})
            except OSError as e:
                return jsonify({"error": str(e)}), 500
    return jsonify({"error": "Not found"}), 404


@app.route("/output/<path:subpath>")
def serve_output(subpath):
    output_dir = os.path.join(BASE_DIR, "output")
    safe = subpath.replace("\\", "/")
    full = os.path.normpath(os.path.join(output_dir, safe))
    if not full.startswith(os.path.normpath(output_dir)):
        return "Forbidden", 403
    if not os.path.exists(full):
        return "Not found", 404
    return send_from_directory(output_dir, safe)





# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    _logging.getLogger("werkzeug").setLevel(_logging.WARNING)

    # Probe port before starting Flask — gives a clear error if port is
    # already bound (e.g. stale process from a previous run) instead of
    # an opaque crash or empty log.
    try:
        import socket as _socket
        _sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        _sock.settimeout(2)
        if _sock.connect_ex(("127.0.0.1", 5050)) == 0:
            print("!")
            print("! ERROR: Port 5050 is already in use.")
            print("!   Another Person Finder process is probably still running.")
            print("!   Run this in PowerShell to kill it:")
            print("!     Get-Process -Name python* | Where-Object { $_.CommandLine -match 'app.py' } | Stop-Process -Force")
            print("!")
            _sock.close()
            sys.exit(1)
        _sock.close()
    except Exception:
        pass  # best-effort check

    venv_python = os.path.join(os.path.dirname(sys.executable), "python.exe")
    try:
        import psutil as _ps
        _free = _ps.virtual_memory().available / 1048576
        _capped = _safe_worker_count(requested=None)
        print("  System: %.0f MB free RAM, worker cap = %d" % (_free, _capped))
    except Exception:
        pass

    print("=" * 60)
    print("  Person Finder — Web Dashboard")
    print("  Open http://localhost:5050 in your browser")
    print("=" * 60)

    app.run(host="127.0.0.1", port=5050, debug=False)
