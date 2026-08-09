#!/usr/bin/env python3
"""
Person Finder — Scan YouTube videos for a specific person using face recognition.

Usage:
    python main.py --links links.txt --reference-dir reference --interval 1.0 --tolerance 0.4
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2

from downloader import resolve_video, delete_video, expand_playlist, is_playlist_url
from face_matcher import (
    load_reference_encodings,
    process_frame,
    is_duplicate_face,
    spatial_cleanup_video,
    cluster_cleanup_frames,
    draw_boxes,
    init_worker,
    process_frame_worker,
)

if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
logger = logging.getLogger("person-finder")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with open(path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError):
            logger.warning("%s was empty or invalid, using defaults", path)
    return {}


def load_processed(path):
    if not os.path.exists(path):
        return set()
    if os.path.getsize(path) == 0:
        logger.warning("%s was empty, initializing fresh", os.path.basename(path))
        return set()
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, list):
            return set(data)
        if isinstance(data, dict):
            return set(data.keys())
    except (json.JSONDecodeError, ValueError):
        logger.warning("%s had invalid JSON, initializing fresh", os.path.basename(path))
    return set()


def save_processed(path, processed_set):
    with open(path, "w") as f:
        json.dump(sorted(processed_set), f, indent=2)


def read_links(path):
    if not os.path.exists(path):
        logger.error("Links file not found: %s", path)
        return []
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    lines = [line for line in lines if not line.startswith("#")]
    return lines


def expand_urls(urls):
    """Expand any playlist URLs into individual video URLs. Returns flat list."""
    expanded = []
    for url in urls:
        children = expand_playlist(url)
        if children is None:
            expanded.append(url)
        elif children:
            for video_url, title in children:
                expanded.append(video_url)
                logger.info("  Playlist item: %s — %s", video_url, title)
        else:
            logger.warning("Skipping playlist (no entries): %s", url)
    return expanded


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def make_summary(run_start, run_end, per_video, total_scanned, total_skip_reasons):
    """Build the end-of-run summary dict."""
    total_processed = sum(1 for v in per_video if v["status"] == "ok")
    total_skipped = sum(1 for v in per_video if v["status"] != "ok")
    total_matches = sum(v["matches_saved"] for v in per_video)
    skipped_breakdown = {}
    for v in per_video:
        s = v["status"]
        skipped_breakdown[s] = skipped_breakdown.get(s, 0) + 1

    return {
        "videos_processed": total_processed,
        "videos_skipped": skipped_breakdown,
        "total_matches_saved": total_matches,
        "total_frames_scanned": total_scanned,
        "total_skip_reasons": dict(total_skip_reasons),
        "total_time_seconds": round(run_end - run_start, 1),
        "per_video": per_video,
    }


def print_summary(summary):
    """Print summary to console/log."""
    t = summary["total_time_seconds"]
    logger.info("=" * 60)
    logger.info("  END-OF-RUN SUMMARY")
    logger.info("=" * 60)
    logger.info("  Videos processed:      %d", summary["videos_processed"])
    logger.info("  Videos skipped:        %d", sum(summary["videos_skipped"].values()))
    for reason, count in sorted(summary["videos_skipped"].items()):
        logger.info("    - %s: %d", reason, count)
    logger.info("  Total matches saved:   %d", summary["total_matches_saved"])
    logger.info("  Total frames scanned:  %d", summary["total_frames_scanned"])
    logger.info("  Frames skipped by reason:")
    for reason, count in sorted(summary["total_skip_reasons"].items()):
        logger.info("    - %s: %d", reason, count)
    logger.info("  Total time:            %ds (%.1f min)", t, t / 60)
    logger.info("  Per-video breakdown:")
    for v in summary["per_video"]:
        status_str = "OK" if v["status"] == "ok" else v["status"]
        logger.info(
            "    [%s] %s — %d matches, %d scanned, "
            "skip: nomatch=%d side=%d body=%d spatial=%d small=%d dup=%d "
            "blurry=%d eyes=%d gap=%d (%.1fs)",
            status_str, v.get("title") or v["video_id"],
            v["matches_saved"], v["frames_scanned"],
            v["skipped_no_match"], v["skipped_side"],
            v["skipped_body"], v["skipped_spatial"],
            v["skipped_small"], v["skipped_dup"],
            v.get("skipped_blurry", 0), v.get("skipped_eyes", 0), v.get("skipped_gap", 0),
            v["time_seconds"],
        )
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    urls,
    reference_dir,
    output_dir="output",
    download_dir="downloads",
    processed_log="processed_urls.json",
    interval=1.0,
    tolerance=0.4,
    max_height=720,
    frontal_only=True,
    frontal_threshold=0.15,
    dedup_threshold=0.15,
    min_face_size=60,
    require_body=True,
    body_type="half",
    spatial_iou=0.6,
    workers=None,
    min_sharpness=20,
    min_eye_openness=0.2,
    min_save_gap=3.0,
    high_confidence=0.4,
    status_callback=None,
    cookies_from_browser=None,
    cookies_file=None,
):
    error_log = os.path.join(os.path.dirname(output_dir) if output_dir else ".", "error_log.txt")
    reference_encodings = load_reference_encodings(reference_dir)
    processed = load_processed(processed_log)
    new_urls = [u for u in urls if u not in processed]

    logger.info("=" * 60)
    logger.info("HEARTBEAT: Reference summary done. Starting URL processing loop.")
    logger.info("HEARTBEAT: URLs received: %s", urls)
    logger.info("HEARTBEAT: Already processed: %d, new: %d", len(processed), len(new_urls))
    logger.info("=" * 60)

    if not new_urls:
        logger.info("All %d URL(s) already processed — nothing to do.", len(urls))
        return

    logger.info("Expanding playlists for %d URL(s)...", len(new_urls))
    expanded = expand_urls(new_urls)
    new_urls = expanded
    logger.info("After playlist expansion: %d URL(s)", len(new_urls))

    if not new_urls:
        logger.warning("No new URLs to process after playlist expansion.")
        return

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)

    logger.info("HEARTBEAT: Starting main pipeline loop with %d URL(s).", len(new_urls))

    run_start = time.time()
    per_video = []
    total_scanned = 0
    total_skip_reasons = {
        "no_match": 0,
        "side_profile": 0,
        "too_small": 0,
        "duplicate": 0,
        "no_body": 0,
        "no_spatial": 0,
        "blurry": 0,
        "eyes_closed": 0,
        "time_gap": 0,
    }

    for idx, url in enumerate(new_urls, 1):
        video_start = time.time()
        frame_idx = 0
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

        logger.info("=" * 60)
        logger.info("[%d/%d] %s", idx, len(new_urls), url)
        logger.info("=" * 60)

        if status_callback:
            status_callback({
                "current_idx": idx,
                "total": len(new_urls),
                "current_url": url,
                "phase": "resolving",
                "frames_scanned": 0,
                "frames_matched": 0,
                "frames_skipped_side": 0,
                "frames_skipped_small": 0,
                "frames_skipped_dup": 0,
                "frames_skipped_nomatch": 0,
                "frames_skipped_body": 0,
                "frames_skipped_spatial": 0,
            })

        video_path, video_id, title = resolve_video(url, download_dir, max_height, cookies_from_browser=cookies_from_browser, cookies_file=cookies_file)
        if video_path is None:
            logger.warning("Skipping URL — could not obtain video.")
            video_status = "download_failed"
            per_video.append({
                "url": url, "video_id": video_id, "title": title,
                "matches_saved": 0, "frames_scanned": 0,
                "skipped_no_match": 0, "skipped_side": 0,
                "skipped_small": 0, "skipped_dup": 0,
                "skipped_body": 0, "skipped_spatial": 0,
                "time_seconds": round(time.time() - video_start, 1),
                "status": video_status,
            })
            continue

        logger.info("Video: \"%s\"  (id=%s)", title, video_id)

        if status_callback:
            status_callback({
                "current_idx": idx,
                "total": len(new_urls),
                "current_url": url,
                "video_id": video_id,
                "video_title": title,
                "phase": "scanning",
                "frames_scanned": 0,
                "frames_matched": 0,
                "frames_skipped_side": 0,
                "frames_skipped_small": 0,
                "frames_skipped_dup": 0,
                "frames_skipped_nomatch": 0,
                "frames_skipped_body": 0,
                "frames_skipped_spatial": 0,
            })

        video_out_dir = os.path.join(output_dir, video_id)
        os.makedirs(video_out_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video file: %s", video_path)
            delete_video(video_path, reason="video file could not be opened")
            video_status = "other"
            per_video.append({
                "url": url, "video_id": video_id, "title": title,
                "matches_saved": 0, "frames_scanned": 0,
                "skipped_no_match": 0, "skipped_side": 0,
                "skipped_small": 0, "skipped_dup": 0,
                "skipped_body": 0, "skipped_spatial": 0,
                "time_seconds": round(time.time() - video_start, 1),
                "status": video_status,
            })
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_skip = max(1, int(round(fps * interval)))

        logger.info(
            "FPS=%.1f  total_frames=%d  sampling every %d frame(s) (every %.1fs)",
            fps, total_frames, frame_skip, interval,
        )

        if workers is None:
            workers = max(1, os.cpu_count() - 1)
        logger.info("Using %d worker processes for face detection (pool per video)", workers)

        logger.info("Processing frames with %d parallel workers (bounded-queue=%d)...", workers, workers * 2)
        MAX_IN_FLIGHT = max(1, workers * 2)
        pending = []
        results_processed = 0
        files_written = 0
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_worker,
                initargs=(reference_encodings, tolerance, min_face_size,
                          require_body, body_type),
            ) as executor:
                while True:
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

                    if not pending:
                        break

                    # Process OLDEST result (submission order)
                    future, orig_frame, timestamp, fid = pending.pop(0)
                    try:
                        result = future.result(timeout=120)
                    except Exception as e:
                        logger.error("Worker error on frame %d: %s", fid, e)
                        continue

                    results_processed += 1
                    skipped_small += result.get("skipped_small", 0)
                    skipped_nomatch += result.get("skipped_nomatch", 0)
                    skipped_body += result.get("skipped_body", 0)

                    matches = result.get("matches", [])
                    if not matches:
                        continue

                    best = min(matches, key=lambda m: m[1])
                    loc, dist, encoding = best

                    if dist > tolerance:
                        continue

                    # Save-gap check
                    if min_save_gap > 0 and last_save_time is not None and (timestamp - last_save_time) < min_save_gap:
                        skipped_gap += 1
                        continue

                    # Dedup check
                    if dedup_threshold is not None and last_saved_encoding is not None:
                        if is_duplicate_face(encoding, last_saved_encoding, dedup_threshold):
                            skipped_dup += 1
                            continue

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
                        files_written += 1
                        logger.info("  SAVED #%d distance=%.4f t=%.1fs -> %s", match_count, dist, timestamp, out_name)

                        if status_callback:
                            status_callback({
                                "current_idx": idx, "total": len(new_urls),
                                "current_url": url, "video_id": video_id,
                                "video_title": title, "phase": "scanning",
                                "frames_scanned": scanned, "frames_matched": match_count,
                                "frames_skipped_small": skipped_small,
                                "frames_skipped_nomatch": skipped_nomatch,
                                "frames_skipped_gap": skipped_gap,
                                "frames_skipped_dup": skipped_dup,
                            })

        except Exception as e:
            logger.error("Error while processing video: %s", e)
        finally:
            cap.release()

        logger.info("VIDEO DONE: results_processed=%d, files_written=%d (match_count=%d)", results_processed, files_written, match_count)

        video_time = round(time.time() - video_start, 1)
        logger.info(
            "Done — sampled %d, saved %d matches, "
            "small=%d side=%d body=%d spatial=%d dup=%d "
            "nomatch=%d blurry=%d eyes=%d gap=%d — %.1fs",
            scanned, match_count,
            skipped_small, skipped_side, skipped_body,
            skipped_spatial, skipped_dup, skipped_nomatch,
            skipped_blurry, skipped_eyes, skipped_gap, video_time,
        )

        # Accumulate totals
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
            "url": url,
            "video_id": video_id,
            "title": title,
            "matches_saved": match_count,
            "frames_scanned": scanned,
            "skipped_no_match": skipped_nomatch,
            "skipped_side": skipped_side,
            "skipped_small": skipped_small,
            "skipped_dup": skipped_dup,
            "skipped_body": skipped_body,
            "skipped_spatial": skipped_spatial,
            "skipped_blurry": skipped_blurry,
            "skipped_eyes": skipped_eyes,
            "skipped_gap": skipped_gap,
            "time_seconds": video_time,
            "status": video_status,
        })

        if status_callback:
            status_callback({
                "current_idx": idx,
                "total": len(new_urls),
                "current_url": url,
                "video_id": video_id,
                "video_title": title,
                "phase": "cleaning",
                "frames_scanned": scanned,
                "frames_matched": match_count,
                "frames_skipped_side": skipped_side,
                "frames_skipped_small": skipped_small,
                "frames_skipped_body": skipped_body,
                "frames_skipped_spatial": skipped_spatial,
                "frames_skipped_dup": skipped_dup,
                "frames_skipped_nomatch": skipped_nomatch,
                "frames_skipped_blurry": skipped_blurry,
                "frames_skipped_eyes": skipped_eyes,
                "frames_skipped_gap": skipped_gap,
            })

        if spatial_iou > 0:
            cleaned, kept = spatial_cleanup_video(
                video_out_dir, reference_encodings,
                tolerance, spatial_iou, min_face_size,
            )
            if cleaned:
                logger.info("Spatial cleanup removed %d/%d frames", cleaned, cleaned + kept)

        if os.path.isdir(video_out_dir):
            cluster_result = cluster_cleanup_frames(
                video_out_dir, reference_encodings,
                tolerance=tolerance,
                cluster_threshold=0.12,
                min_face_size=min_face_size,
            )
            if cluster_result["deleted"] > 0:
                logger.info(
                    "Cluster cleanup: %d before -> %d removed (%d clusters) -> %d remain",
                    cluster_result["before"], cluster_result["deleted"],
                    cluster_result["clusters_found"], cluster_result["after"],
                )

        delete_video(video_path, reason="post-scan cleanup of downloaded video")

        processed.add(url)
        save_processed(processed_log, processed)
        logger.info("Marked as processed.")

    run_end = time.time()
    summary = make_summary(run_start, run_end, per_video, total_scanned, total_skip_reasons)
    print_summary(summary)

    if status_callback:
        status_callback({
            "phase": "done",
            "summary": summary,
        })

    logger.info("All jobs finished.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Person Finder — find a specific person across YouTube videos."
    )
    p.add_argument("--links", default=None,
                    help="File with one YouTube URL per line (default: links.txt)")
    p.add_argument("--reference-dir", default=None,
                    help="Folder containing reference photos (default: reference/)")
    p.add_argument("--interval", type=float, default=None,
                    help="Seconds between sampled frames (default: 1.0)")
    p.add_argument("--tolerance", type=float, default=None,
                    help="Face match distance threshold (default: 0.4)")
    p.add_argument("--max-height", type=int, default=None,
                    help="Max video height in pixels (default: 720)")
    p.add_argument("--max-videos", type=int, default=None,
                    help="Only process the first N new URLs")
    p.add_argument("--frontal-only", dest="frontal_only",
                    action="store_true", default=None,
                    help="Only save near-frontal faces (default)")
    p.add_argument("--no-frontal-only", dest="frontal_only",
                    action="store_false",
                    help="Save all matched faces, including side profiles")
    p.add_argument("--frontal-threshold", type=float, default=None,
                    help="Eye-spacing ratio for frontal check (default 0.15)")
    p.add_argument("--dedup-threshold", type=float, default=None,
                    help="Face encoding distance for near-duplicate skip (default 0.15, "
                         "0=exact, higher=more permissive, set to 0 to disable)")
    p.add_argument("--min-face-size", type=int, default=None,
                    help="Minimum face bounding-box width in px (default 60)")
    p.add_argument("--require-body", dest="require_body",
                    action="store_true", default=None,
                    help="Require visible body (upper or full) for each match (default)")
    p.add_argument("--no-require-body", dest="require_body",
                    action="store_false",
                    help="Skip body visibility check")
    p.add_argument("--body-type", choices=["half", "full"], default=None,
                    help="Body visibility requirement: 'half' (shoulders) or 'full' (+hips) (default: half)")
    p.add_argument("--spatial-iou", type=float, default=None,
                    help="IoU threshold for spatial dedup (0=disable, default 0.6)")
    p.add_argument("--workers", type=int, default=None,
                    help="Number of parallel worker processes (default: CPU count - 1)")
    p.add_argument("--min-sharpness", type=float, default=None,
                    help="Minimum Laplacian variance for face sharpness (default: 20, 0=disable)")
    p.add_argument("--min-eye-openness", type=float, default=None,
                    help="Minimum Eye Aspect Ratio for eyes-open check (default: 0.20, 0=disable)")
    p.add_argument("--min-save-gap", type=float, default=None,
                    help="Minimum seconds between saved frames (default: 3.0, 0=disable)")
    p.add_argument("--cookies-from-browser", type=str, default=None,
                    help="Browser to extract cookies from (chrome, edge, firefox, etc.)")
    p.add_argument("--cookies", type=str, default=None,
                    help="Path to Netscape-format cookies.txt file")
    p.add_argument("--config", default="config.json",
                    help="JSON config file (default: config.json)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    interval = args.interval if args.interval is not None else cfg.get("interval", 1.0)
    tolerance = args.tolerance if args.tolerance is not None else cfg.get("tolerance", 0.4)
    max_height = args.max_height if args.max_height is not None else cfg.get("max_height", 720)
    max_videos = args.max_videos if args.max_videos is not None else cfg.get("max_videos")
    links_file = args.links if args.links is not None else cfg.get("links_file", "links.txt")
    reference_dir = args.reference_dir if args.reference_dir is not None else cfg.get("reference_dir", "reference")
    frontal_only = args.frontal_only if args.frontal_only is not None else cfg.get("frontal_only", True)
    frontal_threshold = args.frontal_threshold if args.frontal_threshold is not None else cfg.get("frontal_threshold", 0.15)
    dedup_threshold = args.dedup_threshold if args.dedup_threshold is not None else cfg.get("dedup_threshold", 0.15)
    min_face_size = args.min_face_size if args.min_face_size is not None else cfg.get("min_face_size", 60)
    require_body = args.require_body if args.require_body is not None else cfg.get("require_body", True)
    body_type = args.body_type if args.body_type is not None else cfg.get("body_type", "half")
    spatial_iou = args.spatial_iou if args.spatial_iou is not None else cfg.get("spatial_iou", 0.6)
    workers = args.workers if args.workers is not None else cfg.get("workers")
    min_sharpness = args.min_sharpness if args.min_sharpness is not None else cfg.get("min_sharpness", 20)
    min_eye_openness = args.min_eye_openness if args.min_eye_openness is not None else cfg.get("min_eye_openness", 0.2)
    min_save_gap = args.min_save_gap if args.min_save_gap is not None else cfg.get("min_save_gap", 3.0)
    cookies_from_browser = args.cookies_from_browser or cfg.get("cookies_from_browser")
    cookies_file = args.cookies or cfg.get("cookies_file")
    output_dir = cfg.get("output_dir", "output")
    download_dir = cfg.get("download_dir", "downloads")
    processed_log = cfg.get("processed_log", "processed_urls.json")

    try:
        import face_recognition
    except ImportError:
        logger.error("face_recognition is not installed.")
        sys.exit(1)

    if not os.path.isdir(reference_dir):
        logger.error("Reference directory not found: %s", reference_dir)
        sys.exit(1)

    urls = read_links(links_file)
    if not urls:
        logger.warning("No URLs found in %s", links_file)
        return

    processed = load_processed(processed_log)
    new_urls = [u for u in urls if u not in processed]

    if not new_urls:
        logger.info("All %d URL(s) already processed — nothing to do.", len(urls))
        return

    if max_videos is not None and max_videos > 0:
        new_urls = new_urls[:max_videos]
        logger.info("Limited to first %d video(s) via --max-videos", max_videos)

    resolved_workers = workers if workers is not None else max(1, os.cpu_count() - 1)
    cookies_msg = cookies_file or cookies_from_browser or "none"
    logger.info("Cookies: %s", cookies_msg)
    logger.info(
        "New: %d / %d URL(s)  |  interval=%ss  tolerance=%.2f  "
        "max_height=%dp  frontal=%s  fthreshold=%.2f  "
        "dedup=%.2f  min_face=%dpx  body=%s/%s  spatial=%.2f  workers=%d  "
        "sharpness=%.0f  eye_openness=%.2f  save_gap=%.1fs",
        len(new_urls), len(urls), interval, tolerance,
        max_height, frontal_only, frontal_threshold,
        dedup_threshold, min_face_size,
        "on" if require_body else "off", body_type,
        spatial_iou, resolved_workers,
        min_sharpness, min_eye_openness, min_save_gap,
    )

    run_pipeline(
        urls=new_urls,
        reference_dir=reference_dir,
        output_dir=output_dir,
        download_dir=download_dir,
        processed_log=processed_log,
        interval=interval,
        tolerance=tolerance,
        max_height=max_height,
        frontal_only=frontal_only,
        frontal_threshold=frontal_threshold,
        dedup_threshold=dedup_threshold,
        min_face_size=min_face_size,
        require_body=require_body,
        body_type=body_type,
        spatial_iou=spatial_iou,
        workers=workers,
        min_sharpness=min_sharpness,
        min_eye_openness=min_eye_openness,
        min_save_gap=min_save_gap,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
    )


if __name__ == "__main__":
    main()
