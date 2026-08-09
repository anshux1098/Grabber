import os
import threading
import cv2
import numpy as np
import logging

# Disable MediaPipe/TFLite telemetry and GPU before any import — the Clearcut
# retry loop in the C++ layer can stall worker processes indefinitely.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")

# face_recognition is imported lazily per-function to avoid a C-level
# deadlock on Windows when multiple worker processes simultaneously
# load the dlib C extension.
HAS_FACE_RECOGNITION = False

logger = logging.getLogger(__name__)

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

# Feature flags — set True to re-enable individual quality filters
ENABLE_FRONTAL_CHECK = False
ENABLE_BODY_CHECK = False
ENABLE_SHARPNESS_CHECK = False
ENABLE_EYE_CHECK = False
ENABLE_SPATIAL_CHECK = False
ENABLE_DEDUP_CHECK = False
ENABLE_TIME_GAP_CHECK = False

# Lazy-initialised MediaPipe Pose detector (Tasks API)
_pose = None
_pose_logged = False
_mp = None              # set by _get_pose on first successful import
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

def _get_pose(timeout=30):
    """Lazy-init PoseLandmarker with CPU delegate and thread-based timeout.

    The MediaPipe *import* is deferred to prevent the TFLite C++
    initialisation deadlock that occurs when multiple worker processes
    import the module simultaneously (a known C-level mutex bug).
    """
    global _pose, _pose_logged, _mp

    # —— lazy import: worker processes that never call this won't trigger TFLite —
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        _mp = mp
    except ImportError:
        if not _pose_logged:
            logger.warning("mediapipe not installed — body detection disabled")
            _pose_logged = True
        return None

    if _pose is not None:
        return _pose

    import os as _os
    import urllib.request as _urllib

    model_dir = _os.path.join(_os.path.dirname(__file__), "models")
    model_path = _os.path.join(model_dir, "pose_landmarker_lite.task")

    if not _os.path.exists(model_path):
        try:
            _os.makedirs(model_dir, exist_ok=True)
            logger.info("Downloading pose_landmarker model (~5.8 MB) ...")
            _urllib.urlretrieve(_MODEL_URL, model_path)
            logger.info("Model downloaded.")
        except Exception as e:
            logger.warning("Could not download pose model (%s) — body detection disabled", e)
            _pose_logged = True
            return None

    logger.info("Initialising PoseLandmarker (CPU, timeout=%ds) ...", timeout)
    _done = threading.Event()
    _result = [None]
    _error = [None]

    def _init():
        try:
            opts = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=model_path,
                    delegate=python.BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.IMAGE,
            )
            _result[0] = vision.PoseLandmarker.create_from_options(opts)
        except Exception as e:
            _error[0] = e
        finally:
            _done.set()

    t = threading.Thread(target=_init, daemon=True)
    t.start()
    if not _done.wait(timeout=timeout):
        logger.error(
            "PoseLandmarker creation timed out after %ds — "
            "body detection disabled.  This is usually caused by a "
            "TFLite C++ retry loop (Clearcut telemetry or GPU init).",
            timeout,
        )
        _pose_logged = True
        return None
    if _error[0] is not None:
        logger.warning(
            "Failed to initialise pose detector (%s) — body detection disabled",
            _error[0],
        )
        _pose_logged = True
        return None

    _pose = _result[0]
    logger.info("PoseLandmarker initialised OK")
    return _pose


def detect_bodies(rgb_frame):
    """Run MediaPipe Pose on the frame. Returns pose_landmarks list or None if unavailable."""
    pose = _get_pose()
    if pose is None:
        return None
    _posture_hb_counter = getattr(detect_bodies, "_hb", 0) + 1
    detect_bodies._hb = _posture_hb_counter
    if _posture_hb_counter % 25 == 0:
        logger.info("POSTURE HB: detect_bodies() call #%d", _posture_hb_counter)
    if _mp is None:
        return None
    mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb_frame)
    result = pose.detect(mp_image)
    if result.pose_landmarks:
        return result.pose_landmarks
    return []


def has_body(pose_result, face_location, require_full_body=False, img_shape=None):
    """
    Check if a visible body (half or full) is present near the given face.
    Returns True if pose detection is unavailable (skip check).
    """
    if pose_result is None:
        return True  # mediapipe not available, skip
    if not pose_result:
        return False  # no poses detected in the frame

    top, right, bottom, left = face_location
    face_center_x = (left + right) * 0.5
    face_center_y = (top + bottom) * 0.5
    face_height = bottom - top
    h = img_shape[0] if img_shape else 1
    w = img_shape[1] if img_shape else 1

    for landmarks in pose_result:
        nose_x, nose_y = landmarks[0].x * w, landmarks[0].y * h

        # Must be within 2.5× face height of the face centre
        if np.hypot(nose_x - face_center_x, nose_y - face_center_y) > face_height * 2.5:
            continue

        ls, rs = landmarks[11], landmarks[12]
        if ls.visibility < 0.5 or rs.visibility < 0.5:
            continue

        if require_full_body:
            lh, rh = landmarks[23], landmarks[24]
            if lh.visibility < 0.5 or rh.visibility < 0.5:
                continue

        return True
    return False


# ---------------------------------------------------------------------------
# Posture landmark extraction for cleanup-time clustering
# ---------------------------------------------------------------------------

# MediaPipe Pose landmark indices used for posture comparison:
#   0=nose, 7/8=ears, 11/12=shoulders, 13/14=elbows, 15/16=wrists, 23/24=hips
_POSTURE_LANDMARK_INDICES = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
_POSTURE_LANDMARK_NAMES = {
    0: "nose", 7: "ear_l", 8: "ear_r", 11: "shldr_l", 12: "shldr_r",
    13: "elbow_l", 14: "elbow_r", 15: "wrist_l", 16: "wrist_r",
    23: "hip_l", 24: "hip_r",
}
_MIN_POSTURE_VISIBILITY = 0.5


def extract_posture_landmarks(rgb_frame):
    """Return (points_33x2, visibility_33) arrays or None if no pose detected.

    points[i] = (x, y) normalized to [0,1] by image dimensions.
    visibility[i] = [0,1] confidence.
    Used by compute_posture_similarity() at cleanup time.
    """
    _hb = getattr(extract_posture_landmarks, "_hb", 0) + 1
    extract_posture_landmarks._hb = _hb
    if _hb % 25 == 0:
        logger.info("POSTURE HB: extract_posture_landmarks() call #%d", _hb)
    pose = _get_pose()
    if pose is None:
        return None
    if _mp is None:
        return None
    mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb_frame)
    result = pose.detect(mp_image)
    if not result.pose_landmarks:
        return None

    lm = result.pose_landmarks[0]
    points = np.array([[lm[i].x, lm[i].y] for i in range(33)], dtype=np.float32)
    vis = np.array([lm[i].visibility for i in range(33)], dtype=np.float32)
    return points, vis


def compute_posture_similarity(data_a, data_b):
    """Compute posture similarity [0,1] between two (points, vis) tuples.

    Uses only the landmarks in _POSTURE_LANDMARK_INDICES that are visible
    in BOTH frames.  Normalizes by shoulder midpoint (translation) and
    shoulder distance (scale) before comparing.
    Returns 0.0 when there are fewer than 3 mutually-visible landmarks.
    """
    pts_a, vis_a = data_a
    pts_b, vis_b = data_b

    visible = [
        i for i in _POSTURE_LANDMARK_INDICES
        if vis_a[i] >= _MIN_POSTURE_VISIBILITY and vis_b[i] >= _MIN_POSTURE_VISIBILITY
    ]
    if len(visible) < 3:
        return 0.0

    p_a = pts_a[visible]  # (N, 2)
    p_b = pts_b[visible]

    # Normalise frame A — centre at shoulder midpoint, scale by shoulder distance
    if 11 in visible and 12 in visible:
        centre_a = (pts_a[11] + pts_a[12]) * 0.5
        scale_a = float(np.linalg.norm(pts_a[11] - pts_a[12]))
        centre_b = (pts_b[11] + pts_b[12]) * 0.5
        scale_b = float(np.linalg.norm(pts_b[11] - pts_b[12]))
    elif 0 in visible:
        centre_a = pts_a[0]
        scale_a = 1.0
        centre_b = pts_b[0]
        scale_b = 1.0
    else:
        centre_a = np.mean(p_a, axis=0)
        scale_a = 1.0
        centre_b = np.mean(p_b, axis=0)
        scale_b = 1.0

    if scale_a < 0.01:
        scale_a = 0.01
    if scale_b < 0.01:
        scale_b = 0.01

    p_a_norm = (p_a - centre_a) / scale_a
    p_b_norm = (p_b - centre_b) / scale_b

    diff = p_a_norm - p_b_norm
    rms = float(np.sqrt(np.mean(diff ** 2)))
    return 1.0 / (1.0 + rms)


def posture_coords_string(data):
    """Return human-readable string of visible landmark coordinates,
    e.g. 'nose(0.46,0.41) shldr_l(0.60,0.78) shldr_r(0.25,0.68)'.
    Returns empty string if data is None."""
    if data is None:
        return ""
    pts, vis = data
    parts = []
    for i in _POSTURE_LANDMARK_INDICES:
        if vis[i] >= _MIN_POSTURE_VISIBILITY:
            name = _POSTURE_LANDMARK_NAMES.get(i, f"lm{i}")
            parts.append("%s(%.3f,%.3f)" % (name, pts[i, 0], pts[i, 1]))
    return " ".join(parts)


def load_reference_encodings(dir_path):
    try:
        import face_recognition
    except ImportError:
        raise RuntimeError("face_recognition module is required.")
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"Reference directory not found: {dir_path}")

    image_files = sorted(
        f for f in os.listdir(dir_path)
        if f.lower().endswith(IMAGE_EXTS)
    )
    if not image_files:
        raise FileNotFoundError(
            f"No images found in {dir_path}. "
            f"Supported formats: {', '.join(IMAGE_EXTS)}"
        )

    logger.info("Scanning %d reference image(s) in %s", len(image_files), dir_path)

    encodings = []
    skipped_files = 0
    for fname in image_files:
        path = os.path.join(dir_path, fname)
        image = face_recognition.load_image_file(path)
        faces = face_recognition.face_encodings(image)
        if not faces:
            logger.warning("  No face detected in %s — skipping", fname)
            skipped_files += 1
            continue
        for face in faces:
            encodings.append((face, fname))
        logger.info("  Loaded %d face(s) from %s", len(faces), fname)

    if not encodings:
        raise ValueError(
            f"No faces found in any image inside {dir_path}. "
            "Use frontal, well-lit photos with clearly visible faces."
        )

    total_images = len(image_files)
    success = total_images - skipped_files
    if skipped_files:
        logger.info(
            "Reference summary: %d image(s) loaded, %d skipped (no face), "
            "%d face(s) encoded from %d image(s)",
            total_images, skipped_files, len(encodings), success,
        )
    else:
        logger.info(
            "Reference summary: %d image(s) loaded, %d face(s) encoded",
            total_images, len(encodings),
        )
    return encodings


def process_frame(frame, reference_encodings, tolerance=0.4, min_face_size=60,
                  require_body=False, body_type="half"):
    """
    Detect faces in a BGR frame, filter by size, compare against references.
    When require_body is True, each matched face is also checked for a
    visible body (half = shoulders, full = hips) via MediaPipe Pose.
    Returns dict:
      matches: list of ((top, right, bottom, left), distance, encoding)
      skipped_small: int
      skipped_nomatch: int
      skipped_body: int
    """
    try:
        import face_recognition
    except ImportError:
        raise RuntimeError("face_recognition module is required")

    frame = np.ascontiguousarray(frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations_list = face_recognition.face_locations(rgb)
    if not face_locations_list:
        return {"matches": [], "skipped_small": 0, "skipped_nomatch": 0, "skipped_body": 0}

    face_encodings = face_recognition.face_encodings(rgb, face_locations_list)

    # Extract flat list of all reference encodings (without filenames) for bulk comparison
    known_list = [ref for ref, _ in reference_encodings]

    matches = []
    skipped_small = 0
    skipped_nomatch = 0
    skipped_body = 0

    for i, encoding in enumerate(face_encodings):
        top, right, bottom, left = face_locations_list[i]

        # Minimum face size filter
        face_width = right - left
        face_height = bottom - top
        if face_width < min_face_size or face_height < min_face_size:
            skipped_small += 1
            continue

        # Compare against ALL reference encodings in one call
        distances = face_recognition.face_distance(known_list, encoding)
        best_distance = float(np.min(distances))
        best_ref_idx = int(np.argmin(distances))
        log_level = logger.info if best_distance <= tolerance else logger.debug
        log_level(
            "  face(%d,%d)-(%d,%d) dist=%.4f (tol=%.2f) %s  "
            "closest_ref=%s",
            left, top, right, bottom,
            best_distance, tolerance,
            "MATCH" if best_distance <= tolerance else "REJECT",
            reference_encodings[best_ref_idx][1] if best_ref_idx < len(reference_encodings) else "?",
        )
        if best_distance <= tolerance:
            matches.append((face_locations_list[i], best_distance, encoding))
        else:
            skipped_nomatch += 1

    # Optional body filtering — lightweight spatial heuristic (no ML model)
    # PoseLandmarker is NOT used here; it would add ~50-100MB per worker.
    # Only loaded during post-processing review (cluster_cleanup_frames).
    if require_body and matches:
        img_h, img_w = rgb.shape[:2]
        filtered = []
        for loc, dist, enc in matches:
            top, right, bottom, left = loc
            face_cy = (top + bottom) * 0.5 / img_h  # normalized face centre Y
            face_height = (bottom - top) / img_h
            # half-body: face centre must be in upper 70% of frame (room for shoulders)
            # full-body: face centre must be in upper 40% of frame (room for hips)
            threshold = 0.40 if body_type == "full" else 0.70
            if face_cy <= threshold:
                filtered.append((loc, dist, enc))
            else:
                skipped_body += 1
                logger.info(
                    "  face(%d,%d)-(%d,%d) SKIPPED — spatial heuristic: "
                    "face_cy=%.2f > %s threshold %.2f",
                    left, top, right, bottom,
                    face_cy, body_type, threshold,
                )
        matches = filtered

    return {
        "matches": matches,
        "skipped_small": skipped_small,
        "skipped_nomatch": skipped_nomatch,
        "skipped_body": skipped_body,
    }


# ---------------------------------------------------------------------------
# Quality filters
# ---------------------------------------------------------------------------

def compute_sharpness(frame_bgr, face_location):
    """Laplacian variance on face crop. Higher = sharper."""
    top, right, bottom, left = face_location
    face_crop = frame_bgr[top:bottom, left:right]
    if face_crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(face_crop, cv2.CV_64F).var())


def compute_ear(rgb_frame, face_location):
    """Eye Aspect Ratio from face landmarks. Higher = more open eyes."""
    import face_recognition
    try:
        landmarks_list = face_recognition.face_landmarks(rgb_frame, [face_location])
    except Exception:
        return 0.0
    if not landmarks_list:
        return 0.0
    lm = landmarks_list[0]
    left_eye = np.array(lm.get('left_eye', []))
    right_eye = np.array(lm.get('right_eye', []))
    if len(left_eye) < 6 or len(right_eye) < 6:
        return 0.0
    def ear(eye):
        a = float(np.linalg.norm(eye[1] - eye[5]))
        b = float(np.linalg.norm(eye[2] - eye[4]))
        c = float(np.linalg.norm(eye[0] - eye[3]))
        return (a + b) / (2.0 * c) if c > 0 else 0.0
    return float((ear(left_eye) + ear(right_eye)) / 2.0)


def compute_quality_score(sharpness, ear, face_size, distance, weights=None):
    """Weighted quality score for clustering tiebreaker. Higher = better."""
    if weights is None:
        weights = {'sharpness': 1.0, 'ear': 1.0, 'face_size': 1.0, 'confidence': 2.0}
    total = 0.0
    total += weights.get('sharpness', 1.0) * sharpness
    total += weights.get('ear', 1.0) * ear
    total += weights.get('face_size', 1.0) * face_size
    total += weights.get('confidence', 2.0) * (1.0 - distance)
    return total


def is_frontal_face(rgb_frame, face_location, threshold=0.15):
    import face_recognition
    try:
        landmarks_list = face_recognition.face_landmarks(rgb_frame, [face_location])
    except Exception:
        return False
    if not landmarks_list:
        return False
    lm = landmarks_list[0]
    if 'left_eye' not in lm or 'right_eye' not in lm:
        return False
    left_eye = lm['left_eye']
    right_eye = lm['right_eye']
    if len(left_eye) < 4 or len(right_eye) < 4:
        return False
    top, right, bottom, left = face_location
    face_width = right - left
    if face_width == 0:
        return False
    left_center = np.mean(left_eye, axis=0)
    right_center = np.mean(right_eye, axis=0)
    eye_dist = np.linalg.norm(left_center - right_center)
    ratio = eye_dist / face_width
    return bool(ratio > threshold)


def is_duplicate_face(encoding, last_encoding, threshold=0.15):
    """Return True if encoding is a near-duplicate of last_encoding."""
    import face_recognition
    if last_encoding is None:
        return False
    distance = float(face_recognition.face_distance([last_encoding], encoding)[0])
    return bool(distance < threshold)


def bbox_iou(a, b):
    """Intersection over Union of two bounding boxes (top, right, bottom, left)."""
    a_top, a_right, a_bottom, a_left = a
    b_top, b_right, b_bottom, b_left = b
    i_top = max(a_top, b_top)
    i_left = max(a_left, b_left)
    i_bottom = min(a_bottom, b_bottom)
    i_right = min(a_right, b_right)
    if i_right <= i_left or i_bottom <= i_top:
        return 0.0
    inter = (i_right - i_left) * (i_bottom - i_top)
    a_area = (a_right - a_left) * (a_bottom - a_top)
    b_area = (b_right - b_left) * (b_bottom - b_top)
    union = a_area + b_area - inter
    return inter / union if union else 0.0


def spatial_cleanup_video(video_dir, reference_encodings, tolerance=0.4,
                          iou_threshold=0.6, min_face_size=60, dry_run=False,
                          review_dir=None):
    """Post-process a video output directory.
    For each saved frame, re-detect the target face and group by location.
    Within each spatial group (IoU >= iou_threshold), keep only the
    best-matching frame and delete the rest.
    When dry_run=True, no files are deleted — returns preview data
    with proposed deletion count.
    When review_dir is set, "deleted" files are moved to review_dir/
    instead of being permanently deleted.
    Returns (deleted, kept) counts, or (0, len(kept_paths), would_delete) on dry_run.
    """
    import glob
    image_paths = sorted(glob.glob(os.path.join(video_dir, "frame_*.jpg")))
    if not image_paths:
        return 0, 0

    import json as _json
    face_data = []
    detected_paths = set()
    for path in image_paths:
        # Use sidecar JSON cache if available (saves ~1.5s per frame)
        meta_path = path.replace('.jpg', '.json')
        if os.path.exists(meta_path):
            with open(meta_path) as _mf:
                meta = _json.load(_mf)
            loc = tuple(meta["bbox"])
            dist = meta["distance"]
            face_data.append((path, loc, dist))
            detected_paths.add(path)
        else:
            img = cv2.imread(path)
            if img is None:
                continue
            result = process_frame(img, reference_encodings, tolerance, min_face_size)
            matches = result["matches"]
            if matches:
                loc, dist, _ = min(matches, key=lambda m: m[1])
                face_data.append((path, loc, dist))
                detected_paths.add(path)

    if not face_data:
        return 0, 0

    face_data.sort(key=lambda x: x[2])

    kept_paths = set()
    kept_locs = []
    for path, loc, dist in face_data:
        if any(bbox_iou(loc, kl) >= iou_threshold for kl in kept_locs):
            continue
        kept_paths.add(path)
        kept_locs.append(loc)

    would_delete = 0
    deleted = 0
    _spatial_review_meta = []
    for path in detected_paths:
        if path not in kept_paths:
            would_delete += 1
            if not dry_run:
                try:
                    logger.info("DELETING %s — reason: spatial dedup (overlaps with kept frame)", path)
                    _del_json = path.replace('.jpg', '.json')
                    if review_dir:
                        os.makedirs(review_dir, exist_ok=True)
                        os.rename(path, os.path.join(review_dir, os.path.basename(path)))
                        if os.path.exists(_del_json):
                            os.rename(_del_json, os.path.join(review_dir, os.path.basename(_del_json)))
                        _spatial_review_meta.append((os.path.basename(path), {
                            "reason": "spatial dedup (overlaps with kept frame)",
                            "source": "spatial",
                        }))
                    else:
                        os.remove(path)
                        if os.path.exists(_del_json):
                            os.remove(_del_json)
                    deleted += 1
                except OSError:
                    pass

    # Write review_meta.json if review_dir was used
    if review_dir and _spatial_review_meta:
        import json as _json_write
        _meta_path = os.path.join(review_dir, "review_meta.json")
        _existing = {}
        if os.path.exists(_meta_path):
            try:
                with open(_meta_path) as _mf:
                    _existing = _json_write.load(_mf)
            except Exception:
                pass
        for fn, md in _spatial_review_meta:
            _existing[fn] = md
        try:
            with open(_meta_path, "w") as _mf:
                _json_write.dump(_existing, _mf, indent=2)
        except OSError:
            pass

    if dry_run:
        return 0, len(kept_paths), would_delete
    return deleted, len(kept_paths)


# ---------------------------------------------------------------------------
# Review-time quality scoring (applied during cleanup, not live scanning)
# ---------------------------------------------------------------------------

REVIEW_QUALITY_CONFIG = {
    "review_min_sharpness": 20,    # Laplacian variance below this → "blurry"
    "review_min_ear": 0.15,        # EAR below this → "eyes closed"
    "review_min_face_size": 60,    # Face px below this → "face too small"
    "quality_high_min": 70,        # Score >= this → "HIGH QUALITY"
    "quality_medium_min": 40,      # Score >= this → "MEDIUM", below → "LOW QUALITY / FLAGGED"
}


def compute_review_quality_score(sharpness, ear, face_size, distance, config=None):
    """Return (score_0_100, tier_label, reasons_list) for review-time decisions.
    Score is 0-100 weighted combination of sharpness (40%), eye-openness (25%),
    face size (20%), and match confidence (15%).
    """
    if config is None:
        config = REVIEW_QUALITY_CONFIG

    min_s = config["review_min_sharpness"]
    min_e = config["review_min_ear"]
    min_f = config["review_min_face_size"]

    # Normalize each component to 0-1 based on thresholds (capped at 1.0)
    sharp_pct = min(1.0, sharpness / min_s) if min_s > 0 else 1.0
    ear_pct = min(1.0, ear / min_e) if min_e > 0 else 1.0
    size_pct = min(1.0, face_size / min_f) if min_f > 0 else 1.0
    conf_pct = max(0.0, min(1.0, 1.0 - distance))

    score = int(round(sharp_pct * 40 + ear_pct * 25 + size_pct * 20 + conf_pct * 15))

    reasons = []
    if sharpness < min_s:
        reasons.append("blurry")
    if ear < min_e:
        reasons.append("eyes closed")
    if face_size < min_f:
        reasons.append("face too small")

    high_min = config["quality_high_min"]
    med_min = config["quality_medium_min"]
    if score >= high_min:
        tier = "HIGH QUALITY"
    elif score >= med_min:
        tier = "MEDIUM"
    else:
        tier = "LOW QUALITY / FLAGGED"

    return score, tier, reasons


# ---------------------------------------------------------------------------
# Post-scan clustering / dedup
# ---------------------------------------------------------------------------

def cluster_cleanup_frames(video_dir, ref_encodings=None, tolerance=0.4,
                           cluster_threshold=0.12, min_face_size=60,
                           quality_weights=None, dry_run=False,
                           review_quality_config=None,
                           posture_similarity_threshold=0.85,
                           posture_identity_threshold=0.40,
                           review_dir=None):
    """
    Cluster saved frames by posture landmark similarity first, then a
    loose face-identity sanity check.

    Clustering rules per pair (in order):
      1. Posture landmarks available for BOTH frames AND
         posture_similarity >= posture_similarity_threshold AND
         face_distance < posture_identity_threshold (0.40)
         → grouped as "same posture, different expression".
      2. face_distance < cluster_threshold (0.12)
         → grouped as near-identical face (fallback for no-body shots).
      3. Otherwise → not grouped.

    Rule 1 is the primary path — frames with the same body pose
    (similar landmark coordinates) are clustered even if their facial
    expression differs.  Rule 2 is a fallback for close-up shots where
    no body is visible.

    Keeps only the highest-quality frame per resulting cluster.
    Operates only on frames directly in video_dir (high-confidence folder),
    NOT review/ subfolder.

    When dry_run=True, no files are deleted — returns preview data with
    per-member info (which frame is the suggested keeper, which would be
    deleted).

    Also assigns a review quality score (0-100), tier, and deletion reasons
    to every frame based on sharpness, eye-openness, face size, and match
    confidence.

    Returns dict with: {deleted, kept, clusters_found, before, after,
    cluster_details, quality_summary}
    In dry_run mode, each cluster_detail member dict includes
    "would_delete", "is_keeper", "quality_score", "quality_tier",
    and "deletion_reasons" (list of strings).

    When review_dir is set, "deleted" files are moved to review_dir/
    instead of being permanently deleted. A review_meta.json is written
    with per-file metadata (deletion reason, quality score, etc.).
    """
    import glob
    import face_recognition
    image_paths = sorted(glob.glob(os.path.join(video_dir, "frame_*.jpg")))
    if not image_paths:
        return {"deleted": 0, "kept": 0, "clusters_found": 0, "before": 0,
                "after": 0, "cluster_details": [], "quality_summary": {"high": 0, "medium": 0, "low": 0, "total": 0}}

    qc = review_quality_config if review_quality_config is not None else REVIEW_QUALITY_CONFIG

    # Re-detect faces and collect encodings + quality + posture data
    # Each entry: (path, encoding, quality, score_0_100, tier, reasons_list,
    #              distance, posture_landmarks_or_None)
    import json as _json
    frame_data = []
    quality_totals = {"high": 0, "medium": 0, "low": 0}
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Use sidecar JSON cache if available (saves ~0.8s per frame)
        meta_path = path.replace('.jpg', '.json')
        if os.path.exists(meta_path):
            with open(meta_path) as _mf:
                meta = _json.load(_mf)
            loc = tuple(meta["bbox"])
            encoding = np.array(meta["encoding"], dtype=np.float64)
            distance = meta["distance"]
        else:
            locations = face_recognition.face_locations(rgb)
            if not locations:
                continue
            encodings = face_recognition.face_encodings(rgb, locations)
            if not encodings:
                continue
            encoding = encodings[0]
            loc = locations[0]
            distance = 0.0
            if ref_encodings is not None:
                known_list = [ref for ref, _ in ref_encodings]
                dists = face_recognition.face_distance(known_list, encoding)
                distance = float(np.min(dists))

        face_width = loc[1] - loc[3]
        face_height = loc[2] - loc[0]
        face_size = max(face_width, face_height)

        sharpness = compute_sharpness(img, loc)
        ear = compute_ear(rgb, loc)
        quality = compute_quality_score(sharpness, ear, face_size, distance, quality_weights)
        rev_score, rev_tier, rev_reasons = compute_review_quality_score(
            sharpness, ear, face_size, distance, qc,
        )
        tier_key = rev_tier.split()[0]
        quality_totals[tier_key] = quality_totals.get(tier_key, 0) + 1
        _cleanup_hb = getattr(cluster_cleanup_frames, "_hb", 0) + 1
        cluster_cleanup_frames._hb = _cleanup_hb
        if _cleanup_hb % 50 == 0:
            logger.info(
                "CLUSTER HB: scanning frame %d/%d (%s)",
                _cleanup_hb, len(image_paths), os.path.basename(path),
            )
        posture_data = extract_posture_landmarks(rgb)
        frame_data.append((path, encoding, quality, rev_score, rev_tier, rev_reasons, distance, posture_data))

    _review_meta = []  # (filename, dict) for review_meta.json
    before = len(frame_data)
    if before == 0:
        return {"deleted": 0, "kept": 0, "clusters_found": 0, "before": before,
                "after": 0, "cluster_details": [], "quality_summary": quality_totals}

    # Cluster: posture-primary, face-identity as loose sanity check
    #   Tier 1 — posture available for BOTH + posture_sim >= threshold +
    #             face_distance < posture_identity_threshold: group as same pose
    #   Tier 2 — face_distance < cluster_threshold: group as near-identical face
    #             (fallback for close-ups with no body visible)
    #   Tier 3 — otherwise: don't group
    assignments = [-1] * before
    cluster_id = 0
    cluster_details = []

    _pair_hb = 0
    for i in range(before):
        if assignments[i] != -1:
            continue
        assignments[i] = cluster_id
        cluster_members = [frame_data[i]]
        posture_a = frame_data[i][7]
        for j in range(i + 1, before):
            if assignments[j] != -1:
                continue
            _pair_hb += 1
            if _pair_hb % 500 == 0:
                logger.info("CLUSTER HB: comparing pair %d/%d", _pair_hb, before * before)
            d = float(face_recognition.face_distance([frame_data[i][1]], frame_data[j][1])[0])
            posture_b = frame_data[j][7]
            # Tier 1: posture-driven clustering
            if posture_a is not None and posture_b is not None:
                sim = compute_posture_similarity(posture_a, posture_b)
                if sim >= posture_similarity_threshold and d < posture_identity_threshold:
                    assignments[j] = cluster_id
                    cluster_members.append(frame_data[j])
                    continue
            # Tier 2: face-only fallback (for frames where body isn't visible)
            if d < cluster_threshold:
                assignments[j] = cluster_id
                cluster_members.append(frame_data[j])
        cluster_details.append(cluster_members)
        cluster_id += 1

    # For each cluster, keep highest quality frame
    deleted = 0
    kept = 0
    for cid, members in enumerate(cluster_details):
        if len(members) <= 1:
            kept += 1
            path, _, cluster_qual, rev_score, rev_tier, rev_reasons, dist, posture_data = members[0]
            del_reasons = []
            if rev_tier.startswith("LOW"):
                if rev_reasons:
                    del_reasons.append("low quality (score %d/100: %s)" % (rev_score, ", ".join(rev_reasons)))
                else:
                    del_reasons.append("low quality (score %d/100)" % rev_score)
            member_list = [{
                "filename": os.path.basename(path),
                "quality": round(cluster_qual, 2),
                "quality_score": rev_score,
                "quality_tier": rev_tier,
                "distance": round(dist, 4),
                "deletion_reasons": del_reasons,
                "is_keeper": True,
                "would_delete": bool(del_reasons),
                "posture_coords": posture_coords_string(posture_data),
            }]
            cluster_details[cid] = {
                "cluster": cid,
                "total": 1,
                "removed": 0,
                "kept_path": os.path.basename(path),
                "best_quality": round(cluster_qual, 2),
                "members": member_list,
            }
            if not dry_run and del_reasons:
                reason_str = "; ".join(del_reasons)
                try:
                    logger.info("DELETING %s — reason: %s", path, reason_str)
                    _del_json = path.replace('.jpg', '.json')
                    if review_dir:
                        os.makedirs(review_dir, exist_ok=True)
                        os.rename(path, os.path.join(review_dir, os.path.basename(path)))
                        if os.path.exists(_del_json):
                            os.rename(_del_json, os.path.join(review_dir, os.path.basename(_del_json)))
                        _review_meta.append((os.path.basename(path), {
                            "reason": reason_str, "quality_score": rev_score,
                            "quality_tier": rev_tier, "distance": round(dist, 4),
                            "source": "cluster",
                        }))
                    else:
                        os.remove(path)
                        if os.path.exists(_del_json):
                            os.remove(_del_json)
                    deleted += 1
                except OSError:
                    pass
            continue

        members.sort(key=lambda m: m[2], reverse=True)
        best_path = members[0][0]
        best_quality = members[0][2]
        member_list = []
        for idx, (path, _, cluster_qual, rev_score, rev_tier, rev_reasons, dist, posture_data) in enumerate(members):
            is_keeper = (idx == 0)
            deletion_reasons = []
            if not is_keeper:
                deletion_reasons.append("same posture, different expression (cluster %d)" % cid)
            if rev_tier.startswith("LOW"):
                if rev_reasons:
                    deletion_reasons.append("low quality (score %d/100: %s)" % (rev_score, ", ".join(rev_reasons)))
                else:
                    deletion_reasons.append("low quality (score %d/100)" % rev_score)
            would_delete = bool(deletion_reasons)
            member_list.append({
                "filename": os.path.basename(path),
                "quality": round(cluster_qual, 2),
                "quality_score": rev_score,
                "quality_tier": rev_tier,
                "distance": round(dist, 4),
                "deletion_reasons": deletion_reasons,
                "is_keeper": is_keeper,
                "would_delete": would_delete,
                "posture_coords": posture_coords_string(posture_data),
            })
            if not dry_run and would_delete:
                reason_str = "; ".join(deletion_reasons)
                try:
                    logger.info(
                        "DELETING %s — reason: %s", path, reason_str,
                    )
                    _del_json = path.replace('.jpg', '.json')
                    if review_dir:
                        os.makedirs(review_dir, exist_ok=True)
                        os.rename(path, os.path.join(review_dir, os.path.basename(path)))
                        if os.path.exists(_del_json):
                            os.rename(_del_json, os.path.join(review_dir, os.path.basename(_del_json)))
                        _review_meta.append((os.path.basename(path), {
                            "reason": reason_str, "quality_score": rev_score,
                            "quality_tier": rev_tier, "distance": round(dist, 4),
                            "source": "cluster",
                        }))
                    else:
                        os.remove(path)
                        if os.path.exists(_del_json):
                            os.remove(_del_json)
                    deleted += 1
                except OSError:
                    pass
        kept += 1
        cluster_details[cid] = {
            "cluster": cid,
            "total": len(members),
            "removed": len(members) - 1,
            "kept_path": os.path.basename(best_path),
            "best_quality": round(best_quality, 2),
            "members": member_list,
        }

    # Write review_meta.json if review_dir was used
    if review_dir and _review_meta:
        import json as _json_write
        _meta = {fn: md for fn, md in _review_meta}
        _meta_path = os.path.join(review_dir, "review_meta.json")
        try:
            with open(_meta_path, "w") as _mf:
                _json_write.dump(_meta, _mf, indent=2)
        except OSError:
            pass

    result = {
        "dry_run": dry_run,
        "deleted": deleted,
        "kept": kept,
        "clusters_found": cluster_id,
        "before": before,
        "after": before - deleted,
        "cluster_details": cluster_details,
        "quality_summary": quality_totals,
    }
    if dry_run:
        result["deleted"] = 0
        result["after"] = before
    return result


# ---------------------------------------------------------------------------
# Multiprocessing worker support
# ---------------------------------------------------------------------------
# Design:
#   - MAIN PROCESS (manager): reads frames, submits to pool, collects results
#     IN ORDER, handles annotation/saving with save-gap + dedup gating.
#   - WORKERS: initialized ONCE with reference encodings via init_worker().
#     Each receives one frame, returns lightweight (location + distance),
#     does NOT return JPEG bytes.
# ---------------------------------------------------------------------------

_worker_ref_encodings = None
_worker_tolerance = 0.4
_worker_min_face_size = 60
_worker_require_body = False
_worker_body_type = "half"


def init_worker(ref_encodings, tolerance, min_face_size,
                require_body=False, body_type="half"):
    """
    Called once per worker process at pool startup via
    ProcessPoolExecutor(initializer=..., initargs=...).
    Loads reference encodings into the worker's global memory
    so they don't need to be pickled with every frame submission.
    """
    try:
        import random
        import time

        # Stagger the dll load across workers (0-2s random delay) to avoid
        # the Windows OS loader lock deadlock when multiple processes
        # simultaneously load the dlib C extension.
        time.sleep(random.uniform(0, 2))
        import face_recognition

        global _worker_ref_encodings, _worker_tolerance, _worker_min_face_size
        global _worker_require_body, _worker_body_type
        _worker_ref_encodings = ref_encodings
        _worker_tolerance = tolerance
        _worker_min_face_size = min_face_size
        _worker_require_body = require_body
        _worker_body_type = body_type
        # Warm up dlib/face_recognition models in this process
        _ = face_recognition.face_locations(np.zeros((100, 100, 3), dtype=np.uint8), model="hog")
        # NOTE: PoseLandmarker is deliberately NOT loaded in live-scanning workers.
        # It is ONLY used in cluster_cleanup_frames (post-processing review step),
        # which runs on the main thread after scanning completes.
        # Loading it here would add ~50-100MB per worker via TFLite, and 7
        # concurrent instances causes OOM termination on this system.
        # See: extract_posture_landmarks() in this file — called only from
        # cluster_cleanup_frames(), never from process_frame_worker().
    except Exception as _init_err:
        logger.critical("Worker %s: init_worker failed: %s", os.getpid(), _init_err, exc_info=True)
        raise


def process_frame_worker(frame, frame_idx, timestamp):
    """
    Worker function — runs inside a child process.
    Receives one frame (BGR), detects faces, compares against reference
    encodings loaded via init_worker(), and returns a LIGHTWEIGHT result.
    
    Returns dict:
      frame_idx, timestamp,
      matches: list of ((top,right,bottom,left), distance, encoding)
      skipped_small, skipped_nomatch, skipped_body
      error (if any)
    
    Does NOT return JPEG bytes or full images.
    """
    global _worker_ref_encodings, _worker_tolerance, _worker_min_face_size
    global _worker_require_body, _worker_body_type
    try:
        result = process_frame(
            frame, _worker_ref_encodings,
            _worker_tolerance, _worker_min_face_size,
            require_body=_worker_require_body,
            body_type=_worker_body_type,
        )
        result['frame_idx'] = frame_idx
        result['timestamp'] = timestamp
        return result
    except Exception as e:
        return {
            'frame_idx': frame_idx,
            'timestamp': timestamp,
            'matches': [],
            'skipped_small': 0,
            'skipped_nomatch': 0,
            'skipped_body': 0,
            'error': str(e),
        }


def draw_boxes(frame, matches, dedup_distance=None):
    """matches: list of ((top, right, bottom, left), distance, encoding?)"""
    result = frame.copy()
    for item in matches:
        if len(item) == 3:
            loc, dist, _enc = item
        else:
            loc, dist = item
        top, right, bottom, left = loc
        cv2.rectangle(result, (left, top), (right, bottom), (0, 255, 0), 2)
        label = f"match ({dist:.2f})"
        cv2.putText(
            result, label, (left, top - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
        )
    return result
