import os
import glob
import logging
import re
import yt_dlp

logger = logging.getLogger(__name__)


def is_playlist_url(url):
    """Heuristic: check if a URL looks like a YouTube playlist."""
    return bool(re.search(r'(list=|/playlist\?)', url, re.I))


def expand_playlist(url):
    """
    If url is a YouTube playlist, expand it into individual video URLs.
    Returns a list of (video_url, title) tuples, or None if it's a single video.
    If expansion fails, returns an empty list and logs a warning.
    """
    if not is_playlist_url(url):
        return None

    try:
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
            'force_generic_extractor': False,
            'source_address': '0.0.0.0',
            'socket_timeout': 60,
            'js_runtimes': {'node': {}},
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        entries = info.get('entries', [])
        if not entries:
            logger.warning("Playlist appears empty: %s", url)
            return []

        results = []
        for entry in entries:
            vid = entry.get('id')
            if not vid:
                continue
            video_url = f"https://www.youtube.com/watch?v={vid}"
            title = entry.get('title', vid)
            results.append((video_url, title))

        logger.info(
            "Expanded playlist: %d video(s) from %s",
            len(results), url,
        )
        return results

    except Exception as e:
        logger.warning("Could not expand playlist %s: %s", url, e)
        return []


def find_existing(download_dir, video_id):
    pattern = os.path.join(download_dir, f"{video_id}.*")
    matches = glob.glob(pattern)
    valid = [m for m in matches if m.lower().rsplit('.', 1)[-1] in
             ('mp4', 'mkv', 'webm', 'avi', 'mov', 'm4a', 'm4v')]
    if valid:
        path = valid[0]
        logger.info("Found existing video: %s", os.path.basename(path))
        return path
    return None


def _cookies_opts(cookies_from_browser=None, cookies_file=None):
    """Return yt-dlp cookies option dict.
    Prefers cookies_file (exported .txt) over cookies_from_browser (auto-extract).
    """
    logger.info("_cookies_opts called — cookies_from_browser=%s cookies_file=%s os.path.isfile=%s",
                cookies_from_browser, cookies_file,
                os.path.isfile(cookies_file) if cookies_file else "N/A")
    if cookies_file and os.path.isfile(cookies_file):
        logger.info("Using cookies file: %s", cookies_file)
        return {'cookies': cookies_file}
    if cookies_file:
        logger.warning("Cookies file not found: %s — falling back", cookies_file)
    if cookies_from_browser:
        logger.info("Using cookies from browser: %s", cookies_from_browser)
        return {'cookies_from_browser': cookies_from_browser}
    logger.info("No cookies specified — proceeding without cookies")
    return {}


def resolve_video(url, download_dir="downloads", max_height=720, timeout=120, cookies_from_browser=None, cookies_file=None):
    """
    Resolve a YouTube URL to a local video file.
    If the yt-dlp info call takes longer than `timeout` seconds, it is aborted.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTimeout

    video_id = None
    title = None

    def _fetch_info():
        nonlocal video_id, title
        info_opts = {
            'quiet': True,
            'no_warnings': True,
            'source_address': '0.0.0.0',
            'socket_timeout': min(timeout, 60),
            'js_runtimes': {'node': {}},
        }
        info_opts.update(_cookies_opts(cookies_from_browser, cookies_file))
        with yt_dlp.YoutubeDL(info_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            video_id = info['id']
            title = info.get('title', video_id)

    try:
        with ThreadPoolExecutor(max_workers=1) as _pool:
            _fut = _pool.submit(_fetch_info)
            _fut.result(timeout=timeout)
    except _FTimeout:
        logger.error(
            "yt-dlp timed out after %ds for URL: %s — aborting",
            timeout, url,
        )
        return None, None, None
    except Exception as e:
        logger.error("Failed to get video info for %s: %s", url, e)
        return None, None, None

    existing = find_existing(download_dir, video_id)
    if existing:
        return existing, video_id, title

    return download_video(url, download_dir, max_height, cookies_from_browser=cookies_from_browser, cookies_file=cookies_file)


def download_video(url, output_dir=".", max_height=720, cookies_from_browser=None, cookies_file=None):
    os.makedirs(output_dir, exist_ok=True)
    try:
        ydl_opts = {
            'format': f'bestvideo[height<={max_height}][vcodec^=avc1]+bestaudio/best[height<={max_height}]',
            'outtmpl': os.path.join(output_dir, '%(id)s.%(ext)s'),
            'merge_output_format': 'mp4',
            'quiet': True,
            'no_warnings': True,
            'source_address': '0.0.0.0',
            'socket_timeout': 120,
            'retries': 2,
            'js_runtimes': {'node': {}},
        }
        ydl_opts.update(_cookies_opts(cookies_from_browser, cookies_file))
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info['id']
            ext = info.get('ext', 'mp4')
            video_path = os.path.join(output_dir, f"{video_id}.{ext}")
            title = info.get('title', video_id)
            duration = info.get('duration', 0)
            logger.info(
                "Downloaded \"%s\" (%d:%02d, %sx%s)",
                title, duration // 60, duration % 60,
                info.get('width', '?'), info.get('height', '?'),
            )
            return video_path, video_id, title
    except Exception as e:
        logger.error("Download failed for %s: %s", url, e)
        return None, None, None


def delete_video(video_path, reason="cleanup"):
    if video_path and os.path.exists(video_path):
        try:
            logger.info("DELETING %s — reason: %s", video_path, reason)
            os.remove(video_path)
        except Exception as e:
            logger.warning("Could not delete %s: %s", video_path, e)
