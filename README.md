# Person Finder

**Scan YouTube videos and automatically grab every frame of a specific person using face recognition.**

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-yellow)

## What is this?

Person Finder takes a list of YouTube URLs and a set of reference photos of one person, downloads each video, and scans every frame for that person's face. Frames that match are saved as annotated stills (with bounding boxes and match distance), while blurry, side-profile, duplicate, and low-quality shots are filtered out automatically. A web dashboard drives the scan; a desktop gallery lets you review, recycle, restore, or permanently delete the results.

## Features

- **Face recognition across full videos** — detects a specific person from reference photos using `face_recognition` / dlib.
- **Automatic video handling** — yt-dlp downloads, H.264 + audio merge at a configurable max height, and playlist expansion into individual videos.
- **Age-restricted content support** — optional cookie injection from a `cookies.txt` file or auto-extracted from Chrome/Edge/Firefox.
- **Multi-process parallel scanning** — frame detection runs in parallel worker processes with a bounded queue, plus background prefetching of the next video.
- **Quality filtering** — frontal-face check, Laplacian sharpness, eye-openness (EAR), MediaPipe Pose body visibility, and minimum face size.
- **Deduplication** — temporal save-gap, encoding-distance dedup, spatial IoU dedup, and cluster-based cleanup that moves near-duplicates into a `review/` recycle bin.
- **Web dashboard** — paste links, upload reference images, tune every parameter, watch live progress and streaming logs, start/stop runs, and preview/run cleanup per video.
- **Desktop gallery** — native window (pywebview) or browser app with lightbox, multi-select, WebP thumbnail caching, and real-time updates via watchdog + SSE.
- **Resumable** — `processed_urls.json` tracks completed videos so reruns skip already-scanned URLs.
- **Run summaries** — end-of-run stats with a per-video breakdown of matches saved and every skip reason.

## Demo

<!-- add screenshot/gif here -->

## Tech Stack

| Layer        | Technology |
|--------------|------------|
| Language     | Python 3.12 / 3.13 |
| Video        | yt-dlp, OpenCV (`opencv-python`) |
| Face        | `face_recognition` (dlib), NumPy |
| Body/posture | MediaPipe Pose (`pose_landmarker_lite`) |
| Web dashboard | Flask |
| Desktop shell | pywebview |
| File watching | watchdog |
| Gallery frontend | React 19 + Vite + TypeScript |
| Packaging   | PyInstaller (`Gallery.spec`) + Inno Setup (`installer/setup.iss`) |

## Installation

> Windows is the primary platform (desktop shell + installer are Windows-targeted). Python 3.12+ required.

```powershell
git clone https://github.com/anshux1098/Grabber.git
cd grabber

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Optional extras** (used when installed, otherwise gracefully disabled):

```powershell
pip install mediapipe psutil plyer   # body checks, memory-aware workers, notifications
```

**Build the gallery frontend** (needed for the gallery / desktop app):

```powershell
cd frontend
npm install
npm run build
cd ..
```

## Before Your First Run

The scanner needs three things ready before it can find anyone:

### 1. Reference photos

Drop 1–5 clear, front-facing photos of the person you're looking for into `person-finder/reference/` (JPG or PNG). These are your *target* — every frame is compared against them.

### 2. A list of videos

Create `links.txt` in `person-finder/` with one YouTube URL per line. Lines starting with `#` are treated as comments, and playlist URLs are expanded into individual videos automatically.

```
https://www.youtube.com/watch?v=XXXXXXXXXXX
https://www.youtube.com/watch?v=YYYYYYYYYYY
# https://www.youtube.com/playlist?list=... (will be expanded)
```

### 3. Cookies (only needed for age-restricted / private / members-only videos)

Most public videos work without cookies. For locked content, pass your YouTube login cookies via **one** of these two methods:

**Option A — exported cookie file (recommended, most reliable):**
1. Install a "cookies.txt" exporter extension in your browser (e.g. *Get cookies.txt LOCALLY* for Chrome/Edge, or *cookies.txt* for Firefox).
2. Log in to YouTube in that browser.
3. Export the cookies as **Netscape format** and save them as `cookies.txt` in `person-finder/`.
4. Reference it via CLI flag or config:

```powershell
python main.py --links links.txt --cookies cookies.txt
```

```json
{ "cookies_file": "cookies.txt" }
```

**Option B — auto-extract from your browser:**
Log in to YouTube in your browser, then let yt-dlp pull the cookies directly:

```powershell
python main.py --links links.txt --cookies-from-browser chrome
# edge, firefox, etc. also work
```

```json
{ "cookies_from_browser": "chrome" }
```

> A `cookies_file` always takes precedence over `cookies_from_browser`. In the web dashboard, these map to the **Cookies browser** / **Cookies file** fields on the start form.
>
> ⚠️ Cookie files contain your login credentials — treat them like passwords. This repo's `.gitignore` excludes `cookie.txt` / `cookies.txt`, and you should never commit them.

### 4. First scan

Everything is in place now. On first run the scanner also auto-downloads the MediaPipe pose model (~5.8 MB) into `person-finder/models/` and creates `processed_urls.json` to track completed videos.

```powershell
python main.py --links links.txt --reference-dir reference
```

## Usage

### CLI

Put one YouTube URL per line in `links.txt`, drop reference photos of the person into `reference/`, then run:

```powershell
python main.py --links links.txt --reference-dir reference --interval 1.0 --tolerance 0.4
```

All defaults live in `config.json` and every option can be overridden via CLI flags (see `python main.py --help`).

### Web dashboard

```powershell
python app.py
# open http://localhost:5050
```

Paste YouTube links, upload reference images, tune the scan settings, and hit **Start**. The dashboard streams live progress, frame/match counts, and logs, and exposes cleanup tools after each run.

### Gallery (browse results)

```powershell
python gallery.py      # browser mode → http://localhost:5051
python desktop.py      # native pywebview window
```

### Package as a Windows app

```powershell
pyinstaller Gallery.spec
# then compile installer/setup.iss with Inno Setup to build Gallery-Setup.exe
```

## Project Structure

```
grabber/
├── person-finder/
│   ├── main.py              # CLI entry point
│   ├── app.py               # Web dashboard (Flask, port 5050)
│   ├── gallery.py           # Results gallery (Flask, port 5051)
│   ├── desktop.py           # Native pywebview window wrapper
│   ├── downloader.py        # yt-dlp download, playlists, cookies
│   ├── face_matcher.py      # Face detection/recognition + cleanup
│   ├── requirements.txt
│   ├── config.json          # Default scan settings
│   ├── links.txt            # One YouTube URL per line
│   ├── reference/           # Reference photos of the target person
│   ├── models/              # MediaPipe pose landmarker model
│   ├── templates/           # Dashboard HTML
│   ├── frontend/            # React gallery app (Vite + TypeScript)
│   ├── output/              # Saved frames: output/<video_id>/frame_*.jpg
│   ├── downloads/           # Temporary video files (deleted after scanning)
│   ├── logs/                # Rotating run logs (last 5 kept)
│   ├── installer/           # Inno Setup installer script
│   └── dist/                # PyInstaller build output
└── README.md
```

## Status

**MVP — in active development.** The scanner pipeline, web dashboard, gallery, and desktop packaging are functional. Quality-filter flags in `face_matcher.py` are currently being tuned (several are toggled off by default) and are slated for re-enablement as their thresholds are validated.

## License

Released under the [MIT License](LICENSE).

## Author

**Anshuman Singh** — [@anshux1098](https://github.com/anshux1098)
