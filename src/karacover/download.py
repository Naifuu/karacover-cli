"""Stage: download the source video from YouTube (or anything yt-dlp supports)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .util import Job, KaraokeError, log, need, python, run

def _ytdlp() -> list[str]:
    try:
        import yt_dlp  # noqa: F401
        base = [python(), "-m", "yt_dlp"]
    except ImportError:
        base = [need("yt-dlp")]
    return base + ["--no-warnings", "--no-playlist"]


YTDLP = _ytdlp()

# Waits before attempt 2 and 3. Signed googlevideo URLs 403 at random; a fresh yt-dlp run re-extracts them.
RETRY_DELAYS = (3, 10)
_TRANSIENT = re.compile(r"HTTP Error (?:403|429|5\d\d)|unable to download video data|connection reset"
                        r"|timed out|remote end closed|incompleteread", re.I)


def _transient(stderr: str) -> str:
    """Short reason if the yt-dlp error looks transient, else ''."""
    m = _TRANSIENT.search(stderr or "")
    return m.group(0) if m else ""


def fetch(args: list[str]) -> None:
    """Run yt-dlp; on a transient error, run it again (fresh extraction) after RETRY_DELAYS."""
    env = dict(os.environ, MSYS_NO_PATHCONV="1", PYTHONIOENCODING="utf-8")
    for attempt in range(len(RETRY_DELAYS) + 1):
        # stdout (progress) streams through; stderr is captured to classify the error, then echoed
        p = subprocess.run(YTDLP + args, env=env, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                           errors="replace")
        if p.stderr:
            sys.stderr.write(p.stderr)
        if p.returncode == 0:
            return
        reason = _transient(p.stderr)
        if not reason or attempt == len(RETRY_DELAYS):
            raise KaraokeError(f"yt-dlp failed ({p.returncode}): {' '.join(args[:4])} ...\n{p.stderr[-2000:]}")
        delay = RETRY_DELAYS[attempt]
        log(f"yt-dlp: {reason}; retry {attempt + 1}/{len(RETRY_DELAYS)} in {delay}s")
        time.sleep(delay)


def metadata(url: str) -> dict:
    p = run(YTDLP + ["--dump-single-json", "--skip-download", url], capture=True)
    return json.loads(p.stdout)


def download(job: Job) -> None:
    out = job.f("source.mkv")
    if out.exists():
        return
    tmpl = str(job.f("dl.%(format_id)s.%(ext)s"))
    try:
        # normal path: best video + best audio merged by yt-dlp
        fetch(["-f", "bv*+ba/b", "--merge-output-format", "mkv", "-o", str(job.f("source.%(ext)s")), job.url])
        if out.exists():
            return
        other = [p for p in job.path.glob("source.*") if p.suffix in (".mp4", ".webm")]
        if other:  # single-file format (no merge happened): remux to mkv
            run([need("ffmpeg"), "-loglevel", "error", "-y", "-i", str(other[0]), "-c", "copy", str(out)])
            other[0].unlink()
            return
    except KaraokeError as e:
        log(f"merged download failed, retrying streams separately ({str(e).splitlines()[0]})")
    # fallback: YouTube sometimes 403s one of the streams; fetch them one at a time
    for d in job.path.glob("dl.*"):
        d.unlink()
    for f in job.path.glob("source.*"):
        f.unlink()
    fetch(["-f", "bv*", "-o", tmpl, job.url])
    fetch(["-f", "ba", "-o", tmpl, job.url])
    parts = sorted(job.path.glob("dl.*"))
    vids = [p for p in parts if p.suffix in (".mp4", ".webm", ".mkv")]
    if len(parts) < 2 or not vids:
        raise KaraokeError("could not fetch both video and audio streams")
    v = max(parts, key=lambda p: p.stat().st_size)  # video is the bigger one
    a = next(p for p in parts if p != v)
    run([need("ffmpeg"), "-loglevel", "error", "-y", "-i", str(v), "-i", str(a),
         "-map", "0:v", "-map", "1:a", "-c", "copy", str(out)])
    for p in parts:
        p.unlink()


def stage(job: Job) -> None:
    if not job.f("info.json").exists():
        info = metadata(job.url)
        keys = ("id", "title", "track", "artist", "album", "creator", "alt_title", "uploader", "channel",
                "duration", "tags", "description")  # song.py reads these to identify the original song
        job.f("info.json").write_text(json.dumps({k: info.get(k) for k in keys}, ensure_ascii=False),
                                      encoding="utf-8")
        job.video_id = info.get("id", "")
        job.title = job.title or info.get("track") or info.get("title", "")
        job.artist = job.artist or info.get("artist") or info.get("uploader", "")
        job.save()
    log(f"downloading: {job.title}")
    download(job)
