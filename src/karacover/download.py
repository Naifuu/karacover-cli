"""Stage: download the source video from YouTube (or anything yt-dlp supports)."""
from __future__ import annotations

import json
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
        run(YTDLP + ["-f", "bv*+ba/b", "--merge-output-format", "mkv", "-o", str(job.f("source.%(ext)s")), job.url])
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
    run(YTDLP + ["-f", "bv*", "-o", tmpl, job.url])
    run(YTDLP + ["-f", "ba", "-o", tmpl, job.url])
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
