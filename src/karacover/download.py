"""Stage: download the source video from YouTube (or anything yt-dlp supports)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .util import Job, KaraokeError, last_error, log, need, python, run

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


def _transient(output: str) -> str:
    """Short reason if the yt-dlp error looks transient, else ''."""
    m = _TRANSIENT.search(output or "")
    return m.group(0) if m else ""


def _failed_format(output: str, args: list[str]) -> str:
    """Which format was downloading when yt-dlp failed, e.g. 'audio format 251' ('' if unknown)."""
    picked = re.findall(r"Downloading \d+ format\(s\): (\S+)", output)
    ids = picked[-1].split("+") if picked else []
    if not ids:
        return ""
    fid = ids[0]
    dests = re.findall(r"Destination: (.+)", output)
    if len(ids) > 1 and dests:
        fid = next((i for i in ids if re.search(rf"\.f?{re.escape(i)}\.", dests[-1])), ids[-1])
    if len(ids) == 2:  # bv+ba: video first, audio second
        kind = "video" if fid == ids[0] else "audio"
    else:
        sel = args[args.index("-f") + 1] if "-f" in args else ""
        kind = "audio" if sel.startswith("ba") else "video" if sel.startswith("bv") else ""
    return f"{kind} format {fid}".strip()


def _run_ytdlp(args: list[str], env: dict) -> tuple[int, str]:
    """Run yt-dlp, echo its output live, and return (exit code, output)."""
    p = subprocess.Popen(YTDLP + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    chunks = []
    while chunk := p.stdout.read1(65536):
        chunks.append(chunk)
        out = getattr(sys.stdout, "buffer", None)  # stdout may be replaced by a text-only stream
        out.write(chunk) if out else sys.stdout.write(chunk.decode("utf-8", "replace"))
        sys.stdout.flush()
    return p.wait(), b"".join(chunks).decode("utf-8", "replace")


def fetch(args: list[str]) -> None:
    """Run yt-dlp; on a transient error, run it again (fresh extraction) after RETRY_DELAYS.

    On failure the KaraokeError's first line names the cause, e.g. 'yt-dlp: HTTP Error 403: Forbidden on
    audio format 251', so the bot can show it."""
    env = dict(os.environ, MSYS_NO_PATHCONV="1", PYTHONIOENCODING="utf-8")
    for attempt in range(len(RETRY_DELAYS) + 1):
        code, output = _run_ytdlp(args, env)
        if code == 0:
            return
        reason = _transient(output)
        if not reason or attempt == len(RETRY_DELAYS):
            cause = last_error(output) or f"exit code {code}"
            where = _failed_format(output, args)
            raise KaraokeError(f"yt-dlp: {cause}{' on ' + where if where else ''}\n"
                               f"{' '.join(args[:4])} ...\n{output[-2000:]}")
        delay = RETRY_DELAYS[attempt]
        log(f"yt-dlp: {reason}; retry {attempt + 1}/{len(RETRY_DELAYS)} in {delay}s")
        time.sleep(delay)


# Fallback audio selectors, in order. The merged fetch used plain 'ba' (often opus 251); if that format 403s,
# try m4a (140) first rather than the same 251 again, then any audio.
AUDIO_FALLBACK = ("ba[ext=m4a]", "ba")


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
    have = set(job.path.glob("dl.*"))
    for i, sel in enumerate(AUDIO_FALLBACK):
        try:
            fetch(["-f", sel, "-o", tmpl, job.url])
            break
        except KaraokeError as e:
            for d in set(job.path.glob("dl.*")) - have:  # drop partial audio files
                d.unlink()
            if i == len(AUDIO_FALLBACK) - 1:
                raise
            log(f"audio '{sel}' failed ({str(e).splitlines()[0]}); trying '{AUDIO_FALLBACK[i + 1]}'")
    parts = sorted(p for p in job.path.glob("dl.*") if p.suffix not in (".part", ".ytdl"))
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
