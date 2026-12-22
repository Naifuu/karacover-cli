"""Stage: render the final MP4 (YouTube- and Telegram-friendly H.264/AAC)."""
from __future__ import annotations

from pathlib import Path

from .util import Job, log, need, run, slug

W, H = 1920, 1080
# The video is the backdrop: blurred (cheaply, at quarter size) and darkened so the lyrics stand out.
# Sources that aren't 16:9 (square album art, vertical phone video) are fitted, not stretched, and the
# empty sides are filled with a heavier-blurred, darker, cropped-to-fill copy of the same video,
# the way YouTube and Instagram fill bars. For a 16:9 source the fitted layer covers the whole frame.
FIT = (f"scale={W // 4}:{H // 4}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,"
       f"gblur=sigma=5,scale=iw*4:ih*4,eq=brightness=-0.20:saturation=0.6")
FILL = (f"scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},setsar=1,"
        f"gblur=sigma=14,scale={W}:{H}:flags=bicubic,eq=brightness=-0.32:saturation=0.5")


def video_filter(subs: str | None = "ass=karaoke.ass:fontsdir=fonts") -> str:
    """filter_complex for input 0's video -> [v]: fill + fitted backdrop, then the karaoke subtitles."""
    tail = f",{subs}" if subs else ""
    return (f"[0:v]split[f][b];[f]{FILL}[fill];[b]{FIT}[fit];"
            f"[fill][fit]overlay=(W-w)/2:(H-h)/2,setsar=1{tail}[v]")


def stage(job: Job, out: Path | None, crf: int = 21, maxrate: str = "3500k") -> Path:
    if out is None:
        name = f"{job.title} - KARAOKE.mp4" if job.title else f"{job.video_id} - KARAOKE.mp4"
        out = Path.cwd() / slug(name, 120)
    out = out.resolve()
    fps = job.fps or 25
    dur = (job.end - job.start) if job.end else None
    cmd = [need("ffmpeg"), "-hide_banner", "-loglevel", "error", "-stats", "-y",
           "-ss", f"{job.start:.3f}"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    # ffmpeg runs inside the job dir so the ass filter only sees relative paths (no escaping issues)
    cmd += ["-i", "source.mkv", "-i", "instrumental.wav", "-filter_complex", video_filter(),
            "-map", "[v]", "-map", "1:a",
            "-r", f"{fps:g}", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-level", "4.1",
            "-crf", str(crf), "-maxrate", maxrate, "-bufsize", "7000k", "-pix_fmt", "yuv420p",
            "-g", str(int(round(fps * 2))), "-tag:v", "avc1",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out)]
    log(f"rendering -> {out}")
    run(cmd, cwd=job.path)
    return out
