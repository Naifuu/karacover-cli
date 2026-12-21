"""Stage: render the final MP4 (YouTube- and Telegram-friendly H.264/AAC)."""
from __future__ import annotations

from pathlib import Path

from .util import Job, log, need, run, slug

BACKGROUND = "scale=480:270,gblur=sigma=5,scale=1920:1080,eq=brightness=-0.20:saturation=0.6"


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
    cmd += ["-i", "source.mkv", "-i", "instrumental.wav", "-map", "0:v", "-map", "1:a",
            "-vf", f"{BACKGROUND},ass=karaoke.ass:fontsdir=fonts",
            "-r", f"{fps:g}", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-level", "4.1",
            "-crf", str(crf), "-maxrate", maxrate, "-bufsize", "7000k", "-pix_fmt", "yuv420p",
            "-g", str(int(round(fps * 2))), "-tag:v", "avc1",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out)]
    log(f"rendering -> {out}")
    run(cmd, cwd=job.path)
    return out
