"""Stage: render the final MP4 (YouTube- and Telegram-friendly H.264/AAC)."""
from __future__ import annotations

from pathlib import Path

from .util import Job, log, need, run, slug, video_size

W, H = 1920, 1080
# The video is the backdrop: blurred (cheaply, at quarter size) and darkened so the lyrics stand out.
# Sources that aren't 16:9 (square album art, vertical phone video) are fitted, not stretched, and the
# empty sides are filled with a heavier-blurred, darker, cropped-to-fill copy of the same video,
# the way YouTube and Instagram fill bars. For a 16:9 source the fitted layer covers the whole frame.
FIT = (f"scale={W // 4}:{H // 4}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,"
       f"gblur=sigma=5,scale=iw*4:ih*4,eq=brightness=-0.20:saturation=0.6")
FILL = (f"scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},setsar=1,"
        f"gblur=sigma=14,scale={W}:{H}:flags=bicubic,eq=brightness=-0.32:saturation=0.5")
# A 16:9 source (within 1%) needs no fill: the fitted layer alone, scaled to exactly W x H. For an exact
# 16:9 source this is the same scale FIT picks, so the output matches the fit+fill graph.
FULL = (f"scale={W // 4}:{H // 4},setsar=1,"
        f"gblur=sigma=5,scale=iw*4:ih*4,eq=brightness=-0.20:saturation=0.6")


def is_16_9(size: tuple[int, int] | None) -> bool:
    if not size or not size[0] or not size[1]:
        return False
    return abs((size[0] / size[1]) / (W / H) - 1) <= 0.01


def video_filter(subs: str | None = "ass=karaoke.ass:fontsdir=fonts", size: tuple[int, int] | None = None) -> str:
    """filter_complex for input 0's video -> [v]: backdrop, then the karaoke subtitles.

    size is the source's display size. A 16:9 source gets only the fitted layer; anything else
    (or an unknown size) gets the fill + fitted layers."""
    tail = f",{subs}" if subs else ""
    if is_16_9(size):
        return f"[0:v]{FULL},setsar=1{tail}[v]"
    return (f"[0:v]split[f][b];[f]{FILL}[fill];[b]{FIT}[fit];"
            f"[fill][fit]overlay=(W-w)/2:(H-h)/2,setsar=1{tail}[v]")


def stage(job: Job, out: Path | None, voice: bool = False, crf: int = 21, maxrate: str = "3500k") -> Path:
    if out is None:
        name = f"{job.title} - KARAOKE.mp4" if job.title else f"{job.video_id} - KARAOKE.mp4"
        name = slug(name, 120)
        if voice:  # after the cut to 120, so a long title never gives both versions one name
            name = name.removesuffix(".mp4") + " with voice.mp4"
        out = Path.cwd() / name
    out = out.resolve()
    # both are the cut section, from the same first sample: the original sound, or without the voice
    sound = "audio.wav" if voice else "instrumental.wav"
    fps = job.fps or 25
    dur = (job.end - job.start) if job.end else None
    cmd = [need("ffmpeg"), "-hide_banner", "-loglevel", "error", "-stats", "-y",
           "-ss", f"{job.start:.3f}"]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    # ffmpeg runs inside the job dir so the ass filter only sees relative paths (no escaping issues)
    cmd += ["-i", "source.mkv", "-i", sound, "-filter_complex",
            video_filter(size=video_size(job.path / "source.mkv")),
            "-map", "[v]", "-map", "1:a",
            "-r", f"{fps:g}", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-level", "4.1",
            "-crf", str(crf), "-maxrate", maxrate, "-bufsize", "7000k", "-pix_fmt", "yuv420p",
            "-g", str(int(round(fps * 2))), "-tag:v", "avc1",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out)]
    log(f"rendering -> {out}")
    run(cmd, cwd=job.path)
    return out
