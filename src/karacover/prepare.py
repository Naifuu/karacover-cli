"""Stage: decide trim points and extract the working audio.

Trimming is applied to the *audio* here and to the *video* only at render time,
so the source video is encoded exactly once.
"""
from __future__ import annotations

import numpy as np

from .util import Job, duration, level_db, log, need, run, video_fps

FADE = 0.3


def auto_trim(job: Job, lead: float = 0.05, thresh_rel: float = 30.0) -> tuple[float, float]:
    """Trim leading/trailing near-silence only.

    Spoken pre-roll, station idents and applause are NOT detected (see docs/BREAKING_POINTS.md);
    pass --start/--end for those.
    """
    db = level_db(job.f("source.mkv"))
    peak = np.percentile(db, 95)
    loud = np.where(db > peak - thresh_rel)[0]
    if len(loud) == 0:
        return 0.0, duration(job.f("source.mkv"))
    start = max(0.0, loud[0] / 100 - lead)
    end = min(len(db) / 100, loud[-1] / 100 + 0.5)
    return start, end


def stage(job: Job, start: float | None, end: float | None, trim: str) -> None:
    src = job.f("source.mkv")
    job.fps = video_fps(src)
    total = duration(src)
    if trim == "auto" and start is None and end is None:
        s, e = auto_trim(job)
    else:
        s, e = start or 0.0, end if end is not None else total
    # snap start to a video frame boundary so audio and picture stay locked
    s = round(s * job.fps) / job.fps
    e = min(e, total)
    job.start, job.end = s, e
    job.save()
    log(f"trim {s:.2f}s -> {e:.2f}s ({e - s:.1f}s), fps {job.fps:g}")

    dur = e - s
    af = f"afade=t=out:st={max(dur - FADE, 0):.3f}:d={FADE}" if e < total - 0.05 else "anull"
    run([need("ffmpeg"), "-loglevel", "error", "-y", "-ss", f"{s:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
         "-vn", "-af", af, "-ar", "44100", "-ac", "2", str(job.f("audio.wav"))])
