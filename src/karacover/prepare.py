"""Stage: decide trim points and extract the working audio.

Trimming is applied to the *audio* here and to the *video* only at render time,
so the source video is encoded exactly once.
"""
from __future__ import annotations

import numpy as np

from .util import Job, KaraokeError, duration, level_db, log, need, run, video_fps

FADE = 0.3


def auto_trim(job: Job, lead: float = 0.05, thresh_rel: float = 30.0) -> tuple[float, float]:
    """Trim leading/trailing near-silence only.

    Talk, station jingles and applause are not silence: cut.py cuts them later, with --jev. Without it, pass
    --start/--end.
    """
    db = level_db(job.f("source.mkv"))
    peak = np.percentile(db, 95)
    loud = np.where(db > peak - thresh_rel)[0]
    if len(loud) == 0:
        return 0.0, duration(job.f("source.mkv"))
    start = max(0.0, loud[0] / 100 - lead)
    end = min(len(db) / 100, loud[-1] / 100 + 0.5)
    return start, end


def by_hand(job: Job) -> bool:
    """Did the user set the start or the end? Jobs from before 0.2.4 do not say so: then anything else than the
    automatic trim is taken for the user's choice."""
    if "given" in job.methods:
        return any(x is not None for x in job.methods["given"].values())
    s, e = auto_trim(job)
    near = .6 / job.fps + .01
    return abs(job.start - s) > near or job.end is None or abs(job.end - e) > near


def stage(job: Job, start: float | None, end: float | None, trim: str) -> None:
    src = job.f("source.mkv")
    job.fps = video_fps(src)
    total = duration(src)
    s, e = (0.0, total) if trim == "none" or None not in (start, end) else auto_trim(job)
    s, e = s if start is None else start, e if end is None else end      # each given side wins, the other stays automatic
    if e <= s:
        raise KaraokeError(f"the end ({e:g} s) is not after the start ({s:g} s)")
    job.methods["given"] = {"start": start, "end": end}
    job.methods.pop("cut", None)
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
