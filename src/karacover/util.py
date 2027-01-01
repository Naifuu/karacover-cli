"""Shared helpers: logging, ffmpeg/ffprobe wrappers, job state."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def utf8_stdio() -> None:
    """Make stdout/stderr UTF-8 with errors='replace'.

    On Windows a piped stdout (e.g. under the bot worker) defaults to cp1252, and printing a Cyrillic title
    raised UnicodeEncodeError. Streams without reconfigure() (test doubles) are left alone."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def log(msg: str) -> None:
    line = f"[karacover {time.strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:  # stdout still has a narrow encoding: degrade the characters, never crash
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(enc, "replace").decode(enc), flush=True)


class KaraokeError(RuntimeError):
    """A failure the user can act on (bad input, missing tool, failed download...)."""


class NeedsSong(KaraokeError):
    """The song could not be identified with confidence: a human has to name it (exit code 3).
    The top guesses are in song.json ('guesses') and job.json ('needs_song')."""

    def __init__(self, guesses: list[dict]):
        self.guesses = guesses
        super().__init__("could not identify the song with confidence; rerun with --artist and --title")


def need(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise KaraokeError(f"'{tool}' not found on PATH")
    return path


def run(cmd: list[str], cwd: Path | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ, MSYS_NO_PATHCONV="1", PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=capture, text=capture,
                       encoding="utf-8" if capture else None, errors="replace" if capture else None)
    if p.returncode != 0:
        err = (p.stderr or "")[-2000:] if capture else ""
        cause = last_error(err)
        raise KaraokeError(f"{cause + ' — ' if cause else ''}command failed ({p.returncode}): "
                           f"{' '.join(cmd[:6])} ...\n{err}")
    return p


def last_error(output: str) -> str:
    """The last 'ERROR: ...' line of a tool's output, shortened to the cause ('' if none)."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip().startswith("ERROR:")]
    if not lines:
        return ""
    msg = lines[-1][len("ERROR:"):].strip()
    m = re.search(r"HTTP Error \d+.*", msg)  # "unable to download video data: HTTP Error 403: Forbidden"
    return m.group(0) if m else msg


def ffprobe(path: Path) -> dict:
    p = run([need("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], capture=True)
    return json.loads(p.stdout)


def video_fps(path: Path) -> float:
    for s in ffprobe(path)["streams"]:
        if s.get("codec_type") == "video":
            num, den = s.get("r_frame_rate", "25/1").split("/")
            return float(num) / float(den or 1)
    raise KaraokeError(f"no video stream in {path}")


def video_size(path: Path) -> tuple[int, int]:
    """Display size (width corrected by the sample aspect ratio, height) of the first video stream."""
    for s in ffprobe(path)["streams"]:
        if s.get("codec_type") == "video":
            w, h = int(s["width"]), int(s["height"])
            num, _, den = (s.get("sample_aspect_ratio") or "1:1").partition(":")
            if num.isdigit() and den.isdigit() and int(num) and int(den):
                w = round(w * int(num) / int(den))
            return w, h
    raise KaraokeError(f"no video stream in {path}")


def duration(path: Path) -> float:
    return float(ffprobe(path)["format"]["duration"])


def load_mono(path: Path, sr: int) -> np.ndarray:
    p = subprocess.run([need("ffmpeg"), "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                        "-f", "s16le", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768


def level_db(path: Path, hop_s: float = 0.01, win_s: float = 0.05, sr: int = 8000) -> np.ndarray:
    """RMS level in dB, one value per hop (default 10 ms)."""
    a = load_mono(path, sr)
    win, hop = int(win_s * sr), int(hop_s * sr)
    rms = np.sqrt(np.convolve(a * a, np.ones(win) / win, "same")[::hop] + 1e-12)
    return 20 * np.log10(rms)


def slug(text: str, maxlen: int = 80) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text).strip()
    return text[:maxlen] or "karaoke"


@dataclass
class Job:
    """Per-video state, persisted as job.json in the job folder."""
    dir: str
    url: str = ""
    video_id: str = ""
    title: str = ""
    artist: str = ""
    subtitle: str = ""
    start: float = 0.0          # trim start (s, in source time)
    end: float | None = None    # trim end (s, in source time); None = to the end
    fps: float = 25.0
    beat: float | None = None
    beat_steady: bool | None = None   # do the parts of the song agree on that beat?
    done: list[str] = field(default_factory=list)
    needs_song: list[dict] | None = None  # set when the song is unknown: the top guesses (may be empty)
    # which methods were really used: "words" (jev | rules | verify | given), "timing" (singing | standard |
    # whisper), each with a "..._note" in plain words; "timing_wanted" and "jev_wanted" are what was asked for;
    # "trim_wanted" and "given" (--start, --end) as well; "cut": what was cut off around the song, and why (cut.py);
    # "videos": the up-to-date videos, {"without_voice" | "with_voice": file} (file None = not known)
    methods: dict = field(default_factory=dict)
    bars: dict = field(default_factory=dict)   # the check against the bars: {"note", "moved": [a line per start]}

    @property
    def path(self) -> Path:
        return Path(self.dir)

    def f(self, name: str) -> Path:
        return self.path / name

    def save(self) -> None:
        self.f("job.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> "Job":
        data = json.loads((d / "job.json").read_text(encoding="utf-8"))
        data["dir"] = str(d)
        return cls(**data)

    def mark(self, stage: str) -> None:
        if stage not in self.done:
            self.done.append(stage)
        self.save()

    def reset_from(self, stages: list[str], stage: str) -> None:
        i = stages.index(stage)
        self.done = [s for s in self.done if s not in stages[i:]]
        self.save()


def python() -> str:
    return sys.executable
