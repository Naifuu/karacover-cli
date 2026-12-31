"""Beats and bars of the full mix.

  network    Beat This! (https://github.com/CPJKU/beat_this, MIT): how likely a beat and a bar line are, every 20 ms
  smoothing  smooth(): the steady beats, in bars of three or four, that fit these numbers best. The network
             alone sometimes counts at half speed for a while, or loses the bar line

smooth() is the bar pointer model of Krebs, Böck and Widmer (ISMIR 2015 and 2016) with the settings that Beat
This! uses for it. It was written for karacover; the usual implementation is madmom's, which is hard to
install. No madmom code or model is used.

Writes beats.json:
  {"beats": [s, ...], "bars": [s, ...], "beats_per_bar": 4, "heard": {"beats": 0.99, "bars": 0.95}, ...}
"bars" are the beats that start a bar. "heard" says how well the steady beats and bars agree with what the
network hears on its own (1 = the same ones). Under SURE the grid is not used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .util import Job, log

FPS = 50
METERS = (3, 4)
SLOWEST, FASTEST = 55.0, 215.0       # beats per minute
STEADY = 100.0                       # how strongly the next beat keeps the tempo of the last one
PART = 16                            # the beat itself is the first 1/16 of the time to the next one
QUIET = 0.05                         # nothing is counted before the first and after the last frame above this
SURE = 0.5                           # beats and bars must agree this well with the network alone
NEAR = 0.07                          # a beat heard this close is the same beat
CACHE_VERSION = 1


def smooth(beat: np.ndarray, bar: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """beat, bar: probabilities per frame (a bar line is a beat too). Returns (frames of the beats, number
    of each beat in its bar from 0, beats per bar)."""
    eps = 1e-5
    beat, bar = (np.asarray(x, float) * (1 - eps) + eps / 2 for x in (beat, bar))
    act = np.stack([np.maximum(beat - bar, eps / 2), bar])
    loud = np.flatnonzero(act.max(0) >= QUIET)
    if len(loud) < 2:
        return np.empty(0, int), np.empty(0, int), METERS[-1]
    first, act = int(loud[0]), act[:, loud[0]:loud[-1] + 1]
    T = act.shape[1]
    gaps = np.arange(round(60 * FPS / FASTEST), round(60 * FPS / SLOWEST) + 1)     # frames from beat to beat
    head = -(-gaps // PART)                                  # of these, frames that belong to the beat itself
    G, longest, k = len(gaps), int(gaps[-1]), np.arange(len(gaps))
    move = -STEADY * abs(gaps[None, :] / gaps[:, None] - 1)  # from one gap (row) to the next (column)
    move -= np.log(np.exp(move).sum(1, keepdims=True))
    # sums over time, continued with zeros on both sides: a beat may start before or end after the music
    def total(x):
        return np.r_[np.zeros(longest + 1), np.cumsum(x), np.full(longest, x.sum())]
    other = total(np.log((1 - act.sum(0)) / (PART - 1)))
    kind = [total(np.log(act[1])), total(np.log(act[0]))]    # the first beat of a bar, the others
    at = longest                                             # index of frame 0 in these sums
    best = None
    for meter in METERS:
        # score[t, n, g]: best sum up to frame t, where beat n of a bar starts with gap g
        score = np.full((T + longest, meter, G), -np.inf)
        back = np.zeros((T + longest, meter, G), np.int16)
        start = -np.log(meter * gaps.sum())
        ends = (-np.inf, 0, 0, 0)
        for t in range(1 - longest, T):
            i = t + at
            if t <= 0:                                       # the music may start in the middle of a beat
                new = np.where(gaps > -t, start, -np.inf)
                score[i] = np.maximum(score[i], new + (move.max(0) if t == 0 else 0))
                back[i] = np.where(score[i] == new + (move.max(0) if t == 0 else 0), -1, back[i])
            for n in range(meter):
                if not np.isfinite(score[i, n]).any():
                    continue
                s = kind[min(n, 1)]
                done = score[i, n] + s[i + head] - s[i] + other[i + gaps] - other[i + head]
                over = t + gaps >= T
                if over.any():
                    g = int(np.argmax(np.where(over, done, -np.inf)))
                    if done[g] > ends[0]:
                        ends = (done[g], i, n, g)
                m = (n + 1) % meter
                j = i + gaps
                ok = ~over & (t + gaps > 0)
                for g in k[ok & np.isfinite(done)]:          # into frame j[g], from gap g to any gap
                    c = done[g] + move[g]
                    better = c > score[j[g], m]
                    score[j[g], m][better] = c[better]
                    back[j[g], m][better] = g
        if best is None or ends[0] > best[0][0]:
            best = (ends, back, meter)
    (_, i, n, g), back, meter = best
    path = []
    while True:
        path.append((i - at, n, g))
        before = int(back[i, n, g])
        if before < 0:
            break
        i, n, g = i - int(gaps[before]), (n - 1) % meter, before
    frames, numbers = [], []
    for t, n, g in reversed(path):                           # the beat is where the network is surest, inside it
        a, b = max(0, t), min(T, t + int(head[g]))
        if a < b:
            frames.append(first + a + int(np.argmax(act[:, a:b].max(0))))
            numbers.append(n)
    return np.array(frames, int), np.array(numbers, int), meter


def agreement(steady: np.ndarray, prob: np.ndarray) -> float:
    """How well the steady beats (frames) and the peaks of the network are the same (F-measure)."""
    near = round(NEAR * FPS)
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(prob, near), 2 * near + 1).max(1)
    peaks = np.flatnonzero((prob > 0.5) & (prob == wide))
    peaks = peaks[np.r_[True, np.diff(peaks) > 1]] if len(peaks) else peaks
    if not len(steady) or not len(peaks):
        return 0.0
    hit = sum(np.abs(peaks - f).min() <= near for f in steady)
    return float(2 * hit / (len(steady) + len(peaks)))


def _network(mix: Path) -> tuple[np.ndarray, np.ndarray]:
    import soundfile
    import torch
    from beat_this.inference import Audio2Frames

    from . import models
    from .sound import free_gpu, gpu_or_cpu
    y, sr = soundfile.read(str(mix), dtype="float32")

    def work(device):
        beat, bar = Audio2Frames(str(models.get("beat_this-final0.ckpt")), device)(y, sr)
        return [torch.sigmoid(x.double()).cpu().numpy() for x in (beat, bar)]
    out = gpu_or_cpu(work)
    free_gpu()
    return out[0], out[1]


class Grid:
    """Beats and bars as a ruler: position <-> time. Whole positions are beats; `start` starts a bar."""

    def __init__(self, beats: list[float], bars: list[float], meter: int):
        self.beats, self.meter = np.array(beats, float), meter
        self.start = int(np.searchsorted(self.beats, bars[0] - 1e-6))

    def position(self, t: float) -> float:
        b = self.beats
        i = int(np.clip(np.searchsorted(b, t, "right") - 1, 0, len(b) - 2))
        return i - self.start + (t - b[i]) / (b[i + 1] - b[i])

    def time(self, position: float) -> float:
        b, p = self.beats, position + self.start
        i = int(np.clip(np.floor(p), 0, len(b) - 2))
        return float(b[i] + (p - i) * (b[i + 1] - b[i]))


def track(job: Job) -> tuple[Grid | None, str]:
    """(beats and bars of the song, or None if there are no reliable ones; one line about them)"""
    from .verify import fingerprint
    from .words import reason
    path = job.f("beats.json")
    try:
        key, d = f"{CACHE_VERSION}:{fingerprint(job.f('audio.wav'))}", {}
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("audio") != key:
            log("tracking beats and bars")
            beat, bar = _network(job.f("audio.wav"))
            frames, number, meter = smooth(beat, bar)
            d = {"audio": key, "beats_per_bar": meter,
                 "heard": {"beats": round(agreement(frames, beat), 3), "bars": round(agreement(frames[number == 0], bar), 3)},
                 "beats": [round(int(f) / FPS, 2) for f in frames],
                 "bars": [round(int(f) / FPS, 2) for f in frames[number == 0]]}
            path.write_text(json.dumps(d, indent=1), encoding="utf-8")
        if len(d["beats"]) < 2 or not d["bars"]:
            return None, "no beats found"
        heard = d["heard"]
        if min(heard.values()) < SURE:
            return None, f"beats or bars are unsure (agreement {heard['beats']:.0%} and {heard['bars']:.0%})"
        bpm = 60 / float(np.median(np.diff(d["beats"])))
        return (Grid(d["beats"], d["bars"], d["beats_per_bar"]),
                f"{len(d['beats'])} beats, {d['beats_per_bar']} to a bar, about {bpm:.0f} BPM")
    except Exception as e:  # noqa: BLE001 - beats only refine, they never stop a video
        return None, f"beat tracking failed ({reason(e)})"
