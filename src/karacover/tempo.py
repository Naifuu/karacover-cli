"""Beat period estimate (spectral flux + autocorrelation). Used to pace the lead-in marker."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import load_mono

PARTS = 6             # the song is cut into this many parts ...
AGREE = 5             # ... and this many must give the same beat
SAME = 0.04           # within 4 %


def _flux(a: np.ndarray, hop: int = 110, win: int = 1024) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(a, win)[::hop] * np.hanning(win)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    return np.maximum(np.diff(np.log1p(mag), axis=0), 0).sum(axis=1)


def _period(flux: np.ndarray, dt: float, lo_bpm: float, hi_bpm: float) -> float:
    flux = flux - flux.mean()
    ac = np.correlate(flux, flux, "full")[len(flux) - 1:]
    lags = np.arange(len(ac)) * dt
    ok = (lags > 60 / hi_bpm) & (lags < 60 / lo_bpm)
    return float(lags[ok][np.argmax(ac[ok])]) if ok.any() else 0.0


def estimate(path: Path, lo_bpm: float = 75, hi_bpm: float = 180) -> tuple[float, bool]:
    """(beat period in seconds, is it steady: do the parts of the song agree on it?)"""
    sr, hop = 11025, 110
    flux = _flux(load_mono(path, sr), hop)
    whole = _period(flux, hop / sr, lo_bpm, hi_bpm)
    size = len(flux) // PARTS
    parts = [_period(flux[k * size:(k + 1) * size], hop / sr, lo_bpm, hi_bpm) for k in range(PARTS)]
    return whole, sum(abs(p - whole) <= SAME * whole for p in parts) >= AGREE


def beat_period(path: Path, lo_bpm: float = 75, hi_bpm: float = 180) -> float:
    return estimate(path, lo_bpm, hi_bpm)[0]
