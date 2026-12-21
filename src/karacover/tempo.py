"""Beat period estimate (spectral flux + autocorrelation). Used for count-in bounces."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import load_mono


def beat_period(path: Path, lo_bpm: float = 75, hi_bpm: float = 180) -> float:
    sr, hop, win = 11025, 110, 1024
    a = load_mono(path, sr)
    frames = np.lib.stride_tricks.sliding_window_view(a, win)[::hop] * np.hanning(win)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    flux = np.maximum(np.diff(np.log1p(mag), axis=0), 0).sum(axis=1)
    flux -= flux.mean()
    ac = np.correlate(flux, flux, "full")[len(flux) - 1:]
    lags = np.arange(len(ac)) * hop / sr
    ok = (lags > 60 / hi_bpm) & (lags < 60 / lo_bpm)
    return float(lags[ok][np.argmax(ac[ok])])
