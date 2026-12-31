"""What the aligners and the word check measure on the vocal stem.

  stem16k()    the stem at 16 kHz, brought to a fixed level: the thresholds below are absolute dB values
  loudness()   RMS in dB, every 10 ms
  notes()      runs of steady pitch (pYIN)
  Letters      letter probabilities of a CTC speech model; "mms" (MMS_FA) or "w2v2" (wav2vec2 large 960h)

Everything here is deterministic. `Sound` bundles it for one stem and caches it in the job folder.
"""
from __future__ import annotations

import gc
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .util import log

SR = 16000
REF_LEVEL = -17.10      # median level (dB) of the sung parts that the thresholds assume
CHUNK, CONTEXT = 30 * SR, 2 * SR
CACHE_VERSION = 1


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def only_free_memory():
    """Keep to the GPU memory that is free now. Windows would otherwise move the rest to normal memory, and
    the work would crawl instead of failing over to a lighter method."""
    import torch
    if not torch.cuda.is_available():
        yield
        return
    free_gpu()
    free, total = torch.cuda.mem_get_info()
    share = (free + torch.cuda.memory_reserved()) / total
    torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.01, share)))
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        free_gpu()


def gpu_or_cpu(work):
    """work(device), on the GPU if it has room for it, otherwise on the processor: slow, but it gets done."""
    import torch
    if device() == "cuda":
        try:
            with only_free_memory():
                return work("cuda")
        except torch.OutOfMemoryError:
            log("too little free GPU memory, using the processor (slow)")
        free_gpu()                                           # outside of except: the error holds on to the memory
    return work("cpu")


def loudness(y: np.ndarray) -> np.ndarray:
    import librosa
    return 20 * np.log10(librosa.feature.rms(y=y, frame_length=640, hop_length=160)[0] + 1e-9)


def stem16k(path: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    db = loudness(y)
    sung = db[db > -50]
    if not len(sung):
        raise ValueError("the vocal stem is silent")
    gain = round(REF_LEVEL - float(np.median(sung)), 1)
    return np.asarray(y * 10 ** (gain / 20), dtype=np.float32)


def pitch(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(f0 in Hz, voiced flag), every 10 ms."""
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=SR, frame_length=1024, hop_length=160)
    return f0, np.asarray(voiced, bool)


def notes(y: np.ndarray, f0: np.ndarray, voiced: np.ndarray) -> list[list[float]]:
    """[start, end, MIDI pitch] of every run of steady pitch of at least 50 ms."""
    import librosa
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0] + 1e-9)
    n = min(len(f0), len(db))
    midi = librosa.hz_to_midi(f0[:n])
    on = voiced[:n] & (db[:n] > -45)
    runs, s = [], None
    for i in range(n):
        if on[i] and s is not None and abs(midi[i] - np.nanmedian(midi[max(s, i - 50):i])) > 0.8:
            runs.append((s, i))
            s = i
        elif on[i] and s is None:
            s = i
        elif not on[i] and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, n))
    return [[a / 100, b / 100, float(np.nanmedian(midi[a:b]))] for a, b in runs if b - a >= 5]


class Letters:
    """Log-probabilities of letters per frame. index: lower-case letter -> column; 0 is 'no letter'."""

    def __init__(self, logp, seconds: float, index: dict[str, int]):
        import torch
        self.logp = torch.as_tensor(logp)
        self.fps = self.logp.shape[0] / seconds
        self.index = index

    def ids(self, word: str) -> list[int]:
        import re
        return [self.index[c] for c in re.sub(r"[^a-z']", "", word.lower().replace("’", "'")) if c in self.index]

    def reading(self) -> list[tuple[float, str]]:
        """What the model spells without knowing the lyrics: (time, letter)."""
        best = self.logp.argmax(-1).numpy()
        name = {i: c for c, i in self.index.items()}
        return [(k / self.fps, name[x]) for k, x in enumerate(best)
                if x != 0 and (k == 0 or best[k - 1] != x) and len(name[x]) == 1 and name[x].isalpha()]


def _letters(y: np.ndarray, which: str) -> tuple[np.ndarray, dict[str, int]]:
    import torch
    import torchaudio
    dev = device()
    if which == "mms":
        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False)
        index = bundle.get_dict(star=None)
    else:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H
        model = bundle.get_model()
        index = {c.lower(): i for i, c in enumerate(bundle.get_labels())}
    model = model.to(dev).eval()
    wav, out = torch.from_numpy(y), []
    with torch.inference_mode():
        for s in range(0, len(wav), CHUNK):
            a, b = max(0, s - CONTEXT), min(len(wav), s + CHUNK + CONTEXT)
            e, _ = model(wav[a:b].unsqueeze(0).to(dev))
            e = torch.log_softmax(e, -1)[0].cpu()
            fps = e.shape[0] / ((b - a) / SR)
            i0 = int(round((s - a) / SR * fps))
            out.append(e[i0:i0 + int(round(min(CHUNK, len(wav) - s) / SR * fps))])
    del model
    free_gpu()
    return torch.cat(out).numpy(), index


class Sound:
    """Everything measured on one vocal stem. With `cache`, the results are kept in that .npz file."""

    def __init__(self, vocals: Path, cache: Path | None = None, key: str = ""):
        key = f"{CACHE_VERSION}:{key}"
        z = None
        if cache is not None and cache.exists():
            with np.load(cache, allow_pickle=False) as f:
                if str(f["key"]) == key:
                    z = {k: f[k] for k in f.files}
        if z is None:
            y = stem16k(vocals)
            f0, voiced = pitch(y)
            z = {"key": np.array(key), "seconds": np.array(len(y) / SR), "db": loudness(y), "voiced": voiced,
                 "notes": np.array(json.dumps(notes(y, f0, voiced)))}
            for which in ("mms", "w2v2"):
                logp, index = _letters(y, which)
                z[which], z[which + "_index"] = logp, np.array(json.dumps(index))
            if cache is not None:
                np.savez(cache, **z)
        self.seconds = float(z["seconds"])
        self.db, self.voiced = z["db"], z["voiced"]
        self.notes = json.loads(str(z["notes"]))
        self.letters = {w: Letters(z[w], self.seconds, json.loads(str(z[w + "_index"]))) for w in ("mms", "w2v2")}
