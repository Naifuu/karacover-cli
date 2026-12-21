"""Stage: forced alignment of the lyrics to the isolated vocal stem.

Writes timing.json:
  {"lines": [{"text": "...", "words": [["word", start, end], ...]}, ...]}
Times are seconds on the trimmed timeline (audio.wav / stems).
timing.raw.json keeps the untouched aligner output.
"""
from __future__ import annotations

import json

from . import lyrics
from .util import Job, KaraokeError, log


def stage(job: Job, model_name: str) -> None:
    import stable_whisper
    import torch

    text_lines = lyrics.lines(job)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"aligning {len(text_lines)} lines with whisper {model_name} on {device}")
    model = stable_whisper.load_model(model_name, device=device)
    result = model.align(str(job.f("vocals.wav")), "\n".join(text_lines), language="en", original_split=True)
    words = [w for seg in result.segments for w in seg.words]

    out, i = [], 0
    for line in text_lines:
        toks = line.split()
        chunk = words[i:i + len(toks)]
        i += len(toks)
        if len(chunk) != len(toks):
            raise KaraokeError("aligner returned fewer words than the lyrics contain")
        out.append({"text": line, "words": [[t, round(w.start, 3), round(w.end, 3)] for t, w in zip(toks, chunk)]})
    if i != len(words):
        log(f"WARNING: lyrics have {i} words, aligner returned {len(words)}; mapping may drift")
    data = json.dumps({"lines": out}, indent=1)
    job.f("timing.raw.json").write_text(data, encoding="utf-8")
    job.f("timing.json").write_text(data, encoding="utf-8")


def load(job: Job) -> list[dict]:
    return json.loads(job.f("timing.json").read_text(encoding="utf-8"))["lines"]


def save(job: Job, lines: list[dict]) -> None:
    job.f("timing.json").write_text(json.dumps({"lines": lines}, indent=1), encoding="utf-8")
