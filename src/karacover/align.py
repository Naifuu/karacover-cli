"""Stage: time every word on the isolated vocal stem.

Three methods; each one that fails hands over to the next, so there is always a timing:
  singing    a model trained on singing (experimental, --timing singing)     singing.py
  standard   section by section with letter models (default)                 standard.py
  whisper    stable-ts forced alignment of the whole text (the old way)

Writes timing.json:
  {"method": "standard", "lines": [{"text": "...", "words": [{"w": "word", "start": s, "end": e,
                                     "syllables": [{"s": "syl", "start": s, "end": e}, ...]}, ...]}, ...]}
"syllables" is left out for short words. The older form of a word, ["word", start, end], is read as well.
Times are seconds on the trimmed timeline (audio.wav / stems).
timing.raw.json keeps the untouched aligner output.
"""
from __future__ import annotations

import json

from . import lyrics, words
from .util import Job, KaraokeError, log


def _whisper(job: Job, model_name: str) -> list[dict]:
    import stable_whisper

    from .sound import gpu_or_cpu
    text_lines = lyrics.lines(job)

    def work(device):
        log(f"aligning {len(text_lines)} lines with whisper {model_name} on {device}")
        model = stable_whisper.load_model(model_name, device=device)
        return model.align(str(job.f("vocals.wav")), "\n".join(text_lines), language="en", original_split=True)
    result = gpu_or_cpu(work)
    found = [w for seg in result.segments for w in seg.words]

    out, i = [], 0
    for line in text_lines:
        toks = line.split()
        chunk = found[i:i + len(toks)]
        i += len(toks)
        if len(chunk) != len(toks):
            raise KaraokeError("aligner returned fewer words than the lyrics contain")
        out.append({"text": line, "words": [{"w": t, "start": round(w.start, 3), "end": round(w.end, 3)}
                                            for t, w in zip(toks, chunk)]})
    if i != len(found):
        log(f"WARNING: lyrics have {i} words, aligner returned {len(found)}; mapping may drift")
    return out


def _standard(job: Job, verify_model: str) -> tuple[list[dict], dict]:
    """(timing, what the singing timing needs)"""
    from . import standard
    from .verify import transcribe
    transcript = transcribe(job, verify_model)
    sound = words.sound_of(job)
    checked = words.load(job)
    if checked:
        sung = {"lines": checked["lines"], "fixed": True,
                "transcript": checked["transcript"]}
    else:                                                    # own lyrics, or words that were not checked
        sung = standard.fixed([l.split() for l in lyrics.lines(job)], transcript, sound)
    out = standard.align(sung, sound, standard.sections(sound.db, sound.notes, transcript))
    return out, {"lines": sung["lines"], "transcript": transcript, "standard": checked["draft"] if checked else out}


def _singing(job: Job, given: dict) -> list[dict]:
    from . import beats, singing
    given = given["lines"], given["standard"], given["transcript"], words.singing_of(job)
    grid, about = beats.track(job)
    out, moved = None, []
    if grid is not None:
        try:
            out, moved = singing.align(*given, grid)
            about += f"; {len(moved)} start{'' if len(moved) == 1 else 's'} moved"
        except Exception as e:  # noqa: BLE001 - the check only refines
            about = f"the check failed ({words.reason(e)})"
    if out is None:
        about = f"not checked, the timing stays as it is: {about}"
        out, _ = singing.align(*given)
    moved = [f"'{m['word']}' {m['old']:.2f} -> {m['new']:.2f}: the repeats of this line put it at {m['expected']:.2f}, "
             "and the sound has it there" for m in moved]
    job.bars = {"note": about, "moved": moved}
    log(f"bars: {about}")
    for m in moved:
        log(f"  {m}")
    return out


def stage(job: Job, model_name: str, timing: str = "standard", verify_model: str = "medium.en") -> None:
    from .sound import only_free_memory
    out, name, notes = None, "whisper", []
    job.bars = {}
    try:
        with only_free_memory():
            out, given = _standard(job, verify_model)
        name = "standard"
    except Exception as e:  # noqa: BLE001 - never lose the video over the timing
        notes.append(f"{timing} timing failed ({words.reason(e)}); using plain whisper alignment")
    if out and timing == "singing":
        try:
            with only_free_memory():
                out, name = _singing(job, given), "singing"
        except Exception as e:  # noqa: BLE001
            notes.append(f"singing timing failed ({words.reason(e)}); using the standard timing")
    if out is None:
        out = _whisper(job, model_name)
    note = "; ".join(notes) or f"{name} timing"
    log(f"timing: {note}")
    job.methods["timing"], job.methods["timing_note"] = name, note
    job.save()
    data = json.dumps({"method": name, "lines": out}, indent=1, default=float)
    job.f("timing.raw.json").write_text(data, encoding="utf-8")
    job.f("timing.json").write_text(data, encoding="utf-8")


def as_dict(w) -> dict:
    return {"w": w[0], "start": w[1], "end": w[2]} if isinstance(w, list) else w


def load(job: Job) -> list[dict]:
    lines = json.loads(job.f("timing.json").read_text(encoding="utf-8"))["lines"]
    return [{**l, "words": [as_dict(w) for w in l["words"]]} for l in lines]


def method(job: Job) -> str:
    return json.loads(job.f("timing.json").read_text(encoding="utf-8")).get("method", "whisper")


def save(job: Job, lines: list[dict]) -> None:
    data = {"method": method(job), "lines": lines}
    job.f("timing.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
