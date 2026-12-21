"""Stage: check the official lyrics against the performance. The lyrics are never rewritten.

The official lyrics are the backbone: they go on screen as fetched (cleaned by the lyrics stage).
Whisper's transcript of vocals.wav is only a second opinion, the way the hand-made videos used it.
Transcribing singing is noisy (roughly one mistake per line), so the transcript can show *where to
look*, but it must not decide what is shown. An earlier version let it decide: missed stretches
deleted sung lines and mishearings became lyrics.

What this stage does with the transcript:
  * wrong-song guard: if most of the official lyrics' words are never heard, the song was
    probably identified wrong, so stop with a clear message instead of rendering nonsense;
  * report: every place where the transcript and the lyrics disagree, for a human to review.

Unsung words that end up in the lyrics are handled after alignment by the check stage
(squeezed or silent words are flagged there).

Writes:
  transcript.json      cached Whisper words (text, start, end, probability)
  lyrics.txt           the official lyrics, unchanged
  verify_report.json   match rate and the list of differences
  verify_report.md     the same, readable
"""
from __future__ import annotations

import json
import re
import shutil
import unicodedata
from difflib import SequenceMatcher

from . import lyrics
from .util import Job, KaraokeError, log

MIN_HEARD = 0.5   # below this share of the lyrics' distinct words heard anywhere: wrong song

SAME = {"ok": "okay", "cause": "because", "cuz": "because", "coz": "because", "till": "until",
        "til": "until", "em": "them", "ya": "you", "yea": "yeah", "alright": "allright"}


def norm(word: str) -> str:
    """Comparison key for one word: case, accents, punctuation and common spellings ignored."""
    w = unicodedata.normalize("NFKD", word.lower().replace("&", "and"))
    w = re.sub(r"[\W_]", "", "".join(c for c in w if not unicodedata.combining(c)))
    w = SAME.get(w, w)
    return w[:-1] if len(w) > 4 and w.endswith("ing") else w  # nothin' == nothing


def transcribe(job: Job, model_name: str) -> list[dict]:
    """Plain transcription of the vocal stem, as in the hand-made videos: no lyrics prompt, VAD on.

    No initial_prompt on purpose: with the lyrics as a prompt, Whisper returned nothing for whole
    30 s windows of singing (Criminal: 0-30 s and 36-61 s).
    """
    cache = job.f("transcript.json")
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("model") == model_name and data.get("mode") == "plain+vad":
            return data["words"]
    import stable_whisper
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"transcribing vocals with whisper {model_name} on {device}")
    model = stable_whisper.load_model(model_name, device=device)
    result = model.transcribe(str(job.f("vocals.wav")), language="en", vad=True,
                              condition_on_previous_text=False, verbose=None)
    words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)}
             for seg in result.segments for w in seg.words if w.word.strip()]
    cache.write_text(json.dumps({"model": model_name, "mode": "plain+vad", "words": words}, indent=1),
                     encoding="utf-8")
    return words


def compare(official_lines: list[str], words: list[dict]) -> dict:
    """Report only. Pure function: no files, no Whisper."""
    off = [(li, t) for li, line in enumerate(official_lines, 1) for t in line.split() if norm(t)]
    heard = [w for w in words if norm(w["w"])]
    if not heard:
        raise KaraokeError("the vocal transcript is empty: no singing found in vocals.wav")
    a, b = [norm(t) for _, t in off], [norm(w["w"]) for w in heard]

    # wrong-song guard: order-free, so missed stretches and repeated choruses don't skew it
    vocab = {k for k in a if len(k) >= 3}
    heard_share = len(vocab & set(b)) / max(len(vocab), 1)

    diffs = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        sung = heard[j1:j2]
        t = sung[0]["s"] if sung else (heard[j1]["s"] if j1 < len(heard) else heard[-1]["e"])
        diffs.append({"time": t, "line": off[i1][0] if i1 < len(off) else None,
                      "lyrics": " ".join(x for _, x in off[i1:i2]), "heard": " ".join(w["w"] for w in sung),
                      "min_prob": min((w["p"] for w in sung), default=None)})
    matched = sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return {"words_heard": round(heard_share, 3), "in_order_match": round(matched / max(len(a), 1), 3),
            "differences": diffs}


def write_md(job: Job, report: dict) -> None:
    out = ["# Lyrics check", "",
           "The official lyrics are used as they are. This lists where Whisper heard something else.",
           "Most entries are Whisper mishearing the singing; a line that is really not sung shows up",
           "again in check_report.md as squeezed or silent words.", "",
           f"- lyrics' words heard somewhere in the vocals: {report['words_heard']:.0%}",
           f"- lyrics matched in order: {report['in_order_match']:.0%}", "",
           "| time | line | lyrics | heard | confidence |", "|---|---|---|---|---|"]
    for d in report["differences"]:
        p = "" if d["min_prob"] is None else f"{d['min_prob']:.2f}"
        out.append(f"| {d['time']:.1f}s | {d['line'] or ''} | {d['lyrics'][:60]} | {d['heard'][:60]} | {p} |")
    job.f("verify_report.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def stage(job: Job, model_name: str) -> None:
    if lyrics.is_manual(job):
        log("verify: lyrics came from --lyrics FILE, using them as is")
        return
    official = lyrics.lines(job, "lyrics.official.txt")
    report = compare(official, transcribe(job, model_name))
    song = json.loads(job.f("song.json").read_text(encoding="utf-8")) if job.f("song.json").exists() else {}
    report = {"song": {k: song.get(k) for k in ("artist", "title", "version", "performer", "lyrics_source")},
              **report}
    job.f("verify_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(job, report)

    if report["words_heard"] < MIN_HEARD:
        src = (song.get("lyrics_source") or {}).get("url", "?")
        raise KaraokeError(
            f"the lyrics do not match the vocals: only {report['words_heard']:.0%} of their words are heard. "
            f"The song was probably identified wrong ('{song.get('artist')} - {song.get('title')}', "
            f"lyrics from {src}). Rerun with --artist/--title, or pass --lyrics FILE. "
            f"Details: {job.f('verify_report.md')}")

    shutil.copyfile(job.f("lyrics.official.txt"), job.f("lyrics.txt"))
    log(f"verify: {report['words_heard']:.0%} of the lyrics' words heard, {report['in_order_match']:.0%} in order; "
        f"lyrics used as is, {len(report['differences'])} differences listed in {job.f('verify_report.md')}")
