"""Stage: check the official lyrics against the performance and follow the sung structure.

The official lyrics supply the wording; the performance supplies the structure. A cover, an
acoustic or a live version often skips lines, sings a chorus or a phrase more times than written,
or stops early. The rule is: no line on screen that isn't sung, and every sung repeat on screen.

Whisper's transcript of vocals.wav is noisy (roughly one mistake per line, missed stretches,
hums, spoken intros), so it never supplies words. structure.py aligns the official lines to it as
a sequence (skips, repeats and jumps back allowed, each with a cost) and only decides which
official lines are sung, in what order and how many times. A line Whisper did not hear is kept if
the vocal stem is loud and untranscribed where it would go, and dropped otherwise. An earlier
version let the transcript decide the words too: missed stretches deleted sung lines and
mishearings became lyrics. That is not done.

Also:
  * wrong-song guard: if most of the official lyrics' words are never heard, the song was
    probably identified wrong, so stop with a clear message instead of rendering nonsense;
  * report: every structural change (dropped, kept unheard, repeated, reordered) and every place
    where the transcript and the lyrics disagree, for a human to review.

Then words.py looks at every single word (six transcripts, sound models, Jev or rules) and improves
lyrics.txt; if it fails, the result described here stays.

Writes:
  transcript.json      cached Whisper words (text, start, end, probability)
  lyrics.txt           the sung lyrics: official wording, sung order and count
  verify_report.json   match rate, the structure decisions and the list of differences
  verify_report.md     the same, readable
"""
from __future__ import annotations

import json
from difflib import SequenceMatcher

from . import lyrics, structure, words as word_check
from .util import Job, KaraokeError, log

MIN_HEARD = 0.5   # below this share of the lyrics' distinct words heard anywhere: wrong song

norm = structure.norm


def fingerprint(path) -> str:
    """Cheap identity of an audio file: size plus a hash of its first and last MiB."""
    import hashlib
    size = path.stat().st_size
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read())
    return f"{size}:{h.hexdigest()[:16]}"


def transcribe(job: Job, model_name: str) -> list[dict]:
    """Plain transcription of the vocal stem, as in the hand-made videos: no lyrics prompt, VAD on.

    No initial_prompt on purpose: with the lyrics as a prompt, Whisper returned nothing for whole
    30 s windows of singing (Criminal: 0-30 s and 36-61 s).
    """
    cache = job.f("transcript.json")
    audio = fingerprint(job.f("vocals.wav"))
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        # same model and the same vocals.wav: a new trim or separation makes the times wrong
        if data.get("model") == model_name and data.get("mode") == "plain+vad" and data.get("audio") == audio:
            return data["words"]
    import stable_whisper
    import torch

    from .sound import gpu_or_cpu

    def work(device):
        log(f"transcribing vocals with whisper {model_name} on {device}")
        model = stable_whisper.load_model(model_name, device=device)
        torch.manual_seed(0)  # the same recording gives the same words
        return model.transcribe(str(job.f("vocals.wav")), language="en", vad=True,
                                condition_on_previous_text=False, verbose=None)
    result = gpu_or_cpu(work)
    words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)}
             for seg in result.segments for w in seg.words if w.word.strip()]
    cache.write_text(json.dumps({"model": model_name, "mode": "plain+vad", "audio": audio, "words": words}, indent=1),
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
    st = report.get("structure") or {}
    out = ["# Lyrics check", "", "## Sung structure", ""]
    if st.get("applied"):
        out += [f"Official wording, sung order and count: {len(st['lines'])} lines on screen "
                f"from {st['official_lines']} official lines ({st['match']:.0%} of their words heard).", ""]
    else:
        out += ["Official lyrics used as they are.", ""]
    out += [f"- note: {x}" for x in st.get("notes", [])]
    out += [f"- dropped line {d['line'] + 1}: {d['text']} ({d['reason']})" for d in st.get("dropped", [])]
    out += [f"- KEPT UNHEARD line {d['line'] + 1}: {d['text']} ({d['reason']})" for d in st.get("kept_unheard", [])]
    out += [f"- {x}" for x in st.get("changes", [])]
    if not (st.get("notes") or st.get("dropped") or st.get("kept_unheard") or st.get("changes")):
        out += ["- no changes: sung as written"]
    out += ["", "## Differences", "",
            "Where Whisper heard something else than the lyrics. Most entries are Whisper mishearing",
            "the singing (the shown words always come from the official lyrics).", "",
           f"- lyrics' words heard somewhere in the vocals: {report['words_heard']:.0%}",
           f"- lyrics matched in order: {report['in_order_match']:.0%}", "",
           "| time | line | lyrics | heard | confidence |", "|---|---|---|---|---|"]
    for d in report["differences"]:
        p = "" if d["min_prob"] is None else f"{d['min_prob']:.2f}"
        out.append(f"| {d['time']:.1f}s | {d['line'] or ''} | {d['lyrics'][:60]} | {d['heard'][:60]} | {p} |")
    job.f("verify_report.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def sung_structure(job: Job, official: list[str], words: list[dict]) -> dict:
    from .check import loud_mask
    from .util import level_db

    loud, _ = loud_mask(level_db(job.f("vocals.wav")))
    st = structure.build(official, words, loud)
    st["official_lines"] = len(official)
    return st


def stage(job: Job, model_name: str, use_jev: bool = False) -> None:
    if lyrics.is_manual(job):
        log("verify: lyrics came from --lyrics FILE, using them as is")
        job.f("words.json").unlink(missing_ok=True)
        job.methods["words"], job.methods["words_note"] = "given", "words from --lyrics FILE, used as they are"
        return
    official = lyrics.lines(job, "lyrics.official.txt")
    words = transcribe(job, model_name)
    report = compare(official, words)
    report["structure"] = sung_structure(job, official, words)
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

    st = report["structure"]
    job.f("lyrics.txt").write_text("\n".join(st["lines"]) + "\n", encoding="utf-8")
    if st["applied"]:
        what = (f"{len(st['lines'])} lines from {len(official)} official: {len(st['dropped'])} dropped, "
                f"{len(st['kept_unheard'])} kept unheard, {len(st['changes'])} repeats/reorders")
    else:
        what = "official lyrics used as is (" + "; ".join(st["notes"]) + ")"
    log(f"verify: {report['words_heard']:.0%} of the lyrics' words heard, {report['in_order_match']:.0%} in order; "
        f"{what}; details in {job.f('verify_report.md')}")
    if st["applied"] or not st["notes"]:
        word_check.stage(job, words, model_name, use_jev)
    else:
        # the performance could not be followed at all: a finer check has nothing to stand on
        job.f("words.json").unlink(missing_ok=True)
        job.methods["words"], job.methods["words_note"] = "verify", "finer word check skipped: " + "; ".join(st["notes"])
        log(f"words: {job.methods['words_note']}")
