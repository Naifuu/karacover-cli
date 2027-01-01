"""Cut off talk, jingles and applause before and after the song (--jev with --trim auto). Runs just before the `verify`
stage does its own work: the stems and the lyrics are there by then, and `verify` begins with the transcript used here.

  1. stretches.py divides the recording where a voice, music or a crowd starts or stops
  2. Jev says for every stretch what it is: the song, talk, a jingle, an audience
  3. sides() takes the cut, or none, that fits these answers best
  4. apply() cuts the audio and the stems; nothing is separated again. `verify` then listens to the cut voice: Whisper
     often misses the first line when talk or a jingle stands before it

Never silent: the log, job.json (methods.cut), `karacover status` and the line "CUT {...}" say what was cut and why.
Without a key, an answer or a model, and where Jev is unsure, only near-silence is cut, as without --jev.
--start and --end always win on their side.
"""
from __future__ import annotations

import collections
import difflib
import json
import math
import os
import random
import re
from pathlib import Path

from . import jev, lyrics, video
from .stretches import QUIET, SPEAKING, divide, has_beat, points, silent
from .util import Job, KaraokeError, duration, log

CERTAIN = .8                         # so sure must Jev be that there is something to cut
AGREED = .7                          # and that the cut is at least this large: cut music is worse than a rest of applause
MOST = 45                            # stretches asked about, from each end
FADE = .3                            # seconds, at a cut end
FILES = ("audio.wav", "vocals.wav", "instrumental.wav")

ABOUT = {
    "goal": "A karaoke video is made from a recording found on a video site. The karaoke video must contain the song, "
            "from its beginning to its end, and nothing else. Around the song, such a recording can have other parts, and "
            "these are cut off at the start and at the end. Nothing is ever cut out of the middle.",
    "why": "If a part that is not the song stays in, people wait, and the program puts lyrics on talk or on a jingle. If a "
           "part of the song is cut off, people lose music or words that they came to sing. Both spoil the video.",
    "the_song_is": "The performance itself, from its first sound to its last: singing with or without instruments, rap, "
                   "speech or shouts that belong to the piece, instrumental parts before, between and after the words, "
                   "short or long, a last chord and its fading.",
    "not_the_song": "What was there before or after the performance: an announcer, a host or the artist talking about the "
                    "song, greetings, thanks, a jingle or theme music of a radio station, a programme or a channel, a "
                    "trailer, applause before or after the performance, silence, sounds of the room.",
    "situation": "Nobody has listened to the recording for you. Programs have divided it into stretches, in order of time. "
                 "A new stretch begins where a voice, music or a crowd starts or stops, or where speech changes to "
                 "singing. Each program can be wrong.",
    "how_to_read_a_stretch": {
        "voice": "what a sound model hears in the voice: speaking or singing. It can take quiet or rough singing for speech "
                 "and the other way round",
        "sounds": "what the sound model hears, from 0 (not there) to 100 (sure)",
        "loudness": "compared with the usual loudness of this recording",
        "beat": "what a beat tracker finds. Few or unsteady beats mean that there is no clear beat",
        "words": "what a speech recogniser wrote, which heard the voice alone. It can mishear, miss words, and write words "
                 "where nobody says any",
        "words_without_a_voice": "words that it wrote at a moment where the separated voice track is silent",
        "published_lyrics": "how many of the written words also stand in the published lyrics, three or more in a row, "
                            "counted by a program, and which numbered lines of `published_lyrics` are heard there. "
                            "Published lyrics can be incomplete"}}
KINDS = {
    "song": "A part of the song: singing with or without instruments, rap, words or shouts that belong to the piece, an "
            "instrumental part before, between or after the words, a last chord and its fading.",
    "song and something else": "Both at once: the performance has begun or is still sounding, and at the same time an "
                               "audience applauds or cheers, or somebody talks over it.",
    "talk": "Only talk: somebody talks, and it does not belong to the song: an announcer, a host, the artist about the "
            "song, a greeting, thanks.",
    "jingle": "A jingle, theme music or trailer of a station, a programme or a channel, with or without a voice.",
    "audience": "Only an audience: applause, cheering or noise of an audience before or after the performance.",
    "other": "Something else that is not the song: sounds of the room, a noise, another piece of music."}
IS_SONG = ("song", "song and something else")


# ---- what Jev gets ---------------------------------------------------------------------------------
def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower().replace("’", "'"))


def _published(S: list[dict], text: list[str]) -> list[str]:
    """For every stretch: how much of what was written there stands in the lyrics, and which lines."""
    L = [(_norm(w), n) for n, line in enumerate(text, 1) for w in line.split() if _norm(w)]
    lyric = [w for w, _ in L]
    k = [(x, i) for i, s in enumerate(S) for w in s["words"] for x in map(_norm, w.split()) if x]
    words = [w for w, _ in k]
    threes = {tuple(lyric[i:i + 3]) for i in range(len(lyric) - 2)}
    hit = {j + d for j in range(len(k) - 2) if tuple(words[j:j + 3]) in threes for d in range(3)}
    need, heard = collections.Counter(n for _, n in L), [collections.Counter() for _ in S]
    for a, b, n in difflib.SequenceMatcher(None, words, lyric, autojunk=False).get_matching_blocks():
        if n >= 2:
            for d in range(n):
                heard[k[a + d][1]][L[b + d][1]] += 1
    return [f"{sum(j in hit for j, (_, x) in enumerate(k) if x == i)} of {sum(x == i for _, x in k)} written words; "
            f"{_lines([n for n, q in sorted(h.items()) if q >= need[n] / 2])}" for i, h in enumerate(heard)]


def _lines(numbers: list[int]) -> str:
    if not numbers:
        return "none of the published lines"
    spans: list[list[int]] = []
    for n in numbers:
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ("line " if len(numbers) == 1 else "lines ") + ", ".join(
        str(a) if a == b else f"{a} to {b}" for a, b in spans)


def _ends(r: dict, i: int) -> str:
    """Does a stretch fade into silence, stop, or run into the next one?"""
    S = r["stretches"]
    s = S[i]
    if i == len(S) - 1:
        return "the recording ends here"
    if not silent(S[i + 1]):
        goes = [k for k in ("music", "voice", "crowd") if s[k] and S[i + 1][k]]
        stops = [k for k in ("music", "voice", "crowd") if s[k] and not S[i + 1][k]]
        return ("the next stretch follows at once"
                + (f"; the {' and the '.join(goes)} {'go' if len(goes) > 1 else 'goes'} on into it" if goes else "")
                + (f"; the {' and the '.join(stops)} {'stop' if len(stops) > 1 else 'stops'}" if stops else ""))

    def step(t):
        return int(round((t - r["start"]) / .05))
    j = i + 1
    while j < len(S) and silent(S[j]):
        j += 1
    pause = (S[j]["start"] if j < len(S) else S[-1]["end"]) - s["end"]
    a = b = step(s["end"])
    while a > step(s["start"]) and r["loud"][a - 1] < s["under_peak"] - 6:
        a -= 1
    return (f"{'it fades out slowly' if (b - a) * .05 >= 1 else 'it stops'}, then {pause:.1f} seconds of silence or faint "
            f"sounds{', then the next stretch' if j < len(S) else ' to the end of the recording'}")


def _loudness(x: float) -> str:
    return next((w for least, w in ((6, "much louder"), (3, "louder"), (-5, "about the same"), (-12, "quieter"),
                                    (-25, "much quieter")) if x > least), "almost silent")


def _voice(s: dict) -> str:
    if not s["voice"]:
        return "nobody"
    if abs(s["talk"] - s["sing"]) < .12:
        return "speaking or singing, unclear which"
    return "speaking" if s["voice"] == SPEAKING else "singing"


def state(r: dict, text: list[str], about: dict) -> dict:
    """text: the published lyrics; about: video.describe()."""
    S, rows = r["stretches"], []
    published = _published(S, text)
    for i, s in enumerate(S):
        row = {"stretch": i + 1, "time": f"{clock(s['start'])} to {clock(s['end'])}",
               "length": f"{s['end'] - s['start']:.1f} seconds", "voice": _voice(s),
               "music": ("yes, heard under the crowd" if s["crowd"] else "yes") if s["music"] else "no",
               "crowd": "yes" if s["crowd"] else "no", "loudness": _loudness(s["level"])}
        if not silent(s):
            row["how_it_ends"] = _ends(r, i)
        row["sounds"] = {k: round(100 * p) for k, p in s["sounds"].items()} or "nothing certain"
        row["beat"] = ("too short to tell" if s["end"] - s["start"] < 4 else "no clear beat" if not has_beat(s) else
                       f"{s['tempo']['bpm']} beats per minute, {'' if s['tempo']['steady'] >= .85 else 'mostly '}steady")
        for key, name in (("words", "words"), ("words_without_voice", "words_without_a_voice")):
            if s[key] or key == "words":
                row[name] = " ".join(s[key]) or "none"
        if row["words"] != "none":
            row["published_lyrics"] = published[i]
        rows.append(row)
    return {"explanation": ABOUT, "video": about, "published_lyrics": {str(n): x for n, x in enumerate(text, 1)},
            "recording": rows}


def questions(r: dict, seed: str) -> dict[str, dict]:
    """One per stretch that is not silent, with the choices in another order for every seed."""
    S, rnd, out = r["stretches"], random.Random(seed), {}
    asked = [i for i, s in enumerate(S) if not silent(s)]
    for i in sorted({*asked[:MOST], *asked[-MOST:]}):
        kinds = list(KINDS.items())
        rnd.shuffle(kinds)
        out[str(i)] = {"type": "choice", "criteria": dict(kinds),
                       "instructions": f"What is stretch {i + 1} of `recording`, from {clock(S[i]['start'])} to "
                                       f"{clock(S[i]['end'])}?"}
    return out


# ---- from the answers to a cut ---------------------------------------------------------------------
def chances(r: dict, song: dict[int, float], side: str) -> dict:
    """song: {stretch: how sure it is the song}. {cut point or None: how likely it is the right one}: everything outside
    is not the song and everything inside, up to the middle of the recording, is."""
    S, middle = r["stretches"], (r["start"] + r["end"]) / 2
    half = [i for i in sorted(song) if ((S[i]["start"] + S[i]["end"]) / 2 < middle) == (side == "start")] or sorted(song)
    fit: dict = {}
    for p in [None, *(p for p in points(r, side) if (p["t"] < middle) == (side == "start"))]:
        total = 0.0
        for i in half:
            q = min(.99, max(.01, song[i]))
            outside = p is not None and (i <= p["a"] if side == "start" else i >= p["b"])
            total += math.log(1 - q if outside else q)
        fit[p["t"] if p else None] = total
    best = max(fit.values())
    whole = sum(math.exp(x - best) for x in fit.values())
    return {t: math.exp(x - best) / whole for t, x in fit.items()}


def sides(r: dict, answers: list[dict[str, dict[str, float]]], want=("start", "end")) -> dict:
    """answers: per request {stretch: {kind: probability}}. {side: {"t": the cut or None, "sure": that there is something
    to cut, "what": the kinds that go}}"""
    each = [{int(i): sum(p[k] for k in IS_SONG) for i, p in a.items()} for a in answers]
    out = {}
    for side in want:
        mean: collections.Counter = collections.Counter()
        for song in each:
            for t, p in chances(r, song, side).items():
                mean[t] += p / len(each)
        sure, t, summed = 1 - mean.pop(None, 0.0), None, 0.0
        if sure >= CERTAIN:
            for x in sorted(mean, reverse=side == "start"):  # the largest cut first
                summed += mean[x]
                if summed >= AGREED:
                    t = x
                    break
        what = []
        if t is not None:
            p = next(p for p in points(r, side) if p["t"] == t)
            for i in sorted(map(int, answers[0])):
                if i <= p["a"] if side == "start" else i >= p["b"]:
                    kind = max(KINDS, key=lambda k: sum(a[str(i)][k] for a in answers))
                    kind = {"song": "other", "song and something else": "audience"}.get(kind, kind)
                    if kind not in what:
                        what.append(kind)
        out[side] = {"t": t, "sure": round(sure, 2), "what": what}
    return out


# ---- the job ---------------------------------------------------------------------------------------
def _hear(job: Job, words: list[dict]) -> dict:
    """The recording as stretches."""
    import librosa

    from . import beats, listen
    waves = {k: librosa.load(str(job.f(f)), sr=listen.SR)[0]
             for k, f in zip(("mix", "voice", "inst"), FILES)}
    sounds = listen.hear(waves)
    return divide(waves, sounds, listen.names(), beats._network(job.f("audio.wav"))[0], words, job.start)


def _words(job: Job, model_name: str) -> list[dict]:
    """The transcript of the voice that `verify` begins with. Without singing, or with the lyrics of another song, there
    is nothing to go by; `verify` then says so itself."""
    from . import verify
    first = verify.transcribe(job, model_name)
    if not any(_norm(w["w"]) for w in first) or not lyrics.is_manual(job) and verify.compare(
            lyrics.lines(job, "lyrics.official.txt"), first)["words_heard"] < verify.MIN_HEARD:
        raise KaraokeError("no singing that fits the lyrics was heard")
    return first


def apply(job: Job, start: float | None, end: float | None) -> None:
    """Cut the working files to start..end (source time; None: that side stays). The source video is not touched: the
    render reads it from job.start to job.end. Everything measured on the longer files (transcripts, beats) carries their
    fingerprint and is made again."""
    import numpy as np
    import soundfile
    new = job.start if start is None else round(start * job.fps) / job.fps   # a whole picture, as in prepare
    for name in FILES:
        info = soundfile.info(str(job.f(name)))
        kind = {"PCM_16": "int16", "FLOAT": "float32"}.get(info.subtype, "float64")
        y, sr = soundfile.read(str(job.f(name)), dtype=kind, always_2d=True)
        y = y[round((new - job.start) * sr):None if end is None else round((end - job.start) * sr)]
        if end is not None:
            n = min(len(y), round(FADE * sr))
            fading = y[len(y) - n:] * np.linspace(1, 0, n)[:, None]
            y = np.concatenate([y[:len(y) - n], fading.astype(y.dtype)])
        soundfile.write(str(job.f(name + ".part")), y, sr, subtype=info.subtype, format="WAV")
    done = job.done
    job.done = [s for s in done if s == "download"]          # stopped half way, the files would not fit each other:
    job.save()                                               # the next run then starts again from `prepare`
    for name in FILES:
        os.replace(job.f(name + ".part"), job.f(name))
    job.start, job.end = new, job.end if end is None else end
    job.beat = job.beat_steady = None
    job.done = done
    job.save()


def describe(cut: dict) -> list[str]:
    """For people: what was cut, one line per side, or why not."""
    names = {"audience": "applause or audience"}
    out = [f"{clock(c['from'])}-{clock(c['to'])}: {' and '.join(names.get(w, w) for w in c['what']) or 'not the song'}"
           for c in cut.get("cut", [])]
    return out + ([cut["note"]] if cut.get("note") else []) or ["nothing: no talk, jingle or applause around the song"]


def line(job: Job) -> str | None:
    """The machine-readable line for callers (the bot)."""
    return "CUT " + json.dumps(job.methods["cut"], ensure_ascii=False) if "cut" in job.methods else None


def stage(job: Job, model_name: str) -> None:
    """Decide and cut. A cut that was made stays until `prepare` runs again."""
    if job.methods.get("cut", {}).get("cut"):
        return
    given = job.methods.get("given") or {}
    want = [s for s in ("start", "end") if given.get(s) is None]
    total = duration(job.f("source.mkv"))
    cut = {"start": 0.0, "end": 0.0, "duration": round(total, 2),
           **{f"{s}_by": "silence" if s in want else "user" for s in ("start", "end")}, "cut": [], "note": ""}
    key = jev.api_key()
    if want and not key:
        cut["note"] = f"only silence was cut: Jev skipped, no {jev.KEY}"
    elif want:
        try:
            r = _hear(job, _words(job, model_name))
            about = state(r, lyrics.lines(job, "lyrics.txt" if lyrics.is_manual(job) else "lyrics.official.txt"),
                          video.of(job))
            answers = jev.ask_all(about, [questions(r, f"{job.video_id}{n}") for n in range(jev.ANSWERS)], key)
            found = sides(r, answers, want)
            job.f("cut.json").write_text(json.dumps({"stretches": r["stretches"], "answers": answers, "found": found},
                                                    ensure_ascii=False), encoding="utf-8")
            t = {s: found[s]["t"] if s in found else None for s in ("start", "end")}
            if any(x is not None for x in t.values()):
                apply(job, t["start"], t["end"])
            for s, x in t.items():
                if x is not None:
                    a, b = (0.0, job.start) if s == "start" else (job.end, total)
                    cut[f"{s}_by"] = "jev"
                    cut["cut"].append({"from": round(a, 2), "to": round(b, 2), "what": found[s]["what"]})
            unsure = [s for s in want if t[s] is None and found[s]["sure"] >= .2]
            if unsure:
                cut["note"] = f"unsure about the {' and the '.join(unsure)}, so only silence was cut there"
        except Exception as e:  # noqa: BLE001 - never lose the video over an optional service
            if "prepare" not in job.done:                    # it failed while the files were being replaced
                raise KaraokeError(f"cutting the audio failed ({type(e).__name__}: {e}); run again") from e
            from .words import reason
            why = f"Jev failed ({e})" if isinstance(e, jev.JevError) else str(e) if isinstance(e, KaraokeError) else reason(e)
            cut["note"] = f"only silence was cut: {why}"
    cut["start"], cut["end"] = round(job.start, 2), round(total if job.end is None else job.end, 2)
    job.methods["cut"] = cut
    job.save()
    for x in describe(cut):
        log(f"cut: {x}")
    if cut["cut"]:
        log(f"cut: the video goes from {clock(cut['start'])} to {clock(cut['end'])} of the source")
