"""Which words are really sung: the published lyrics checked word by word against the recording.

  heard      six transcripts (three Whisper models, each on the vocal stem and on the full mix) made into
             one (heard.py), because each of them misses other words and sometimes whole lines
  draft      standard.follow() lays the published lyrics along it, with a first timing. A line that the
             verify stage has and the draft lost comes back if something is sung there
  repairs    a line of the draft that lies over other words goes (unlisted.py), a published line that the
             transcripts heard and the draft lacks comes back (lost.py), and words that no line explains
             become a new line (unlisted.py)
  evidence   the transcripts, two letter models and the singing model, for every word (evidence.py, facts.py)
  decision   rules on these facts (facts.rules); with --jev and a key, Jev then checks
             the text with the whole picture in view (context.py, jev.py)

If anything here fails, the lyrics of the verify stage stay as they are.

Writes words.json: the sung lines with their rough times, the timing of the draft, what was changed and
which method decided. evidence.json holds what it was decided on; transcripts.json, sound.npz and sing.npz
are caches.

  python -m karacover.words evidence.json [--jev]     only the decision, from a saved evidence.json
"""
from __future__ import annotations

import difflib
import json

import numpy as np

from . import context, evidence, facts, heard, jev, lost, lyrics, singmodel, standard, unlisted, video
from .structure import is_vocable_line
from .sound import Sound, device, free_gpu, only_free_memory
from .util import Job, level_db, log

MODELS = ("medium.en", "large-v3-turbo", "large-v3")
FAR = 3.0                            # seconds: an added word further from its line does not belong to it


def reason(e: BaseException) -> str:
    """One short line for the log and the reports."""
    text = str(e).strip().splitlines()
    name = "out of GPU memory" if type(e).__name__ == "OutOfMemoryError" else type(e).__name__
    if "://" in str(e) or "HTTPSConnection" in str(e):
        return f"download failed ({name})"
    return name if name.startswith("out of") or not text else f"{name}: {text[0][:160]}"


def sound_of(job: Job) -> Sound:
    from .verify import fingerprint
    return Sound(job.f("vocals.wav"), job.f("sound.npz"), fingerprint(job.f("vocals.wav")))


def singing_of(job: Job) -> list[dict]:
    from .verify import fingerprint
    return singmodel.measure(job.f("vocals.wav"), job.f("sing.npz"), fingerprint(job.f("vocals.wav")))


def transcripts(job: Job, first_model: str, first: list[dict]) -> dict[str, list[dict]]:
    """The six transcripts; the one of the verify stage is used again if it fits."""
    from .verify import fingerprint
    files = {"stem": job.f("vocals.wav"), "mix": job.f("audio.wav")}
    cache, key = job.f("transcripts.json"), [fingerprint(p) for p in files.values()]
    done: dict = {}
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("audio") == key:
            done = data["transcripts"]
    if first_model == MODELS[0]:
        done[f"{MODELS[0]}/stem"] = first
    import stable_whisper
    import torch
    for name in MODELS:
        todo = [k for k in files if f"{name}/{k}" not in done]
        if not todo:
            continue
        log(f"transcribing with whisper {name} ({' and '.join(todo)})")
        model = stable_whisper.load_model(name, device=device())
        for k in todo:
            torch.manual_seed(0)
            r = model.transcribe(str(files[k]), word_timestamps=True, condition_on_previous_text=False, language="en",
                                 vad=k == "stem", verbose=None)
            done[f"{name}/{k}"] = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3),
                                    "p": round(w.probability, 3)} for g in r.segments for w in g.words]
        del model
        free_gpu()
        cache.write_text(json.dumps({"audio": key, "transcripts": done}), encoding="utf-8")
    return {f"{m}/{k}": done[f"{m}/{k}"] for m in MODELS for k in files}


def final_words(ev: dict, out: set[str], add: set[str]) -> list[dict]:
    """The sung words in order, each with its line in ev; "id": only for the published ones."""
    by: dict = {}
    for c in ev["extra"]:
        if c["id"] in add:
            by.setdefault(c["after"], []).append(c)
    seq = sorted(by.get("w-1", []), key=lambda c: c["s"])
    for w in ev["words"]:
        if w["id"] not in out:
            seq.append(w)
        seq += sorted(by.get(w["id"], []), key=lambda c: c["s"])
    at = facts.Context(ev)
    start = lambda w: at.R[at.pos[w["id"]]][1]  # noqa: E731
    rows = []
    for i, h in enumerate(seq):
        if h["id"] in at.pos:
            rows.append({"id": h["id"], "w": h["w"], "s": h["s"], "e": h["t"][1], "line": h["line"]})
            continue
        # an added word after the last word of a line opens the next line, unless it follows closely
        nx = next((x for x in seq[i + 1:] if x["id"] in at.pos), None)
        pv = next((x for x in reversed(seq[:i]) if x["id"] in at.pos), None)
        opens = nx and (pv is None or nx["line"] == pv["line"] or start(nx) - h["s"] < h["s"] - start(pv) + 1.2)
        rows.append({"w": h["w"].strip(), "s": h["s"], "e": h["e"], "line": (nx if opens else pv or nx or h)["line"]})
    return rows


def places(draft: dict, ev: dict) -> dict[str, tuple[int, int]]:
    """Where the published words of the evidence stand in the draft: id -> (line, word). The evidence leaves out
    ad-lib lines and the words that follow() added, so its line numbers are not those of the draft."""
    lines: dict[int, list[dict]] = {}
    for w in ev["words"]:
        lines.setdefault(w["line"], []).append(w)
    found, li = {}, -1
    for ws in lines.values():
        for n in range(li + 1, len(draft["lines"])):
            own, at = draft["lines"][n]["words"], []
            for w in ws:                                     # its words, in order
                k = next((k for k in range(at[-1] + 1 if at else 0, len(own))
                          if own[k]["w"] == w.get("published", w["w"]) and not own[k].get("adlib")), None)
                if k is None:
                    break
                at.append(k)
            if len(at) == len(ws):
                li = n
                found.update({w["id"]: (n, k) for w, k in zip(ws, at)})
                break
    return found


def lay_out(draft: dict, timed: list[list], final: list[dict], at: dict[str, tuple[int, int]]) -> tuple[list[dict], list[str]]:
    """The final words in the lines of the draft, and what changed. A whole line of the draft never goes.
    at: places() of the published words."""
    sung = {at[f["id"]]: f for f in final if f.get("id") in at}
    line_of = {f["line"]: at[f["id"]][0] for f in final if f.get("id") in at}
    first = {li: min(k for l, k in sung if l == li) for li, _ in sung}
    adlibs = [(li, facts.norm(w["w"])) for li, l in enumerate(draft["lines"]) for w in l["words"] if w.get("adlib")]
    more: dict[tuple[int, int], list[dict]] = {}             # (line, word) -> added words behind it
    last, then = None, [at[f["id"]][0] if f.get("id") in at else None for f in final]
    for n, f in enumerate(final):
        if f.get("id") in at:
            last = at[f["id"]]
            continue
        if f["line"] not in line_of:
            continue
        after = next((li for li in then[n:] if li is not None), len(draft["lines"]))
        shown = next((a for a in adlibs if (last[0] if last else -1) < a[0] < after and a[1] == facts.norm(f["w"])), None)
        if shown:                                            # an ad-lib line between the two has it already
            adlibs.remove(shown)
            continue
        li = line_of[f["line"]]
        own = [w["t"] or [x["start"], x["end"]] for k, (w, x) in enumerate(zip(draft["lines"][li]["words"], timed[li]))
               if (li, k) in sung and (w["t"] or x)]
        if own and min(max(a - f["e"], f["s"] - b) for a, b in own) > FAR:
            continue                                         # talk, or a line of its own: see unlisted.py
        more.setdefault(last if last and last[0] == li else (li, first[li] - 1), []).append(f)
    # words that follow() added already stay, if the decision added them too: {(line, word): its word}
    own, known = set(at.values()), {}
    for li, (l, t) in enumerate(zip(draft["lines"], timed)):
        for k, (w, x) in enumerate(zip(l["words"], t)):
            if x and (li, k) not in own and not w.get("adlib"):
                known[li, k] = next((f for f in more.get((li, k - 1), []) if facts.norm(f["w"]) == facts.norm(w["w"])), None)
    for (li, k), f in known.items():
        if f:
            f["draft"] = draft["lines"][li]["words"][k]
    lines, changes = [], []

    def new(f):
        if f.get("draft"):
            return f["draft"]
        changes.append(f"sung as well: '{f['w']}' at {f['s']:.1f}s")
        return {"w": f["w"], "t": [f["s"], max(f["e"], f["s"])], "ti": None, "added": True}

    for li, (l, t) in enumerate(zip(draft["lines"], timed)):
        whole = not any((li, k) in sung for k in range(len(l["words"])))
        ws = [new(f) for f in more.get((li, -1), [])]
        for k, (w, x) in enumerate(zip(l["words"], t)):
            f, behind = sung.get((li, k)), more.get((li, k), [])
            if f and x:
                ws.append(w)
                if f["w"] != w["w"]:
                    ws[-1] = {**w, "w": f["w"]}
                    changes.append(f"'{w['w']}' is sung as '{f['w']}' at {f['s']:.1f}s")
            elif f:
                ws.append(new(f))                            # the timing had left it out
            elif x and (whole or w.get("adlib")):            # an ad-lib: most transcripts wrote it, that is enough
                ws.append(w)
            elif x and not known.get((li, k)):
                changes.append(f"not sung: '{w['w']}'" + (f" at {w['t'][0]:.1f}s" if w["t"] else ""))
            ws += [new(q) for q in behind]
        if ws:
            lines.append({"text": " ".join(w["w"] for w in ws), "words": ws})
    return lines, changes


def _bulk(line: dict) -> list[list[float]]:
    """Times of the words of a line that lie together; a stray one far from the others does not count."""
    groups: list[list] = []
    for t in (w["t"] for w in line["words"] if w["t"]):
        if groups and t[0] - groups[-1][-1][1] < 3:
            groups[-1].append(t)
        else:
            groups.append([t])
    return max(groups, key=len) if groups else []


def keep_lines(draft: dict, floor: list[str], loud, transcript: list[dict]) -> list[str]:
    """The plain check of the verify stage is the floor: a whole line it has and the draft lost comes back,
    if there is singing in its place that no word of the draft explains (misheard words explain nothing, but where
    most transcripts agree on other words, see unlisted.add(), those are spoken there).
    Its place is where the transcript of that check has it, else the gap between its neighbours. Lines of
    nothing but "la da" stay out: hums are loud too. loud: voice or not, every 10 ms.
    Returns what was done, in plain words."""
    a = [(li, heard.plain(w["w"])) for li, l in enumerate(draft["lines"]) for w in l["words"]]
    b = [(k, heard.plain(w)) for k, l in enumerate(floor) for w in l.split()]
    partner: dict[int, int] = {}
    for m in difflib.SequenceMatcher(None, [w for _, w in a], [w for _, w in b], autojunk=False).get_matching_blocks():
        partner.update({m.b + x: m.a + x for x in range(m.size)})
    have = {b[j][0] for j in partner}
    lost: dict[int, list[int]] = {}                          # position in the draft -> lines to put there
    for k in range(len(floor)):
        if k not in have and floor[k].split() and not is_vocable_line(floor[k]):
            before = max((partner[j] for j, (x, _) in enumerate(b) if x < k and j in partner), default=None)
            lost.setdefault(0 if before is None else a[before][0] + 1, []).append(k)
    free = np.array(loud, bool)
    times = [_bulk(l) for l in draft["lines"]]
    for start, end in [*(t for l in times for t in l), *draft.get("other", [])]:     # a word explains a second at most
        free[int(start * 100):int(min(end, start + 1) * 100) + 1] = False
    at: dict[int, list] = {}                                 # line of the plain check -> where it was heard
    T = [w for w in transcript if heard.plain(w["w"])]
    for m in difflib.SequenceMatcher(None, [w for _, w in b], [heard.plain(w["w"]) for w in T],
                                     autojunk=False).get_matching_blocks():
        for x in range(m.size):
            at.setdefault(b[m.a + x][0], []).append({"t": [T[m.b + x]["s"], T[m.b + x]["e"]]})

    def sung_there(k):
        t = _bulk({"words": at.get(k, [])})
        if len(t) < max(2, 0.3 * len(floor[k].split())):
            return False
        i, j = int(t[0][0] * 100), int(t[-1][1] * 100)
        return free[i:j].sum() >= 0.5 * (j - i)

    official, notes = [" ".join(l) for l in draft["official"]], []
    for pos, ks in sorted(lost.items(), reverse=True):
        t0 = next((min(l[-1][1], l[-1][0] + 1) for l in reversed(times[:pos]) if l), 0)
        t1 = next((l[0][0] for l in times[pos:] if l), len(free) / 100)
        need = max(1.5, 0.3 * sum(len(floor[k].split()) for k in ks))
        gap = free[int(t0 * 100):int(t1 * 100)].sum() / 100 >= need
        for k in reversed(ks):
            text, back = floor[k], gap or sung_there(k)
            if back:
                li = max(range(len(official)),
                         key=lambda i: difflib.SequenceMatcher(None, official[i].lower(), text.lower()).ratio())
                draft["lines"].insert(pos, {"text": text, "li": li,
                                            "words": [{"w": w, "t": None, "ti": None} for w in text.split()]})
            why = ("kept, something is sung there that nothing else explains" if back else
                   "left out, there is no singing left for it")
            notes.append(f"line of the plain check {why}: '{text}'")
    return notes[::-1]


def make_draft(text: str, six: dict[str, list[dict]], floor: list[str], loud, transcript: list[dict]) -> tuple[dict, list[str]]:
    """The sung lines before the word check, and what was done, in plain words. text: the published lyrics;
    six: the transcripts; floor, loud, transcript: see keep_lines()."""
    draft = standard.follow(text, heard.merge(six))
    notes = unlisted.remove(draft) + lost.restore(draft, six) + unlisted.add(draft)
    notes += keep_lines(draft, floor, loud, transcript)
    standard.mark_squeezed(draft["lines"])                   # the neighbours may have changed
    return draft, notes


def measure(job: Job, transcript: list[dict], model_name: str) -> dict:
    """Everything the decision needs: {"draft", "timed", "evidence"}. Raises if it cannot be made."""
    from .check import loud_mask
    source = job.f("lyrics.source.txt").read_text(encoding="utf-8")
    text = lyrics.clean(source, brackets=True)
    sound = sound_of(job)
    six = transcripts(job, model_name, transcript)
    loud = loud_mask(level_db(job.f("vocals.wav")))[0]
    draft, notes = make_draft(text, six, lyrics.lines(job), loud, transcript)
    timed = standard.timed(draft, sound, standard.sections(sound.db, sound.notes, transcript))
    ev = evidence.collect(draft, timed, six, sound, singing_of(job))
    data = json.dumps({"draft": {"lines": draft["lines"], "transcript": draft["transcript"], "notes": notes},
                       "timed": timed, "evidence": ev, "source": source, "video": video.of(job)},
                      ensure_ascii=False, default=float)
    job.f("evidence.json").write_text(data, encoding="utf-8")
    return json.loads(data)


def decide(m: dict, use_jev: bool = False) -> dict:
    """The content of words.json from the result of measure()."""
    ev = m["evidence"]
    facts.respell(ev)
    at = places(m["draft"], ev)
    adlibs = [w["t"][0] for l in m["draft"]["lines"] for w in l["words"] if w.get("adlib")]
    its = [x for x in facts.items(ev) if not (x["kind"] == "extra" and facts.norm(x["word"]) in standard.ADLIB
                                              and any(abs(t - x["s"]) < .6 for t in adlibs))]
    out, add = facts.rules(its)
    lines, changes = lay_out(m["draft"], m["timed"], final_words(ev, out, facts.whole_stretches(its, add)), at)
    method, note, key = "rules", f"own rules decided {len(its)} unclear words", jev.api_key() if use_jev else None
    if key:
        try:
            source = m.get("source") or "\n".join(l["text"] for l in m["draft"]["lines"])     # saved before 0.2.3
            song = context.Song(m, its, lines, source, m.get("video"), at)
            found, asked = jev.decide(song, key)
            checked, more = song.apply(found)
            if not checked:
                raise jev.JevError("no line was left")
            lines, changes, method = checked, changes + more, "jev"
            note += f"; Jev answered {asked} questions and changed {len(more)} places"
        except Exception as e:  # noqa: BLE001 - never lose the video over an optional service
            note = f"Jev failed ({e if isinstance(e, jev.JevError) else type(e).__name__}); {note}"
    elif use_jev:
        note = f"Jev skipped: no {jev.KEY}; {note}"
    return {"method": method, "note": note, "unclear": len(its), "changes": m["draft"].get("notes", []) + changes,
            "lines": lines, "transcript": m["draft"].get("transcript"), "draft": standard.as_lines(m["timed"])}


def stage(job: Job, transcript: list[dict], model_name: str, use_jev: bool = False) -> None:
    """Checked words into lyrics.txt and words.json; on any failure the verify result stays."""
    job.f("words.json").unlink(missing_ok=True)
    try:
        with only_free_memory():
            w = decide(measure(job, transcript, model_name), use_jev)
    except Exception as e:  # noqa: BLE001 - never lose the video over the finer check
        note = f"finer word check failed ({reason(e)}); using the lyrics of the plain check"
        w = {"method": "verify", "note": note, "unclear": None, "changes": []}
    log(f"words: {w['note']}")
    job.methods["words"], job.methods["words_note"] = w["method"], w["note"]
    job.save()
    if w["method"] != "verify":
        job.f("words.json").write_text(json.dumps(w, ensure_ascii=False, default=float), encoding="utf-8")
        job.f("lyrics.txt").write_text("\n".join(l["text"] for l in w["lines"]) + "\n", encoding="utf-8")
        log(f"words: {sum(len(l['words']) for l in w['lines'])} words in {len(w['lines'])} lines, "
            f"{len(w['changes'])} words changed after the check")
    if job.f("verify_report.md").exists():
        with open(job.f("verify_report.md"), "a", encoding="utf-8") as f:
            f.write("\n".join(["", "## Word check", "", f"- {w['note']}", *(f"- {c}" for c in w["changes"])]) + "\n")


def load(job: Job) -> dict | None:
    """words.json, if lyrics.txt still says the same (it may have been edited by hand)."""
    if not job.f("words.json").exists():
        return None
    try:
        w = json.loads(job.f("words.json").read_text(encoding="utf-8"))
        same = [" ".join(l["text"].split()) for l in w["lines"]] == lyrics.lines(job)
    except (ValueError, KeyError):
        return None
    return w if same else None


def main(argv: list[str]) -> int:
    """Decide again from a saved evidence.json and print the sung lines. No audio, GPU or models needed."""
    from pathlib import Path

    from .util import utf8_stdio
    utf8_stdio()
    files = [a for a in argv if not a.startswith("--")]
    if len(files) != 1:
        print("usage: python -m karacover.words evidence.json [--jev]")
        return 2
    w = decide(json.loads(Path(files[0]).read_text(encoding="utf-8")), "--jev" in argv)
    log(f"words: {w['note']}")
    print("\n".join([f"method: {w['method']}", *(f"- {c}" for c in w["changes"]), "", *(l["text"] for l in w["lines"])]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
