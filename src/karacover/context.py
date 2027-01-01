"""The whole picture for Jev: one song laid out as places, the request made from it, and what follows from the answers.

A place is a line of the text that the rules decided, or a moment where transcripts wrote words that stand in no
line, or a published line that found no place. Every word of every transcript is in exactly one place.

  state      what the text is for, what a difference can mean, the video, the numbered lyrics, every place with all
             six transcripts
  questions  one per place: the song, talk, or nothing? One per spot of a line where the texts differ (every option is
             the whole line), one per line that most transcripts contradict, one per moment without a line. "No words
             are sung here" can always be chosen
  changes    Jev's most likely answer is used as it is (SURE = 0)

The request describes and does not advise: every difference is given with its two possible reasons. Counting, times
and line numbers are made here; Jev only compares texts. A quoted line is always a whole line.
"""
from __future__ import annotations

import collections
import random
import re

from . import facts, lyrics

NAMES = {"medium.en/stem": "A, voice only", "medium.en/mix": "A, full mix",
         "large-v3-turbo/stem": "B, voice only", "large-v3-turbo/mix": "B, full mix",
         "large-v3/stem": "C, voice only", "large-v3/mix": "C, full mix"}
NUMBER = ["none", "one", "two", "three", "four", "five", "six"]
SURE = 0.0                           # a change needs this probability; 0: the most likely answer is used
OPTIONS = 12                         # texts to choose from, at most
ROOM = .8                            # seconds without words in which a published line without a place could be sung
NOTHING = "(no words are sung here)"

ABOUT = {
    "goal": "A karaoke video shows the words at the moment they are sung. People sing along with this recording, so "
            "the text "
            "must be what is sung in it, word for word. If a sung word is missing, they have no word to sing. If a "
            "word is "
            "shown that nobody sings, they stumble. Both mistakes are equally bad.",
    "situation": "Nobody has listened to the recording for you. You have the published lyrics of the song, what six "
                 "speech "
                 "recognisers wrote when they heard this recording, and some measurements of the sound. Each of the "
                 "three can "
                 "be wrong.",
    "published_lyrics": "The words as printed, mostly written down for the studio version and often by fans. This "
                        "recording can "
                        "have the same words or other words. Words in brackets are backing vocals, which can be sung "
                        "or left "
                        "out.",
    "recognisers": "A, B and C are three different models. Each heard the recording twice: the voice alone and the "
                   "full mix. Two "
                   "texts of the same model can share a mistake.",
    "what_a_difference_can_mean": {
        "a published word is missing in the transcripts": [
            "the singer skips it: singers leave out small words, single words or whole lines",
            "the singer sings it and the recognisers leave it out: they can miss short, quiet, quick or repeated "
            "words"],
        "the transcripts have another word than the published one": [
            "the singer sings another word, or the published lyrics are wrong",
            "the singer sings the published word and the recognisers write something that sounds similar"],
        "the transcripts have an extra word": [
            "the singer adds a word, a repeat or an ad-lib",
            "nobody sings it: recognisers can write a word for a held vowel, noise or applause, or write a word twice"],
        "the transcripts have words where no published line is placed": [
            "the singer sings them: a line can be repeated, moved or added",
            "nobody sings them: it is talk, noise or a mistake"],
        "a published line has no words in the transcripts": [
            "the singer leaves the line out",
            "the singer sings it and the recognisers miss it"]}}
CHOOSE = "Choose the text that is most likely sung at this place of the recording."
KINDS = {
    "the song": "Words of the song are sung here. Rap, shouts and spoken words that are part of the song count too.",
    "talk and the song": "Both: somebody talks, and words of the song are sung here too.",
    "talk": "Only talk: somebody talks, and it is not part of the song: an announcer, a greeting, thanks, talk to the "
            "audience.",
    "no words": "Nobody sings or says words here. What the recognisers wrote comes from music, noise or applause."}
NOT_SONG = ("talk", "no words")
# What a measurement is worth, counted on five songs with known text. Kinds that told little are left out.
TESTS = "In tests with known text, "
SOUND = {
    "no time": "there is almost no time and hardly any voice for it in the recording. "
               "" + TESTS + "2 of 100 such words were sung",
    "alike": "the recognisers wrote a word that sounds similar, and the sound of the recording fits the published word "
             "well. "
             + TESTS + "98 of 100 such published words were sung",
    "some": "up to half of the recognisers wrote it, and there is voice where they put it. "
            + TESTS + "99 of 100 such published words were sung",
    "extra": "up to half of the recognisers wrote it, and the published lyrics do not have it. "
             + TESTS + "1 of 100 such extra words was sung",
    "silence": "up to half of the recognisers wrote it, but where they put it there is only breath or silence. "
               + TESTS + "2 of 100 such words were sung",
    "enough time": "there is enough time for it in the recording, with voice. "
                   "" + TESTS + "91 of 100 such words were sung"}
FEW = {0: "No recogniser wrote words at this place. " + TESTS + "something was sung at none of 60 such places.",
       1: "Only one recogniser wrote words at this place. " + TESTS + "something was sung at 4 of 100 such places."}
SPELLINGS = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "cause": "because", "cuz": "because",
             "coz": "because", "til": "until", "till": "until", "em": "them", "ok": "okay"}


# ---- words ---------------------------------------------------------------------------------------
def low(word: str) -> str:
    return re.sub(r"[^a-z0-9' -]", "", word.lower().replace("’", "'")).strip(" '-")


def texts(words: list) -> list[str]:
    return [low(w["w"] if isinstance(w, dict) else w) for w in words]


def key(words) -> tuple[str, ...]:
    return tuple(facts.norm(w) for w in words)


def cost(a, b) -> float:
    """Word edit distance; words that sound alike differ a little."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (0 if x == y else .4 if facts.alike(x, y) else 1.4)))
        d = n
    return d[-1]


def nearly(a, b) -> bool:
    return cost(a, b) <= max(1, .34 * max(len(a), len(b)))


def pairs(a, b) -> list[tuple[int | None, int | None]]:
    """Partners of two word lists, in order."""
    n, m, gap = len(a), len(b), .75
    D = [[(i or j) * gap if not (i and j) else 0. for j in range(m + 1)] for i in range(n + 1)]

    def c(i, j):
        return 0 if a[i] == b[j] else .5 if facts.alike(a[i], b[j]) else 1.1

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + c(i - 1, j - 1), D[i - 1][j] + gap, D[i][j - 1] + gap)
    i, j, out = n, m, []
    while i or j:
        if i and j and abs(D[i][j] - D[i - 1][j - 1] - c(i - 1, j - 1)) < 1e-9:
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and abs(D[i][j] - D[i - 1][j] - gap) < 1e-9:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def as_published(own: list[str], heard: list[str]) -> list[str]:
    """What was heard, spelled as published wherever a heard word is, or sounds like, the published one."""
    a, b = key(own), key(heard)
    return [low(own[i]) if i is not None and (a[i] == b[j] or facts.alike(a[i], b[j])) else low(heard[j])
            for i, j in pairs(a, b) if j is not None]


def differences(base: list[str], other: list[str]) -> list[tuple[int, int, list[str]]]:
    """[(i, j, words)]: base[i:j] is `words` in the other text. Neighbouring differences are one."""
    a, b = key(base), key(other)
    out, r, cur = [], 0, None
    for i, j in [*pairs(a, b), (len(a), len(b))]:
        if i is not None and j is not None and (i == len(a) or a[i] == b[j]):
            if cur:
                out.append((cur[0], i, cur[1]))
                cur = None
            r = i + 1
            continue
        if cur is None:
            cur = [r, []]
        if j is not None:
            cur[1].append(low(other[j]))
        if i is not None:
            r = i + 1
    return out


def split(found: list[tuple[int, int, list[str]]], base: list[str]) -> list[tuple[int, int, list[str]]]:
    """Words added beside a word that only sounds different are a difference of their own."""
    out = []
    for a, b, words in found:
        like = [n for n, w in enumerate(words) if facts.norm(w) != facts.norm(base[a]) and facts.alike(w, base[a])
                ] if b - a == 1 and len(words) > 1 else []
        if len(like) != 1:
            out.append((a, b, words))
            continue
        k = like[0]
        if k:
            out.append((a, a, words[:k]))
        out.append((a, b, words[k:k + 1]))
        if words[k + 1:]:
            out.append((b, b, words[k + 1:]))
    return out


def _spoken(words) -> tuple[str, tuple | None]:
    """The letters and the sounds of some words, without spaces."""
    known = facts._sounds()
    ws = [x for w in words for x in SPELLINGS.get(facts.norm(w), facts.norm(w)).split()]
    ws = [w + "g" if w.endswith("in") and len(w) > 4 and w + "g" in known else w for w in ws]
    sounds = [known.get(w) for w in ws]
    return "".join(ws), None if None in sounds or not sounds else tuple(p for s in sounds for p in s)


def same_spoken(a, b) -> bool:
    """Two spellings of the same spoken words: "throwin'" and "throwing", "black top" and "blacktop"."""
    if not a or not b:
        return False
    (letters, sounds), (other, others) = _spoken(a), _spoken(b)
    return letters == other or (sounds is not None and sounds == others)


def unbracketed(line: str) -> list[str]:
    return [low(w) for w in re.sub(r"\([^)]*\)", " ", line).split() if low(w)]


def source_lines(source: str) -> list[str]:
    """The published lines in the numbering of standard.follow(); backing vocals in brackets stay visible."""
    out = []
    for line in source.replace("\r\n", "\n").split("\n"):
        line = " ".join(lyrics.LRC_TIME.sub(" ", line).split())
        if line and not re.fullmatch(r"\[[^\]]*\]", line):
            out.append(line)
    return out


# ---- places --------------------------------------------------------------------------------------
def _place(**more) -> dict:
    return {"li": None, "src": None, "pub": [], "words": [], "six": {k: [] for k in NAMES}, "items": [], "room": None,
            **more}


class Song:
    """m: the result of words.measure(). its: facts.items(). lines: the lines the rules decided (words.lay_out).
    at: words.places(), the place of every published word in the draft. The evidence has other line numbers: it leaves
    out ad-lib lines."""

    def __init__(self, m: dict, its: list[dict], lines: list[dict], source: str, video: dict | None, at: dict):
        self.ev, self.video, self.source = m["evidence"], video or {}, source_lines(source)
        self.line = {w["line"]: at[w["id"]][0] for w in self.ev["words"] if w["id"] in at}
        self.places = self._places(m["draft"]["lines"], lines)
        self._number(m["draft"]["lines"])
        line = {x["id"]: self.line.get(x["line"]) for x in [*self.ev["words"], *self.ev["extra"]]}
        by = {p["li"]: p for p in self.places if p["li"] is not None}
        for x in its:
            if line[x["id"]] in by:
                by[line[x["id"]]]["items"].append(x)
        self._lines_without_place()
        self._about_of: dict[int, dict] = {}                 # the same in every repeat of a question
        self._options_of: dict[int, list] = {}

    def _places(self, draft: list[dict], lines: list[dict]) -> list[dict]:
        own = {id(w): li for li, l in enumerate(draft) for w in l["words"]}
        P, R, back, last = [], [], [], 0.0
        for l in lines:
            li = next((own[id(w)] for w in l["words"] if id(w) in own), None)
            ws = [{"w": w["w"], "s": (w.get("t") or [None])[0], "word": w} for w in l["words"] if facts.norm(w["w"])]
            if not ws:
                continue
            for w in ws:
                s = last if w["s"] is None else w["s"]
                last = max(last, s)
                back.append(len(P))
                R.append((facts.norm(w["w"]), s))
            P.append(_place(li=li, words=ws, line=l, unlisted=li is not None and bool(draft[li].get("unlisted")),
                            pub=[w["w"] for w in draft[li]["words"] if facts.norm(w["w"])] if li is not None else []))
        n, free = len(R), []
        for k in NAMES:
            T = [w for w in self.ev["transcripts"][k] if facts.norm(w["w"])]
            partner, inside = facts._match(R, [(facts.norm(w["w"]), w["s"]) for w in T], .35, .5, 3)
            t = [R[i][1] if partner[i] is None else T[partner[i]]["s"] for i in range(n)]
            for i in range(n):
                if partner[i] is not None:
                    P[back[i]]["six"][k].append(T[partner[i]])
            for g, js in enumerate(inside):
                a, b = back[g - 1] if g else None, back[g] if g < n else None
                for w in (T[j] for j in js):
                    if a is not None and a == b:
                        P[a]["six"][k].append(w)
                        continue
                    before = w["s"] - t[g - 1] if a is not None else 99
                    after = t[g] - w["s"] if b is not None else 99
                    if min(before, after) > 2 or len(js) >= 3:          # it belongs to neither line
                        free.append((k, w))
                    else:
                        P[a if before <= after else b]["six"][k].append(w)
        gaps, last = [], -99.0
        for k, w in sorted(free, key=lambda x: x[1]["s"]):
            if w["s"] - last >= 1.5:
                gaps.append(_place())
            gaps[-1]["six"][k].append(w)
            last = w["s"]
        for p in [*P, *gaps]:
            for v in p["six"].values():
                v.sort(key=lambda w: w["s"])
            z = sorted([w["s"] for v in p["six"].values() for w in v]
                       or [w["s"] for w in p["words"] if w["s"] is not None] or [0.0])
            p["t0"], p["t1"] = z[len(z) // 20], z[-1 - len(z) // 20]
        for i, p in enumerate(P):                            # a line without any time stands after the one before it
            if not any(p["six"].values()) and all(w["s"] is None for w in p["words"]):
                p["t0"] = p["t1"] = next((q["t1"] for q in reversed(P[:i]) if q["t1"]), 0.0) + .1
        out = list(P)
        for p in gaps:
            out.insert(next((i for i, q in enumerate(out) if q["t0"] > p["t0"]), len(out)), p)
        return out

    def _number(self, draft: list[dict]) -> None:
        """The published line of every place. The draft names any line with the same words; the one that fits the
        order of the lyrics counts, if there is one."""
        K = [key(unbracketed(t)) for t in self.source]
        K = [tuple(w for w in k if w) for k in K]
        k = len(K)
        for p in self.places:
            x = draft[p["li"]].get("li") if p["li"] is not None and not p["unlisted"] else None
            p["src"] = x if x is not None and x < k else None
        Q = [p for p in self.places if p["src"] is not None]

        def gain(i, j):
            return 1 + .001 * (Q[i]["src"] == j) if K[j] == K[Q[i]["src"]] else None

        D = [[0.0] * (k + 1) for _ in range(len(Q) + 1)]
        for i in range(1, len(Q) + 1):
            for j in range(1, k + 1):
                g = gain(i - 1, j - 1)
                D[i][j] = max(D[i - 1][j], D[i][j - 1], -9 if g is None else D[i - 1][j - 1] + g)
        i, j = len(Q), k
        while i and j:
            g = gain(i - 1, j - 1)
            if g is not None and abs(D[i][j] - D[i - 1][j - 1] - g) < 1e-9:
                i, j = i - 1, j - 1
                Q[i]["src"] = j
            elif D[i][j] == D[i - 1][j]:
                i -= 1
            else:
                j -= 1
        for _ in range(3):                                   # out of order: a nearly equal free line that fits
            for i, p in enumerate(Q):
                a, b = Q[i - 1]["src"] if i else -1, Q[i + 1]["src"] if i + 1 < len(Q) else k
                if a < p["src"] < b:
                    continue
                if b <= a:
                    b = next((q["src"] for q in Q[i + 1:] if q["src"] > a), k)
                have = {q["src"] for q in Q}
                near = [(cost(K[j], K[p["src"]]), j) for j in range(a + 1, b) if j not in have]
                if near and min(near)[0] <= max(1, .34 * len(K[p["src"]])):
                    p["src"] = min(near)[1]

    def _lines_without_place(self) -> None:
        """Published lines that no place has get one of their own, without words, if there is time for them."""
        P, have, out = self.places, {p["src"] for p in self.places if p["src"] is not None}, []
        for i, p in enumerate(P):
            out.append(p)
            if p["src"] is None or not p["words"]:
                continue
            j = next((j for j in range(i + 1, len(P)) if P[j]["src"] is not None and P[j]["words"]), None)
            if j is None or P[j]["src"] <= p["src"] + 1 or any(not q["words"] for q in P[i + 1:j]):
                continue
            room = P[j]["t0"] - p["t1"]
            if room > ROOM and any(n not in have for n in range(p["src"] + 1, P[j]["src"])):
                out.append(_place(t0=p["t1"] + .3, t1=P[j]["t0"], room=room))
        self.places = out

    # ---- what stands around a place
    def near(self, js) -> int | None:
        return next((self.places[j]["src"] for j in js if self.places[j]["src"] is not None), None)

    def unplaced(self, i: int) -> list[int]:
        """Published lines between the neighbours of place i that no place has."""
        have = {p["src"] for p in self.places if p["src"] is not None}
        a, b = self.near(range(i - 1, -1, -1)), self.near(range(i + 1, len(self.places)))
        return [n for n in range(0 if a is None else a + 1, len(self.source) if b is None else b) if n not in have]

    def full(self, n: int) -> str:
        return f"{n + 1}. {self.source[n]}"

    def published(self, p: dict) -> str:
        return "(no published line is placed here)" if p["src"] is None else self.full(p["src"])

    def same_line(self, i: int) -> list[int]:
        def own(p):
            return [facts.norm(w) for w in p["pub"]] or [facts.norm(w["w"]) for w in p["words"]]
        a = own(self.places[i])
        return [j for j, q in enumerate(self.places)
                if j != i and len(a) > 2 and len(own(q)) > 2 and nearly(a, own(q))]

    # ---- the request
    def state(self) -> dict:
        return {"about": ABOUT, "recording": self.video,
                "published_lyrics": [self.full(n) for n in range(len(self.source))],
                "recording_from_start_to_end": {
                    f"place {i + 1}": {"time": f"{int(p['t0'] // 60)}:{int(p['t0'] % 60):02d}",
                                       "published_line": self.published(p), "recognisers_wrote": _grouped(p)}
                    for i, p in enumerate(self.places)}}

    def asked(self) -> dict[str, tuple[int, tuple | str | None]]:
        """{question id: (place, what)}. what: (from, to, {words: number of transcripts}) = a spot of the line,
        None = the whole line, "kind" = the song or not."""
        out: dict = {}
        for i in range(len(self.places)):
            spots = self._spots(i)
            if spots is None:
                if len(self.options(i)) > 1:
                    out[f"p{i}"] = (i, None)
                continue
            for s in spots:                                  # words can be added before a word that differs itself
                two = s[0] == s[1] and any(o[0] == s[0] and o is not s for o in spots)
                out[f"p{i}s{s[0]}" + ("+" if two else "")] = (i, s)
        out.update({f"k{i}": (i, "kind") for i in range(len(self.places))})
        return out

    def question(self, i: int, what: tuple | str | None, seed: int) -> tuple[dict, dict]:
        """(the question, {name of the option: its words, or its kind}). Another seed, another order of the options."""
        if what == "kind":
            return self._kind(i, seed)
        about = self._about(i)
        base = texts(self.places[i]["words"])
        if what is None:
            opts = self.options(i)
            order = list(range(len(opts)))
            random.Random(f"{seed}-{i}").shuffle(order)
            words = shown = [opts[k] for k in order]
            few = sum(bool(v) for v in self.places[i]["six"].values())
            if not base and few in FEW:
                about["measured_at_this_place"] = FEW[few]
            if sound := self._measured(self.places[i], self.places[i]["items"]):
                about["measured_from_the_sound"] = sound
            about["how_to_choose"] = CHOOSE
        else:
            a, b, seen = what
            words = list(seen)
            random.Random(f"{seed}-{i}-{a}").shuffle(words)
            shown = [[*base[:a], *w, *base[b:]] for w in words]
            about["question"] += " The texts are the same except at one spot."
            about["how_to_choose"] = CHOOSE
            if sound := self._measured(self.places[i], self._items_at(i, a, b, words)):
                about["measured_from_the_sound"] = sound
        return ({"type": "choice", "instructions": about,
                 "criteria": {f"text {n}": " ".join(t) or NOTHING for n, t in enumerate(shown, 1)}},
                {f"text {n}": tuple(w) for n, w in enumerate(words, 1)})

    def _kind(self, i: int, seed: int) -> tuple[dict, dict]:
        """Is this place the song at all? Asked apart from the question which words are sung."""
        p, names = self.places[i], list(KINDS)
        random.Random(f"k{seed}-{i}").shuffle(names)
        a, b = self.near(range(i - 1, -1, -1)), self.near(range(i + 1, len(self.places)))
        about = {"question": f"What is heard at `recording_from_start_to_end.place {i + 1}`?",
                 "published_line_placed_here": self.published(p), "recognisers_wrote": _grouped(p),
                 "line_before": "(the recording starts here)" if a is None else self.full(a),
                 "line_after": "(the recording ends here)" if b is None else self.full(b)}
        return ({"type": "choice", "instructions": about, "criteria": {k: KINDS[k] for k in names}},
                {k: k for k in names})

    def _about(self, i: int) -> dict:
        """What a question about place i tells, without the measurements: lines, transcripts, order, repeats."""
        if i not in self._about_of:
            self._about_of[i] = self._describe(i)
        return dict(self._about_of[i])

    def _describe(self, i: int) -> dict:
        P, p = self.places, self.places[i]
        a, b, c = self.near(range(i - 1, -1, -1)), self.near(range(i + 1, len(P))), p["src"]
        at = f"`recording_from_start_to_end.place {i + 1}`"
        if p["words"] and c is not None:
            out = {"question": f"Which text is sung at {at}?", "published_line": self.full(c)}
        else:
            between = (f"between line {a + 1} and line {b + 1}" if a is not None and b is not None else
                       f"after line {a + 1}" if a is not None else f"before line {b + 1}" if b is not None else
                       "in this song")
            out = {"question": f"Is something sung at {at}, {between}, and which text?"}
        out["six_recognisers_side_by_side"] = {NAMES[k]: " ".join(texts(v)) or "(nothing)" for k, v in p["six"].items()}
        out["line_before"] = "(the song starts here)" if a is None else self.full(a)
        out["line_after"] = "(the song ends here)" if b is None else self.full(b)
        if notes := self._order(i, a, c, b):
            out["about_the_order"] = notes
        if p["room"] is not None:
            out["time_between_the_line_before_and_the_line_after"] = (
                "about one second" if p["room"] < 1.5 else f"about {round(p['room'])} seconds")
        if same := self.same_line(i):
            out["same_or_nearly_same_line_elsewhere_in_this_recording"] = [
                {"place": j + 1, "published_line": self.published(P[j]), "recognisers_wrote": _grouped(P[j])}
                for j in same[:6]]
        return out

    def _order(self, i: int, a: int | None, c: int | None, b: int | None) -> list[str]:
        """Why the line before or after is not the next one in the lyrics."""
        P, p, notes = self.places, self.places[i], []
        have = {q["src"] for q in P if q["src"] is not None}
        for x, y in ((a, c), (c, b)) if c is not None else ((a, b),):
            if x is None or y is None:
                continue
            if x == c:
                js = range(i + 1, next((j for j in range(i + 1, len(P)) if P[j]["src"] is not None), i + 1))
            else:
                js = range(next((j for j in range(i - 1, -1, -1) if P[j]["src"] is not None), i) + 1, i)
            own = next((j for j in js if not P[j]["words"]), None)
            if y <= x:
                notes.append(f"After line {x + 1} come words placed at the earlier line {y + 1}. The lyrics do not print "
                             "such a repeat.")
                continue
            gone = [n for n in range(x + 1, y) if n not in have]
            moved = [n for n in range(x + 1, y) if n in have]
            if gone:
                which = ", ".join(f'{n + 1} ("{self.source[n]}")' for n in gone[:6]) + (" ..." if len(gone) > 6 else "")
                if p["words"]:
                    why = (f"there is an own question about place {own + 1}." if own is not None else
                           "the recognisers wrote no matching words that are not already part of another line.")
                else:
                    why = ("the recognised words at this place can be this line or something else."
                           if any(p["six"].values()) else "no recogniser wrote anything there.")
                notes.append(f"{'Line' if len(gone) == 1 else 'Lines'} {which} of the lyrics, between line {x + 1} and "
                             f"line {y + 1}, could not be placed: {why}")
            elif moved:
                which = ", ".join(str(n + 1) for n in moved[:6]) + (", which is" if len(moved) == 1 else ", which are")
                notes.append(f"Between line {x + 1} and line {y + 1} the lyrics have {which} placed at another place of the "
                             "recording.")
        return notes

    def _items_at(self, i: int, a: int, b: int, options: list) -> list[dict]:
        """The doubtful words that one spot is about: some of its texts have the word, others do not."""
        W, p = self.ev["words"], self.places[i]
        pos = {w["id"]: n for n, w in enumerate(W)}
        near = [facts.norm(w) for w in texts(p["words"])[max(0, a - 1):b + 1]]
        out = []
        for x in p["items"]:
            has = [facts.norm(x["word"]) in key(t) for t in options]
            n = pos[x["id"]] if x["kind"] == "text" else None
            sides = (x["gap"] - 1, x["gap"]) if n is None else (n - 1, n + 1)
            if any(has) and not all(has) and any(facts.norm(W[k]["w"]) in near for k in sides if 0 <= k < len(W)):
                out.append(x)
        return out

    def _measured(self, p: dict, items: list[dict]) -> list[str]:
        """What the sound says about doubtful words, as far as it told something in tests. A word is placed by its
        neighbours in the same line, never by words of another line."""
        W = self.ev["words"]
        pos = {w["id"]: n for n, w in enumerate(W)}

        def word(n):
            return low(W[n]["w"]) if 0 <= n < len(W) and self.line.get(W[n]["line"]) == p["li"] else None

        out = []
        for x in items:
            printed = x["kind"] == "text" or self._printed(p, x["word"])
            told = _told(x, printed)
            if told is None:
                continue
            n = pos[x["id"]] if x["kind"] == "text" else x["gap"]
            a, b = word(n - 1), word(n + 1 if x["kind"] == "text" else n)
            at = (f'between "{a}" and "{b}"' if a and b else f'after "{a}"' if a else f'before "{b}"' if b else
                  "alone in the line")
            out.append(f"{'published' if printed else 'extra'} word \"{low(x['word'])}\" {at}: {SOUND[told]}.")
        return out

    def _printed(self, p: dict, word: str) -> bool:
        """Does the published line have this word where the draft lacks it?"""
        if p["src"] is None:
            return False
        own = [w for w in key(unbracketed(self.source[p["src"]])) if w]
        return any(j is None and own[i] == facts.norm(word) for i, j in pairs(own, key(p["pub"])))

    # ---- the possible texts
    def options(self, i: int) -> list[tuple[str, ...]]:
        """Whole texts that may be sung at place i; the text of the rules is the first."""
        if i not in self._options_of:
            self._options_of[i] = self._possible(i)
        return self._options_of[i]

    def _possible(self, i: int) -> list[tuple[str, ...]]:
        p = self.places[i]
        pub, base, six = texts(p["pub"]), texts(p["words"]), [texts(v) for v in p["six"].values()]
        own = unbracketed(self.source[p["src"]]) if p["src"] is not None else []
        found: dict = {}

        def put(words, weight):
            t = tuple(w for w in words if facts.norm(w))
            found.setdefault(key(t), [t, 0.0])[1] += weight

        put(base, 99)
        for t in (pub, own):
            if t:
                put(t, 50)
        for h in six:
            put(h, 1)
            if base:
                put(as_published(base, h), 2)
            if own:
                put(as_published(own, h), 1)
        if base:                                             # single differences that two transcripts share
            gone, more = collections.Counter(), collections.Counter()
            for h in six:
                r, partner = 0, pairs(key(base), key(h))
                gone.update(a for a, b in partner if b is None)
                for a, b in partner:
                    if a is None:
                        more[r, h[b]] += 1
                    else:
                        r = a + 1
            for a, n in gone.items():
                if n >= 2:
                    put([*base[:a], *base[a + 1:]], n)
            for (r, w), n in more.items():
                if n >= 2:
                    put([*base[:r], w, *base[r:]], 2 * n)
        heard, like, seen = [key(h) for h in six if h], key(own or base), {}
        for line in self.source:
            if t := unbracketed(line):
                seen.setdefault(key(t), t)
        for k, t in seen.items():                            # other wordings of this line, lines that sound like it
            if like and nearly(k, like):
                put(t, 3)
            elif heard and len(k) >= 2 and sorted(cost(k, h) / max(len(k), len(h)) for h in heard)[len(heard) // 2] < .4:
                put(t, 4)
        if p["src"] is None:
            for n in self.unplaced(i)[:3]:
                put(unbracketed(self.source[n]), 20)
        if sum(not h for h in six) >= 3 or not base:
            put((), 5)
        first, *rest = found.values()

        def rank(x):
            return -min(x[1], 60) + (sum(cost(key(x[0]), h) for h in heard) / len(heard) if heard else 0)
        out = [first[0], *(x[0] for x in sorted(rest, key=rank)[:OPTIONS - 1])]
        return out if () in out else [*out, ()]

    def _spots(self, i: int) -> list[tuple] | None:
        """Where the texts of a line differ; None: most transcripts contradict the line, ask about the whole line."""
        p = self.places[i]
        base, six = texts(p["words"]), [texts(v) for v in p["six"].values()]
        if not base:
            return None
        if len(base) > 2 and sorted(cost(key(base), key(h)) / max(len(base), len(h), 1) for h in six)[2] > .5:
            return None
        missed = [h for h in six if sum(None not in x for x in pairs(key(base), key(h))) < max(1, .34 * len(base))]
        if len(missed) <= 2:                                 # who missed the line says nothing about a spot in it
            six = [h for h in six if h not in missed]
        own = unbracketed(self.source[p["src"]]) if p["src"] is not None else []
        D = [(split(differences(base, h), base), "six") for h in six]
        D += [(split(differences(base, t), base), by) for t, by in ((own, "printed"), (texts(p["pub"]), "draft")) if t]
        groups: list[list[int]] = []
        for a, b in sorted({(a, b) for s, _ in D for a, b, _ in s}):
            if groups and (a < groups[-1][1] or [a, b] == groups[-1]):
                groups[-1][1] = max(groups[-1][1], b)
            else:
                groups.append([a, b])
        return [(a, b, seen) for a, b in groups if len(seen := self._texts_at(base, a, b, D, groups)) > 1]

    @staticmethod
    def _texts_at(base: list[str], a: int, b: int, D: list, groups: list) -> dict[tuple, int]:
        """{words that can stand at the spot: number of transcripts}; the text of the rules is the first."""
        now = tuple(base[a:b])
        seen: dict[tuple, collections.Counter] = {now: collections.Counter()}
        for found, by in D:
            words, r = [], a
            for x, y, w in found:
                if x < a or y > b or (a < b and x == y and [x, x] in groups):    # added words with a spot of their own
                    continue
                words += [*base[r:x], *w]
                r = y
            seen.setdefault(tuple([*words, *base[r:b]]), collections.Counter())[by] += 1
        ranked = sorted((t for t in seen if t), key=lambda t: -(2 * bool(seen[t]["printed"]) + (t == now)))
        for n, t in enumerate(ranked):                       # another spelling of the same spoken words is no question
            for u in ranked[n + 1:]:
                if t in seen and u in seen and same_spoken(t, u):
                    if u == now:
                        seen[u].update(seen.pop(t))
                    else:
                        seen[t].update(seen.pop(u))
        if a < b:
            seen.setdefault((), collections.Counter())       # the words can also be left out
        return {t: c["six"] for t, c in seen.items()}

    # ---- from the answers to the text
    def change(self, i: int, what: tuple | str | None, answers: list[tuple[dict, dict]]) -> dict | None:
        """The most likely answer, if it changes the text. answers: [({option: words}, {option: probability})]."""
        sure, show = collections.defaultdict(float), {}
        for names, probability in answers:
            for name, x in probability.items():
                k = names[name] if what == "kind" else key(names[name])
                sure[k] += x / len(answers)
                show[k] = names[name]
        best = max(sure, key=sure.get)
        base = texts(self.places[i]["words"])
        if what == "kind":
            p = sum(sure.get(k, 0) for k in NOT_SONG)
            if best not in NOT_SONG or p < SURE:
                return None
            return {"place": i, "kind": best, "from": 0, "to": len(base), "old": tuple(base), "new": (),
                    "probability": p}
        old = tuple(base) if what is None else next(iter(what[2]))
        if best == key(old) or sure[best] < SURE:
            return None
        new = show[best] if what is None else next(w for w in what[2] if key(w) == best)
        return {"place": i, "kind": "text", "from": what[0] if what else 0, "to": what[1] if what else len(base),
                "old": old, "new": tuple(new), "probability": sure[best]}

    def apply(self, changes: list[dict]) -> tuple[list[dict], list[str]]:
        """The lines after the changes, as words.lay_out() gives them, and what was changed."""
        lines, notes = [], []
        for i, p in enumerate(self.places):
            own = [c for c in changes if c["place"] == i]
            out = next((c for c in own if c["kind"] != "text"), None)
            if out:
                if p["words"]:
                    notes.append(f"not the song, {out['kind']}: '{' '.join(out['old'])}' at {p['t0']:.1f}s (Jev, "
                                 f"{out['probability']:.2f})")
                continue
            if not own:
                if p["words"]:
                    lines.append(p["line"])
                continue
            new = texts(p["words"])
            for c in sorted(own, key=lambda c: (c["from"], c["to"]), reverse=True):
                new[c["from"]:c["to"]] = c["new"]
                notes.append(f"'{' '.join(c['old']) or '(nothing)'}' -> '{' '.join(c['new']) or '(nothing)'}' at "
                             f"{p['t0']:.1f}s (Jev, {c['probability']:.2f})")
            if new:
                words = self._timed(p, new)
                lines.append({"text": " ".join(w["w"] for w in words), "words": words})
        return lines, notes

    def _timed(self, p: dict, new: list[str]) -> list[dict]:
        """Words that stay keep their entry; others get a rough time between the first and the last word. They are
        spelled as in the lyrics ("I", a name)."""
        out: list = [None] * len(new)
        spelling: dict[str, collections.Counter] = {}
        for line in self.source:                             # the first word of a line says nothing about capitals
            for w in line.split()[1:]:
                spelling.setdefault(facts.norm(w), collections.Counter())[w.strip('.,!?;:"()')] += 1
        for a, b in pairs([facts.norm(w["w"]) for w in p["words"]], key(new)):
            if a is not None and b is not None and facts.norm(p["words"][a]["w"]) == facts.norm(new[b]):
                out[b] = p["words"][a]["word"]
        for j, w in enumerate(new):
            if out[j] is None:
                s = p["t0"] + (p["t1"] - p["t0"]) * j / max(1, len(new) - 1)
                w = spelling[facts.norm(w)].most_common(1)[0][0] if facts.norm(w) in spelling else w
                out[j] = {"w": w, "t": [s, s + .2], "ti": None, "added": True}
        if new and out[0].get("added") and (not p["words"] or p["words"][0]["w"][:1].isupper()):
            out[0]["w"] = out[0]["w"][:1].upper() + out[0]["w"][1:]
        return out


def _told(x: dict, printed: bool) -> str | None:
    """Which statement of SOUND fits a doubtful word; None: nothing that told something in tests."""
    at, place = x["at"] or "", x["place"] or ""
    if at.startswith("only breath") and not x["alt"]:
        return "silence"
    if at == "sung voice":                                   # a longer stretch can be a line that the lyrics lack
        return "some" if printed else "extra" if x["stretch"] <= 3 else None
    if x["kind"] != "text" or x["same"] > 2:
        return None
    if len(x["alt"]) >= 2:
        like = (x["gain"] or "").startswith("better with this") and any(facts.alike(a, x["word"]) for a in x["alt"])
        return "alike" if like else None
    weak = any(w in place for w in ("partly", "almost", "quieter"))
    return ("no time" if place.startswith("squeezed") and weak else
            "enough time" if place.startswith("enough") and not weak else None)


def _grouped(p: dict) -> list[str]:
    """The different texts of a place; the code counts who wrote them."""
    c = collections.Counter(" ".join(texts(v)) or "(nothing)" for v in p["six"].values())
    return [f"{NUMBER[n]} of six: {t}" for t, n in c.most_common()]
