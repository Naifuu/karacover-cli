"""From measured evidence to facts in words, for every doubtful word, and the decision by rules.

A word of the published text is doubtful when fewer than five of six transcripts wrote it; every extra word
that a transcript wrote, or that a similar line has, is doubtful too. General rules only: nothing here knows
a song. The same facts go to Jev (jev.py) or to rules() below.
"""
from __future__ import annotations

import functools
import re

from .evidence import sim

HELD = ("oh", "ooh", "ah", "o", "uh", "mm", "mmm", "hmm")    # often written for a long note
VOCABLES = ("la", "na", "da", "oh", "ooh", "ah", "yeah", "hey")
SURE = 5                             # transcripts that must have written a word for it to be out of doubt


def norm(word: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", re.sub(r"[^a-z]", "", word.lower()))


def median(v):
    v = sorted(v)
    return v[len(v) // 2]


@functools.lru_cache(maxsize=1)
def _sounds() -> dict[str, list[str]]:
    import cmudict
    out: dict[str, list[str]] = {}
    for word, phones in cmudict.entries():
        out.setdefault(re.sub(r"[^a-z]", "", word), [re.sub(r"\d", "", p) for p in phones])
    return out


def sounds_of(word: str) -> list[str] | None:
    return _sounds().get(norm(word))


@functools.lru_cache(maxsize=None)
def by_sound(a: str, b: str) -> float:
    """1 = the same sounds, 0 = nothing in common, or a word the dictionary lacks. Edit distance over the sounds."""
    x, y = sounds_of(a), sounds_of(b)
    if not x or not y:
        return 0.0
    d = list(range(len(y) + 1))
    for i, u in enumerate(x, 1):
        n = [i]
        for j, v in enumerate(y, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (u != v)))
        d = n
    return 1 - d[-1] / max(len(x), len(y))


def alike(a: str, b: str) -> bool:
    """Do two words sound alike?"""
    if not sounds_of(a) or not sounds_of(b):
        return sim(norm(a), norm(b)) >= .6
    return by_sound(a, b) >= .5


def _match(R: list[tuple], T: list[tuple], pull: float, free: float, most: float, belongs: dict | None = None):
    """R, T: [(word, time)]. Per R word its T index or None; per gap 0..n the T indices in it.
    belongs: T index -> the R words that others heard at that very moment."""
    n, m, gap, S = len(R), len(T), .75, {}

    def sub(i, j):
        a, b = R[i][0], T[j][0]
        if (a, b) not in S:
            S[a, b] = 0 if a == b else 1.45 - sim(a, b)
        other = .5 if belongs and a != b and i not in belongs.get(j, (i,)) else 0
        return S[a, b] + other + min(most, pull * max(0, abs(R[i][1] - T[j][1]) - free))

    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i * gap
    for j in range(1, m + 1):
        D[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + sub(i - 1, j - 1), D[i - 1][j] + gap, D[i][j - 1] + gap)
    M, inside, i, j = [None] * n, [[] for _ in range(n + 1)], n, m
    while i or j:
        if i and j and abs(D[i][j] - D[i - 1][j - 1] - sub(i - 1, j - 1)) < 1e-9:
            i, j = i - 1, j - 1
            M[i] = j
        elif i and abs(D[i][j] - D[i - 1][j] - gap) < 1e-9:
            i -= 1
        else:
            j -= 1
            inside[i].insert(0, j)
    return M, inside


class Context:
    def __init__(self, ev: dict):
        self.ev, self.W = ev, ev["words"]
        W = self.W
        self.pos = {w["id"]: i for i, w in enumerate(W)}
        self.names = list(ev["transcripts"])
        self.T = {k: [w for w in ev["transcripts"][k] if norm(w["w"])] for k in self.names}
        R = [(norm(w["w"]), w["s"]) for w in W]
        heard = {k: [(norm(w["w"]), w["s"]) for w in self.T[k]] for k in self.names}
        A = {k: _match(R, heard[k], .04, 1, .5) for k in self.names}
        # second pass: a word's time comes from the transcripts that wrote it; others lie between their neighbours
        t: list = [None] * len(W)
        for i in range(len(W)):
            v = [self.T[k][A[k][0][i]]["s"] for k in self.names
                 if A[k][0][i] is not None and norm(self.T[k][A[k][0][i]]["w"]) == R[i][0]]
            if len(v) >= 3 and median([abs(x - median(v)) for x in v]) < .5:
                t[i] = median(v)
        sure = [(i, x) for i, x in enumerate(t) if x is not None]
        belongs = {k: {j: near for j, (_, s) in enumerate(heard[k])
                       if (near := [i for i, x in sure if abs(x - s) < .25])} for k in self.names}
        for i in range(len(W)):
            if t[i] is None:
                a = next((t[j] for j in range(i - 1, -1, -1) if t[j] is not None), None)
                b = next((t[j] for j in range(i + 1, len(W)) if t[j] is not None), None)
                p = R[i][1]
                if (a is None or p >= a) and (b is None or p <= b):
                    t[i] = p
                else:
                    t[i] = a if b is None else b if a is None else (a + b) / 2
        self.R = [(R[i][0], t[i]) for i in range(len(W))]
        self.A = {k: _match(self.R, heard[k], .35, .5, 3, belongs[k]) for k in self.names}
        self.far = set(ev["far"])
        ok = [x for x, b in zip(ev["loudness"], ev["breath"]) if b < .5 and x > -40]
        self.loud = median(ok) if ok else -17.0

    def opinion(self, k: str, i0: int, i1: int) -> bool:
        """A transcript that wrote none of the four words on either side has no opinion here."""
        at = self.R[min(i0, len(self.R) - 1)][1]
        if not any(abs(w["s"] - at) < 1.5 for w in self.T[k]):
            return False
        M = self.A[k][0]
        return any(M[j] is not None for j in [*range(max(0, i0 - 4), i0), *range(i1, min(len(M), i1 + 4))])

    def voice(self, words: list[dict]) -> str | None:
        """Is there sung voice where the few transcripts that wrote it put the word?"""
        L, B, v, n = self.ev["loudness"], self.ev["breath"], 0, 0
        for w in words:
            for i in range(int(w["s"] * 100), min(len(L), len(B), int(w["e"] * 100))):
                n += 1
                v += B[i] < .5 and L[i] > self.loud - 15
        if not n:
            return None
        return ("only breath or silence, no sung voice" if v / n < .3 else
                "partly sung voice" if v / n < .7 else "sung voice")


def _size(w: dict) -> int:
    return w.get("n_sounds") or max(1, round(len(norm(w["w"])) * .8))


def _fit(w: dict) -> tuple[str | None, str | None]:
    letters = [v for v in (w.get("letter_models") or {}).values() if v]
    r = [w["rank_singing_model"][0] / w["rank_singing_model"][1]] if w.get("rank_singing_model") else []
    r += [v["better"] / v["of"] for v in letters if v.get("of")]
    fit = gain = None
    if r:
        m = sorted(r)[len(r) // 2]
        fit = ("very good: it fits better than nearly all other words" if m <= .05 else
               "good: it fits better than most other words" if m <= .2 else
               "weak: many other words fit as well" if m <= .45 else "bad: most other words fit better")
    if letters:
        b = max(v["llr"] for v in letters)
        gain = ("better with this word" if b > .5 else "about equal with or without this word" if b > -2.5 else
                "better without this word")
    return fit, gain


def _void(w: dict, written: int, fit, gain):
    """In an impossibly short place a good verdict means nothing; a bad one counts unless the transcripts
    show another place."""
    p = w.get("place")
    if not p or (p["b"] - p["a"]) / _size(w) >= .02:
        return fit, gain
    if written >= 3:
        return None, None
    return (fit if fit and fit[:4] in ("weak", "bad:") else None), (gain if gain == "better without this word" else None)


def _room(C: Context, w: dict, i: int, extra: bool, rec: list[float]) -> str | None:
    if len(rec) >= 3:                                        # their time is safer than the aligner's place
        m = median(rec)
        return ("very short" if m / (w.get("n_sounds") or 3) < .03 else
                "enough time for this word: recognisers heard a word at this place")
    p = w.get("place")
    if not p or w["id"] in C.far:
        return None
    dur = p["b"] - p["a"]
    per = dur / _size(w)
    if extra:
        for j in (i - 1, i):
            q = C.W[j] if 0 <= j < len(C.W) else None
            if q and q["place"] and q["id"] not in C.far:
                Q = q["place"]
                o = max(0, min(p["b"], Q["b"]) - max(p["a"], Q["a"]))
                if o > .5 * dur and (Q["b"] - Q["a"]) - o < .05 * (q.get("n_sounds") or 3):
                    return (f"no room: it could only be put on top of the neighbouring word \"{q['w']}\", "
                            "which would then have no time left")
    v = p["pitch"] / max(.01, dur)
    t = ("squeezed, too short to sing this word" if per < .03 else "very short" if per < .05 else
         "enough time for this word")
    t += ", with voice" if v >= .6 else ", partly with voice" if v >= .25 else ", almost without voice"
    return t + (", much quieter than the neighbours" if p["db"] < -9 else "")


def items(ev: dict) -> list[dict]:
    """One record per doubtful word."""
    C = Context(ev)
    W, out = C.W, []

    def view(a, b):
        return " ".join([w["w"] for w in W[max(0, a - 5):a]] + ["[?]"] + [w["w"] for w in W[b:b + 5]])

    for i, w in enumerate(W):
        if norm(w["w"]) in VOCABLES and any(norm(x["w"]) == norm(w["w"]) for x in [*W[max(0, i - 1):i], *W[i + 1:i + 2]]):
            continue                                         # "la la la": nobody can say which one is missing
        M = {k: C.A[k][0][i] for k in C.names if C.opinion(k, i, i + 1)}
        at = {k: C.T[k][j] for k, j in M.items() if j is not None}
        n, own = len(M), [x for x in at.values() if norm(x["w"]) == norm(w["w"])]
        if len(own) >= min(SURE, n - 1) and n >= 3:
            continue
        fit, gain = _void(w, len(at), *_fit(w))
        out.append({"id": w["id"], "kind": "text", "word": w["w"], "line": view(i, i + 1), "s": w["s"],
                    "same": len(own), "op": n, "alt": [norm(x["w"]) for x in at.values() if norm(x["w"]) != norm(w["w"])],
                    "silent": n - len(at), "at": C.voice(own) if 0 < len(own) <= n / 2 else None, "fit": fit,
                    "gain": gain, "place": _room(C, w, i, False, [x["e"] - x["s"] for x in at.values()]),
                    "held": None, "twice": 0, "doubt": 0, "similar": False})

    groups: dict = {}
    for c in ev["extra"]:
        groups.setdefault((C.pos.get(c["after"], -1) + 1, norm(c["w"])), []).append(c)
    cands = []
    for (g, w), cs in groups.items():
        if len(w) > 2 and ((g and norm(W[g - 1]["w"]).endswith(w) and norm(W[g - 1]["w"]) != w)
                           or (g < len(W) and norm(W[g]["w"]).startswith(w) and norm(W[g]["w"]) != w)):
            continue                                         # "every time" for "everytime"
        cs = sorted(cs, key=lambda c: c["s"])
        most = max(sum(norm(C.T[k][j]["w"]) == w for j in C.A[k][1][g]) for k in C.names)
        while most and len(cs) > most and g > 0:             # one word listed twice, the times differ
            i = min(range(len(cs) - 1), key=lambda i: cs[i + 1]["s"] - cs[i]["s"])
            cs.pop(i if len(cs[i]["heard_by"]) < len(cs[i + 1]["heard_by"]) else i + 1)
        cands += [(c, g, n) for n, c in enumerate(cs, 1)]
    for c, g, nth in cands:
        me = norm(c["w"])
        op = [k for k in C.names if C.opinion(k, g, g)]
        rec, by, alt = [], [], []
        same = silent = doubt = twice = 0
        stretch = []                                         # words without a partner here, per transcript
        for k in op:
            here = [C.T[k][j] for j in C.A[k][1][g]]
            m = [norm(x["w"]) for x in here]
            n = len(m)
            if me in m and (n >= 2 or m[0] not in ("yeah", "oh", "ooh", "no", "hey")):
                sides = ([w[0] for w in C.R[max(0, g - n):g]], [w[0] for w in C.R[g:g + n]])
                if any(len(q) == n and sum(sim(x, y) >= .3 for x, y in zip(q, m)) >= .75 * n
                       and sum(x == y for x, y in zip(q, m)) >= .5 * n for q in sides):
                    twice += 1
            if here:
                rec.append(sum(x["e"] - x["s"] for x in here))
            if m.count(me) >= nth:
                by.append([x for x in here if norm(x["w"]) == me][nth - 1])
                stretch.append(n)
                same += 1
                doubt += c["heard_by"].get(k, 1) < .1
            elif m:
                alt.append(" ".join(m))
            else:
                silent += 1
        fit, gain = _void(c, len(rec), *_fit(c))
        held = None
        if g and me in HELD:
            t0 = C.R[g - 1][1]
            t1 = C.R[g][1] if g < len(C.R) else t0 + 9
            quiet = sum(max(0, min(b, t1) - max(a, t0)) for a, b, x in ev["sounds"] if x == "-")
            if t1 - t0 >= 1.5 and quiet < .4 * (t1 - t0):
                held = W[g - 1]["w"]
        out.append({"id": c["id"], "kind": "extra", "word": c["w"], "line": view(g, g), "s": c["s"], "same": same,
                    "op": len(op), "alt": alt, "silent": silent, "at": C.voice(by) if 0 < len(by) <= len(op) / 2 else None,
                    "fit": fit, "gain": gain, "place": _room(C, c, g, True, rec), "held": held, "twice": twice,
                    "doubt": doubt, "similar": c["similar_line"], "gap": g,
                    "stretch": median(stretch) if stretch else 1})
    return out


def whole_stretches(its: list[dict], add: set[str]) -> set[str]:
    """Never one or two words out of a longer stretch that the published text does not have."""
    at: dict = {}
    for x in its:
        if x["id"] in add:
            at.setdefault(x["gap"], []).append(x)
    return {x["id"] for xs in at.values() for x in xs if x["stretch"] < 4 or len(xs) >= x["stretch"] / 2}


def respell(ev: dict) -> None:
    """A published word nobody wrote gets the word that the transcripts agree on, if the same line has that one
    elsewhere in the song ("taste" / "tastes"). Changes ev, "published" keeps the old word; doing it twice
    changes nothing more."""
    lines: dict[int, list[dict]] = {}
    for w in ev["words"]:
        lines.setdefault(w["line"], []).append(w)
    texts = [[w["w"] for w in ws] for ws in lines.values()]
    normal = [[norm(w) for w in t] for t in texts]
    for ws, own in zip(lines.values(), normal):
        for k, w in enumerate(ws):
            wrote = [norm(x) for x in w["votes"].values() if x not in (None, "same")]
            alt = max(wrote, key=wrote.count, default="")
            if alt and alt != own[k] and wrote.count(alt) >= SURE:
                twin = next((t for t, n in zip(texts, normal) if n == own[:k] + [alt] + own[k + 1:]), None)
                if twin:
                    w["published"] = w.get("published", w["w"])
                    w["w"] = twin[k]


def rules(its: list[dict]) -> tuple[set[str], set[str]]:
    """(published words to leave out, extra words to add), decided without Jev."""
    out, add = set(), set()
    for x in its:
        written = 0 if (x["at"] or "").startswith("only breath") else x["same"]
        fit, place = (x["fit"] or "")[:4], x["place"] or ""
        if x["kind"] == "text":
            if not written and not x["alt"] and place.startswith("squeezed") and fit not in ("very", "good"):
                out.add(x["id"])
        elif written - x["doubt"] > x["op"] / 2 and not x["held"]:
            add.add(x["id"])
        elif (written >= SURE and not x["held"] and fit in ("very", "good") and x["gain"] == "better with this word"
              and place.startswith("enough")):               # the recognisers were unsure, but the sound models hear it
            add.add(x["id"])
        elif (x["similar"] and fit == "very" and any(alike(a, x["word"]) for a in x["alt"])
              and not place.startswith(("no room", "squeezed"))):
            add.add(x["id"])
    return out, add
