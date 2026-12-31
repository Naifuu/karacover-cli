"""What the recording shows about every word that might be sung.

Input: the draft of standard.follow() with its timing, six Whisper transcripts, the letter models and the
singing model. Output, per word of the published text and per extra word a transcript wrote (or a similar
line of the song has):
  - which transcripts wrote it
  - where it would have to be, how much room and how much voice there is
  - how well its sound fits there, as a rank among random words of the same length

Nothing is decided here; facts.py turns this into facts in words, words.py decides.
"""
from __future__ import annotations

import difflib
import functools
import random
import re
from importlib import resources

import numpy as np

from .singing import phones
from .singmodel import VIEWS
from .sound import Letters, Sound

VOICED = -33                         # dB
VOWELS = "aa ae ah ao aw ay eh er ey ih iy ow oy uh uw".split()
RANDOM_WORDS = 20


def plain(word: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"(.)\1{2,}", r"\1", word.lower()))


def sim(a, b) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


@functools.lru_cache(maxsize=1)
def word_pool() -> list[str]:
    """About 1000 common words of songs, in alphabetical order."""
    return resources.files("karacover").joinpath("wordpool.txt").read_text(encoding="utf-8").split()


@functools.lru_cache(maxsize=1)
def _search():
    from numba import njit

    @njit(cache=True)
    def search(X, silent):
        n, m = X.shape
        back = np.zeros((m, n), np.int8)
        d = np.full(n, -1e9)
        d[0] = X[0, 0]
        d[1] = X[1, 0]
        for t in range(1, m):
            new = np.empty(n)
            for j in range(n):
                b, k = d[j], 0
                if j > 0 and d[j - 1] > b:
                    b, k = d[j - 1], 1
                if j > 1 and silent[j - 1] and d[j - 2] > b:
                    b, k = d[j - 2], 2
                new[j] = b + X[j, t]
                back[t, j] = k
            d = new
        j = n - 1 if d[n - 1] >= d[n - 2] else n - 2
        path = np.zeros(m, np.int64)
        for t in range(m - 1, -1, -1):
            path[t] = j
            j -= back[t, j]
        return path
    return search


class _Singing:
    """Sounds of the singing model, averaged over the 28 s and the 12 s windows."""

    def __init__(self, views: list[dict]):
        a, b = views[VIEWS.index("28")], views[VIEWS.index("12")]
        self.vocab, self.breath = a["vocab"], a["ap"]
        lp = []
        for v in (a, b):
            x = v["logits"] - v["logits"].max(0)
            lp.append(x - np.log(np.exp(x).sum(0)))
        self.T = min(x.shape[1] for x in lp)
        self.logp = (lp[0][:, :self.T] + lp[1][:, :self.T]) / 2
        rel = np.maximum(self.logp - self.logp.max(0), -4.0)
        i = [self.vocab[p] for p in VOWELS]
        self.R = rel.copy()
        self.R[i] = np.maximum(rel[i], rel[i].max(0) - .7)   # another vowel may stand in at a small cost

    @functools.cached_property
    def _dict(self):
        import cmudict
        full = cmudict.dict()
        return full, {k.replace("'", ""): v for k, v in full.items() if "'" in k}

    def ids(self, word: str) -> list[int] | None:
        full, bare = self._dict
        w = re.sub(r"[^a-z']", "", re.sub(r"(.)\1{2,}", r"\1", word.lower().replace("’", "'"))).strip("'")
        v = full.get(w) or bare.get(re.sub("[^a-z]", "", word.lower()))
        if not v:
            return None
        return [self.vocab[q] for q in (re.sub(r"\d", "", p).lower() for p in v[0]) if q in self.vocab]

    def path(self, words: list[list[int]], a: float, b: float):
        """Best path through the words with optional silence between them: (first frame, scores, owners, path)."""
        f0, f1 = max(0, int(a * 100)), min(self.T, int(b * 100))
        st, own = [], []
        for w, p in enumerate(words):
            st += [0, *p]
            own += [-1] + [w] * len(p)
        st.append(0)
        own.append(-1)
        if f1 - f0 < 3 * len(st):
            return None
        X, own = self.R[st][:, f0:f1], np.array(own)
        return f0, X, own, _search()(X.astype(np.float64), own < 0)

    def score(self, words, a, b) -> float | None:
        """Sum over the sounds of their mean frame score, so that a held note counts once."""
        r = self.path(words, a, b)
        if r is None:
            return None
        _, X, own, path = r
        return float(np.sum([X[i][path == i].mean() for i in range(len(own)) if own[i] >= 0 and (path == i).any()]))

    def spans(self, words, a, b) -> list[list[float]] | None:
        r = self.path(words, a, b)
        if r is None:
            return None
        f0, _, own, path = r
        at = own[path]
        return [[(f0 + np.where(at == w)[0][0]) / 100, (f0 + np.where(at == w)[0][-1] + 1) / 100]
                for w in range(len(words))]

    def sounds(self) -> list[list]:
        """What the model hears without knowing the words: [start, end, phone]; "-" = silence."""
        names = {v: k for k, v in self.vocab.items()}
        names[0] = "-"
        lp, n = self.logp, len(self.logp)
        d, back = lp[:, 0].copy(), np.zeros((self.T, n), np.int16)
        for t in range(1, self.T):
            j = int(d.argmax())
            other = d[j] - 3                                 # another sound costs 3
            stay = d >= other
            back[t] = np.where(stay, np.arange(n), j)
            d = np.where(stay, d, other) + lp[:, t]
        j, path = int(d.argmax()), np.zeros(self.T, int)
        for t in range(self.T - 1, -1, -1):
            path[t] = j
            j = back[t, j]
        out, t = [], 0
        while t < self.T:
            u = t
            while u < self.T and path[u] == path[t]:
                u += 1
            if u - t >= 3:
                out.append([round(t / 100, 2), round(u / 100, 2), names[path[t]]])
            t = u
        return out


def _letter_score(em: Letters, words: list[str], a: float, b: float):
    """(log-likelihood, start of every word) of a word list inside a window."""
    import torch
    import torchaudio.functional as F
    f0, f1 = max(0, int(a * em.fps)), min(int(b * em.fps), em.logp.shape[0])
    ids = [[em.index[c] for c in w if c in em.index] for w in words]
    tk = [t for x in ids for t in x]
    if not tk or f1 - f0 < 2 * len(tk) + 2:
        return None
    part = em.logp[f0:f1]
    ali, _ = F.forced_align(part.unsqueeze(0), torch.tensor([tk], dtype=torch.int32), blank=0)
    sc = part.gather(1, ali[0].unsqueeze(1).long())[:, 0]
    spans, out, k = F.merge_tokens(ali[0], sc.exp(), blank=0), [], 0
    for x in ids:
        out.append((f0 + spans[k].start) / em.fps if x else None)
        k += len(x)
    return float(sc.sum()), out


def _against(transcript: list[dict], base: list[dict], mid: list[float]) -> dict[int, int]:
    """Base word -> transcript word, in order, by spelling and time."""
    n, N = len(transcript), len(base)
    D, back = np.full((n + 1, N + 1), np.inf), np.zeros((n + 1, N + 1), int)
    D[0], D[:, 0] = np.arange(N + 1), np.arange(n + 1)
    back[0], back[1:, 0] = 2, 1
    cost: dict = {}
    for i in range(1, n + 1):
        t = transcript[i - 1]
        a, tm = plain(t["w"]), (t["s"] + min(t["e"], t["s"] + .6)) / 2
        for j in range(1, N + 1):
            dt, c = abs(tm - mid[j - 1]), np.inf
            if dt < 2.0:
                b = base[j - 1]["n"]
                if (a, b) not in cost:
                    cost[a, b] = 0 if a == b else (.6 if sim(a, b) >= .6 else 1.3)
                c = cost[a, b] + .3 * dt
            o = (D[i - 1, j - 1] + c, D[i - 1, j] + 1, D[i, j - 1] + 1)
            k = int(np.argmin(o))
            D[i, j], back[i, j] = o[k], k
    m, i, j = {}, n, N
    while i or j:
        k = back[i, j]
        if k == 0:
            m[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return m


def _base(draft: dict, timed: list[list], seconds: float) -> tuple[list[dict], list[dict]]:
    """Published words in sung order (words the draft dropped included, words it added left out)."""
    base, lines = [], []
    for l, times in zip(draft["lines"], timed):
        if l.get("li") is None:
            continue
        off = draft["official"][l["li"]]
        blocks = difflib.SequenceMatcher(None, [w["w"] for w in l["words"]], off, autojunk=False).get_matching_blocks()
        own = {k for m in blocks for k in range(m.a, m.a + m.size)}
        ids = []
        for k, (w, t) in enumerate(zip(l["words"], times)):
            if k in own:
                ids.append(len(base))
                base.append({"w": w["w"], "n": plain(w["w"]), "line": len(lines), "sung": t is not None,
                             "t": (t["start"], t["end"]) if t else None, "entry": w})
        if ids:
            lines.append({"li": l["li"], "ids": ids, "text": " ".join(base[i]["w"] for i in ids)})
    for i, b in enumerate(base):                             # a dropped word: the seam between its neighbours
        if b["t"] is None:
            p = next((base[k]["t"][1] for k in range(i - 1, -1, -1) if base[k]["t"]), 0)
            q = next((base[k]["t"][0] for k in range(i + 1, len(base)) if base[k]["t"]), seconds)
            b["t"] = (min(p, q), max(p, q))
    return base, lines


def _candidates(draft, base, lines, transcripts) -> list[dict]:
    """Extra words: written by a transcript, or present in a similar line of the lyrics."""
    N = len(base)
    mid = [(b["t"][0] + min(b["t"][1], b["t"][0] + .6)) / 2 for b in base]
    extras = []
    for b in base:
        b["votes"] = {}
    for name, words in transcripts.items():
        T = [w for w in words if plain(w["w"])]
        m = _against(T, base, mid)
        inv, last = {v: k for k, v in m.items()}, -1
        for i, b in enumerate(base):
            b["votes"][name] = None if i not in m else "same" if plain(T[m[i]]["w"]) == b["n"] else T[m[i]]["w"]
        for i, w in enumerate(T):
            if i in inv:
                last = inv[i]
                continue
            nxt = next((inv[k] for k in range(i + 1, len(T)) if k in inv), N)
            slot = last                                      # after which base word; between unheard ones by time
            for k in range(last + 1, nxt):
                if mid[k] < w["s"]:
                    slot = k
            extras.append({"n": plain(w["w"]), "w": w["w"].strip(' .,!?"'), "s": w["s"], "e": w["e"], "p": w["p"],
                           "slot": slot, "src": name})
    for b in base:
        b["V"] = sum(x is not None and (x == "same" or sim(plain(x), b["n"]) >= .6) for x in b["votes"].values())

    clusters: list[dict] = []                                # the same word at the same time in several transcripts
    for x in sorted(extras, key=lambda x: x["s"]):
        c = next((c for c in clusters if c["n"] == x["n"] and abs(np.median([y["s"] for y in c["x"]]) - x["s"]) < .6
                  and x["src"] not in {y["src"] for y in c["x"]}), None)
        if c:
            c["x"].append(x)
        else:
            clusters.append({"n": x["n"], "x": [x]})
    out = []
    for c in clusters:
        slots, forms = [x["slot"] for x in c["x"]], [x["w"] for x in c["x"]]
        out.append({"n": c["n"], "w": max(forms, key=forms.count), "slot": max(sorted(set(slots)), key=slots.count),
                    "s": float(np.median([x["s"] for x in c["x"]])), "e": float(np.median([x["e"] for x in c["x"]])),
                    "src": {x["src"]: x["p"] for x in c["x"]}, "sib": None})
    published = [[(w, plain(w)) for w, o in zip(l, op) if not o] for l, op in zip(draft["official"], draft["optional"])]
    for L in lines:
        cur = [base[i]["n"] for i in L["ids"]]
        for lw in published:
            lo = [n for _, n in lw]
            if lo == cur or sim(cur, lo) < .7:
                continue
            for tag, a, _, c, d in difflib.SequenceMatcher(None, cur, lo, autojunk=False).get_opcodes():
                if tag != "insert" or d - c > 2:
                    continue
                slot = L["ids"][a] - 1 if a < len(cur) else L["ids"][-1]
                for k in range(c, d):
                    old = next((x for x in out if x["n"] == lo[k] and x["slot"] == slot), None)
                    if old:
                        old["sib"] = True
                    else:
                        t = base[slot]["t"][1] if slot >= 0 else 0
                        out.append({"n": lo[k], "w": lw[k][0].strip(".,!?"), "slot": slot, "s": t, "e": t, "src": {},
                                    "sib": True})
    return out


def _letter_ranks(base, cands, sound: Sound, pool: list[str]) -> None:
    rnd, by_len = random.Random(0), {}
    for w in dict.fromkeys(re.sub("[^a-z]", "", w) for w in pool):
        by_len.setdefault(len(w), []).append(w)
    N = len(base)

    def kept(i):
        return base[i]["V"] > 0

    def window(i0, i1):
        lo, hi = base[min(N - 1, max(0, i0))]["t"], base[min(N - 1, i1)]["t"]
        return lo[0] - .15, min(hi[1], hi[0] + 2) + .15

    def rank(w, pre, post, a, b):
        r = {}
        for k, em in sound.letters.items():
            with_, without = _letter_score(em, [*pre, w, *post], a, b), None
            if pre or post:
                without = _letter_score(em, [*pre, *post], a, b)
            if not with_ or not without:
                r[k] = None
                continue
            some = [x for x in by_len.get(len(w), []) if x != w]
            some = rnd.sample(some, min(RANDOM_WORDS, len(some)))
            s = [_letter_score(em, [*pre, x, *post], a, b) for x in some]
            r[k] = {"llr": (with_[0] - without[0]) / len(w), "at": with_[1][len(pre)],
                    "better": sum(1 for x in s if x and x[0] > with_[0]), "of": len(some)}
        return r

    names = lambda ks: [base[k]["n"] for k in ks]  # noqa: E731
    for i, b in enumerate(base):
        p = [k for k in range(max(0, i - 6), i) if kept(k)][-2:]
        q = [k for k in range(i + 1, min(N, i + 7)) if kept(k)][:2]
        b["letters"] = rank(b["n"], names(p), names(q), *window((p or [i])[0], (q or [i])[-1]))
    for c in cands:
        s = c["slot"]
        p = [k for k in range(max(0, s - 5), s + 1) if kept(k)][-2:]
        q = [k for k in range(s + 1, min(N, s + 7)) if kept(k)][:2]
        a, b = window((p or [s + 1])[0], (q or [s])[-1])
        if c["src"]:
            a, b = min(a, c["s"] - .2), max(b, c["e"] + .2)
        if p and q and base[q[0]]["t"][0] - base[p[-1]]["t"][1] > 3:       # long pause: only near the heard time
            a, b = max(a, c["s"] - 3), min(b, c["e"] + 3)
            p = [k for k in p if base[k]["t"][0] >= a]
            q = [k for k in q if base[k]["t"][0] + .3 <= b]
        c["letters"] = rank(c["n"], names(p), names(q), a, b)
        if not c["src"]:
            z = [r["at"] for r in c["letters"].values() if r and r["at"] is not None]
            if z:
                c["s"] = c["e"] = float(np.mean(z))
        pl = base[max(s, 0)]["line"]                         # its line: the nearer neighbour in time
        nl = base[s + 1]["line"] if s + 1 < N else pl
        near = (s >= 0 and s + 1 < N and c["s"] - min(base[s]["t"][1], base[s]["t"][0] + 1.5)
                < base[s + 1]["t"][0] - c["e"])
        c["line"] = pl if pl == nl or near else nl


def _sing_ranks(base, cands, sg: _Singing, pool: list[str]) -> None:
    rnd, by_len, N = random.Random(0), {}, len(base)
    for w in pool:
        p = sg.ids(w)
        if p:
            by_len.setdefault(len(p), {})[tuple(p)] = w

    def rank(w, p, q, a, b):
        x, P, Q = sg.ids(w), [sg.ids(base[k]["w"]) for k in p], [sg.ids(base[k]["w"]) for k in q]
        if not x or None in P or None in Q:
            return None
        own = sg.score([*P, x, *Q], a, b)
        if own is None:
            return None
        some = [list(z) for z in by_len.get(len(x), {}) if list(z) != x]
        some = rnd.sample(some, min(RANDOM_WORDS, len(some)))
        if not some:
            return None
        return [sum((sg.score([*P, z, *Q], a, b) or -1e9) > own for z in some), len(some)]

    def near(l, r):
        return ([k for k in range(max(0, l - 5), l + 1) if base[k]["V"] > 0][-2:],
                [k for k in range(r, min(N, r + 6)) if base[k]["V"] > 0][:2])

    def window(p, q, d):
        h = base[(q or [d])[-1]]["t"]
        return base[(p or [d])[0]]["t"][0] - .15, min(h[1], h[0] + 2) + .15

    for i, b in enumerate(base):
        p, q = near(i - 1, i + 1)
        b["sing"] = rank(b["w"], p, q, *window(p, q, i))
    for c in cands:
        c["sing"] = None
        if c["voiced"] < .2:
            continue
        p, q = near(c["slot"], c["slot"] + 1)
        a, b = window(p, q, max(c["slot"], 0))
        if c["src"]:
            a, b = min(a, c["s"] - .2), max(b, c["e"] + .2)
        a, b = max(a, c["s"] - 3), min(b, c["e"] + 3)
        p, q = [j for j in p if base[j]["t"][0] >= a], [j for j in q if base[j]["t"][0] + .3 <= b]
        c["sing"] = rank(c["w"], p, q, a, b)


def _places(base, lines, cands, sg: _Singing, sound: Sound) -> None:
    db, voiced, breath, N = sound.db, sound.voiced, sg.breath, len(base)
    M = min(len(voiced), len(db), len(breath))
    back = {v: k for k, v in sg.vocab.items() if v}

    def sounds(w):
        x = sg.ids(w) or sg.ids(re.sub(r"(.)\1+", r"\1", w))
        if not x:                                            # not in the dictionary: spelled out
            x = [sg.vocab[p] for p in phones(w)]
        return [i for i in x if i in back]

    def level(spans):
        v = np.sort(np.concatenate([db[int(u * 100):max(int(w * 100), int(u * 100) + 3)] for u, w in spans]))
        return float(np.median(v[-max(3, len(v) // 2):]))

    def measure(a, b, ref):
        i = int(a * 100)
        j = min(M, max(int(b * 100), i + 1))
        if j <= i:
            return None
        return {"a": round(a, 2), "b": round(b, 2), "pitch": round(float(voiced[i:j].sum() / 100), 2),
                "db": round(float(10 * np.log10(np.mean(10 ** (db[i:j] / 10))) - ref), 1)}

    P = [sounds(b["w"]) for b in base]
    for b in base + cands:
        b["place"] = b["sounds"] = None
    for L in lines:
        ids = L["ids"]
        seq = [i for i in range(max(0, ids[0] - 1), min(N, ids[-1] + 2)) if P[i]]
        if not seq:
            continue
        end = base[seq[-1]]["t"]
        spans = sg.spans([P[i] for i in seq], base[seq[0]]["t"][0] - .15, min(end[1], end[0] + 1.5) + .15)
        if not spans:
            continue
        for x, i in enumerate(seq):
            if i in ids:
                around = [spans[k] for k in (x - 1, x + 1) if 0 <= k < len(seq)] or [spans[x]]
                base[i]["place"], base[i]["sounds"] = measure(*spans[x], level(around)), len(P[i])
    for c in cands:
        if c["voiced"] < .2:
            continue
        p, q, x = c["slot"], c["slot"] + 1, sg.ids(c["w"])
        seq = [i for i in (p, q) if 0 <= i < N and P[i]]
        if not x or not seq:
            continue
        a = base[seq[0]]["t"][0] - .1 if p in seq else c["s"] - .5
        b = min(base[q]["t"][1], base[q]["t"][0] + 1.5) + .1 if q in seq else c["e"] + .5
        if c["src"] and base[max(p, 0)]["t"][1] + 3 < c["s"]:
            a, seq = c["s"] - 1., [i for i in seq if i != p]
        if c["src"] and q < N and base[q]["t"][0] - 3 > c["e"]:
            b, seq = c["e"] + 1., [i for i in seq if i != q]
        spans = sg.spans([P[i] for i in seq if i == p] + [x] + [P[i] for i in seq if i == q], a, b)
        if spans:
            j = 1 if p in seq else 0
            around = [z for n, z in enumerate(spans) if n != j]
            c["place"] = measure(*spans[j], level(around) if around else -17.)


def collect(draft: dict, timed: list[list], transcripts: dict[str, list[dict]], sound: Sound, views: list[dict],
            pool: list[str] | None = None) -> dict:
    """draft: standard.follow(); timed: standard.timed() of it."""
    pool, sg = pool or word_pool(), _Singing(views)
    base, lines = _base(draft, timed, len(sound.db) / 100)
    if not base:
        raise ValueError("no published word was heard")
    cands = _candidates(draft, base, lines, transcripts)
    base_ok = [b for b in base if b["n"]]
    if len(base_ok) != len(base):
        raise ValueError("a published word has no letters")
    _letter_ranks(base, cands, sound, pool)
    for c in cands:
        i = int(c["s"] * 100)
        z = sound.db[i:max(int(min(c["e"], c["s"] + 1) * 100), i + 5)]
        c["voiced"] = float((z > VOICED).mean()) if len(z) else 0.0
    _sing_ranks(base, cands, sg, pool)
    _places(base, lines, cands, sg, sound)

    words, far = [], []
    for i, b in enumerate(base):
        s = b["place"]["a"] if b["place"] else round(float(b["t"][0]), 2)
        if b["place"] and b["V"] >= 3:                       # placed where no transcript heard it
            z = [abs(x["s"] - s) for t in transcripts.values() for x in t if plain(x["w"]) == b["n"]
                 and abs(x["s"] - s) < 4]
            if z and min(z) >= .6:
                far.append(f"w{i}")
        words.append({"id": f"w{i}", "w": b["w"], "line": b["line"], "s": s, "place": b["place"], "n_sounds": b["sounds"],
                      "rank_singing_model": b["sing"], "letter_models": b["letters"], "votes": b["votes"],
                      "t": b["t"], "sung": b["sung"]})
    extra = [{"id": f"c{k}", "w": c["w"], "after": f"w{c['slot']}", "line": c["line"], "s": c["s"], "e": c["e"],
              "heard_by": c["src"], "similar_line": bool(c["sib"]), "place": c["place"],
              "rank_singing_model": c["sing"], "letter_models": c["letters"]} for k, c in enumerate(cands)]
    return {"words": words, "extra": extra, "transcripts": transcripts, "sounds": sg.sounds(), "far": far,
            "loudness": [round(float(x), 1) for x in sound.db], "breath": [round(float(x), 2) for x in sg.breath]}
