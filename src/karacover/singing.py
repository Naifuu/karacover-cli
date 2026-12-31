"""Singing timing (experimental): the whole song aligned at once to a model trained on singing.

  1. three whole-song alignments (Whisper and the standard timing pull gently, only Whisper pulls, only the
     standard timing pulls); for every line the most plausible of the three is taken
  2. 24 fine alignments (six views of the sound x the line alone or with its neighbours x strict or
     tolerant sounds) vote on the start of every word; Whisper and the standard timing have smaller votes
  3. ends, very short words and syllables are tidied up
  4. with beats and bars: repeated lines are compared, see bars.py

It needs the standard timing as a rough guide. Better than it on some songs, worse on others (see
docs/PIPELINE.md).

`_decode` is a shortened copy of tools/decoder.py from https://github.com/wolfgitpr/HubertFA, commit
b3f086966946255a05b0ccb69c865c8e3e806e0a, Copyright its authors, Apache License 2.0
(http://www.apache.org/licenses/LICENSE-2.0).
"""
from __future__ import annotations

import functools
import re

import numpy as np

from . import models
from .singmodel import VIEWS
from .standard import match
from .syllables import split

SAME = 0.1                           # starts this close are the same place
VOTE = 0.25                          # vote of Whisper and of the standard timing (all 24 runs together: 1)
GUARD = 0.6                          # a place further than this from both of them does not count
FREE, SLOPE, CAP, BOTH = 0.3, 30.0, 150.0, 450.0   # a hint: free within FREE s, then SLOPE per s, at most CAP
                                                   # (BOTH if Whisper and the standard timing know the word)
WHISPER_P = 0.15                     # less sure Whisper words are ignored
MIN_WORD, MIN_SYLLABLE = 0.08, 0.05
EDGE = 0.03                          # a second look that ends this close to the edge of its window found nothing
BREATH = 0.08                        # a breath of at least this length can be cut from a word's start
NO_VOICE, CRAMMED = -30.0, 7.0       # dB below the sung level; syllables per second

VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}
GROUPS = [sorted(VOWELS)] + [g.split() for g in ("s z sh zh ch jh", "t d", "p b", "k g", "f v th dh", "m n ng")]
OTHER_VOICE = -3.0                   # voice that is in no listed word, per frame below the best sound
SWAP = -0.7                          # a sound sung as another one of its group
FLOOR = -5.0                         # one odd frame cannot decide
SPELLED = {
    "sh": "sh", "ch": "ch", "th": "th", "ee": "iy", "oo": "uw", "ou": "aw", "ai": "ey", "ay": "ey", "ng": "ng",
    "a": "ae", "b": "b", "c": "k", "d": "d", "e": "eh", "f": "f", "g": "g", "h": "hh", "i": "ih", "j": "jh",
    "k": "k", "l": "l", "m": "m", "n": "n", "o": "ow", "p": "p", "q": "k", "r": "r", "s": "s", "t": "t",
    "u": "ah", "v": "v", "w": "w", "x": "k", "y": "iy", "z": "z"}
# first letter of a syllable -> sounds it can stand for
LETTER = {k: v.split() for k, v in {
    "b": "b", "c": "k s ch sh", "d": "d t jh", "f": "f", "g": "g jh zh", "h": "hh", "j": "jh", "k": "k n",
    "l": "l", "m": "m", "n": "n", "p": "p f", "q": "k", "r": "r", "s": "s z sh zh", "t": "t d ch th dh sh",
    "v": "v", "w": "w hh", "x": "k z g", "y": "y", "z": "z s"}.items()}
ONSETS = ({("s", x) for x in "twpklmn"} | {(a, "r") for a in ("t", "k", "p", "b", "d", "g", "f", "th")}
          | {(a, "l") for a in "pbkgf"} | {("k", "w"), ("t", "w"), ("d", "w")})


# ---- words to sounds ------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _dictionary() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in models.get("phones-en.txt").read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        word, phones = line.split("\t")[:2]
        o: list[str] = []
        for x in phones.split():
            if x == "_r":
                o[-1] = {"ch": "t", "jh": "d"}.get(o[-1], o[-1])
                o.append("r")
            else:
                o.append({"ax": "ah", "dx": "t"}.get(x, x))
        out.setdefault(word.strip(), o)
    return out


def phones(word: str) -> list[str]:
    d = _dictionary()
    w = re.sub(r"[^a-z'\-]", "", word.lower().replace("’", "'"))
    if re.fullmatch(r"((?:o+h*-)+)o+h*", w):                 # a run: one vowel per pulse
        return ["ow"] * (w.count("-") + 1)
    if re.fullmatch(r"o+h+", w):
        return ["ow"]
    w = w.replace("-", "")
    for c in (w, w.strip("'"), w.replace("'", "")):
        if c in d:
            return d[c]
    for i in range(1, len(w)):
        if w[:i] + "'" + w[i:] in d:
            return d[w[:i] + "'" + w[i:]]
    s = re.sub(r"(.)\1+", r"\1", w)                          # yeaaah
    if s in d:
        return d[s]
    if w.endswith("in'") and w[:-1] + "g" in d:
        return d[w[:-1] + "g"][:-1] + ["n"]
    out, i = [], 0
    while i < len(w):
        g = w[i:i + 2] if w[i:i + 2] in SPELLED else w[i]
        if g in SPELLED:
            out.append(SPELLED[g])
        i += len(g)
    return out or ["ah"]


def syllable_starts(sounds: list, syllables: list[str]) -> list[float] | None:
    """Start of syllables 2..n; the spelling of the syllable picks the consonant."""
    v = [i for i, p in enumerate(sounds) if p[0] in VOWELS]
    if len(v) != len(syllables):
        return None
    out = []
    for n, (a, b) in enumerate(zip(v, v[1:]), 1):
        c, cons = re.sub("[^a-z]", "", syllables[n].lower())[:1], range(a + 1, b)
        k = next((i for i in cons if sounds[i][0] in LETTER.get(c, ())), None)
        if k is None:
            if c in "aeiou" or not len(cons) or c == "n":    # starts with a vowel, or "n't"
                k = b
            elif len(cons) > 1 and (sounds[cons[-2]][0], sounds[cons[-1]][0]) in ONSETS:
                k = cons[-2]
            else:
                k = cons[-1]
        out.append(sounds[k][1])
    return out


# ---- alignments -----------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _search():
    from numba import njit

    @njit(cache=True)
    def search(E, enter, stay, gap, prior, first):
        S, T = E.shape
        back = np.zeros((S, T), np.int8)
        d = np.full(S, -1e18)
        d[0] = E[0, 0]
        if S > 1:
            d[1] = E[1, 0]
        for t in range(1, T):
            n = np.full(S, -1e18)
            for s in range(S):
                b, k = d[s] + (0.0 if gap[s] else stay[t]), 0
                q = enter[t] + (prior[first[s], t] if first[s] >= 0 else 0.0)
                if s > 0 and d[s - 1] + q > b:
                    b, k = d[s - 1] + q, 1
                if s > 1 and gap[s - 1] and d[s - 2] + q > b:
                    b, k = d[s - 2] + q, 2
                n[s] = b + E[s, t]
                back[s, t] = k
            d = n
        s = S - 1
        if d[S - 2] > d[S - 1]:
            s = S - 2
        path = np.zeros(T, np.int32)
        for t in range(T - 1, -1, -1):
            path[t] = s
            s -= back[s, t]
        return path
    return search


def _tolerant(M: np.ndarray, vocab: dict) -> np.ndarray:
    M = M.copy()
    for g in GROUPS:
        i = [vocab[x] for x in g]
        M[i] = np.maximum(M[i], M[i].max(0) + SWAP)
    return M


def _decode(logits, edge, words: list[list[str]], vocab: dict, t0: float, hop: float) -> list:
    """HubertFA's own alignment of a few words in one window: per word [[sound, start, end], ...]."""
    seq, own = [0], [-1]
    names = ["SP"]
    for i, p in enumerate(words):
        seq += [vocab[x] for x in p] + [0]
        names += list(p) + ["SP"]
        own += [i] * len(p) + [-1]
    ids = np.array(seq)
    mask = np.full(logits.shape[0], 1e9)
    mask[ids], mask[0] = 0, 0
    x = logits - mask[:, None]
    m = x.max(0, keepdims=True)
    lp = (x - m - np.log(np.exp(x - m).sum(0, keepdims=True))).astype("float32")[ids]
    e = np.clip(1 / (1 + np.exp(-edge)), 0, 1).astype("float32")
    slope = np.concatenate((np.diff(e), [0]))
    e = (e + np.concatenate(([0], e[:-1]))).clip(0, 1)
    go, stay = np.log(e + 1e-6), np.log(1 - e + 1e-6)
    S, T = lp.shape
    best = np.full(S, -np.inf)                               # best probability of the current sound so far
    dp = np.full((S, T), -np.inf, dtype="float32")
    dp[0, 0] = best[0] = lp[0, 0]
    dp[1, 0] = best[1] = lp[1, 0]
    back = np.full((S, T), -1, np.int32)
    p1, p2, p3 = np.empty(S, "float32"), np.full(S, -np.inf, "float32"), np.full(S, -np.inf, "float32")
    at = np.arange(2, S)
    may_skip = (at - 1 >= S - 1) | (ids[at - 1] == 0)
    for t in range(1, T):
        l, d = lp[:, t], dp[:, t - 1]
        p1[:] = d + l + stay[t]
        p2[1:] = d[:-1] + l[:-1] + go[t] + best[:-1] * (T / S)
        p3[at] = np.where(may_skip, d[:-2] + l[:-2] + go[t] + best[:-2] * (T / S), -np.inf)
        p = np.vstack((p1, p2, p3))
        k = p.argmax(0)
        dp[:, t], back[:, t] = p[k, np.arange(S)], k
        best = np.where(k == 0, np.maximum(best, l), l)
        best[ids == 0] = 0.0
    s = S - 2 if dp[-2, -1] > dp[-1, -1] else S - 1
    order, starts = [], []
    for t in range(T - 1, -1, -1):
        if back[s, t] != 0:
            order.append(s)
            starts.append(t)
            if back[s, t] > 0:
                s -= int(back[s, t])
    order.reverse()
    starts.reverse()
    frame = 1.0 / (1 / hop)
    at_ = np.array(starts, dtype="int32")
    times = frame * np.concatenate([at_.astype("float32") + (slope[at_] / 2).clip(-0.5, 0.5), [T]])
    times = np.clip(times, 0, None)
    out: list = [None] * len(words)
    for i, s in enumerate(order):
        w = own[s]
        if w < 0:
            continue
        a, b = max(0.0, times[i]), times[i + 1]
        if not a < b:
            raise ValueError("a sound without length")
        out[w] = (out[w] or []) + [[names[s], a + t0, b + t0]]
    return out


class _Views:
    """The six views of the sound, averaged for the whole-song search and one by one for the fine runs."""

    def __init__(self, sound: list[dict]):
        z = sound[0]
        self.hop, self.vocab, self.rms, self.act = z["hop"], z["vocab"], z["rms"], z["act"]
        self.raw = [(x["logits"], x["edge"]) for x in sound]
        self.loose = [(_tolerant(L, self.vocab), G) for L, G in self.raw]
        logp = np.mean([L - np.logaddexp.reduce(L, axis=0) for L, _ in self.raw], 0)
        e = [1 / (1 + np.exp(-G)) for _, G in self.raw]
        e = np.mean([np.clip(x + np.r_[0, x[:-1]], 1e-4, 1 - 1e-4) for x in e], 0)
        self.breath = np.mean([x["ap"] for x in sound], 0)
        self.enter, self.stay = np.log(e).astype("f8"), np.log(1 - e).astype("f8")
        self.T = logp.shape[1]
        self.seconds = self.T * self.hop
        # everything is relative to a gap: silence, breath, or a voice that is in no listed word
        gap = np.maximum(np.maximum(logp[0], np.log(self.breath + 1e-6)), logp.max(0) + OTHER_VOICE)
        loose = _tolerant(logp, self.vocab)
        self.E = {p: (np.maximum(loose[i] if i else logp[0], FLOOR) - gap).astype("f8")
                  for p, i in self.vocab.items()}

    def level(self, a: float, b: float) -> float:
        i = int(a / self.hop)
        return float(np.median(self.rms[i:max(i + 1, int(b / self.hop))])) - self.act

    def breaths(self) -> list[tuple[float, float]]:
        d = np.diff(np.r_[0, (self.breath >= 0.5).astype(int), 0])
        return [(a * self.hop, b * self.hop) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])
                if (b - a) * self.hop >= BREATH]

    def whole(self, words: list[list[str]], prior: np.ndarray):
        """All words in one go: per word [[sound, start, end], ...] and its score."""
        st, first = [("g", -1)], [-1]
        for i, p in enumerate(words):
            st += [(x, i) for x in p] + [("g", -1)]
            first += [i] + [-1] * len(p)
        E = np.stack([np.zeros(self.T) if x == "g" else self.E[x] for x, _ in st])
        path = _search()(E, self.enter, self.stay, np.array([x == "g" for x, _ in st]), prior, np.array(first))
        out, score = [[] for _ in words], np.zeros(len(words))
        change = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
        for x, y in zip(change, np.r_[change[1:], self.T]):
            p, i = st[path[x]]
            if i >= 0:
                out[i].append([p, x * self.hop, y * self.hop])
                score[i] += E[path[x], x:y].sum() + self.enter[x] + self.stay[x + 1:y].sum()
        if not all(out):
            raise ValueError("the lyrics are too long for this recording")
        return out, score

    def fine(self, words: list[list[str]], t0: float, t1: float, loose: bool) -> list:
        """The words of a few lines inside a time window, once per view."""
        a, b, out = max(0, int(t0 / self.hop)), min(self.T, int(t1 / self.hop)), []
        for L, G in (self.loose if loose else self.raw):
            try:
                out.append(_decode(L[:, a:b], G[a:b], words, self.vocab, a * self.hop, self.hop))
            except (ValueError, IndexError):                 # no room for the words: this run has no vote
                out.append([None] * len(words))
        return out


# ---- the timing -----------------------------------------------------------------------------------
def _parts(word: str) -> list[str]:
    if re.fullmatch(r"(?i)(o+h*-)+o+h*\W*", word):
        p = word.split("-")
        return [q + "-" for q in p[:-1]] + [p[-1]]
    return split(word) or [word]


def _rough(v: _Views, P, lines_of, std, wh, L):
    """Pass 1: sounds of every word, from the most plausible of three whole-song alignments per line."""
    N, t = len(P), np.arange(v.T) * v.hop
    both = [a is not None and b is not None for a, b in zip(wh, std)]
    cap = [BOTH if x else CAP for x in both]
    slope = [SLOPE * (5 if x else 1) for x in both]
    known = [[x for x in (wh[i], std[i]) if x is not None] for i in range(N)]

    def away(places):
        return np.min([np.abs(t - a) for a in places], 0)

    def prior(mode):
        R = np.zeros((N, v.T))
        for i in range(N):
            if not known[i]:                                 # nobody knows it: near its neighbour in the line
                near = [q for q in range(N) if lines_of[q] == lines_of[i] and known[q]]
                if near:
                    q = min(near, key=lambda q: abs(q - i))
                    R[i] = -np.minimum(CAP, SLOPE * np.maximum(0, away(known[q]) - 1.5))
            elif mode == "joint":
                R[i] = -np.minimum(cap[i], slope[i] * np.maximum(0, away(known[i]) - FREE))
            else:
                own, other, free = (wh[i], std[i], 0.45) if mode == "whisper" else (std[i], wh[i], 0.25)
                R[i] = -np.minimum(400, 300 * np.maximum(0, away([other if own is None else own]) - free))
        return R

    runs = [v.whole(P, prior(m)) for m in ("joint", "whisper", "standard")]
    nsyl = [max(1, sum(p in VOWELS for p in x)) for x in P]

    def judge(run, ix):
        ph, score = run
        s, e = [ph[i][0][1] for i in ix], [ph[i][-1][2] for i in ix]
        total = sum(score[i] for i in ix)
        total -= sum(min([min(cap[i], slope[i] * max(0, abs(x - a) - FREE)) for a in known[i]] or [0])
                     for i, x in zip(ix, s))
        total -= 20.0 * sum(v.level(x, max(y, x + .05)) < NO_VOICE for x, y in zip(s, e))
        for a in range(len(ix) - 2):
            d = (s[a + 3] if a + 3 < len(ix) else e[a + 2]) - s[a]
            total -= 15.0 * (sum(nsyl[ix[a + q]] for q in range(3)) / max(d, .01) > CRAMMED)
        return total

    best: list = []                                          # best choice per line without overlaps
    for li, ix in enumerate(L):
        row = []
        for run in runs:
            s0 = run[0][ix[0]][0][1]
            prev = [(best[-1][b][0] - 200 * max(0, runs[b][0][L[li - 1][-1]][-1][2] - s0 - 0.02), b) if li else (0, b)
                    for b in range(len(runs))]
            b = max(prev)
            row.append((b[0] + judge(run, ix), b[1]))
        best.append(row)
    c, out = max(range(len(runs)), key=lambda c: best[-1][c][0]), [None] * N
    for li in range(len(L) - 1, -1, -1):
        for i in L[li]:
            out[i] = runs[c][0][i]
        c = best[li][c][1]
    return out


def align(lines: list[dict], standard: list[dict], transcript: list[dict], sound: list[dict],
          grid=None) -> tuple[list[dict], list[dict]]:
    """lines: [{"words": [{"w", "added"?}]}], the sung words. standard: timed lines of standard.align().
    grid: beats.Grid for the check of repeated lines, or None.
    Returns (timed lines in the same form, the starts that check moved: [{"word", "old", "new", "expected"}])."""
    lines = [[dict(w) for w in l["words"]] for l in lines if l["words"]]
    W = [w for l in lines for w in l]
    lines_of = [li for li, l in enumerate(lines) for _ in l]
    N, P, text = len(W), [phones(w["w"]) for w in W], [w["w"] for w in W]
    L = [[i for i in range(N) if lines_of[i] == li] for li in range(len(lines))]
    S = [w for l in standard for w in l["words"]]
    H = [w for w in transcript if w["p"] >= WHISPER_P and w["e"] - w["s"] >= MIN_WORD]
    ms = match(text, [w["w"] for w in S])
    std = [None if j is None else S[j]["start"] for j in ms]
    wh = [None if j is None else H[j]["s"] for j in match(text, [w["w"] for w in H])]
    v = _Views(sound)
    ph = _rough(v, P, lines_of, std, wh, L)
    a, b = [p[0][1] for p in ph], [p[-1][2] for p in ph]
    first, last = a[:], b[:]

    # pass 2: the fine runs
    breaths = v.breaths()

    def onset(p):                                            # a breath before the first vowel is not the word
        s0, v0 = p[0][1], next((q for q in p if q[0] in VOWELS), None)
        va, vb = (v0[1], v0[2]) if v0 else (p[-1][2],) * 2
        for x, y in breaths:
            if y > s0 and x <= max(va, s0 + 0.02) and y < vb - 0.03:
                s0 = max(s0, y)
        return s0

    runs: dict[int, dict] = {i: {} for i in range(N)}
    for li, ix in enumerate(L):
        for wide in (0, 1):
            cx = [i for z in range(max(0, li - wide), min(len(L), li + wide + 1)) for i in L[z]]
            before = last[cx[0] - 1] if cx[0] else 0
            after = first[cx[-1] + 1] if cx[-1] + 1 < N else v.seconds
            t0 = max((before + first[cx[0]]) / 2, first[cx[0]] - 1)
            t1 = min((last[cx[-1]] + after) / 2, last[cx[-1]] + 1)
            for loose in (False, True):
                for view, r in zip(VIEWS, v.fine([P[i] for i in cx], t0, t1, loose)):
                    for i in ix:
                        if r[cx.index(i)]:
                            runs[i][(view, wide, loose)] = r[cx.index(i)]

    # the vote: possible places of every word as (time, runs, source, votes)
    NR, node = 4 * len(VIEWS), []
    for i in range(N):
        left, groups = sorted((onset(p), k) for k, p in runs[i].items()), []
        voices = [(x, n) for x, n in ((std[i], "standard"), (wh[i], "whisper")) if x is not None]
        while left:                                          # largest group of runs within SAME
            g = max(([q for q in left if x <= q[0] <= x + SAME] for x, _ in left), key=len)
            left = [q for q in left if q not in g]
            groups.append((float(np.median([q[0] for q in g])), frozenset(k for _, k in g), "runs"))
        if len(voices) == 2 and abs(voices[0][0] - voices[1][0]) > GUARD:
            voices = [max(voices)]                           # they disagree: both tend to fail early
        ref = [x for x, _ in voices] or [first[i]]
        keep = [c for c in groups if min(abs(c[0] - x) for x in ref) <= GUARD]
        for x, n in [*voices, (first[i], "pass 1")]:
            if all(abs(c[0] - x) > SAME for c in keep):
                keep.append((x, frozenset(), n))
        node.append([(*c, len(c[1]) / NR + sum(VOTE for x, _ in voices if abs(c[0] - x) <= 2 * SAME)
                      + (VOTE / 2 if abs(c[0] - first[i]) <= SAME else 0)) for c in keep])

    def step(i, c, d):
        gap, need = d[0] - c[0], 0.03 * len(P[i])
        return (len(c[1] & d[1]) / NR - (5 if gap < 0.03 else 0)
                - (1.0 * (1 - gap / need) if 0 <= gap < need else 0))

    score, back = [[n[3] for n in node[0]]], []
    for i in range(1, N):
        r = [max((score[-1][q] + step(i - 1, c, d), q) for q, c in enumerate(node[i - 1])) for d in node[i]]
        score.append([x + d[3] for (x, _), d in zip(r, node[i])])
        back.append([q for _, q in r])
    c, pick = int(np.argmax(score[-1])), [None] * N
    for i in range(N - 1, -1, -1):
        pick[i] = node[i][c]
        c = back[i - 1][c] if i else 0

    out = _finish(lines, L, v, P, S, ms, ph, runs, pick)
    if grid is None:
        return out, []
    from . import bars
    timed = [w for l in out for w in l["words"]]
    starts = [w["start"] for w in timed]
    placed, t = starts[:], np.arange(v.T) * v.hop

    def look(i, place):                                      # the whole song again, everything else stays near its place
        place = round(place, 2)
        prior = np.array([-np.minimum(400, 300 * np.maximum(0, abs(t - x) - FREE)) for x in starts])
        prior[i] = np.where(abs(t - place) <= bars.FAR, 0, -1e5)
        sounds = v.whole(P, prior)[0][i]
        s = onset(sounds)
        if (abs(s - place) > bars.FAR - EDGE or i and s < placed[i - 1] + MIN_WORD
                or i + 1 < N and s > placed[i + 1] - MIN_WORD):
            return None
        placed[i] = s
        return s, sounds

    share = [len(p[1]) / NR for p in pick]
    hints = list(zip(std, wh))
    voices = [[onset(p) for p in runs[i].values()] + [x for x in hints[i] if x is not None] for i in range(N)]
    alarms = bars.check(text, lines_of, starts, share, hints, voices, look, grid)
    moves = [x for x in alarms if x["new"] is not None]
    if not moves:
        return out, []
    for x in moves:
        runs[x["i"]]["bars"] = x["sounds"]
        pick[x["i"]] = (x["new"], frozenset(["bars"]), "bars", 0.0)
    again = [w for l in _finish(lines, L, v, P, S, ms, ph, runs, pick) for w in l["words"]]
    moved = []
    for x in moves:                                          # only these words change
        w = timed[x["i"]]
        w.pop("syllables", None)
        w.update(again[x["i"]])
        moved.append({"word": w["w"], "old": x["old"], "new": float(w["start"]), "expected": round(x["expected"], 3)})
    for w, n in zip(timed, timed[1:]):                       # the word before ends where it did, or earlier
        if w["end"] > n["start"]:
            _cut(w, n["start"])
    for l in out:
        l["start"], l["end"] = l["words"][0]["start"], l["words"][-1]["end"]
    _valid(timed)
    return out, moved


def _cut(word: dict, end: float) -> None:
    """End a word earlier."""
    word["end"], syl = end, word.get("syllables")
    if syl:
        if end - syl[-1]["start"] < MIN_SYLLABLE:            # no room for the last one: spread them evenly
            t = [round(word["start"] + (end - word["start"]) * k / len(syl), 3) for k in range(len(syl))]
            for k, x in enumerate(syl):
                x["start"], x["end"] = t[k], (t + [end])[k + 1]
        syl[-1]["end"] = end


def _valid(words: list[dict]) -> None:
    if (any(x["end"] > y["start"] + 1e-9 for x, y in zip(words, words[1:]))
            or min(w["end"] - w["start"] for w in words) <= 0.01):
        raise ValueError("words overlap")


def _finish(lines, L, v: _Views, P, S, ms, ph, runs, pick) -> list[dict]:
    """Starts, ends and syllables from the chosen places."""
    lines = [[dict(w) for w in l] for l in lines]
    W, N = [w for l in lines for w in l], len(P)
    a, b = [p[0] for p in pick], [0.0] * len(P)
    for i in range(N - 1):
        if a[i + 1] - a[i] < 0.03:
            a[i + 1] = a[i] + 0.03
    for i in range(N):
        lim = a[i + 1] if i + 1 < N else v.seconds
        g, nx = pick[i][1], pick[i + 1][1] if i + 1 < N else pick[i][1]
        e = [runs[i][k][-1][2] for k in g & nx if runs[i][k][-1][2] <= lim + 0.05]
        if e:
            b[i] = float(np.median(e))
        else:                                                # last moment with voice before the next word
            i0 = int(a[i] / v.hop)
            u = np.arange(i0 + 5, max(int(min(lim, a[i] + 8) / v.hop), i0 + 6))
            u = u[u < len(v.rms)]
            if not len(u):
                b[i] = lim
                continue
            quiet = v.rms[u] <= v.act + NO_VOICE + 5
            h = np.flatnonzero(np.convolve(quiet.astype(int), np.ones(15), "valid") == 15) if len(quiet) >= 15 else []
            b[i] = (u[h[0]] if len(h) else u[-1] + 1) * v.hop
    for i in range(1, N):
        a[i] = max(a[i], a[i - 1] + 0.02)
    for i in range(N - 1):                                   # a very short word borrows from its longer neighbour
        need = MIN_WORD - (a[i + 1] - a[i])
        if need > 0:
            after = (a[i + 2] if i + 2 < N else 1e9) - a[i + 1]
            before = a[i] - a[i - 1] if i else 9
            if after - need >= 2 * MIN_WORD or after >= before:
                a[i + 1] += min(need, max(0, after - MIN_WORD))
            else:
                a[i] -= min(need, max(0, before - MIN_WORD))
    for i in range(1, N):
        a[i] = max(a[i], a[i - 1] + MIN_WORD)
    for i in range(N):
        lim = a[i + 1] if i + 1 < N else v.seconds
        b[i] = min(max(b[i], a[i] + MIN_WORD), lim)
        if 0 < lim - b[i] < 0.1:
            b[i] = lim

    # syllables
    for i, w in enumerate(W):
        s, e, parts = round(a[i], 3), round(b[i], 3), _parts(w["w"])
        w["start"], w["end"] = s, e
        w.pop("syllables", None)
        if len(parts) < 2:
            continue
        if pick[i][1]:
            cs = [c for c in (syllable_starts(runs[i][k], parts) for k in pick[i][1]) if c]
            cs = [float(np.median(z)) for z in zip(*cs)]
        elif pick[i][2] == "standard":
            o = S[ms[i]].get("syllables") or []
            cs = [q["start"] for q in o[1:]] if len(o) == len(parts) else None
        else:
            cs = syllable_starts(ph[i], parts)
        if not cs or any(y - x < MIN_SYLLABLE for x, y in zip([s, *cs], [*cs, e])):
            cs = [s + (e - s) * q / len(parts) for q in range(1, len(parts))]
        t = [s, *(round(x, 3) for x in cs), e]
        w["syllables"] = [{"s": q, "start": t[z], "end": t[z + 1]} for z, q in enumerate(parts)]

    for li in range(len(L) - 1):                             # an added word that touches the next line is part of it
        i = L[li][-1]
        if (W[i].get("added") and len(L[li]) > 1 and a[i + 1] - b[i] < a[i] - b[i - 1] - 0.02
                and a[i + 1] - b[i] < 0.1):
            lines[li + 1].insert(0, lines[li].pop())
    _valid(W)
    return [{"text": " ".join(w["w"] for w in l), "start": l[0]["start"], "end": l[-1]["end"],
             "words": [{k: w[k] for k in ("w", "start", "end", "syllables") if k in w} for w in l]} for l in lines]
