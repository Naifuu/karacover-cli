"""Standard timing: section-by-section alignment of the sung words to the vocal stem.

  1. sections()     the stem is cut where the voice pauses; a long section is cut again at the deepest
                    gap between two notes, never inside a note
  2. follow()       the official lyrics are laid along a Whisper transcript: lines may repeat or be
                    skipped, sung brackets and ad-libs are added. This is a draft of the sung words
     fixed()        or: the words are given (checked words, or the user's own lyrics); all are kept
  3. align()        every word goes to a section, then letters are aligned inside each section by two
                    CTC models. A Whisper time only pulls a word where the second model agrees with it.
                    Words start at the voice's onset and end where it stops; syllables are cut at note
                    changes

A sung line is {"text", "words": [{"w", "t": (start, end) from Whisper or None, "ti": index of the
transcript word or None, ...}]}; "li" is the official line it comes from.
"""
from __future__ import annotations

import copy
import difflib
import re

import numpy as np

from .sound import Letters, Sound
from .syllables import split

GATE_ON, GATE_OFF = -28, -33         # dB: the voice starts / stops
MIN_SILENCE, MIN_SECTION, MAX_SECTION = 0.20, 0.12, 5.0
ADLIB = {"yeah", "oh", "ooh", "hey", "whoa", "ah", "uh", "mm", "la", "da", "na"}
HINT_P = 0.95                        # Whisper words at least this sure give a time hint
HINT_FREE, HINT_COST = 0.25, 0.3     # no cost within this many seconds, then this much per frame
AGREE = 0.15                         # the second model agrees with Whisper's start
DROP_P = 0.3                         # an unheard word squeezed between two heard ones needs this confidence
TAIL_DB, TAIL_GAP = 12, 0.15         # a word ends where the level falls this much, if that leaves a gap
SYLLABLE_OFF = 1.0                   # a note change further from the letters than this is not the syllable
SLIPPED, FAR_OFF = 1.0, 2.5          # seconds from the whole-song pass: suspicious, very suspicious
CLEARER = 0.35                       # and its place must be this much clearer (mean letter probability)


def letters_of(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")


# ---- sections ------------------------------------------------------------------------------------
def sections(db: np.ndarray, notes: list, heard: list[dict]) -> list[list[float]]:
    n = len(db)
    voice, on = np.zeros(n, bool), False
    for i, x in enumerate(db):
        on = (x > GATE_ON) if not on else (x > GATE_OFF)
        voice[i] = on
    i = 0
    while i < n:                                             # close short silences
        if voice[i]:
            i += 1
            continue
        j = i
        while j < n and not voice[j]:
            j += 1
        if i > 0 and j < n and (j - i) * 0.01 < MIN_SILENCE:
            voice[i:j] = True
        i = j
    found, i = [], 0
    while i < n:
        if not voice[i]:
            i += 1
            continue
        j = i
        while j < n and voice[j]:
            j += 1
        if (j - i) * 0.01 >= MIN_SECTION:
            found.append([round(i * 0.01, 2), round(j * 0.01, 2)])
        i = j
    smooth = np.convolve(db, np.ones(5) / 5, "same")

    def cut(a, b):
        if b - a <= MAX_SECTION:
            return [[a, b]]
        best = None
        for (_, g0, _), (g1, _, _) in zip(notes, notes[1:]):
            if g1 - g0 < 0.03 or g0 < a + 1.0 or g1 > b - 1.0:
                continue
            i0, i1 = int(g0 * 100), max(int(g1 * 100), int(g0 * 100) + 1)
            k = i0 + int(np.argmin(smooth[i0:i1 + 1]))
            t = k / 100
            # a deeper dip and a longer gap are better; not inside a transcribed word; not at the edge
            cost = smooth[k] - np.median(smooth[max(0, k - 50):k + 50]) - 3 * min(g1 - g0, 0.3) / 0.1
            if any(w["s"] + 0.1 < t < w["e"] - 0.1 for w in heard):
                cost += 6
            cost += 4 * (abs((t - a) - (b - t)) / (b - a))
            if best is None or cost < best[0]:
                best = (cost, t)
        if best is None:
            return [[a, b]]
        t = round(best[1], 2)
        return cut(a, t) + cut(t, b)

    return [c for a, b in found for c in cut(a, b)]


# ---- which words are sung: draft from the official lyrics and one transcript ---------------------
def official_lines(text: str) -> list[list[tuple[str, int]]]:
    """Lines of (word, bracket group); group 0 = not in brackets. A bracket may close on a later line."""
    lines, group, count = [], 0, 0
    for raw in text.splitlines():
        if not raw.strip():
            group = 0
            continue
        ws = []
        for tok in re.findall(r"\(|\)|[^\s()]+", raw.replace("-", " ")):
            if tok == "(":
                count += 1
                group = count
            elif tok == ")":
                group = 0
            elif re.search(r"[A-Za-z]", tok):
                ws.append((tok, group))
            elif ws and not group:
                ws[-1] = (ws[-1][0] + tok, ws[-1][1])
        lines.append(ws)
    return lines


def follow(text: str, transcript: list[dict]) -> dict:
    """{"lines": sung lines, "official": words per official line, "optional": bracket flags,
    "transcript": the transcript words used, "hidden": which of them are backing vocals that are not shown}.
    The transcript may be the one of heard.merge()."""
    lines = official_lines(text)
    P = [(li, wi) for li, l in enumerate(lines) for wi in range(len(l))]
    N = len(P)
    T = [w for w in transcript if letters_of(w["w"])]
    if not N or not T:
        raise ValueError("no lyrics or no transcript to follow")
    word = [re.sub(r"(.)\1{2,}", r"\1", letters_of(lines[li][wi][0])) for li, wi in P]   # Ooooh -> oh
    opt = [lines[li][wi][1] for li, wi in P]
    first = {li: k for k, (li, _) in reversed(list(enumerate(P)))}
    last = {li: k for k, (li, _) in enumerate(P)}
    skip = lambda a, b: sum(0.15 if opt[k] else 1.0 for k in range(a, b))  # noqa: E731
    # cost of going from official word q to official word p; row N = the start
    go = np.full((N + 1, N), np.inf)
    for p in range(N):
        lp = P[p][0]
        head = skip(first[lp], p)
        go[N, p] = head + (0 if lp == 0 else 1.0)
        for q in range(N):
            lq = P[q][0]
            if lq == lp and q < p:
                go[q, p] = skip(q + 1, p)
            else:
                go[q, p] = skip(q + 1, last[lq] + 1) + (0.3 if lp == lq + 1 else 1.5) + head
    costs: dict = {}

    def mishear(a, b):
        if (a, b) not in costs:
            if a == b:
                c = 0.0
            elif (a in ADLIB) != (b in ADLIB):               # an "oh" is not a misheard lyric word
                c = 3.0
            else:
                r = difflib.SequenceMatcher(None, a, b).ratio()
                c = 0.4 if r >= 0.75 else 0.8 if r >= 0.5 else 1.2
            costs[a, b] = c
        return costs[a, b]

    D = np.full(N + 1, np.inf)
    D[N] = 0
    back = []
    for t in T:
        h = letters_of(t["w"])
        forms = t.get("alts") or [h]                         # several transcripts: any of their spellings may be right
        M = D[:, None] + go
        arg = M.argmin(0)
        best = M[arg, range(N)] + np.array([min(mishear(f, word[p]) for f in forms) for p in range(N)])
        extra = D + (0.4 if h in ADLIB else 1.5)
        new, src, kind = np.full(N + 1, np.inf), np.zeros(N + 1, int), np.zeros(N + 1, int)
        new[:N], src[:N] = best, arg
        better = extra < new
        new[better], src[better], kind[better] = extra[better], np.arange(N + 1)[better], 1
        back.append((src, kind))
        D = new
    s = int((D + np.array([skip(p + 1, last[P[p][0]] + 1) for p in range(N)] + [0])).argmin())
    path = []                                                # (transcript word, official word or None)
    for t in range(len(T) - 1, -1, -1):
        src, kind = back[t]
        path.append((t, None if kind[s] else s))
        s = src[s]
    path.reverse()

    # brackets mark backing vocals, echoes and asides alike. One is sung by the lead if at least half of
    # it was heard and it is new text; if it only repeats words around it, it is an echo and stays hidden
    hit = {p for _, p in path if p is not None}
    for g in range(1, max(opt) + 1):
        ks = [k for k in range(N) if opt[k] == g]
        if len(ks) < 3:
            continue
        l0, l1 = P[ks[0]][0], P[ks[-1]][0]
        near = {word[k] for k in range(N) if l0 - 1 <= P[k][0] <= l1 + 1 and opt[k] != g}
        if sum(k in hit for k in ks) / len(ks) >= 0.5 and sum(word[k] in near for k in ks) / len(ks) < 0.7:
            for k in ks:
                li, wi = P[k]
                opt[k] = 0
                lines[li][wi] = (lines[li][wi][0], 0)
    # a word the official line lacks ("one MORE night") is shown if it stands between two matched words
    # of one line, belongs to the song's vocabulary and Whisper is sure of it
    vocabulary = {word[k] for k in range(N) if not opt[k]}
    added = {}
    for j in range(1, len(path) - 1):
        t, p = path[j]
        a, b = path[j - 1][1], path[j + 1][1]
        if p is not None or a is None or b is None or P[a][0] != P[b][0] or b <= a:
            continue
        if T[t]["p"] >= 0.9 and T[t]["e"] - T[t]["s"] >= 0.08 and letters_of(T[t]["w"]) in vocabulary:
            added[path[j - 1][0]] = t

    occ, prev = [], None                                     # occurrences of official lines, and ad-libs
    for j, (t, p) in enumerate(path):
        if p is None:
            nxt = next((q for _, q in path[j + 1:] if q is not None), None)
            if (nxt is not None and prev is not None and P[nxt][0] == P[prev][0] and nxt > prev and occ
                    and "map" in occ[-1]):
                continue                                     # an "oh" inside a line does not split it
            if letters_of(T[t]["w"]) in ADLIB and T[t].get("sure", True):
                if occ and "adlib" in occ[-1] and T[t]["s"] - T[occ[-1]["adlib"][-1]]["e"] < 1.5:
                    occ[-1]["adlib"].append(t)
                else:
                    occ.append({"adlib": [t]})
            continue
        li, wi = P[p]
        if not (occ and occ[-1].get("li") == li and prev is not None and p > prev):
            occ.append({"li": li, "map": {}})
        occ[-1]["map"][wi] = t
        prev = p
    time = lambda t: [T[t]["s"], T[t]["e"]]  # noqa: E731
    out = []
    for o in occ:
        if "adlib" in o:
            ws = [T[t]["w"].strip(",.") for t in o["adlib"]]
            out.append({"text": ", ".join(ws).capitalize(),
                        "words": [{"w": w, "t": time(t), "adlib": True} for w, t in zip(ws, o["adlib"])]})
            continue
        L, m = lines[o["li"]], o["map"]
        ks = sorted(m)
        need = [k for k in range(len(L)) if not L[k][1]]
        whole = len([k for k in ks if not L[k][1]]) >= 0.5 * max(1, len(need))
        ws = []
        for k in range(*((0, len(L)) if whole else (ks[0], ks[-1] + 1))):
            if L[k][1]:
                continue
            ws.append({"w": L[k][0], "t": time(m[k]) if k in m else None, "ti": m.get(k)})
            x = added.get(m.get(k))
            if x is not None:
                ws.append({"w": T[x]["w"].strip(",.!?"), "t": time(x), "ti": x})
        out.append({"text": " ".join(w["w"] for w in ws), "li": o["li"], "words": ws,
                    "span": [T[m[ks[0]]]["s"], T[m[ks[-1]]]["e"]]})
    out = [l for l in out if l["words"]]
    # an ad-lib next to a published line of nothing but "ooh" is that line, heard twice
    ooh = [l["span"] for l in out if "span" in l and all(letters_of(re.sub(r"(.)\1{2,}", r"\1", w["w"].lower())) in ADLIB
                                                        for w in l["words"])]
    out = [l for l in out if "span" in l or not any(a - 1 < l["words"][-1]["t"][1] and l["words"][0]["t"][0] < b + 1
                                                    for a, b in ooh)]
    mark_squeezed(out)
    return {"lines": out, "official": [[w for w, _ in l] for l in lines],
            "optional": [[bool(o) for _, o in l] for l in lines], "transcript": T,
            "hidden": [t for t, p in path if p is not None and opt[p]]}


def mark_squeezed(lines: list[dict]) -> None:
    """An unheard word (or two) between two words that Whisper heard back to back may not be sung."""
    seq = [w for l in lines for w in l["words"]]
    for i, w in enumerate(seq):
        if w.get("ti") is not None or w.get("adlib"):
            continue
        p = next((k for k in range(i - 1, -1, -1) if seq[k].get("ti") is not None), None)
        q = next((k for k in range(i + 1, len(seq)) if seq[k].get("ti") is not None), None)
        w["squeezed"] = bool(p is not None and q is not None and seq[q]["ti"] == seq[p]["ti"] + 1
                             and q - p - 1 <= 2)


# ---- the words are given -------------------------------------------------------------------------
def match(a: list[str], b: list[str], ta: list[float] | None = None, tb: list[float] | None = None,
          far: float = 1.5) -> list[int | None]:
    """For each word of a the index of its partner in b, in order, by spelling. With times, partners are
    at most `far` seconds apart."""
    a, b = ([re.sub(r"[^a-z]", "", w.lower()) for w in x] for x in (a, b))
    n, m, gap = len(a), len(b), 0.4
    seen: dict = {}

    def sim(i, j):
        if ta is not None and abs(ta[i] - tb[j]) > far:
            return -2
        x, y = a[i], b[j]
        if (x, y) not in seen:
            r = 1.0 if x == y else difflib.SequenceMatcher(None, x, y).ratio()
            seen[x, y] = 2.0 if r == 1 else r if r >= 0.6 else -2
        return seen[x, y]

    S = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        S[i, 0] = -gap * i
    for j in range(1, m + 1):
        S[0, j] = -gap * j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i, j] = max(S[i - 1, j - 1] + sim(i - 1, j - 1), S[i - 1, j] - gap, S[i, j - 1] - gap)
    out: list[int | None] = [None] * n
    i, j = n, m
    while i and j:
        if S[i, j] == S[i - 1, j - 1] + sim(i - 1, j - 1):
            out[i - 1] = j - 1 if sim(i - 1, j - 1) > 0 else None
            i, j = i - 1, j - 1
        elif S[i, j] == S[i - 1, j] - gap:
            i -= 1
        else:
            j -= 1
    return out


def whole_song(words: list[str], em: Letters) -> list[tuple[float, float]]:
    """Rough (start, end) of every word: all letters of the song aligned in one go. Whisper misses whole
    passages and repeated lines look alike; this knows the full text and does not lose its place."""
    import torch
    import torchaudio.functional as F
    ids = [em.ids(w) for w in words]
    every = [c for x in ids for c in x]
    if not every or em.logp.shape[0] <= 2 * len(every):
        raise ValueError("the lyrics are too long for this recording")
    ali, sc = F.forced_align(em.logp.unsqueeze(0), torch.tensor([every], dtype=torch.int32), blank=0)
    spans, out, k = F.merge_tokens(ali[0], sc[0].exp(), blank=0), [], 0
    for x in ids:
        if x:
            out.append((spans[k].start / em.fps, spans[k + len(x) - 1].end / em.fps))
        else:
            out.append((out[-1][1],) * 2 if out else (0.0, 0.0))
        k += len(x)
    return out


def fixed(lines: list[list[str]], transcript: list[dict], sound: Sound) -> dict:
    """Sung lines for given words; none is dropped. Whisper's time counts where it is near the rough one."""
    T = [w for w in transcript if letters_of(w["w"])]
    flat = [w for l in lines for w in l]
    if sum(not re.search("[A-Za-z]", w) for w in flat if re.search(r"\w", w)) > 0.1 * len(flat):
        raise ValueError("the lyrics are not in Latin letters")
    rough = whole_song(flat, sound.letters["w2v2"])
    partner = match(flat, [t["w"] for t in T], [a for a, _ in rough], [t["s"] for t in T])
    out, k = [], 0
    for l in lines:
        ws = []
        for w in l:
            j = partner[k]
            ws.append({"w": w, "t": list(rough[k]) if j is None else [T[j]["s"], T[j]["e"]], "ti": j,
                       "rough": list(rough[k])})
            k += 1
        if ws:
            out.append({"text": " ".join(l), "words": ws})
    return {"lines": out, "transcript": T, "fixed": True}


# ---- alignment -----------------------------------------------------------------------------------
def _ctc(em: Letters, ids: list[int], a: float, b: float):
    """(alignment, frame scores, first frame) of the letters between a and b, or None."""
    import torch
    import torchaudio.functional as F
    f0, f1 = int(a * em.fps), min(int(b * em.fps), em.logp.shape[0])
    if not ids or f1 - f0 <= 2 * len(ids):
        return None
    ali, sc = F.forced_align(em.logp[f0:f1].unsqueeze(0), torch.tensor([ids], dtype=torch.int32), blank=0)
    return ali[0], sc[0], f0


def _anchor_unheard(lines: list[dict], em: Letters) -> None:
    """Words Whisper did not hear get a rough time from aligning their whole line around its heard words."""
    import torch
    import torchaudio.functional as F
    occ = [l for l in lines if "span" in l]
    for j, l in enumerate(occ):
        a = occ[j - 1]["span"][1] if j else max(0, l["span"][0] - 1.0)
        b = occ[j + 1]["span"][0] if j + 1 < len(occ) else l["span"][1] + 1.0
        a, b = min(a, l["span"][0] - 0.05), max(b, l["span"][1] + 0.05)
        ids = [em.ids(w["w"]) for w in l["words"]]
        got = _ctc(em, [c for x in ids for c in x], max(a, 0), b)
        if got is None:
            continue
        ali, sc, f0 = got
        spans, k = F.merge_tokens(ali, torch.exp(sc), blank=0), 0
        for w, x in zip(l["words"], ids):
            if x and not w["heard"]:
                m = ((f0 + spans[k].start) / em.fps + (f0 + spans[k + len(x) - 1].end) / em.fps) / 2
                w["t"] = [m, m]
            k += len(x)


def _assign(words: list[dict], secs: list, em: Letters) -> list[int]:
    """Section of every word: the split of the words over the sections with the best letter likelihood,
    at most one section away from the rough time."""
    import torch
    import torchaudio.functional as F
    mids = [None if w["t"] is None else (w["t"][0] + w["t"][1]) / 2 for w in words]
    known = [i for i, m in enumerate(mids) if m is not None]
    if not known:
        raise ValueError("no word of the lyrics was heard")
    before, after = [None] * len(words), [None] * len(words)  # nearest known word on either side
    for i in range(1, len(words)):
        before[i] = i - 1 if mids[i - 1] is not None else before[i - 1]
    for i in range(len(words) - 2, -1, -1):
        after[i] = i + 1 if mids[i + 1] is not None else after[i + 1]
    rough = list(mids)
    for i, m in enumerate(mids):
        if m is None:
            p, q = before[i], after[i]
            rough[i] = (mids[q] - 0.3 * (q - i) if p is None else mids[p] + 0.3 * (i - p) if q is None
                        else mids[p] + (mids[q] - mids[p]) * (i - p) / (q - p))

    def nearest(m):
        for k, (a, b) in enumerate(secs):
            if a <= m <= b:
                return k
        return min(range(len(secs)), key=lambda k: min(abs(m - secs[k][0]), abs(m - secs[k][1])))

    sid = [nearest(m) for m in rough]
    for i in range(1, len(sid)):
        sid[i] = max(sid[i], sid[i - 1])
    near, nw, ns = sid[:], len(words), len(secs)
    ids = [em.ids(w["w"]) for w in words]

    def score(k, i, j):
        f0, f1 = int(secs[k][0] * em.fps), int(secs[k][1] * em.fps)
        tk = [t for x in range(i, j) for t in ids[x]]
        if not tk:
            return float(em.logp[f0:f1, 0].sum())
        if f1 - f0 <= len(tk) + sum(x == y for x, y in zip(tk, tk[1:])) + 1:
            return -1e18
        ali, _ = F.forced_align(em.logp[f0:f1].unsqueeze(0), torch.tensor([tk], dtype=torch.int32), blank=0)
        return float(em.logp[f0:f1].gather(1, ali[0].unsqueeze(1).long()).sum())

    none = -1e30
    best = [[none] * (nw + 1) for _ in range(ns + 1)]
    back = [[0] * (nw + 1) for _ in range(ns + 1)]
    best[0][0] = 0.0
    for k in range(ns):
        for i in range(nw + 1):
            if best[k][i] <= none / 2:
                continue
            s = best[k][i] + score(k, i, i)
            if s > best[k + 1][i]:
                best[k + 1][i], back[k + 1][i] = s, i
            j = i
            while j < nw and abs(k - near[j]) <= 1:
                j += 1
                s = best[k][i] + score(k, i, j)
                if s > best[k + 1][j]:
                    best[k + 1][j], back[k + 1][j] = s, i
    if best[ns][nw] > none / 2:
        j = nw
        for k in range(ns, 0, -1):
            i = back[k][j]
            for x in range(i, j):
                sid[x] = k - 1
            j = i
    return sid


def _viterbi(E: np.ndarray, ids: list[int], penalty: np.ndarray):
    """CTC alignment with a cost per frame and letter: [(first frame, end frame, mean probability)]."""
    T, N = E.shape[0], len(ids)
    S = 2 * N + 1
    emit = np.empty((T, S))
    emit[:, 0::2], emit[:, 1::2] = E[:, [0]], E[:, ids] - penalty
    none = -1e18
    dp = np.full(S, none)
    dp[0], dp[1] = emit[0, 0], emit[0, 1]
    back = np.zeros((T, S), np.int8)
    skip = np.zeros(S, bool)
    if N > 1:
        skip[3::2] = np.array(ids[1:]) != np.array(ids[:-1])
    for t in range(1, T):
        two = np.where(skip, np.concatenate([[none, none], dp[:-2]]), none)
        st = np.stack([dp, np.concatenate([[none], dp[:-1]]), two])
        k = st.argmax(0)
        dp = st[k, np.arange(S)] + emit[t]
        back[t] = k
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] < -1e17:
        return None
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    out = []
    for j in range(N):
        fr = np.where(path == 2 * j + 1)[0]
        if not len(fr):
            return None
        out.append((int(fr[0]), int(fr[-1]) + 1, float(np.exp(E[fr, ids[j]]).mean())))
    return out


def _between(p: dict, q: dict, transcript: list[dict], reading: list[tuple[float, str]]) -> str:
    """Letters the second model read between two heard words that neither word explains. If there are any,
    something is sung there, and an unheard word in that place is kept."""
    az = lambda w: re.sub(r"[^a-z]", "", w["w"].lower())  # noqa: E731
    a, b, J = transcript[p["ti"]], transcript[q["ti"]], len(az(p))
    g = [c for t, c in reading if a["s"] - 0.1 <= t <= b["e"] + 0.1]
    t = az(p) + az(q)
    n, m = len(g), len(t)
    d, back = np.full((n + 1, m + 1), np.inf), {}
    d[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            for c, *src in (
                    (d[i - 1, j - 1] + (0 if g[i - 1] == t[j - 1] else 1.5) if i and j else np.inf, i - 1, j - 1),
                    (d[i - 1, j] + (0.9 if j == J else 1) if i else np.inf, i - 1, j),
                    (d[i, j - 1] + 1 if j else np.inf, i, j - 1)):
                if c < d[i, j]:
                    d[i, j], back[i, j] = c, src
    i, j, out = n, m, ""
    while i or j:
        a_, b_ = back[i, j]
        if a_ == i - 1 and b_ == j == J:
            out = g[a_] + out
        i, j = a_, b_
    return out


def _place(words: list[dict], sid: list[int], secs: list, em: Letters, db: np.ndarray, drop: bool) -> dict:
    """word index -> [start, end, letter spans]. Words that are not sung get "drop" (only with `drop`)."""
    res: dict[int, list] = {}

    def run(idx, f0, f1):
        ids, own = [], []
        for i in idx:
            x = em.ids(words[i]["w"])
            ids += x
            own += [i] * len(x)
        if not ids or f1 - f0 <= len(ids) + sum(x == y for x, y in zip(ids, ids[1:])) + 1:
            return None
        E = em.logp[f0:f1].numpy().astype(np.float64)
        t = (np.arange(f1 - f0) + f0 + 0.5) / em.fps
        cost = np.zeros((f1 - f0, len(ids)))
        for j, i in enumerate(own):
            if words[i]["heard"] and words[i]["hint"]:
                a, b = words[i]["hint"]
                away = np.abs(t - a) if j == 0 or own[j - 1] != i else np.maximum(a - t, t - b)
                cost[:, j] = HINT_COST * np.maximum(0, away - HINT_FREE) * em.fps
        spans = _viterbi(E, ids, cost)
        if spans is None:
            return None
        got: dict[int, list] = {}
        for sp, i in zip(spans, own):
            got.setdefault(i, []).append(sp)
        return got

    for k, (a, b) in enumerate(secs):
        idx = [i for i in range(len(words)) if sid[i] == k]
        if not idx:
            continue
        f0, f1 = int(a * em.fps), int(b * em.fps)
        got = run(idx, f0, f1)
        if got and drop:
            gone = [i for i in idx if not words[i]["heard"] and i in got and words[i].get("squeezed")
                    and not words[i].get("between") and float(np.mean([x[2] for x in got[i]])) < DROP_P]
            if gone:
                for i in gone:
                    words[i]["drop"] = True
                idx = [i for i in idx if i not in gone]
                got = run(idx, f0, f1) if idx else None
        if not idx:
            continue
        if got:
            for i in idx:
                if i in got:
                    cs = [[(f0 + x) / em.fps, (f0 + y) / em.fps] for x, y, _ in got[i]]
                    res[i] = [cs[0][0], cs[-1][1], cs]
            for j, i in enumerate(idx):                      # a word without letters: a tiny slot
                if i not in res:
                    p = res.get(idx[j - 1]) if j else None
                    t0 = p[1] if p else a
                    res[i] = [t0, t0 + 0.05, []]
        else:                                                # no room for the letters: share the time
            size = [max(1, len(re.sub(r"[^a-z']", "", words[i]["w"].lower().replace("’", "'")))) for i in idx]
            t = a
            for i, n in zip(idx, size):
                d = (b - a) * n / sum(size)
                res[i] = [t, t + d, []]
                t += d
        res[idx[0]][0] = a                                   # from the voice's onset, gapless, to its end
        for x, y in zip(idx, idx[1:]):
            res[x][1] = res[y][0]
        res[idx[-1]][1] = b
    smooth = np.convolve(db, np.ones(5) / 5, "same")
    for r in res.values():                                   # a word ends where the level drops for good
        i0, i1 = int(r[0] * 100), int(r[1] * 100)
        n = i1 - i0
        if n < 15:
            continue
        level = float(np.median(smooth[i0:i0 + max(5, int(n * 0.7))]))
        for k in range(max(10, int(n * 0.3)), n):
            if smooth[i0 + k] < level - TAIL_DB and (smooth[i0 + k:i1] < level - TAIL_DB + 3).all():
                if 5 <= n - k <= 50 and (n - k) / 100 >= TAIL_GAP:
                    r[1] = (i0 + k) / 100
                break
    return res


def _clear(word: str, a: float, b: float, em: Letters) -> list[float]:
    """How clearly the model reads the letters of a word between a and b: a probability per letter."""
    import torch
    import torchaudio.functional as F
    ids, f0, f1 = em.ids(word), max(0, int((a - 0.05) * em.fps)), int((b + 0.05) * em.fps)
    part = em.logp[f0:f1]
    if not ids or part.shape[0] <= len(ids) + sum(x == y for x, y in zip(ids, ids[1:])):
        return [0.0] * len(ids)
    ali, sc = F.forced_align(part.unsqueeze(0), torch.tensor([ids], dtype=torch.int32), blank=0)
    return [x.score for x in F.merge_tokens(ali[0], sc[0].exp(), blank=0)]


def _back_to_rough(words: list[dict], res: dict, em: Letters) -> None:
    """Words that slipped into a neighbouring section go back to where the whole-song pass has them, if the
    letters are read much more clearly there; or at all more clearly, when they are far off."""
    order = [i for i in range(len(words)) if i in res and not words[i].get("drop")]
    runs: list[list[int]] = []
    for k, i in enumerate(order):
        if "rough" in words[i] and abs(res[i][0] - words[i]["rough"][0]) > SLIPPED:
            if runs and k and runs[-1][-1] == order[k - 1]:
                runs[-1].append(i)
            else:
                runs.append([i])
    moved = False
    for run in runs:
        here = [p for i in run for p in _clear(words[i]["w"], res[i][0], res[i][1], em)]
        there = [p for i in run for p in _clear(words[i]["w"], *words[i]["rough"], em)]
        off = float(np.median([abs(res[i][0] - words[i]["rough"][0]) for i in run]))
        if here and np.mean(there) - np.mean(here) > (0 if off > FAR_OFF else CLEARER):
            moved = True
            for i in run:
                res[i] = [*words[i]["rough"], []]
    if moved:
        for x, y in zip(order, order[1:]):                   # keep the order, without overlaps
            p, r = res[x], res[y]
            r[0] = max(r[0], p[0])
            r[1] = max(r[1], r[0])
            p[1] = min(p[1], r[0])


def _syllables(shown: str, s: float, e: float, spans: list, notes: list) -> list[dict] | None:
    parts = split(shown)
    if not parts or len(parts) < 2:
        return None
    text = shown.replace("’", "'")
    need, jumps, prev = len(parts) - 1, [], None
    for a, b, m in notes:
        if b <= s:
            prev = (a, b, m)
            continue
        if a >= e - 0.08:
            break
        if a > s + 0.1 and prev is not None:
            jump = abs(m - prev[2]) + (1.0 if a - prev[1] > 0.05 else 0)
            if jump >= 0.8:
                jumps.append((jump, a))
        prev = (a, b, m)
    clean = re.sub(r"[^a-z']", "", text.lower())
    lead = len(clean) - len(clean.lstrip("'"))               # 'cause
    total, est, pos = len("".join(parts)), [], lead
    for p in parts[:-1]:
        pos += len(p)
        est.append(spans[pos][0] if spans and len(spans) == len(clean) and s < spans[pos][0] < e
                   else s + (e - s) * (pos - lead) / total)
    if len(jumps) >= need:
        cuts = sorted(t for _, t in sorted(jumps, reverse=True)[:need])
    else:
        cuts = sorted(t for _, t in jumps)
        for t in est:
            if len(cuts) >= need:
                break
            if all(abs(t - x) > 0.1 for x in cuts):
                cuts.append(t)
        while len(cuts) < need:
            cuts.append(est[len(cuts)])
        cuts = sorted(cuts)[:need]
    if est == sorted(est) and any(abs(x - y) > SYLLABLE_OFF for x, y in zip(cuts, est)):
        cuts = est                                           # a turn inside a held vowel
    ts = [s] + cuts + [e]
    at = [m.start() for m in re.finditer(r"[A-Za-z']", text)]
    chars, c = [0], lead
    for p in parts[:-1]:
        c += len(p)
        chars.append(at[c])
    chars.append(len(shown))
    return [{"s": shown[chars[j]:chars[j + 1]], "start": round(ts[j], 3), "end": round(ts[j + 1], 3)}
            for j in range(len(parts))]


def timed(sung: dict, sound: Sound, secs: list) -> list[list[dict | None]]:
    """Per sung line its words as {"w", "start", "end", "syllables"?}; None = not sung after all."""
    if not secs:
        raise ValueError("no voice found in the vocal stem")
    T, keep_all = sung["transcript"], bool(sung.get("fixed"))
    mms, second = sound.letters["mms"], sound.letters["w2v2"]
    reading = second.reading()

    def prepare(em):
        lines = copy.deepcopy(sung["lines"])
        words = [w for l in lines for w in l["words"]]
        for i, w in enumerate(words):
            w["heard"] = w.get("adlib", False) or w.get("ti") is not None
            sure = w.get("ti") is not None and T[w["ti"]]["p"] >= HINT_P
            w["hint"] = w["t"] if sure else None
            if w.get("squeezed"):
                p = next(x for x in reversed(words[:i]) if x.get("ti") is not None)
                q = next(x for x in words[i + 1:] if x.get("ti") is not None)
                w["between"] = _between(p, q, T, reading)
        _anchor_unheard(lines, em)
        return lines, words

    lines, words = prepare(mms)
    if not all("rough" in w for w in words):
        try:
            for w, r in zip(words, whole_song([w["w"] for w in words], second)):
                w["rough"] = list(r)
        except ValueError:                                   # no whole-song pass, no safety net
            for w in words:
                w.pop("rough", None)
    sid = _assign(words, secs, mms)
    _, other = prepare(second)
    starts = {i: r[0] for i, r in _place(other, sid, secs, second, sound.db, not keep_all).items()}
    for i, w in enumerate(words):                            # two of three must agree on a hint
        if w["hint"] and (i not in starts or abs(round(starts[i], 3) - w["hint"][0]) > AGREE):
            w["hint"] = None
    res = _place(words, sid, secs, mms, sound.db, not keep_all)
    _back_to_rough(words, res, second)
    out, i = [], 0
    for l in lines:
        ws: list = []
        for w in l["words"]:
            d = None
            if not w.get("drop"):
                s, e, spans = res[i]
                d = {"w": w["w"], "start": round(s, 3), "end": round(e, 3)}
                sy = _syllables(w["w"], s, e, spans, sound.notes)
                if sy:
                    d["syllables"] = sy
            ws.append(d)
            i += 1
        out.append(ws)
    return out


def as_lines(words: list[list[dict | None]]) -> list[dict]:
    """[{"text", "start", "end", "words"}] without the words and lines that are not sung."""
    rows = [[w for w in l if w] for l in words]
    return [{"text": " ".join(w["w"] for w in l), "start": l[0]["start"], "end": l[-1]["end"], "words": l}
            for l in rows if l]


def align(sung: dict, sound: Sound, secs: list) -> list[dict]:
    return as_lines(timed(sung, sound, secs))
