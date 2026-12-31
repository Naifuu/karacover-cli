"""Six transcripts of one recording made into one.

Every Whisper run leaves out words, sometimes whole lines, and which ones changes from run to run. So no
single transcript decides: merge() lays them on top of each other, word by word, and keeps what at least
two of them wrote, together with the spellings they disagree about.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

import numpy as np

AT_LEAST = 2            # transcripts that must have written something at a place
APART = 1.5             # seconds: words further apart are never the same


def plain(word: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", re.sub(r"[^a-z]", "", word.lower()))


def _join(slots: list[dict], name: str, words: list[dict]) -> list[dict]:
    """Lay one more transcript along the slots. slot: {transcript name: word}"""
    n, m = len(slots), len(words)
    at = [float(np.median([w["s"] for w in s.values()])) for s in slots]
    forms = [{plain(w["w"]) for w in s.values()} for s in slots]
    alike: dict = {}

    def cost(i, j):
        off = abs(at[i] - words[j]["s"])
        if off > APART:
            return np.inf
        b = plain(words[j]["w"])
        if b in forms[i]:
            return 0.4 * off
        best = 0.0
        for a in forms[i]:
            if (a, b) not in alike:
                alike[a, b] = difflib.SequenceMatcher(None, a, b).ratio()
            best = max(best, alike[a, b])
        return 1.3 - 0.7 * best + 0.8 * off                  # different words share a place only at the same time

    D, back = np.zeros((n + 1, m + 1)), np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0] = np.arange(n + 1) * 0.7, np.arange(m + 1) * 0.7
    back[1:, 0], back[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            o = (D[i - 1, j - 1] + cost(i - 1, j - 1), D[i - 1, j] + 0.7, D[i, j - 1] + 0.7)
            back[i, j] = k = min(range(3), key=o.__getitem__)
            D[i, j] = o[k]
    out, i, j = [], n, m
    while i or j:
        k = back[i, j]
        if k == 0:
            i, j = i - 1, j - 1
            out.append({**slots[i], name: words[j]})
        elif k == 1:
            i -= 1
            out.append(slots[i])
        else:
            j -= 1
            out.append({name: words[j]})
    return out[::-1]


def merge(transcripts: dict[str, list[dict]]) -> list[dict]:
    """[{"w", "s", "e", "p", "alts": other spellings, "sure": most transcripts agree}]"""
    slots: list[dict] = []
    for name, words in transcripts.items():
        slots = _join(slots, name, [w for w in words if plain(w["w"])])
    need, out = min(AT_LEAST, len(transcripts)), []
    for s in slots:
        if len(s) < need:
            continue
        votes = Counter(plain(w["w"]) for w in s.values())
        top = max(votes, key=lambda x: (votes[x], sum(w["p"] for w in s.values() if plain(w["w"]) == x)))
        own = [w for w in s.values() if plain(w["w"]) == top]          # in the order of the transcripts
        first = own[0]
        p = float(np.median([w["p"] for w in own])) 
        alts = [x for x in votes if votes[x] >= need] or list(votes)
        out.append({"w": first["w"], "s": first["s"], "e": first["e"], "p": round(p, 3), "sure": len(own) > len(transcripts) / 2,
                    "alts": sorted({top, *alts})})
    out.sort(key=lambda w: w["s"])
    return out
