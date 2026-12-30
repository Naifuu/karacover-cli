"""Sung syllables: CMUdict phonemes + maximal-onset syllabification, mapped back onto the spelling.

Copied from the section aligner (kcalign sections, sylmo.py v6) so the screen shows the same
syllables the aligner timed: per-fect-ly, figh-ting, won-der-ing, hol-ding, no-thing.
`respell` applies it to one word's timed syllables and keeps the timing.
"""
import re
import sys
from functools import lru_cache

import cmudict
import pyphen


@lru_cache(maxsize=1)
def _cmu():
    return cmudict.dict()


class _Lazy:
    def get(self, k, d=None):
        return _cmu().get(k, d)


CMU = _Lazy()
HY = pyphen.Pyphen(lang="en_US")
ONSETS = set(x for x in """P B T D K G F V TH DH S Z SH ZH HH CH JH M N L R W Y
P_L P_R P_Y B_L B_R B_Y T_R T_W T_Y D_R D_W D_Y K_L K_R K_W K_Y G_L G_R G_W F_L F_R F_Y V_Y TH_R TH_W SH_R HH_Y HH_W M_Y N_Y L_Y
S_P S_T S_K S_M S_N S_L S_W S_F S_P_L S_P_R S_P_Y S_T_R S_T_Y S_K_L S_K_R S_K_W S_K_Y""".split())
UNITS = ["tch", "th", "sh", "ch", "ph", "ng", "ck", "wh", "gh", "qu"]
def cons_units(s):
    out, i = [], 0
    while i < len(s):
        for u in UNITS:
            if s.startswith(u, i): out.append(u); i += len(u); break
        else:
            if i + 1 < len(s) and s[i] == s[i + 1]: out.append(s[i:i + 2]); i += 2
            else: out.append(s[i]); i += 1
    return out
def letter_groups(w):  # alternate consonant/vowel groups over a-z'
    vow = []
    for i, c in enumerate(w):
        v = c in "aeiou" or (c == "y" and i > 0 and not (i + 1 < len(w) and w[i + 1] in "aeiou"))
        vow.append(v)
    # silent final e / es / e's
    m = re.search(r"[^aeiouy](e)(s|'s|d)?$", w)
    if m and sum(vow) > 1:
        k = m.start(1)
        if not (k > 0 and w[k - 1] == "l" and k > 1 and w[k - 2] not in "aeiou"): vow[k] = False  # keep -ble/-tle
    gs = []
    for c, v in zip(w, vow):
        if gs and gs[-1][1] == v: gs[-1][0] += c
        else: gs.append([c, v])
    return gs
def split(word):
    """returns list of letter-strings (lowercase letters/apostrophes only) or None for 1 syllable."""
    w = re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")
    if not w: return None
    prons = CMU.get(w) or CMU.get(w.replace("'", ""))
    if not prons:
        parts = HY.inserted(w).split("-")
        return parts if len(parts) > 1 else None
    ph = prons[0]; nuc = [i for i, p in enumerate(ph) if p[-1].isdigit()]
    if len(nuc) < 2: return None
    moves = []  # consonant phonemes that go to the next syllable, per boundary
    LAX = {"AE", "EH", "IH", "AH", "UH"}
    for a, b in zip(nuc, nuc[1:]):
        cl = ph[a + 1:b]; k = len(cl)
        while k > 0 and "_".join(cl[len(cl) - k:]) not in ONSETS: k -= 1
        # rule 1: a stressed lax vowel can't end a syllable -> it keeps one consonant (noth-ing, oth-er, to-geth-er)
        # (v3 benchmark-derived "lax vowel keeps a consonant" rule removed in v6: the user sings hol-ding, no-thing)
        moves.append(k)
    # (v3 "-ing keeps the stem consonant" rule removed in v6)
    gs = letter_groups(w); vi = [i for i, g in enumerate(gs) if g[1]]
    if len(vi) != len(nuc):
        parts = HY.inserted(w).split("-")
        return parts if len(parts) == len(nuc) else None
    sy = [""] * len(nuc); cur = 0
    sy[0] = "".join(g[0] for g in gs[:vi[0] + 1])
    for j in range(len(nuc) - 1):
        mid = "".join(g[0] for g in gs[vi[j] + 1:vi[j + 1]]); u = cons_units(mid)
        k = min(moves[j], len(u))
        if k == 0 and len(u) and not mid.strip("'"): k = 0
        left, right = u[:len(u) - k], u[len(u) - k:]
        if right and len(right[0]) == 2 and right[0][0] == right[0][1] and right[0] not in UNITS:  # doubled consonant: split it
            left = left + [right[0][0]]; right = [right[0][1]] + right[1:]
        if not right and left and moves[j] == 0 and len(u) > 0: pass
        sy[j] += "".join(left); sy[j + 1] = "".join(right) + gs[vi[j + 1]][0]
    sy[-1] += "".join(g[0] for g in gs[vi[-1] + 1:])
    # (v3 "dis-/mis-/un- prefix" rule removed in v6: learned from the benchmark)
    return sy if all(any(c in "aeiouy" for c in s) for s in sy) else None
def respell(word: str, texts: list[str]) -> list[str]:
    """Shown text of each timed syllable of `word`, re-split by split(). The original casing and
    punctuation are kept. If split() gives a different number of syllables (or none), the timed
    texts are returned unchanged."""
    if len(texts) < 2:
        return texts
    parts = split(word)
    if not parts or len(parts) != len(texts):
        return texts
    out, k, used = [""] * len(parts), 0, 0
    for ch in word:
        lc = ch.lower().replace("’", "'")
        if k < len(parts) and used < len(parts[k]) and lc == parts[k][used]:
            out[k] += ch
            used += 1
            if used == len(parts[k]) and k + 1 < len(parts):
                k, used = k + 1, 0
        elif not out[0] and k == 0 and used == 0:
            out[0] += ch                       # leading quote / punctuation
        else:
            out[k] += ch                       # inner apostrophe, trailing punctuation
    return out if "".join(out) == word and all(out) else texts


if __name__ == "__main__":
    for w in sys.argv[1:]: print(w, split(w))
