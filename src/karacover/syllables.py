"""Sung syllables of an English word: hol-ding, no-thing, to-ge-ther.

CMUdict gives the sounds. A small DP matches the letters of the word to its sounds, and each syllable
starts as early as English allows (maximal onset). This is the only splitter: the aligners time these
syllables and the screen shows them.

  split(word)            -> ["hol", "ding"], or None for one syllable
  respell(word, texts)   -> the shown text of a word's timed syllables, casing and punctuation kept
"""
from __future__ import annotations

import functools
import re


@functools.lru_cache(maxsize=1)
def _cmu() -> dict:
    import cmudict
    return cmudict.dict()


@functools.lru_cache(maxsize=1)
def _compounds() -> dict:
    """word -> longer dictionary words that start with it, for words with several pronunciations."""
    cmu, out = _cmu(), {}
    for x in cmu:
        for k in range(3, len(x) - 2):
            if x[k:] in cmu and len(cmu.get(x[:k], ())) > 1:
                out.setdefault(x[:k], []).append(x)
    return out


ONSETS = set("""P B T D K G F V TH DH S Z SH ZH HH CH JH M N L R W Y
P_L P_R P_Y B_L B_R B_Y T_R T_W T_Y D_R D_W D_Y K_L K_R K_W K_Y G_L G_R G_W F_L F_R F_Y V_Y TH_R TH_W SH_R HH_Y HH_W M_Y N_Y L_Y
S_P S_T S_K S_M S_N S_L S_W S_F S_P_L S_P_R S_P_Y S_T_R S_T_Y S_K_L S_K_R S_K_W S_K_Y""".split())
VOW = set("aeiouy")
CONS = {"b": {"B"}, "c": {"K", "S", "CH", "SH"}, "d": {"D", "T", "JH"}, "f": {"F", "V"}, "g": {"G", "JH", "ZH"}, "h": {"HH"},
        "j": {"JH", "Y", "HH"}, "k": {"K"}, "l": {"L"}, "m": {"M"}, "n": {"N", "NG"}, "p": {"P"}, "q": {"K"}, "r": {"R"},
        "s": {"S", "Z", "SH", "ZH"}, "t": {"T", "SH", "CH", "TH", "DH", "D"}, "v": {"V", "F"}, "w": {"W", "HH"}, "x": {"Z"},
        "y": {"Y"}, "z": {"Z", "S", "ZH"}}
DIGR = {"th": {"TH", "DH", "T"}, "sh": {"SH"}, "ch": {"CH", "K", "SH"}, "ph": {"F"}, "ng": {"NG"}, "ck": {"K"}, "wh": {"W", "HH"},
        "gh": {"G", "F"}, "qu": {"K"}, "tch": {"CH"}, "dg": {"JH"}, "gn": {"N"}, "kn": {"N"}, "wr": {"R"}, "mb": {"M"}}
TWO = {"x": [("K", "S"), ("G", "Z"), ("K", "SH")], "qu": [("K", "W")], "u": [("AH", "W"), ("Y", "ER"), ("Y", "UW"), ("Y", "UH"), ("Y", "AH")], "l": [("AH", "L")],
       "m": [("AH", "M")], "ng": [("NG", "G"), ("NG", "K")], "v": [("AH", "V")], "s": [("AH", "Z"), ("IH", "Z")], "n": [("AH", "N")], "o": [("W", "AH")], "e": [("IY", "AH"), ("Y", "UW")], "i": [("AY", "AH"), ("IY", "AH")]}
isv = lambda p: p[-1].isdigit()
def base(p): return p[:-1] if isv(p) else p
def unit_options(w, i):
    """letter units starting at i: the single letter, plus a digraph/doubled consonant if one starts here."""
    out = [w[i]]
    for L in (2, 3):
        u = w[i:i + L]
        if len(u) == L and (u in DIGR or (L == 2 and u[0] == u[1] and u[0] not in VOW)): out.append(u)
    return out
def ucost(u, ps, prev="", nxt=""):
    """cost of unit u spelling phoneme tuple ps (len 0..2)."""
    if u == "'": return 0.0 if not ps else 9
    if not ps:  # silent unit
        if u == "e": return 0.4
        if u in VOW: return (0.5 + (0.1 if nxt in VOW else 0)) if prev in VOW else 1.2  # in a vowel pair the later letter is the silent one
        if u in ("r", "rr") and prev in VOW: return 0.3  # r-colouring after a vowel letter (er, or, ur, ir)
        if u in ("h", "gh", "w", "k", "b", "t", "l", "s") or len(u) > 1: return 0.8
        return 1.5
    if len(ps) == 2:
        return 0.3 if any(tuple(base(p) for p in ps) == t for t in TWO.get(u, [])) else 9
    p = ps[0]; b = base(p)
    if u[0] in VOW and len(u) == 1:
        if isv(p): return 0.2 if (u == "y" and prev in VOW) else 0.0  # y after a vowel is part of the vowel (ay, ey, oy)
        if (u, b) in (("y", "Y"), ("u", "W"), ("i", "Y"), ("o", "W"), ("e", "Y")): return 0.3
        return 9
    if isv(p):  # consonant unit voiced as a vowel: r/l/w/y as part of a vowel (ER, AW...)
        ok = {"r": ("ER",), "rr": ("ER",), "w": ("AW", "OW", "UW"), "y": ("AY", "EY", "OY", "IY", "IH")}
        return 0.2 if b in ok.get(u, ()) else (0.6 if u == "l" else 9)
    if u in DIGR: return 0.0 if b in DIGR[u] else (0.5 if len(u) == 2 and u[0] == u[1] else 9)
    if len(u) == 2 and u[0] == u[1]: return 0.0 if b in CONS.get(u[0], ()) else 9
    return 0.0 if b in CONS.get(u, ()) else 2.5
def align(w, ph):
    """letter-to-phoneme alignment. returns (letter index of each phoneme, list of (start, unit) used) or None."""
    n, m = len(w), len(ph)
    @functools.lru_cache(None)
    def f(i, j):
        if i == n: return (0.0, ()) if j == m else (9 * (m - j), ())
        best = (1e9, ())
        for u in unit_options(w, i):
            prev = w[i - 1] if i else ""
            for k in (0, 1, 2):
                if j + k > m: break
                c = ucost(u, tuple(ph[j:j + k]), prev, w[i + len(u)] if i + len(u) < n else "")
                if c >= 9: continue
                r = f(i + len(u), j + k); c += r[0]
                if c < best[0]: best = (c, ((i, u, k),) + r[1])
        return best
    cost, steps = f(0, 0)
    if cost >= 9: return None
    own = []
    for i, u, k in steps: own += [i] * k
    return own, [(i, u) for i, u, k in steps]
bare = lambda ph: tuple(base(p) for p in ph)
def nvow(ph): return sum(isv(p) for p in ph)
def lookup(w): return _cmu().get(w) or _cmu().get(w.replace("'", "")) or []
SUFFIX = {"ly": ("L", "IY"), "less": ("L", "AH", "S"), "ness": ("N", "AH", "S"), "ment": ("M", "AH", "N", "T"), "ful": ("F", "AH", "L"),
          "some": ("S", "AH", "M"), "ship": ("SH", "IH", "P"), "hood": ("HH", "UH", "D"), "ward": ("W", "ER", "D"), "wards": ("W", "ER", "D", "Z")}
@functools.lru_cache(None)
def pron(w):
    """pronunciation of w. CMUdict's first variant, unless its variants differ in syllable count and compounds built on the word
    (every+thing, every+body...) use another one. Words CMUdict lacks are derived from their parts (livin, perfect's, heartbreakers)."""
    ps = lookup(w)
    if w.endswith("n't"):  # n't is a syllable only after an obstruent (did-n't, is-n't), not in aren't / weren't
        flat = [p for p in ps if len(p) > 3 and p[-3] == "AH0" and p[-4] in VOICED]
        if flat: return flat[0][:-3] + flat[0][-2:]
    if ps:
        if len({nvow(p) for p in ps}) == 1: return ps[0]
        votes = [0] * len(ps)
        for x in _compounds().get(w, ()):
            for k, p in enumerate(ps):
                if bare(_cmu()[x][0])[:len(p)] == bare(p): votes[k] += 1; break
        return ps[votes.index(max(votes))]
    if w.endswith("in") and lookup(w + "g"): return pron(w + "g")[:-1] + ["N"]
    if w.endswith("'") : return pron(w[:-1])
    for suf, sp in (("'ll", ["AH0", "L"]), ("'ve", ["AH0", "V"]), ("'re", ["ER0"]), ("'d", ["AH0", "D"])):
        if w.endswith(suf) and lookup(w[:-len(suf)]): 
            p = pron(w[:-len(suf)]); return p + (sp if not (isv(p[-1]) or p[-1] == "R") else sp[1:] or ["R"])
    for suf in ("'s", "s"):
        st = w[:-len(suf)]
        if w.endswith(suf) and len(st) > 2 and pron(st):
            p = pron(st); return p + (["IH0", "Z"] if p[-1] in ("S", "Z", "SH", "ZH", "CH", "JH") else ["S"] if p[-1] in ("P", "T", "K", "F", "TH") else ["Z"])
    for suf, sp in (("ing", ["IH0", "NG"]), ("in", ["IH0", "N"]), ("er", ["ER0"]), ("ed", None), ("ly", ["L", "IY0"]), ("less", ["L", "AH0", "S"]), ("ness", ["N", "AH0", "S"])):
        if w.endswith(suf) and len(w) - len(suf) > 2:
            st = w[:-len(suf)]
            for s in (st, st + "e", st[:-1] if st[-1] == st[-2] else st):
                if lookup(s):
                    p = pron(s); return p + (sp or (["IH0", "D"] if p[-1] in ("T", "D") else ["D"]))
    if "'" in w:  # contraction + word (i'm|a)
        for k in range(len(w) - 1, w.index("'") + 1, -1):
            if w[:k] in _cmu() and lookup(w[k:]): return pron(w[:k]) + pron(w[k:])
        return None
    for k in range(len(w) - 3, 2, -1):  # compound of two known words, longest first part
        if lookup(w[:k]) and lookup(w[k:]) and not plural_joint(w, k): return pron(w[:k]) + pron(w[k:])
    return None
VOICED = {"R", "L", "M", "N", "NG", "W", "Y", "ER0", "ER1", "ER2"}
def plural_joint(w, k):
    """compounds do not join on a plural when the s can open the second word: land|side, not lands|ide."""
    return k > 3 and w[k - 1] == "s" and w[k - 2] != "s" and bool(lookup(w[:k - 1]) and lookup(w[k - 1:]))
def by_letters(w):
    """no pronunciation known: one syllable per vowel-letter group, one consonant (or digraph / stop+liquid) opens the next syllable."""
    body = w[:-1] if re.search(r"[^aeiouy]e$", w) and not re.search(r"[^aeiouy]le$", w) else w
    g = [m.span() for m in re.finditer(r"ou(?=[aei])|(?<![qgtsc])[iu](?=[ao])|[aeiouy]+?(?=ou[aei]|(?<=[^qgtsc])[iu][ao])|[aeiouy]+", body)]; cuts = []
    for (_, a), (b, _) in zip(g, g[1:]):
        c = w[a:b]; n = 1
        if not c: cuts.append(b); continue
        for t in ("tch", "th", "sh", "ch", "ph", "wh", "kh", "gh", "ck", "qu"):
            if c.endswith(t): n = len(t); break
        else:
            if re.search(r"[bcdfgkpt][rl]$|dw$|tw$", c) : n = 2
        cuts.append(b - min(n, len(c)))
    return [w[a:b] for a, b in zip([0] + cuts, cuts + [len(w)])]
def word_joint(w, ph):
    """where two known words (or a word and a consonant-initial suffix) meet inside w and the joint is heard: (letter, phoneme) or None.
    The joint is heard if the first part carries the main stress (week|end, hope|less, bed|room), or if the first part
    ends in r (for|ever, over|all). Otherwise the consonant moves over as in running speech (wha-te-ver, wi-thout)."""
    st = lambda p: max([int(x[-1] in "1") * 2 + int(x[-1] == "2") for x in p if isv(x)] or [0])
    if w.startswith("un") and ph[:2] in (["AH0", "N"], ["AH1", "N"], ["AH2", "N"]) and len(w) > 5 and isv(ph[2]) and any(bare(p) == bare(ph[2:]) for p in lookup(w[2:])):
        return 2, 2  # un|invited, un|easy
    for k in range(len(w) - 2, 2, -1):
        A, B = w[:k], w[k:]
        if plural_joint(w, k): continue
        for A2 in (A, A + "e" if B[0] == "e" else A):  # where+ever share the e
            for pa in lookup(A2):
                n = len(pa)
                if bare(pa) != bare(ph[:n]) or not nvow(pa) or n >= len(ph): continue
                rest = ph[n:]; vb = isv(rest[0])
                if vb: ok = (len(B) > 2 or B in ("up", "on", "in", "off", "out", "at")) and rest[0][-1] != "0" and any(bare(p) == bare(rest) for p in lookup(B))
                else: ok = SUFFIX.get(B) == bare(rest) or (len(B) > 3 and any(bare(p) == bare(rest) for p in lookup(B)))
                if ok and ((st(ph[:n]) == 2 and (not vb or nvow(pa) == 1)) or (vb and pa[-1] in ("R", "ER0", "ER1"))): return k, n
    return None
def smooth(w, ph):
    """fire, hour, our, tired: AY/AW/OY + unstressed ER is one syllable when the spelling gives the ER no vowel letter of its own
    (r directly after the diphthong's letters, then at most a silent e). power, flower, higher, liar, iron keep two."""
    al = align(w, ph)
    if not al: return ph
    own, U = al; q = list(ph)
    for i in range(len(ph) - 1):
        if base(ph[i]) in ("AY", "AW", "OY") and ph[i + 1] == "ER0":
            m = re.match(r"[aeiouy]+r+(.?)(.?)", w[own[i]:])
            if not m: continue
            a, b = m.groups(); vowel_next = i + 2 < len(ph) and isv(ph[i + 2])
            if re.match(r"[iy]e|[iy]a|ue", w[own[i]:]) : continue  # li-ar, di-er, cru-el: own vowel letter
            if vowel_next or a not in VOW or (a == "e" and b not in ("n", "l", "r")): q[i + 1] = "R"
    return q
def split(word):
    """returns list of letter-strings (lowercase letters/apostrophes) or None for 1 syllable / unknown."""
    w = re.sub(r"[^a-z']", "", word.lower().replace("\u2019", "'")).strip("'")
    if not w: return None
    ph = pron(w)
    sy = _split(w, ph) if ph else by_letters(w)
    return sy if sy and len(sy) > 1 and all(s.strip("'") for s in sy) else None
def _split(w, ph):
    """syllables of w spoken as ph; [w] if one syllable or not mappable."""
    j = word_joint(w, ph)
    if j: return _split(w[:j[0]], ph[:j[1]]) + _split(w[j[0]:], ph[j[1]:])
    ph = smooth(w, ph)
    nuc = [i for i, p in enumerate(ph) if isv(p)]
    if len(nuc) < 2: return [w]
    starts = []  # phoneme index where each syllable after the first starts (maximal onset)
    for a, b in zip(nuc, nuc[1:]):
        cl = ph[a + 1:b]; k = len(cl)
        while k > 0 and "_".join(cl[len(cl) - k:]) not in ONSETS: k -= 1
        starts.append(b - k)
    al = align(w, ph)
    if not al:
        return by_letters(w)
    letter_of, U = al
    cuts = []
    for s_ in starts:
        c = letter_of[s_]
        u = next((t for i0, t in U if i0 == c), "")
        if u == "x" and letter_of[s_ - 1] == c: c += 1  # x spells two sounds and cannot be cut: it closes the syllable (ex-plain, tax-i)
        if (u == "gh" and base(ph[s_]) == "F") or (u == "ch" and base(ph[s_]) == "K" and re.match(r"(ing?|e[drs]?)'?s?$", w[c + 2:])): c += len(u)  # laugh-ing, ach-ing: the group only reads right after its vowel
        if len(u) == 2 and u[0] == u[1] and u[0] not in VOW and base(ph[s_]) not in ("SH", "ZH"): c += 1  # doubled consonant: split it (ap-pear, gon-na)
        if s_ in nuc and s_ - 1 in nuc and ph[s_][-1] == "1" and c > 1 and w[c - 1] == "y": c -= 1  # y opens a stressed syllable (be-yond), else stays (play-ing)
        # r-coloured vowel (ER) directly before another vowel: its spelled r becomes the next onset (a-round, sur-round)
        prevn = max(x for x in nuc if x < s_)
        if s_ == prevn + 1 and s_ in nuc and base(ph[prevn]) == "ER":  # only when the next syllable starts with a vowel
            r_at = [i0 for i0, t in U if t[0] == "r" and i0 < c and letter_of[prevn] <= i0]
            if r_at:
                c = r_at[-1]; u = next(t for i0, t in U if i0 == c)
                if u == "rr": c += 1
        # syllable starting with ER whose spelled r sits just before the cut (fi-re, ti-red): the r opens the syllable
        if base(ph[s_]) == "ER" and c > 0 and w[c - 1] == "r" and w[c] in VOW and letter_of.count(c - 1) == 0: c -= 1
        cuts.append(c)
    # contraction n't is its own syllable: consonants before it stay with the previous syllable (did-n't, could-n't)
    for suf in ("n't", "'ve", "'ll", "'d", "'re"):
        if w.endswith(suf) and cuts and cuts[-1] < len(w) - len(suf): cuts[-1] = len(w) - len(suf)
    # a silent letter (e.g. silent e) at a boundary stays with the earlier syllable: cut already sits at the next spoken unit
    cuts = sorted(set(cuts))
    if len(cuts) != len(starts) or cuts[0] <= 0 or cuts[-1] >= len(w): return [w]
    sy = [w[a:b] for a, b in zip([0] + cuts, cuts + [len(w)])]
    # a piece with no vowel letter (syllabic consonant: tum-b-ling) merges into the next piece; contractions stay
    k = 0
    while k < len(sy):
        if not any(ch in VOW for ch in sy[k]) and "'" not in sy[k] and not (k == len(sy) - 1 and sy[k].endswith("m")) and len(sy) > 1:  # rhy-thm, c'-mon stay
            if k + 1 < len(sy): sy[k + 1] = sy[k] + sy[k + 1]
            else: sy[k - 1] += sy[k]
            del sy[k]
        else: k += 1
    return sy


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
