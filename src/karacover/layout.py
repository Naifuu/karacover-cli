"""Karaoke line layout: which words go on one screen line, and when each line is shown.

Input: sung lines with word (and optionally syllable) timings, as written by the section
aligner (timing.json):
  {"lines": [{"text", "start", "end",
              "words": [{"w", "start", "end", "syllables": [{"s", "start", "end"}]?}]}]}
The old align stage's form, words as [word, start, end], is accepted too.

Rules (from the line-splitting research, docs in the PR):
  1. every sung line break is kept (the lyrics' own lines are the best phrase boundaries);
  2. every row fits the screen at full font size: a sung line wider than one row (measured, not
     counted in characters) is split by a small DP, at a comma or a clause start, preferably where
     the singer breathes; a split with no text cue, after a function word ("the", "and", "to"...),
     inside an echo ("none, none") or leaving one word alone is penalised;
  3. no rest >= FORCE_REST inside one screen line;
  4. repeats look the same: equal sung lines are split together, by their summed cost, and when two
     split lines share a phrase, the cheaper of "all break here" / "none breaks here" wins for all;
  5. double quotation marks are not shown. A quote often runs over several rows, where a lone mark
     means nothing, and nobody sings it. They still count as a phrase boundary for splitting;
  6. two rows alternate; line n takes the row of line n-2 as soon as that one is sung, so the next
     line is visible while the current one is sung. Splits that would leave the following line less
     than GOOD_READ of notice are penalised. Only where whole sung lines are so short that two rows
     still cannot give MIN_READ, one page gets a third row, and the page after it has two again.
     Rows are always read downwards. No line comes more than MAX_LEAD early, except the first two
     after an intro or a rest;
  7. a rest >= BLOCK_REST ends a block: the screen clears LINGER after the last syllable and the
     next block gets a count-in. Its first page appears at once, LEAD_BLOCK (or 1.5 bars) early.

Pure functions (no files) so it can be unit-tested.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Callable

import numpy as np

from .sylsplit import respell

# widths are fractions of one full row at normal font size
SOFT_WIDTH = 0.82     # wider screen lines cost extra
MIN_WIDTH = 0.26      # narrower ones too
TOO_WIDE = 50.0       # cost of a line that does not fit (only a single over-long word may stay so)
FORCE_REST = 2.0      # a rest this long always breaks the line
BLOCK_REST = 3.0      # a rest this long ends a block (clear + count-in)
LEAD_BLOCK = 3.0      # first lines of a block appear this early ...
LEAD_BARS = 1.5       # ... or this many bars, whichever is longer
MIN_LEAD = 1.0
MIN_READ = 1.5        # a line should appear at least this long before its first syllable
GOOD_READ = 1.7       # splits are chosen to leave the next line this much
MAX_LEAD = 6.0        # and no earlier than this, except the first two lines of a block
LINGER_3 = 0.25       # the third row goes at once
MAX_ROWS = 3          # 2 = never use the third row
LINGER = 0.4          # a line whose row is not needed yet stays this long after its last syllable
SLOT_FREE = 0.05      # a row is reused this long after its line was sung
HOLD_FIRST = 0.0      # extra lead for the very first line (title card handles the intro)

# words that lean on the next word: a row should not end with one
FUNC_END = set("""the a an to and or but so just 'cause cause i i'll i'm there's when with before your my
our their his her of for in at by from that this it's is was we'll we you're nothing's whatever's gonna
it keep if as than into we're they're he's she's i've i'd am are were be been can could will would should
must have has had did does don't can't won't he she they who which where while until because
в во на и к ко с со из не ни от до для без за под над при про по о об у а но или что чтобы как
где когда если пока я""".split())
OK_END = set("on in you through do say strong away here".split())
# a word that usually opens a clause: a row may start with one. Subject pronouns are listed with all
# their contractions, so that lines built alike ("..., I'll take" / "..., I won't give") are cut alike;
# bare "you" and "it" are left out, they are just as often objects ("love you")
CLAUSE_START = set("""'cause cause because there's so just before when whenever with whatever's keep hear no if
but and or that who which where while until nothing's
и а но или что чтобы как где когда если пока потому""".split()) | {
    p + c for p in ("i", "we", "he", "she", "they") for c in ("", "'m", "'ll", "'re", "'ve", "'d", "'s")} | {
    p + c for p in ("you", "it", "that") for c in ("'ll", "'re", "'ve", "'d", "'s")}
# second-best openers when there is no clause to cut at: a preposition ("to" and "of" cling to the word
# before them), or the verb of a long subject ("whatever's meant to be | will work out")
PREPOSITION = set("""in on at for from into with without by through over under like about around
в во на к ко с со из от до для без за под над при про по о об у""".split())
AUXILIARY = set("""is are was were will would can could should must may might has have had does did
isn't aren't wasn't weren't won't wouldn't can't couldn't shouldn't hasn't haven't doesn't didn't""".split())
DETERMINER = set("the a an my your his her our their this these those".split())
QUOTES = "\"\u201c\u201d\u201e\u201f\u00ab\u00bb"


def key(w: str) -> str:
    """A word reduced to its letters, digits and apostrophes, lower case (any alphabet)."""
    return re.sub(r"[^\w']|_", "", w.lower().replace("\u2019", "'"))


def approx_width(text: str) -> float:
    """Width of text as a fraction of one row, without a font file: rough bold sans-serif widths.
    The subs stage passes the real font's widths instead."""
    em = 0.0
    for ch in text:
        if ch in "ijl.,:;!|'\u2019() ftIr-":
            em += 0.33
        elif ch in "mwMW@\u0436\u0448\u0449\u044e\u0444\u043c\u0416\u0428\u0429\u042e\u0424\u041c\u042b\u044b":
            em += 0.88
        elif ord(ch) >= 0x2E80:               # CJK: full width
            em += 1.0
        else:
            em += 0.72 if ch.isupper() else 0.6
    return em / 21.8


# ---- input ------------------------------------------------------------------------------------
def words_of(line: dict) -> list[dict]:
    """One sung line -> [{w, s, e, syl: [(text, s, e), ...], open?, close?}]. Syllable texts join to
    the word. Double quotation marks are removed; open / close remember where they stood."""
    out, opened = [], False
    unquote = str.maketrans("", "", QUOTES)
    for x in line["words"]:
        if isinstance(x, (list, tuple)):
            w, s, e, syl = x[0], float(x[1]), float(x[2]), None
        else:
            w, s, e, syl = x["w"], float(x["start"]), float(x["end"]), x.get("syllables")
        raw, w = w, w.translate(unquote)
        if syl:
            syl = [{**q, "s": q["s"].translate(unquote)} for q in syl]
            syl = [q for q in syl if q["s"]] or None
        if not re.search(r"\w", w):          # stray punctuation token: glue to the previous word
            if out:
                out[-1]["w"] += w.strip()
                out[-1]["syl"][-1] = (out[-1]["syl"][-1][0] + w.strip(),) + out[-1]["syl"][-1][1:]
            if raw != w and out and raw[0] not in "\u201c\u201e\u00ab":
                out[-1]["close"] = True
            opened = raw != w and not (out and out[-1].get("close"))
            continue
        if syl:
            sy = [(q["s"], float(q["start"]), float(q["end"])) for q in syl]
            if "".join(t for t, _, _ in sy) == w:
                sy = [(t, a, b) for t, (_, a, b) in zip(respell(w, [t for t, _, _ in sy]), sy)]
            if "".join(t for t, _, _ in sy).replace("-", "") != w.replace("-", ""):
                sy = [(w, s, e)] if len(sy) == 1 else sy   # keep timing; text mismatch is cosmetic
        else:
            sy = [(w, s, e)]
        out.append({"w": w, "s": s, "e": e, "syl": sy,
                    "open": opened or raw[0] in QUOTES,
                    "close": len(raw) > 1 and bool(re.search(f"[{QUOTES}][,.;:!?]*$", raw))})
        opened = False
    return out


# ---- segmentation -----------------------------------------------------------------------------
def _quiet(level: np.ndarray | None, thr: float, a: float, b: float, hop: float = 0.01) -> bool:
    """Is the vocal stem quiet somewhere between a and b (a breath)?"""
    if level is None:
        return False
    if b - a < 0.06:
        a, b = (a + b) / 2 - 0.03, (a + b) / 2 + 0.03
    seg = level[max(int(a / hop), 0):max(int(b / hop) + 1, int(a / hop) + 1)]
    return bool(len(seg)) and float(seg.min()) < thr


def break_cost(ws: list[dict], k: int, beat: float, level, thr) -> tuple[float, list[str]]:
    """Cost of a screen-line break after word k inside one sung line (negative = good spot)."""
    w, nxt = ws[k], ws[k + 1]
    g = nxt["s"] - w["e"]
    c, why = 0.5, []
    if g >= FORCE_REST:
        c -= 8; why.append("rest")
    elif g >= 0.25:
        c -= min(4.0, 2.0 + 3.0 * (g - 0.25)); why.append(f"gap {g:.2f}s")
    elif _quiet(level, thr, w["e"], nxt["s"]):
        c -= 2; why.append("breath")
    a, b = key(w["w"]), key(nxt["w"])
    punct = bool(re.search(r"[,.;:!?\u2026]$", w["w"])) or w.get("close", False) or nxt.get("open", False)
    if punct:
        c -= 1.5; why.append("comma")
    starter = b in CLAUSE_START
    if starter:                          # after a comma the clause boundary is already counted
        c -= 0.5 if punct else 1.5; why.append("clause start")
    if w["e"] - w["s"] >= 1.8 * beat and key(w["w"]) not in FUNC_END:
        c -= 1.0; why.append("long note")
    if not (punct or starter or g >= 0.6):
        c += 1.5 if b in PREPOSITION or b in AUXILIARY else 3.0; why.append("no text cue")
    leans = a in FUNC_END and (a not in OK_END or b in DETERMINER)
    if b in AUXILIARY:                   # "you | will" is one phrase; "meant to be | will" is not
        leans = a == "you" or (leans and a not in ("be", "been"))
    if leans and not punct:
        c += 3.0; why.append("function word")
    if a == b and g < FORCE_REST:
        c += 3.0; why.append("echo")
    return c, why


def line_cost(ws: list[dict], i: int, j: int, beat: float, next_start: float | None,
              width: Callable[[str], float], around: tuple[float, float] = (-1e9, 1e9)) -> float:
    """around: end of the sung line before this one, start of the one after it."""
    u = width(fmt(ws[i:j + 1]))
    c = 2.5
    if u > SOFT_WIDTH:
        c += 16.0 * (u - SOFT_WIDTH)
    if u > 1 and j > i:
        c += TOO_WIDE
    if u < MIN_WIDTH:
        c += 14.0 * (MIN_WIDTH - u)
    gaps = [b["s"] - a["e"] for a, b in zip(ws[i:j], ws[i + 1:j + 1])]
    c += sum(50 if g >= FORCE_REST else (1.0 if g >= 1.0 else 0) for g in gaps)
    n = len(ws)
    if i == j and n > 1:                 # one word alone, cut off from its sung line
        rest = (i > 0 and ws[i]["s"] - ws[i - 1]["e"] >= FORCE_REST) or (
            j + 1 < n and ws[j + 1]["s"] - ws[j]["e"] >= FORCE_REST)
        c += 0 if rest else 5.0
    # in two rows, the row after this one can appear when the row before this one has been sung
    notice = (around[1] if next_start is None else next_start) - (ws[i - 1]["e"] if i else around[0])
    c += 10.0 * max(0.0, GOOD_READ + SLOT_FREE - notice)
    end = ws[j]["e"] if next_start is None else min(next_start, ws[j]["e"] + 1.0)
    bars = (end - ws[i]["s"]) / (4 * beat)
    if bars < 1.2:
        c += 3.0 * (1.2 - bars)
    if bars > 2.6:
        c += 2.5 * (bars - 2.6)
    return c


class _Group:
    """Sung lines with the same words and the same forced rests: they get one common split."""

    def __init__(self, takes: list[list[dict]], around: list[tuple[float, float]], beat: float, level, thr: float,
                 width):
        self.takes, self.n = takes, len(takes[0])
        self.keys = [key(w["w"]) for w in takes[0]]
        self.why = [[break_cost(ws, k, beat, level, thr) for k in range(self.n - 1)] for ws in takes]
        pairs = list(zip(self.keys, self.keys[1:]))
        # a phrase sung twice in the line ("I'm here for you, I'm here for you") is not torn apart
        self.bc = [sum(w[k][0] + (3.0 if pairs.count(pairs[k]) > 1 else 0.0) for w in self.why)
                   for k in range(self.n - 1)]
        self.lc = {}
        for j in range(1, self.n + 1):
            for i in range(max(0, j - 14), j):
                self.lc[i, j] = sum(line_cost(ws, i, j - 1, beat, ws[j]["s"] if j < self.n else None, width, ar)
                                    for ws, ar in zip(takes, around))
        self.rule: dict[int, bool] = {}      # word index -> a row must / must not start there
        self.cost, self.cuts = self.solve(self.rule)

    def solve(self, rule: dict[int, bool]) -> tuple[float, frozenset[int]]:
        """DP over word boundaries -> (cost, word indexes where a new row starts)."""
        best, back = [0.0] + [1e18] * self.n, [0] * (self.n + 1)
        must = sorted(k for k, v in rule.items() if v)
        for j in range(1, self.n + 1):
            if j < self.n and rule.get(j) is False:
                continue
            for i in range(max(0, j - 14), j):
                if any(i < m < j for m in must):
                    continue
                v = best[i] + self.lc[i, j] + (self.bc[j - 1] if j < self.n else 0.0)
                if v < best[j]:
                    best[j], back[j] = v, i
        cuts, j = set(), back[self.n]
        while j > 0:
            cuts.add(j)
            j = back[j]
        return best[self.n], frozenset(cuts)

    def spots(self) -> dict[tuple, int]:
        """Phrase context -> word index of the possible break inside it. A context is the two words on
        each side, or a phrase between two commas ("..., you know, ...") with the break before / after
        it. Contexts met twice in the line itself ("none, none, none, none") are left out."""
        k, out = self.keys, defaultdict(list)
        for p in range(2, self.n - 1):
            out["around", tuple(k[p - 2:p]), tuple(k[p:p + 2])].append(p)
        commas = [p + 1 for p, w in enumerate(self.takes[0]) if re.search(r"[,;]$", w["w"]) and p + 1 < self.n]
        for a, b in zip(commas, commas[1:]):
            out["before", tuple(k[a:b])].append(a)
            out["after", tuple(k[a:b])].append(b)
        return {c: ps[0] for c, ps in out.items() if len(ps) == 1}


def _agree(groups: list[_Group]) -> None:
    """Where split lines share a phrase but break it differently, pick one way for all of them."""
    where = defaultdict(list)
    for g in groups:
        for c, p in g.spots().items():
            where[c].append((g, p))
    where = {c: v for c, v in where.items() if len(v) > 1}
    done = set()
    while True:
        for c, members in where.items():
            split = [(g, p) for g, p in members if g.cuts]
            if c not in done and len({p in g.cuts for g, p in split}) > 1:
                break
        else:
            return
        done.add(c)
        options = []
        for v in (True, False):
            sol = [(g, {**g.rule, p: v}) for g, p in split if g.rule.get(p, v) == v]
            if len(sol) == len(split):           # no earlier agreement is broken
                sol = [(g, r, *g.solve(r)) for g, r in sol]
                options.append((sum(x[2] for x in sol), sol))
        now = sum(g.cost for g, _ in split)
        if options:
            cost, sol = min(options, key=lambda o: o[0])
            if cost - now < TOO_WIDE / 2:        # not at the price of a row that does not fit
                for g, r, g.cost, g.cuts in sol:
                    g.rule = r


def split_lines(all_ws: list[list[dict]], beat: float, level=None, thr: float = -45.0,
                width: Callable[[str], float] = approx_width) -> list[list[tuple[int, int, list[str]]]]:
    """Every sung line -> [(i, j, reasons for the break after word j)]; repeats are split alike."""
    same = defaultdict(list)
    for li, ws in enumerate(all_ws):
        if ws:
            rests = tuple(k for k in range(len(ws) - 1) if ws[k + 1]["s"] - ws[k]["e"] >= FORCE_REST)
            same[tuple(key(w["w"]) for w in ws), rests].append(li)
    sung = [li for li, ws in enumerate(all_ws) if ws]
    around = {li: (all_ws[a][-1]["e"] if a is not None else -1e9, all_ws[b][0]["s"] if b is not None else 1e9)
              for a, li, b in zip([None, *sung], sung, [*sung[1:], None])}
    groups = [_Group([all_ws[li] for li in lis], [around[li] for li in lis], beat, level, thr, width) for lis in same.values()]
    _agree(groups)
    out: list[list] = [[] for _ in all_ws]
    for g, lis in zip(groups, same.values()):
        edges = [0, *sorted(g.cuts), g.n]
        for take, li in enumerate(lis):
            out[li] = [(a, b - 1, g.why[take][b - 1][1] if b < g.n else ["sung line end"])
                       for a, b in zip(edges, edges[1:])]
    return out


def fmt(ws: list[dict]) -> str:
    t = " ".join(w["w"] for w in ws).strip()
    t = re.sub(r"[,;]+$", "", t)
    m = re.match(r"^([\"'(]*)(.)", t)
    return t[:m.end(1)] + t[m.end(1)].upper() + t[m.end(2):] if m else t


def segment(lines: list[dict], beat: float, level=None, thr: float = -45.0,
            width: Callable[[str], float] = approx_width) -> list[dict]:
    """Sung lines -> screen lines {text, words, start, end, src_line, why}."""
    out = []
    all_ws = [words_of(line) for line in lines]
    # a word capitalised mid-line ("There's Nothing") is lowered if the lyrics also have it in lower
    # case; names, which are never written in lower case, stay as they are
    lower_seen = {key(w["w"]) for ws in all_ws for w in ws if w["w"][:1].islower()}
    for ws in all_ws:
        for w in ws[1:]:
            if w["w"][:1].isupper() and key(w["w"]) in lower_seen and not re.match(r"^I($|')", w["w"]):
                w["w"] = w["w"][0].lower() + w["w"][1:]
                t, a, b = w["syl"][0]
                w["syl"] = [(t[:1].lower() + t[1:], a, b)] + w["syl"][1:]
    for li, (ws, rows) in enumerate(zip(all_ws, split_lines(all_ws, beat, level, thr, width))):
        for i, j, why in rows:
            part = ws[i:j + 1]
            # the text shown drops a trailing comma; the last word's wipe text does too
            part = [dict(w) for w in part]
            last = part[-1]
            if re.search(r"[,;]$", last["w"]):
                last["w"] = last["w"].rstrip(",;")
                t, a, b = last["syl"][-1]
                last["syl"] = last["syl"][:-1] + [(t.rstrip(",;"), a, b)]
            first = part[0]
            m = re.match(r"^([\"'(]*)(.)", first["w"])
            if m and m.group(2).islower():
                up = lambda s: s[:m.end(1)] + s[m.end(1)].upper() + s[m.end(2):]  # noqa: E731
                first["w"] = up(first["w"])
                t, a, b = first["syl"][0]
                if t[:m.end(2)].lower() == first["w"][:m.end(2)].lower():
                    first["syl"] = [(up(t), a, b)] + first["syl"][1:]
            out.append(dict(text=fmt(part), words=part, start=part[0]["s"], end=part[-1]["e"],
                            src_line=li, why=why))
    return out


# ---- pacing -----------------------------------------------------------------------------------
def _pages(L: list[dict], blk: list[int]) -> list[int]:
    """Cuts a block into pages of 2 rows, or 3 where a line would get less than MIN_READ -> page sizes.

    Row r of a page waits until the previous page's line in row r is sung, so a page of 3 gives more
    notice to its third line and to the next two lines, and changes nothing after them. The fewest
    pages of 3 that recover the missing time are used."""
    n = len(blk)
    best: dict[tuple[int, int], tuple[float, list[int]]] = {(0, 0): (0.0, [])}   # (lines placed, last size)
    for i in range(n):
        for prev in (0, 2, 3):
            if (i, prev) not in best:
                continue
            c0, sizes = best[i, prev]
            for size in (2, 3):
                if size == 3 and (i + 3 > n or MAX_ROWS < 3):
                    continue
                c = c0 + (0.02 if size == 3 else 0.0)      # must win back 20 ms or more
                if prev:
                    for r in range(min(size, n - i)):
                        free = L[blk[i - prev + min(r, prev - 1)]]["end"] + SLOT_FREE
                        c += max(0.0, MIN_READ - (L[blk[i + r]]["start"] - free))
                to = (min(i + size, n), size)
                if to not in best or c < best[to][0]:
                    best[to] = (c, sizes + [size])
    return min((v for (i, _), v in best.items() if i == n), key=lambda v: v[0])[1]


def pace(L: list[dict], beat: float) -> list[dict]:
    """Adds show, hide, row, block, countin (bool), lead to each screen line (in place)."""
    bar = 4 * beat
    blocks, cur = [], []
    for i, l in enumerate(L):
        if cur and l["start"] - L[i - 1]["end"] >= BLOCK_REST:
            blocks.append(cur); cur = []
        cur.append(i)
    if cur:
        blocks.append(cur)
    prev_hide = 0.0
    for bi, blk in enumerate(blocks):
        first = L[blk[0]]
        rest = first["start"] - (L[blk[0] - 1]["end"] if blk[0] else 0.0)
        lead = max(LEAD_BLOCK, LEAD_BARS * bar)
        lead = min(lead, max(MIN_LEAD, rest - LINGER - 0.2)) if blk[0] else min(lead + HOLD_FIRST, first["start"])
        t0 = max(prev_hide, first["start"] - lead)
        before: list[dict] = []                    # the previous page
        last: dict[int, dict] = {}                 # row -> the line it showed last
        i = 0
        for size in _pages(L, blk):
            page = [L[k] for k in blk[i:i + size]]
            i += size
            for r, l in enumerate(page):
                l["row"], l["block"], l["countin"] = r, bi, l is first
                l["hide"] = l["end"] + (LINGER if r < 2 else LINGER_3)
                if not before:                     # after an intro or a rest: the first rows appear together
                    l["show"] = t0 if r < 2 else max(t0, l["start"] - MAX_LEAD)
                else:                              # takes over the row of a line that has been sung, or,
                    free = before[r]["end"] + SLOT_FREE if r < len(before) else page[r - 1]["show"]   # a third row
                    l["show"] = max(free, l["start"] - MAX_LEAD)
                if r in last:
                    last[r]["hide"] = min(last[r]["hide"], l["show"])
                last[r] = l
            before = page
        prev_hide = max(L[k]["hide"] for k in blk)
    for l in L:
        l["lead"] = l["start"] - l["show"]
    return L


def layout(lines: list[dict], beat: float, level=None, thr: float = -45.0,
           width: Callable[[str], float] = approx_width) -> list[dict]:
    """width(text) -> fraction of one full row the text takes at normal font size."""
    return pace(segment(lines, beat, level, thr, width), beat)
