"""Karaoke line layout: which words go on one screen line, and when each line is shown.

Input: sung lines with word (and optionally syllable) timings, as written by the section
aligner (timing.json):
  {"lines": [{"text", "start", "end",
              "words": [{"w", "start", "end", "syllables": [{"s", "start", "end"}]?}]}]}
The old align stage's form, words as [word, start, end], is accepted too.

Rules (from the line-splitting research, docs in the PR):
  1. every sung line break is kept (the lyrics' own lines are the best phrase boundaries);
  2. a sung line longer than SOFT_CHARS is split by a small DP, at a comma or a clause start,
     preferably where the singer breathes; a split with no text cue, or after a function word
     ("the", "and", "to"...), is penalised;
  3. no rest >= FORCE_REST inside one screen line;
  4. two rows alternate. The first two lines of a block appear together, LEAD_BLOCK (or 1.5 bars)
     before singing; line n takes the row of line n-2 when that one is sung, so the next line is
     always visible while the current one is sung (at least MIN_LEAD early when possible);
  5. a rest >= BLOCK_REST ends a block: the screen clears LINGER after the last syllable and the
     next block gets a count-in.

Pure functions (no files) so it can be unit-tested.
"""
from __future__ import annotations

import re

import numpy as np

from .sylsplit import respell

SOFT_CHARS = 38       # longer screen lines cost extra
HARD_CHARS = 48       # longer screen lines are not allowed (unless one word is longer)
MIN_CHARS = 12
FORCE_REST = 2.0      # a rest this long always breaks the line
BLOCK_REST = 3.0      # a rest this long ends a block (clear + count-in)
LEAD_BLOCK = 3.0      # first lines of a block appear this early ...
LEAD_BARS = 1.5       # ... or this many bars, whichever is longer
MIN_LEAD = 1.0
LINGER = 0.8          # a line with no successor in its row stays this long after its last syllable
SLOT_FREE = 0.15      # a row is reused this long after its line was sung
HOLD_FIRST = 0.0      # extra lead for the very first line (title card handles the intro)

FUNC_END = set("""the a an to and or but so just 'cause cause i i'll i'm there's when with before your my
our their his her of for in at by from that this it's is was we'll we you're nothing's whatever's gonna
it keep""".split())
OK_END = set("on in you through do say strong away here".split())
CLAUSE_START = set("""'cause cause there's so just before when with whatever's keep hear no if but and
i'll i'm nothing's""".split())


def key(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower().replace("\u2019", "'"))


# ---- input ------------------------------------------------------------------------------------
def words_of(line: dict) -> list[dict]:
    """One sung line -> [{w, s, e, syl: [(text, s, e), ...]}]. Syllable texts join to the word."""
    out = []
    for x in line["words"]:
        if isinstance(x, (list, tuple)):
            w, s, e, syl = x[0], float(x[1]), float(x[2]), None
        else:
            w, s, e, syl = x["w"], float(x["start"]), float(x["end"]), x.get("syllables")
        if not re.search(r"\w", w):          # stray punctuation token: glue to the previous word
            if out:
                out[-1]["w"] += w.strip()
                out[-1]["syl"][-1] = (out[-1]["syl"][-1][0] + w.strip(),) + out[-1]["syl"][-1][1:]
            continue
        if syl:
            sy = [(q["s"], float(q["start"]), float(q["end"])) for q in syl]
            if "".join(t for t, _, _ in sy) == w:
                sy = [(t, a, b) for t, (_, a, b) in zip(respell(w, [t for t, _, _ in sy]), sy)]
            if "".join(t for t, _, _ in sy).replace("-", "") != w.replace("-", ""):
                sy = [(w, s, e)] if len(sy) == 1 else sy   # keep timing; text mismatch is cosmetic
        else:
            sy = [(w, s, e)]
        out.append({"w": w, "s": s, "e": e, "syl": sy})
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
    punct = bool(re.search(r"[,.;:!?\"]$", w["w"]))
    if punct:
        c -= 1.5; why.append("comma")
    starter = key(nxt["w"]) in CLAUSE_START
    if starter:
        c -= 1.5; why.append("clause start")
    if w["e"] - w["s"] >= 1.8 * beat and key(w["w"]) not in FUNC_END:
        c -= 1.0; why.append("long note")
    if not (punct or starter or g >= 0.6):
        c += 3.0; why.append("no text cue")
    if key(w["w"]) in FUNC_END and key(w["w"]) not in OK_END:
        c += 3.0; why.append("function word")
    return c, why


def line_cost(ws: list[dict], i: int, j: int, beat: float, next_start: float | None) -> float:
    text = " ".join(w["w"] for w in ws[i:j + 1])
    ch = len(text)
    c = 2.5
    if ch > SOFT_CHARS:
        c += 0.35 * (ch - SOFT_CHARS)
    if ch > HARD_CHARS and j > i:
        c += 50
    if ch < MIN_CHARS:
        c += 0.3 * (MIN_CHARS - ch)
    for k in range(i, j):
        g = ws[k + 1]["s"] - ws[k]["e"]
        c += 50 if g >= FORCE_REST else (1.0 if g >= 1.0 else 0)
    end = ws[j]["e"] if next_start is None else min(next_start, ws[j]["e"] + 1.0)
    bars = (end - ws[i]["s"]) / (4 * beat)
    if bars < 1.2:
        c += 3.0 * (1.2 - bars)
    if bars > 2.6:
        c += 2.5 * (bars - 2.6)
    return c


def split_line(ws: list[dict], beat: float, level=None, thr: float = -45.0) -> list[tuple[int, int, list[str]]]:
    """DP over word boundaries of one sung line -> [(i, j, reasons for the break after j)]."""
    n = len(ws)
    best, back = [0.0] + [1e18] * n, [0] * (n + 1)
    bc = [break_cost(ws, k, beat, level, thr) for k in range(n - 1)]
    for j in range(1, n + 1):
        for i in range(max(0, j - 14), j):
            nxt = ws[j]["s"] if j < n else None
            v = best[i] + line_cost(ws, i, j - 1, beat, nxt) + (bc[j - 1][0] if j < n else 0.0)
            if v < best[j]:
                best[j], back[j] = v, i
    out, j = [], n
    while j > 0:
        i = back[j]
        out.append((i, j - 1, bc[j - 1][1] if j < n else ["sung line end"]))
        j = i
    return out[::-1]


def fmt(ws: list[dict]) -> str:
    t = " ".join(w["w"] for w in ws).strip()
    t = re.sub(r"[,;]+$", "", t)
    m = re.match(r"^([\"'(]*)(.)", t)
    return t[:m.end(1)] + t[m.end(1)].upper() + t[m.end(2):] if m else t


def segment(lines: list[dict], beat: float, level=None, thr: float = -45.0) -> list[dict]:
    """Sung lines -> screen lines {text, words, start, end, src_line, why}."""
    out = []
    all_ws = [words_of(line) for line in lines]
    # a word capitalised mid-line ("There's Nothing") is lowered if the lyrics also have it in lower
    # case; names, which are never written in lower case, stay as they are
    lower_seen = {key(w["w"]) for ws in all_ws for w in ws if w["w"][:1].islower()}
    for li, ws in enumerate(all_ws):
        if not ws:
            continue
        for w in ws[1:]:
            if w["w"][:1].isupper() and key(w["w"]) in lower_seen and not re.match(r"^I($|')", w["w"]):
                w["w"] = w["w"][0].lower() + w["w"][1:]
                t, a, b = w["syl"][0]
                w["syl"] = [(t[:1].lower() + t[1:], a, b)] + w["syl"][1:]
        for i, j, why in split_line(ws, beat, level, thr):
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
        for n, i in enumerate(blk):
            l = L[i]
            l["row"], l["block"] = n % 2, bi
            l["countin"] = n == 0
            l["show"] = t0 if n < 2 else L[blk[n - 2]]["end"] + SLOT_FREE
        for n, i in enumerate(blk):
            l = L[i]
            l["hide"] = L[blk[n + 2]]["show"] if n + 2 < len(blk) else l["end"] + LINGER
            l["hide"] = max(l["hide"], l["end"] + 0.1)
        prev_hide = max(L[i]["hide"] for i in blk)
    for l in L:
        l["lead"] = l["start"] - l["show"]
    return L


def layout(lines: list[dict], beat: float, level=None, thr: float = -45.0) -> list[dict]:
    return pace(segment(lines, beat, level, thr), beat)
