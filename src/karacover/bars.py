"""Check of the singing timing against the bars: is a repeated line sung at the same place in the bar?

  repeats    lines with (nearly) the same words
  expected   where a word would start if it came at the same place in the bar as in at least two other
             repeats that agree with each other
  alarm      the word starts somewhere else, and the evidence for its start was weak. It can be more than half
             a bar off, so the same place in the bar before and in the bar after is tried as well
  look       the sound is searched again near the expected place. Only what is found there can become the new
             start: the bars say where to look, never when a word starts

Words without repeats, or with the same mistake in every repeat, are not helped.
"""
from __future__ import annotations

import difflib
import re

import numpy as np

from .beats import Grid

SAME = 0.1                           # starts this close are the same place
FAR = 0.15                           # an alarm if the start is further than this from the expected place
ALIKE = 0.9                          # how much of the words two repeats must share
HALF = 0.5                           # doubt: fewer than half of the fine runs chose the start


def repeats(words: list[str], line_of: list[int]) -> list[list[int]]:
    """For every word the same word in the most similar other lines."""
    words = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
    lines = [[i for i in range(len(words)) if line_of[i] == n] for n in range(max(line_of) + 1)]
    out: list[list[int]] = [[] for _ in words]
    for x, own in enumerate(lines):
        found = []
        for y, other in enumerate(lines):
            if x != y:
                m = difflib.SequenceMatcher(None, [words[i] for i in own], [words[i] for i in other], autojunk=False)
                found.append((round(m.ratio(), 3), other, m.get_matching_blocks()))
        got = 0
        for alike in sorted({f[0] for f in found if f[0] >= ALIKE}, reverse=True):
            if got >= 2:                                     # less similar lines only if there are too few
                break
            for _, other, blocks in (f for f in found if f[0] == alike):
                got += 1
                for a, b, n in blocks:
                    for k in range(n):
                        out[own[a + k]].append(other[b + k])
    return out


def expected(start: float, others: list[float], grid: Grid) -> list[float]:
    """Places near `start` on which at least two repeats agree, best supported first."""
    p, m, left = grid.position(start), grid.meter, []
    for o in others:                                         # the same place in the bar, the nearest one
        left.append(grid.time(p + (grid.position(o) - p + m / 2) % m - m / 2))
    left.sort()
    out = []
    while len(left) > 1:
        group = max(([t for t in left if a <= t <= a + SAME] for a in left), key=len)
        if len(group) < 2:
            break
        out.append(float(np.median(group)))
        left = [t for t in left if t not in group]
    return out


def check(words: list[str], line_of: list[int], starts: list[float], share: list[float], hints: list[list],
          voices: list[list[float]], look, grid: Grid) -> list[dict]:
    """share: part of the fine runs that chose the start. hints: other timings of the word (or None).
    voices: every place any run or timing has for it. look(i, place): (start, sounds) if the sound has the
    word near that place, otherwise None.
    Returns the alarms where the start was in doubt: {"i", "old", "expected", "new", "sounds"}; new is None
    if the word stays."""
    out = []
    for i, same in enumerate(repeats(words, line_of)):
        places = expected(starts[i], [starts[j] for j in same], grid)
        if not places or min(abs(starts[i] - p) for p in places) <= FAR:
            continue
        if share[i] >= HALF and any(h is not None and abs(h - starts[i]) <= SAME for h in hints[i]):
            continue
        found, place = None, places[0]
        for p in sorted((grid.time(grid.position(p) + k * grid.meter) for p in places for k in (-1, 0, 1)),
                        key=lambda p: abs(p - starts[i])):   # also in the bar before and after
            if any(abs(v - p) <= FAR for v in voices[i]):    # a voice must be there
                found = look(i, p)
                if found:
                    place = p
                    break
        out.append({"i": i, "old": starts[i], "expected": place, "new": found[0] if found else None,
                    "sounds": found[1] if found else None})
    return out
