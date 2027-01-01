"""No published line that the transcripts heard may be missing from the draft.

standard.follow() looks for one path through the lyrics. If the path jumps over a line, its words stand in no line,
and nothing after it can bring a whole line back: the word check knows single words only. This looks at the words of
every transcript that no line of the draft explains. Where at least three of six wrote (nearly) the same published
line, the line comes back, at their time.
"""
from __future__ import annotations

from . import facts

HEARD = 3                # transcripts that must have written the line
NEAR = 1 / 3             # part of its words that may differ
WORDS = 3                # shorter lines are left to the word check
GAP = 1.5                # seconds without a word between two stretches
SAME = .6                # seconds: one word in two transcripts


def distance(a: list[str], b: list[str]) -> float:
    """0 = the same words, 1 = nothing in common. Words that sound alike differ a little."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (0 if x == y else .4 if facts.alike(x, y) else 1.4)))
        d = n
    return d[-1] / max(len(a), len(b), 1)


def window(line: list[str], said: list[str]) -> tuple[float, int, int]:
    """The part of what was said that is most like the line: (distance, first word, end)."""
    n = len(line)
    sizes = range(max(1, n - int(n * NEAR)), n + int(n * NEAR) + 1)
    return min(((distance(line, said[a:a + k]), a, min(a + k, len(said))) for a in range(len(said)) for k in sizes
                if a + k <= len(said)), default=(1.0, 0, 0))


def unexplained(draft: dict, transcripts: dict[str, list[dict]]) -> list[dict[str, list[dict]]]:
    """Stretches of words that stand between two lines of the draft: {transcript: words}, in order of time."""
    R, line, t = [], [], 0.0
    for li, l in enumerate(draft["lines"]):
        for w in l["words"]:
            if facts.norm(w["w"]):
                t = max(t, w["t"][0]) if w["t"] else t
                R.append((facts.norm(w["w"]), t))
                line.append(li)
    free = []
    for name, words in transcripts.items():
        T = [w for w in words if facts.norm(w["w"])]
        _, inside = facts._match(R, [(facts.norm(w["w"]), w["s"]) for w in T], .35, .5, 3)
        for g, js in enumerate(inside):
            if len(js) >= WORDS and not (0 < g < len(R) and line[g - 1] == line[g]):
                free += [(name, T[j]) for j in js]
    out: list[dict] = []
    last = -99.0
    for name, w in sorted(free, key=lambda x: x[1]["s"]):
        if w["s"] - last > GAP:
            out.append({})
        out[-1].setdefault(name, []).append(w)
        last = w["s"]
    return out


def restore(draft: dict, transcripts: dict[str, list[dict]]) -> list[str]:
    """Puts lost lines back into the draft, in place. Returns what was done, in plain words."""
    notes: list[str] = []
    while new := _restore(draft, transcripts):               # a line that is back can show that another one is missing
        notes += new
    return notes


def _restore(draft: dict, transcripts: dict[str, list[dict]]) -> list[str]:
    lines = {}
    for li, (ws, optional) in enumerate(zip(draft["official"], draft["optional"])):
        own = [w for w, o in zip(ws, optional) if not o and facts.norm(w)]
        if len(own) >= WORDS:
            lines.setdefault(tuple(facts.norm(w) for w in own), (li, own))
    used = {l.get("li") for l in draft["lines"]}
    notes = []
    for heard in unexplained(draft, transcripts):
        texts = {k: [facts.norm(w["w"]) for w in v] for k, v in heard.items()}
        best = None
        for key, (li, own) in lines.items():
            near = {}
            for k, h in texts.items():
                d, i, j = window(list(key), h)
                if d <= NEAR:
                    near[k] = (d, heard[k][i:j])
            at = facts.median([v[0]["s"] for _, v in near.values()]) if near else 0
            near = {k: (d, v) for k, (d, v) in near.items() if abs(v[0]["s"] - at) < GAP}
            if len(near) >= HEARD:
                rank = (-len(near), sum(d for d, _ in near.values()) / len(near), li in used)
                if best is None or rank < best[0]:
                    best = (rank, li, own, min(near.values(), key=lambda x: x[0])[1])
        if best is None:
            continue
        _, li, own, said = best
        if any(l.get("span") and facts.norm(l["text"]) == facts.norm(" ".join(own))
               and l["span"][0] < said[-1]["e"] and said[0]["s"] < l["span"][1] for l in draft["lines"]):
            continue                                         # it stands there already, only its words lie apart
        partner, _ = facts._match([(facts.norm(w), said[0]["s"]) for w in own],
                                  [(facts.norm(w["w"]), said[0]["s"]) for w in said], 0, 0, 0)
        words = [{"w": w, "t": None if j is None else [said[j]["s"], said[j]["e"]], "ti": None}
                 for w, j in zip(own, partner)]
        for w in words:                                      # its place in the joint transcript: nobody else may claim it
            if w["t"]:
                w["ti"] = min((i for i, x in enumerate(draft["transcript"]) if facts.norm(x["w"]) == facts.norm(w["w"])
                               and abs(x["s"] - w["t"][0]) < SAME), default=None,
                              key=lambda i: abs(draft["transcript"][i]["s"] - w["t"][0]))
        new = {"text": " ".join(own), "li": li, "words": words, "span": [said[0]["s"], said[-1]["e"]]}
        start = [next((w["t"][0] for w in l["words"] if w["t"]), None) for l in draft["lines"]]
        at = next((i for i, s in enumerate(start) if s is not None and s > new["span"][0]), len(start))
        draft["lines"].insert(at, new)
        used.add(li)
        notes.append(f"line heard by {-best[0][0]} of {len(transcripts)} transcripts put back: '{new['text']}'")
    return notes
