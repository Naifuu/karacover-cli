"""Lines the singer sings and the published lyrics lack.

standard.follow() has to explain every heard word by some published line, so it lays a line that is not sung over the
words of one the lyrics lack. Such a line gives itself away: what was heard sounds different, although the
transcripts agree with each other on what they heard. A line that is only misheard still has words that are the
same or sound alike. remove() takes such lines out of the draft.

add() then makes new lines of the words that no line explains, as far as most transcripts wrote the same. In between,
lost.restore() puts back published lines, so that a published line always wins over one made of transcript words."""
from __future__ import annotations

from .evidence import plain, sim
from .facts import by_sound, sounds_of
from .standard import ADLIB, letters_of

ALIKE = .5              # a line whose sounds match what was heard less than this is not that line
HEARD = .6              # ... unless this share of its words was heard
AGREE = .7              # share of the heard words that most transcripts agree on
WORDS, PAUSE = 3, 1.0   # shortest new line; seconds between two lines


def share(line: list[str], words: list[str]) -> float:
    """Words of the line that were heard, the same or sounding alike and in order; of the longer of the two."""
    n, m = len(line), len(words)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a, b = line[i - 1], words[j - 1]
            q = 1.0 if a == b else max(sim(a, b), by_sound(a, b))
            D[i][j] = max(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1] + (q if q >= .6 else 0))
    return D[n][m] / max(n, m, 1)


def alike(line: list[str], words: list[str]) -> float:
    """How much of the sounds of the line lies in what was heard; what was heard may be longer at both ends."""
    x, y = ([p for w in ws for p in (sounds_of(w) or [w])] for ws in (line, words))
    if not x:
        return 1.0
    d = [0] * (len(y) + 1)
    for i, u in enumerate(x, 1):
        n = [i]
        for j, v in enumerate(y, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (u != v)))
        d = n
    return 1 - min(d) / len(x)


def _heard(line: dict) -> list[int]:
    return [w["ti"] for w in line["words"] if w.get("ti") is not None]


def _explained(draft: dict, lines: list[dict]) -> set[int]:
    """The transcript words that these published lines, or hidden backing vocals, account for."""
    used = set(draft.get("hidden", []))
    for l in lines:
        k = _heard(l)
        if l.get("li") is not None and k:
            used |= set(range(min(k), max(k) + 1))
    return used


def remove(draft: dict) -> list[str]:
    """Takes lines that lie over other words out of the draft, in place. Returns what was done, in plain words."""
    T, notes, kept, used = draft["transcript"], [], [], set(draft.get("hidden", []))
    for l in draft["lines"]:
        k = _heard(l)
        if l.get("li") is not None and k:
            seg = [T[i] for i in range(min(k), max(k) + 1) if i not in used]
            other = [w for w in seg if w["sure"] and letters_of(w["w"]) not in ADLIB]
            own, said = [plain(w["w"]) for w in l["words"]], [plain(w["w"]) for w in seg]
            if (len(other) >= WORDS and len(other) >= AGREE * len(seg)
                    and share(own, said) < HEARD and alike(own, said) < ALIKE):
                notes.append(f"not sung here, other words were heard: '{l['text']}'")
                continue
            used |= set(range(min(k), max(k) + 1))
        kept.append(l)
    draft["lines"] = kept
    return notes


def add(draft: dict) -> list[str]:
    """Adds the lines the lyrics lack to the draft, in place. Returns what was done, in plain words."""
    T, notes, lines = draft["transcript"], [], draft["lines"]
    used = _explained(draft, lines)
    # before the first and after the last published line there is often talk: an announcement, thanks to the audience
    own = [i for l in lines if l.get("li") is not None for i in _heard(l)]
    first_own, last_own = min(own, default=len(T)), max(own, default=-1)
    runs: list[list[int]] = []
    for i, w in enumerate(T):
        if not first_own < i < last_own or i in used or letters_of(w["w"]) in ADLIB:
            continue
        if runs and runs[-1][-1] == i - 1 and w["s"] - T[i - 1]["e"] < PAUSE:
            runs[-1].append(i)
        else:
            runs.append([i])
    for r in runs:
        ks = [i for i in r if T[i]["sure"]]
        if len(ks) < WORDS or len(ks) < AGREE * len(r):
            continue
        ws = [{"w": T[i]["w"].strip(' .,!?"'), "t": [T[i]["s"], T[i]["e"]], "ti": i} for i in ks]
        line = {"text": " ".join(w["w"] for w in ws), "li": len(draft["official"]), "words": ws,
                "span": [T[ks[0]]["s"], T[ks[-1]]["e"]], "unlisted": True}
        draft["official"].append([w["w"] for w in ws])
        draft["optional"].append([False] * len(ws))
        first = lambda l: min((w["t"][0] for w in l["words"] if w["t"]), default=None)  # noqa: E731
        at = next((k for k, l in enumerate(lines) if first(l) is not None and first(l) > T[ks[0]]["s"]), len(lines))
        lines.insert(at, line)
        notes.append(f"sung, but not in the published lyrics: '{line['text']}' at {T[ks[0]]['s']:.1f}s")
    return notes
