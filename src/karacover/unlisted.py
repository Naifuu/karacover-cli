"""Lines the singer sings and the published lyrics lack.

standard.follow() has to explain every heard word by some published line, so it lays a line that is not sung over the
words of one the lyrics lack. Such a line gives itself away: what was heard sounds different, although the
transcripts agree with each other on what they heard. A line that is only misheard still has words that are the
same or sound alike. remove() takes such lines out of the draft.

add() then makes new lines of the words that no line explains, as far as most transcripts wrote the same. In between,
lost.restore() puts back published lines, so that a published line always wins over one made of transcript words."""
from __future__ import annotations

from . import layout
from .evidence import plain, sim
from .facts import by_sound, sounds_of
from .standard import ADLIB, letters_of

ALIKE = .5              # a line whose sounds match what was heard less than this is not that line
HEARD = .6              # ... unless this share of its words was heard
AGREE = .7              # share of the heard words that most transcripts agree on
WORDS, PAUSE = 3, 1.0   # shortest new line; seconds between two lines
ALONE = 6.0             # a first or last line this many seconds from the others may be the announced title
CAPITAL = 3.0           # what a capital letter is worth as a place to split; compare layout.break_cost()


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


def _song(draft: dict) -> tuple[int, int]:
    """First and last transcript word of the published lines. Before and after them there is often talk: an
    announcement, thanks to the audience. The title in an announcement looks like a sung line that stands alone."""
    T = draft["transcript"]
    L = [(min(k), max(k)) for l in draft["lines"] if l.get("li") is not None and (k := _heard(l))]
    if len(L) > 2 and T[L[1][0]]["s"] - T[L[0][1]]["e"] > ALONE:
        L = L[1:]
    if len(L) > 2 and T[L[-1][0]]["s"] - T[L[-2][1]]["e"] > ALONE:
        L = L[:-1]
    return (L[0][0], L[-1][1]) if L else (len(T), -1)


def _split(words: list[dict], lower: set[str]) -> list[list[dict]]:
    """Transcript words as lines that fit one row of the screen: cut at a pause, a comma, a clause start or where
    the transcript starts a new sentence. lower: words that are also written with a small letter, so no names."""
    if layout.approx_width(" ".join(w["w"] for w in words)) <= layout.SOFT_WIDTH or len(words) < 2 * WORDS:
        return [words]

    def cost(k):                                             # of a cut before word k
        capital = words[k]["w"][0].isupper() and plain(words[k]["w"]) in lower
        uneven = abs(2 * k - len(words)) / len(words)
        return layout.break_cost(words, k - 1, .5, None, 0)[0] - CAPITAL * capital + 2 * uneven

    k = min(range(WORDS, len(words) - WORDS + 1), key=cost)
    return _split(words[:k], lower) + _split(words[k:], lower)


def add(draft: dict) -> list[str]:
    """Adds the lines the lyrics lack to the draft, in place. Returns what was done, in plain words.
    draft["other"]: when words were heard that stay without a line, talk before and after the song: [[start, end]]."""
    T, notes, lines = draft["transcript"], [], draft["lines"]
    used, (begin, end) = _explained(draft, lines), _song(draft)
    lower = {plain(w["w"]) for w in T if w["w"][:1].islower()} | {
        plain(w) for l in draft["official"] for w in l if w[:1].islower()}
    runs: list[list[int]] = []
    draft["other"] = []
    for i, w in enumerate(T):
        if i in used or letters_of(w["w"]) in ADLIB:
            continue
        if runs and runs[-1][-1] == i - 1 and i - 1 not in (begin, end) and w["s"] - T[i - 1]["e"] < PAUSE:
            runs[-1].append(i)
        else:
            runs.append([i])
    for r in runs:
        ks = [i for i in r if T[i]["sure"]]
        if len(ks) < WORDS or len(ks) < AGREE * len(r):
            continue
        if not begin < ks[0] < end:
            draft["other"] += [[T[i]["s"], T[i]["e"]] for i in ks]
            continue
        for part in _split([{**T[i], "ti": i} for i in ks], lower):
            ws = [{"w": w["w"].strip(' .,!?"'), "t": [w["s"], w["e"]], "ti": w["ti"]} for w in part]
            line = {"text": " ".join(w["w"] for w in ws), "li": len(draft["official"]), "words": ws,
                    "span": [part[0]["s"], part[-1]["e"]], "unlisted": True}
            draft["official"].append([w["w"] for w in ws])
            draft["optional"].append([False] * len(ws))
            first = lambda l: min((w["t"][0] for w in l["words"] if w["t"]), default=None)  # noqa: E731
            at = next((k for k, l in enumerate(lines) if first(l) is not None and first(l) > part[0]["s"]), len(lines))
            lines.insert(at, line)
            notes.append(f"sung, but not in the published lyrics: '{line['text']}' at {part[0]['s']:.1f}s")
    return notes
