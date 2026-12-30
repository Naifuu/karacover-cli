"""Sung structure: which official lines are sung, in what order and how many times.

The official lyrics supply the wording; the Whisper transcript of the vocal stem supplies the
structure. Singing transcription is noisy (about one mistake per line, missed stretches, hums,
spoken intros), so the transcript never supplies words. It only decides a path through the
official text:

  * lines in their written order cost nothing;
  * a skipped line costs SKIP, a jump back (a repeated line or a repeated chorus block) costs BACK,
    and a phrase sung twice inside a line ("nothing you could say, nothing you could say") costs
    PHRASE_REPEAT;
  * each official word is either matched to a heard word (fuzzy, so "can"/"could" or a misheard
    word costs little), or missed (MISS). Heard words that fit no line (speech, ad-libs,
    mishearings) cost EXTRA each and are thrown away.

This is a word-level sequence alignment (a profile HMM, roughly) solved by dynamic programming.

The path only skips lines that the transcript has no trace of. Whisper also misses things that
were sung, so a skipped line goes to `decide_unheard`, which looks at the vocal stem: a line is
kept if the stem has enough loud, untranscribed vocals where the line would go, and dropped
otherwise. Lines made only of vocables ("la-da-da", "ooh") are never kept unheard: hums are loud
too. If the plan would drop too much of the song, the official lyrics are used as they are and the
report says so.

Pure functions only (no files, no Whisper), so it can be unit-tested.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

# scores (a matched word scores about 1)
EXTRA = -0.3          # a heard word that belongs to no line
MISS = -0.5           # an official word not heard
SKIP = 1.5            # per skipped line
BACK = 3.0            # jump back: a repeated line or block
PHRASE_REPEAT = 1.5   # a comma-phrase of >= 3 words sung again right away
NEG = -1e9

MAX_DROP_SHARE = 0.4  # dropping more than this share of the official lines: don't trust the plan

VOCABLES = {"la", "da", "na", "oh", "ooh", "oo", "ah", "aah", "mm", "mmm", "hmm", "uh", "woah", "whoa", "wo",
            "yeah", "hey", "ha", "doo", "dum", "ba", "sha", "nah", "ay", "eh", "o", "ohh", "uhh", "hm"}

SAME = {"ok": "okay", "cause": "because", "cuz": "because", "coz": "because", "till": "until",
        "til": "until", "em": "them", "ya": "you", "yea": "yeah", "alright": "allright"}


def norm(word: str) -> str:
    """Comparison key for one word: case, accents, punctuation and common spellings ignored."""
    w = unicodedata.normalize("NFKD", word.lower().replace("&", "and"))
    w = re.sub(r"[\W_]", "", "".join(c for c in w if not unicodedata.combining(c)))
    w = SAME.get(w, w)
    return w[:-1] if len(w) > 4 and w.endswith("ing") else w  # nothin' == nothing


def is_vocable_line(text: str) -> bool:
    parts = [norm(p) for p in re.split(r"[\s\-]+", text)]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in VOCABLES or re.fullmatch(r"(la|da|na|doo|ba)+", p) for p in parts)


def clean_transcript(words: list[dict]) -> list[dict]:
    """Heard words worth aligning: no empty tokens, no hallucinated runs.

    Whisper sometimes repeats a stretch it already heard, squeezed into almost no time
    (Criminal: 'bum bum bum bum He lies, he bluffs...' all at 16.86 s). A run of 3+ words under
    30 ms each is dropped, together with the very short words (< 120 ms) right around it."""
    ws = [w for w in words if norm(w["w"])]
    dur = [w["e"] - w["s"] for w in ws]
    keep = [True] * len(ws)
    i = 0
    while i < len(ws):
        j = i
        while j < len(ws) and dur[j] < 0.03:
            j += 1
        if j - i >= 3:
            a, b = i, j
            while a > 0 and dur[a - 1] < 0.12:
                a -= 1
            while b < len(ws) and dur[b] < 0.12:
                b += 1
            for k in range(a, b):
                keep[k] = False
        i = max(j, i + 1)
    return [w for w, k in zip(ws, keep) if k]


def phrases(line: str) -> list[tuple[int, int]]:
    """(first, last+1) word index of each comma/semicolon phrase in a line."""
    toks = line.split()
    out, start = [], 0
    for k, t in enumerate(toks):
        if t.endswith((",", ";")) or k == len(toks) - 1:
            out.append((start, k + 1))
            start = k + 1
    return out


def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return NEG
    r = SequenceMatcher(None, a, b).ratio()
    return r - 0.2 if r >= 0.7 else NEG


@dataclass
class Sung:
    """One sung occurrence of an official line."""
    line: int                       # 0-based index into the official lines
    phrases: list[int]              # phrase indices as sung, e.g. [0, 1] or [0, 0, 1, 1]
    words: list[tuple[int, int]] = field(default_factory=list)  # (official word index, transcript index)
    heard: bool = True              # False: kept although nothing of it was heard
    note: str = ""                  # why it is here when not plainly heard

    def matched(self) -> int:
        return len(self.words)


def plan(lines: list[str], heard: list[str]) -> list[Sung]:
    """Best path through the official lines for the heard words (both already split; heard
    words normalised with norm()). Returns the sung occurrences in order."""
    L = [[norm(t) for t in l.split()] for l in lines]
    n = len(L)
    # state index: (line i, position k) with k in 0..len -> flat
    off = np.zeros(n + 1, int)
    for i in range(n):
        off[i + 1] = off[i] + len(L[i]) + 1
    S = int(off[-1])
    line_of = np.zeros(S, int)
    pos_of = np.zeros(S, int)
    for i in range(n):
        line_of[off[i]:off[i + 1]] = i
        pos_of[off[i]:off[i + 1]] = np.arange(len(L[i]) + 1)
    starts, ends = off[:-1], off[1:] - 1
    weight = {}

    def wt(w):  # short function words carry less evidence
        if w not in weight:
            weight[w] = 1.0 if len(w) >= 3 else 0.6
        return weight[w]

    # phrase repeat edges: end of phrase -> start of the same phrase
    prep = []  # (from_state, to_state)
    for i in range(n):
        ph = phrases(lines[i])
        if len(ph) < 2:
            continue
        for a, b in ph:
            words = [w for w in L[i][a:b] if w]
            if len(words) >= 3 and not is_vocable_line(" ".join(words)):
                prep.append((int(off[i] + b), int(off[i] + a)))

    J = np.full((n, n), -BACK)
    for i in range(n):
        for k in range(i + 1, n):
            J[i, k] = -SKIP * (k - i - 1)

    # word similarity: official word (flat state of the word) x heard word
    vocab_h = sorted(set(heard))
    hidx = {w: k for k, w in enumerate(vocab_h)}
    is_word = pos_of < np.array([len(L[i]) for i in line_of])
    sim_cache = {}
    simW = np.full((S, len(vocab_h)), NEG)
    for s in np.flatnonzero(is_word):
        ow = L[line_of[s]][pos_of[s]]
        for hw, k in hidx.items():
            key = (ow, hw)
            if key not in sim_cache:
                sim_cache[key] = _sim(ow, hw) * (wt(ow) if ow == hw else 1.0)
            simW[s, k] = sim_cache[key]

    m = len(heard)
    # back pointers per column: kind and source
    # kinds: 0 none/start, 1 match (s-1, j-1), 2 extra (s, j-1), 3 miss (s-1, j) pre-jump layer,
    #        4 jump from line end (src state, j), 5 miss post-jump layer, 6 phrase repeat (src, j)
    colsA, colsB = [], []

    def miss_pass(v, bk, src, kind):
        for s in range(S):
            if is_word[s] and v[s] + MISS > v[s + 1]:
                v[s + 1] = v[s] + MISS
                bk[s + 1] = kind
                src[s + 1] = s

    prev = None
    for j in range(m + 1):
        A = np.full(S, NEG)
        Ak = np.zeros(S, np.int8)
        As = np.full(S, -1, int)
        if j == 0:
            A[starts] = -SKIP * np.arange(n)
        else:
            h = hidx[heard[j - 1]]
            ext = prev + EXTRA
            A[:] = ext
            Ak[:] = 2
            As[:] = np.arange(S)
            mt = np.full(S, NEG)
            mt[1:] = prev[:-1] + simW[:-1, h]
            mt[1:][~is_word[:-1]] = NEG
            better = mt > A
            A[better] = mt[better]
            Ak[better] = 1
            As[better] = np.arange(S)[better] - 1
        miss_pass(A, Ak, As, 3)
        # jumps from line ends, and phrase repeats
        B = np.full(S, NEG)
        Bk = np.zeros(S, np.int8)
        Bs = np.full(S, -1, int)
        endv = A[ends]
        cand = endv[:, None] + J
        best_from = np.argmax(cand, axis=0)
        bestv = cand[best_from, np.arange(n)]
        B[starts] = bestv
        Bk[starts] = 4
        Bs[starts] = ends[best_from]
        for f, t in prep:
            v = A[f] - PHRASE_REPEAT
            if v > B[t]:
                B[t], Bk[t], Bs[t] = v, 6, f
        miss_pass(B, Bk, Bs, 5)
        useB = B > A
        F = np.where(useB, B, A)
        colsA.append((Ak, As))
        colsB.append((Bk, Bs, useB))
        prev = F

    # end: any line end, remaining lines skipped
    tail = prev[ends] - SKIP * (n - 1 - np.arange(n))
    s = int(ends[int(np.argmax(tail))])
    j = m
    layer = "F"
    path = []  # (kind, state, j) events, backwards
    while True:
        Bk, Bs, useB = colsB[j]
        Ak, As = colsA[j]
        if layer == "F":
            layer = "B" if useB[s] else "A"
        if layer == "B":
            k, src = Bk[s], Bs[s]
            if k == 5:
                s = src
                continue
            path.append((int(k), s, j, int(src)))
            s, layer = int(src), "A"
            continue
        k, src = Ak[s], As[s]
        if j == 0 and k == 0:
            break
        if k == 3:
            s = int(src)
            continue
        if k == 1:
            path.append((1, s, j, int(src)))
        s, j, layer = int(src), j - 1, "F"
    path.reverse()

    # rebuild occurrences
    out: list[Sung] = []
    cur = Sung(int(line_of[s]), [0])  # s is now the start state
    ph_cache = {i: phrases(lines[i]) for i in range(n)}

    def phrase_at(i, k):
        for p, (a, b) in enumerate(ph_cache[i]):
            if a <= k < b:
                return p
        return len(ph_cache[i]) - 1

    for kind, st, jj, src in path:
        if kind == 1:  # match of official word at src (state before word)
            i, k = int(line_of[src]), int(pos_of[src])
            cur.words.append((int(off[i]) - i + k, jj - 1))  # global word index = off - i + k
        elif kind == 4:
            out.append(cur)
            cur = Sung(int(line_of[st]), [0])
        elif kind == 6:
            i = int(line_of[st])
            cur.phrases.append(phrase_at(i, int(pos_of[st])))
    out.append(cur)
    # phrase sequence: phrases advance as words are passed; rebuild from the phrase-repeat marks
    for occ in out:
        ph = ph_cache[occ.line]
        seq = []
        reps = occ.phrases[1:]
        # phrases in order, inserting each repeat right after the phrase it repeats
        for p in range(len(ph)):
            seq.append(p)
            while reps and reps[0] == p:
                seq.append(p)
                reps.pop(0)
        occ.phrases = seq
    return out


def skipped_between(occ: list[Sung], n: int) -> list[tuple[int, list[int]]]:
    """(position in occ where they would go, skipped official lines) for each forward skip,
    including lines before the first and after the last occurrence."""
    out, prev = [], -1
    for p, o in enumerate(occ + [Sung(n, [])]):
        if o.line > prev + 1:
            out.append((p, list(range(prev + 1, o.line))))
        prev = o.line
    return out


def display_lines(line: str, seq: list[int]) -> list[str]:
    """Official text of one sung occurrence, split where a phrase is repeated.

    [0, 1] -> the line as written; [0, 0, 1, 1] -> 'A, A,' and 'B, B'."""
    ph = phrases(line)
    toks = line.split()
    if seq == list(range(len(ph))):
        return [line]
    runs = []  # [phrase, count]
    for p in seq:
        if runs and runs[-1][0] == p:
            runs[-1][1] += 1
        else:
            runs.append([p, 1])
    out, single = [], []
    for p, c in runs:
        text = " ".join(toks[ph[p][0]:ph[p][1]])
        if c == 1:
            single.append(text)
            continue
        if single:
            out.append(" ".join(single))
            single = []
        first = text if text.endswith((",", ";")) else text + ","
        again = [_lower_first(first)] * (c - 2) + [_lower_first(text)]
        out.append(" ".join([first] + again))
    if single:
        out.append(" ".join(single))
    out = [o.rstrip(",;") if i < len(out) - 1 else o for i, o in enumerate(out)]
    if line[:1].isupper():  # each shown line starts like the written one
        out = [o[:1].upper() + o[1:] for o in out]
    return out


def _lower_first(text: str) -> str:
    w = text.split(" ", 1)
    if re.match(r"I(\W|$)", w[0]):
        return text
    return text[:1].lower() + text[1:]


def repair(occ: list[Sung], lines: list[str]) -> list[str]:
    """Fix the one pattern that is far more often a mishearing than real singing: a line sung
    twice right next to a neighbour that is skipped (Criminal: 'He is a hustler...' heard as
    'He is a loser...', which made line 2 look sung twice and line 1 skipped). The copy next to
    the gap is taken to be the skipped line. Returns notes for the report."""
    notes = []
    k = 0
    while k + 1 < len(occ):
        a, b = occ[k], occ[k + 1]
        if a.line == b.line:
            x = a.line
            before = occ[k - 1].line if k > 0 else -1
            after = occ[k + 2].line if k + 2 < len(occ) else len(lines)
            if before == x - 2 and not is_vocable_line(lines[x - 1]):
                a.line, a.phrases, a.note = x - 1, list(range(len(phrases(lines[x - 1])))), "misheard"
                notes.append(f"line {x}: heard as line {x + 1} sung twice; taken as line {x} then {x + 1}")
            elif after == x + 2 and not is_vocable_line(lines[x + 1]):
                b.line, b.phrases, b.note = x + 1, list(range(len(phrases(lines[x + 1])))), "misheard"
                notes.append(f"line {x + 2}: heard as line {x + 1} sung twice; taken as line {x + 1} then {x + 2}")
        k += 1
    # the same inside a line: its first phrase sung twice right after the previous line was
    # skipped, or its last phrase twice right before the next line is skipped
    k = 0
    while k < len(occ):
        o = occ[k]
        x, seq = o.line, o.phrases
        before = occ[k - 1].line if k > 0 else -1
        after = occ[k + 1].line if k + 1 < len(occ) else len(lines)
        if len(seq) >= 2 and seq[0] == seq[1] and before == x - 2 and not is_vocable_line(lines[x - 1]):
            o.phrases = seq[1:]
            occ.insert(k, Sung(x - 1, list(range(len(phrases(lines[x - 1])))), note="misheard"))
            notes.append(f"line {x}: heard as the start of line {x + 1} sung twice; taken as line {x} then {x + 1}")
            k += 1
        elif len(seq) >= 2 and seq[-1] == seq[-2] and after == x + 2 and not is_vocable_line(lines[x + 1]):
            o.phrases = seq[:-1]
            occ.insert(k + 1, Sung(x + 1, list(range(len(phrases(lines[x + 1])))), note="misheard"))
            notes.append(f"line {x + 2}: heard as the end of line {x + 1} sung twice; taken as line {x + 1} then {x + 2}")
            k += 1
        k += 1
    return notes


def weak_repeats(occ: list[Sung], lines: list[str], min_share: float = 0.5) -> list[str]:
    """Drop repeats that are barely heard: a second copy of a line needs at least half of its
    words heard, otherwise it is more likely noise matched to a short line."""
    seen, out, notes = set(), [], []
    for o in occ:
        nw = len(lines[o.line].split()) * len(o.phrases) / max(len(phrases(lines[o.line])), 1)
        if o.line in seen and not o.note and o.matched() < max(2, min_share * nw):
            notes.append(f"line {o.line + 1}: a possible extra repeat was barely heard "
                         f"({o.matched()} of {nw:.0f} words); not added")
            continue
        seen.add(o.line)
        out.append(o)
    occ[:] = out
    return notes


def time_span(o: Sung, words: list[dict]) -> tuple[float, float] | None:
    if not o.words:
        return None
    return words[o.words[0][1]]["s"], words[o.words[-1][1]]["e"]


def decide_unheard(occ: list[Sung], lines: list[str], words: list[dict], loud: np.ndarray,
                   hop: int = 100, per_word: float = 0.3, min_s: float = 1.5) -> list[dict]:
    """For every run of skipped lines: keep them (unheard) when the vocal stem has enough loud
    time that no heard word covers, in the gap where they would be sung; drop them otherwise.
    Vocable-only lines are always dropped. Inserts the kept lines into occ. Returns decisions."""
    covered = np.zeros(len(loud), bool)
    for w in words:
        covered[int(w["s"] * hop):int(w["e"] * hop) + 1] = True
    free = loud & ~covered
    total = len(loud) / hop
    decisions = []
    for pos, skipped in reversed(skipped_between(occ, len(lines))):
        prev = next((time_span(o, words) for o in reversed(occ[:pos]) if o.words), None)
        nxt = next((time_span(o, words) for o in occ[pos:] if o.words), None)
        t0 = prev[1] if prev else 0.0
        t1 = nxt[0] if nxt else total
        avail = float(free[int(t0 * hop):int(t1 * hop)].sum()) / hop
        real = [i for i in skipped if not is_vocable_line(lines[i])]
        need = max(min_s, per_word * sum(len(lines[i].split()) for i in real))
        keep = bool(real) and avail >= need
        for i in skipped:
            kept = keep and i in real
            why = ("vocables only, not heard" if i not in real else
                   f"not heard; {avail:.1f}s of untranscribed vocals in {t0:.1f}-{t1:.1f}s, "
                   f"{'enough' if kept else 'too little'} for it (needs {need:.1f}s)")
            decisions.append({"line": i, "text": lines[i], "kept": kept, "reason": why,
                              "where": [round(t0, 2), round(t1, 2)]})
        if keep:
            occ[pos:pos] = [Sung(i, list(range(len(phrases(lines[i])))), heard=False, note="kept unheard")
                            for i in real]
    decisions.sort(key=lambda d: d["line"])
    return decisions


def sung_lines(occ: list[Sung], lines: list[str]) -> list[str]:
    out = []
    for o in occ:
        out += display_lines(lines[o.line], o.phrases)
    return out


def changes(occ: list[Sung], lines: list[str]) -> list[str]:
    """Readable list of repeats and reorderings (drops are reported by decide_unheard)."""
    out, count, prev = [], {}, -1
    for o in occ:
        count[o.line] = count.get(o.line, 0) + 1
        if count[o.line] > 1:
            out.append(f"line {o.line + 1} sung again (time {count[o.line]}): {lines[o.line]}")
        elif o.line < prev:
            out.append(f"line {o.line + 1} sung after line {prev + 1}: {lines[o.line]}")
        if len(o.phrases) > len(set(o.phrases)):
            out.append(f"line {o.line + 1}: phrase repeated inside the line: "
                       + " / ".join(display_lines(lines[o.line], o.phrases)))
        prev = o.line
    return out


MIN_MATCH = 0.5   # share of the planned lines' words actually heard; below it the transcript is too
                  # poor (wrong language, heavy bleed) to decide anything


def build(lines: list[str], words: list[dict], loud: np.ndarray, hop: int = 100) -> dict:
    """Whole decision: official lines + raw Whisper words + vocal-stem loud mask -> sung lines.

    Returns {"applied", "lines" (what goes on screen), "sung" (official line number per shown
    line), "dropped", "kept_unheard", "changes", "notes", "match"}. When "applied" is False the
    official lines are returned unchanged and "notes" says why."""
    ws = clean_transcript(words)
    out = {"applied": False, "lines": list(lines), "sung": list(range(1, len(lines) + 1)), "dropped": [],
           "kept_unheard": [], "changes": [], "notes": [], "match": 0.0}
    if not ws:
        out["notes"].append("nothing heard; official lyrics used as they are")
        return out
    occ = plan(lines, [norm(w["w"]) for w in ws])
    notes = repair(occ, lines) + weak_repeats(occ, lines)
    heard_occ = [o for o in occ if not o.note]
    total = sum(len(lines[o.line].split()) * len(o.phrases) / len(phrases(lines[o.line])) for o in heard_occ)
    match = sum(o.matched() for o in heard_occ) / max(total, 1)
    out["match"] = round(match, 3)
    decisions = decide_unheard(occ, lines, ws, loud, hop)
    dropped = [d for d in decisions if not d["kept"]]
    if match < MIN_MATCH:
        out["notes"].append(f"only {match:.0%} of the lyrics' words were heard where they should be; "
                            "the transcript is too poor to decide the structure, official lyrics used as they are")
        return out
    sung_any = {o.line for o in occ}
    gone = [d for d in dropped if d["line"] not in sung_any]
    if len(gone) > MAX_DROP_SHARE * len(lines):
        out["notes"].append(f"the plan would leave out {len(gone)} of {len(lines)} lines, more than "
                            f"{MAX_DROP_SHARE:.0%}; not trusted, official lyrics used as they are")
        out["dropped"] = dropped
        return out
    shown, src = [], []
    for o in occ:
        d = display_lines(lines[o.line], o.phrases)
        shown += d
        src += [o.line + 1] * len(d)
    out.update(applied=True, lines=shown, sung=src, dropped=dropped,
               kept_unheard=[d for d in decisions if d["kept"]], changes=changes(occ, lines), notes=notes)
    return out
