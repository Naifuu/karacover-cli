"""Stage: sanity-check word timings against the vocal stem and auto-fix the common failures.

Known aligner failure modes (all seen on real songs):
  * held phrase-final note dragged across the following instrumental gap
  * word placed far away inside wordless vocalising (humming / oohs)
  * unsung words (echoes, skipped repeats) squeezed to ~0 s
  * the recording ends before the official lyrics do (short acoustic/live versions): the last lines
    get squeezed after the last vocals, or past the end of the audio. These are dropped.
Writes check_report.md with what was fixed and what still looks suspicious.
"""
from __future__ import annotations

import numpy as np

from . import align
from .util import Job, level_db, log

HOP = 100  # level frames per second


def loud_mask(db: np.ndarray) -> tuple[np.ndarray, float]:
    thr = float(np.clip(np.percentile(db, 95) - 22, -55, -40))
    return db > thr, thr


def _frac(loud, s, e):
    a, b = int(s * HOP), max(int(e * HOP), int(s * HOP) + 1)
    seg = loud[a:b]
    return float(seg.mean()) if len(seg) else 0.0


def _run_from(loud, t, max_len=6.0, gap=0.25):
    """End of the loud run starting at t (stops at the first silence >= gap)."""
    j, quiet, last = int(t * HOP), 0, int(t * HOP)
    stop = min(len(loud), j + int(max_len * HOP))
    while j < stop:
        if loud[j]:
            quiet, last = 0, j
        else:
            quiet += 1
            if quiet >= gap * HOP:
                break
        j += 1
    return (last + 1) / HOP


def last_voiced(loud: np.ndarray) -> float:
    """End (s) of the last voiced frame, or 0 when nothing is voiced."""
    idx = np.flatnonzero(loud)
    return (int(idx[-1]) + 1) / HOP if len(idx) else 0.0


def drop_trailing(lines: list[dict], loud: np.ndarray) -> tuple[list[dict], list[dict]]:
    """(kept, dropped): trailing lines that the aligner put after the last vocals, or squeezed onto
    almost no time over silence. Those are not sung in this recording."""
    end = last_voiced(loud)
    k = len(lines)
    while k > 0:
        ws = lines[k - 1]["words"]
        if not ws:
            k -= 1
            continue
        s, e = ws[0][1], ws[-1][2]
        after_vocals = s >= end - 0.25
        squeezed = (e - s) < 0.12 * len(ws) and _frac(loud, s, e) < 0.5
        if not (after_vocals or squeezed):
            break
        k -= 1
    return lines[:k], lines[k:]


def structure_summary(job: Job) -> list[str]:
    """One-line pointers to the structural changes verify made to the official lyrics."""
    import json
    p = job.f("verify_report.json")
    st = json.loads(p.read_text(encoding="utf-8")).get("structure") if p.exists() else None
    if not st:
        return ["- not decided (lyrics from --lyrics FILE, or no verify report)"]
    if not st.get("applied"):
        return [f"- official lyrics used as is: {'; '.join(st.get('notes', []))}"]
    out = [f"- dropped (not sung): line {d['line'] + 1}: {d['text']}" for d in st.get("dropped", [])]
    out += [f"- KEPT UNHEARD: line {d['line'] + 1}: {d['text']}" for d in st.get("kept_unheard", [])]
    out += [f"- {x}" for x in st.get("changes", []) + st.get("notes", [])]
    return out or ["- sung as written"]


def stage(job: Job, autofix: bool = True) -> None:
    lines = align.load(job)
    db = level_db(job.f("vocals.wav"))
    loud, thr = loud_mask(db)
    dropped: list[dict] = []
    if autofix:
        lines, dropped = drop_trailing(lines, loud)
    flat = [(li, wi) for li, l in enumerate(lines) for wi in range(len(l["words"]))]
    W = lambda k: lines[flat[k][0]]["words"][flat[k][1]]  # noqa: E731
    fixes, warns = [], []

    def where(k):
        li, wi = flat[k]
        return f"line {li + 1}, word {wi + 1} ('{W(k)[0]}')"

    # A) misplaced / stretched words: snap to the loud run right after the previous word
    for k in range(len(flat)):
        w, s, e = W(k)
        dur, fr = e - s, _frac(loud, s, e)
        # very short words have unreliable voicing ratios; leave those to rule B
        if not ((dur >= 0.3 and fr < 0.5) or (dur > 2.5 and fr < 0.8)):
            continue
        pe = W(k - 1)[2] if k else 0.0
        ns = W(k + 1)[1] if k + 1 < len(flat) else len(loud) / HOP
        cand = None
        for t in np.arange(pe - 0.05, pe + 0.4, 0.01):
            if 0 <= int(t * HOP) < len(loud) and loud[int(t * HOP)]:
                cand = max(float(t), pe)
                break
        if cand is not None and autofix:
            new_e = min(_run_from(loud, cand), ns if ns > cand + 0.1 else cand + 0.6)
            new_e = max(new_e, cand + 0.15)
            fixes.append(f"{where(k)}: {s:.2f}-{e:.2f} -> {cand:.2f}-{new_e:.2f} (moved onto vocals after previous word)")
            W(k)[1], W(k)[2] = round(cand, 3), round(new_e, 3)
        elif loud[int(s * HOP)] if int(s * HOP) < len(loud) else False:
            new_e = min(e, _run_from(loud, s))
            if autofix and new_e < e - 0.3:
                fixes.append(f"{where(k)}: end {e:.2f} -> {new_e:.2f} (clipped to end of vocals)")
                W(k)[2] = round(new_e, 3)
        else:
            warns.append(f"{where(k)} at {s:.2f}-{e:.2f}s sits over silence ({fr:.0%} voiced)")

    # B) squeezed words: spread evenly with the word before them in the same line
    for li, l in enumerate(lines):
        ws = l["words"]
        wi = 0
        while wi < len(ws):
            if ws[wi][2] - ws[wi][1] < 0.06:
                j = wi
                while j < len(ws) and ws[j][2] - ws[j][1] < 0.06:
                    j += 1
                # share time with the neighbouring word: the one before, or after for a line-initial word
                a = wi - 1 if wi > 0 else wi
                b = j - 1 if wi > 0 else min(j, len(ws) - 1)
                t0 = ws[a][1]
                t1 = max(ws[b][2], ws[a][2], t0 + 0.15 * (b - a + 1))
                n = b - a + 1
                if autofix and wi == 0 and j < len(ws):
                    # line-initial pickup words: place them right before the first properly timed word
                    nxt = ws[j][1]
                    step = min(0.22, max(0.08, (nxt - ws[0][1]) / max(j, 1)))
                    for m in range(j):
                        ws[m][1] = round(nxt - step * (j - m), 3)
                        ws[m][2] = round(nxt - step * (j - m - 1), 3)
                    fixes.append(f"line {li + 1}, words 1-{j}: placed just before word {j + 1} ({ws[0][1]:.2f}-{nxt:.2f})")
                elif autofix and n > 1:
                    for m in range(n):
                        ws[a + m][1] = round(t0 + (t1 - t0) * m / n, 3)
                        ws[a + m][2] = round(t0 + (t1 - t0) * (m + 1) / n, 3)
                    fixes.append(f"line {li + 1}, words {a + 1}-{b + 1}: spread evenly over {t0:.2f}-{t1:.2f}")
                elif n == 1:
                    warns.append(f"line {li + 1}, word {wi + 1} ('{ws[wi][0]}') has ~0 s duration (maybe not sung)")
                wi = j
            else:
                wi += 1

    # C) loud vocal regions with no words (hums, ad-libs, extra lines, or bleed)
    covered = np.zeros(len(loud), bool)
    for l in lines:
        for _, s, e in l["words"]:
            covered[int(s * HOP):int(e * HOP) + 1] = True
    gaps, run = [], 0
    for j in range(len(loud) + 1):
        if j < len(loud) and loud[j] and not covered[j]:
            run += 1
        else:
            if run >= 80:
                gaps.append(((j - run) / HOP, j / HOP))
            run = 0

    align.save(job, lines)
    rep = [f"# Timing check\n", f"vocal threshold: {thr:.1f} dB\n", "## Auto-fixes\n"]
    rep += [f"- {x}" for x in fixes] or ["- none"]
    rep += ["\n## Not sung (dropped)\n"]
    rep += [f"- {l['text']} ({l['words'][0][1]:.2f}-{l['words'][-1][2]:.2f}s)" if l["words"] else f"- {l['text']}"
            for l in dropped] or ["- none"]
    rep += ["\n## Sung structure (from the verify stage)\n"] + structure_summary(job)
    rep += ["\n## Still suspicious\n"] + ([f"- {x}" for x in warns] or ["- none"])
    rep += ["\n## Voiced regions without lyrics (hums, ad-libs, extra lines or bleed)\n"]
    rep += [f"- {a:.1f}-{b:.1f}s" for a, b in gaps] or ["- none"]
    job.f("check_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log(f"check: {len(fixes)} auto-fixes, {len(dropped)} trailing lines dropped (not sung), {len(warns)} warnings, {len(gaps)} unlabelled voiced regions "
        f"-> {job.f('check_report.md')}")
