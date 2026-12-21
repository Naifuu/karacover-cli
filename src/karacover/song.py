"""Identify the original song behind a (cover) upload.

Reads the yt-dlp metadata saved by the download stage (info.json) and works out the
original artist, the song title, the performer and the version type (cover, acoustic,
live, remix...). An LRCLIB search confirms the match and gives a canonical
artist/title plus an LRCLIB record id that the lyrics fetcher can use.

Result is saved as song.json in the job folder.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

from .util import Job, log

# version words, matched as whole words in the title and tags
VERSIONS = ["cover", "acoustic", "live", "remix", "unplugged", "piano", "instrumental", "karaoke",
            "a cappella", "acapella", "sped up", "slowed", "reverb", "demo", "orchestral", "session",
            "rework", "edit", "mashup", "medley", "duet", "version"]
# bracketed parts that are noise, not part of the song title
NOISE = VERSIONS + ["official", "video", "audio", "lyrics", "lyric", "music video", "mv", "hd", "4k",
                    "visualizer", "visualiser", "performance", "full", "with lyrics", "prod"]
DASH = re.compile(r"\s+[-–—~]\s+")
BRACKETS = re.compile(r"[(\[【「]([^)\]】」]*)[)\]】」]")
FEAT = re.compile(r"\s+(?:ft\.?|feat\.?|featuring)\s+.*$", re.I)
# search results that are re-recordings, not the original song
KNOCKOFF = re.compile(r"\b(?:karaoke|instrumental|in the style of|made famous by|originally performed by|"
                      r"tribute|backing track|cover)\b", re.I)
ORIGINAL = re.compile(r"(?im)^\s*(?:original(?:ly)?(?:\s+(?:song|by|artist|performed\s+by))*|song\s+by|"
                      r"artist)\s*[:\-–]?\s*(?:by\s+)?(.+?)\s*$")


def norm(text: str) -> str:
    """Lower-case, no brackets, no 'feat.', no punctuation: for fuzzy comparison only."""
    text = FEAT.sub("", BRACKETS.sub(" ", text or ""))
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def similar(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 4 and f" {short} " in f" {long_} ":  # whole-word containment
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text.lower()) is not None


def versions(info: dict) -> list[str]:
    text = " ".join([info.get("title") or ""] + list(info.get("tags") or []))
    found = [v for v in VERSIONS if _has_word(text, v)]
    return [v.replace("acapella", "a cappella") for v in found if v != "version"] or ["original"]


def _cover_hint(title: str) -> str | None:
    """'(Britney Spears cover)' -> 'Britney Spears'."""
    for inner in BRACKETS.findall(title):
        m = re.match(r"(.+?)\s+cover\b", inner.strip(), re.I)
        if m and not any(_has_word(m.group(1), v) for v in NOISE):
            return m.group(1).strip()
    return None


def _clean_title(title: str) -> str:
    def drop(m: re.Match) -> str:
        inner = m.group(1)
        return " " if not inner.strip() or any(_has_word(inner, w) for w in NOISE) else m.group(0)
    title = BRACKETS.sub(drop, title)
    # 'Artist - Song - Session Acoustique XYZ': drop dash parts that only describe the version
    parts = DASH.split(title)
    while len(parts) > 2 and any(_has_word(parts[-1], w) for w in NOISE):
        parts.pop()
    title = " - ".join(parts)
    title = re.sub(r"#\w+", " ", title)
    title = re.sub(r"\b(?:cover|acoustic|live|lyrics?)\b\s*$", " ", title, flags=re.I)
    return " ".join(FEAT.sub("", title).split()).strip(" -|")


def candidates(info: dict) -> list[tuple[str, str]]:
    """Possible (artist, title) pairs, most likely first. artist may be ''."""
    title = info.get("title") or ""
    performer = info.get("uploader") or info.get("channel") or ""
    hint = _cover_hint(title)
    if not hint:
        m = ORIGINAL.search(info.get("description") or "")
        hint = m.group(1) if m and len(m.group(1)) < 60 else None
    out: list[tuple[str, str]] = []
    if info.get("track"):
        out.append((info.get("artist") or info.get("creator") or hint or "", info["track"]))

    parts = [p.strip() for p in title.split("|") if p.strip()] or [title]
    main = next((p for p in parts if DASH.search(p)), parts[0])
    main = _clean_title(main)
    sides = [s.strip() for s in DASH.split(main, maxsplit=1)]
    by = re.match(r"(.+?)\s+by\s+(.+)", main, re.I)
    if len(sides) == 2:
        a, b = sides
        if performer and similar(a, performer) > 0.8:      # "Performer - Song"
            out.append((hint or "", b))
        elif performer and similar(b, performer) > 0.8:    # "Song - Performer"
            out.append((hint or "", a))
        else:                                              # "Artist - Song", sometimes "Song - Artist"
            out += [(a, b), (b, a)]
    elif by:
        out.append((by.group(2), by.group(1)))
    else:
        out.append((hint or "", main))
    seen, uniq = set(), []
    for artist, t in out:
        key = (norm(artist), norm(t))
        if key[1] and key not in seen:
            seen.add(key)
            uniq.append((artist.strip(), t.strip()))
    return uniq


def confirm(cands: list[tuple[str, str]], performer: str) -> dict | None:
    """Best LRCLIB record for the candidates, or None."""
    from .sources import lrclib_search
    try:
        results = []
        for artist, title in cands[:2]:
            results += lrclib_search(title, artist)
    except Exception as e:  # network / API changes: identification still works without it
        log(f"LRCLIB search failed: {e}")
        return None
    best, best_score = None, 0.0
    for r in results:
        if r.get("instrumental") or not (r.get("plainLyrics") or r.get("syncedLyrics")):
            continue
        r_title, r_artist = r.get("trackName") or "", r.get("artistName") or ""
        if performer and similar(r_artist, performer) > 0.8:
            continue  # that's the cover itself
        if KNOCKOFF.search(r_title) or KNOCKOFF.search(r_artist) or KNOCKOFF.search(r.get("albumName") or ""):
            continue  # karaoke / tribute re-recordings: right title, wrong song
        for artist, title in cands:
            t = similar(title, r_title)
            if t < 0.8:
                continue
            a = similar(artist, r_artist) if artist else 0.5
            if artist and a < 0.8:
                continue  # the title names the artist: a result by someone else is another song
            score = t * 0.6 + a * 0.4
            if score > best_score:
                best_score, best = score, {"artist": r_artist, "title": r_title,
                                           "album": r.get("albumName") or "",
                                           "duration": r.get("duration"),
                                           "lrclib_id": r.get("id")}
    return best if best_score >= 0.7 else None


def identify(job: Job, artist: str | None = None, title: str | None = None) -> dict:
    """Work out the original song; artist/title (from the command line) win over the metadata."""
    info_path = job.f("info.json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    prev = load(job).get("hint", {})  # keep an earlier --artist/--title when a stage is redone
    artist, title = artist or prev.get("artist") or None, title or prev.get("title") or None
    performer = info.get("uploader") or info.get("channel") or ""
    cands = [(artist or "", title)] if title else candidates(info)
    if artist and not title:
        cands = [(artist, t) for _, t in cands]
    song = {"artist": cands[0][0] if cands else "", "title": cands[0][1] if cands else "",
            "album": info.get("album") or "", "version": versions(info), "performer": performer,
            "raw_title": info.get("title") or "", "candidates": cands, "confirmed": False, "lrclib_id": None,
            "hint": {"artist": artist or "", "title": title or ""}}
    hit = confirm(cands, performer) if cands else None
    if hit:
        song.update(hit, confirmed=True)
    job.f("song.json").write_text(json.dumps(song, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"song: {song['artist'] or '?'} - {song['title'] or '?'} [{', '.join(song['version'])}]"
        f"{f' by {performer}' if performer else ''}; "
        f"LRCLIB: {'confirmed' if song['confirmed'] else 'not confirmed'}")
    return song


def load(job: Job) -> dict:
    p = job.f("song.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
