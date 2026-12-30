"""Identify the original song behind a (cover) upload.

Reads the yt-dlp metadata saved by the download stage (info.json) and works out the
original artist, the song title, the performer and the version type (cover, acoustic,
live, remix...).

How it works, without one-off title patterns:
  1. clean the title (dates, years, emojis, hashtags, 'official'/'acoustic'/'live', venues)
  2. split it on separators (dash, pipe, colon, quotes, brackets, 'by', 'performing', 'sings',
     'cover') into pieces; each piece may be the song title or the artist
  3. add the yt-dlp metadata: track, artist, channel ('X - Topic'), description ('Original song by X')
  4. search LRCLIB with the likely titles and the whole cleaned title, and score every record:
     title similarity, artist similarity (to any other piece or metadata) and duration match
  5. the best song wins when it is confident and clearly ahead of the next one. Otherwise the
     result is 'needs_song' with the top guesses, so a caller can ask a human.

Result is saved as song.json in the job folder.
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher

from .util import Job, KaraokeError, log

# version words, matched as whole words in the title and tags
VERSIONS = ["cover", "acoustic", "live", "remix", "unplugged", "piano", "instrumental", "karaoke",
            "a cappella", "acapella", "sped up", "slowed", "reverb", "demo", "orchestral", "session",
            "rework", "edit", "mashup", "medley", "duet", "version"]
# bracketed parts that are noise, not part of the song title
NOISE = VERSIONS + ["official", "video", "audio", "lyrics", "lyric", "music video", "mv", "hd", "4k",
                    "visualizer", "visualiser", "performance", "full", "with lyrics", "prod", "remastered",
                    "remaster", "explicit", "clean", "audio only", "hq", "official music video"]
DASH = re.compile(r"\s+[-–—~]\s+")
BRACKETS = re.compile(r"[(\[【「{]([^)\]】」}]*)[)\]】」}]")
FEAT = re.compile(r"\s+(?:ft\.?|feat\.?|featuring)\s+.*$", re.I)
# search results that are re-recordings, not the original song
KNOCKOFF = re.compile(r"\b(?:karaoke|instrumental|in the style of|made famous by|originally performed by|"
                      r"tribute|backing track|cover)\b", re.I)
ORIGINAL = re.compile(r"(?im)^\s*(?:original(?:ly)?(?:\s+(?:song|by|artist|performed\s+by))*|song\s+by|"
                      r"artist)\s*[:\-–]?\s*(?:by\s+)?(.+?)\s*$")
# dates and years that are about the upload, not the song: 14.05.20, 2020-05-14, (2020)
DATE = re.compile(r"(?<![\w.])(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})(?![\w.])")
YEAR = re.compile(r"^\s*(?:19|20)\d{2}\s*$")
TRAILING_YEAR = re.compile(r"\s*[,|]?\s*\b(?:19|20)\d{2}\s*$")
# bracketed places and occasions: (Live at Wembley), [at The Tonight Show], (From "Eragon")
VENUE = re.compile(r"^\s*(?:(?:live|recorded|filmed)\s+)?(?:at|@|from|in|on)\s+\S|"
                   r"\b(?:festival|tour|show|concert|arena|stadium|theat(?:re|er)|hall|club|radio|tv|bbc)\b", re.I)
# song names in quotes: 'X', "X", ‘X’, “X”, «X», „X“ (an apostrophe inside a word does not open one)
QUOTED = re.compile(r"(?:^|(?<=[\s\-–—:(\[|]))(['\"‘“«„])\s*([^'\"‘’“”«»„]+?)\s*['\"’”»“](?=$|[\s,.!?:;)\]|\-–—])")
# separators between title pieces, and what the piece on each side probably is
SEPARATORS = re.compile(r"(\s+[-–—~:]\s+|\s*[|•/]{1,2}\s*|:\s+|\s+(?:by|performing|performs|perform|sings|singing|"
                        r"covers|covering|cover of)\s+)", re.I)
CHANNEL_NOISE = re.compile(r"\s*(?:-\s*topic|vevo|official(?:\s+channel)?|music|tv|records)\s*$", re.I)

CONFIDENT = 0.75   # lowest score that counts as identified
MARGIN = 0.08      # the best song must beat the next different song by this much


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


def dedupe_artists(name: str) -> str:
    """'Avril Lavigne, Avril Lavigne' -> 'Avril Lavigne'; 'X - Topic' -> 'X'. Keeps the first spelling."""
    name = re.sub(r"\s+-\s+topic\s*$", "", (name or "").strip(), flags=re.I)
    parts = [p.strip() for p in re.split(r"\s*(?:,|;|&|/|\bx\b|\band\b)\s*", name, flags=re.I) if p.strip()]
    if len(parts) < 2:
        return name
    seen, keep = set(), []
    for p in parts:
        if norm(p) not in seen:
            seen.add(norm(p))
            keep.append(p)
    return name if len(keep) == len(parts) else ", ".join(keep)


def main_artist(name: str) -> str:
    return re.split(r"\s*(?:,|;|&|/|\bfeat\.?|\bft\.?|\bfeaturing\b|\bx\b|\band\b|\swith\s)\s*",
                    dedupe_artists(name), flags=re.I)[0].strip()


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text.lower()) is not None


def versions(info: dict) -> list[str]:
    text = " ".join([info.get("title") or ""] + list(info.get("tags") or []))
    found = [v for v in VERSIONS if _has_word(text, v)]
    return [v.replace("acapella", "a cappella") for v in found if v != "version"] or ["original"]


def _no_emoji(text: str) -> str:
    return "".join(c for c in text if unicodedata.category(c) not in ("So", "Sk", "Cs", "Co")
                   and not 0xFE00 <= ord(c) <= 0xFE0F and ord(c) != 0x200D)


def _cover_hints(title: str) -> list[str]:
    """'(Britney Spears cover)' / 'Britney Spears cover' -> 'Britney Spears'."""
    out = []
    for inner in BRACKETS.findall(title) + [title]:
        for m in re.finditer(r"([^()\[\]|\-–—:]+?)\s+cover\b", inner, re.I):
            name = m.group(1).strip(" '\"")
            if name and len(name) < 50 and not any(_has_word(name, v) for v in NOISE) and inner is not title:
                out.append(name)
    return out


def clean(title: str) -> str:
    """The title without noise: emojis, hashtags, dates, noisy brackets, trailing version words."""
    def drop(m: re.Match) -> str:
        inner = m.group(1)
        noise = (not inner.strip() or any(_has_word(inner, w) for w in NOISE) or YEAR.match(inner)
                 or DATE.search(inner) or VENUE.search(inner) or re.match(r"\s*(?:ft|feat|featuring)\b", inner, re.I))
        return " " if noise else f" | {inner} | "  # a kept bracket is a piece of its own
    title = _no_emoji(title or "")
    title = re.sub(r"#\w+", " ", title)
    title = BRACKETS.sub(drop, title)
    title = TRAILING_YEAR.sub(" ", DATE.sub(" ", title))
    title = re.sub(r"\b(?:official\s+)?(?:music\s+)?(?:video|audio|lyrics?)\s*$", " ", title, flags=re.I)
    title = re.sub(r"\b(?:cover|acoustic|live|unplugged)(?:\s+(?:version|session))?\s*$", " ", title, flags=re.I)
    title = FEAT.sub("", title) if not re.search(r"\s(?:ft\.?|feat\.?|featuring)\s.*\s[-–—]\s", title, re.I) else title
    return " ".join(title.split()).strip(" -|:,")


def _piece(text: str) -> str:
    text = re.sub(r"^\s*(?:[-–—:|,]\s*)+|(?:\s*[-–—:|,])+\s*$", "", text)
    text = re.sub(r"^(?:by|performing|performs|perform|sings|singing|covers|covering|cover of)\s+|"
                  r"\s+(?:cover|acoustic|live|version)$", "", text.strip(), flags=re.I)
    return " ".join(text.strip(" '\"‘’“”«»„").split())


def pieces(title: str) -> list[dict]:
    """The cleaned title split into pieces, each with how likely it is to be the song title (0..1)."""
    text = clean(title)
    out: list[dict] = []
    # a quoted name is most likely the song; the text around it is split further
    q = QUOTED.search(text)
    rest = [text]
    if q:
        out.append({"text": q.group(2).strip(), "title": 1.0})
        rest = [text[:q.start()], text[q.end():]]
    for chunk in rest:
        parts = SEPARATORS.split(chunk)
        texts, seps = parts[0::2], parts[1::2]
        for i, t in enumerate(texts):
            p = _piece(t)
            if not p or any(_has_word(p, w) for w in ("official", "lyrics", "lyric video")) and len(p.split()) < 3:
                continue
            before = seps[i - 1].strip().lower() if i else ""
            after = seps[i].strip().lower() if i < len(seps) else ""
            if after == "by" or before in ("performing", "performs", "perform", "sings", "singing",
                                           "covers", "covering", "cover of"):
                score = 0.9
            elif before == "by" or after in ("performing", "performs", "perform", "sings", "singing"):
                score = 0.2
            elif q:
                score = 0.2           # text around a quoted song: the artist or the performer
            elif before and before[0] in "-–—~:" or before == ":":
                score = 0.7           # 'Artist - Song'
            elif after and after[0] in "-–—~:":
                score = 0.5           # sometimes 'Song - Artist'
            elif before and before[0] in "|•/":
                score = 0.3           # after a pipe: usually the channel or an extra
            else:
                score = 0.6
            out.append({"text": p, "title": score})
    seen, uniq = set(), []
    for p in out:
        if norm(p["text"]) and norm(p["text"]) not in seen:
            seen.add(norm(p["text"]))
            uniq.append(p)
    return uniq


def _channel_artist(info: dict) -> str:
    ch = info.get("channel") or info.get("uploader") or ""
    return CHANNEL_NOISE.sub("", ch).strip() if re.search(r"-\s*topic\s*$|vevo\s*$", ch, re.I) else ""


def sources_of(info: dict) -> tuple[list[dict], list[str]]:
    """(title pieces, artist names) from the title and the metadata."""
    title = info.get("title") or ""
    ps = pieces(title)
    artists: list[str] = []
    if info.get("track"):
        ps = [{"text": info["track"], "title": 1.0}] + [p for p in ps if norm(p["text"]) != norm(info["track"])]
    for a in (info.get("artist"), info.get("creator"), _channel_artist(info), *_cover_hints(title)):
        if a:
            artists.append(dedupe_artists(a))
    m = ORIGINAL.search(info.get("description") or "")
    if m and len(m.group(1)) < 60:
        artists.append(m.group(1).strip(" '\""))
    return ps, artists


def candidates(info: dict) -> list[tuple[str, str]]:
    """Parsed (artist, title) pairs, most likely first; artist may be ''. Without LRCLIB."""
    ps, artists = sources_of(info)
    performer = info.get("uploader") or info.get("channel") or ""
    out = []
    for p in sorted(ps, key=lambda p: -p["title"]):
        others = [o["text"] for o in sorted(ps, key=lambda o: o["title"]) if o is not p and o["title"] < 0.9]
        names = artists + [o for o in others if not (performer and similar(o, performer) > 0.8)]
        out.append((names[0] if names else "", p["text"]))
    seen, uniq = set(), []
    for a, t in out:
        if (norm(a), norm(t)) not in seen and norm(t) and norm(a) != norm(t):
            seen.add((norm(a), norm(t)))
            uniq.append((a, t))
    return uniq


def _duration_score(theirs: float | None, ours: float | None) -> float:
    """1 within ±15 % (covers are often a bit shorter or longer), down to 0 at ±45 %."""
    if not theirs or not ours:
        return 0.5
    off = abs(ours / theirs - 1)
    return 1.0 if off <= 0.15 else max(0.0, 1 - (off - 0.15) / 0.3)


def _title_sim(r_title: str, piece: str) -> float:
    """Like similar(), but a record title that only contains the piece ('X & Y - Other Song' for the
    piece 'X & Y') is no match: containment counts one way only."""
    r, p = norm(r_title), norm(piece)
    if len(r) > len(p) + 3:
        return SequenceMatcher(None, r, p).ratio() if r and p else 0.0
    return similar(r_title, piece)


def score(rec: dict, ps: list[dict], artists: list[str], full: str, duration: float | None) -> tuple[float, float]:
    """(0..1 overall, 0..1 artist): how well one LRCLIB record fits the title pieces, artist names
    and duration."""
    r_title, r_artist = rec.get("trackName") or "", main_artist(rec.get("artistName") or "")
    best_t, used = 0.0, None
    for p in ps:
        t = _title_sim(r_title, p["text"]) * (0.85 + 0.15 * p["title"])  # a likely-title piece counts more
        if t > best_t:
            best_t, used = t, p
    if len(norm(r_title)) >= 3 and f" {norm(r_title)} " in f" {norm(full)} ":
        best_t = max(best_t, 0.85)
    names = artists + [p["text"] for p in ps if p is not used]
    a = max([similar(r_artist, n) for n in names] + [0.0])
    if len(norm(r_artist)) >= 3 and f" {norm(r_artist)} " in f" {norm(full)} ":
        a = 1.0
    a = a if a >= 0.6 else 0.0  # a vague likeness to some other word is no evidence
    return round(0.55 * best_t + 0.3 * a + 0.15 * _duration_score(rec.get("duration"), duration), 3), a


def same_song(x: dict, y: dict) -> bool:
    """Two LRCLIB records of one song: same title and artist, swapped tags ('Coldplay' by 'Yellow'),
    or the same title by two artists that both appear in the upload (a duet)."""
    xa, ya = main_artist(x["artist"]), main_artist(y["artist"])
    if similar(x["title"], y["title"]) >= 0.9 and (similar(xa, ya) >= 0.8 or min(x["_a"], y["_a"]) >= 0.8):
        return True
    return similar(x["title"], ya) >= 0.9 and similar(xa, y["title"]) >= 0.9


def _search(ps: list[dict], artists: list[str], full: str) -> list[dict]:
    from .sources import lrclib_query, lrclib_search
    queries = [("t", p["text"], "") for p in sorted(ps, key=lambda p: -p["title"])[:3]]
    if artists and ps:
        queries.insert(0, ("t", max(ps, key=lambda p: p["title"])["text"], artists[0]))
    if full:
        queries.append(("q", full, ""))
    results, errors = [], 0
    for kind, text, artist in queries:
        try:
            results += lrclib_search(text, artist) if kind == "t" else lrclib_query(text)
        except Exception as e:  # network / API changes
            errors += 1
            log(f"LRCLIB search failed: {e}")
    if errors and errors == len(queries):
        raise KaraokeError("LRCLIB is unreachable: cannot identify the song now, try again later")
    return results


def rank(results: list[dict], ps: list[dict], artists: list[str], full: str,
         duration: float | None) -> list[dict]:
    """Distinct songs, best first: [{'artist', 'title', 'score', 'album', 'duration', 'lrclib_id'}]."""
    recs = []
    for r in results:
        if r.get("instrumental") or not (r.get("plainLyrics") or r.get("syncedLyrics")):
            continue
        r_title, r_artist = r.get("trackName") or "", dedupe_artists(r.get("artistName") or "")
        if KNOCKOFF.search(r_title) or KNOCKOFF.search(r_artist) or KNOCKOFF.search(r.get("albumName") or ""):
            continue  # karaoke / tribute re-recordings: right title, wrong song
        s, a = score(r, ps, artists, full, duration)
        off = abs((r.get("duration") or 0) - (duration or 0))
        recs.append({"artist": r_artist, "title": r_title, "score": s, "album": r.get("albumName") or "",
                     "duration": r.get("duration"), "lrclib_id": r.get("id"), "_a": a,
                     "_key": (s, bool(r.get("syncedLyrics")), norm(r_title) == " ".join(r_title.lower().split()),
                              -off)})
    out: list[dict] = []
    for r in sorted(recs, key=lambda x: x["_key"], reverse=True):  # the best record of each song
        if not any(same_song(r, o) for o in out):
            out.append(r)
    for x in out:
        x.pop("_key"), x.pop("_a")
    return out


def decide(ranked: list[dict]) -> tuple[dict | None, float]:
    """(the confident winner or None, its confidence)."""
    if not ranked:
        return None, 0.0
    best = ranked[0]
    second = ranked[1]["score"] if len(ranked) > 1 else 0.0
    ok = best["score"] >= CONFIDENT and best["score"] - second >= MARGIN
    return (best if ok else None), best["score"]


def identify(job: Job, artist: str | None = None, title: str | None = None) -> dict:
    """Work out the original song; artist/title (from the command line) win over the metadata."""
    info_path = job.f("info.json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    prev = load(job).get("hint", {})  # keep an earlier --artist/--title when a stage is redone
    artist, title = artist or prev.get("artist") or None, title or prev.get("title") or None
    artist = dedupe_artists(artist) if artist else None
    performer = info.get("uploader") or info.get("channel") or ""
    duration = info.get("duration")
    if title:
        ps, artists, full = [{"text": title, "title": 1.0}], [artist] if artist else [], ""
    else:
        ps, artists = sources_of(info)
        if artist:
            artists = [artist]
        full = clean(info.get("title") or "")
    cands = [(artist or "", title)] if title else candidates(info)
    if artist and not title:
        cands = [(artist, t) for _, t in cands]
    song = {"artist": cands[0][0] if cands else "", "title": cands[0][1] if cands else "",
            "album": info.get("album") or "", "version": versions(info), "performer": performer,
            "raw_title": info.get("title") or "", "candidates": cands, "confirmed": False, "lrclib_id": None,
            "confidence": 0.0, "needs_song": False, "guesses": [],
            "hint": {"artist": artist or "", "title": title or ""}}
    ranked = rank(_search(ps, artists, full), ps, artists, full, duration) if ps else []
    if artist:  # the user named the artist: a song by someone else is not it
        ranked = [r for r in ranked if similar(main_artist(r["artist"]), artist) >= 0.8]
    if title:   # the user named the song: take the best record of it, no question asked
        ranked = [r for r in ranked if similar(r["title"], title) >= 0.8]
        hit, conf = (ranked[0] if ranked else None), (ranked[0]["score"] if ranked else 0.0)
    else:
        hit, conf = decide(ranked)
    song["confidence"] = conf
    song["guesses"] = [{"artist": r["artist"], "title": r["title"], "score": r["score"]} for r in ranked[:3]]
    if hit:
        song.update({k: hit[k] for k in ("artist", "title", "album", "duration", "lrclib_id")}, confirmed=True)
        if artist and similar(main_artist(hit["artist"]), artist) >= 0.8:
            song["artist"] = artist  # the user's spelling
    elif not title:
        song["needs_song"] = True
        if len(song["guesses"]) < 3:  # fill up with what the title says
            have = {(norm(g["artist"]), norm(g["title"])) for g in song["guesses"]}
            for a, t in cands:
                if a and (norm(a), norm(t)) not in have and len(song["guesses"]) < 3:
                    song["guesses"].append({"artist": a, "title": t, "score": 0.0})
                    have.add((norm(a), norm(t)))
    job.f("song.json").write_text(json.dumps(song, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"song: {song['artist'] or '?'} - {song['title'] or '?'} [{', '.join(song['version'])}]"
        f"{f' by {performer}' if performer else ''}; confidence {conf:.2f}; "
        f"LRCLIB: {'confirmed' if song['confirmed'] else 'not confirmed'}"
        + ("; NEEDS SONG: " + "; ".join(f"{g['artist']} - {g['title']} ({g['score']:.2f})" for g in song["guesses"])
           if song["needs_song"] else ""))
    return song


def load(job: Job) -> dict:
    p = job.f("song.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
