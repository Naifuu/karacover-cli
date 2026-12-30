"""Official lyrics fetcher: LRCLIB. Without a match, the user passes --lyrics FILE.

Each fetcher takes the song dict from song.json and returns (text, url) or None.
The text is raw (may contain LRC timestamps or [Chorus] tags); lyrics.clean() tidies it.
"""
from __future__ import annotations

from .song import similar
from .util import log

UA = {"User-Agent": "karacover/0.1 (https://github.com/Naifuu/karacover-cli)"}
TIMEOUT = 20


def _get(url: str, **kw):
    import requests
    r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


def _matches(song: dict, title: str, artist: str) -> float:
    """0..1; the title must match, the artist counts if we know it."""
    t = similar(song["title"], title)
    if t < 0.8:
        return 0.0
    return t * 0.6 + (similar(song["artist"], artist) if song["artist"] else 0.5) * 0.4


def lrclib_search(title: str, artist: str = "") -> list[dict]:
    """LRCLIB records matching a title (and artist, if known)."""
    params = {"track_name": title}
    if artist:
        params["artist_name"] = artist.split(",")[0]
    return _get("https://lrclib.net/api/search", params=params).json()


def lrclib_query(q: str) -> list[dict]:
    """LRCLIB free-text search over title, artist and album."""
    return _get("https://lrclib.net/api/search", params={"q": q}).json()


def lrclib(song: dict) -> tuple[str, str] | None:
    """https://lrclib.net/docs : free, no key, crowd-sourced (plain + LRC)."""
    if song.get("lrclib_id"):  # confirmed during identification
        url = f"https://lrclib.net/api/get/{song['lrclib_id']}"
        rec = _get(url).json()
        text = rec.get("plainLyrics") or rec.get("syncedLyrics")
        if text and not rec.get("instrumental"):
            return text, url
    hits = lrclib_search(song["title"], song["artist"])
    hits = [h for h in hits if not h.get("instrumental") and (h.get("plainLyrics") or h.get("syncedLyrics"))]
    if not hits:
        return None
    best = max(hits, key=lambda h: (_matches(song, h.get("trackName", ""), h.get("artistName", "")),
                                    -abs((h.get("duration") or 0) - (song.get("duration") or 0))))
    if _matches(song, best.get("trackName", ""), best.get("artistName", "")) < 0.7:
        return None
    return best.get("plainLyrics") or best["syncedLyrics"], f"https://lrclib.net/api/get/{best['id']}"


CHAIN = [("lrclib", lrclib)]


def fetch(song: dict) -> tuple[str, str, str] | None:
    """(source name, raw text, url) from the first source that has the song, or None."""
    if not song.get("title"):
        return None
    for name, fn in CHAIN:
        try:
            got = fn(song)
        except Exception as e:  # one broken source must not stop the chain
            log(f"lyrics: {name} failed: {e}")
            continue
        if got and got[0].strip():
            log(f"lyrics: found on {name} ({got[1]})")
            return name, got[0], got[1]
        log(f"lyrics: not on {name}")
    return None
