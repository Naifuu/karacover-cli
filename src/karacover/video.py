"""What Jev is told about the video: from info.json (yt-dlp) and song.json. No links, no hashtags, no "follow us"."""
from __future__ import annotations

import json
import re

from .util import Job

KINDS = {
    "live": r"\blive\b|en vivo|en directo|concert|\btour\b|festival",
    "acoustic": r"acousti|unplugged|stripped",
    "session": r"session|live lounge|tiny desk|radio|\bfm\b",
    "on a TV show": r"late show|tonight show|kimmel|saturday night live|\bsnl\b|fallon|colbert|letterman",
    "cover": r"\bcover(s|ed|ing)?\b|tribute",
    "remix": r"remix|sped up|slowed|nightcore",
    "demo": r"\bdemo\b",
    "remastered": r"remaster"}
OFFICIAL = r"official (music )?(video|audio)|provided to youtube"
ADS = r"(?i)subscribe|follow |listen to|shop |instagram|twitter|facebook|tiktok|stream "


def kind(title: str, description: str, performer: str = "", artist: str = "") -> str:
    """The kind of version in words, e.g. "live, acoustic, session, sung by the original artist"."""
    text = f"{title}\n{description[:400]}".lower()
    out = [k for k, pattern in KINDS.items() if re.search(pattern, text)]
    a, b = performer.lower(), artist.lower()
    if a and b and a not in b and b not in a and "cover" not in out:
        out.append("cover")
    if "live" not in out and re.search(OFFICIAL, text):
        out.insert(0, "studio version")
    return ", ".join([*(out or ["studio version or unknown"]),
                      *(["sung by the original artist"] if artist and "cover" not in out else [])])


def shorten(description: str, most: int = 300) -> str:
    """The first paragraph, without links and advertising."""
    out = []
    for line in description.replace("\r", "").split("\n"):
        line = re.sub(r"https?://\S+|#\w+|©.*", "", line).strip()
        if line and not re.search(ADS, line):
            out.append(line)
        elif not line and out:
            break
    return " ".join(out)[:most] or "(nothing about the music)"


def describe(info: dict, song: dict) -> dict:
    artist, title = song.get("artist") or "", song.get("title") or ""
    seconds, about = int(info.get("duration") or 0), info.get("description") or ""
    out = {"title": info.get("title") or "(not known)",
           "channel": info.get("channel") or info.get("uploader") or "(not known)",
           "description": shorten(about), "length": f"{seconds // 60} minutes {seconds % 60} seconds"}
    if title:
        out["song"] = f'"{title}" by {artist}' if artist else f'"{title}"'
    return {**out, "kind": kind(out["title"], about, song.get("performer") or "", artist)}


def of(job: Job) -> dict:
    def read(name):
        try:
            return json.loads(job.f(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return describe(read("info.json"), read("song.json"))
