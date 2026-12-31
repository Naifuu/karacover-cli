"""Stage: identify the song and get its official lyrics.

  song.json            original artist/title, version type (cover, live...), performer
  lyrics.source.txt    raw text as fetched (LRCLIB) or the --lyrics file
  lyrics.official.txt  cleaned official lyrics: no [Chorus] tags, no (backing vocals), no timestamps

The verify stage turns lyrics.official.txt into lyrics.txt, the sung lyrics that align uses.
--lyrics FILE overrides everything: the file becomes lyrics.txt as is and verify is skipped.
One sung line per line; line breaks decide what is shown on screen together.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from . import song as song_mod
from . import sources
from .util import Job, KaraokeError, NeedsSong, log

LRC_TIME = re.compile(r"[\[<]\d{1,2}:\d{2}(?:[.:]\d{1,3})?[\]>]")
LRC_META = re.compile(r"^\s*\[[a-z#]+:.*\]\s*$", re.I)
SECTION = re.compile(r"\[[^\]]*\]")
BACKING = re.compile(r"\([^)]*\)")
CRUFT = re.compile(r"^\s*(?:\d+\s*contributors?.*|.*\bcontributors?\b.*\blyrics|you might also like|see .* live)\s*$",
                   re.I)
EMBED = re.compile(r"\d*\s*Embed\s*$")  # some lyrics sites append '123Embed' to the last line


def clean(text: str, brackets: bool = False) -> str:
    """Official lyrics -> plain sung lines. With `brackets`, (backing vocals) and empty lines are kept."""
    out = []
    for line in text.splitlines():
        if LRC_META.match(line) or CRUFT.match(line):
            continue
        line = SECTION.sub(" ", LRC_TIME.sub(" ", EMBED.sub("", line)))
        if brackets:
            out.append(" ".join(line.split()))
            continue
        line = BACKING.sub(" ", line)
        line = " ".join(t for t in line.split() if re.search(r"\w", t))  # drop stray '-', '…'
        if line:
            out.append(line)
    return "\n".join(out) + "\n"


def stage(job: Job, source: Path | None, artist: str | None = None, title: str | None = None) -> None:
    if source is None and is_manual(job):  # redoing a job that had --lyrics (or predates verify): keep it
        if not job.f("lyrics.source.txt").exists() and job.f("lyrics.txt").exists():
            shutil.copyfile(job.f("lyrics.txt"), job.f("lyrics.source.txt"))
        if job.f("lyrics.source.txt").exists():
            source = job.f("lyrics.source.txt")
    for name in ("lyrics.txt", "lyrics.official.txt"):
        job.f(name).unlink(missing_ok=True)
    song = song_mod.identify(job, artist, title)
    job.needs_song = song["guesses"] if song.get("needs_song") else None
    if job.needs_song is not None:
        job.save()
        raise NeedsSong(job.needs_song)
    # intro card: the clean original artist/title instead of the raw YouTube title
    job.artist, job.title = song["artist"] or job.artist, song["title"] or job.title
    if not job.subtitle:
        kind = " ".join(sorted((v for v in song["version"] if v != "original"), key=lambda v: v == "cover"))
        if kind or song["performer"]:
            job.subtitle = " ".join(filter(None, [kind, "by" if song["performer"] else "", song["performer"]]))
    job.save()
    if source is not None:
        if not source.exists():
            raise KaraokeError(f"lyrics file not found: {source}")
        if source.resolve() != job.f("lyrics.source.txt").resolve():
            shutil.copyfile(source, job.f("lyrics.source.txt"))
        shutil.copyfile(source, job.f("lyrics.txt"))
        song["lyrics_source"] = {"name": "manual", "url": str(source)}
        log("lyrics: using --lyrics file as is (verify will be skipped)")
    else:
        got = sources.fetch(song)
        if not got:
            raise KaraokeError(f"no lyrics found for '{song['artist']} - {song['title']}'. "
                               "Pass --artist/--title if the song was identified wrong, or --lyrics FILE")
        name, text, url = got
        job.f("lyrics.source.txt").write_text(text, encoding="utf-8")
        job.f("lyrics.official.txt").write_text(clean(text), encoding="utf-8")
        song["lyrics_source"] = {"name": name, "url": url}
    job.f("song.json").write_text(json.dumps(song, indent=2, ensure_ascii=False), encoding="utf-8")


def is_manual(job: Job) -> bool:
    src = song_mod.load(job).get("lyrics_source")
    if src:
        return src.get("name") == "manual"
    # jobs from before the verify stage: a lyrics.txt with no record of where it came from.
    # (A failed re-fetch must NOT count as manual, or a stale fetched text would skip verify.)
    return job.f("lyrics.txt").exists() and not job.f("lyrics.official.txt").exists()


def lines(job: Job, name: str = "lyrics.txt") -> list[str]:
    raw = job.f(name).read_text(encoding="utf-8").splitlines()
    out = [" ".join(l.split()) for l in raw if l.strip()]
    if not out:
        raise KaraokeError(f"{name} is empty")
    return out
