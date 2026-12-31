"""Optional and experimental (--jev): Jev (https://typesafe.ai) decides the doubtful words, through the Vercel
AI Gateway.

Only text is sent: the doubtful words, the lyric lines around them and the facts of facts.py. No audio, no
title, no artist. The key is AI_GATEWAY_API_KEY, from the environment or from a .env file (in the folder
karacover is run in, or in the repository); it is never printed or stored.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .facts import alike

KEY = "AI_GATEWAY_API_KEY"
URL = "https://ai-gateway.vercel.sh/typesafe/v1/systemone"
MODEL = "typesafe-ai/jev-1.16.0"
ANSWERS = 5                          # every question is asked this often, the mean counts
PER_REQUEST = 60
LEAVE_OUT, ADD = .3, .7              # the published text changes only when the answer is clear
TIMEOUT, PATIENCE = 30, 120          # seconds: one call, all calls together
NUMBER = ["none", "one", "two", "three", "four", "five", "six"]

SUNG = [{"facts": "Word in the published text. None of six recognisers wrote it, five wrote a similar-sounding word "
                  "instead. Sound fit very good. Enough time, with voice.", "sung": "yes: it was misheard"},
        {"facts": "Short word in the published text. None of six wrote it or anything instead. Sound fit good. "
                  "Very short place, with voice.", "sung": "probably yes: recognisers often drop short words"}]
NOT_SUNG = [{"facts": "Word in the published text. None of six wrote it or anything instead. Sound fit weak. "
                      "The place is squeezed, too short.", "sung": "no: the singer skips it"},
            {"facts": "Word not in the published text, but in a similar line. None of six wrote it. "
                      "There is no room for it.", "sung": "no: only the similar line has it"}]
STATE = {
    "task": "Find out which words a singer sings in one song recording.",
    "recognisers": "Six speech recognisers listened to the recording. They often drop short unstressed words and "
                   "often write a similar-sounding wrong word. They seldom invent words.",
    "published_text": "The published lyrics are right for most words, but the singer can skip or add a word."}


class JevError(RuntimeError):
    """Jev gave no usable answer. The text is safe to print."""


def api_key() -> str | None:
    if os.environ.get(KEY, "").strip():
        return os.environ[KEY].strip()
    for folder in (Path.cwd(), Path(__file__).resolve().parents[2]):
        try:
            text = (folder / ".env").read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        for line in text.splitlines():
            m = re.match(rf"\s*(?:export\s+)?{KEY}\s*=\s*(.*?)\s*$", line)
            if m:
                quoted = re.match(r"([\"'])(.*?)\1", m[1])
                value = quoted[2] if quoted else re.sub(r"(^|\s+)#.*$", "", m[1])
                if value.strip():
                    return value.strip()
    return None


def question(x: dict) -> dict:
    n = NUMBER[x["op"]]
    f = {"in_published_text": "yes" if x["kind"] == "text" else
         "no, but a similar line of this song has this word here" if x["similar"] else "no",
         "recognisers_that_wrote_it": f"{NUMBER[x['same']]} of {n}"}
    if x["at"] and x["at"] != "sung voice":
        f["sound_at_the_time_they_give"] = x["at"]
    if x["doubt"]:
        f["recognisers_that_wrote_it"] += f"; {NUMBER[x['doubt']]} of them was almost sure that it is wrong"
    if x["twice"]:
        f["possible_double_writing"] = ("the recognisers that wrote it wrote the neighbouring words of the text twice; "
                                        "this is a common recogniser mistake")
    if x["held"]:
        f["held_note"] = (f"the word before it, \"{x['held'].strip(' ,.!?')}\", is held as a long note here; "
                          "recognisers often write oh for such a note")
    if x["alt"]:
        key = "written_instead_at_this_place" if x["kind"] == "text" else "other_extra_word_written_at_this_place"
        counts = sorted(((a, x["alt"].count(a)) for a in set(x["alt"])), key=lambda t: (-t[1], t[0]))
        f[key] = [f"{a} ({NUMBER[c]} of {n}{', sounds similar to the word' if alike(a, x['word']) else ''})"
                  for a, c in counts]
    if x["silent"]:
        f["recognisers_that_wrote_nothing_here"] = f"{NUMBER[x['silent']]} of {n}"
    if x["fit"]:
        f["sound_fit"] = x["fit"]
    if x["gain"] and "equal" not in x["gain"]:
        f["letter_models_read_the_sound"] = x["gain"]
    if x["place"]:
        f["time_for_the_word"] = x["place"]
    return {"type": "noul",
            "instructions": {"question": "Is `word` sung at the place [?] in `line`?", "word": x["word"].strip(" ,.!?"),
                             "line": x["line"], "facts": f},
            "criteria": {"true": {"what": "The singer sings this word here, also if it is short or was misheard.",
                                  "examples": SUNG},
                         "false": {"what": "The singer does not sing this word here.", "examples": NOT_SUNG}}}


def _ask(questions: list[dict], key: str, until: float) -> list[float]:
    import requests
    body = {"model": MODEL, "state": STATE, "questions": {f"q{i}": q for i, q in enumerate(questions)}}
    wait, last = 1.0, "no time left"
    while time.monotonic() < until:
        after = 0.0
        try:
            r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"},
                              timeout=min(TIMEOUT, max(1.0, until - time.monotonic())))
        except ValueError:                                   # e.g. a key that cannot be a header
            raise JevError("the request could not be made; check the key") from None
        except requests.Timeout:
            last = "timeout"
        except requests.RequestException as e:
            last = f"network error ({type(e).__name__})"     # the exception's own text could hold request details
        else:
            if r.status_code == 200:
                try:
                    p = [float(r.json()["answers"][f"q{i}"]["noul"]) for i in range(len(questions))]
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise JevError("the answer could not be read") from None
                if not all(0 <= x <= 1 for x in p):
                    raise JevError("the answer could not be read")
                return p
            last = {401: "the key was refused", 402: "no credit left", 403: "access refused",
                    429: "rate limit"}.get(r.status_code, f"HTTP {r.status_code}")
            if r.status_code < 500 and r.status_code not in (408, 429):
                raise JevError(last)
            try:
                after = float(r.headers.get("retry-after") or 0)
            except ValueError:
                pass
        pause = max(wait, after)
        if time.monotonic() + pause >= until:
            break
        time.sleep(pause)
        wait = min(30.0, wait * 2)
    raise JevError(last)


def decide(its: list[dict], key: str) -> tuple[set[str], set[str]]:
    """(published words to leave out, extra words to add). Raises JevError; then rules decide the whole song."""
    until, total = time.monotonic() + PATIENCE, dict.fromkeys((x["id"] for x in its), 0.0)
    for a in range(0, len(its), PER_REQUEST):
        part = its[a:a + PER_REQUEST]
        questions = [question(x) for x in part]
        for _ in range(ANSWERS):
            for x, p in zip(part, _ask(questions, key, until)):
                total[x["id"]] += p
    mean = {k: v / ANSWERS for k, v in total.items()}
    return ({x["id"] for x in its if x["kind"] == "text" and mean[x["id"]] < LEAVE_OUT},
            {x["id"] for x in its if x["kind"] == "extra" and mean[x["id"]] > ADD})
