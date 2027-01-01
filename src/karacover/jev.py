"""Optional and experimental (--jev): Jev (https://typesafe.ai) says what is the song and what is talk or a jingle
(cut.py), and checks the text that the rules decided (context.py), through the Vercel AI Gateway.

Sent are the published lyrics, all six transcripts with their rough times, what the sound of the recording is like, in
words and numbers, and the public data of the video: title, channel, description, length, song and artist. No audio.
The key is
AI_GATEWAY_API_KEY, from the environment or from a .env file (in the folder karacover is run in, or in the
repository); it is never printed or stored.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEY = "AI_GATEWAY_API_KEY"
URL = "https://ai-gateway.vercel.sh/typesafe/v1/systemone"
MODEL = "typesafe-ai/jev-1.16.0"
ANSWERS = 5                          # every question is asked this often, each time with another order of the texts
LETTERS = 140_000                    # per request; the service takes 64,000 tokens
TIMEOUT, PATIENCE = 30, 120          # seconds: one call, all calls together
AT_ONCE = 5                          # calls side by side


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


def requests_of(state: dict, questions: dict[str, dict]) -> list[dict]:
    """The questions of one song over as few requests as fit; each request has the whole state."""
    def size(x):
        return len(json.dumps(x, ensure_ascii=False))
    parts, full = [{}], size(state)
    for name, q in questions.items():
        n = size(q) + 50
        if parts[-1] and full + n > LETTERS:
            parts.append({})
            full = size(state)
        parts[-1][name] = q
        full += n
    return [{"model": MODEL, "state": state, "questions": p} for p in parts]


def _probabilities(reply: dict, questions: dict[str, dict]) -> dict[str, dict[str, float]]:
    out = {}
    for name, q in questions.items():
        p = {k: float(v) for k, v in reply["answers"][name]["probabilities"].items()}
        if set(p) != set(q["criteria"]) or not all(0 <= x <= 1 for x in p.values()) or not .9 < sum(p.values()) < 1.1:
            raise ValueError("not an answer to this question")
        out[name] = p
    return out


def _ask(body: dict, key: str, until: float) -> dict[str, dict[str, float]]:
    import requests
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
                    return _probabilities(r.json(), body["questions"])
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise JevError("the answer could not be read") from None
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


def ask_all(state: dict, versions: list[dict[str, dict]], key: str, ask=None) -> list[dict[str, dict[str, float]]]:
    """versions: the same questions again and again, each time with another order of the choices. One dict of
    {question: {choice: probability}} per version."""
    ask = ask or _ask
    jobs = [(n, body) for n, questions in enumerate(versions) for body in requests_of(state, questions)]
    until = time.monotonic() + PATIENCE
    replies = [ask(body, key, until) for _, body in jobs[:1]]   # alone: a refused key is not tried five times
    with ThreadPoolExecutor(AT_ONCE) as pool:
        replies += pool.map(lambda job: ask(job[1], key, until), jobs[1:])
    out: list[dict] = [{} for _ in versions]
    for (n, _), got in zip(jobs, replies):
        out[n].update(got)
    return out


def decide(song, key: str, ask=_ask) -> tuple[list[dict], int]:
    """song: context.Song. (the changes that Jev's answers make, number of questions). Raises JevError; then the text
    of the rules stays."""
    asked = song.asked()
    made = [{k: song.question(i, what, n) for k, (i, what) in asked.items()} for n in range(ANSWERS)]
    replies = ask_all(song.state(), [{k: q for k, (q, _) in m.items()} for m in made], key, ask)
    answers = {k: [(m[k][1], got[k]) for m, got in zip(made, replies)] for k in asked}
    return [c for k, (i, what) in asked.items() if (c := song.change(i, what, answers[k]))], len(asked)
