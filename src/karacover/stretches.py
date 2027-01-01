"""A recording as a row of stretches: who is heard (speaking, singing), music, a crowd, how loud, which beat, which words.

A new stretch begins where a voice, music or a crowd starts or stops, or where speech turns into singing. Nothing here
knows which stretch is the song; cut.py asks Jev. Times are seconds of the source video.

  divide()   the row of stretches, from the sound model (listen.py), the levels, the beats and the transcripts
  points()   the places where a cut can be, and where exactly it lies there
"""
from __future__ import annotations

import numpy as np

H = .05                              # seconds per step
SPEAKING, SINGING = 1, 2
SPEECH = ("Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking", "Conversation",
          "Narration, monologue", "Speech synthesizer", "Speech")
SONG = ("Male singing", "Female singing", "Child singing", "Singing", "Synthetic singing", "Rapping", "Choir", "Humming",
        "Vocal music", "Chant", "Yodeling")
CROWD = ("Applause", "Clapping", "Cheering", "Crowd", "Whoop", "Screaming", "Shout", "Whistling", "Laughter",
         "Hubbub, speech noise, speech babble")
# in nearly every recording, so they say nothing about a stretch
ANYWHERE = ("Background noise", "Mechanisms", "Surface contact", "Generic impact sounds", "Environmental noise", "Noise",
            "Sound effect", "Human voice", "Human sounds", "Breathing")
QUIET = -20                          # dB under the usual level of the recording: silence or faint sounds


# ---- small tools -----------------------------------------------------------------------------------
def _on(x, on: float, off: float) -> np.ndarray:
    """True from where x rises above `on` to where it falls to `off`."""
    out, now = np.zeros(len(x), bool), False
    for i, v in enumerate(x):
        now = v > (off if now else on)
        out[i] = now
    return out


def runs(x) -> list[tuple[int, int]]:
    """(start, end) of every run of equal values."""
    edges = [0, *(np.flatnonzero(np.diff(np.asarray(x).astype(int))) + 1).tolist(), len(x)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def tidy(x: np.ndarray, short: float, gap: float) -> np.ndarray:
    """Gaps shorter than `gap` seconds are filled, then runs shorter than `short` are dropped."""
    x = x.copy()
    for a, b in runs(x):
        if not x[a] and (b - a) * H < gap and a > 0 and b < len(x):
            x[a:b] = True
    for a, b in runs(x):
        if x[a] and (b - a) * H < short:
            x[a:b] = False
    return x


def _db(power):
    return 10 * np.log10(power)


def level(y: np.ndarray, sr: int) -> np.ndarray:
    n = int(sr * H)
    return _db((y[:len(y) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)


def tones(y: np.ndarray, sr: int, low: int, high: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In this band: level over 0.4 s, how far clear tones stand out of the noise (applause about 5 dB, a ringing chord
    15 and more), level right there. Levels are against the usual one of the recording."""
    import librosa
    from scipy.ndimage import uniform_filter1d
    power = np.abs(librosa.stft(y, n_fft=4096, hop_length=int(sr * H))) ** 2
    f = np.arange(len(power)) * sr / 4096
    power = power[(f > low) & (f < high)] + 1e-10
    wide = uniform_filter1d(power, 9, axis=1)
    middle, top = np.percentile(_db(wide), [50, 97], axis=0)
    here = _db(power.mean(0))
    return _db(wide.mean(0)) - np.median(here), top - middle, here - np.median(here)


def tempo(beat: np.ndarray, fps: int) -> dict | None:
    """beat: how likely a beat is, per frame. None if the stretch is too short or has hardly any beats."""
    if len(beat) < 2 * fps:
        return None
    top = np.array([beat[max(0, i - 4):i + 5].max() for i in range(len(beat))])
    at = [i for i in range(len(beat)) if beat[i] > .4 and beat[i] == top[i]]
    at = [x for n, x in enumerate(at) if n == 0 or x - at[n - 1] > 9]
    if len(at) < 4:
        return None
    gaps = np.diff(at) / fps
    usual = np.median(gaps)
    return {"bpm": round(60 / usual), "steady": round(float((abs(gaps - usual) < .12 * usual).mean()), 2)}


# ---- where something starts and stops --------------------------------------------------------------
def _music(L: dict, heard: dict, y: np.ndarray, sr: int, voice, people) -> np.ndarray:
    from scipy.ndimage import median_filter
    ri, rm = np.percentile(L["inst"], 60), np.percentile(L["mix"], 60)
    size = len(voice)

    def fit(x):
        return np.r_[x, np.full(size, x[-1])][:size]
    clear = fit(tones(y, sr, 150, 2500)[1])
    low, low_clear, low_now = map(fit, tones(y, sr, 60, 400))
    music = heard["music"]
    sound = np.maximum(L["inst"], np.where(voice, -120, L["mix"]))
    # under applause the level says nothing: there, music is where clear tones are
    tonal = _on(clear, 12.5, 10) | (heard["crowd"] < .2) | (music > .5)
    plays = tidy(_on(sound, ri - 17, ri - 26) & _on(median_filter(music, 9), .42, .25) & tonal, .4, 1.)
    # an intro often starts softly under the cheering. A crowd has next to nothing below 400 Hz, instruments do
    under = tidy(people & ~voice & _on(low, -19, -23) & _on(low_clear, 13, 9), .5, .5)
    plays = (plays | under) & ~tidy(L["mix"] < rm - 30, .3, 0)
    faint = L["mix"] < rm + QUIET

    def rise(x, j, width):
        near = range(max(1, j - 16), min(size - 4, j + 17))
        by = [x[k:k + width].mean() - x[max(0, k - width):k].mean() for k in near]
        return (near[int(np.argmax(by))], max(by)) if by else (j, 0)
    # the sound model smears its answer over time. Music starts after the last quiet moment, or at the strongest rise
    for j in np.flatnonzero(np.diff(plays.astype(int)) == 1) + 1:
        if under[j:j + 10].any():
            k, by = rise(low_now, j, 4)[0], 99
        else:
            quiet = np.flatnonzero(faint[max(1, j - 30):j])
            if len(quiet):
                plays[max(1, j - 30) + quiet[-1] + 1:j] = True
                continue
            k, by = rise(L["inst"], j, 2)
        if by > 8:
            plays[min(j, k):max(j, k)] = k < j
    return plays


def _voice_kind(voice, talk, sing) -> np.ndarray:
    """0 nobody, SPEAKING or SINGING, per step."""
    from scipy.ndimage import median_filter
    more = median_filter(talk - sing, int(2 / H) + 1, mode="nearest")
    kind = np.where(voice, np.where(more > 0, SPEAKING, SINGING), 0)
    for k in (SPEAKING, SINGING):                            # shorter than 1.5 s inside the other kind: a slip
        lasts, other = tidy(kind == k, 1.5, 0), 3 - k
        for i in np.flatnonzero((kind == k) & ~lasts):
            if (i and kind[i - 1] == other) or (kind[i:i + 31] == other).any():
                kind[i] = other
    return kind


def divide(waves: dict, sounds: dict, names: list[str], beat: np.ndarray, transcripts: dict, start: float = 0.0) -> dict:
    """waves: {"mix", "voice", "inst"}: samples at 16 kHz; sounds: the same through listen.hear(), names its rows;
    beat: how likely a beat is, 50 per second; transcripts: {name: [{"w", "s", "e"}]}. Word times count from the start
    of the audio, which is `start` in the source video."""
    from scipy.ndimage import median_filter

    from .beats import FPS
    from .listen import FRAME, SR
    L = {k: level(y, SR) for k, y in waves.items()}
    size = min(len(x) for x in L.values())
    L = {k: x[:size] for k, x in L.items()}
    fps = SR / FRAME
    frame = np.minimum((np.arange(size) + .5) * H * fps, sounds["mix"].shape[1] - 1).astype(int)
    row = {n: i for i, n in enumerate(names)}

    def heard(kinds, *where):
        return np.maximum.reduce([sounds[w][[row[k] for k in kinds if k in row]].max(0)[frame] for w in where])
    talk, sing = heard(SPEECH, "voice", "mix"), heard(SONG, "voice", "mix")
    told = {"crowd": heard(CROWD, "mix", "inst"), "music": heard(("Music",), "mix", "inst")}
    rv, rm, peak = np.percentile(L["voice"], 85), np.percentile(L["mix"], 60), np.percentile(L["mix"], 95)
    voice = tidy(_on(np.maximum(L["voice"], np.r_[L["voice"][1:], -120]), rv - 22, rv - 28)
                 & _on(median_filter(np.maximum(talk, sing), 7), .12, .06), .3, 1.2)
    people = tidy(_on(told["crowd"], .35, .2), .6, 1.)
    music = _music(L, told, waves["mix"], SR, voice, people)
    kind = _voice_kind(voice, talk, sing)
    sound = tidy(L["mix"] >= rm + QUIET, .3, .3) & (kind == 0) & ~music & ~people
    state = np.stack([kind, music, people, sound], 1).astype(int)

    edges = [0]
    for i in [*(np.flatnonzero((np.diff(state, axis=0) != 0).any(1)) + 1).tolist(), size]:
        if (i - edges[-1]) * H >= .25 or i == size:          # closer than that, two edges are one
            edges.append(i)
    if len(edges) > 2 and (edges[-1] - edges[-2]) * H < .25:
        del edges[-2]

    # recognisers write "thank you" into a guitar solo: words where the voice track is silent stand apart
    near = tidy(L["voice"] > rv - 30, 0, .3)
    words = {k: [(w["w"], (w["s"] + w["e"]) / 2, near[int(max(0, w["s"] - .3) / H):int((w["e"] + .3) / H) + 1].any())
                 for w in ws] for k, ws in transcripts.items()}
    out = []
    for a, b in zip(edges, edges[1:]):
        f0, f1 = int(a * H * fps), max(int(a * H * fps) + 1, int(b * H * fps))
        p = sounds["mix"][:, f0:f1].mean(1)
        loud = _db((10 ** (L["mix"][a:b] / 10)).mean())
        out.append({
            "start": round(a * H + start, 2), "end": round(b * H + start, 2),
            "voice": int(np.bincount(kind[a:b]).argmax()), "music": bool(music[a:b].mean() > .5),
            "crowd": bool(people[a:b].mean() > .5),
            "level": round(float(loud - rm), 1), "under_peak": round(float(loud - peak), 1),
            "talk": round(float(talk[a:b].mean()), 2), "sing": round(float(sing[a:b].mean()), 2),
            "sounds": {names[i]: round(float(p[i]), 2) for i in np.argsort(-p)[:6]
                       if p[i] > .12 and names[i] not in ANYWHERE},
            "tempo": tempo(beat[int(a * H * FPS):int(b * H * FPS)], FPS),
            **{key: {k: [w for w, t, voiced in ws if a * H <= t < b * H and voiced == want] for k, ws in words.items()}
               for key, want in (("words", True), ("words_without_voice", False))}})
    return {"start": start, "end": round(size * H + start, 2), "stretches": out,
            "loud": [round(float(x), 1) for x in L["mix"] - peak]}


# ---- where a cut can be ----------------------------------------------------------------------------
def silent(s: dict) -> bool:
    return not s["voice"] and not s["music"] and not s["crowd"] and s["level"] < QUIET


def has_beat(s: dict) -> bool:
    return bool(s["tempo"]) and s["tempo"]["steady"] >= .6


def points(r: dict, side: str) -> list[dict]:
    """side: "start" or "end". [{"t": the cut, "a", "b": the stretches before and after it}], one for every place where
    something starts or stops. A pause belongs to the song:
      start  0.4 s after the last sound before it, then near-silence goes as in prepare.auto_trim(); at most just before
             the next sound
      end    where the last sound has faded; 1 s into an applause, because it covers the fading
    A cut that would remove only silence, or less than 1 s, is none."""
    S, out, i = r["stretches"], [], 0

    def step(t):
        return int(round((t - r["start"]) / H))
    while i < len(S) - 1:
        a, b = i, i + 1
        while silent(S[b]) and b + 1 < len(S):
            b += 1
        if silent(S[b]):
            break
        stops, starts = S[a]["end"], S[b]["start"]
        if side == "start":
            if b == a + 1:
                t = starts - (.3 if S[a]["crowd"] else .1)
            else:
                t = min(stops + .4, starts - .1)
                loud = next((k for k in range(step(t), step(starts)) if r["loud"][k] > -30), step(starts))
                t = max(t, loud * H + r["start"] - .1)
        else:
            if b > a + 1:
                loud = max((k for k in range(step(stops), step(starts)) if r["loud"][k] > -45), default=step(stops))
                t = min(loud * H + r["start"] + .5, starts - .05)
            elif S[b]["crowd"] and not S[b]["music"]:
                t = min(starts + 1, S[b]["end"] - .1)
            else:
                t = starts - .1
            if S[a]["crowd"] and S[a]["music"] and not S[a]["voice"] and not has_beat(S[a]):
                t = min(t, S[a]["start"] + 3)                # a chord that only rings on under the applause
        i = b
        if silent(S[a]) or (t - S[0]["start"] if side == "start" else S[-1]["end"] - t) < 1:
            continue
        if side == "end" and max(s["level"] for s in S[b:]) < QUIET:
            continue
        out.append({"t": round(t, 2), "a": a, "b": b})
    return out
