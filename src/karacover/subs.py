"""Stage: build the animated .ass karaoke subtitles.

Layout: centred scrolling list (next2 / next / current / previous), \\kf word fill,
bouncing ball landing on every word onset, count-in bounces after pauses,
title / instrumental cards with a progress bar across long gaps.
Rendered by libass (ffmpeg `ass` filter) at 1920x1080.
"""
from __future__ import annotations

import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import ImageFont

from . import align, tempo
from .util import Job, KaraokeError, log

# ---- look -------------------------------------------------------------------
FS = 84
X = 960
SLOTS = {                      # y, scale %, colour (BGR), alpha
    "next2": (760, 62, "&HFFFFFF&", "&HB0&"),
    "next":  (655, 76, "&HE6E6E6&", "&H50&"),
    "cur":   (530, 100, "&HFFFFFF&", "&H00&"),
    "prev":  (375, 70, "&H3FD2FF&", "&H80&"),
    "gone":  (300, 60, "&H3FD2FF&", "&HFF&"),
    "below": (840, 55, "&HFFFFFF&", "&HFF&"),
}
SUNG = "&H3FD2FF&"            # #FFD23F
MAXW = 1640
MOVE = 0.32
EARLY = 0.06                  # wipe leads the voice
GAP_RUN = 2.5                 # pause that breaks the ball run and triggers a count-in
GAP_CARD = 5.0                # pause that shows a title / instrumental card
FPS_BALL = 25
BALL_Y = SLOTS["cur"][0] - 62
HOP_MAX = 0.55
BALL = "m 0 13 b 0 6 6 0 13 0 b 20 0 26 6 26 13 b 26 20 20 26 13 26 b 6 26 0 20 0 13"
BAR_W, BAR_H = 560, 8

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def find_font(user: str | None) -> Path:
    for c in ([user] if user else []) + FONT_CANDIDATES:
        if c and Path(c).exists():
            return Path(c)
    raise KaraokeError("no usable bold font found; pass --font path/to/font.ttf")


class Metrics:
    """libass scales fonts so that winAscent+winDescent == Fontsize; PIL must match."""

    def __init__(self, path: Path, fs: int):
        b = path.read_bytes()
        nt = struct.unpack(">H", b[4:6])[0]
        tab = {b[12 + 16 * i:16 + 16 * i]: struct.unpack(">I", b[20 + 16 * i:24 + 16 * i])[0] for i in range(nt)}
        upem = struct.unpack(">H", b[tab[b"head"] + 18:tab[b"head"] + 20])[0]
        asc, desc = struct.unpack(">HH", b[tab[b"OS/2"] + 74:tab[b"OS/2"] + 78])
        self.font = ImageFont.truetype(str(path), fs * upem / (asc + desc))
        self.family, style = ImageFont.truetype(str(path), 10).getname()
        self.bold = -1 if "bold" in (style or "").lower() else 0

    def width(self, s: str) -> float:
        return self.font.getlength(s)


def ts(t: float) -> str:
    cs = int(round(max(t, 0) * 100))
    h, r = divmod(cs, 360000)
    m, r = divmod(r, 6000)
    s, cs = divmod(r, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ms(t: float) -> int:
    return int(round(t * 1000))


def build(lines_in: list[dict], beat: float, title: tuple[str, str, str], metrics: Metrics) -> str:
    # ---- prepare lines ----------------------------------------------------
    L = []
    for ln in lines_in:
        toks = [w[0] for w in ln["words"]]
        wl = [(w[0], w[1] - EARLY, w[2] - EARLY) for w in ln["words"]]
        full = " ".join(toks)
        W = metrics.width(full)
        sc = min(1.0, MAXW / W) if W else 1.0
        left = X - W * sc / 2
        cx, pre = [], ""
        for tok in toks:
            cx.append(left + (metrics.width(pre) + metrics.width(tok) / 2) * sc)
            pre += tok + " "
        L.append(dict(text=full, ws=wl, s=wl[0][1], e=wl[-1][2], sc=sc, left=left, cx=cx))
    N = len(L)
    for k, l in enumerate(L):
        pe = L[k - 1]["e"] if k else -99
        if l["s"] - pe >= GAP_RUN:
            l["A"], l["countin"] = l["s"] - (3 * beat + 0.6), True
        else:
            l["A"], l["countin"] = max(pe, l["s"] - 0.8), False
    for k, l in enumerate(L):
        if k + 1 < N and not L[k + 1]["countin"]:
            l["X"], l["tight"] = L[k + 1]["A"], True
        else:
            l["X"], l["tight"] = l["e"] + 0.6, False

    EV: list[tuple[float, int, str]] = []

    def add(layer, t0, t1, text):
        if t1 - t0 >= 0.01:
            EV.append((t0, layer, f"Dialogue: {layer},{ts(t0)},{ts(t1)},K,,0,0,0,,{text}"))

    def stage_ev(l, t0, t1, frm, to, fade_in=0.0, fade_out=0.0):
        y0, s0, c0, a0 = SLOTS[frm]
        y1, s1, c1, a1 = SLOTS[to]
        z0, z1 = round(s0 * l["sc"]), round(s1 * l["sc"])
        d = ms(min(MOVE, max(t1 - t0, 0.01)))
        tag = (f"\\an5\\move({X},{y0},{X},{y1},0,{d})\\fscx{z0}\\fscy{z0}\\1c{c0}\\alpha{a0}"
               f"\\t(0,{d},0.7,\\fscx{z1}\\fscy{z1}\\1c{c1}\\alpha{a1})")
        if fade_in or fade_out:
            tag += f"\\fad({ms(fade_in)},{ms(fade_out)})"
        add(1, t0, t1, "{" + tag + "}" + l["text"])

    T_SHOW = 0.4
    for k, l in enumerate(L):
        t_next2 = L[k - 2]["A"] if k >= 2 else None
        t_next = L[k - 1]["A"] if k >= 1 else T_SHOW
        if k >= 2 and L[k - 1]["countin"]:
            t_next2 = None
        if k == 1:
            t_next2 = T_SHOW
        if t_next2 is not None and t_next2 < t_next:
            stage_ev(l, t_next2, t_next, "below", "next2", fade_in=0.3)
            stage_ev(l, t_next, l["A"], "next2", "next")
        else:
            stage_ev(l, t_next, l["A"], "below", "next", fade_in=0.3)

        parts, t = [], l["A"]
        for (w, s, e) in l["ws"]:
            if s - t > 0.005:
                parts.append(f"{{\\k{max(round((s - t) * 100), 1)}}}")
            parts.append(f"{{\\kf{max(round((e - s) * 100), 1)}}}{w} ")
            t = max(e, s)
        y0, s0, _, a0 = SLOTS["next"]
        z0, z1, d = round(s0 * l["sc"]), round(100 * l["sc"]), ms(MOVE)
        head = (f"{{\\an5\\move({X},{y0},{X},{SLOTS['cur'][0]},0,{d})\\fscx{z0}\\fscy{z0}\\alpha{a0}"
                f"\\t(0,{d},0.7,\\fscx{z1}\\fscy{z1}\\alpha&H00&)\\1c{SUNG}\\2c&HFFFFFF&}}")
        add(2, l["A"], l["X"], head + "".join(parts).rstrip())

        if l["tight"]:
            end = L[k + 1]["X"] if k + 1 < N else l["X"] + 1.0
            if k + 2 < N and L[k + 2]["A"] < end:
                end = L[k + 2]["A"]
            stage_ev(l, l["X"], end + MOVE, "cur", "prev", fade_out=MOVE)
        else:
            stage_ev(l, l["X"], l["X"] + 0.7, "cur", "gone")

    # ---- cards ------------------------------------------------------------
    def card(t0, t1, ttl=None):
        if t1 - t0 < 1.2:
            return
        y = SLOTS["cur"][0]
        if ttl:
            a, b, c = ttl
            if a:
                add(3, t0, t1, f"{{\\an5\\pos({X},{y - 150})\\fs40\\alpha&H30&\\fad(400,300)}}{a}")
            add(3, t0, t1, f"{{\\an5\\pos({X},{y - 90})\\fs64\\1c{SUNG}\\fad(400,300)}}{b}")
            if c:
                add(3, t0, t1, f"{{\\an5\\pos({X},{y - 30})\\fs34\\i1\\alpha&H50&\\fad(400,300)}}{c}")
            yb = y + 15
        else:
            add(3, t0, t1, f"{{\\an5\\pos({X},{y - 40})\\fs48\\alpha&H40&\\fad(400,300)}}♪   instrumental   ♪")
            yb = y + 5
        x0 = X - BAR_W // 2
        shape = f"m 0 0 l {BAR_W} 0 l {BAR_W} {BAR_H} l 0 {BAR_H}"
        add(3, t0, t1, f"{{\\an7\\pos({x0},{yb})\\p1\\bord0\\shad0\\1c&HFFFFFF&\\alpha&HC8&\\fad(400,300)}}{shape}")
        add(4, t0, t1, f"{{\\an7\\pos({x0},{yb})\\p1\\bord0\\shad0\\1c{SUNG}\\fad(400,300)"
                       f"\\clip({x0},{yb},{x0},{yb + BAR_H})\\t(\\clip({x0},{yb},{x0 + BAR_W},{yb + BAR_H}))}}{shape}")

    for k, l in enumerate(L):
        gap = l["s"] - (L[k - 1]["e"] if k else 0)
        if gap >= GAP_CARD:
            card((L[k - 1]["X"] + 0.5) if k else 0.2, l["A"], title if k == 0 else None)

    # ---- ball -------------------------------------------------------------
    runs, cur = [], []
    for k, l in enumerate(L):
        if l["countin"] and cur:
            runs.append(cur)
            cur = []
        for j, (w, s, e) in enumerate(l["ws"]):
            cur.append((s, l["cx"][j], e, k))
    if cur:
        runs.append(cur)

    def ball_ev(t0, t1, x, y, extra=""):
        add(6, t0, t1, f"{{\\an5\\pos({x:.1f},{y:.1f})\\bord3\\shad1\\1c{SUNG}\\3c&H202020&{extra}\\p1}}{BALL}")

    for run in runs:
        s0, x0, _, k0 = run[0]
        lx = L[k0]["left"] - 70
        segs = []
        tci = s0 - 4 * beat
        segs.append((tci - 0.35, tci, lx, lx, -1))
        for b in range(3):
            segs.append((tci + b * beat, tci + (b + 1) * beat, lx, lx, 45))
        segs.append((s0 - beat, s0, lx, x0, 60))
        for (sa, xa, _, _), (sb, xb, _, _) in zip(run, run[1:]):
            hop = min(HOP_MAX, sb - sa)
            if sb - sa > hop:
                segs.append((sa, sb - hop, xa, xa, 0))
            h = min(75, 28 + 0.10 * abs(xb - xa)) * min(1.0, hop / 0.35)
            segs.append((sb - hop, sb, xa, xb, h))
        sl, xl, el, _ = run[-1]
        tend = max(el, sl + 0.3)
        segs.append((sl, tend, xl, xl, 0))
        segs.append((tend, tend + 0.35, xl, xl, -2))
        for (t0, t1, xa, xb, h) in segs:
            if h <= 0:
                fade = {-1: "\\fad(250,0)", -2: "\\fad(0,300)"}.get(h, "")
                ball_ev(t0, t1, xa, BALL_Y, fade)
                continue
            n = max(1, round((t1 - t0) * FPS_BALL))
            for f in range(n):
                u = (f + 0.5) / n
                ball_ev(t0 + (t1 - t0) * f / n, t0 + (t1 - t0) * (f + 1) / n,
                        xa + (xb - xa) * u, BALL_Y - h * 4 * u * (1 - u),
                        "\\fscx118\\fscy84" if f == n - 1 else "")

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: K,{metrics.family},{FS},&H00FFFFFF,&H00FFFFFF,&H00141414,&H90000000,{metrics.bold},0,0,0,100,100,0,0,1,4,2,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    EV.sort(key=lambda e: (e[0], e[1]))
    return header + "\n".join(e[2] for e in EV) + "\n"


# ---- two-row layout (layout.py decides the lines and their timing) ---------------------------
ROW_Y = (450, 630, 810)       # top, bottom, and the extra row of a fast passage
MIN_SCALE = 0.8               # the whole song shrinks this far for an over-wide line; then only that line
BALL_NEAR, BALL_CLEAR = 36, 52    # the ball is invisible this close to the middle of a shown line, and full from here
BALL_FADE = 0.15              # it fades out when the line it rests on goes, and back in with its next jump
ROW_HOP_MAX = 50              # ball hop height cap, so a hop over the bottom row stays clear of the top row
PREVIEW_ALPHA = "&H70&"       # a line that is not being sung yet is dimmed
WAKE = 0.35                   # it brightens this long before its first syllable
FADE_IN, FADE_OUT = 0.25, 0.25
SWAP_IN, SWAP_OUT = 0.15, 0.10    # quicker when a row passes straight to the next line (the wipe is done by then)


def header(metrics: Metrics) -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: K,{metrics.family},{FS},&H00FFFFFF,&H00FFFFFF,&H00141414,&H90000000,{metrics.bold},0,0,0,100,100,0,0,1,4,2,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ball_alpha(o: float) -> str:
    """Tags for the ball at opacity o; its shadow keeps the style's own transparency (0x90)."""
    a = round(255 * (1 - o))
    return f"\\1a&H{a:02X}&\\3a&H{a:02X}&\\4a&H{round(255 - (255 - 0x90) * o):02X}&"


def build_rows(screen: list[dict], beat: float, title: tuple[str, str, str], metrics: Metrics) -> str:
    """screen: layout.layout() output (show/hide/row/countin per line, syllables per word)."""
    EV: list[tuple[float, int, str]] = []

    def add(layer, t0, t1, text):
        if t1 - t0 >= 0.01:
            EV.append((t0, layer, f"Dialogue: {layer},{ts(t0)},{ts(t1)},K,,0,0,0,,{text}"))

    # one font size for the whole song. layout.py makes every row fit, so this is 1.0 unless a single
    # word is wider than the screen (or the screen lines were made for another font)
    def fit(l):
        W = metrics.width(" ".join("".join(t for t, _, _ in w["syl"]) for w in l["words"]))
        return min(1.0, MAXW / W) if W else 1.0

    song_scale = max(MIN_SCALE, min((fit(l) for l in screen), default=1.0))

    # ---- lines: one event each, from show to hide, wiped syllable by syllable --------------
    starts = {(l["row"], round(l["show"], 3)) for l in screen}
    ends = {(l["row"], round(l["hide"], 3)) for l in screen}
    for l in screen:
        fade_in = SWAP_IN if (l["row"], round(l["show"], 3)) in ends else FADE_IN
        fade_out = SWAP_OUT if (l["row"], round(l["hide"], 3)) in starts else FADE_OUT
        syl = []                                   # (text incl. trailing space, s, e)
        for wi, w in enumerate(l["words"]):
            for si, (t, a, b) in enumerate(w["syl"]):
                end_of_word = si == len(w["syl"]) - 1 and wi < len(l["words"]) - 1
                syl.append((t + (" " if end_of_word else ""), a - EARLY, b - EARLY))
        full = "".join(t for t, _, _ in syl)
        W = metrics.width(full)
        sc = min(song_scale, fit(l))
        left = X - W * sc / 2
        cx, pre = [], ""
        for t, _, _ in syl:
            cx.append(left + (metrics.width(pre) + metrics.width(t.rstrip()) / 2) * sc)
            pre += t
        y = ROW_Y[l["row"]]
        l["_syl"], l["_cx"], l["_left"], l["_y"] = syl, cx, left, y
        # karaoke tags count centiseconds from the event start; work on the absolute centisecond grid
        # so rounding never accumulates along a line (each syllable lands within 5 ms of its time)
        parts, t = [], int(round(l["show"] * 100))
        for (txt, a, b) in syl:
            ca, cb = int(round(a * 100)), int(round(b * 100))
            ca = max(ca, t)
            if ca > t:
                parts.append(f"{{\\k{ca - t}}}")
            cb = max(cb, ca + 1)
            parts.append(f"{{\\kf{cb - ca}}}{txt}")
            t = cb
        z = round(100 * sc)
        wake0 = ms(max(0.0, syl[0][1] - WAKE - l["show"]))
        wake1 = ms(max(0.0, syl[0][1] - l["show"]))
        head = (f"{{\\an5\\pos({X},{y})\\fscx{z}\\fscy{z}\\1c{SUNG}\\2c&HFFFFFF&\\alpha{PREVIEW_ALPHA}"
                f"\\t({wake0},{max(wake1, wake0 + 1)},\\alpha&H00&)\\fad({ms(fade_in)},{ms(fade_out)})}}")
        add(2, l["show"], l["hide"], head + "".join(parts))

    # ---- cards over long rests ----------------------------------------------------------------
    def card(t0, t1, ttl=None):
        if t1 - t0 < 1.2:
            return
        y = (ROW_Y[0] + ROW_Y[1]) // 2
        if ttl:
            a, b, c = ttl
            if a:
                add(3, t0, t1, f"{{\\an5\\pos({X},{y - 150})\\fs40\\alpha&H30&\\fad(400,300)}}{a}")
            add(3, t0, t1, f"{{\\an5\\pos({X},{y - 90})\\fs64\\1c{SUNG}\\fad(400,300)}}{b}")
            if c:
                add(3, t0, t1, f"{{\\an5\\pos({X},{y - 30})\\fs34\\i1\\alpha&H50&\\fad(400,300)}}{c}")
            yb = y + 15
        else:
            add(3, t0, t1, f"{{\\an5\\pos({X},{y - 40})\\fs48\\alpha&H40&\\fad(400,300)}}♪   instrumental   ♪")
            yb = y + 5
        x0 = X - BAR_W // 2
        shape = f"m 0 0 l {BAR_W} 0 l {BAR_W} {BAR_H} l 0 {BAR_H}"
        add(3, t0, t1, f"{{\\an7\\pos({x0},{yb})\\p1\\bord0\\shad0\\1c&HFFFFFF&\\alpha&HC8&\\fad(400,300)}}{shape}")
        add(4, t0, t1, f"{{\\an7\\pos({x0},{yb})\\p1\\bord0\\shad0\\1c{SUNG}\\fad(400,300)"
                       f"\\clip({x0},{yb},{x0},{yb + BAR_H})\\t(\\clip({x0},{yb},{x0 + BAR_W},{yb + BAR_H}))}}{shape}")

    for k, l in enumerate(screen):
        if not l["countin"]:
            continue
        prev_hide = max((p["hide"] for p in screen[:k]), default=0.0)
        if l["start"] - (screen[k - 1]["end"] if k else 0.0) >= GAP_CARD:
            card(prev_hide + 0.3 if k else 0.2, l["show"], title if k == 0 else None)

    # ---- ball: lands on every syllable; a run restarts with a count-in at each block --------
    runs, cur = [], []
    for l in screen:
        if l["countin"] and cur:
            runs.append(cur); cur = []
        for j, (_, a, b) in enumerate(l["_syl"]):
            cur.append((a, l["_cx"][j], b, l))
    if cur:
        runs.append(cur)

    def ball_ev(t0, t1, x, y, extra=""):
        add(6, t0, t1, f"{{\\an5\\pos({x:.1f},{y:.1f})\\bord3\\shad1\\1c{SUNG}\\3c&H202020&{extra}\\p1}}{BALL}")

    def by(l):
        return l["_y"] - 62

    def clear(t, y):
        """Opacity that keeps the ball off the words: it does not cover a line it flies across."""
        d = min((abs(y - l["_y"]) for l in screen if l["show"] <= t < l["hide"]), default=BALL_CLEAR)
        return min(1.0, max(0.0, (d - BALL_NEAR) / (BALL_CLEAR - BALL_NEAR)))

    def resting(l, t):
        """Opacity of a ball resting on line l: it goes when the line has gone."""
        return min(1.0, max(0.0, 1 - (t - l["hide"]) / BALL_FADE))

    for run in runs:
        s0, x0, _, l0 = run[0]
        lx = l0["_left"] - 70
        segs = []                                  # (t0, t1, xa, xb, ya, yb, height, line rested on)
        tci = s0 - 4 * beat
        segs.append((tci - 0.35, tci, lx, lx, by(l0), by(l0), -1, None))
        for b in range(3):                         # 3 count-in bounces, then the hop onto syllable 1
            segs.append((tci + b * beat, tci + (b + 1) * beat, lx, lx, by(l0), by(l0), 45, None))
        segs.append((s0 - beat, s0, lx, x0, by(l0), by(l0), 60, None))
        for (sa, xa, _, la), (sb, xb, _, lb) in zip(run, run[1:]):
            hop = min(HOP_MAX, sb - sa)
            if sb - sa > hop:
                segs.append((sa, sb - hop, xa, xa, by(la), by(la), 0, la))
            h = min(ROW_HOP_MAX, 28 + 0.10 * abs(xb - xa)) * min(1.0, hop / 0.35)
            if hop < 0.06:                         # very fast syllables: slide, don't hop
                h = 0.001
            segs.append((sb - hop, sb, xa, xb, by(la), by(lb), h, None))
        sl, xl, el, ll = run[-1]
        tend = max(el, sl + 0.3)
        segs.append((sl, tend, xl, xl, by(ll), by(ll), 0, ll))
        segs.append((tend, tend + 0.35, xl, xl, by(ll), by(ll), -2, None))
        back = None                                # (end of the last rest, opacity then)
        for (t0, t1, xa, xb, ya, yb, h, rest) in segs:
            if h <= 0:
                fade = {-1: "\\fad(250,0)", -2: "\\fad(0,300)"}.get(h, "")
                if rest and t1 > rest["hide"]:
                    a, b = max(t0, rest["hide"]), rest["hide"] + BALL_FADE
                    fade = _ball_alpha(resting(rest, t0)) if t0 > rest["hide"] else ""
                    if b > a:
                        fade += f"\\t({ms(a - t0)},{ms(b - t0)},{_ball_alpha(0)})"
                if not rest or t1 - t0 > 0.06:        # a rest too short to see is part of the jump
                    back = (t1, resting(rest, t1)) if rest else None
                ball_ev(t0, t1, xa, ya, fade)
                continue
            n = max(1, round((t1 - t0) * FPS_BALL))
            for f in range(n):
                u = (f + 0.5) / n
                t, y = t0 + (t1 - t0) * u, ya + (yb - ya) * u - h * 4 * u * (1 - u)
                o = clear(t, y)
                if back:
                    o *= max(back[1], min(1.0, (t - back[0]) / BALL_FADE))
                ball_ev(t0 + (t1 - t0) * f / n, t0 + (t1 - t0) * (f + 1) / n, xa + (xb - xa) * u, y,
                        ("\\fscx118\\fscy84" if f == n - 1 and h > 1 else "") + (_ball_alpha(o) if o < 1 else ""))

    EV.sort(key=lambda e: (e[0], e[1]))
    return header(metrics) + "\n".join(e[2] for e in EV) + "\n"


def stage(job: Job, font: str | None, mode: str = "rows") -> None:
    font_path = find_font(font)
    fonts_dir = job.f("fonts")
    fonts_dir.mkdir(exist_ok=True)
    local = fonts_dir / font_path.name
    if not local.exists():
        shutil.copyfile(font_path, local)
    metrics = Metrics(local, FS)
    if job.beat is None:
        job.beat = tempo.beat_period(job.f("instrumental.wav"))
        job.save()
    log(f"subtitles: font '{metrics.family}', beat {job.beat:.3f}s ({60 / job.beat:.0f} BPM), layout {mode}")
    title = (job.artist, job.title, job.subtitle)
    if mode == "scroll":
        text = build(align.load(job), job.beat, title, metrics)
    else:
        import json

        from . import layout
        from .util import level_db
        level, thr = None, -45.0
        if job.f("vocals.wav").exists():
            level = level_db(job.f("vocals.wav"))
            thr = float(np.percentile(level, 95) - 30)
        screen = layout.layout(align.load(job), job.beat, level, thr, width=lambda s: metrics.width(s) / MAXW)
        job.f("layout.json").write_text(json.dumps(
            [{k: v for k, v in l.items() if not k.startswith("_")} for l in screen], indent=1), encoding="utf-8")
        text = build_rows(screen, job.beat, title, metrics)
    job.f("karaoke.ass").write_text(text, encoding="utf-8")
