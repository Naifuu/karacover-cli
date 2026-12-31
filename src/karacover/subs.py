"""Stage: build the animated .ass karaoke subtitles.

Layout: centred scrolling list (next2 / next / current / previous), \\kf word fill,
bouncing ball landing on every word onset, count-in bounces after pauses,
title / instrumental cards with a progress bar across long gaps.
Rendered by libass (ffmpeg `ass` filter) at 1920x1080.
"""
from __future__ import annotations

import shutil
import struct
import unicodedata
from pathlib import Path

import numpy as np
from PIL import ImageFont

from . import align, layout, tempo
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
        self.fs = fs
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
        ws = [align.as_dict(w) for w in ln["words"]]
        toks = [w["w"] for w in ws]
        wl = [(w["w"], w["start"] - EARLY, w["end"] - EARLY) for w in ws]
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


# ---- karaoke lines (layout.py decides the lines and their timing) -----------------------------
ROW_Y = (450, 630, 810)       # two-row mode: top, bottom, and the extra row of a fast passage
FS_LINES = 100                # font size with 3 or more lines: the largest that needs no extra bad line breaks
MAXW_LINES = 1700             # and the widest line then
PITCH = 180                   # distance between two lines of the window (less if they would not fit)
SAFE_H = 972                  # 90 % of the picture height
OPACITY = (0.38, 1.0, 0.66, 0.58, 0.50)    # line just sung, line being sung, then the next ones
MIN_SCALE = 0.8               # the whole song shrinks this far for an over-wide line; then only that line
BALL_Y_OFF = 62               # the ball rests this far above the middle of its line (at font size FS)
BALL_NEAR, BALL_CLEAR = 36, 52    # the ball is invisible this close to the middle of a shown line, and full from here
BALL_FADE = 0.15              # it fades out when the line it rests on goes, and back in with its next jump
ROW_HOP_MAX = 50              # ball hop height cap, so a hop over the bottom row stays clear of the top row
PREVIEW_ALPHA = "&H70&"       # two-row mode: a line that is not being sung yet is dimmed
WAKE = 0.35                   # it brightens this long before its first syllable
FADE_IN, FADE_OUT = 0.25, 0.25
SWAP_IN, SWAP_OUT = 0.15, 0.10    # quicker when a row passes straight to the next line (the wipe is done by then)
CUE_W, CUE_H = 14, 0.86       # lead-in marker: width, and height as a part of the font size
FIXED_IN, FIXED_OUT = 0.26, 0.22     # fades of a line in fixed rows
FIXED_PITCH = 156             # distance between two fixed rows
FIXED_CUE_TRAVEL = 236        # with fixed rows the marker comes from this far left (12 % of the picture width)
FIXED_CUE_H = 0.66            # and is as high as a capital letter
# With fixed rows the ball has its own lane between two lines. At font size 100 the ink of a line, with
# its outline, reaches from 37 above its middle (53 for an accented capital) to 55 below it.
INK_TOP, INK_TOP_ACCENT, INK_BOTTOM = 37, 53, 55
LANE_R = 13                   # radius of the ball there, with its outline
LANE_GAP = 2                  # and its distance from the ink
LANE_FADE = 0.15              # it fades out when a line ends, and in while it drops onto the next one
CUE_HOPS = layout.CUE_HOPS    # it comes in on top of the lead-in marker with this many small bounces: on the beat,
                              # see layout.bounces(), or evenly if there are no beats
CUE_HOP = 34                  # this high
CUE_TRAVEL = 380              # it starts this far to the left of the first word
CUE_OUT = 0.15                # it slips behind the first word and is gone this long after the start
CUE_SWELL, CUE_PULSE = 124, 0.09    # on each beat it swells to this height (%), in and out in this time


def font_size(lines: int) -> int:
    return FS if lines == 2 else FS_LINES


def max_width(lines: int) -> int:
    return MAXW if lines == 2 else MAXW_LINES


def line_y(slot: float, lines: int, fs: int) -> float:
    """Middle of a line of the scrolling window; slot 0 is the top one, 1 the line being sung."""
    pitch = min(PITCH, (SAFE_H - fs) / (lines - 1))
    return 540 + (slot - (lines - 1) / 2) * pitch


def fixed_y(row: int) -> float:
    """Middle of a fixed row; the block is centred on the picture."""
    return 540 + (row - (layout.ROWS - 1) / 2) * FIXED_PITCH


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def slot_opacity(slot: float, lines: int) -> float:
    """Brightness of a line at a (fractional) place of the window; 0 just outside it."""
    v = [0.0, *(OPACITY[min(k, len(OPACITY) - 1)] for k in range(lines)), 0.0]
    x = min(max(slot + 1, 0.0), lines + 1.0)
    k = min(int(x), lines)
    return v[k] + (v[k + 1] - v[k]) * (x - k)


def header(metrics: Metrics) -> str:
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: K,{metrics.family},{getattr(metrics, "fs", FS)},&H00FFFFFF,&H00FFFFFF,&H00141414,&H90000000,{metrics.bold},0,0,0,100,100,0,0,1,4,2,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ball_alpha(o: float) -> str:
    """Tags for the ball at opacity o; its shadow keeps the style's own transparency (0x90)."""
    a = round(255 * (1 - o))
    return f"\\1a&H{a:02X}&\\3a&H{a:02X}&\\4a&H{round(255 - (255 - 0x90) * o):02X}&"


def _alpha(o: float) -> str:
    return f"\\alpha&H{round(255 * (1 - o)):02X}&"


def _wipe(syl: list[tuple[str, float, float]], t0: float) -> str:
    """Karaoke tags of a line for an event that starts at t0.

    They count centiseconds from the event start; working on the absolute centisecond grid, rounding
    never accumulates along a line (each syllable lands within 5 ms of its time). An event may start
    in the middle of the line: a negative first \\k makes libass continue the wipe where it was."""
    parts, t = [], int(round(t0 * 100))
    first = True
    for (txt, a, b) in syl:
        ca, cb = int(round(a * 100)), int(round(b * 100))
        if not first:
            ca = max(ca, t)
        if ca != t:
            parts.append(f"{{\\k{ca - t}}}")
        cb = max(cb, ca + 1)
        parts.append(f"{{\\kf{cb - ca}}}{txt}")
        t, first = cb, False
    return "".join(parts)


class _Window:
    """Where each line of the scrolling window is at a given time."""

    def __init__(self, screen: list[dict], lines: int, fs: int):
        self.lines, self.fs = lines, fs
        self.first: dict[int, int] = {}
        self.moves: dict[int, list] = {}
        for k, l in enumerate(screen):
            l["_k"] = k
            self.first.setdefault(l["section"], k)
            self.moves.setdefault(l["section"], [])
            if l["move"]:
                self.moves[l["section"]].append(l["move"])

    def slot(self, l: dict, t: float) -> float:
        done = sum(ease((t - a) / (b - a)) for a, b in self.moves[l["section"]] if a < t)
        return l["_k"] - self.first[l["section"]] - done + 1

    def y(self, l: dict, t: float) -> float:
        return line_y(self.slot(l, t), self.lines, self.fs)

    def events(self, l: dict):
        """[(t0, t1, y0, y1, opacity0, opacity1)]: standing still, or one straight piece of a scroll."""
        cuts = [l["show"]]
        for a, b in self.moves[l["section"]]:
            if b > l["show"] and a < l["hide"]:
                n = max(1, round((b - a) / 0.025))
                cuts += [a + (b - a) * q / n for q in range(n + 1)]
        cuts = sorted({round(c, 2) for c in cuts + [l["hide"]] if l["show"] - 0.005 <= c <= l["hide"] + 0.005})
        for t0, t1 in zip(cuts, cuts[1:]):
            s0, s1 = self.slot(l, t0), self.slot(l, t1)
            yield (t0, t1, line_y(s0, self.lines, self.fs), line_y(s1, self.lines, self.fs),
                   slot_opacity(s0, self.lines), slot_opacity(s1, self.lines))


def ball_path(screen: list[dict], fs: int = FS_LINES) -> list[tuple]:
    """The ball over fixed rows: [(t0, t1, x0, y0, x1, y1, opacity0, opacity1)], straight pieces.

    It rides in on the lead-in marker, bounces from syllable to syllable, and goes with the end of the
    line. It never flies from one line to another: it fades in while it drops onto the next one."""
    k = fs / 100
    out: list[tuple] = []

    def rest_y(l):                                 # just above the ink of the line
        accent = any(c.isupper() and len(unicodedata.normalize("NFD", c)) > 1 for w in l["words"] for c in w["w"])
        return l["_y"] - ((INK_TOP_ACCENT if accent else INK_TOP) + LANE_GAP + LANE_R) * k

    def room(l):                                   # up to the ink of the line above
        return rest_y(l) - (l["_y"] - FIXED_PITCH + (INK_BOTTOM + LANE_GAP + LANE_R) * k)

    def hop(t0, t1, x0, x1, y, h, o0=1.0, o1=1.0):
        n = max(1, round((t1 - t0) * FPS_BALL))
        at = [(t0 + (t1 - t0) * q / n, x0 + (x1 - x0) * q / n, y - h * 4 * (q / n) * (1 - q / n), o0 + (o1 - o0) * q / n)
              for q in range(n + 1)]
        out.extend((a[0], b[0], a[1], a[2], b[1], b[2], a[3], b[3]) for a, b in zip(at, at[1:]))

    for i, l in enumerate(screen):
        y, high = rest_y(l), room(l)
        land = [(a, x) for (_, a, _), x in zip(l["_syl"], l["_cx"])]
        if l["cue"]:                               # on top of the marker, down on the first letter with it
            (t0, x0), (t1, x1), _ = marker_path(l)
            down = l["cue"].get("lands") or [t0 + (t1 - t0) * q / CUE_HOPS for q in range(CUE_HOPS + 1)]
            seen = _cue_seen(l["cue"]) / (t1 - t0)
            for a, b in zip(down, down[1:]):
                u, v = (a - t0) / (t1 - t0), (b - t0) / (t1 - t0)
                hop(a, b, x0 + (x1 - x0) * u, x0 + (x1 - x0) * v, y, min(CUE_HOP * k, high),
                    min(1.0, u / seen), min(1.0, v / seen))
            land[0] = (t1, x1)
        else:
            t0 = max(land[0][0] - LANE_FADE, out[-1][1] if out else 0.0)
            if land[0][0] - t0 > 0.01:             # the second half of a bounce
                drop = min(CUE_HOP * k, high)
                hop(t0, land[0][0], land[0][1], land[0][1], y, 0.0, 0.0, 1.0)
                n = len(out) - next(q for q, p in enumerate(out) if p[0] >= t0)
                for q in range(n):
                    fall = lambda u: drop * (1 - u * u)  # noqa: E731
                    p = out[-n + q]
                    out[-n + q] = (*p[:3], y - fall(q / n), p[4], y - fall((q + 1) / n), *p[6:])
        for (ta, xa), (tb, xb) in zip(land, land[1:]):
            if tb - ta < 0.02:                     # two syllables at once: it takes the later one
                continue
            d = min(HOP_MAX, tb - ta)
            if tb - ta > d:
                out.append((ta, tb - d, xa, y, xa, y, 1.0, 1.0))
            hop(tb - d, tb, xa, xb, y, min(high, 18 + 0.06 * abs(xb - xa)) * min(1.0, d / 0.3))
        ta, xa = land[-1]
        end = l["_syl"][-1][2]
        nxt = screen[i + 1] if i + 1 < len(screen) else None
        if nxt:                                    # gone before it appears over the next line
            begins = nxt["cue"]["start"] if nxt["cue"] else nxt["start"] - EARLY - LANE_FADE
            end = min(end, begins)
        end = max(end, ta + 0.04)
        fade = min(LANE_FADE, (end - ta) / 2)
        out.append((ta, end - fade, xa, y, xa, y, 1.0, 1.0))
        out.append((end - fade, end, xa, y, xa, y, 1.0, 0.0))
    return out


def build_rows(screen: list[dict], beat: float, title: tuple[str, str, str], metrics: Metrics) -> str:
    """screen: layout.layout() output. Draws the five fixed rows, the scrolling window or the two
    alternating rows, as each line's "motion" says."""
    EV: list[tuple[float, int, str]] = []

    def add(layer, t0, t1, text):
        if t1 - t0 >= 0.01:
            EV.append((t0, layer, f"Dialogue: {layer},{ts(t0)},{ts(t1)},K,,0,0,0,,{text}"))

    fs = getattr(metrics, "fs", FS)
    k_fs = fs / FS                                 # sizes given for font size FS grow with the font
    lines = screen[0].get("lines", 2) if screen else 2
    motion = screen[0].get("motion", "two") if screen else "two"
    win = _Window(screen, lines, fs) if motion == "scroll" else None

    # one font size for the whole song. layout.py makes every row fit, so this is 1.0 unless a single
    # word is wider than the screen (or the screen lines were made for another font)
    def fit(l):
        W = metrics.width(" ".join("".join(t for t, _, _ in w["syl"]) for w in l["words"]))
        return min(1.0, max_width(lines) / W) if W else 1.0

    song_scale = max(MIN_SCALE, min((fit(l) for l in screen), default=1.0))

    # ---- lines, wiped syllable by syllable -----------------------------------------------------
    starts = {(l["row"], round(l["show"], 3)) for l in screen}
    ends = {(l["row"], round(l["hide"], 3)) for l in screen}
    for l in screen:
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
        l["_syl"], l["_cx"], l["_left"] = syl, cx, left
        z = round(100 * sc)
        look = f"\\fscx{z}\\fscy{z}\\1c{SUNG}\\2c&HFFFFFF&"
        if win:
            l["_y"] = line_y(1, lines, fs)
            for t0, t1, y0, y1, o0, o1 in win.events(l):
                place = f"\\pos({X},{y0:.1f})" if y0 == y1 else f"\\move({X},{y0:.1f},{X},{y1:.1f})"
                # a line that does not scroll in or out (first and last of a section) fades
                fi = FADE_IN if t0 == round(l["show"], 2) and o0 > 0 else 0
                fo = FADE_OUT if t1 == round(l["hide"], 2) and o1 > 0 else 0
                add(2, t0, t1, f"{{\\an5{place}{look}{_alpha(o0)}" + (f"\\t({_alpha(o1)})" if o1 != o0 else "")
                    + (f"\\fad({ms(fi)},{ms(fo)})" if fi or fo else "") + "}" + _wipe(syl, t0))
            continue
        if motion == "fixed":                      # one event at one place for the whole life of the line
            l["_y"] = fixed_y(l["row"])
            add(2, l["show"], l["hide"], f"{{\\an5\\pos({X},{l['_y']:.0f}){look}"
                f"\\fad({ms(FIXED_IN)},{ms(FIXED_OUT)})}}" + _wipe(syl, l["show"]))
            continue
        y = l["_y"] = ROW_Y[l["row"]]
        fade_in = SWAP_IN if (l["row"], round(l["show"], 3)) in ends else FADE_IN
        fade_out = SWAP_OUT if (l["row"], round(l["hide"], 3)) in starts else FADE_OUT
        wake0 = ms(max(0.0, syl[0][1] - WAKE - l["show"]))
        wake1 = ms(max(0.0, syl[0][1] - l["show"]))
        add(2, l["show"], l["hide"], f"{{\\an5\\pos({X},{y}){look}\\alpha{PREVIEW_ALPHA}"
            f"\\t({wake0},{max(wake1, wake0 + 1)},\\alpha&H00&)\\fad({ms(fade_in)},{ms(fade_out)})}}" + _wipe(syl, l["show"]))

    # ---- cards over long rests ----------------------------------------------------------------
    def card(t0, t1, ttl=None):
        if t1 - t0 < 1.2:
            return
        y = 540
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

    # ---- lead-in marker: a bar that reaches the first word when the singing starts --------------
    for l in screen:
        if l.get("cue"):
            _marker(add, l, fs)

    # ---- ball: lands on every syllable; it comes with the first one of each block ---------------
    if motion == "fixed":                          # a lane of its own, see ball_path()
        size = round(100 * (LANE_R - 2) / 13)
        for t0, t1, x0, y0, x1, y1, o0, o1 in ball_path(screen, fs):
            fade = f"\\t({_ball_alpha(o1)})" if o1 != o0 else ""
            add(6, t0, t1, f"{{\\an5\\move({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})\\fscx{size}\\fscy{size}\\bord2\\shad0"
                f"\\1c{SUNG}\\3c&H202020&{_ball_alpha(o0)}{fade}\\p1}}{BALL}")
    runs, cur = [], []
    for k, l in enumerate(screen if motion != "fixed" else []):
        nxt = screen[k + 1] if k + 1 < len(screen) else None
        # the ball starts to go now: when its line has cleared, or in time before that line scrolls into it
        l["_gone"] = nxt["move"][0] - BALL_FADE if win and nxt and nxt["move"] else l["hide"]
        if l["countin"] and cur:
            runs.append(cur); cur = []
        for j, (_, a, b) in enumerate(l["_syl"]):
            cur.append((a, l["_cx"][j], b, l))
    if cur:
        runs.append(cur)
    near, far = BALL_NEAR * k_fs, BALL_CLEAR * k_fs
    hop_max = ROW_HOP_MAX
    if win:                                        # stay clear of the line above
        hop_max = max(10.0, min(ROW_HOP_MAX * k_fs, line_y(1, lines, fs) - line_y(0, lines, fs) - BALL_Y_OFF * k_fs - far))

    def ball_ev(t0, t1, x, y, extra=""):
        add(6, t0, t1, f"{{\\an5\\pos({x:.1f},{y:.1f})\\bord3\\shad1\\1c{SUNG}\\3c&H202020&{extra}\\p1}}{BALL}")

    def by(l):
        return l["_y"] - BALL_Y_OFF * k_fs

    def clear(t, y):
        """Opacity that keeps the ball off the words: it does not cover a line it flies across."""
        d = min((abs(y - (win.y(l, t) if win else l["_y"])) for l in screen if l["show"] <= t < l["hide"]), default=far)
        return min(1.0, max(0.0, (d - near) / (far - near)))

    def resting(l, t):
        """Opacity of a ball resting on line l: it goes when the line goes."""
        return min(1.0, max(0.0, 1 - (t - l["_gone"]) / BALL_FADE))

    for run in runs:
        born = run[0][0]                           # it fades in as the marker arrives
        segs = []                                  # (t0, t1, xa, xb, ya, yb, height, line rested on)
        for (sa, xa, _, la), (sb, xb, _, lb) in zip(run, run[1:]):
            hop = min(HOP_MAX, sb - sa)
            if sb - sa > hop:
                segs.append((sa, sb - hop, xa, xa, by(la), by(la), 0, la))
            h = min(hop_max, 28 + 0.10 * abs(xb - xa)) * min(1.0, hop / 0.35)
            if hop < 0.06:                         # very fast syllables: slide, don't hop
                h = 0.001
            segs.append((sb - hop, sb, xa, xb, by(la), by(lb), h, None))
        sl, xl, el, ll = run[-1]
        tend = max(el, sl + 0.3)
        segs.append((sl, tend, xl, xl, by(ll), by(ll), 0, ll))
        segs.append((tend, tend + 0.35, xl, xl, by(ll), by(ll), -2, None))
        back = (born, 0.0)                         # (end of the last rest, opacity then)
        for (t0, t1, xa, xb, ya, yb, h, rest) in segs:
            if h <= 0:
                fade = "\\fad(0,300)" if h == -2 else f"\\fad({min(ms(BALL_FADE), ms(t1 - t0))},0)" if t0 == born else ""
                if h == -2 and resting(ll, t0) < 1:   # its line has gone already
                    continue
                if rest and t1 > rest["_gone"]:
                    a, b = max(t0, rest["_gone"]), rest["_gone"] + BALL_FADE
                    fade += _ball_alpha(resting(rest, t0)) if t0 > rest["_gone"] else ""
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


def marker_path(l: dict) -> list[tuple[float, float]]:
    """The lead-in marker of a line: [(time, x of its middle)], straight between the points. Its edge
    touches the first word at cue["end"]; then it goes on behind the word while it fades out."""
    cue = l["cue"]
    x1 = l["_left"] - CUE_W / 2
    x0 = max(30.0, x1 - (FIXED_CUE_TRAVEL if l.get("motion") == "fixed" else CUE_TRAVEL))
    speed = (x1 - x0) / (cue["end"] - cue["start"])
    return [(cue["start"], x0), (cue["end"], x1), (cue["end"] + CUE_OUT, x1 + speed * CUE_OUT)]


def _cue_seen(cue: dict) -> float:
    """The marker and its ball fade in for this long: until the first bounce on a beat, or all the way."""
    return cue["lands"][1] - cue["start"] if cue.get("lands") else cue["end"] - cue["start"]


def _marker(add, l: dict, fs: int) -> None:
    (t0, x0), (t1, x1), (t2, x2) = marker_path(l)
    fixed = l.get("motion") == "fixed"
    y, h, w = l["_y"] - (1 if fixed else 0), round((FIXED_CUE_H if fixed else CUE_H) * fs), CUE_W
    q, k = w / 2, w / 2 * 0.45                     # a bar with round ends
    shape = (f"m 0 {q:g} b 0 {k:g} {k:g} 0 {q:g} 0 b {w - k:g} 0 {w} {k:g} {w} {q:g} l {w} {h - q:g} "
             f"b {w} {h - k:g} {w - k:g} {h} {q:g} {h} b {k:g} {h} 0 {h - k:g} 0 {h - q:g}")
    look = f"\\an5\\bord3\\shad0\\1c{SUNG}\\3c&H202020&"
    length, n = ms(t1 - t0), l["cue"]["beats"]
    fade = ms(_cue_seen(l["cue"])) if fixed else length // 2
    pulse = "".join(
        f"\\t({max(0, b - ms(CUE_PULSE))},{b},\\fscy{CUE_SWELL})\\t({b},{b + ms(CUE_PULSE)},\\fscy100)"
        for b in (round(length * q / n) for q in range(1, n))) if n else ""
    # drawn below the lyrics, so it passes behind the first word
    add(1, t0, t1, f"{{{look}\\move({x0:.1f},{y:.1f},{x1:.1f},{y:.1f}){_alpha(0)}"
                   f"\\t(0,{fade},{_alpha(1)}){pulse}\\p1}}{shape}")
    add(1, t1, t2, f"{{{look}\\move({x1:.1f},{y:.1f},{x2:.1f},{y:.1f})\\fad(0,{ms(CUE_OUT)})\\p1}}{shape}")


def _beats(job: Job):
    """The tracked beats, for the ball on the lead-in marker."""
    from . import beats
    grid, about = beats.track(job)
    if grid is None:
        log(f"lead-ins: the ball bounces evenly, not on the beat: {about}")
        return ()
    return grid.beats


def stage(job: Job, font: str | None, mode: str | None = None) -> None:
    """mode: "fixed", "two" or "scroll" as in layout.layout() (default layout.MOTION), or "list": the old
    centred list (build())."""
    mode = mode or layout.MOTION
    lines = {"two": 2, "scroll": layout.LINES, "fixed": layout.ROWS}.get(mode, 0)
    font_path = find_font(font)
    fonts_dir = job.f("fonts")
    fonts_dir.mkdir(exist_ok=True)
    local = fonts_dir / font_path.name
    if not local.exists():
        shutil.copyfile(font_path, local)
    metrics = Metrics(local, font_size(lines) if lines else FS)
    if job.beat is None or job.beat_steady is None:
        beat, job.beat_steady = tempo.estimate(job.f("instrumental.wav"))
        job.beat = job.beat or beat
        job.save()
    log(f"subtitles: font '{metrics.family}', beat {job.beat:.3f}s ({60 / job.beat:.0f} BPM), layout {mode}"
        + ("" if job.beat_steady else ", beat not steady"))
    title = (job.artist, job.title, job.subtitle)
    if mode == "list":
        text = build(align.load(job), job.beat, title, metrics)
    else:
        import json

        from .util import level_db
        level, thr = None, -45.0
        if job.f("vocals.wav").exists():
            level = level_db(job.f("vocals.wav"))
            thr = float(np.percentile(level, 95) - 30)
        beats = _beats(job) if mode == "fixed" else ()
        screen = layout.layout(align.load(job), job.beat, level, thr, width=lambda s: metrics.width(s) / max_width(lines),
                               steady=job.beat_steady, motion=mode, beats=beats)
        cues = [l["cue"] for l in screen if l["cue"]]
        if len(beats) and cues:
            log(f"lead-ins: the ball bounces on the beat in {sum(bool(c['lands']) for c in cues)} of {len(cues)}"
                + ("" if all(c["lands"] for c in cues) else ", evenly in the others: no room for two beats"))
        job.f("layout.json").write_text(json.dumps(
            [{k: v for k, v in l.items() if not k.startswith("_")} for l in screen], indent=1), encoding="utf-8")
        text = build_rows(screen, job.beat, title, metrics)
    job.f("karaoke.ass").write_text(text, encoding="utf-8")
