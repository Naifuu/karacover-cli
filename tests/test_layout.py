import re

import pytest

from karacover import layout, subs, tempo

BEAT = 0.56


def two_rows(sung, beat, **kw):
    return layout.layout(sung, beat, lines=2, **kw)


def line(*words):
    """words: (text, start, end) or (text, start, end, [(syl, s, e), ...])"""
    out = []
    for w in words:
        d = {"w": w[0], "start": w[1], "end": w[2]}
        if len(w) > 3:
            d["syllables"] = [{"s": s, "start": a, "end": b} for s, a, b in w[3]]
        out.append(d)
    return {"text": " ".join(w[0] for w in words), "words": out}


def seq(text, t0, step=0.3, gaps=None):
    """Evenly timed words; gaps = {word index: extra pause before it}."""
    ws, t = [], t0
    for i, w in enumerate(text.split()):
        t += (gaps or {}).get(i, 0.0)
        ws.append((w, round(t, 3), round(t + step - 0.02, 3)))
        t += step
    return line(*ws)


def test_short_line_kept_whole():
    sc = two_rows([seq("You're not alone, together we stand", 10.0, 0.6)], BEAT)
    assert [l["text"] for l in sc] == ["You're not alone, together we stand"]


def test_long_line_split_at_comma_not_function_word():
    sc = two_rows([seq("'Cause you know we'll make it through, we'll make it through", 10.0, 0.25)], BEAT)
    assert [l["text"] for l in sc] == ["'Cause you know we'll make it through", "We'll make it through"]


def test_sung_line_breaks_are_kept():
    sc = two_rows([seq("Yeah yeah", 10.0, 0.9), seq("Keep holding on", 12.0, 1.5)], BEAT)
    assert [l["text"] for l in sc] == ["Yeah yeah", "Keep holding on"]


def test_rest_inside_line_forces_split():
    sc = two_rows([seq("I'll fight and defend yeah, yeah", 10.0, 0.4, gaps={4: 2.5})], BEAT)
    assert [l["text"] for l in sc] == ["I'll fight and defend", "Yeah, yeah"]


def test_syllables_carried_and_rows_alternate_with_preview():
    ls = [line(("Together", 10.0, 10.9, [("To", 10.0, 10.3), ("geth", 10.3, 10.6), ("er", 10.6, 10.9)]),
               ("we", 10.9, 11.2), ("stand", 11.2, 12.0)),
          seq("I'll be by your side", 12.2, 0.4),
          seq("I'll take your hand", 14.4, 0.4),
          seq("When it gets cold", 16.4, 0.4)]
    sc = two_rows(ls, BEAT)
    assert sc[0]["words"][0]["syl"] == [("To", 10.0, 10.3), ("ge", 10.3, 10.6), ("ther", 10.6, 10.9)]
    assert [l["row"] for l in sc] == [0, 1, 0, 1]
    assert sc[0]["show"] == sc[1]["show"] and sc[0]["countin"] and not sc[1]["countin"]
    for k in range(2, 4):  # line k takes line k-2's row once that one is sung, before it is needed
        assert abs(sc[k]["show"] - (sc[k - 2]["end"] + layout.SLOT_FREE)) < 1e-9
        assert sc[k]["show"] <= sc[k]["start"] - layout.MIN_LEAD
        assert sc[k - 2]["hide"] == sc[k]["show"]


def test_long_rest_starts_new_block_with_countin():
    sc = two_rows([seq("So keep holding on", 10.0, 0.5), seq("So far away, I wish you were here", 17.0, 0.4)],
                       BEAT)
    assert sc[1]["countin"] and sc[1]["block"] == 1 and sc[1]["row"] == 0
    assert abs(sc[0]["hide"] - (sc[0]["end"] + layout.LINGER)) < 1e-9
    assert sc[1]["show"] >= sc[0]["hide"]


def test_old_list_word_form_accepted():
    sc = two_rows([{"text": "Just stay strong", "words": [["Just", 1.0, 2.0], ["stay", 2.0, 3.5],
                                                                ["strong", 3.5, 5.0]]}], BEAT)
    assert sc[0]["text"] == "Just stay strong" and sc[0]["words"][2]["syl"] == [("strong", 3.5, 5.0)]


def test_shown_syllables_follow_aligner_split_and_keep_timing():
    sc = two_rows([line(("Keep", 1.0, 2.0), ("holding", 2.0, 4.0, [("hold", 2.0, 3.0), ("ing", 3.0, 4.0)]),
                             ("on", 4.0, 5.0)),
                        line(("perfectly\"", 6.0, 7.5, [("per", 6.0, 6.5), ("fect", 6.5, 7.0), ("ly\"", 7.0, 7.5)])),
                        line(("destiny", 8.0, 9.0, [("des", 8.0, 8.4), ("tiny", 8.4, 9.0)]))], BEAT)
    assert sc[0]["words"][1]["syl"] == [("hol", 2.0, 3.0), ("ding", 3.0, 4.0)]
    assert [t for t, _, _ in sc[1]["words"][0]["syl"]] == ["Per", "fect", "ly"]   # quote mark not shown
    # split() gives 3 syllables for destiny, the timing has 2: the timed split is kept
    assert [t for t, _, _ in sc[2]["words"][0]["syl"]] == ["Des", "tiny"]


# ---- the classes of defects seen on real songs --------------------------------------------------
def texts(*lines, **kw):
    return [l["text"] for l in two_rows(list(lines), BEAT, **kw)]


def test_every_row_fits_measured_width():
    ls = [seq("There's no other way when it comes to the truth", 10.0, 0.3),        # 47 letters: too wide
          seq("I will still fill it till I will fill it still", 30.0, 0.3)]         # 46 narrow ones: fits
    sc = two_rows(ls, BEAT)
    assert [l["text"] for l in sc] == ["There's no other way", "When it comes to the truth",
                                       "I will still fill it till I will fill it still"]
    assert all(layout.approx_width(l["text"]) <= 1 for l in sc)
    # the caller's font decides: with letters twice as wide, the second line is split too
    sc = two_rows(ls, BEAT, width=lambda t: 2 * layout.approx_width(t))
    assert len(sc) > 3 and all(2 * layout.approx_width(l["text"]) <= 1 for l in sc)


def test_near_repeats_split_alike():
    a = "'Cause you know I'm here for you, here for you"
    b = "'Cause you know I'm here for you, I'm here for you"
    assert texts(seq(a, 10.0, 0.25), seq(b, 20.0, 0.25)) == [
        "'Cause you know I'm here for you", "Here for you", "'Cause you know I'm here for you", "I'm here for you"]


def test_equal_lines_split_alike_despite_different_pauses():
    t = "Maybe the river is running slow, maybe the night is over"
    sc = two_rows([seq(t, 10.0, 0.3, gaps={3: 0.9}), seq(t, 30.0, 0.3), seq(t, 50.0, 0.3, gaps={8: 0.9})], BEAT)
    per_line = [[l["text"] for l in sc if l["src_line"] == k] for k in range(3)]
    assert per_line[0] == per_line[1] == per_line[2] and len(per_line[0]) == 2


@pytest.mark.parametrize("phrase", ["you know", "my friend", "believe me"])
def test_phrase_between_commas_stays_on_the_same_side(phrase):
    """'..., you know, I'll take' and '..., you know, I won't' are built alike."""
    sc = two_rows([seq(f"I'll be by your side, {phrase}, I'll take your hand", 10.0, 0.3),
                        seq(f"There's no place to go, {phrase}, I won't give in", 20.0, 0.3, gaps={5: 0.3})], BEAT)
    ends = [l["text"].lower().endswith(phrase) for l in sc]
    starts = [l["text"].lower().startswith(phrase) for l in sc]
    assert len(sc) == 4 and (sum(ends), sum(starts)) in ((2, 0), (0, 2))


def test_forced_rest_wins_over_consistency():
    t = "Maybe I got a little older"
    assert texts(seq(t, 10.0, 0.3), seq(t, 20.0, 0.3, gaps={3: 2.5})) == [t, "Maybe I got", "A little older"]


def test_fast_short_lines_get_reading_time_from_a_third_row():
    ls, t = [], 10.0
    for text, dur in [("Keep holding on", 5.0), ("We will make it", 1.6), ("We'll make it through", 1.3),
                      ("Just stay strong", 5.0), ("Here for you", 1.3), ("Say the word", 1.3), ("And I will come", 3.0)]:
        n = len(text.split())
        ls.append(seq(text, t, dur / n)); t += dur
    sc = two_rows(ls, BEAT)
    two_row = [b["start"] - a["end"] - layout.SLOT_FREE for a, b in zip(sc, sc[2:])]
    assert min(two_row) < 1.3
    assert min(l["lead"] for l in sc) >= 1.5 and max(l["row"] for l in sc) == 2


def lines_of(*durations):
    """Lines of three words sung back to back, with the given durations."""
    ls, t = [], 10.0
    for d in durations:
        ls.append(seq("Just stay strong", t, d / 3)); t += d
    return ls


def test_two_rows_whenever_they_give_enough_time():
    slow = two_rows([seq("Up on a lonely hill", 10.0 + 4 * k, 0.6) for k in range(6)], BEAT)
    assert [l["row"] for l in slow] == [0, 1, 0, 1, 0, 1]
    # 1.7 s per line is short, but two rows still give 1.5 s
    sc = two_rows(lines_of(*[1.7] * 8), BEAT)
    assert max(l["row"] for l in sc) == 1 and min(l["lead"] for l in sc) >= layout.MIN_READ


def test_third_row_only_for_the_short_passage():
    sc = two_rows(lines_of(3, 3, 3, 3, 3, 1.2, 3, 3, 3, 3, 3), BEAT)
    assert sum(l["row"] == 2 for l in sc) == 1                      # one line, close to the short one
    assert next(k for k, l in enumerate(sc) if l["row"] == 2) in (4, 5, 6)
    assert min(l["lead"] for l in sc) >= layout.MIN_READ
    third = next(l for l in sc if l["row"] == 2)
    assert third["hide"] - third["end"] <= 0.3                      # and it goes at once


def test_no_line_appears_too_early_except_after_a_rest():
    sc = two_rows(lines_of(3, 9, 3, 1.2, 9, 3, 9, 3), BEAT)
    assert max(l["lead"] for l in sc[2:]) <= layout.MAX_LEAD + 1e-9
    assert sc[0]["show"] == sc[1]["show"]
    for a, b in zip(sc, sc[1:]):
        assert a["show"] <= b["show"]                               # never before the line sung first


def test_split_leaves_time_to_read_the_next_line():
    """A short first part would leave the second one hardly any notice in two rows."""
    ls = [seq("Hold on to me", 10.0, 0.6),
          seq("But it's the wrongs that make the words come to life", 12.4, 0.3),
          seq("Who does he think he is", 16.0, 0.5)]
    sc = two_rows(ls, BEAT)
    assert max(l["row"] for l in sc) == 1 and min(l["lead"] for l in sc) >= layout.MIN_READ


def test_a_phrase_sung_twice_in_a_line_is_not_torn():
    t = "'Cause you know I'm here for you, I'm here for you"
    for step in (0.12, 0.18, 0.25, 0.35, 0.5):
        sc = two_rows([seq("Just stay strong", 10.0, 0.6), seq(t, 11.8, step),
                            seq("Nothing you could do", 11.8 + 11 * step, step)], BEAT)
        assert [l["text"] for l in sc][1:3] == ["'Cause you know I'm here for you", "I'm here for you"]


def test_a_row_is_handed_over_at_once():
    sc = two_rows(lines_of(2, 2, 2, 2), BEAT)
    for a, b in zip(sc, sc[2:]):
        assert b["show"] == a["hide"] and 0 <= a["hide"] - a["end"] <= 0.05 + 1e-9
    ass = subs.build_rows(sc, BEAT, ("a", "b", ""), FakeMetrics())
    out = [int(x) / 1000 for x in re.findall(r"Dialogue: 2,.*?\\fad\(\d+,(\d+)\)", ass)]
    # the wipe leads the voice by EARLY, so the line is complete before it starts to fade
    assert all(l["hide"] - f >= l["end"] - subs.EARLY for l, f in zip(sc, out))


@pytest.mark.parametrize("step", [0.12, 0.2, 0.35, 0.6])
def test_rows_never_overlap_and_are_read_downwards(step):
    words = ["go on", "one more time for me", "stay", "hold on to me tonight", "run away", "we are here"]
    ls, t = [], 10.0
    for k in range(40):
        ls.append(seq(words[k * k % 7 % 6], t, step)); t = ls[-1]["words"][-1]["end"] + (4.0 if k == 20 else 0.05)
    sc = two_rows(ls, BEAT)
    for a, b in zip(sc, sc[1:]):
        assert b["row"] == a["row"] + 1 or b["row"] == 0
    for i, a in enumerate(sc):
        assert a["show"] <= a["start"] and a["hide"] >= a["end"]
        for b in sc[i + 1:]:
            assert a["row"] != b["row"] or a["hide"] <= b["show"] + 1e-9


def test_double_quotes_are_not_shown_but_apostrophes_are():
    ls = [seq('Hear me when I say, "I believe', 10.0), seq("nothing's gonna change \u201cmy\u201d destiny", 13.0),
          seq("'cause it will work out perfectly\"", 16.0),
          {"words": [['"', 19.0, 19.0], ["Who", 19.0, 19.3], ["is", 19.3, 19.6], ["\u00abhe\u00bb?", 19.6, 20.0], ['"', 20.0, 20.0]]}]
    sc = two_rows(ls, BEAT)
    shown = " / ".join(l["text"] for l in sc)
    assert shown == ("Hear me when I say, I believe / Nothing's gonna change my destiny / "
                     "'Cause it will work out perfectly / Who is he?")
    for l in sc:                                   # the wiped syllables spell the same text
        assert " ".join("".join(t for t, _, _ in w["syl"]) for w in l["words"]) == l["text"]


def test_a_quote_still_marks_a_phrase_boundary():
    ws = layout.words_of(seq('She said "come over" and left', 10.0))
    assert [w["w"] for w in ws if w["open"]] == ["come"] and [w["w"] for w in ws if w["close"]] == ["over"]


def test_echo_is_not_torn_apart():
    # sung slowly with a held first "fun": the line fits, so it stays whole
    t = "He is a killer just for fun, fun, fun, fun"
    assert texts(seq(t, 10.0, 0.5, gaps={7: 0.3})) == [t]
    # this one is too wide: cut at the clause, not inside the echo
    assert texts(seq("He's got no conscience, he got none, none, none, none", 10.0, 0.5, gaps={7: 0.3})) == [
        "He's got no conscience", "He got none, none, none, none"]


def test_a_pause_does_not_leave_one_word_alone():
    def held(pause):                               # "little" is held, then a pause, then a held last word
        head = [(w, 10.0 + 0.6 * k, 10.55 + 0.6 * k) for k, w in enumerate("Maybe the singer grew a".split())]
        return line(*head, ("little", 13.0, 14.4), ("older", 14.4 + pause, 17.1 + pause))
    assert texts(held(0.85)) == ["Maybe the singer grew a little older"]
    assert texts(held(2.5)) == ["Maybe the singer grew a little", "Older"]      # a real rest (FORCE_REST) does


def test_no_break_inside_a_phrase_when_only_width_forces_it():
    assert texts(seq("Whatever's meant to be will work out perfectly", 10.0, 0.4)) == [
        "Whatever's meant to be", "Will work out perfectly"]


def test_other_alphabets():
    assert layout.key("\u0427\u0430\u0441\u0430\u0445,") == "\u0447\u0430\u0441\u0430\u0445"
    # a name stays capitalised (every Cyrillic word used to count as "also seen in lower case")
    assert texts(seq("\u043f\u043e\u0437\u043e\u0432\u0438 \u041c\u0430\u0440\u0438\u044e", 10.0, 0.6)) == ["\u041f\u043e\u0437\u043e\u0432\u0438 \u041c\u0430\u0440\u0438\u044e"]


class FakeMetrics:
    family, bold = "Fake", 0

    def width(self, s):
        return 40.0 * len(s)


def scales(screen):
    ass = subs.build_rows(screen, BEAT, ("a", "b", ""), FakeMetrics())
    return [int(x) for x in re.findall(r"Dialogue: 2,.*?\\fscx(\d+)", ass)]


def test_one_font_size_for_the_whole_song():
    m = FakeMetrics()
    ls = [seq("Before it's too late, this could all disappear", 10.0, 0.4), seq("Stay strong", 16.0, 0.4)]
    assert set(scales(two_rows(ls, BEAT, width=lambda t: m.width(t) / subs.MAXW))) == {100}
    # one word a bit wider than the screen shrinks every row alike; an extreme one only itself
    def song(n):
        return two_rows([seq("a" * n, 10.0, 2.0), seq("Stay strong", 13.0, 0.4)], BEAT,
                             width=lambda t: m.width(t) / subs.MAXW)
    assert scales(song(45)) == [91, 91]
    assert scales(song(82)) == [50, 80]


# ---- the ball ------------------------------------------------------------------------------------
def ball_events(ass):
    """[(t0, t1, y, opacity at the start, (fade-out start, end) or None)] of the bouncing ball."""
    sec = lambda x: sum(float(v) * k for v, k in zip(x.split(":"), (3600, 60, 1)))  # noqa: E731
    out = []
    for m in re.finditer(r"Dialogue: 6,([^,]+),([^,]+),.*?\\pos\([\d.]+,([\d.]+)\)([^}]*)", ass):
        head, _, ramp = m[4].partition("\\t(")
        a = re.search(r"\\1a&H(..)&", head)
        t0 = sec(m[1])
        gone = [t0 + int(x) / 1000 for x in ramp.split(",")[:2]] if ramp else None
        out.append((t0, sec(m[2]), float(m[3]), 1 - int(a[1], 16) / 255 if a else 1.0, gone))
    return out


def ball_on(*durations, gaps=()):
    ls, t = [], 10.0
    for k, d in enumerate(durations):
        ls.append(seq("Just stay strong", t, d / 3)); t += d + dict(gaps).get(k, 0.0)
    sc = two_rows(ls, BEAT)
    return sc, ball_events(subs.build_rows(sc, BEAT, ("a", "b", ""), FakeMetrics()))


@pytest.mark.parametrize("durations", [(2, 2, 2, 2, 2), (3, 3, 3, 1.2, 3, 3)])      # two rows; with a third one
def test_ball_never_covers_a_line_it_flies_across(durations):
    sc, ball = ball_on(*durations)
    near = [(t0, y, o) for t0, t1, y, o, _ in ball for l in sc
            if l["show"] <= (t0 + t1) / 2 < l["hide"] and abs(y - subs.ROW_Y[l["row"]]) <= subs.BALL_NEAR]
    assert near and all(o == 0 for _, _, o in near)
    # it is fully there whenever a syllable starts
    for l in sc:
        for w in l["words"]:
            t = w["s"] - subs.EARLY
            assert any(t0 - 0.006 <= t < t1 and o == 1 and not (g and g[0] <= t) for t0, t1, _, o, g in ball)


def test_ball_goes_with_its_line_and_returns_with_the_next_jump():
    sc, ball = ball_on(2, 2, 2, 2, gaps={1: 2.5})        # line 1 is cleared long before line 2 starts
    gone, nxt = sc[1]["hide"], sc[2]["start"] - subs.EARLY
    rest = [e for e in ball if e[0] < gone and e[1] > gone + 0.5]
    assert len(rest) == 1 and rest[0][3] == 1
    assert rest[0][4] == pytest.approx([gone, gone + subs.BALL_FADE], abs=0.011)
    jump = [e for e in ball if rest[0][1] - 1e-6 <= e[0] < nxt - 0.02]
    assert jump[0][3] < 0.3 and jump[0][3] < jump[1][3] < jump[2][3]      # back in 0.15 s; then it crosses row 0
    assert jump[-1][3] == 1 and jump[0][0] == pytest.approx(nxt - subs.HOP_MAX, abs=0.02)


def test_ball_keeps_waiting_on_a_line_that_is_still_shown():
    sc, ball = ball_on(2, 2, 2, gaps={0: 0.35})
    assert all(g is None for *_, g in ball if g is None or g[0] < sc[0]["hide"])
    waiting = [e for e in ball if e[1] - e[0] > 0.06 and e[1] <= sc[0]["hide"]]
    assert waiting and all(e[3] == 1 for e in waiting)


# ---- the scrolling window ------------------------------------------------------------------------
def scrolling(sung, beat, **kw):
    return layout.layout(sung, beat, motion="scroll", **kw)


def song():
    """Back-to-back lines, a held last syllable, a very short line, a 4 s and a 12 s rest."""
    ls, t = [], 10.0
    for text, dur, rest in [("Keep holding on", 5.0, 0.0), ("We will make it", 1.6, 0.0), ("We'll make it through", 1.3, 0.1),
                            ("Just stay strong", 5.0, 0.4), ("Here for you", 0.7, 0.0), ("Say the word", 1.3, 4.0),
                            ("And I will come", 3.0, 0.3), ("Never far away", 2.0, 12.0), ("So far away", 3.0, 0.2),
                            ("Wish you were here", 2.0, 0.0), ("Keep holding on", 3.0, 0.0)]:
        ls.append(seq(text, t, dur / len(text.split()))); t += dur + rest
    return ls


class LineMetrics(FakeMetrics):
    fs = subs.FS_LINES


def pieces(ass):
    """[(t0, t1, y0, y1, opacity0, opacity1, text)] of every lyric event."""
    sec = lambda x: sum(float(v) * k for v, k in zip(x.split(":"), (3600, 60, 1)))  # noqa: E731
    out = []
    for m in re.finditer(r"Dialogue: 2,([^,]+),([^,]+),K,,0,0,0,,\{([^}]*)\}(.*)", ass):
        p, q = re.search(r"\\pos\([\d.]+,([\d.-]+)\)", m[3]), re.search(r"\\move\([\d.]+,([\d.-]+),[\d.]+,([\d.-]+)\)", m[3])
        y = (float(p[1]),) * 2 if p else (float(q[1]), float(q[2]))
        o = [1 - int(x, 16) / 255 for x in re.findall(r"\\alpha&H(..)&", m[3])] or [1]
        out.append((sec(m[1]), sec(m[2]), *y, o[0], o[-1], re.sub(r"\{[^}]*\}", "", m[4])))
    return out


def at(events, t):
    """What is on screen at t: [(y, opacity, text)], top to bottom."""
    now = [e for e in events if e[0] <= t < e[1]]
    mix = lambda a, b, e: a + (b - a) * (t - e[0]) / (e[1] - e[0])  # noqa: E731
    return sorted((mix(e[2], e[3], e), mix(e[4], e[5], e), e[6]) for e in now)


def test_modes():
    sc = layout.layout(song(), BEAT)
    assert layout.MOTION == "fixed" and all(l["lines"] == 4 and l["motion"] == "fixed" for l in sc)
    assert scrolling(song(), BEAT)[0]["lines"] == 5
    assert layout.layout(song(), BEAT, motion="two") == two_rows(song(), BEAT)
    assert {scrolling(song(), BEAT)[0]["motion"], two_rows(song(), BEAT)[0]["motion"]} == {"scroll", "two"}
    for kw in (dict(lines=5, motion="fixed"), dict(lines=5, motion="two"), dict(motion="sideways")):
        with pytest.raises(ValueError):
            layout.layout(song(), BEAT, **kw)
    assert two_rows(song(), BEAT)[1]["row"] == 1 and scrolling([], BEAT) == []
    with pytest.raises(ValueError):
        scrolling(song(), BEAT, lines=1)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_window_shows_the_sung_line_second_and_the_next_ones_below(n):
    sc = scrolling(song(), BEAT, lines=n)
    ev = pieces(subs.build_rows(sc, BEAT, ("a", "b", ""), LineMetrics()))
    place = [subs.line_y(k, n, subs.FS_LINES) for k in range(n)]
    for k, l in enumerate(sc):
        for t in (l["start"] - subs.EARLY, (l["start"] + l["end"]) / 2):    # in place before it is sung
            now = at(ev, t)
            same = [j for j in range(max(0, k - 1), min(len(sc), k + n - 1)) if sc[j]["section"] == l["section"]]
            if l["end"] - l["start"] < 1 and t > l["start"]:
                continue                                                    # may be scrolling already
            assert [x[2] for x in now] == [sc[j]["text"] for j in same]     # nothing skipped, in order
            assert [x[0] for x in now] == pytest.approx([place[j - k + 1] for j in same], abs=0.5)
            bright = [x[1] for x in now]
            assert bright[same.index(k)] == 1 and sorted(bright)[-2 if len(bright) > 1 else -1] <= (0.7 if len(bright) > 1 else 1)


def test_window_scroll_is_quick_and_only_takes_the_tail_of_a_note():
    sc = scrolling(song(), BEAT)
    for a, b in zip(sc, sc[1:]):
        if not b["move"]:
            assert b["section"] == a["section"] + 1
            continue
        m0, m1 = b["move"]
        assert layout.SCROLL_MIN - 1e-6 <= m1 - m0 <= layout.SCROLL + 1e-6
        assert m1 <= b["start"] - layout.SCROLL_READY + 1e-6
        if b["start"] - a["end"] > layout.SCROLL_WAIT + layout.SCROLL_MIN + layout.SCROLL_READY:
            assert m0 >= a["end"]                                           # a pause: only between the phrases
        else:
            assert m0 >= a["end"] - layout.SCROLL_MIN - layout.SCROLL_READY - 1e-6


def test_window_moves_without_jumps_or_flicker():
    sc = scrolling(song(), BEAT)
    ev = pieces(subs.build_rows(sc, BEAT, ("a", "b", ""), LineMetrics()))
    for a in ev:                                   # each piece begins where the one before it ended
        before = [b for b in ev if b is not a and b[6] == a[6] and abs(b[1] - a[0]) < 0.001 and abs(b[3] - a[2]) < 60]
        assert len(before) <= 1
        for b in before:
            assert b[3] == pytest.approx(a[2], abs=0.2) and b[5] == pytest.approx(a[4], abs=0.01)
    for k in range(int(sc[0]["show"] * 50), int(sc[-1]["end"] * 50)):
        ys = [y for y, _, _ in at(ev, k / 50)]
        assert all(q - p > subs.FS_LINES * 1.05 for p, q in zip(ys, ys[1:]))


def test_wipe_goes_on_across_the_pieces_of_a_scroll():
    syl = [("Keep ", 10.0, 10.5), ("on", 10.7, 11.4)]
    assert subs._wipe(syl, 9.8) == r"{\k20}{\kf50}Keep {\k20}{\kf70}on"
    assert subs._wipe(syl, 11.0) == r"{\k-100}{\kf50}Keep {\k20}{\kf70}on"


def test_screen_clears_only_in_a_long_rest():
    sc = scrolling(song(), BEAT)
    assert [l["section"] for l in sc] == [0] * 8 + [1] * 3 and [l["text"] for l in sc if l["countin"]] == [
        "Keep holding on", "And I will come", "So far away"]
    assert max(l["hide"] for l in sc[:8]) < sc[8]["show"]


def test_every_line_is_shown_early_enough():
    assert min(l["lead"] for l in scrolling(song(), BEAT)) >= 1.5


# ---- the lead-in marker --------------------------------------------------------------------------
def marker_events(ass):
    sec = lambda x: sum(float(v) * k for v, k in zip(x.split(":"), (3600, 60, 1)))  # noqa: E731
    return [(sec(m[1]), sec(m[2]), float(m[3]), float(m[4]), m[5]) for m in re.finditer(
        r"Dialogue: 1,([^,]+),([^,]+),.*?\\move\(([\d.]+),[\d.]+,([\d.]+),[\d.]+\)([^}]*)", ass)]


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("steady", [True, False])
def test_marker_reaches_the_first_word_when_the_singing_starts(n, steady):
    sc = layout.layout(song(), BEAT, lines=n, steady=steady, motion="scroll")
    m = LineMetrics() if n == 5 else FakeMetrics()
    ev = marker_events(subs.build_rows(sc, BEAT, ("a", "b", ""), m))
    first = [l for l in sc if l["countin"]]
    assert len(first) == 3 and [bool(l["cue"]) for l in sc] == [l["countin"] for l in sc]
    assert len(ev) == 6                                                     # the way there, and out behind the word
    for l, way, out in zip(first, ev[::2], ev[1::2]):
        assert abs(way[1] - l["start"]) <= 0.01                             # (40 ms allowed)
        left = 960 - m.width(l["text"]) / 2
        assert way[3] + subs.CUE_W / 2 == pytest.approx(left, abs=0.2) and way[2] < way[3] - 50
        assert out[0] == way[1] and out[2] == way[3] and out[1] - out[0] <= 0.16
        length = way[1] - way[0]
        if steady:
            assert length == pytest.approx(4 * BEAT, abs=0.011) or (n == 2 and length / BEAT == pytest.approx(3, abs=0.02))
            assert way[4].count(f"fscy{subs.CUE_SWELL}") == l["cue"]["beats"] - 1
        else:
            assert l["cue"]["beats"] == 0 and "fscy" not in way[4] and 1 < length <= layout.CUE_TIME + 0.011


def test_marker_is_the_only_count_in():
    for n in (2, 5):
        sc = layout.layout(song(), BEAT, lines=n, motion="scroll")
        ball = ball_events(subs.build_rows(sc, BEAT, ("a", "b", ""), LineMetrics() if n == 5 else FakeMetrics()))
        for l in sc:
            if l["cue"]:
                assert not [e for e in ball if l["cue"]["start"] <= e[0] < l["start"] - subs.EARLY - 0.01 and e[3] > 0]


def test_ball_stays_clear_of_scrolling_lines():
    sc = scrolling(song(), BEAT)
    ass = subs.build_rows(sc, BEAT, ("a", "b", ""), LineMetrics())
    ev, ball = pieces(ass), ball_events(ass)
    for t0, t1, y, o, gone in ball:
        end = min(t1, gone[1]) if gone else t1               # a resting ball: all the time it can be seen
        for t in [(t0 + t1) / 2] if t1 - t0 < 0.06 else [t0 + (end - t0) * q / 20 for q in range(20)]:
            assert o == 0 or all(abs(y - v) > subs.BALL_NEAR for v, _, _ in at(ev, t))


def test_beat_is_steady_only_if_the_parts_agree(tmp_path, monkeypatch):
    import numpy as np
    sr = 11025

    def clicks(period, n):
        a = np.random.default_rng(1).normal(0, 1e-3, n)
        for k in range(int(n / sr / period)):
            i = int(k * period * sr)
            a[i:i + 200] += np.hanning(400)[200:][:len(a[i:i + 200])]
        return a

    even = clicks(0.5, 60 * sr)
    drift = np.concatenate([clicks(p, 10 * sr) for p in (0.36, 0.45, 0.52, 0.6, 0.68, 0.77)])
    for audio, steady in ((even, True), (drift, False)):
        monkeypatch.setattr(tempo, "load_mono", lambda path, rate, audio=audio: audio)
        beat, ok = tempo.estimate(tmp_path)
        assert ok is steady
    monkeypatch.setattr(tempo, "load_mono", lambda path, rate: even)
    assert tempo.beat_period(tmp_path) == pytest.approx(0.5, abs=0.01)


# ---- four fixed rows -----------------------------------------------------------------------------
def fixed(sung=None):
    sc = layout.layout(sung or song(), BEAT, motion="fixed")
    return sc, subs.build_rows(sc, BEAT, ("a", "b", ""), LineMetrics())


def test_fixed_rows_never_move_a_line():
    sc, ass = fixed()
    ev = pieces(ass)
    assert len(ev) == len(sc) and ass.count("Dialogue: 2,") == len(sc)         # one event per line ...
    lyrics = [x for x in ass.splitlines() if x.startswith("Dialogue: 2,")]
    assert not [x for x in lyrics if "\\move" in x or "\\t(" in x]              # ... that only fades
    ys = [subs.fixed_y(k) for k in range(4)]
    assert sum(ys) / 4 == 540
    assert [e[2] for e in sorted(ev)] == [ys[l["row"]] for l in sc]
    assert [e[6] for e in sorted(ev)] == [l["text"] for l in sc]


def test_fixed_rows_are_replaced_as_in_the_reference():
    sc, _ = fixed()
    for s in {l["section"] for l in sc}:
        L = [l for l in sc if l["section"] == s]
        assert [l["row"] for l in L] == [k % 4 for k in range(len(L))]
        assert [l["wrap"] for l in L] == [k > 0 and k % 4 == 0 for k in range(len(L))]
        assert {l["show"] for l in L[:4]} == {L[0]["show"]}                   # the first page comes whole
        assert L[0]["start"] - L[0]["show"] == pytest.approx(4.0)
        for n in range(1, len(L)):
            assert L[n - 1]["hide"] == pytest.approx(L[n]["end"])             # sung: the one before it is gone
            if n + 3 < len(L) and n >= 1:
                assert L[n + 3]["show"] == pytest.approx(L[n]["end"] + layout.FIXED_GAP)
    for i, a in enumerate(sc):
        assert a["show"] <= a["start"] and a["hide"] >= a["end"]
        assert all(a["row"] != b["row"] or a["hide"] <= b["show"] for b in sc[i + 1:])
    assert sc[7]["hide"] < sc[8]["show"] and [l["section"] for l in sc] == [0] * 8 + [1] * 3


def test_fixed_rows_marker():
    ls = [seq("Keep holding on", 10.0, 0.5), seq("Just stay strong", 13.4, 0.5), seq("Here for you", 17.0, 0.5),
          seq("Say the word", 25.0, 0.5)]                                    # rests of 1.9, 2.1 and 6.5 s
    sc, ass = fixed(ls)
    assert [bool(l["cue"]) for l in sc] == [True, False, True, True]
    ev = marker_events(ass)
    assert len(ev) == 6
    for l, way, out in zip([l for l in sc if l["cue"]], ev[::2], ev[1::2]):
        assert abs(way[1] - l["start"]) <= 0.01 and 0.9 <= way[1] - way[0] <= 1.0
        assert way[3] + subs.CUE_W / 2 == pytest.approx(l["_left"], abs=0.2)
        assert way[3] - way[2] == pytest.approx(subs.FIXED_CUE_TRAVEL, abs=0.2) and "fscy" not in way[4]
        assert out[0] == way[1] and out[2] == way[3] and out[3] > out[2]      # on behind the first letter
    assert sc[2]["hide"] - sc[2]["end"] < 0.6 and sc[3]["start"] - sc[3]["show"] == pytest.approx(4.0)


def lane(sc, ass):
    """[(t0, t1, x0, y0, x1, y1, opacity0, opacity1)] of the ball."""
    sec = lambda x: sum(float(v) * k for v, k in zip(x.split(":"), (3600, 60, 1)))  # noqa: E731
    out = []
    for m in re.finditer(r"Dialogue: 6,([^,]+),([^,]+),.*?\\move\(([^)]*)\)([^}]*)", ass):
        o = [1 - int(a, 16) / 255 for a in re.findall(r"\\1a&H(..)&", m[4])]
        out.append((sec(m[1]), sec(m[2]), *map(float, m[3].split(",")), o[0], o[-1]))
    return out


def test_fixed_rows_ball_stays_in_its_lane():
    sc, ass = fixed()
    ball = lane(sc, ass)
    assert len(ball) > 100
    for t0, t1, x0, y0, x1, y1, o0, o1 in ball:
        if o0 == o1 == 0:
            continue
        for l in sc:
            if l["show"] < t1 and l["hide"] > t0:
                for y in (y0, y1):                 # above the ink of a line, or below it
                    assert y + subs.LANE_R <= l["_y"] - subs.INK_TOP or y - subs.LANE_R >= l["_y"] + subs.INK_BOTTOM


def test_fixed_rows_ball_lands_on_every_syllable_and_does_not_fly_between_lines():
    sc, ass = fixed()
    ball = lane(sc, ass)
    for l in sc:
        for k, ((_, a, _), x) in enumerate(zip(l["_syl"], l["_cx"])):
            t = l["start"] if l["cue"] and not k else a
            hit = [p for p in ball if abs(p[0] - t) < 0.011]
            assert hit and hit[0][6] == 1 and l["_y"] - 60 < hit[0][3] < l["_y"] - 40
            assert l["cue"] and not k or abs(hit[0][2] - x) < 0.1
    for a, b in zip(ball, ball[1:]):
        assert b[0] >= a[1] - 0.011                                          # one ball
        if abs(a[4] - b[2]) > 0.2 or abs(a[5] - b[3]) > 0.2:                 # it is somewhere else: unseen
            assert a[7] == 0 and b[6] == 0


def test_ball_rides_in_on_the_marker_and_goes_on_from_there():
    sc, ass = fixed()
    ball, bar = lane(sc, ass), marker_events(ass)
    for l, (t0, t1, x0, x1, _) in zip([l for l in sc if l["cue"]], bar[::2]):
        ride = [p for p in ball if p[0] >= t0 - 0.006 and p[1] <= t1 + 0.006]
        for p in ride:
            for t, x in ((p[0], p[2]), (p[1], p[4])):
                assert abs(x0 + (x1 - x0) * (t - t0) / (t1 - t0) - x) < 3          # centisecond rounding
        ys = [p[3] for p in ride]
        assert sum(b < a and b <= c for a, b, c in zip(ys, ys[1:], ys[2:])) == subs.CUE_HOPS
        assert abs(ride[-1][1] - l["start"]) < 0.011 and ride[-1][7] == 1
        after = next(p for p in ball if p[0] >= t1 - 0.006)                  # no jump, no second ball
        assert after[0] == ride[-1][1] and after[2:4] == ride[-1][4:6]


def test_wraps_are_moved_out_of_a_sung_line():
    """Lines 4 and 5 on the screen would be the two halves of one sung line."""
    words = ["Up on the hill tonight, we will be waiting", "Down by the river side", "Someone is singing",
             "There is no other way when it comes to the truth of it", "Here for you", "Over the water"]
    ls, t = [], 10.0
    for w in words:
        ls.append(seq(w, t, 0.3)); t = ls[-1]["words"][-1]["end"] + 0.1
    plain = layout.segment(ls, BEAT)
    assert plain[4]["src_line"] == plain[3]["src_line"]
    sc = layout.layout(ls, BEAT)
    assert all(a["src_line"] != b["src_line"] for a, b in zip(sc, sc[1:]) if b["wrap"])
    said = lambda x: [w for l in x for w in re.findall(r"[a-z']+", l["text"].lower())]  # noqa: E731
    assert said(sc) == said(plain)


def test_accented_capitals_lift_the_ball():
    sc, ass = fixed([seq("\u0401\u043b\u043a\u0430 \u0438 \u0441\u043d\u0435\u0433", 10.0, 0.5)])
    assert max(p[3] for p in lane(sc, ass)) + subs.LANE_R <= sc[0]["_y"] - subs.INK_TOP_ACCENT


def test_lead_in_ball_bounces_on_the_beat_and_lands_on_the_word():
    for bpm in (56, 78, 110, 155, 200, 214):
        gap = 60 / bpm
        beats = [0.1 + gap * k for k in range(60)]
        for off in range(20):                                                # from on the beat to just before the next
            start = 0.1 + gap * (20 + off / 20) + 1e-9
            *on, last = layout.bounces(start, 0.0, beats)
            assert last == start and len(on) == layout.CUE_HOPS
            assert all(min(abs(t - b) for b in beats) < 1e-6 for t in on)
            step = on[1] - on[0]
            assert step >= layout.CUE_HOP_MIN - 1e-6 and on[2] - on[1] == pytest.approx(step)
            assert step == pytest.approx(gap if bpm <= 200 else 2 * gap)
            assert max(layout.CUE_LAST_MIN, step / 2) - 1e-6 <= start - on[-1] <= 1.85 * step


def test_lead_in_without_usable_beats():
    beats = [0.5 * k for k in range(20)]
    assert layout.bounces(5.2, 4.0, beats) == [4.0, 4.5, 5.2]                # less room: fewer bounces
    assert layout.bounces(5.2, 4.2, beats) is None                           # no room for two beats
    assert layout.bounces(5.2, 0.0, ()) is None
    assert layout.bounces(14.0, 0.0, beats) is None                          # the beats stopped long before


def test_ball_and_marker_with_beats():
    ls = [seq("Silver river runs", 10.0, 0.5), seq("Paper lanterns glow", 14.0, 0.5), seq("Say the word", 25.2, 0.5)]
    beats = [0.387 * k for k in range(80)]
    sc = layout.layout(ls, BEAT, beats=beats)
    plain = layout.layout(ls, BEAT)
    assert [(l["show"], l["hide"], l["words"]) for l in sc] == [(l["show"], l["hide"], l["words"]) for l in plain]
    ass = subs.build_rows(sc, BEAT, ("a", "b", ""), FakeMetrics())
    ball, bar = lane(sc, ass), marker_events(ass)
    for l, (t0, t1, *_) in zip([l for l in sc if l["cue"]], bar[::2]):
        lands = l["cue"]["lands"]
        assert abs(t0 - lands[0]) < 0.011 and abs(t1 - l["start"]) < 0.011
        ride = [p for p in ball if p[0] >= t0 - 0.006 and p[1] <= t1 + 0.006]
        low = max(p[3] for p in ride)
        down = [ride[0][0]] + [a[1] for a, b in zip(ride, ride[1:] + [None]) if low - a[5] < 0.1 and (not b or b[5] < a[5])]
        assert all(p[7] == 1 for p in ride if p[1] >= lands[1] - 0.011)      # it can be seen on every beat
        assert len(down) == len(lands) and max(abs(a - b) for a, b in zip(down, lands)) < 0.011
    for a, b in zip(ball, ball[1:]):
        assert b[0] >= a[1] - 0.011                                          # one ball
