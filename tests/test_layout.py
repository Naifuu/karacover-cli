import re

import pytest

from karacover import layout, subs

BEAT = 0.56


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
    sc = layout.layout([seq("You're not alone, together we stand", 10.0, 0.6)], BEAT)
    assert [l["text"] for l in sc] == ["You're not alone, together we stand"]


def test_long_line_split_at_comma_not_function_word():
    sc = layout.layout([seq("'Cause you know we'll make it through, we'll make it through", 10.0, 0.25)], BEAT)
    assert [l["text"] for l in sc] == ["'Cause you know we'll make it through", "We'll make it through"]


def test_sung_line_breaks_are_kept():
    sc = layout.layout([seq("Yeah yeah", 10.0, 0.9), seq("Keep holding on", 12.0, 1.5)], BEAT)
    assert [l["text"] for l in sc] == ["Yeah yeah", "Keep holding on"]


def test_rest_inside_line_forces_split():
    sc = layout.layout([seq("I'll fight and defend yeah, yeah", 10.0, 0.4, gaps={4: 2.5})], BEAT)
    assert [l["text"] for l in sc] == ["I'll fight and defend", "Yeah, yeah"]


def test_syllables_carried_and_rows_alternate_with_preview():
    ls = [line(("To", 10.0, 10.3), ("gether", 10.3, 10.9, [("geth", 10.3, 10.6), ("er", 10.6, 10.9)]),
               ("we", 10.9, 11.2), ("stand", 11.2, 12.0)),
          seq("I'll be by your side", 12.2, 0.4),
          seq("I'll take your hand", 14.4, 0.4),
          seq("When it gets cold", 16.4, 0.4)]
    sc = layout.layout(ls, BEAT)
    assert sc[0]["words"][1]["syl"] == [("geth", 10.3, 10.6), ("er", 10.6, 10.9)]
    assert [l["row"] for l in sc] == [0, 1, 0, 1]
    assert sc[0]["show"] == sc[1]["show"] and sc[0]["countin"] and not sc[1]["countin"]
    for k in range(2, 4):  # line k takes line k-2's row once that one is sung, before it is needed
        assert abs(sc[k]["show"] - (sc[k - 2]["end"] + layout.SLOT_FREE)) < 1e-9
        assert sc[k]["show"] <= sc[k]["start"] - layout.MIN_LEAD
        assert sc[k - 2]["hide"] == sc[k]["show"]


def test_long_rest_starts_new_block_with_countin():
    sc = layout.layout([seq("So keep holding on", 10.0, 0.5), seq("So far away, I wish you were here", 17.0, 0.4)],
                       BEAT)
    assert sc[1]["countin"] and sc[1]["block"] == 1 and sc[1]["row"] == 0
    assert abs(sc[0]["hide"] - (sc[0]["end"] + layout.LINGER)) < 1e-9
    assert sc[1]["show"] >= sc[0]["hide"]


def test_old_list_word_form_accepted():
    sc = layout.layout([{"text": "Just stay strong", "words": [["Just", 1.0, 2.0], ["stay", 2.0, 3.5],
                                                                ["strong", 3.5, 5.0]]}], BEAT)
    assert sc[0]["text"] == "Just stay strong" and sc[0]["words"][2]["syl"] == [("strong", 3.5, 5.0)]


def test_shown_syllables_follow_aligner_split_and_keep_timing():
    sc = layout.layout([line(("Keep", 1.0, 2.0), ("holding", 2.0, 4.0, [("hold", 2.0, 3.0), ("ing", 3.0, 4.0)]),
                             ("on", 4.0, 5.0)),
                        line(("perfectly\"", 6.0, 7.5, [("per", 6.0, 6.5), ("fect", 6.5, 7.0), ("ly\"", 7.0, 7.5)])),
                        line(("destiny", 8.0, 9.0, [("des", 8.0, 8.4), ("tiny", 8.4, 9.0)]))], BEAT)
    assert sc[0]["words"][1]["syl"] == [("hol", 2.0, 3.0), ("ding", 3.0, 4.0)]
    assert [t for t, _, _ in sc[1]["words"][0]["syl"]] == ["Per", "fect", "ly"]   # quote mark not shown
    # split() gives 3 syllables for destiny, the timing has 2: the timed split is kept
    assert [t for t, _, _ in sc[2]["words"][0]["syl"]] == ["Des", "tiny"]


# ---- the classes of defects seen on real songs --------------------------------------------------
def texts(*lines, **kw):
    return [l["text"] for l in layout.layout(list(lines), BEAT, **kw)]


def test_every_row_fits_measured_width():
    ls = [seq("There's no other way when it comes to the truth", 10.0, 0.3),        # 47 letters: too wide
          seq("I will still fill it till I will fill it still", 30.0, 0.3)]         # 46 narrow ones: fits
    sc = layout.layout(ls, BEAT)
    assert [l["text"] for l in sc] == ["There's no other way", "When it comes to the truth",
                                       "I will still fill it till I will fill it still"]
    assert all(layout.approx_width(l["text"]) <= 1 for l in sc)
    # the caller's font decides: with letters twice as wide, the second line is split too
    sc = layout.layout(ls, BEAT, width=lambda t: 2 * layout.approx_width(t))
    assert len(sc) > 3 and all(2 * layout.approx_width(l["text"]) <= 1 for l in sc)


def test_near_repeats_split_alike():
    a = "'Cause you know I'm here for you, here for you"
    b = "'Cause you know I'm here for you, I'm here for you"
    assert texts(seq(a, 10.0, 0.25), seq(b, 20.0, 0.25)) == [
        "'Cause you know I'm here for you", "Here for you", "'Cause you know I'm here for you", "I'm here for you"]


def test_equal_lines_split_alike_despite_different_pauses():
    t = "Maybe the river is running slow, maybe the night is over"
    sc = layout.layout([seq(t, 10.0, 0.3, gaps={3: 0.9}), seq(t, 30.0, 0.3), seq(t, 50.0, 0.3, gaps={8: 0.9})], BEAT)
    per_line = [[l["text"] for l in sc if l["src_line"] == k] for k in range(3)]
    assert per_line[0] == per_line[1] == per_line[2] and len(per_line[0]) == 2


@pytest.mark.parametrize("phrase", ["you know", "my friend", "believe me"])
def test_phrase_between_commas_stays_on_the_same_side(phrase):
    """'..., you know, I'll take' and '..., you know, I won't' are built alike."""
    sc = layout.layout([seq(f"I'll be by your side, {phrase}, I'll take your hand", 10.0, 0.3),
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
    sc = layout.layout(ls, BEAT)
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
    slow = layout.layout([seq("Up on a lonely hill", 10.0 + 4 * k, 0.6) for k in range(6)], BEAT)
    assert [l["row"] for l in slow] == [0, 1, 0, 1, 0, 1]
    # 1.7 s per line is short, but two rows still give 1.5 s
    sc = layout.layout(lines_of(*[1.7] * 8), BEAT)
    assert max(l["row"] for l in sc) == 1 and min(l["lead"] for l in sc) >= layout.MIN_READ


def test_third_row_only_for_the_short_passage():
    sc = layout.layout(lines_of(3, 3, 3, 3, 3, 1.2, 3, 3, 3, 3, 3), BEAT)
    assert sum(l["row"] == 2 for l in sc) == 1                      # one line, close to the short one
    assert next(k for k, l in enumerate(sc) if l["row"] == 2) in (4, 5, 6)
    assert min(l["lead"] for l in sc) >= layout.MIN_READ
    third = next(l for l in sc if l["row"] == 2)
    assert third["hide"] - third["end"] <= 0.3                      # and it goes at once


def test_no_line_appears_too_early_except_after_a_rest():
    sc = layout.layout(lines_of(3, 9, 3, 1.2, 9, 3, 9, 3), BEAT)
    assert max(l["lead"] for l in sc[2:]) <= layout.MAX_LEAD + 1e-9
    assert sc[0]["show"] == sc[1]["show"]
    for a, b in zip(sc, sc[1:]):
        assert a["show"] <= b["show"]                               # never before the line sung first


def test_split_leaves_time_to_read_the_next_line():
    """A short first part would leave the second one hardly any notice in two rows."""
    ls = [seq("Hold on to me", 10.0, 0.6),
          seq("But it's the wrongs that make the words come to life", 12.4, 0.3),
          seq("Who does he think he is", 16.0, 0.5)]
    sc = layout.layout(ls, BEAT)
    assert max(l["row"] for l in sc) == 1 and min(l["lead"] for l in sc) >= layout.MIN_READ


def test_a_phrase_sung_twice_in_a_line_is_not_torn():
    t = "'Cause you know I'm here for you, I'm here for you"
    for step in (0.12, 0.18, 0.25, 0.35, 0.5):
        sc = layout.layout([seq("Just stay strong", 10.0, 0.6), seq(t, 11.8, step),
                            seq("Nothing you could do", 11.8 + 11 * step, step)], BEAT)
        assert [l["text"] for l in sc][1:3] == ["'Cause you know I'm here for you", "I'm here for you"]


def test_a_row_is_handed_over_at_once():
    sc = layout.layout(lines_of(2, 2, 2, 2), BEAT)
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
    sc = layout.layout(ls, BEAT)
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
    sc = layout.layout(ls, BEAT)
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
    assert set(scales(layout.layout(ls, BEAT, width=lambda t: m.width(t) / subs.MAXW))) == {100}
    # one word a bit wider than the screen shrinks every row alike; an extreme one only itself
    def song(n):
        return layout.layout([seq("a" * n, 10.0, 2.0), seq("Stay strong", 13.0, 0.4)], BEAT,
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
    sc = layout.layout(ls, BEAT)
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
