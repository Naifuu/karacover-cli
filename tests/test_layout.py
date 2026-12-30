from karacover import layout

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
    assert [t for t, _, _ in sc[1]["words"][0]["syl"]] == ["Per", "fect", "ly\""]
    # split() gives 3 syllables for destiny, the timing has 2: the timed split is kept
    assert [t for t, _, _ in sc[2]["words"][0]["syl"]] == ["Des", "tiny"]
