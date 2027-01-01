"""What Jev is asked and what follows from the answers. The song is made up. No network."""
import json

import pytest

from karacover import context, heard, jev, standard, video, words

LYRICS = """Paper boats are sailing down the river
Carry all my letters to the sea
Morning light is falling on the water
Bring an answer back to me

Paper boats are sailing down the river
Carry all my letters home again
(home again)
Silver rain is singing on the rooftop
Nobody will find them in the end
"""
LINES = [l for l in LYRICS.splitlines() if l and not l.startswith("(")]


def six(*different):
    """Six transcripts of the song; different: {line number: text or None} for the first ones."""
    out = {}
    for k, name in enumerate(context.NAMES):
        change = different[k] if k < len(different) else {}
        words = []
        for n, line in enumerate(LINES):
            text = change.get(n, line)
            words += [{"w": w, "s": round(10 + 4 * n + .4 * i, 2), "e": round(10.35 + 4 * n + .4 * i, 2), "p": .95}
                      for i, w in enumerate((text or "").split())]
        out[name] = words
    return out


def measured(transcripts, text=LYRICS):
    """As words.measure(), without sound."""
    draft = standard.follow(text, heard.merge(transcripts))
    words = [{"id": "", "w": w["w"], "line": li, "s": w["t"][0] if w["t"] else 0.0, "t": w["t"] or [0, 0]}
             for li, l in enumerate(draft["lines"]) for w in l["words"]]
    for i, w in enumerate(words):
        w["id"] = f"w{i}"
    return {"draft": {"lines": draft["lines"]}, "evidence": {"words": words, "extra": [], "transcripts": transcripts}}


def laid_out(m, its=(), text=LYRICS):
    return context.Song(m, list(its), m["draft"]["lines"], text, {"title": "A test", "kind": "live"},
                        words.places(m["draft"], m["evidence"]))


def song(transcripts, text=LYRICS):
    return laid_out(measured(transcripts, text), text=text)


# ---- the request
def test_every_heard_word_is_in_exactly_one_place():
    T = six({1: "Carry on my ladders to the sea"}, {3: "Bring an answer"}, {2: None})
    s = song(T)
    for k, words in T.items():
        assert sorted(w["s"] for p in s.places for w in p["six"][k]) == sorted(w["s"] for w in words)


def test_quoted_lines_are_whole_numbered_lines():
    s = song(six(*[{1: "Carry on my ladders to the sea"}] * 4, {6: None}))
    numbered = {f"{n}. {l}" for n, l in enumerate((l for l in LYRICS.splitlines() if l), 1)}
    assert set(s.state()["published_lyrics"]) == numbered
    for i, what in s.asked().values():
        q, options = s.question(i, what, 0)
        about = q["instructions"]
        for field in ("published_line", "published_line_placed_here", "line_before", "line_after"):
            assert about.get(field, "(") in numbered or about.get(field, "(").startswith("(")
        assert set(q["criteria"]) == set(options) and len(options) > 1


def test_no_words_can_be_chosen_everywhere():
    s = song(six(*[{1: "Carry on my ladders to the sea", 3: "Bring an"}] * 4, {6: None}))
    asked = s.asked()
    assert {i for i, what in asked.values() if what == "kind"} == set(range(len(s.places)))
    for i, what in asked.values():
        q, options = s.question(i, what, 0)
        if what == "kind":
            assert set(q["criteria"]) == {"the song", "talk and the song", "talk", "no words"}
        elif what is None or what[0] < what[1]:
            assert () in options.values()


def test_the_request_does_not_advise():
    """Both reasons of a difference are given, and no sentence favours a side."""
    text = json.dumps([context.ABOUT, context.CHOOSE, context.KINDS]).lower()
    assert not [w for w in ("usually", "starting point", "keep it", "seldom", "proves", "prefer", "trust") if w in text]
    assert all(len(reasons) == 2 for reasons in context.ABOUT["what_a_difference_can_mean"].values())


def test_another_spelling_is_no_other_text():
    s = song(six(*[{2: "Morning light is fallin on the water"}] * 6))
    assert [set(what[2]) for _, what in s.asked().values() if what != "kind"] == [{("falling",), ()}]
    assert context.same_spoken(["black", "top"], ["blacktop"]) and not context.same_spoken(["can"], ["could"])


def test_line_without_a_place_is_its_own_question():
    """The draft lost a line that the transcripts heard: one question about the line, not about its words."""
    T = six({3: None})
    draft = standard.follow(LYRICS, next(iter(T.values())))  # from one transcript only
    m = {"draft": {"lines": draft["lines"]}, "evidence": {"words": [], "extra": [], "transcripts": T}}
    s = laid_out(m)
    i = next(i for i, p in enumerate(s.places) if not p["words"] and any(p["six"].values()))
    q, options = s.question(i, None, 0)
    assert "Is something sung at" in q["instructions"]["question"]
    assert "between line 3 and line 5" in q["instructions"]["question"]
    assert ("bring", "an", "answer", "back", "to", "me") in options.values()


def test_skipped_line_is_explained():
    s = song(six(*[{2: None}] * 6))
    about = [s.question(i, spot, 0)[0]["instructions"] for i, spot in s.asked().values()]
    assert any("could not be placed" in n and '3 ("Morning light' in n for a in about for n in a.get("about_the_order", []))


def test_sound_statements_stay_with_their_line_after_an_ad_lib():
    """The evidence does not number ad-lib lines, the draft does."""
    T = six()
    m = measured(T)
    m["draft"]["lines"].insert(2, {"text": "Oh", "words": [{"w": "Oh", "t": [17.5, 17.8], "adlib": True}]})
    word = next(w for w in m["evidence"]["words"] if w["w"] == "rooftop")
    doubt = {"id": word["id"], "kind": "text", "word": "rooftop", "same": 2, "alt": [], "gain": None, "place": None,
             "at": "sung voice"}
    s = laid_out(m, [doubt])
    own = [p for p in s.places if p["items"]]
    assert len(own) == 1 and own[0]["pub"] == "Silver rain is singing on the rooftop".split()
    told = s._measured(own[0], own[0]["items"])
    assert len(told) == 1 and told[0].startswith('published word "rooftop" after "the": up to half of the recognisers')


def test_order_of_the_texts_changes_with_the_seed():
    s = song(six(*[{1: "Carry on my ladders to the sea"}] * 4))
    i, spot = next(iter(s.asked().values()))
    assert len({json.dumps(s.question(i, spot, n)[1]) for n in range(8)}) > 1
    assert s.question(i, spot, 3) == s.question(i, spot, 3)


# ---- the decision
def answer(song_, chosen=None, sure=1.0, kinds=None):
    """A Jev that gives `sure` to the text `chosen` where it can be chosen, and keeps the text of the rules elsewhere.
    kinds: {text of a place: kind}."""
    def ask(body, key, until):
        out = {}
        for name, q in body["questions"].items():
            i, what = song_.asked()[name]
            own = " ".join(context.texts(song_.places[i]["words"])) or context.NOTHING
            c = q["criteria"]
            if what == "kind":
                out[name] = {k: float(k == (kinds or {}).get(own, "the song")) for k in c}
                continue
            best = next((k for k, v in c.items() if v == chosen), None)
            out[name] = {k: sure if k == best else (1 - sure if best else 1.0) if v == own else 0.0 for k, v in c.items()}
        return out
    return ask


def checked(s, **kw):
    lines, notes = s.apply(jev.decide(s, "key", answer(s, **kw))[0])
    return [l["text"] for l in lines], notes


def test_most_likely_answer_is_used():
    T = six(*[{1: "Carry all my letters to the moon"}] * 5)
    for sure, last in ((.6, "moon"), (.4, "sea")):
        lines, notes = checked(song(T), chosen="carry all my letters to the moon", sure=sure)
        assert lines[1] == f"Carry all my letters to the {last}" and len(lines) == len(LINES) and bool(notes) == (sure > .5)


def test_no_other_answer_no_change():
    lines, notes = checked(song(six({1: "Carry on my ladders to the sea"}, {3: None})))
    assert lines == LINES and notes == []


def test_talk_goes_and_talk_with_song_stays():
    T = {k: [{"w": w, "s": 1 + .3 * i, "e": 1.2 + .3 * i, "p": .9} for i, w in enumerate("please welcome the band".split())]
         + v for k, v in six().items()}
    m = measured(T)
    talk = {"text": "Please welcome the band", "words": [
        {"w": w, "t": [1 + .3 * i, 1.2 + .3 * i], "ti": None} for i, w in enumerate("Please welcome the band".split())]}
    m["draft"]["lines"].insert(0, talk)
    for kind, first in (("talk", LINES[0]), ("no words", LINES[0]), ("talk and the song", talk["text"])):
        s = laid_out(m)
        lines, notes = checked(s, kinds={"please welcome the band": kind})
        assert lines[0] == first and len(notes) == (first == LINES[0])


def test_missing_line_comes_back_through_jev():
    T = six({3: None})
    draft = standard.follow(LYRICS, next(iter(T.values())))
    m = {"draft": {"lines": draft["lines"]}, "evidence": {"words": [], "extra": [], "transcripts": T}}
    lines, notes = checked(laid_out(m), chosen="bring an answer back to me")
    assert [l.lower() for l in lines] == [l.lower() for l in LINES] and len(notes) == 1
    assert lines[3][0] == "B"


@pytest.mark.parametrize("reply", [{}, {"answers": {}}, {"answers": {"a": {"probabilities": {"x": 1}}}},
                                   {"answers": {"a": {"probabilities": {"text 1": .2, "text 2": .2}}}}])
def test_bad_replies_are_refused(reply):
    with pytest.raises((KeyError, ValueError, TypeError)):
        jev._probabilities(reply, {"a": {"criteria": {"text 1": "a", "text 2": "b"}}})


def test_long_songs_are_split_and_keep_the_state():
    q = {f"q{i}": {"type": "choice", "instructions": "x" * 30_000, "criteria": {}} for i in range(9)}
    bodies = jev.requests_of({"a": "b"}, q)
    assert len(bodies) > 1 and [k for b in bodies for k in b["questions"]] == list(q)
    assert all(b["state"] == {"a": "b"} for b in bodies)


def test_new_words_are_spelled_as_in_the_lyrics():
    """A name keeps its capital, a line starts with one."""
    text = LYRICS.replace("Nobody will find them in the end", "Nobody told Maria in the end")
    T = six(*[{7: "Everybody told Maria in the end"}] * 6)
    s = song(T, text)
    p = next(p for p in s.places if p["pub"][:1] == ["Nobody"])
    assert [w["w"] for w in s._timed(p, ["everybody", "told", "maria"])] == ["Everybody", "told", "Maria"]


# ---- the video
@pytest.mark.parametrize("title, text, kind", [
    ("Some Band - Some Song (Live From The Late Show)", "", "live, on a TV show, sung by the original artist"),
    ("Some Band - Some Song (Official Video)", "", "studio version, sung by the original artist"),
    ("Some Song - acoustic cover", "", "acoustic, cover")])
def test_kind_of_version(title, text, kind):
    assert video.kind(title, text, "Some Band", "Some Band") == kind


def test_description_without_links_and_ads():
    d = video.describe({"title": "T", "channel": "C", "duration": 61, "description":
                        "Recorded in one take. https://example.org\nSubscribe here: https://example.org\n\nMore"}, {})
    assert d["description"] == "Recorded in one take." and d["length"] == "1 minutes 1 seconds"
