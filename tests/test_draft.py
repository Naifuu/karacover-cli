"""The draft of the sung lines is repaired: lost lines come back, lines over other words go, unpublished lines come in.
All lyrics are made up. No sound, no models."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import facts, heard, lost, standard, unlisted, words  # noqa: E402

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
NAMES = [f"{m}/{k}" for m in words.MODELS for k in ("stem", "mix")]


def spoken(text, start, p=.95):
    return [{"w": w, "s": round(start + .4 * i, 2), "e": round(start + .35 + .4 * i, 2), "p": p}
            for i, w in enumerate((text or "").split())]


def six(*different, sung=LINES):
    """Six transcripts, a line every four seconds; different: {line number: text or None} for the first ones."""
    return {name: [w for n, line in enumerate(sung)
                   for w in spoken((different[k] if k < len(different) else {}).get(n, line), 10 + 4 * n)]
            for k, name in enumerate(NAMES)}


def without(*gone):
    """The published lyrics without some lines."""
    return "\n".join(l for l in LYRICS.splitlines() if l not in gone)


def texts(draft):
    return [l["text"] for l in draft["lines"]]


def drafted(text, transcripts):
    return words.make_draft(text, transcripts, [], [False] * 6000, [])


class Lost(unittest.TestCase):
    """A published line that the transcripts heard comes back."""

    def test_line_that_one_transcript_missed_comes_back(self):
        T = six({3: None})
        draft = standard.follow(LYRICS, T[NAMES[0]])         # a draft from one transcript
        self.assertNotIn(LINES[3], texts(draft))
        notes = lost.restore(draft, T)
        self.assertEqual(texts(draft), LINES)
        self.assertEqual(len(notes), 1)
        self.assertIn("5 of 6", notes[0])
        self.assertTrue(all(w["t"] for l in draft["lines"] for w in l["words"]))

    def test_two_lost_lines_come_back_in_order(self):
        T = six({2: None, 3: None, 6: None})
        draft = standard.follow(LYRICS, T[NAMES[0]])
        lost.restore(draft, T)
        self.assertEqual(texts(draft), LINES)

    def test_lost_lines_without_a_pause_between_them(self):
        T = {k: spoken(" ".join(LINES), 10) for k in NAMES}
        draft = standard.follow(LYRICS, T[NAMES[0]])
        del draft["lines"][2:5]
        lost.restore(draft, T)
        self.assertEqual(texts(draft), LINES)

    def test_nothing_is_added_to_a_complete_draft(self):
        draft = standard.follow(LYRICS, heard.merge(six()))
        self.assertEqual(lost.restore(draft, six()), [])
        self.assertEqual(texts(draft), LINES)

    def test_line_heard_by_two_only_stays_out(self):
        T = six(*[{3: None}] * 4)
        self.assertEqual(lost.restore(standard.follow(LYRICS, T[NAMES[0]]), T), [])

    def test_talk_is_not_a_lost_line(self):
        T = {k: v + spoken("thank you all so much", 60) for k, v in six().items()}
        self.assertEqual(lost.restore(standard.follow(LYRICS, heard.merge(six())), T), [])


class Unlisted(unittest.TestCase):
    """Lines the singer sings and the published lyrics lack."""

    def test_complete_lyrics_stay_as_they_are(self):
        draft, notes = drafted(LYRICS, six())
        self.assertEqual((texts(draft), notes), (LINES, []))

    def test_missing_line_comes_in_at_its_time(self):
        for gone in (LINES[2], LINES[3], LINES[6]):
            with self.subTest(gone):
                draft, notes = drafted(without(gone), six())
                self.assertEqual(texts(draft), LINES)
                line = draft["lines"][LINES.index(gone)]
                self.assertTrue(line["unlisted"])
                self.assertEqual(line["words"][0]["t"][0], 10 + 4 * LINES.index(gone))
                self.assertEqual(draft["official"][line["li"]], gone.split())

    def test_line_over_other_words_goes(self):
        sung = [*LINES[:3], "Every window shivers under thunder", *LINES[4:]]
        draft, notes = drafted(LYRICS, six(sung=sung))
        self.assertEqual(texts(draft), sung)

    def test_misheard_line_stays(self):
        draft, _ = drafted(LYRICS, six(*[{3: "Bring and dancer bag to me"}] * 6))
        self.assertEqual(texts(draft), LINES)

    def test_transcripts_that_disagree_make_no_line(self):
        other = ["blue wagons roll tonight", "glue dragon stole the light", "who bragged on coal", "few flagons hold my kite",
                 "do lag on toll tonight", "you swag on gold right"]
        sung = [*LINES[:4], "", *LINES[4:]]
        draft, _ = drafted(LYRICS, six(*[{4: t} for t in other], sung=sung))
        self.assertFalse(any(l.get("unlisted") for l in draft["lines"]))

    def test_talk_before_and_after_the_song_makes_no_line(self):
        T = {k: spoken("please welcome our next guest tonight", 2) + v + spoken("thank you all so much", 60)
             for k, v in six().items()}
        self.assertEqual(texts(drafted(LYRICS, T)[0]), LINES)

    def test_published_line_wins_and_no_line_comes_twice(self):
        """Four of six wrote the line, the merged transcript has it, and the draft was made without it."""
        T = six({3: None}, {3: None})
        draft = standard.follow(LYRICS, heard.merge(T))
        k = texts(draft).index(LINES[3])
        del draft["lines"][k]
        unlisted.remove(draft), lost.restore(draft, T), unlisted.add(draft)
        self.assertEqual(texts(draft), LINES)
        self.assertNotIn("unlisted", draft["lines"][k])


    def test_long_new_line_is_split_at_sentence_starts(self):
        part = ["Lanterns float above the quiet harbour", "Every sailor knows the way tonight", "Nobody is waiting on the shore"]
        T = {k: spoken(" ".join([LINES[0], LINES[1]]), 2) + spoken(" ".join(part), 10) + spoken(" ".join([LINES[2], LINES[3]]), 19.5)
             for k in NAMES}
        small = " lanterns every nobody"                      # so the capitals are no names
        T = {k: v + spoken(small, 40) for k, v in T.items()}
        draft, _ = drafted("\n".join(LINES[:4]), T)
        self.assertEqual(texts(draft), [*LINES[:2], *part, *LINES[2:4]])

    def test_announced_title_is_not_the_start_of_the_song(self):
        T = {k: spoken("Nobody will find them in the end from their album quiet harbour", 1) + v for k, v in six().items()}
        self.assertFalse(any(l.get("unlisted") for l in drafted(LYRICS, T)[0]["lines"]))

    def test_plain_check_does_not_put_lines_over_other_words(self):
        """The host talks over the whole intro: the published line that the plain check has there stays out."""
        T = {k: spoken("here it is the moment you have been waiting for tonight", 1) + v for k, v in six().items()}
        first = spoken(LINES[2], 1) + six()[NAMES[0]]
        voice = [100 <= i < 540 or i >= 1000 for i in range(6000)]
        for talk, back in ((True, False), (False, True)):
            draft, _ = words.make_draft(LYRICS, T if talk else six(), [LINES[2], *LINES], voice, first)
            self.assertEqual(draft["lines"][0]["text"] == LINES[2], back)


class LayOut(unittest.TestCase):
    """The decided words stand in the right lines of the draft."""

    def shown(self, lines, extra=(), out=()):
        """lines: [(text, start, ad-lib?)]; extra: [(word, second, number of the published word before it)]"""
        draft = {"lines": [{"text": t, "words": [{"w": w["w"], "t": [w["s"], w["e"]], "ti": 0, **({"adlib": True} if a else {})}
                                                 for w in spoken(t, s)]} for t, s, a in lines]}
        ws, n = [], 0
        for l, (_, _, a) in zip(draft["lines"], lines):
            ws += [] if a else [{"id": f"w{len(ws) + i}", "w": w["w"], "line": n, "s": w["t"][0], "t": w["t"], "votes": {}}
                                for i, w in enumerate(l["words"])]
            n += not a
        ev = {"words": ws, "transcripts": {}, "far": [], "loudness": [], "breath": [],
              "extra": [{"id": f"c{i}", "w": w, "s": s, "e": s + .3, "after": f"w{b}", "line": 0}
                        for i, (w, s, b) in enumerate(extra)]}
        timed = [[{"w": w["w"], "start": w["t"][0], "end": w["t"][1]} for w in l["words"]] for l in draft["lines"]]
        final = words.final_words(ev, set(out), {c["id"] for c in ev["extra"]})
        got, changes = words.lay_out(draft, timed, final, words.places(draft, ev))
        return [l["text"] for l in got], changes

    def test_repeated_chorus_does_not_slip(self):
        chorus = [(t, 10 + 4 * i, False) for i, t in enumerate(["Silver rain is falling again"] * 6)]
        for b in range(0, 30, 7):
            got, changes = self.shown(chorus, [("softly", 10 + b // 5 * 4 + .4 * (b % 5) + .2, b)])
            want = [t.split() for t, _, _ in chorus]
            want[b // 5].insert(b % 5 + 1, "softly")
            self.assertEqual(got, [" ".join(w) for w in want])
            self.assertEqual(len(changes), 1)

    def test_lines_after_an_ad_lib_keep_their_words(self):
        song = [("Paper boats go by", 10, False), ("Yeah yeah", 14, True), ("Silver rain is falling", 17, False)]
        got, _ = self.shown(song, [("softly", 18.5, 7)])
        self.assertEqual(got, ["Paper boats go by", "Yeah yeah", "Silver rain is falling softly"])

    def test_ad_lib_does_not_come_twice(self):
        song = [("Paper boats go by", 10, False), ("Yeah yeah", 13, True), ("Silver rain is falling", 15, False)]
        self.assertEqual(self.shown(song, [("yeah", 14.2, 3), ("yeah", 14.5, 3)])[0], [t for t, _, _ in song])

    def test_word_far_from_its_line_stays_out(self):
        song = [("Paper boats go by", 30, False), ("Silver rain is falling", 34, False)]
        self.assertEqual(self.shown(song, [("welcome", 10, -1)])[0], [t for t, _, _ in song])

    def test_unsung_words_go_but_never_a_whole_line(self):
        song = [("Paper boats go by", 10, False), ("Silver rain is falling", 14, False)]
        got, changes = self.shown(song, out=["w1", "w4", "w5", "w6", "w7"])
        self.assertEqual(got, ["Paper go by", "Silver rain is falling"])
        self.assertEqual(changes, ["not sung: 'boats' at 10.4s"])


class Rules(unittest.TestCase):
    def test_word_gets_the_form_of_the_same_line_elsewhere(self):
        def line(n, text, votes):
            return [{"id": f"w{n}{i}", "w": w, "line": n, "s": 1.0, "votes": dict.fromkeys(NAMES, "same") | votes.get(i, {})}
                    for i, w in enumerate(text.split())]
        wrote = {2: dict.fromkeys(NAMES[:5], "tastes,")}
        ev = {"words": line(0, "It always tastes like rain", {}) + line(1, "It always taste like rain", wrote)}
        facts.respell(ev)
        self.assertEqual([w["w"] for w in ev["words"]], "It always tastes like rain".split() * 2)
        alone = {"words": line(1, "It always taste like rain", wrote)}      # no such line elsewhere
        facts.respell(alone)
        self.assertEqual(alone["words"][2]["w"], "taste")

    def test_five_of_six_and_the_sound_beat_an_unsure_recogniser(self):
        x = {"id": "c0", "kind": "extra", "word": "though", "at": None, "same": 5, "op": 6, "doubt": 3, "held": None,
             "similar": False, "alt": [], "fit": "very good: ...", "gain": "better with this word",
             "place": "enough time for this word, with voice"}
        self.assertEqual(facts.rules([x]), (set(), {"c0"}))
        for weaker in ({"same": 4}, {"held": "no"}, {"fit": "weak: ..."}, {"place": "very short"}):
            self.assertEqual(facts.rules([{**x, **weaker}]), (set(), set()), weaker)


if __name__ == "__main__":
    unittest.main()
