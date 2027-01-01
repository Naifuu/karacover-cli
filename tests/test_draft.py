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
