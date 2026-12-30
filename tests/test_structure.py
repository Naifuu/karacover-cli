"""Sung structure: official wording, the performance's order and count (structure.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import structure as S  # noqa: E402

HOP = 100


def heard(text: str, start: float = 1.0, step: float = 0.4, gaps: dict | None = None):
    """Transcript words for space-separated text; '|' adds a 3 s pause; gaps: {index: seconds}."""
    out, t = [], start
    for tok in text.split():
        if tok == "|":
            t += 3.0
            continue
        out.append({"w": tok, "s": round(t, 3), "e": round(t + step * 0.9, 3), "p": 0.9})
        t += step
    return out


def loud_over(words, total=None, extra=()):
    """Loud wherever a word is, plus the (start, end) ranges in extra."""
    end = total or (words[-1]["e"] + 2 if words else 10)
    loud = np.zeros(int(end * HOP), bool)
    for w in words:
        loud[int(w["s"] * HOP):int(w["e"] * HOP)] = True
    for a, b in extra:
        loud[int(a * HOP):int(b * HOP)] = True
    return loud


VERSE = ["the river runs beneath the bridge", "we waited there until the morning",
         "nobody came to take us home"]
CHORUS = ["hold the line tonight", "never let the fire go", "hold the line tonight"]


def sing(lines):
    return " | ".join(lines)


class Plan(unittest.TestCase):
    def build(self, official, sung_text, extra_loud=(), mangle=None):
        words = heard(sung_text)
        if mangle:
            words = mangle(words)
        return S.build(official, words, loud_over(words, extra=extra_loud))

    def test_sung_as_written(self):
        r = self.build(VERSE + CHORUS, sing(VERSE + CHORUS))
        self.assertTrue(r["applied"])
        self.assertEqual(r["lines"], VERSE + CHORUS)
        self.assertEqual((r["dropped"], r["changes"]), ([], []))

    def test_skipped_line_is_dropped_when_the_stem_is_quiet(self):
        sung = VERSE[:1] + VERSE[2:] + CHORUS
        r = self.build(VERSE + CHORUS, sing(sung))
        self.assertEqual(r["lines"], sung)
        self.assertEqual([d["line"] for d in r["dropped"]], [1])

    def test_unheard_line_is_kept_when_the_stem_is_loud(self):
        # Whisper missed line 2 but the singer was singing: 4 s of loud, untranscribed vocals
        words = heard(sing(VERSE[:1])) + heard(sing(VERSE[2:] + CHORUS), start=12.0)
        r = S.build(VERSE + CHORUS, words, loud_over(words, extra=[(5.0, 10.0)]))
        self.assertEqual(r["lines"], VERSE + CHORUS)
        self.assertEqual([d["line"] for d in r["kept_unheard"]], [1])

    def test_repeated_chorus_block(self):
        sung = VERSE + CHORUS + CHORUS
        r = self.build(VERSE + CHORUS, sing(sung))
        self.assertEqual(r["lines"], sung)
        self.assertEqual(len(r["changes"]), 3)

    def test_repeated_single_line(self):
        sung = VERSE + CHORUS[:2] + CHORUS[1:2] + CHORUS[2:]
        r = self.build(VERSE + CHORUS, sing(sung))
        self.assertEqual(r["lines"], sung)

    def test_shortened_ending(self):
        official = VERSE + CHORUS + ["the final verse is never sung", "and neither is this line"]
        r = self.build(official, sing(VERSE + CHORUS))
        self.assertEqual(r["lines"], VERSE + CHORUS)
        self.assertEqual([d["line"] for d in r["dropped"]], [6, 7])

    def test_vocable_lines_never_kept_unheard(self):
        official = VERSE + ["La-da-da-da, la-da-da-da"] + CHORUS
        words = heard(sing(VERSE)) + heard(sing(CHORUS), start=20.0)
        r = S.build(official, words, loud_over(words, extra=[(9.0, 19.0)]))  # loud hum, no words
        self.assertEqual(r["lines"], VERSE + CHORUS)
        self.assertEqual([d["line"] for d in r["dropped"]], [3])

    def test_phrase_sung_twice_inside_a_line(self):
        official = ["There's nothing you could say, nothing you could do", "there's no other way"]
        r = self.build(official, "there's nothing you can say nothing you can say nothing you can do "
                                 "nothing you can do | there's no other way")
        self.assertEqual(r["lines"], ["There's nothing you could say, there's nothing you could say",
                                      "Nothing you could do, nothing you could do", "there's no other way"])

    def test_mishearings_dont_change_the_words(self):
        mangled = sing(VERSE + CHORUS).replace("river", "liver").replace("fire", "fryer")
        r = self.build(VERSE + CHORUS, mangled + " | handgun gun gun gun mmm mmm")
        self.assertEqual(r["lines"], VERSE + CHORUS)

    def test_spoken_intro_is_ignored(self):
        r = self.build(VERSE + CHORUS, "thank you all for coming this one is called hold the line | "
                       + sing(VERSE + CHORUS))
        self.assertEqual(r["lines"], VERSE + CHORUS)

    def test_misheard_first_line_is_not_a_repeat(self):
        # Criminal: line 1 heard as line 2's start; that is line 1, not line 2 sung twice
        official = ["he is a hustler, he's no good at all", "he is a loser, he's a bum bum bum",
                    "he lies he bluffs he's unreliable"]
        words = heard("he is a loser he's a | he is a loser he's a bum bum bum | he lies he bluffs he's unreliable")
        r = S.build(official, words, loud_over(words))
        self.assertEqual(r["lines"], official)

    def test_hallucinated_zero_length_repeat_is_ignored(self):
        def dup(words):  # Whisper repeats the verse squeezed into one instant
            fake = [{"w": w["w"], "s": 30.0, "e": 30.0, "p": 0.9} for w in words[:12]]
            return words + fake
        r = self.build(VERSE, sing(VERSE), mangle=dup)
        self.assertEqual(r["lines"], VERSE)

    def test_poor_transcript_falls_back_to_official(self):
        r = self.build(VERSE + CHORUS, "completely different words that match nothing here at all "
                                       "the bridge")
        self.assertFalse(r["applied"])
        self.assertEqual(r["lines"], VERSE + CHORUS)

    def test_too_many_drops_falls_back_to_official(self):
        official = [f"line number {w} of the long song" for w in
                    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]]
        r = self.build(official, sing(official[:3]))
        self.assertFalse(r["applied"])
        self.assertEqual(r["lines"], official)


class Display(unittest.TestCase):
    def test_line_as_written(self):
        self.assertEqual(S.display_lines("a b, c d", [0, 1]), ["a b, c d"])

    def test_runs_of_a_repeated_phrase(self):
        self.assertEqual(S.display_lines("Keep me close, keep me near, now", [0, 0, 1, 2]),
                         ["Keep me close, keep me close", "Keep me near, now"])

    def test_vocable_line(self):
        self.assertTrue(S.is_vocable_line("La-da-da-da-da-da, da-da"))
        self.assertTrue(S.is_vocable_line("Ooh, yeah, yeah"))
        self.assertFalse(S.is_vocable_line("Yeah, I know"))


if __name__ == "__main__":
    unittest.main()
