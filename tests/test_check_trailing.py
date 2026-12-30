"""Trailing lines that the recording never sings are dropped, not squeezed past the end."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import check  # noqa: E402


def line(text, start, step):
    words = text.split()
    return {"text": text, "words": [[w, round(start + i * step, 3), round(start + (i + 1) * step, 3)]
                                    for i, w in enumerate(words)]}


class DropTrailing(unittest.TestCase):
    def setUp(self):
        # 210 s of audio, vocals until 205 s
        self.loud = np.zeros(210 * check.HOP, bool)
        self.loud[10 * check.HOP:205 * check.HOP] = True

    def test_squeezed_after_the_end_are_dropped(self):
        sung = [line("keep holding on", 195, 0.5), line("cause you know we'll make it through", 199, 0.6)]
        unsung = [line(f"unsung line number {i}", 210.3 + i * 0.25, 0.05) for i in range(7)]
        kept, dropped = check.drop_trailing(sung + unsung, self.loud)
        self.assertEqual(kept, sung)
        self.assertEqual(len(dropped), 7)

    def test_squeezed_over_silence_before_the_end_are_dropped(self):
        sung = [line("keep holding on", 195, 0.5)]
        unsung = [line("one two three four", 204.9, 0.02)]
        kept, dropped = check.drop_trailing(sung + unsung, self.loud)
        self.assertEqual((kept, dropped), (sung, unsung))

    def test_nothing_dropped_when_the_last_line_is_sung(self):
        lines = [line("keep holding on", 195, 0.5), line("make it through", 202, 0.8)]
        self.assertEqual(check.drop_trailing(lines, self.loud), (lines, []))


if __name__ == "__main__":
    unittest.main()
