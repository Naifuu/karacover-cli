"""Beats and bars, and the check of repeated lines against them (no network, no models)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import align, bars, beats, singing  # noqa: E402
from karacover.util import Job  # noqa: E402


def click(times, seconds, meter=4, missing=()):
    """What the network says for a clear click track: (beat, bar) probabilities."""
    beat, bar = np.full(int(seconds * beats.FPS), 0.01), np.full(int(seconds * beats.FPS), 0.01)
    for i, t in enumerate(times):
        if i not in missing:
            beat[round(t * beats.FPS)] = 0.95
            if i % meter == 0:
                bar[round(t * beats.FPS)] = 0.9
    return beat, bar


class Smooth(unittest.TestCase):
    def test_finds_beats_and_bars(self):
        for meter in (3, 4):
            times = np.arange(48) * 0.5 + 0.3
            frames, number, got = beats.smooth(*click(times, 25, meter))
            self.assertEqual(got, meter)
            np.testing.assert_allclose(frames / beats.FPS, times, atol=0.011)
            self.assertEqual(number.tolist(), [i % meter for i in range(48)])

    def test_fills_missing_beats_and_follows_the_tempo(self):
        times = 0.3 + np.cumsum(np.linspace(0.5, 0.42, 60))
        frames, number, _ = beats.smooth(*click(times, 30, missing=(20, 21, 33)))
        self.assertEqual(len(frames), 60)
        self.assertLess(abs(frames / beats.FPS - times).max(), 0.06)
        self.assertEqual(number.tolist(), [i % 4 for i in range(60)])

    def test_silence(self):
        frames, number, _ = beats.smooth(np.full(500, 0.01), np.full(500, 0.01))
        self.assertEqual((len(frames), len(number)), (0, 0))

    def test_agreement(self):
        beat, bar = click(np.arange(40) * 0.5, 20)
        frames, number, _ = beats.smooth(beat, bar)
        self.assertGreater(beats.agreement(frames, beat), 0.95)
        r = np.random.default_rng(1)
        noise = r.permutation(beat), r.permutation(bar)
        frames, number, _ = beats.smooth(*noise)
        self.assertLess(beats.agreement(frames[number == 0], noise[1]), beats.SURE)


class Track(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.job = Job(dir=self.tmp.name)
        self.job.f("audio.wav").write_bytes(b"x" * 100)

    def test_saved_and_used_again(self):
        with mock.patch.object(beats, "_network", return_value=click(np.arange(40) * 0.5, 20)) as net:
            grid, about = beats.track(self.job)
            again, _ = beats.track(self.job)
        self.assertEqual(net.call_count, 1)
        self.assertIn("120 BPM", about)
        self.assertEqual(json.loads(self.job.f("beats.json").read_text())["bars"][:3], [0.0, 2.0, 4.0])
        self.assertAlmostEqual(again.position(5.25), 10.5)
        self.assertAlmostEqual(grid.time(10.5), 5.25)

    def test_missing_failing_unsure(self):
        with mock.patch.object(beats, "_network", side_effect=ModuleNotFoundError("No module named 'beat_this'")):
            grid, about = beats.track(self.job)
        self.assertIsNone(grid)
        self.assertIn("failed", about)
        self.assertIn("beat_this", about)
        r = np.random.default_rng(1)
        with mock.patch.object(beats, "_network", return_value=(r.uniform(0, .7, 1500), r.uniform(0, .6, 1500))):
            grid, about = beats.track(self.job)
        self.assertIsNone(grid)
        self.assertIn("unsure", about)


class Check(unittest.TestCase):
    """Three times the same line, every 8 s; 120 BPM, so a bar is 2 s."""
    WORDS = "paper lanterns gently glow".split() * 3
    LINE = [n for n in range(3) for _ in range(4)]
    GRID = beats.Grid([i * 0.5 for i in range(60)], [i * 2.0 for i in range(15)], 4)

    def run_check(self, starts, share=0.2, hint=None, voices=(), found=None):
        asked = []

        def look(i, place):
            asked.append((i, round(place, 2)))
            return found
        n = len(starts)
        out = bars.check(self.WORDS, self.LINE, starts, [share] * n, [(hint, None)] * n, [list(voices)] * n, look, self.GRID)
        return out, asked

    def starts(self, wrong=0.0):
        s = [1 + 8 * n + 0.4 * k for n in range(3) for k in range(4)]
        s[4] += wrong
        return s

    def test_same_place_no_alarm(self):
        self.assertEqual(self.run_check(self.starts()), ([], []))

    def test_moves_only_to_what_the_sound_says(self):
        out, asked = self.run_check(self.starts(-0.5), voices=[9.05], found=(9.04, "sounds"))
        self.assertEqual(asked, [(4, 9.0)])
        self.assertEqual([(x["i"], x["new"]) for x in out], [(4, 9.04)])
        out, _ = self.run_check(self.starts(-0.5), voices=[9.05], found=None)
        self.assertEqual([x["new"] for x in out], [None])

    def test_more_than_half_a_bar_off(self):
        out, asked = self.run_check(self.starts(-1.3), voices=[9.05], found=(9.04, "sounds"))   # nearest place: 7.0
        self.assertEqual(asked, [(4, 9.0)])
        self.assertEqual([(x["new"], round(x["expected"], 2)) for x in out], [(9.04, 9.0)])

    def test_no_voice_there(self):
        out, asked = self.run_check(self.starts(-0.5), voices=[8.5], found=(9.04, "sounds"))
        self.assertEqual((asked, [x["new"] for x in out]), ([], [None]))

    def test_no_doubt_no_look(self):
        out, asked = self.run_check(self.starts(-0.5), share=0.8, hint=8.5, voices=[9.05], found=(9.04, "sounds"))
        self.assertEqual((out, asked), ([], []))

    def test_two_repeats_must_agree(self):
        s = self.starts(-0.5)
        s[8] += 0.3
        self.assertEqual(self.run_check(s, voices=[9.05], found=(9.04, "s"))[1], [])


class Stage(unittest.TestCase):
    """The align stage around the check."""
    OLD = [{"text": "a", "start": 1.0, "end": 2.0, "words": [{"w": "a", "start": 1.0, "end": 2.0}]}]
    NEW = [{"text": "a", "start": 1.5, "end": 2.0, "words": [{"w": "a", "start": 1.5, "end": 2.0}]}]

    def go(self, track, with_grid=None):
        def aligned(*a):
            if len(a) == 4:
                return self.OLD, []
            if isinstance(with_grid, Exception):
                raise with_grid
            return self.NEW, [{"word": "a", "old": 1.0, "new": 1.5, "expected": 1.52}]
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        job = Job(dir=d.name)
        given = {"lines": [], "standard": [], "transcript": []}
        with mock.patch.object(align, "_standard", return_value=(self.OLD, given)), \
                mock.patch.object(align.words, "singing_of", return_value=[]), \
                mock.patch.object(beats, "track", return_value=track), \
                mock.patch.object(singing, "align", side_effect=aligned):
            align.stage(job, "x", "singing")
        return job, align.load(job)[0]["words"][0]["start"]

    def test_moved_starts_are_reported(self):
        job, start = self.go(("grid", "120 BPM"))
        self.assertEqual(start, 1.5)
        self.assertIn("1 start moved", job.bars["note"])
        self.assertEqual(len(job.bars["moved"]), 1)
        self.assertIn("'a' 1.00 -> 1.50", job.bars["moved"][0])

    def test_timing_stays_without_beats(self):
        for track, fail in (((None, "beats or bars are unsure"), None), (("grid", ""), ValueError("no"))):
            job, start = self.go(track, fail)
            self.assertEqual((start, job.methods["timing"], job.bars["moved"]), (1.0, "singing", []))
            self.assertIn("not checked", job.bars["note"])


class Cut(unittest.TestCase):
    def test_cut_keeps_syllables_in_order(self):
        w = {"w": "lanterns", "start": 1.0, "end": 2.0, "syllables": [{"s": "lan", "start": 1.0, "end": 1.6},
                                                                      {"s": "terns", "start": 1.6, "end": 2.0}]}
        singing._cut(w, 1.5)
        self.assertEqual([(s["start"], s["end"]) for s in w["syllables"]], [(1.0, 1.25), (1.25, 1.5)])


if __name__ == "__main__":
    unittest.main()
