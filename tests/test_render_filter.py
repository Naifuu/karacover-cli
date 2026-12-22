"""render.video_filter picks the simple graph for 16:9 sources and fit+fill for the rest. No ffmpeg."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import render  # noqa: E402


class VideoFilterTest(unittest.TestCase):
    def test_16_9_sources_skip_fill(self):
        for size in [(1920, 1080), (1280, 720)]:
            f = render.video_filter(size=size)
            self.assertNotIn("split", f, size)
            self.assertNotIn("overlay", f, size)
            self.assertNotIn(render.FILL, f, size)
            self.assertTrue(f.startswith("[0:v]") and f.endswith("[v]"), size)
            self.assertIn("ass=karaoke.ass", f)

    def test_other_sources_keep_fit_and_fill(self):
        for size in [(1080, 1080), (1080, 1920), None]:
            f = render.video_filter(size=size)
            self.assertIn("split", f, size)
            self.assertIn(render.FILL, f, size)
            self.assertIn(render.FIT, f, size)
            self.assertIn("overlay", f, size)


if __name__ == "__main__":
    unittest.main()
