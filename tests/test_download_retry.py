"""download.fetch retries transient yt-dlp errors. Uses a fake yt-dlp; no network, no GPU."""
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import download  # noqa: E402
from karacover.util import Job, KaraokeError  # noqa: E402

# Fails while the counter is below FAILS, then writes the -o target (%(ext)s -> mkv).
FAKE = textwrap.dedent('''
    import sys, pathlib
    counter = pathlib.Path(sys.argv[1]); fails = int(sys.argv[2]); msg = sys.argv[3]; args = sys.argv[4:]
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    if n < fails:
        sys.stderr.write("ERROR: " + msg + "\\n"); sys.exit(1)
    out = args[args.index("-o") + 1].replace("%(ext)s", "mkv").replace("%(format_id)s", "x")
    pathlib.Path(out).write_bytes(b"ok")
''')


class FetchRetry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "fake.py").write_text(FAKE)
        self.counter = self.tmp / "calls"

    def fake(self, fails, msg):
        return mock.patch.multiple(download, RETRY_DELAYS=(0, 0),
                                   YTDLP=[sys.executable, str(self.tmp / "fake.py"), str(self.counter), str(fails), msg])

    def calls(self):
        return int(self.counter.read_text())

    def test_403_twice_then_ok(self):
        job = Job(dir=str(self.tmp), url="https://example.invalid/v")
        with self.fake(2, "unable to download video data: HTTP Error 403: Forbidden"):
            download.download(job)
        self.assertEqual(self.calls(), 3)
        self.assertTrue((self.tmp / "source.mkv").exists())

    def test_gives_up_after_three(self):
        with self.fake(5, "HTTP Error 503: Service Unavailable"), self.assertRaises(KaraokeError):
            download.fetch(["-o", str(self.tmp / "a.%(ext)s"), "u"])
        self.assertEqual(self.calls(), 3)

    def test_non_transient_not_retried(self):
        with self.fake(5, "Video unavailable. This video is private"), self.assertRaises(KaraokeError):
            download.fetch(["-o", str(self.tmp / "a.%(ext)s"), "u"])
        self.assertEqual(self.calls(), 1)


if __name__ == "__main__":
    unittest.main()
