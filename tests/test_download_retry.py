"""download.fetch retries and audio-format fallback. Uses a fake yt-dlp; no network, no GPU."""
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import download  # noqa: E402
from karacover.util import Job, KaraokeError, last_error  # noqa: E402

# Behaves like yt-dlp for the selectors download.py uses. plan.json maps a selector to how many times it
# fails (before succeeding) and with which message. Every call is appended to calls.json.
FAKE = textwrap.dedent('''
    import json, sys, pathlib
    d = pathlib.Path(sys.argv[1]); args = sys.argv[2:]
    sel = args[args.index("-f") + 1]; out = args[args.index("-o") + 1]
    calls = json.loads((d / "calls.json").read_text()) if (d / "calls.json").exists() else []
    calls.append(sel); (d / "calls.json").write_text(json.dumps(calls))
    plan = json.loads((d / "plan.json").read_text()).get(sel, [0, ""])
    ids = {"bv*+ba/b": "616+251", "bv*": "616", "ba": "251", "ba[ext=m4a]": "140"}[sel]
    ext = {"616": "mp4", "251": "webm", "140": "m4a", "616+251": "mkv"}[ids]
    print(f"[info] abc: Downloading 1 format(s): {ids}", flush=True)
    last = ids.split("+")[-1]
    print(f"[download] Destination: {out.replace('%(format_id)s', last).replace('%(ext)s', 'f' + last + '.x')}")
    if calls.count(sel) <= plan[0]:
        sys.stderr.write("ERROR: " + plan[1] + "\\n"); sys.exit(1)
    target = pathlib.Path(out.replace("%(format_id)s", ids).replace("%(ext)s", ext))
    target.write_bytes(b"v" * 1000 if ids == "616" else b"a" * 10)
''')

HTTP403 = "unable to download video data: HTTP Error 403: Forbidden"


def fake_ffmpeg(cmd, *a, **k):
    Path(cmd[-1]).write_bytes(b"merged")


class Download(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bin = Path(tempfile.mkdtemp())
        (self.bin / "fake.py").write_text(FAKE)
        self.job = Job(dir=str(self.tmp), url="https://example.invalid/v")

    def plan(self, **p):
        (self.bin / "plan.json").write_text(json.dumps(p))
        return mock.patch.multiple(download, RETRY_DELAYS=(0, 0), run=fake_ffmpeg,
                                   YTDLP=[sys.executable, str(self.bin / "fake.py"), str(self.bin)])

    def calls(self):
        return json.loads((self.bin / "calls.json").read_text())

    def test_403_twice_then_ok(self):
        with self.plan(**{"bv*+ba/b": [2, HTTP403]}):
            download.download(self.job)
        self.assertEqual(self.calls(), ["bv*+ba/b"] * 3)
        self.assertTrue((self.tmp / "source.mkv").exists())

    def test_gives_up_after_three_and_names_cause(self):
        with self.plan(ba=[5, HTTP403]), self.assertRaises(KaraokeError) as e:
            download.fetch(["-f", "ba", "-o", str(self.tmp / "a.%(ext)s"), "u"])
        self.assertEqual(self.calls(), ["ba"] * 3)
        self.assertEqual(str(e.exception).splitlines()[0], "yt-dlp: HTTP Error 403: Forbidden on audio format 251")

    def test_merged_error_names_audio_format(self):
        with self.plan(**{"bv*+ba/b": [5, HTTP403]}), self.assertRaises(KaraokeError) as e:
            download.fetch(["-f", "bv*+ba/b", "-o", str(self.tmp / "source.%(ext)s"), "u"])
        self.assertIn("HTTP Error 403: Forbidden on audio format 251", str(e.exception).splitlines()[0])

    def test_non_transient_not_retried(self):
        with self.plan(ba=[5, "Video unavailable. This video is private"]), self.assertRaises(KaraokeError):
            download.fetch(["-f", "ba", "-o", str(self.tmp / "a.%(ext)s"), "u"])
        self.assertEqual(self.calls(), ["ba"])

    def test_audio_251_403_falls_back_to_m4a(self):
        # the failed job: merged 616+251 403s every time; separate audio must not be 251 again
        with self.plan(**{"bv*+ba/b": [9, HTTP403], "ba": [9, HTTP403]}):
            download.download(self.job)
        self.assertEqual(self.calls(), ["bv*+ba/b"] * 3 + ["bv*", "ba[ext=m4a]"])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["source.mkv"])

    def test_m4a_missing_then_any_audio(self):
        with self.plan(**{"bv*+ba/b": [9, HTTP403], "ba[ext=m4a]": [9, "Requested format is not available"]}):
            download.download(self.job)
        self.assertEqual(self.calls(), ["bv*+ba/b"] * 3 + ["bv*", "ba[ext=m4a]", "ba"])
        self.assertTrue((self.tmp / "source.mkv").exists())


class LastError(unittest.TestCase):
    def test_picks_last_error_line(self):
        out = "ERROR: first\n[download] x\nERROR: unable to download video data: HTTP Error 403: Forbidden\n"
        self.assertEqual(last_error(out), "HTTP Error 403: Forbidden")
        self.assertEqual(last_error("ERROR: Video unavailable"), "Video unavailable")
        self.assertEqual(last_error("all fine"), "")


if __name__ == "__main__":
    unittest.main()
