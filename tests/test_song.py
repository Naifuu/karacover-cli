"""Song identification on real-world YouTube titles, against recorded LRCLIB answers (no network).

tests/fixtures/lrclib_search.json holds real LRCLIB search results (lyrics text cut), keyed by the
query parameters. A query that is not recorded answers [] like an empty search would.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import cli, lyrics, song, sources  # noqa: E402
from karacover.util import Job, KaraokeError, NeedsSong  # noqa: E402

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "lrclib_search.json").read_text(encoding="utf-8"))


class _Resp:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def fake_get(url, **kw):
    key = json.dumps(kw.get("params", {}), sort_keys=True, ensure_ascii=False)
    return _Resp(FIXTURE.get(key, []))


def job_with(info: dict) -> Job:
    d = Path(tempfile.mkdtemp())
    (d / "info.json").write_text(json.dumps(info), encoding="utf-8")
    job = Job(dir=str(d))
    job.save()
    return job


def identify(info: dict, **kw) -> dict:
    with mock.patch.object(sources, "_get", fake_get):
        return song.identify(job_with(info), **kw)


# (yt-dlp info, expected artist, expected title)
CASES = [
    (dict(title="Avril Lavigne performing ' Keep Holding On ' (Acoustic) 14.05.20", uploader="Some Uploader",
          duration=210), "Avril Lavigne", "Keep Holding On"),
    (dict(title="Hello", uploader="Adele - Topic", channel="Adele - Topic", track="Hello", artist="Adele",
          duration=295), "Adele", "Hello"),
    (dict(title="Toxic (Britney Spears cover) | Lena Music", uploader="Lena Music", duration=200),
     "Britney Spears", "Toxic"),
    (dict(title="Adele - Someone Like You (Live at the BRIT Awards 2011)", uploader="Adele", duration=290),
     "Adele", "Someone Like You"),
    (dict(title="Ed Sheeran sings 'Perfect' acoustic 2019", uploader="fanclips", duration=250),
     "Ed Sheeran", "Perfect"),
    (dict(title="Shallow by Lady Gaga & Bradley Cooper | cover by Anna", uploader="Anna", duration=215),
     "Lady Gaga", "Shallow"),
    (dict(title="Billie Eilish: “Ocean Eyes” | Live Lounge", uploader="BBC Radio 1", duration=200),
     "Billie Eilish", "Ocean Eyes"),
    (dict(title='Элизиум "Стрелки На Часах" 🎤', uploader="x", duration=230), "Элизиум", "Стрелки На Часах"),
    (dict(title="Coldplay - Yellow (Official Video)", uploader="Coldplay", duration=269), "Coldplay", "Yellow"),
    (dict(title="Stand by Me by Ben E. King - piano cover", uploader="pianoguy", duration=180),
     "Ben E. King", "Stand by Me"),
]


class RealTitles(unittest.TestCase):
    def test_identified(self):
        for info, artist, title in CASES:
            with self.subTest(info["title"]):
                s = identify(info)
                self.assertFalse(s["needs_song"], s["guesses"])
                self.assertTrue(s["confirmed"])
                self.assertEqual(song.main_artist(s["artist"]), artist)
                self.assertEqual(song.norm(s["title"]), song.norm(title))
                self.assertGreaterEqual(s["confidence"], song.CONFIDENT)

    def test_no_match_needs_song(self):
        s = identify(dict(title="my new song!! 🎸 jam session 2021", uploader="Bob", duration=120))
        self.assertTrue(s["needs_song"])
        self.assertFalse(s["confirmed"])

    def test_ambiguous_needs_song_with_guesses(self):
        # many artists have a song called Hallelujah, and the title only names the performer
        s = identify(dict(title="Hallelujah | Jane Doe", uploader="Jane Doe", duration=280))
        self.assertTrue(s["needs_song"])
        self.assertEqual(len(s["guesses"]), 3)
        self.assertTrue(all(song.norm(g["title"]).startswith("hallelujah") for g in s["guesses"]))


class Parsing(unittest.TestCase):
    def test_clean_strips_dates_venues_emojis(self):
        self.assertEqual(song.clean("Avril Lavigne performing ' Keep Holding On ' (Acoustic) 14.05.20"),
                         "Avril Lavigne performing ' Keep Holding On '")
        self.assertEqual(song.clean("Adele - Hello (Live at the BBC) [2016] 🎤 #music"), "Adele - Hello")

    def test_quoted_piece_is_the_title(self):
        ps = song.pieces("Avril Lavigne performing ' Keep Holding On ' (Acoustic) 14.05.20")
        best = max(ps, key=lambda p: p["title"])
        self.assertEqual(best["text"], "Keep Holding On")
        self.assertIn("Avril Lavigne", [p["text"] for p in ps])

    def test_candidates_without_lrclib(self):
        c = song.candidates(dict(title="Avril Lavigne performing ' Keep Holding On ' (Acoustic) 14.05.20",
                                 uploader="Some Uploader"))
        self.assertEqual(c[0], ("Avril Lavigne", "Keep Holding On"))

    def test_dedupe_artists(self):
        self.assertEqual(song.dedupe_artists("Avril Lavigne, Avril Lavigne"), "Avril Lavigne")
        self.assertEqual(song.dedupe_artists("Adele/Adele"), "Adele")
        self.assertEqual(song.dedupe_artists("Avril Lavigne - Topic"), "Avril Lavigne")
        self.assertEqual(song.dedupe_artists("Lady Gaga & Bradley Cooper"), "Lady Gaga & Bradley Cooper")


DUP = [{"id": 39950758, "trackName": "Keep Holding On", "artistName": "Avril Lavigne, Avril Lavigne",
        "albumName": "The Best Damn Thing", "duration": 240.0, "instrumental": False, "plainLyrics": "la",
        "syncedLyrics": "[00:01.00]la"}]


class Override(unittest.TestCase):
    def test_artist_title_override_is_not_doubled(self):
        with mock.patch.object(sources, "_get", lambda url, **kw: _Resp(DUP)):
            s = song.identify(job_with(dict(title="whatever", uploader="Some Uploader")),
                              artist="Avril Lavigne", title="Keep Holding On")
        self.assertEqual(s["artist"], "Avril Lavigne")
        self.assertEqual(s["title"], "Keep Holding On")
        self.assertTrue(s["confirmed"])
        self.assertFalse(s["needs_song"])

    def test_override_never_asks(self):
        with mock.patch.object(sources, "_get", lambda url, **kw: _Resp([])):
            s = song.identify(job_with(dict(title="whatever")), artist="Nobody", title="Unknown Song")
        self.assertFalse(s["needs_song"])
        self.assertEqual((s["artist"], s["title"]), ("Nobody", "Unknown Song"))


class Outcome(unittest.TestCase):
    def test_lyrics_stage_raises_needs_song(self):
        job = job_with(dict(title="my new song!! 🎸 jam session 2021", uploader="Bob", duration=120))
        with mock.patch.object(sources, "_get", fake_get), self.assertRaises(NeedsSong):
            lyrics.stage(job, None)
        self.assertEqual(Job.load(job.path).needs_song, song.load(job)["guesses"])

    def test_cli_exit_code_3(self):
        job = job_with(dict(title="Hallelujah | Jane Doe", uploader="Jane Doe", duration=280))
        job.done = ["download", "prepare", "separate"]
        job.save()
        with mock.patch.object(sources, "_get", fake_get), mock.patch("builtins.print") as out:
            code = cli.main(["run", str(job.path), "--to", "lyrics"])
        self.assertEqual(code, 3)
        line = next(c.args[0] for c in out.call_args_list if str(c.args[0]).startswith("NEEDS_SONG "))
        self.assertEqual(len(json.loads(line[len("NEEDS_SONG "):])["guesses"]), 3)

    def test_lrclib_down_is_an_error_not_a_question(self):
        def down(url, **kw):
            raise OSError("network down")
        with mock.patch.object(sources, "_get", down), self.assertRaises(KaraokeError) as e:
            song.identify(job_with(dict(title="Coldplay - Yellow")))
        self.assertNotIsInstance(e.exception, NeedsSong)


if __name__ == "__main__":
    unittest.main()
