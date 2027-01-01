"""Cutting talk, jingles and applause: where a cut lies, when there is none, what happens to the files and what is said
about it. No models, no network, no ffmpeg; Jev's answers are played. All lyrics are made up."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import (align, beats, check, cli, cut, download, jev, listen, lyrics, models, prepare, render,  # noqa: E402
                       separate, stretches, subs, verify)
from karacover.util import Job, KaraokeError  # noqa: E402

TEXT = ["Silver river runs below", "Paper lanterns gently glow"]
SAID = {0: "welcome to the morning show", 5: "silver river runs below", 6: "paper lanterns gently glow"}
# what, seconds: a radio session. The same row is used as sound, as stretches and for Jev's answers
ROW = [("jingle", 4), ("talk", 4), ("silence", 1), ("music", 6), ("sing", 0), ("sing", 20), ("sing", 20), ("music", 5),
       ("audience", 5), ("jingle", 5)]
KIND = {"jingle": "jingle", "talk": "talk", "music": "song", "sing": "song", "audience": "audience"}


def recording():
    """(waves, sounds, beat, words) of ROW, 16 kHz."""
    sr, rng = listen.SR, np.random.default_rng(1)
    names, total = listen.names(), sum(d for _, d in ROW)
    n = total * sr
    t = np.arange(n) / sr
    tone = .1 * sum(np.sin(2 * np.pi * f * t) for f in (110, 220, 330))
    voice, inst = np.zeros(n), np.zeros(n)
    sounds = {k: np.zeros((len(names), n // listen.FRAME + 1)) for k in ("mix", "voice", "inst")}
    said, at = [], 0
    for i, (what, d) in enumerate(ROW):
        a, b, fa, fb = at * sr, (at + d) * sr, at * 25, (at + d) * 25
        if what in ("jingle", "music", "sing"):
            inst[a:b] = tone[a:b] * (4 if what == "jingle" else 1)
            for k in ("mix", "inst"):
                sounds[k][names.index("Music"), fa:fb] = .8
        if what in ("talk", "sing"):
            voice[a:b] = .1 * np.sin(2 * np.pi * 300 * t[a:b])
            label = "Male singing" if what == "sing" else "Male speech, man speaking"
            for k in ("mix", "voice"):
                sounds[k][names.index(label), fa:fb] = .7
        if what == "audience":
            inst[a:b] = .1 * np.diff(rng.standard_normal(d * sr + 1))          # no low notes in it
            for k in ("mix", "inst"):
                sounds[k][names.index("Applause"), fa:fb] = .8
        for j, w in enumerate(SAID.get(i, "").split()):
            said.append({"w": w, "s": at + .5 * j + (4 if i == 0 else 0), "e": at + .5 * j + .4 + (4 if i == 0 else 0),
                         "p": .9})
        at += d
    beat = np.zeros(total * 50)
    beat[::25] = .9
    waves = {k: x.astype(np.float32) for k, x in (("mix", voice + inst), ("voice", voice), ("inst", inst))}
    return waves, sounds, beat, said


def divided(start=0.0):
    waves, sounds, beat, said = recording()
    return stretches.divide(waves, sounds, listen.names(), beat, said, start)


def what_is(s, start=0.0):
    """Jev's right answer for a stretch."""
    at, middle = start, (s["start"] + s["end"]) / 2
    for what, d in ROW:
        at += d
        if middle < at:
            return KIND[what]


def answers(r, sure=.96, **other):
    """Five requests, all alike. other: {"talk": {...}}: other probabilities where the right answer is this kind"""
    def p(kind):
        rest = (1 - sure) / (len(cut.KINDS) - 1)
        return {**dict.fromkeys(cut.KINDS, rest), **{kind: sure}, **other.get(kind, {})}
    return [{q: p(what_is(r["stretches"][int(q)], r["start"])) for q in cut.questions(r, "x")}] * 5


class Stretches(unittest.TestCase):
    def test_the_row_is_found(self):
        S = divided()["stretches"]
        kinds = [(s["voice"], s["music"], s["crowd"]) for s in S if not stretches.silent(s)]
        self.assertEqual(kinds, [(0, True, False), (stretches.SPEAKING, False, False), (0, True, False),
                                 (stretches.SINGING, True, False), (0, True, False), (0, False, True), (0, True, False)])
        for s, at in zip([s for s in S if not stretches.silent(s)], (0, 4, 9, 15, 55, 60, 65)):
            self.assertAlmostEqual(s["start"], at, delta=.2)

    def test_times_are_source_time(self):
        a, b = divided()["stretches"], divided(3.5)["stretches"]
        self.assertEqual([round(s["start"] + 3.5, 2) for s in a], [s["start"] for s in b])

    def test_a_cut_keeps_the_first_and_the_last_sound(self):
        r = divided()
        start = {p["t"] for p in stretches.points(r, "start")}
        self.assertTrue(any(8.3 <= t <= 8.95 for t in start), start)           # in the pause before the music at 9
        self.assertFalse(any(9 <= t <= 9.5 for t in start), start)
        end = {p["t"] for p in stretches.points(r, "end")}
        self.assertTrue(any(60.5 <= t <= 61.3 for t in end), end)              # 1 s into the applause

    def test_music_that_starts_under_applause(self):
        sr = listen.SR
        names, n, t = listen.names(), 40 * sr, np.arange(40 * sr) / sr
        crowd = .1 * np.diff(np.random.default_rng(2).standard_normal(n + 1)) * (t < 10)
        notes = .03 * sum(np.sin(2 * np.pi * f * t) for f in (110, 165, 220)) * (t > 6)
        sounds = {k: np.zeros((len(names), n // listen.FRAME + 1)) for k in ("mix", "voice", "inst")}
        for k in ("mix", "inst"):
            sounds[k][names.index("Applause"), :250] = .8
            sounds[k][names.index("Music"), 250:] = .8                         # the model hears it only when they stop
        mix = (crowd + notes).astype(np.float32)
        r = stretches.divide({"mix": mix, "voice": mix * 0, "inst": mix}, sounds, names, np.zeros(2000), [])
        first = next(s for s in r["stretches"] if s["music"])
        self.assertAlmostEqual(first["start"], 6, delta=.25)
        self.assertTrue(first["crowd"])


class Decision(unittest.TestCase):
    def setUp(self):
        self.r = divided()

    def test_right_answers_give_both_cuts(self):
        got = cut.sides(self.r, answers(self.r))
        self.assertTrue(8.3 <= got["start"]["t"] <= 8.95)
        self.assertTrue(60.5 <= got["end"]["t"] <= 61.3)
        self.assertEqual((got["start"]["what"], got["end"]["what"]), (["jingle", "talk"], ["audience", "jingle"]))

    def test_all_song_is_no_cut(self):
        song = [{q: {**dict.fromkeys(cut.KINDS, .01), "song": .95} for q in cut.questions(self.r, "x")}] * 5
        got = cut.sides(self.r, song)
        self.assertEqual([got[s]["t"] for s in ("start", "end")], [None, None])

    def test_unsure_is_no_cut(self):
        half = {**dict.fromkeys(cut.KINDS, 0), "song": .6, "talk": .4}
        got = cut.sides(self.r, answers(self.r, talk=half, jingle=half))
        self.assertIsNone(got["start"]["t"])
        self.assertLess(got["start"]["sure"], cut.CERTAIN)

    def test_song_under_talk_stays(self):
        both = {**dict.fromkeys(cut.KINDS, .01), "song and something else": .95}
        got = cut.sides(self.r, answers(self.r, talk=both))
        self.assertLess(got["start"]["t"], 4.1)                # only the jingle goes

    def test_only_the_wanted_side(self):
        self.assertEqual(list(cut.sides(self.r, answers(self.r), ["end"])), ["end"])


class Request(unittest.TestCase):
    def setUp(self):
        self.r = divided()
        self.state = cut.state(self.r, TEXT, {"title": "Morning session"})

    def test_what_jev_reads(self):
        rows = self.state["recording"]
        talk = next(x for x in rows if x["voice"] == "speaking")
        self.assertEqual(talk["words"], "welcome to the morning show")
        self.assertEqual(talk["published_lyrics"], "0 of 5 written words; none of the published lines")
        self.assertTrue(talk["how_it_ends"].startswith("it stops, then 1."))
        song = next(x for x in rows if x["voice"] == "singing")
        self.assertIn("lines 1 to 2", song["published_lyrics"])
        self.assertIn("120 beats per minute, steady", song["beat"])
        json.dumps(self.state)

    def test_every_sounding_stretch_is_asked_in_changing_order(self):
        a, b = cut.questions(self.r, "1"), cut.questions(self.r, "2")
        self.assertEqual([int(k) for k in a], [i for i, s in enumerate(self.r["stretches"]) if not stretches.silent(s)])
        self.assertTrue(all(set(q["criteria"]) == set(cut.KINDS) for q in a.values()))
        self.assertNotEqual([list(q["criteria"]) for q in a.values()], [list(q["criteria"]) for q in b.values()])

    def test_ask_all_puts_split_requests_together(self):
        seen = []

        def ask(body, key, until):
            seen.append(len(body["questions"]))
            return {k: dict.fromkeys(q["criteria"], 1 / 6) for k, q in body["questions"].items()}
        with mock.patch.object(jev, "LETTERS", len(json.dumps(self.state)) + 2500):
            got = jev.ask_all(self.state, [cut.questions(self.r, str(n)) for n in range(5)], "k", ask)
        self.assertGreater(len(seen), 5)
        self.assertTrue(all(set(g) == set(cut.questions(self.r, "0")) for g in got))


class Folder(unittest.TestCase):
    """A job folder with real sound files: 70 s, a click every second."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.dir)
        self.sr = 8000
        y = np.zeros((70 * self.sr, 2), np.int16)
        y[::self.sr] = 9000
        for path, k in (("audio.wav", 1), ("vocals.wav", 2), ("instrumental.wav", 3)):
            (self.dir / "job").mkdir(exist_ok=True)
            soundfile.write(str(self.dir / "job" / path), y // k, self.sr, subtype="PCM_16")
        said = [{"w": w, "s": s, "e": s + .5, "p": .9} for w, s in (("welcome", 4.0), ("silver", 20.0), ("bye", 66.0))]
        self.write("transcript.json", {"model": "medium.en", "mode": "plain+vad", "words": said,
                                       "audio": verify.fingerprint(self.dir / "job" / "vocals.wav")})
        self.write("song.json", {"artist": "A", "title": "Paper Boats", "lyrics_source": {"name": "lrclib"}})
        self.write("lyrics.official.txt", "\n".join(TEXT))
        self.job = Job(dir=str(self.dir / "job"), url="x", video_id="abcdefghijk", title="Paper Boats", start=2.0, end=72.0,
                       fps=25, done=["download", "prepare", "separate", "lyrics"], methods={"given": {}}, beat=.5)
        self.job.save()

    def write(self, name, what):
        text = what if isinstance(what, str) else json.dumps(what)
        (self.dir / "job" / name).write_text(text, encoding="utf-8")

    def read(self, name):
        return json.loads((self.dir / "job" / name).read_text(encoding="utf-8"))

    def bytes(self):
        return {f: (self.dir / "job" / f).read_bytes() for f in cut.FILES}


class Apply(Folder):
    def test_all_sounds_are_cut_alike(self):
        cut.apply(self.job, 12.0, 62.0)                        # source time: 10 to 60 in the files
        for name, k in (("audio.wav", 1), ("vocals.wav", 2), ("instrumental.wav", 3)):
            y, sr = soundfile.read(str(self.job.f(name)), dtype="int16")
            self.assertEqual((len(y), sr), (50 * self.sr, self.sr))
            self.assertEqual(np.flatnonzero(y[:, 0])[:3].tolist(), [0, sr, 2 * sr])
            self.assertEqual(y[0, 0], 9000 // k)
        job = Job.load(self.job.path)
        self.assertEqual((job.start, job.end, job.beat), (12.0, 62.0, None))
        self.assertEqual(job.done, ["download", "prepare", "separate", "lyrics"])

    def test_the_old_transcript_is_not_used_for_the_cut_voice(self):
        """It is used without a cut, so a job with nothing to cut is transcribed once."""
        self.assertEqual(len(verify.transcribe(self.job, "medium.en")), 3)
        cut.apply(self.job, 12.0, None)
        self.assertNotEqual(self.read("transcript.json")["audio"], verify.fingerprint(self.job.f("vocals.wav")))

    def test_start_is_a_whole_picture(self):
        cut.apply(self.job, 12.013, None)
        self.assertEqual(self.job.start, 12.0)
        self.assertEqual(self.job.end, 72.0)

    def test_the_cut_end_fades(self):
        y = np.full((70 * self.sr, 2), 9000, np.int16)
        soundfile.write(str(self.job.f("audio.wav")), y, self.sr, subtype="PCM_16")
        cut.apply(self.job, None, 62.0)
        y = soundfile.read(str(self.job.f("audio.wav")), dtype="int16")[0][:, 0]
        self.assertEqual((y[int(59.6 * self.sr)], y[-1]), (9000, 0))

    def test_stopped_half_way(self):
        with mock.patch.object(cut.os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            cut.apply(self.job, 12.0, None)
        self.assertEqual(Job.load(self.job.path).done, ["download"])


class Stage(Folder):
    def run_stage(self, ask=None, key="k", hear=None):
        r = {}

        def heard(job, words):
            r["r"] = divided(job.start)
            return r["r"]
        out = io.StringIO()
        with mock.patch.object(cut, "_hear", hear or heard), mock.patch.object(jev, "api_key", lambda: key), \
                mock.patch.object(jev, "ask_all", ask or (lambda state, versions, key: answers(r["r"]))), \
                mock.patch.object(cut, "duration", lambda p: 75.0), \
                mock.patch.object(cut, "_words", lambda job, m: []), \
                contextlib.redirect_stdout(out):
            cut.stage(self.job, "medium.en")
        return out.getvalue()

    def test_cut_is_made_and_told(self):
        log = self.run_stage()
        c = Job.load(self.job.path).methods["cut"]
        self.assertEqual((c["start_by"], c["end_by"], c["duration"], c["note"]), ("jev", "jev", 75.0, ""))
        self.assertEqual([x["what"] for x in c["cut"]], [["jingle", "talk"], ["audience", "jingle"]])
        self.assertEqual((c["cut"][0]["from"], c["cut"][0]["to"]), (0.0, c["start"]))
        self.assertEqual((c["cut"][1]["from"], c["cut"][1]["to"]), (c["end"], 75.0))
        self.assertTrue(10.3 <= c["start"] <= 11 and 62 <= c["end"] <= 63.4)   # 2 s later than in the files
        self.assertRegex(log, r"cut: 0:00\.0-0:10\.\d: jingle and talk")
        self.assertRegex(log, r"cut: 1:0\d\.\d-1:15\.0: applause or audience and jingle")
        self.assertEqual(json.loads(cut.line(self.job).removeprefix("CUT ")), c)

    def test_a_made_cut_is_not_made_again(self):
        self.run_stage()
        before = self.bytes(), dict(self.job.methods["cut"])
        self.run_stage()
        self.assertEqual(before, (self.bytes(), self.job.methods["cut"]))

    def untouched(self, note, **kw):
        before = self.bytes()
        log = self.run_stage(**kw)
        c = self.job.methods["cut"]
        self.assertEqual(self.bytes(), before)
        self.assertEqual((c["start"], c["end"], c["cut"]), (2.0, 72.0, []))
        self.assertIn(note, c["note"])
        self.assertIn(note, log)

    def test_no_key(self):
        self.untouched(jev.KEY, key=None)

    def test_jev_fails(self):
        def ask(*a):
            raise jev.JevError("timeout")
        self.untouched("Jev failed (timeout)", ask=ask)

    def test_a_model_is_missing(self):
        def hear(*a):
            raise ConnectionError("HTTPSConnectionPool(host='x')")
        self.untouched("download failed (ConnectionError)", hear=hear)

    def test_unsure(self):
        half = {**dict.fromkeys(cut.KINDS, 0), "song": .5, "other": .5}
        self.untouched("unsure about the start and the end",
                       ask=lambda *a: answers(divided(2.0), talk=half, jingle=half, audience=half))

    def test_lyrics_of_another_song(self):
        self.write("lyrics.official.txt", "Nothing here was ever heard")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KaraokeError):
            cut._words(self.job, "medium.en")
        self.write("song.json", {"lyrics_source": {"name": "manual"}})         # --lyrics FILE: taken as it is
        self.assertEqual([w["w"] for w in cut._words(self.job, "medium.en")], ["welcome", "silver", "bye"])

    def test_both_sides_by_hand(self):
        self.job.methods["given"] = {"start": 2.0, "end": 72.0}
        with mock.patch.object(cut, "sides", side_effect=AssertionError):
            self.run_stage()
        c = self.job.methods["cut"]
        self.assertEqual((c["start_by"], c["end_by"], c["cut"]), ("user", "user", []))

    def test_one_side_by_hand(self):
        self.job.methods["given"] = {"start": 2.0, "end": None}
        self.run_stage()
        c = self.job.methods["cut"]
        self.assertEqual((c["start"], c["start_by"], c["end_by"], len(c["cut"])), (2.0, "user", "jev", 1))

    def test_a_failure_while_replacing_stops_the_run(self):
        with mock.patch.object(cut.os, "replace", side_effect=OSError("disk full")), self.assertRaises(KaraokeError):
            self.run_stage()
        self.assertEqual(Job.load(self.job.path).done, ["download"])


class Prepare(Folder):
    def sides(self, start=None, end=None, trim="auto"):
        cmds = []
        with mock.patch.multiple(prepare, video_fps=lambda p: 25, duration=lambda p: 75.0, need=lambda t: t,
                                 auto_trim=lambda job: (1.0, 70.0), run=lambda cmd: cmds.append(cmd)), \
                contextlib.redirect_stdout(io.StringIO()):
            prepare.stage(self.job, start, end, trim)
        return self.job.start, self.job.end

    def test_each_given_side_wins_alone(self):
        self.assertEqual(self.sides(), (1.0, 70.0))
        self.assertEqual(self.sides(start=9), (9, 70.0))
        self.assertEqual(self.sides(end=60), (1.0, 60))
        self.assertEqual(self.sides(0, 60), (0, 60))
        self.assertEqual(self.sides(trim="silence"), (1.0, 70.0))
        self.assertEqual(self.sides(trim="none"), (0.0, 75.0))
        self.assertEqual(self.sides(start=9, trim="none"), (9, 75.0))
        self.assertEqual(self.job.methods["given"], {"start": 9, "end": None})
        with self.assertRaises(KaraokeError):
            self.sides(start=80)

    def test_an_old_cut_is_forgotten(self):
        self.job.methods["cut"] = {"cut": []}
        self.sides()
        self.assertNotIn("cut", self.job.methods)


class Cli(Folder):
    MADE = {"start": 8.84, "end": 197.5, "duration": 207.0, "start_by": "jev", "end_by": "silence",
            "cut": [{"from": 0.0, "to": 8.84, "what": ["jingle", "talk"]}], "note": ""}

    def run_cli(self, *args, code=0):
        """(stages that ran, whether the automatic cut was asked for, output)"""
        ran, asked = [], []

        def made(job, model):
            self.assertNotIn("verify", ran)                    # the cut comes first
            asked.append(True)
            job.methods["cut"] = self.MADE
        out = io.StringIO()
        with contextlib.ExitStack() as st:
            for m in (download, prepare, separate, lyrics, verify, align, check, subs, render):
                name = m.__name__.split(".")[-1]
                st.enter_context(mock.patch.object(m, "stage", lambda *a, _n=name, **k: ran.append(_n)))
            st.enter_context(mock.patch.object(cut, "stage", made))
            st.enter_context(mock.patch.object(prepare, "auto_trim", lambda job: (2.01, 72.0)))
            st.enter_context(contextlib.redirect_stdout(out))
            self.assertEqual(cli.main(["run", str(self.job.path), *args]), code)
        return ran, asked, out.getvalue()

    def finished(self, **methods):
        self.job.done, self.job.methods = list(cli.STAGES), {"videos": {"without_voice": "x"}, **methods}
        self.job.save()

    def lines(self, out):
        return [x for x in out.splitlines() if x.startswith("CUT ")]

    def test_without_jev_nothing_is_new(self):
        ran, asked, out = self.run_cli("--from", "download")
        self.assertEqual((ran, asked, self.lines(out)), (cli.STAGES, [], []))

    def test_with_jev(self):
        ran, asked, out = self.run_cli("--jev")
        self.assertEqual((asked, len(self.lines(out))), ([True], 1))
        self.assertEqual(json.loads(self.lines(out)[0][4:]), self.MADE)
        ran, asked, out = self.run_cli("--jev", "--from", "render")            # the same job again: told again, not redone
        self.assertEqual((ran, len(self.lines(out))), (["render"], 1))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["status", str(self.job.path)])
        self.assertIn("cut:   0:00.0-0:08.8: jingle and talk", out.getvalue())

    def test_trim_silence_and_none_switch_it_off(self):
        for how in ("silence", "none"):
            _, asked, out = self.run_cli("--jev", "--trim", how, "--from", "verify")
            self.assertEqual((asked, self.lines(out)), ([], []))

    def test_old_job_gets_its_cut(self):
        for before in ({}, {"jev_wanted": True}):
            self.finished(**before)
            ran, asked, out = self.run_cli("--jev", "--from", "render")
            self.assertEqual((ran, asked), (cli.STAGES[cli.STAGES.index("verify"):], [True]))
        self.assertIn("no automatic cut yet", out)

    def test_old_job_cut_by_hand_stays(self):
        self.job.start = 9.0                                   # the automatic trim would be 2.01 to 72
        self.finished(jev_wanted=True)
        ran, asked, out = self.run_cli("--jev", "--from", "render")
        self.assertEqual((ran, self.lines(out)), (["render"], []))

    def test_old_job_with_the_cut_switched_off(self):
        for how in ("silence", "none"):
            self.finished(jev_wanted=True, trim_wanted=how)
            self.assertEqual(self.run_cli("--jev", "--from", "render")[0], ["render"])

    def test_switching_an_automatic_cut_off_starts_from_the_source(self):
        self.finished(jev_wanted=True, trim_wanted="auto", cut=self.MADE)
        ran, asked, _ = self.run_cli("--trim", "silence")
        self.assertEqual((ran[0], asked), ("prepare", []))

    def test_the_same_times_again_change_nothing(self):
        self.finished(given={"start": 9.0, "end": None})
        self.assertEqual(self.run_cli("--start", "9", "--from", "render")[0], ["render"])
        self.assertEqual(self.run_cli("--start", "9", "--end", "60")[0][0], "prepare")


class Listen(unittest.TestCase):
    def test_answers_stay_at_their_time(self):
        """A stand-in model that hears "music" wherever the level is high."""
        import torch

        class Model:
            def __call__(self, mel):
                p = torch.zeros(mel.shape[0], listen.FRAMES, len(listen.names()))
                loud = torch.nn.functional.adaptive_avg_pool1d(mel[:, 0].mean(-1)[:, None], listen.FRAMES)[:, 0]
                p[:, :, 3] = (loud > 0).float()
                return p
        y = np.zeros(23 * listen.SR, np.float32)
        y[7 * listen.SR:9 * listen.SR] = .5 * np.sin(np.arange(2 * listen.SR) * .3)
        with mock.patch.object(listen, "_load", lambda device: Model()), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(listen, "_mel", lambda w: (w.abs().unfold(1, 400, 160).mean(-1) - .01)[:, None, :, None]):
            got = listen.hear({"mix": y})["mix"]
        self.assertEqual(got.shape, (447, 23 * 25 + 1))
        on = np.flatnonzero(got[3] > .5)
        self.assertTrue(abs(on[0] / 25 - 7) < .1 and abs(on[-1] / 25 - 9) < .1)

    def test_the_model_file_has_a_checksum(self):
        url, sha, _ = models.FILES["BEATs_strong_1.pt"]
        self.assertTrue(url.startswith("https://github.com/") and len(sha) == 64)


if __name__ == "__main__":
    unittest.main()
