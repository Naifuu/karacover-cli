"""--voice: with or without the singer's voice, and which video a job has. No models, no ffmpeg."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import align, check, cli, download, lyrics, prepare, render, separate, subs, verify  # noqa: E402
from karacover.util import Job  # noqa: E402

BEFORE = [download, prepare, separate, lyrics, verify, align, check, subs]


class Voice(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.dir)
        self.job = Job(dir=str(self.dir / "job"), url="x", video_id="abcdefghijk", title="Paper Boats", end=10.0)
        self.job.path.mkdir()
        self.job.done = list(cli.STAGES)
        self.job.save()

    def run_cli(self, *args) -> tuple[list[str], list[list[str]]]:
        """(stages that ran before the render, ffmpeg render commands)"""
        ran, cmds = [], []
        with contextlib.ExitStack() as st:
            for m in BEFORE:
                name = m.__name__.split(".")[-1]
                st.enter_context(mock.patch.object(m, "stage", lambda *a, _n=name, **k: ran.append(_n)))
            st.enter_context(mock.patch.object(render, "need", lambda tool: tool))
            st.enter_context(mock.patch.object(render, "video_size", lambda p: (1920, 1080)))
            st.enter_context(mock.patch.object(render, "run", lambda cmd, cwd=None: cmds.append(cmd)))
            st.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(cli.main(["run", str(self.job.path), *args]), 0)
        return ran, cmds

    def videos(self) -> dict:
        return Job.load(self.job.path).methods["videos"]

    def status(self) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["status", str(self.job.path)])
        return out.getvalue()

    def without(self):
        return str(self.dir / "Paper Boats - KARAOKE.mp4")

    def with_(self):
        return str(self.dir / "Paper Boats - KARAOKE with voice.mp4")

    def test_new_job_without_the_option_is_as_before(self):
        self.job.done = []
        self.job.save()
        ran, [cmd] = self.run_cli()
        self.assertEqual(ran, cli.STAGES[:-1])
        self.assertIn("instrumental.wav", cmd)
        self.assertNotIn("audio.wav", cmd)
        self.assertEqual(cmd[-1], self.without())
        self.assertEqual(self.run_cli(), ([], []))

    def test_new_job_with_the_voice_still_runs_every_stage(self):
        self.job.done = []
        self.job.save()
        ran, [cmd] = self.run_cli("--voice")
        self.assertEqual(ran, cli.STAGES[:-1])
        self.assertIn("audio.wav", cmd)
        self.assertNotIn("instrumental.wav", cmd)
        self.assertEqual(self.videos(), {"with_voice": self.with_()})

    def test_switching_redoes_only_the_render(self):
        self.run_cli("--from", "render")
        ran, [cmd] = self.run_cli("--voice")
        self.assertEqual((ran, cmd[-1]), ([], self.with_()))
        self.assertEqual(self.videos(), {"without_voice": self.without(), "with_voice": self.with_()})
        self.assertEqual(self.run_cli("--voice"), ([], []))  # both are there now
        self.assertEqual(self.run_cli(), ([], []))
        self.assertIn(f"video:  without the singer's voice ({self.without()})\n"
                      f"video:  with the singer's voice ({self.with_()})", self.status())

    def test_only_the_sound_and_the_name_differ(self):
        [a] = self.run_cli("--from", "render")[1]
        [b] = self.run_cli("--from", "render", "--voice")[1]
        self.assertEqual([(x, y) for x, y in zip(a, b, strict=True) if x != y],
                         [("instrumental.wav", "audio.wav"), (self.without(), self.with_())])

    def test_the_option_is_not_remembered(self):
        self.run_cli("--from", "render", "--voice")
        [cmd] = self.run_cli("--from", "render")[1]
        self.assertIn("instrumental.wav", cmd)

    def test_a_job_from_before_the_option_has_no_voice(self):
        self.assertIn("video:  without the singer's voice\n", self.status())
        self.assertEqual(self.run_cli(), ([], []))
        ran, cmds = self.run_cli("--voice")
        self.assertEqual((ran, len(cmds)), ([], 1))
        self.assertEqual(self.videos(), {"without_voice": None, "with_voice": self.with_()})

    def test_an_earlier_stage_makes_both_videos_out_of_date(self):
        self.run_cli("--voice")
        self.assertEqual(self.run_cli("--from", "subs")[0], ["subs"])
        self.assertEqual(self.videos(), {"without_voice": self.without()})
        self.assertEqual(len(self.run_cli("--voice")[1]), 1)

    def test_same_out_file_counts_as_replaced(self):
        self.run_cli("--from", "render", "--out", "a.mp4")
        self.run_cli("--voice", "--out", "a.mp4")
        self.assertEqual(self.videos(), {"with_voice": str(self.dir / "a.mp4")})

    def test_a_long_title_never_gives_both_one_name(self):
        for n in range(100, 125):
            self.job.title = "x" * n
            self.job.save()
            [a] = self.run_cli("--from", "render")[1]
            [b] = self.run_cli("--from", "render", "--voice")[1]
            self.assertNotEqual(a[-1], b[-1])
            self.assertTrue(b[-1].endswith(" with voice.mp4"))

    def test_the_job_file_stays_readable_for_older_versions(self):
        self.run_cli("--voice")
        data = json.loads(self.job.f("job.json").read_text(encoding="utf-8"))
        self.assertEqual(set(data), {f for f in Job.__dataclass_fields__})
        self.assertIn("videos", data["methods"])


if __name__ == "__main__":
    unittest.main()
