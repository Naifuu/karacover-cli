"""Words and timing: the methods, their fallbacks and what is recorded about them (no models, no network).

Jev is played by a small server on this machine; all lyrics are made up.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import align, check, cli, facts, heard, jev, models, standard, syllables, words  # noqa: E402
from karacover.util import Job  # noqa: E402

SECRET = "vck-made-up-key-123"
LINES = [["Silver", "river", "so", "runs", "below"], ["Paper", "lanterns", "gently", "glow"]]


def evidence() -> dict:
    """'so' is published but nobody heard it and there is no time for it; 'all' is sung but not published. All
    recognisers wrote 'wooden' for 'Paper'."""
    ws, heard, t = [], [], 1.0
    for li, line in enumerate(LINES):
        for w in line:
            skipped = w == "so"
            d = 0.02 if skipped else 0.4
            ws.append({"id": f"w{len(ws)}", "w": w, "line": li, "s": round(t, 2), "n_sounds": 4,
                       "place": {"a": t, "b": t + d, "pitch": d, "db": 0.0},
                       "rank_singing_model": [18, 20] if skipped else [0, 20], "letter_models": {},
                       "votes": {}, "t": [t, t + d], "sung": True})
            if not skipped:
                heard.append({"w": "wooden" if w == "Paper" else w, "s": round(t, 2), "e": round(t + d, 2), "p": 0.9})
            if w == "gently":
                heard.append({"w": "all", "s": round(t + 0.5, 2), "e": round(t + 0.9, 2), "p": 0.9})
                t += 0.5
            t += d + 0.1
        t += 1.0
    names = [f"{m}/{k}" for m in words.MODELS for k in ("stem", "mix")]
    al = next(x for x in heard if x["w"] == "all")
    n = int(t * 100) + 200
    return {"words": ws, "far": [], "transcripts": {k: heard for k in names}, "sounds": [],
            "loudness": [-17.0] * n, "breath": [0.0] * n,
            "extra": [{"id": "c0", "w": "all", "after": "w7", "line": 1, "s": al["s"], "e": al["e"],
                       "heard_by": {k: 0.9 for k in names}, "similar_line": False, "place": None,
                       "rank_singing_model": [0, 20], "letter_models": {}}]}


def measured() -> dict:
    ev, i, draft, timed = evidence(), 0, [], []
    for line in LINES:
        ws = [ev["words"][i + k] for k in range(len(line))]
        i += len(line)
        draft.append({"text": " ".join(line), "words": [{"w": w["w"], "t": w["t"], "ti": None} for w in ws]})
        timed.append([{"w": w["w"], "start": w["t"][0], "end": w["t"][1]} for w in ws])
    return {"draft": {"lines": draft}, "timed": timed, "evidence": ev, "video": {"title": "Made up", "kind": "live"},
            "source": "\n".join(" ".join(l) for l in LINES)}


def job_with_lyrics() -> Job:
    job = Job(dir=tempfile.mkdtemp())
    text = "\n".join(" ".join(l) for l in LINES) + "\n"
    job.f("lyrics.txt").write_text(text, encoding="utf-8")
    job.f("lyrics.source.txt").write_text(text, encoding="utf-8")
    job.save()
    return job


@contextlib.contextmanager
def server(answer):
    """answer(body, number of the request) -> (status, headers, bytes); yields the received requests."""
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            got.append({"key": self.headers["Authorization"], "raw": raw, "body": json.loads(raw)})
            status, headers, data = answer(got[-1]["body"], len(got))
            with contextlib.suppress(OSError):               # the client may have given up
                self.send_response(status)
                for k, v in {"Content-Length": str(len(data)), **headers}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        with mock.patch.object(jev, "URL", f"http://127.0.0.1:{s.server_port}/"):
            yield got
    finally:
        s.shutdown()
        s.server_close()


def says(p):
    """A good answer: the text with 'wooden' has the certainty p, the text of the rules the rest. All of it is the song."""
    def answer(body, n):
        out = {}
        for q, x in body["questions"].items():
            c = x["criteria"]
            if "the song" in c:
                out[q] = {"probabilities": {k: float(k == "the song") for k in c}}
                continue
            new = next((k for k, v in c.items() if v.startswith("wooden lanterns gently all")), None)
            old = next(k for k, v in c.items() if v in (Words.CHECKED[0].lower(), Words.CHECKED[1].lower()))
            out[q] = {"probabilities": {k: p if k == new else (1 - p if new else 1) if k == old else 0 for k in c}}
        return 200, {}, json.dumps({"answers": out}).encode()
    return answer


def with_key(value=SECRET):
    return mock.patch.dict(os.environ, {jev.KEY: value})


class Words(unittest.TestCase):
    def stage(self, **kw):
        """words.stage on the made-up song: (job, everything that was printed)"""
        job, out = job_with_lyrics(), io.StringIO()
        with mock.patch.object(words, "measure", lambda *a: measured()), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            words.stage(job, [], "medium.en", **kw)
        return Job.load(job.path), out.getvalue()

    def lyrics(self, job):
        return job.f("lyrics.txt").read_text(encoding="utf-8").splitlines()

    CHECKED = ["Silver river runs below", "Paper lanterns gently all glow"]

    def fails(self, answer, why, **patches):
        """Jev fails: the rules decide, one clear line, no key anywhere."""
        with server(answer) as got, with_key(), mock.patch.multiple(jev, **{"PATIENCE": 20, **patches}):
            job, out = self.stage(use_jev=True)
        self.assertEqual(job.methods["words"], "rules")
        self.assertIn(f"Jev failed ({why})", job.methods["words_note"])
        self.assertIn("own rules decided 3 unclear words", job.methods["words_note"])
        self.assertEqual(out.count("Jev failed"), 1)
        self.assertEqual(self.lyrics(job), self.CHECKED)
        self.assertNotIn(SECRET, out + "".join(p.read_text(encoding="utf-8") for p in job.path.glob("*.*")))
        return got

    def test_rules(self):
        its = facts.items(evidence())
        self.assertEqual([(x["word"], x["kind"]) for x in its], [("so", "text"), ("Paper", "text"), ("all", "extra")])
        self.assertEqual(facts.rules(its), ({"w2"}, {"c0"}))

    def test_jev_decides(self):
        with server(says(0.9)) as got, with_key():
            job, out = self.stage(use_jev=True)
        self.assertEqual(job.methods["words"], "jev")
        self.assertIn("questions and changed 1 places", out)
        self.assertEqual(self.lyrics(job), ["Silver river runs below", "Wooden lanterns gently all glow"])
        self.assertEqual(len(got), jev.ANSWERS)
        self.assertEqual({g["key"] for g in got}, {f"Bearer {SECRET}"})
        self.assertEqual({g["body"]["model"] for g in got}, {jev.MODEL})
        state = got[0]["body"]["state"]
        self.assertEqual(state["published_lyrics"], ["1. Silver river so runs below", "2. Paper lanterns gently glow"])
        self.assertEqual(state["recording"]["title"], "Made up")
        self.assertNotIn(SECRET.encode(), got[0]["raw"])
        self.assertNotIn(SECRET, out + "".join(p.read_text(encoding="utf-8") for p in job.path.glob("*.*")))

    def test_the_most_likely_answer_can_be_the_text_of_the_rules(self):
        with server(says(0.4)), with_key():
            job, _ = self.stage(use_jev=True)
        self.assertEqual(self.lyrics(job), self.CHECKED)

    def test_the_mean_of_the_answers_counts(self):
        for wobbly, first in (([0.0, 0.0, 0.0, 1.0, 1.0], "Paper"), ([0.0, 0.0, 1.0, 1.0, 1.0], "Wooden")):
            with self.subTest(first), server(lambda b, n: says(wobbly[n - 1])(b, n)), with_key(), \
                    mock.patch.object(jev, "AT_ONCE", 1):
                job, _ = self.stage(use_jev=True)
            self.assertEqual(self.lyrics(job)[1], f"{first} lanterns gently all glow")

    def test_no_line_left_keeps_the_rules(self):
        """Jev calls every place talk: that is no answer for a song."""
        def talk(body, n):
            return 200, {}, json.dumps({"answers": {q: {"probabilities": {
                k: float(k == "talk") if "talk" in x["criteria"] else 1 / len(x["criteria"]) for k in x["criteria"]}}
                for q, x in body["questions"].items()}}).encode()
        self.fails(talk, "no line was left")

    def test_no_key(self):
        with mock.patch.object(jev, "api_key", lambda: None):
            job, out = self.stage(use_jev=True)
        self.assertEqual(job.methods["words"], "rules")
        self.assertIn("Jev skipped: no AI_GATEWAY_API_KEY; own rules decided 3 unclear words", out)
        self.assertEqual(self.lyrics(job), self.CHECKED)

    def test_without_the_option_nothing_is_sent(self):
        with server(says(0.9)) as got, with_key():
            job, out = self.stage()
        self.assertEqual((job.methods["words"], got), ("rules", []))
        self.assertIn("words: own rules decided 3 unclear words", out)

    def test_refused_key_and_no_credit_are_not_repeated(self):
        for status, why in ((401, "the key was refused"), (402, "no credit left"), (403, "access refused")):
            with self.subTest(status):
                body = f'{{"error": "bad key {SECRET}"}}'.encode()
                self.assertEqual(len(self.fails(lambda b, n: (status, {}, body), why)), 1)

    def test_rate_limit(self):
        self.fails(lambda b, n: (429, {"Retry-After": "999"}, b"{}"), "rate limit")

    def test_rate_limit_that_ends(self):
        good = says(0.9)
        with server(lambda b, n: (429, {}, b"{}") if n == 1 else good(b, n)), with_key(), \
                mock.patch.object(jev.time, "sleep"):
            job, _ = self.stage(use_jev=True)
        self.assertEqual(job.methods["words"], "jev")

    def test_server_error(self):
        self.fails(lambda b, n: (500, {}, b"oops"), "HTTP 500", PATIENCE=0.5)

    def test_timeout(self):
        stop = threading.Event()

        def slow(body, n):
            stop.wait(5)
            return 200, {}, b"{}"
        try:
            self.fails(slow, "timeout", TIMEOUT=0.2, PATIENCE=1.1)
        finally:
            stop.set()

    def test_unusable_answers(self):
        def one(v):
            return lambda b, n: (200, {}, json.dumps({"answers": {
                q: {"probabilities": dict.fromkeys(x["criteria"], v)} for q, x in b["questions"].items()}}).encode())
        for bad in (*(lambda b, n, d=d: (200, {}, d) for d in (b"not json", b"[]", b"{}", b'{"answers": {"q0": {}}}')),
                    one("yes"), one(7), one(None), one(0)):
            with self.subTest():
                self.fails(bad, "the answer could not be read")

    def test_evidence_saved_before_this_version(self):
        old = {k: v for k, v in measured().items() if k not in ("source", "video")}
        with server(says(0.9)), with_key():
            self.assertEqual(words.decide(old, True)["method"], "jev")

    def test_no_connection(self):
        with with_key(), mock.patch.multiple(jev, URL="http://127.0.0.1:9/", PATIENCE=0.5, TIMEOUT=0.3):
            job, _ = self.stage(use_jev=True)
        self.assertEqual(job.methods["words"], "rules")

    def test_key_that_cannot_be_sent(self):
        for bad in ("two\nlines", "schlüssel\u2026"):
            with self.subTest(bad), with_key(bad):
                job, out = self.stage(use_jev=True)
                self.assertIn("Jev failed (the request could not be made; check the key)", out)
                self.assertNotIn(bad, out)

    def test_evidence_fails_keeps_the_plain_check(self):
        job, out = job_with_lyrics(), io.StringIO()
        with mock.patch.object(words, "measure", side_effect=RuntimeError("no such model")), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            words.stage(job, [], "medium.en")
        self.assertEqual(job.methods["words"], "verify")
        self.assertIn("finer word check failed (RuntimeError: no such model); using the lyrics of the plain check",
                      out.getvalue())
        self.assertEqual(self.lyrics(job), [" ".join(l) for l in LINES])
        self.assertFalse(job.f("words.json").exists())

    def test_edited_lyrics_win(self):
        with mock.patch.object(jev, "api_key", lambda: None):
            job, _ = self.stage(use_jev=True)
        self.assertIsNotNone(words.load(job))
        job.f("lyrics.txt").write_text("Something else\n", encoding="utf-8")
        self.assertIsNone(words.load(job))


def said(text: str, start: float = 1.0, p: float = 0.9) -> list[dict]:
    return [{"w": w, "s": round(start + 0.4 * i, 2), "e": round(start + 0.4 * i + 0.35, 2), "p": p}
            for i, w in enumerate(text.split())]


class Heard(unittest.TestCase):
    TEXT = "Silver river runs below\nPaper lanterns gently glow\nNobody will ever know\n"

    def draft(self, transcripts):
        return standard.follow(self.TEXT, heard.merge(transcripts))

    def test_a_line_that_one_transcript_lost_stays(self):
        full = said("silver river runs below paper lanterns gently glow nobody will ever know")
        lost = full[:4] + full[8:]
        for names in ("abcdef", "fedcba"):                   # also if the first one lost it
            d = self.draft({n: lost if n in "ab" else full for n in names})
            self.assertEqual([l["text"] for l in d["lines"]], self.TEXT.split("\n")[:3])

    def test_what_only_one_transcript_wrote_is_ignored(self):
        full, odd = said("silver river runs below"), said("silver river runs below thanks for watching")
        got = heard.merge({"a": full, "b": full, "c": odd})
        self.assertEqual([w["w"] for w in got], ["silver", "river", "runs", "below"])

    def test_other_spellings_are_kept(self):
        a, b = said("silver river runs below"), said("silver liver runs below")
        got = heard.merge({"a": a, "b": a, "c": a, "d": b, "e": b})
        self.assertEqual((got[1]["w"], got[1]["alts"]), ("river", ["liver", "river"]))

    def test_an_ad_lib_needs_most_transcripts(self):
        full = said("silver river runs below oh paper lanterns gently glow")
        without = [w for w in full if w["w"] != "oh"]
        for n, there in ((3, False), (4, True)):
            d = self.draft({k: full if i < n else without for i, k in enumerate("abcdef")})
            self.assertEqual("Oh" in [l["text"] for l in d["lines"]], there)

    def test_the_plain_check_is_the_floor(self):
        d = self.draft({"a": said("silver river runs below nobody will ever know")})
        self.assertEqual(len(d["lines"]), 2)
        silent = np.zeros(1000, bool)
        self.assertIn("left out", words.keep_lines(d, self.TEXT.splitlines(), silent, [])[0])
        self.assertEqual(len(d["lines"]), 2)
        d["lines"][1]["words"][0]["t"] = [6.0, 6.3]          # 3 s of voice without a word
        notes = words.keep_lines(d, self.TEXT.splitlines(), ~silent, [])
        self.assertEqual([l["text"] for l in d["lines"]], self.TEXT.splitlines())
        self.assertIn("kept", notes[0])
        self.assertEqual(words.keep_lines(d, self.TEXT.splitlines(), ~silent, []), [])

    def test_a_line_only_the_plain_check_heard(self):
        d = self.draft({"a": said("silver river runs below nobody will ever know")})
        loud = np.zeros(1000, bool)
        loud[600:760] = True                                 # after both lines: not in the gap between them
        self.assertIn("kept", words.keep_lines(d, self.TEXT.splitlines(), loud, said("paper lanterns gently glow", 6))[0])
        self.assertEqual(len(d["lines"]), 3)

    def test_no_single_word_out_of_a_longer_stretch(self):
        its = [{"id": f"c{i}", "gap": 3, "stretch": 6} for i in range(6)] + [{"id": "d", "gap": 5, "stretch": 1}]
        self.assertEqual(facts.whole_stretches(its, {"c1", "d"}), {"d"})
        self.assertEqual(facts.whole_stretches(its, {f"c{i}" for i in range(5)}), {f"c{i}" for i in range(5)})


class Key(unittest.TestCase):
    def read(self, text, env=None):
        d = Path(tempfile.mkdtemp())
        (d / ".env").write_text(text, encoding="utf-8")
        with mock.patch.object(jev.Path, "cwd", lambda: d), \
                mock.patch.object(jev, "__file__", str(d / "a" / "b" / "c.py")), with_key(env or ""):
            return jev.api_key()

    def test_env_file(self):
        for text in ("AI_GATEWAY_API_KEY=abc\n", "OTHER=1\nexport AI_GATEWAY_API_KEY = 'abc' # note\n",
                     '\ufeffAI_GATEWAY_API_KEY="abc"', "AI_GATEWAY_API_KEY=abc  # note"):
            with self.subTest(text):
                self.assertEqual(self.read(text), "abc")

    def test_none(self):
        for text in ("", "AI_GATEWAY_API_KEY=\n", "#AI_GATEWAY_API_KEY=abc\n", "AI_GATEWAY_API_KEY= # empty"):
            with self.subTest(text):
                self.assertIsNone(self.read(text))

    def test_environment_wins(self):
        self.assertEqual(self.read("AI_GATEWAY_API_KEY=abc", env="xyz"), "xyz")


def lines_at(t: float) -> list[dict]:
    out = []
    for line in LINES:
        ws = []
        for w in line:
            ws.append({"w": w, "start": round(t, 3), "end": round(t + 0.3, 3)})
            t += 0.4
        out.append({"text": " ".join(line), "words": ws})
    return out


class Options(unittest.TestCase):
    """What the command line hands to the stages; the stages themselves do nothing here."""
    def run_cli(self, job, *args):
        got = {}
        from karacover import cut, verify
        with mock.patch.object(verify, "stage", lambda *a, use_jev: got.update(jev=use_jev)), \
                mock.patch.object(cut, "stage", lambda *a: None), \
                mock.patch.object(align, "stage", lambda j, m, timing, v: got.update(timing=timing)), \
                mock.patch.object(cli, "lyrics_changed", lambda *a: False), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["run", str(job.path), "--to", "align", *args]), 0)
        return got

    def test_defaults_and_options(self):
        job = job_with_lyrics()
        job.done = ["download", "prepare", "separate", "lyrics"]
        job.save()
        self.assertEqual(self.run_cli(job), {"jev": False, "timing": "standard"})
        self.assertEqual(self.run_cli(job), {})              # nothing left to do
        self.assertEqual(self.run_cli(job, "--timing", "singing"), {"timing": "singing"})
        self.assertEqual(self.run_cli(job, "--jev"), {"jev": True, "timing": "singing"})


class Timing(unittest.TestCase):
    def stage(self, wanted, standard_=None, singing_=None):
        job, out = job_with_lyrics(), io.StringIO()

        def run(result, value):
            if isinstance(result, Exception):
                raise result
            return value
        with mock.patch.object(align, "_standard", lambda *a: run(standard_, (lines_at(1), {}))), \
                mock.patch.object(align, "_singing", lambda *a: run(singing_, lines_at(2))), \
                mock.patch.object(align, "_whisper", lambda *a: lines_at(3)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            align.stage(job, "medium.en", wanted)
        self.assertEqual(out.getvalue().count("timing:"), 1)
        self.assertIn(job.methods["timing_note"], out.getvalue())
        return align.method(job), align.load(job)[0]["words"][0]["start"], Job.load(job.path).methods

    def test_methods(self):
        self.assertEqual(self.stage("standard")[:2], ("standard", 1))
        self.assertEqual(self.stage("singing")[:2], ("singing", 2))

    def test_singing_fails(self):
        class OutOfMemoryError(RuntimeError):
            pass
        name, start, m = self.stage("singing", singing_=OutOfMemoryError("CUDA out of memory. Tried ..."))
        self.assertEqual((name, start, m["timing"]), ("standard", 1, "standard"))
        self.assertEqual(m["timing_note"], "singing timing failed (out of GPU memory); using the standard timing")

    def test_standard_fails(self):
        for wanted in ("standard", "singing"):
            name, start, m = self.stage(wanted, standard_=FileNotFoundError("model gone"))
            self.assertEqual((name, start), ("whisper", 3))
            self.assertIn("FileNotFoundError: model gone); using plain whisper alignment", m["timing_note"])

    def test_old_timing_files_are_read(self):
        job = job_with_lyrics()
        job.f("timing.json").write_text('{"lines": [{"text": "Silver", "words": [["Silver", 1.0, 1.5]]}]}',
                                        encoding="utf-8")
        self.assertEqual(align.load(job)[0]["words"], [{"w": "Silver", "start": 1.0, "end": 1.5}])
        self.assertEqual(align.method(job), "whisper")

    def test_report_and_status_name_the_methods(self):
        job = job_with_lyrics()
        job.f("timing.json").write_text(json.dumps({"method": "standard", "lines": lines_at(1)}), encoding="utf-8")
        job.methods = {"words": "rules", "words_note": "Jev skipped: no key", "timing": "standard",
                       "timing_note": "standard timing"}
        job.save()
        with mock.patch.object(check, "level_db", lambda p: np.full(800, -20.0)), \
                contextlib.redirect_stdout(io.StringIO()):
            check.stage(job)
        self.assertIn("- words: rules (Jev skipped: no key)\n- timing: standard (standard timing)",
                      job.f("check_report.md").read_text(encoding="utf-8"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["--work", str(job.path.parent), "status", job.path.name]), 0)
        self.assertIn("words:  rules (Jev skipped: no key)\ntiming: standard (standard timing)", out.getvalue())


class Memory(unittest.TestCase):
    def test_full_gpu_hands_over_to_the_processor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from karacover import sound
        used, out = [], io.StringIO()

        def work(device):
            used.append(device)
            if device == "cuda":
                raise torch.OutOfMemoryError("full")
            return "done"
        with mock.patch.object(sound, "device", lambda: "cuda"), contextlib.redirect_stdout(out), \
                mock.patch.object(sound, "only_free_memory", contextlib.nullcontext):
            self.assertEqual(sound.gpu_or_cpu(work), "done")
        self.assertEqual(used, ["cuda", "cpu"])
        self.assertIn("too little free GPU memory", out.getvalue())


class ModelFiles(unittest.TestCase):
    def get(self, data, sha, member=None):
        class R(io.BytesIO):
            def raise_for_status(self): pass
            def iter_content(self, n): return iter([data])
        d = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, KARACOVER_MODELS=d), \
                mock.patch.dict(models.FILES, {"m": ("https://example.org/m", sha, member)}), \
                mock.patch("requests.get", lambda *a, **k: R()), contextlib.redirect_stdout(io.StringIO()):
            try:
                return models.get("m").read_bytes(), os.listdir(d)
            except ValueError as e:
                return str(e), os.listdir(d)

    def test_checksum(self):
        self.assertEqual(self.get(b"good", hashlib.sha256(b"good").hexdigest()), (b"good", ["m"]))
        text, left = self.get(b"bad", hashlib.sha256(b"good").hexdigest())
        self.assertIn("wrong checksum", text)
        self.assertEqual(left, [])

    def test_out_of_a_zip(self):
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("folder/model.onnx", b"inside")
        data = z.getvalue()
        self.assertEqual(self.get(data, hashlib.sha256(data).hexdigest(), "model.onnx"), (b"inside", ["m"]))


class Standard(unittest.TestCase):
    """The timing on made-up letter probabilities: every letter is read clearly at one place."""
    INDEX = {"-": 0, **{c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'", 1)}}

    def sound(self, at: list[tuple[str, float]], seconds: float):
        try:
            import torch  # noqa: F401
            import torchaudio  # noqa: F401
        except ImportError:
            self.skipTest("needs torch and torchaudio")
        from karacover.sound import Letters
        p, db = np.full((int(seconds * 50), 28), 1e-4), np.full(int(seconds * 100), -80.0)
        p[:, 0] = 1
        for word, t in at:
            for k, c in enumerate(word.lower()):
                f = int((t + 0.06 * k) * 50)
                p[f, 0], p[f, self.INDEX[c]] = 1e-3, 1
            db[int(t * 100) - 5:int((t + 0.06 * len(word)) * 100) + 5] = -17
        logp = np.log(p / p.sum(1, keepdims=True)).astype("float32")
        letters = {k: Letters(logp, seconds, self.INDEX) for k in ("mms", "w2v2")}
        return mock.Mock(letters=letters, db=db, notes=[], seconds=seconds)

    def test_given_words_land_where_they_are_sung(self):
        at = [("silver", 1.0), ("river", 1.6), ("paper", 5.0), ("glow", 5.6)]
        heard = [{"w": w, "s": t, "e": t + 0.4, "p": 0.99} for w, t in at if w != "river"]
        sound = self.sound(at, 8)
        sung = standard.fixed([["Silver", "river"], ["Paper", "glow"]], heard, sound)
        out = standard.align(sung, sound, [[0.9, 2.2], [4.9, 6.2]])
        got = [(w["w"], w["start"]) for l in out for w in l["words"]]
        self.assertEqual([w for w, _ in got], ["Silver", "river", "Paper", "glow"])
        for (_, t), (w, s) in zip(at, got):
            self.assertAlmostEqual(s, t, delta=0.15, msg=w)

    def test_a_word_in_the_wrong_section_goes_back(self):
        sound = self.sound([("silver", 1.0), ("river", 5.0)], 8)
        ws = [{"w": "silver", "rough": [1.0, 1.4]}, {"w": "river", "rough": [5.0, 5.4]}]
        res = {0: [1.0, 1.4, []], 1: [1.5, 2.0, []]}
        standard._back_to_rough(ws, res, sound.letters["w2v2"])
        self.assertEqual((res[0][0], res[1][0]), (1.0, 5.0))

    def test_other_alphabets_are_refused(self):
        with self.assertRaises(ValueError):
            standard.fixed([["Серебро", "река"]], [], mock.Mock())


class Syllables(unittest.TestCase):
    def test_split(self):
        for word, want in (("Together", "to/ge/ther"), ("sun", "sun"), ("river", "ri/ver"), ("lanterns", "lan/terns")):
            self.assertEqual("/".join(syllables.split(word) or [word]), want)


if __name__ == "__main__":
    unittest.main()
