"""Non-Latin titles must not crash output when stdout is a narrow (cp1252) pipe, as under the bot on Windows."""
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from karacover import util  # noqa: E402

TITLE = 'Элизиум "Стрелки На Часах" 🎤'


def cp1252_stream():
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")


class Utf8Output(unittest.TestCase):
    def test_log_into_cp1252_does_not_raise(self):
        out = cp1252_stream()
        with mock.patch.object(sys, "stdout", out):
            util.log(f"downloading {TITLE}")
        out.flush()
        self.assertIn(b"downloading", out.buffer.getvalue())

    def test_utf8_stdio_reconfigures_to_utf8(self):
        out, err = cp1252_stream(), cp1252_stream()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            util.utf8_stdio()
            util.log(TITLE)
        out.flush()
        self.assertEqual(out.encoding, "utf-8")
        self.assertIn(TITLE.encode("utf-8"), out.buffer.getvalue())

    def test_run_decodes_captured_output_as_utf8(self):
        p = util.run([sys.executable, "-c", f"import sys; sys.stdout.buffer.write({TITLE!r}.encode('utf-8') + b'\\xff')"],
                     capture=True)
        self.assertTrue(p.stdout.startswith(TITLE))


if __name__ == "__main__":
    unittest.main()
