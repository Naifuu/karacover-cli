# Changelog

## 0.2.0

**Words**
- Six transcripts instead of one decide which lines are sung. A line is no longer lost because one transcript missed it.
- Every doubtful word is checked against the recording. The program's own rules decide, or optionally Jev (an online service, only text is sent).
- The result of the earlier check is the floor: a whole line it has is never lost.

**Timing**
- New default, `--timing standard`: words are placed section by section on the voice. Clearly more exact than before.
- New and experimental, `--timing singing`: a model trained on singing. Better on some songs, worse on others.
- Syllables are timed too, and one better splitter replaces the old one.

**If something fails**
- Each method hands over to a simpler one, so there is always a video. The log, `job.json`, `check_report.md` and `karacover status` say which method was used.
- Whisper moves to the processor when the GPU memory is full.

**Good to know**
- The first run downloads about 8 GB more: Whisper large-v3 and large-v3-turbo (4.7 GB), two letter models (2.5 GB), the singing model (0.9 GB).
- A run takes about two minutes longer.
- Some models may not be used commercially, see `docs/PIPELINE.md`.
