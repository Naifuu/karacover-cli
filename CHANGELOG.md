# Changelog

## Unreleased

**Talk, jingles and applause** (with `--jev`)
- What stands before and after the song is cut off: a host, a station jingle, applause. Before, lyrics could appear on top of it. Nothing is ever cut out of the middle.
- A sound model finds where voices, music and applause start and stop. Jev says what each part is. If it is unsure or does not answer, only silence is cut off, as before. In doubt it cuts less.
- The log, `karacover status` and `job.json` say what was cut off and why. Programs that call karacover get a line `CUT {...}` with the times and the reasons.
- `--trim silence` switches it off. `--trim none` cuts off nothing at all, as before.
- **More is sent to Jev:** for every part of the recording its times, how loud it is, its tempo, and what the sound model hears in it. Still no audio, and nothing at all without `--jev`.
- A song that was made before with `--jev`, or is run with it now, gets its cut on the next run: everything from the word check on is made again. Not if you set the start or the end yourself.
- New download with `--jev`, on first use: BEATs (MIT), 347 MB. New dependency: SciPy, which librosa already brings along.

**Trimming**
- `--start` and `--end` each win on their own side, and the other side stays automatic. Before, silence on the other side was kept if you set only one.
- Running a job again with the same `--start` and `--end` no longer starts it from the beginning.

## 0.2.3

**Words**
- Lines the singer sings and the published lyrics lack are now shown, if most of the six transcripts agree on them. Only between published lines: what stands before and after the song is often talk.
- Long new lines are split to fit one row, at a pause, a comma, a clause start or where a transcript starts a sentence.
- Fixed: in a song that repeats its chorus, a whole chorus could appear twice, the second time as one giant line.
- A published line that was laid over other words goes. An added word more than three seconds from its line goes too: that is mostly a host talking before the song.
- A published line that at least three of six transcripts heard can no longer get lost.
- A word that five of six transcripts wrote and the sound models hear stays, also when Whisper was unsure.
- A published word nobody wrote gets the form the same line has elsewhere, if five of six transcripts wrote that one ("taste" / "tastes").

**Jev** (`--jev`, experimental, still off by default)
- Jev now sees the whole song: the full lyrics, all six transcripts side by side, and what kind of video it is. Before, it got single words with a few words around them.
- It can say that somebody is talking, and that nothing is sung at a place. Its most likely answer is used directly. Without an answer the rules decide, as before.
- **More is sent than before:** besides lyrics and transcripts also the public data of the video: title, channel, description, length, song and artist. Still no audio, and nothing at all without `--jev`.
- It costs about one cent per song.

## 0.2.2

**Look**
- Lead-in: the ball bounces on the real beats of the song, with both timings. Its last bounce lands on the first word, also when that word is off the beat. Without reliable beats it bounces evenly, as before, and the log says so.

**Timing**
- `--timing singing` compares repeated lines against the bars of the song. If a word starts at another place in the bar than in its repeats, the sound is checked again, and the word moves only if the sound supports it. `check_report.md` lists every moved word. The default timing does not change.
- Fixed: with PyTorch 2.16 both timing methods failed and karacover fell back to plain Whisper timing. The install now takes PyTorch 2.15 or older.
- New dependency: Beat This! (MIT) tracks beats and bars; its model is an 81 MB download. If it is missing or unsure, the timing stays as it was.

## 0.2.1

- New: `--voice` leaves the singer's voice in the video. Lyrics, timing and picture stay the same. If the song is made already, only the render runs again. The file gets its own name, `<title> - KARAOKE with voice.mp4`, and `karacover status` and `job.json` say which versions are made.

## 0.2.0

**Look**
- Four fixed rows. Lines never move; a finished line is replaced in place. `--layout two`, `scroll` and `list` are the other looks.
- The yellow fill and the ball follow every syllable.
- A lead-in bar with the ball glides to the first word, at the start and after longer pauses.

**Words**
- Six transcripts instead of one decide which lines are sung. A line is no longer lost because one transcript missed it.
- Every doubtful word is checked against the recording. The program's own rules decide. `--jev` asks Jev instead: an online service, experimental, needs a key, only text is sent.
- A line that only the earlier check found stays if something is sung there.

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
