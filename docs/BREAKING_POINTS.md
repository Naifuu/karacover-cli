# Breaking points

These are the places where the pipeline can fail, needs a judgement call, or isn't automated yet. The list is roughly in pipeline order. Each entry says what happens today and what would fix it.

**Status legend:**
- **OK:** handled automatically
- **PARTIAL:** handled in common cases, needs manual input otherwise
- **TBD:** not solved yet

---

## 1. Lyrics source — PARTIAL
- **Today:** the `lyrics` stage finds the lyrics itself.
  - **Song:** the title is cleaned (dates, years, emojis, hashtags, "official"/"acoustic"/"live", venues) and split on separators (dash, pipe, colon, quotes, brackets, "by", "performing", "sings", "cover") into pieces. Each piece may be the title or the artist. The yt-dlp metadata adds `track`/`artist`, the channel ("X - Topic") and "Original song by …" from the description. The version type (cover, acoustic, live, remix…) comes from the title and tags.
  - **Scored** against LRCLIB results: title similarity, artist similarity and duration (±15 % counts as a full match, because covers are often shorter or longer). Karaoke and tribute re-recordings ("In the Style of …") are skipped. The best song must score at least 0.75 and beat the next different song by 0.08. Saved as `song.json` with `confidence` and the top 3 `guesses`.
  - **Not sure:** the `lyrics` stage stops with exit code 3. It prints one line `NEEDS_SONG {"guesses": [...]}` and sets `needs_song` in `job.json` and `song.json`, so a caller can ask a human. Rerun with `--artist/--title`: download and separation are kept.
  - **Lyrics:** LRCLIB only. If it doesn't have the song, pass `--lyrics FILE`.
  - **Cleaning:** `[Verse]`/`[Chorus]` tags, backing vocals in `(parentheses)` and LRC timestamps are removed.
- **Manual override:** `--lyrics FILE` is used as is; `verify` is skipped.
- **Wrong song:** pass `--artist/--title`. `verify` fails loudly when the lyrics barely match the performance.
- **Not handled:**
  - songs that LRCLIB doesn't have (originals, unreleased songs, many non-English songs)
  - non-English songs: found, but `verify` and `align` are English-only (see 6)
- **Line breaks matter:** they decide which words appear on screen together. Official line breaks are kept.

## 2. Lyrics vs. the actual performance — PARTIAL
- **The problem:** covers, acoustic and live versions drift from the official lyrics. Singers skip lines or whole parts, stop early, sing a chorus or a phrase more often than written, skip backing echoes and change words. **Rule:** no line on screen that isn't sung, and every sung repeat on screen.
- **Today: official wording, sung structure** (`structure.py`, run by `verify`):
  - **Transcript:** stable-ts on `vocals.wav`, `vad=True`, **no lyrics prompt**, cached in `transcript.json` together with a fingerprint of `vocals.wav` (a new trim or separation re-transcribes). Runs of 3+ words squeezed into < 30 ms (Whisper repeating itself) are ignored.
  - **Sequence alignment:** a word-level DP aligns the official lines to the heard words. In written order costs nothing; a skipped line, a jump back (repeated line or chorus block) and a comma-phrase sung twice inside a line each have a cost; misheard words match fuzzily; heard words that fit nothing (spoken intros, ad-libs, mishearings, "mmm") are thrown away. The transcript only picks the path: **the words on screen are always official.**
  - **Unheard lines:** Whisper misses sung lines, too. A skipped line is **kept** when the vocal stem has enough loud, untranscribed time where it would go (0.3 s per word, at least 1.5 s), otherwise dropped. Vocable lines ("La-da-da", "ooh") are never kept unheard, since hums are loud too.
  - **Mishearing that looks like a repeat:** a line sung twice right next to a skipped neighbour is taken as the neighbour (Criminal: "He is a hustler…" heard as "He is a loser…").
  - **Guard rails:** a second copy of a line needs half its words heard. If under 50 % of the planned words are heard, or the plan would leave out over 40 % of the lines, the official lyrics are used as they are.
  - **Report:** `verify_report.md` lists every dropped line (with the reason and the evidence in seconds), every line **kept unheard**, every repeat and reordering. `check_report.md` repeats the list. The wrong-song guard still stops when under 50 % of the lyrics' distinct words are heard anywhere.
- **Tested on:** Keep Holding On acoustic (drops 2 unsung "'Cause you know…" lines, the "La-da-da" lines and the last 7 lines; doubles "nothing you could say / do" in the 2nd chorus, exactly as sung), Criminal and On Melancholy Hill (unchanged), Thnks fr th Mmrs session (one extra "One night stand", one line dropped, one kept unheard).
- **Earlier failure, avoided by design:** letting the transcript decide the *words* (insert unmatched text, apply word edits) deleted Criminal's first verse and put "handgun gun gun gun" and hums on screen. A lyrics `initial_prompt` made Whisper return nothing for 0–30 s and 36–61 s.
- **Since 0.2.0:** six transcripts instead of one, then a check of every doubtful word (see PIPELINE.md). The result above is the floor and the fallback. Ad-libs that most transcripts wrote are shown; words that all of them wrote inside a line are added.
- **Still open:**
  - **runs of "la la" or "yeah yeah":** nobody can hear reliably how many there are; the count can be off by a few
  - a very short word ("and", "it") can still be wrong, up to a handful per song; fresh runs can differ in such words
  - lines that are not in the official lyrics are shown only if most of six transcripts agree on the words, and only between official lines (see PIPELINE.md); a missing first or last verse stays missing
  - word changes inside a line ("can" for "could") stay official
  - a skipped line whose gap is filled with loud non-vocal bleed can be kept unheard; it is flagged as KEPT UNHEARD in the reports
  - non-English: Whisper runs in English (see 6)

## 3. YouTube download — PARTIAL
- **HTTP 403 on one stream** (seen: video OK, audio 403). **Handled:** each yt-dlp call retries transient errors (403/429/5xx, dropped connection) up to 3 attempts, 3 s then 10 s apart; if the merged fetch still fails, the fallback downloads video and audio separately (audio: m4a first, then any, so a 403ing opus 251 is not retried as-is) and merges them. The error message names the cause, e.g. `HTTP Error 403: Forbidden on audio format 251`.
- **"n challenge solving failed":** yt-dlp needs a JS runtime for YouTube's challenges. Downloads usually still work, but some formats may be missing. **Fix:** install a supported runtime (see the yt-dlp EJS wiki).
- **Not handled:**
  - age-restricted or private videos (would need cookies)
  - region blocks
  - live streams
  - playlists (always ignored)

## 3b. Title card metadata — PARTIAL
- **The problem:** the defaults come from YouTube metadata (`track`/`artist`, or else `title`/`uploader`). Cover uploads rarely fill `track`, so the card shows the raw video title, e.g. "artist name - song title (cover) | performer name".
- **Today:** pass `--artist/--title/--subtitle`.
- **Would need:** parsing of common cover title patterns ("Artist - Song (cover) | Performer") into song, original artist and performer.

## 4. Trimming — PARTIAL
- **Handled:** `--trim auto` removes leading and trailing near-silence. With `--jev` also talk, station jingles and applause (`cut.py`; how it works is in `docs/PIPELINE.md`).
- **Final-chord pitfall:** a short burst after a fade can be the *last chord*, which must be kept (song 1). It is kept.
- **Soft starts under cheering:** the first version cut 1 to 7 s of the intro in six of eight live videos. Low notes show the music now: a crowd has next to nothing below 400 Hz.
- **Not solved:**
  - applause or talk that overlaps the last chord: up to 3 s of it can stay
  - an intro without low notes under loud cheering can be cut
  - talk in the middle of a recording is never cut
  - without `--jev`: only silence. Pass `--start/--end`
- **Checked on** 29 videos, by pictures and spectrograms, not by ear. 23 of them were seen while it was built. English songs only.

## 5. Vocal separation — PARTIAL
- **Quality:** BS-RoFormer is strong, but there is bleed both ways.
  - Guitar leaks into the vocal stem and shows up as "voiced" regions with no words.
  - Faint vocals can remain in the instrumental.
- **Backing vocals:** removed along with the lead. Karaoke-specific models keep them (`mel_band_roformer_karaoke_*`, `bs_roformer_karaoke_*`); not wired in yet.
- **Environment:** installing `audio-separator` can silently replace CUDA torch with a CPU build. Always install with the torch constraint from the README.
  - On CPU, separation takes many minutes instead of about 75 s; the stage logs a warning.
- **Undeclared dependencies:** `audio-separator` 0.49.x doesn't declare `onnxruntime` or `audioread`. They're listed in `pyproject.toml`.
- **Web services:** vocalremover.org and similar sites rate-limit by IP and block VPNs, so they're unusable for automation.

## 6. Word alignment — PARTIAL
- **Since 0.2.0:** `--timing standard` places words section by section on the voice; `--timing singing` is experimental. PIPELINE.md describes both.
- **Accepted limit, vocal runs:** when one syllable is sung over many notes, or "yeah" is repeated in one breath, the start of the next word can be off by a second or more. There is no clear border in the sound. Correct it by hand in `timing.json` and run with `--from subs`.
- **Full GPU:** each step uses only the memory that is free. If that is too little, a simpler method or the processor takes over.
- **The points below are about the fallback:** forced alignment with Whisper `medium.en` via stable-ts on the vocal stem.
- **Failure modes seen on real songs:**
  1. **Held phrase-final note dragged across the next gap.** e.g. a word placed at 60–61 s that was actually held 52.7–56.3 s. **Auto-fix:** snap it onto the vocals right after the previous word.
  2. **Word dropped into wordless vocalising** (humming, oohs), up to 10 s late. **Auto-fix:** same as above.
  3. **Unsung words squeezed to 0 s.** **Auto-fix:** spread them evenly within the line, or flag them if alone.
  4. **Last line of the song** squeezed and pushed past the audio end.
- **When the auto-fixes guess wrong:** `check_report.md` lists every fix and every remaining warning. Edit `timing.json` and run with `--from subs`.
- **Language:** English only for now (`language="en"`, `.en` models).
- **Model download:** `large-v3` (2.9 GB) failed its SHA256 check once; `medium.en` is the default and enough for alignment.

## 7. Wordless vocal sections — PARTIAL
- **Today:** hums and "mmm" parts with no lyrics get the "♪ instrumental ♪" card, if the gap is at least 5 s.
- **Ideas:** label them "♪ hum ♪" or show the hummed syllable, using voiced-region detection from the check stage.

## 8. Tempo / count-in — PARTIAL
- **Today:** the beat period comes from autocorrelating the instrumental, limited to 75–180 BPM. It got 158 and 92 BPM on the two test songs.
- **Can be wrong:**
  - half or double tempo (octave errors)
  - rubato or free-time intros, which have no steady beat
- **Fix:** if the count-in feels off, set `beat` in `job.json` and run `--from subs`. A `--bpm` flag would be easy to add.

## 9. Fonts — PARTIAL
- **Default font:** Segoe UI Bold on Windows; Arial Bold or DejaVu Sans Bold elsewhere. Override with `--font`.
- **Why it's copied:** the file goes into the job's `fonts/` folder so libass loads it quickly. Fonts aren't bundled with the repo (licensing).
- **Width measurement:** the ball positions are measured with PIL using libass's sizing rule (winAscent+winDescent). Fonts with unusual metrics may shift the ball slightly.

## 10. Source video content — PARTIAL
- **The problem:** burned-in graphics (lower thirds, station logos) collide with lyrics.
- **Today:** the centred layout plus blur avoid this.
- **Non-16:9 sources** (square album art, vertical phone video): handled. The video is fitted into the 1920x1080 frame without stretching, and the empty sides are filled with a heavier-blurred, darker, cropped copy of the same video, as YouTube does.
- **Not handled:** sources with black bars burned into the picture: the bars are treated as part of the image.

## 11. Render — OK
- **Format:** H.264 High 4.1, yuv420p, AAC, faststart and about 3.5 Mbps.
- **Playback:** works in the YouTube and Telegram players when sent as a *video*.
- **Speed:** about 5 minutes for a 4-minute song on CPU x264.
- **Possible speed-up:** NVENC (`h264_nvenc`).

## 12. Non-interactive use (bot / GUI) — TBD
- **The gap:** everything above that needs judgement (trim points, timing fixes, lyrics checks) currently means editing files and re-running.
- **A bot or GUI would need:**
  - a review step showing `check_report.md` plus preview frames
  - simple controls (nudge a line, set start/end, pick a BPM)
  - a job queue (separation and alignment are GPU-bound)
