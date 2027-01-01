# Pipeline design notes

This is the manual pipeline the CLI was built from: how each step was worked out on the first two songs, the numbers behind each choice, and the research behind the visual design. The CLI implements the same steps as stages (`src/karacover/`). The script names below (`karaoke.py`, `karaoke_v3.py`) are the original prototypes, from before the code was turned into a package.

**Inputs:** a YouTube URL. Lyrics are fetched automatically (LRCLIB); the `verify` stage keeps their wording but follows the performance's structure (lines skipped, repeated or sung in another order) and reports every change. `--lyrics FILE` overrides.

---

## Words and timing since 0.2.0

These two steps replace sections 4 and 5 below, which describe the first, manual version.

**What is cut off around the song** (`--jev`, just before the `verify` stage; `cut.py`, `stretches.py`, `listen.py`). `prepare` removes only silence. The rest needs the stems, a transcript and the lyrics, so it comes after `separate` and `lyrics`.
1. `listen.py`: a sound model (BEATs) hears mix, voice and instruments and says every 40 ms how much speech, singing, music and applause there is.
2. `stretches.py` divides the recording where a voice, music or a crowd starts or stops, or speech turns into singing. Starts are moved to the real first sound. Music under cheering is found by its low notes.
3. Jev gets every stretch with its times, loudness, tempo, sounds, the words Whisper medium.en wrote, the published lines heard in it, and how it ends. It is asked for each one: the song, the song and something else at once, talk, a jingle, an audience, or something else? Asked directly for the start and the end, it cut openings that are sung without instruments.
4. `sides()`: for every possible cut, how likely is it that everything outside is not the song and everything inside is? A cut is made only if Jev is at least 80 % sure that there is something to cut, and it is only as large as it is 70 % sure of. So doubt makes a cut smaller, never larger.
5. `apply()` cuts `audio.wav` and both stems. Nothing is separated again. `verify` listens to the cut voice afresh, which is one more Whisper pass: with a jingle in front of it, four of six transcripts missed the first line of a song that they hear without it. Nothing cut, no extra pass. `job.start` and `job.end` move too, so the rest of the pipeline sees the same as after `--start` and `--end`.

A start cut lies 0.1 s before the first sound, 0.3 s under cheering, or 0.4 s after the talk if the pause is not silent. An end cut lies where the last sound has faded, or 1 s into the applause. `cut.json` holds the stretches and the answers. It takes about 30 s on a processor, and costs less than a cent.

`methods.cut` in `job.json`, and the line `CUT {...}` on stdout (once per run, only with automatic cutting): `start`, `end`, `duration` in seconds of the source video; `start_by`, `end_by`: `jev`, `user` or `silence`; `cut`: a list of `{"from", "to", "what"}` with `talk`, `jingle`, `audience`, `other`; `note`: why nothing was decided, or empty.

**Which words are sung** (`verify` stage)
1. `structure.py`: the official lines are laid along one transcript. This result is the floor.
2. `heard.py`: six transcripts (Whisper medium.en, large-v3-turbo and large-v3, each on the vocal stem and on the full mix) are made into one. A word counts if two of them wrote something there.
3. `standard.follow()`: the official lyrics are laid along that. Then the draft is repaired, in this order:
   - `unlisted.remove()`: a line laid over other words goes. What was heard there sounds different, and most transcripts agree on it.
   - `lost.restore()`: an official line that at least three transcripts heard and the draft lacks comes back.
   - `unlisted.add()`: words that most transcripts agree on and no line explains become a new line, split to fit one row. Only between official lines: before and after the song there is often talk. So if the lyrics lack the start or the end of the song, it stays empty there.
   - `words.keep_lines()`: a whole line that step 1 has and the draft lost comes back, if something is sung there that nothing else explains.
4. `evidence.py`, `facts.py`: for every doubtful word, what the transcripts, two letter models and the singing model say.
5. `facts.rules()` decides. With `--jev`, the online service Jev then checks the text. If Jev fails, the text of the rules stays. If this whole check fails, the result of step 1 is used.

Tested on 19 fresh sets of transcripts and stems from five songs, words per set that were missing / extra: 3.6 / 4.1 now, 11.6 / 5.4 with step 1 alone.

**When they are sung** (`align` stage)

| Method | What it does | If it fails |
|---|---|---|
| `singing` (`--timing singing`, experimental) | six views of a singing model and the standard timing vote on every word | `standard` |
| `standard` (default) | cuts the stem where the voice pauses, aligns letters inside each section with two models | `whisper` |
| `whisper` | the earlier method: stable-ts on the whole text | |

**Check against the bars** (`singing` only: `beats.py`, `bars.py`). A repeated line is normally sung at the same place in the bar each time.
1. Beats and bars are tracked on the full mix.
2. For every word in a line with at least two repeats that agree with each other: where would it start at their place in the bar?
3. If the word is more than 0.15 s away from there, and the evidence for its start was weak, the whole song is aligned again with this word near the expected place. A word can be more than half a bar off, so the same place in the bar before and after is tried too, the nearest first, if any of the earlier runs heard the word there.
4. The word moves only if the sound has it there, and then to the time the sound gives, never to a beat. Nothing else changes; the word before keeps its end.

No beats, unsure beats or an error: the timing stays as it was, and the log says so. `check_report.md` lists every moved start with old time, new time and reason. This helps rarely: it cannot see lines without repeats, or a mistake that all repeats share. It was tuned on one song.

**The ball on the lead-in** (`layout.bounces()`, fixed rows only) uses the same beats, with both timings: up to three bounces from beat to beat, the last one onto the first syllable. If the last beat is too close to that syllable, the ball skips it. A bounce takes at least 0.3 s, so songs above 200 BPM bounce on every second beat. Without reliable beats, or without room for two of them, it makes three even bounces.

**Files in the job folder:** `beats.json` (beats and bars), `cut.json` (what was cut off and why), `transcripts.json`, `sound.npz`, `sing.npz` (caches), `evidence.json` (what the words were decided on), `words.json` (the decision), `timing.json` (words with syllables). `job.json` has `methods`: what was used, and why.

**Jev** (`--jev`, experimental, off by default; `context.py`, `jev.py`, `video.py`). The song is laid out as places: every line of the text, and every moment where the transcripts have words and the text has none.
- **What it gets:** the numbered lyrics, all six transcripts side by side for every place, statements about the sound that held in tests, and the video's title, channel, description and length. The request describes and does not advise: each difference is given with both possible reasons.
- **What it is asked:** for every place, whether it is the song, talk, both, or nothing. For every spot where the texts differ, which whole line is sung. For a moment without a line, whether something is sung there, and what. "No words are sung here" can be chosen everywhere except where only an added word is in question.
- **What happens with the answer:** each question is asked five times with the options in another order. The most likely answer is used as it is (`SURE` in `context.py` can demand more). No key, no answer or an error: the text of the rules stays.
- **What is sent:** this text, the description of the stretches above, and the public data of the video, including song and artist. No audio. Put `AI_GATEWAY_API_KEY` into the environment or into a `.env` file (see `.env.example`).

Tested on eight live TV performances against their broadcast captions, missing plus extra words in all eight together: 259 with the rules, 214 with Jev on top (better in five songs, worse in two). More than half of the gain is talk before and after the song (39 to 13); inside the songs it is 220 to 201. Two faults of the request were repaired after a first look at these songs, so this is no proof for other songs. On ten sets of two songs checked by hand Jev made more mistakes than the rules (38 against 12), mostly small words that all six transcripts misheard.

`python -m karacover.words evidence.json` repeats only the decision, without audio or GPU.

**Models.** Nothing is bundled. Each file is downloaded from its original source on first use.

| Model | Used for | Licence |
|---|---|---|
| [Whisper](https://github.com/openai/whisper) medium.en, large-v3-turbo, large-v3 | transcripts | MIT |
| [MMS_FA](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.MMS_FA.html) | letters | CC BY-NC 4.0, not for commercial use |
| [wav2vec2 large LV-60K 960h](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.WAV2VEC2_ASR_LARGE_LV60K_960H.html) | letters | MIT |
| [HubertFA GTSinger](https://huggingface.co/Silasimo/HubertFA-GTSinger) | sounds of the singing voice | CC BY-NC-SA 4.0, not for commercial use |
| [chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) | input of the model above | MIT |
| [HubertFA](https://github.com/wolfgitpr/HubertFA) code and dictionary | same | Apache 2.0 |
| [Beat This!](https://github.com/CPJKU/beat_this) `final0`, code and model | beats and bars | MIT. Its authors note that some of the training recordings are copyrighted |
| [BEATs](https://github.com/microsoft/unilm/tree/master/beats), trained further in [PretrainedSED](https://github.com/fschmid56/PretrainedSED) (`BEATs_strong_1`) | speech, singing, music, applause (only with `--jev`) | MIT, both. The names of the sounds are those of [AudioSet](https://research.google.com/audioset/ontology/index.html), CC BY 4.0 |
| [HubertFA breath model](https://github.com/wolfgitpr/HubertFA/releases/tag/v0.0.7) | finds breaths; everything works without it | not stated by its authors |

---

## 0. Layout and setup

```
mmrs/
  .venv/                 torch cu128, stable-ts, audio-separator, demucs, pillow
  .models/               audio-separator model checkpoints
  fonts/segoeuib.ttf     font used for rendering and for measuring word widths
  karaoke.py             step 4: alignment -> karaoke.words.json (+ simple v1 .ass/.srt)
  karaoke_v3.py          step 6: words.json -> animated .ass
  PIPELINE.md
  <song>/                one folder per song: source, stems, lyrics.txt, words.json, .ass, final mp4
```

**Setting up the environment:**
```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs cu128
.venv/Scripts/python -m pip install stable-ts pillow demucs
# audio-separator: PIN torch or it silently replaces it with a CPU build
echo -e "torch==2.11.0+cu128\ntorchaudio==2.11.0+cu128" > pin.txt
.venv/Scripts/python -m pip install audio-separator onnxruntime audioread -c pin.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"   # must say +cu128 True
mkdir -p fonts && cp /c/Windows/Fonts/segoeuib.ttf fonts/
```

**Notes:**
- `audio-separator` 0.49.1 has dependencies it doesn't declare (`onnxruntime`, `audioread`). Run `audio-separator --list_models` and install whatever it reports missing.
- In Git Bash, prefix ffmpeg commands that contain filter paths with `MSYS_NO_PATHCONV=1`.

## 1. Download

```bash
mkdir song3 && cd song3
yt-dlp -o "%(title)s [%(id)s].%(ext)s" "<url>"
```
- **yt-dlp warns about the "n challenge" (no JS runtime installed).** Some formats may be missing, but the download usually still works.
- **If the merged download fails with HTTP 403:** the video stream often arrives anyway. Fetch the audio separately and merge:
  ```bash
  yt-dlp -f bestaudio -o "%(title)s [%(id)s].audio.%(ext)s" "<url>"
  ffmpeg -i video.mp4 -i audio.webm -map 0:v -map 1:a -c copy source.mkv
  ```
- **Check for burned-in graphics** by grabbing a few frames (`ffmpeg -ss T -i src -frames:v 1 f.jpg`), such as station logos or a lower-third banner. The centred layout in step 6 exists to stay clear of these.

## 2. Trim (only if needed)

Read the audio level (RMS) in 50 ms steps. Use 5 ms steps near a cut point.
```bash
ffmpeg -i src -vn -af "asetnsamples=2400,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level" -f null -
```
**Where to cut:**
- **Start:** cut just before the first musical onset, on a **frame boundary** (multiple of 1/fps), leaving about 50 ms of lead.
- **End:** cut after the *last real note*, before applause or chatter, and add a short `afade`.
  - **Watch out:** a short burst after the fade can be the final chord. On song 1 the "blip" at 187.7 s was the last guitar chord, and the user pointed out that the cut nearly removed it.

**Exact cuts mean re-encoding,** because stream copy snaps to keyframes. Cut audio and video from the *original* file once, so the audio isn't encoded twice:
```bash
ffmpeg -ss START -i src -t DUR -af "afade=t=out:st=DUR-0.3:d=0.3" -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -c:a aac -b:a 256k -movflags +faststart trimmed.mp4
```

**When trimming can be skipped:** if the source has no pre-roll or applause. Song 2 had about 1.7 s of quiet and a natural fade, so it wasn't trimmed.

**Stems must match the timeline:** split the stems from the same audio the video will use, trimmed or not.

## 3. Separate vocals and instrumental

**Main method: BS-RoFormer via audio-separator, run locally on the GPU.** It takes about 75 s for a 4-minute song.
```bash
ffmpeg -i source.mkv -vn -c:a libmp3lame -b:a 320k song.mp3
../.venv/Scripts/audio-separator song.mp3 -m model_bs_roformer_ep_317_sdr_12.9755.ckpt \
    --output_dir stems/roformer --output_format WAV --model_file_dir ../.models
cp "stems/roformer/song_(Vocals)_...wav" vocals.wav
cp "stems/roformer/song_(Instrumental)_...wav" instrumental.wav
```

**Why this model:** the research points to the RoFormer family (BS- and Mel-Band) as best for vocals, ahead of Demucs. `model_bs_roformer_ep_317` (ViperX 1297) has listed scores of **16.5 SDR for the instrumental and 11.8 for vocals**, the best *instrumental* score among models with known scores. The instrumental is what the singer hears, so that score matters most.

**Other options:**
- **Mel-Band vocals models:** `vocals_mel_band_roformer.ckpt` scores 12.6 on vocals.
- **Karaoke models:** these keep backing vocals in the instrumental, e.g. `mel_band_roformer_karaoke_becruily.ckpt` or `bs_roformer_karaoke_anvuew.ckpt`.
- **Full list:** `audio-separator --list_models`.

**Fallback:** `python -m demucs -n htdemucs_ft -d cuda -o stems song.mp3` gives four stems (vocals, drums, bass, other).

**Avoid web separators:** vocalremover.org rate-limits by IP ("Too many requests") and blocks VPNs ("Please turn off proxy or VPN"). Separating locally avoids both.

## 4. Word-level alignment

This is **forced alignment of the known lyrics** against the **vocals-only stem**, which aligns better than the full mix. It uses stable-ts (`model.align`), which is built for aligning existing text.
```bash
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python ../karaoke.py vocals.wav lyrics.txt karaoke medium.en
```
**Outputs:**
- **`karaoke.words.json`:** `[word, start, end]` for every lyric word. **This is the timing source of truth.**
- **Reuse:** if `karaoke.words.json` exists, `karaoke.py` reuses it, so hand fixes survive. Delete or move it to re-align from scratch.
- **Also written:** a simple v1 `karaoke.ass` and a line-level `karaoke.srt`, which can be uploaded to YouTube as captions.

**Model:**
- **`medium.en`** is good enough for alignment.
- **`large-v3`** is also available, but the download failed its SHA256 check once. If it fails again, download it with `curl -C - --retry 5` from the URL in `whisper._MODELS` and check the hash, which is part of the URL.

## 5. Quality checks and fixes

Alignment fails in predictable ways:
- **Held notes:** the last word of a phrase gets dragged across the next instrumental gap.
- **Wordless vocalising (hums, oohs):** this attracts misplaced words.
- **Backing echoes in brackets, or words the singer skips:** these get squeezed to zero length in silence.

**a) Flag suspicious words** using the vocal stem's level, measured every 10 ms:
```python
pcm = ffmpeg -i vocals.wav -ac 1 -ar 8000 -f s16le -    # via subprocess
db  = 20*log10(sqrt(moving_avg(a*a, 400)[::80]))
loud = db > -45      # -50 on quieter stems
# flag: word spans mostly silence (<50-60% loud) or lasts > ~2.2 s
# also flag: loud vocal regions >0.8 s that no word covers
```

**b) Check the uncovered loud regions** with a short `stable_whisper` transcription of just those clips.
- **No words found:** it's humming or instrument bleed, so leave it as an instrumental gap.
- **A single word found:** that's usually where the misplaced word belongs.

**c) Covers: compare the performance with the lyrics.** Covers drift from the original lyrics, with skipped echoes, extra "I"s and changed words. To check:
- Run an agent that transcribes `vocals.wav` (stable-ts `medium.en`, `condition_on_previous_text=False`) and diffs it word by word against `lyrics.txt`.
- It writes `lyrics_diff.md` and a `lyrics_corrected.txt` with **only high-confidence edits**.
- Uncertain ones are listed for checking by ear.
- Singing transcription is noisy, so trust a difference only when it lines up with an alignment anomaly from (a).
- Re-align (step 4) using `lyrics_corrected.txt`.

**d) Fix by hand** in `karaoke.words.json`, then re-run step 6. Typical edits:
- Move a misplaced word to the time the probe found (song 2: a line ending placed at 83 s actually sung at 73.9 s).
- Shrink a stretched word to the end of its vocal energy (song 1: a held note placed at 60.2–61.4 s actually ran 52.7–56.25 s).
- Spread words that got squeezed together evenly across their line's span.
- For a held final note, use the vocal energy to find where it ends.

Keep the unedited aligner output (e.g. `karaoke.words.raw.json`) for comparison.

## 6. Animated subtitles (v3)

```bash
../.venv/Scripts/python ../karaoke_v3.py lyrics.txt karaoke.words.json instrumental.wav karaoke_v3.ass "Artist" "Title" "subtitle line"
```
**Arguments:** the instrumental is used for the tempo estimate. The last three arguments fill the intro title card.

**What it draws:**
- **Centred scrolling list:**

  | Slot | y | Size | Appearance |
  |---|---|---|---|
  | `next2` | 760 | 62% | faint |
  | `next` | 655 | 76% | grey |
  | `cur` | 530 | 100% | white, filled gold `#FFD23F` |
  | `prev` | 375 | 70% | dim gold |

  Lines move between slots with `\move` and `\t` over 0.32 s. The fill (`\kf`) runs 60 ms ahead of the voice. Lines wider than 1640 px are scaled down.
- **Bouncing ball:**
  - **Motion:** one event per frame at 25 fps, following a parabola, landing on each word's centre at that word's start time.
  - **Hops:** each hop takes at most 0.55 s and the ball rests on held notes. Height is 28 + 0.10·distance, capped at 75 px. The ball squashes slightly on landing.
- **Count-in:** after any pause of 2.5 s or more, the ball bounces 3 times on the beat to the left of the line, then hops onto the first word on beat 4.
  - **Tempo:** estimated automatically by autocorrelating spectral flux from the instrumental (song 1: 158 BPM, song 2: 92 BPM). If the count-in feels off, check this value.
- **Cards for gaps of 5 s or more:** a title card during the intro and "♪ instrumental ♪" for later gaps, each with a gold progress bar (animated `\clip`) that fills until the count-in starts.

**libass details that matter:**
- **Font size:** libass sizes fonts by `winAscent+winDescent`, not the em square. Measure words with PIL at em = `FS*upem/(winAscent+winDescent)`, or the ball lands in the wrong places.
- **One per event:** only one `\move`, `\fad` or `\clip` per event, so each change of slot is a separate event. Only rectangular clips can be animated.
- **Ball drawing:** coordinates must be ≥ 0 for `\an5` to centre correctly.
- **Fonts:** use `fontsdir=` pointing at the project's `fonts/` folder. This is fast, about 0.26 s, compared with about 2.8 s for `C:/Windows/Fonts`.

**Quick preview** of single frames before the full render:
```bash
MSYS_NO_PATHCONV=1 ffmpeg -ss T -copyts -i source -frames:v 1 -vf "<VF below>,scale=960:-1" frame.jpg
```

## 7. Render

One file works for both YouTube and Telegram:
```bash
MSYS_NO_PATHCONV=1 ffmpeg -i source.mkv -i instrumental.wav -map 0:v -map 1:a \
  -vf "scale=480:270,gblur=sigma=5,scale=1920:1080,eq=brightness=-0.20:saturation=0.6,ass=karaoke_v3.ass:fontsdir=../fonts" \
  -r 30 -c:v libx264 -preset medium -profile:v high -level 4.1 -crf 21 -maxrate 3500k -bufsize 7000k \
  -pix_fmt yuv420p -g 60 -tag:v avc1 -c:a aac -b:a 160k -ar 48000 -ac 2 -shortest -movflags +faststart \
  "<Title> - KARAOKE.mp4"
```
- **Background:** downscaling, blurring and upscaling is much cheaper than a full-resolution blur. The darkening and desaturation keep the focus on the lyrics.
- **Frame rate:** match `-r` / `-g` to the source (25 → `-g 50`, 30 → `-g 60`).
- **Telegram inline playback** needs H.264 High 4.1, yuv420p, AAC, `+faststart` and a modest bitrate, and the file must be sent as a *video*, not as a file.
- **Size and time:** roughly 50–60 MB and about 5 minutes to render for a 3–4 minute song.

**Optional soft-subtitle preview** (no re-encode, toggleable in VLC or mpv):
```bash
ffmpeg -i video -i instrumental.wav -i karaoke_v3.ass -map 0:v -map 1:a -map 2:s -c copy -c:s ass preview.mkv
```

## 8. Design reasoning (research summary, 2026-12-15)

- **Conventions:** CD+G discs show 4 lines and paint text ≤2–2.5 s before the wipe. Japanese systems use 2 alternating lines. Games show the next phrase in grey below and move it up when it becomes current. Apple Music and Spotify use a scrolling list where past lines dim. The v3 design is a scrolling list with two lines of preview.
- **Lead-in cues:** only before the first line and after real gaps, never between lines that follow closely. 3–4 beats is standard. Label instrumental breaks and add a progress bar.
- **Wipe:** a continuous per-word fill, so held notes show up as a slow fill. Lead the voice slightly, since early feels better than late.
- **Bouncing ball:** from Fleischer cartoons, since replaced by highlighting in commercial products. It's kept here because it teaches rhythm and the user asked for it.
- **Background:** keep it muted. No product publishes exact figures; blur plus 20% darkening and 60% saturation is a judgement call.

## 9. Ideas for next iterations
- **Visuals:** tune background darkness, font, colours, the ball's look and the number of preview lines.
- **Hum sections:** label wordless parts as "♪ hum ♪" instead of "instrumental", or show the hummed syllable.
- **Cues:** breath marks at phrase ends with rests of 0.3 s or more, and per-word glow or scale pop (needs one event per word).
- **Learning aids:** a pitch lane from the vocal stem (pYIN or CREPE melody extraction), and a guide-vocal version with the vocals mixed in quietly.
- **Automation:**
  - fold the step 5a checks into `karaoke.py`
  - one command from URL + `lyrics.txt` to the final MP4
