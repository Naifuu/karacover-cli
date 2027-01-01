# karacover

**From a link to a ready-made karaoke video.**

Give karacover a YouTube link. It removes the vocals, works out which words are really sung in that performance, times them to the singer, and gives you a karaoke video.

It is made for practising covers, acoustic and live versions, which rarely follow the official lyrics line by line.

```
karacover run "https://youtu.be/<id>"
```

**Made for English songs.** Other languages may run, but they are not supported yet.

It works without any API key. [Jev](#set-up-jev-optional) is an optional, experimental helper for the lyrics.

## What you get

A 1080p MP4 that streams in most web and chat players:

- **The original performance without the vocals.**
- **Lyrics that match what is sung.** Skipped lines are left out, repeated choruses are repeated, and small words the singer adds, such as "yeah" or "see", are kept.
- **Four fixed rows.** Lines never move. A finished line is replaced in place.
- **Yellow fill, syllable by syllable.** It shows when to start and how long to hold. Words are split the way they are sung: "hol-ding", not "hold-ing".
- **A bouncing ball** that lands on every syllable.
- **A lead-in.** At the start and after longer pauses, a small bar with the ball on top glides to the first word. The ball bounces on the beat of the song, and its last bounce lands exactly when the singing starts.
- **A blurred, darkened version of the video** as the background, plus a title card and cards for instrumental breaks.

Want to sing along with the singer? `--voice` leaves the voice in. See [With the singer's voice](#with-the-singers-voice).

Prefer another look? `--layout two` shows two alternating rows, `--layout scroll` shows five scrolling lines, and `--layout list` is the original centred list.

## How it works

| Stage | What happens |
|---|---|
| `download` | Fetches the video with yt-dlp |
| `prepare` | Cuts silence at both ends, or uses your `--start` and `--end` |
| `separate` | Splits vocals and instruments (BS-RoFormer) |
| `lyrics` | Identifies the song and gets the official lyrics from LRCLIB |
| `verify` | Compares the lyrics with the singing and decides which words are really sung |
| `align` | Finds the start and end of every word and syllable |
| `check` | Looks for timing mistakes and fixes the known ones |
| `subs` | Builds the animated lyrics |
| `render` | Puts everything together with ffmpeg |

Each video gets its own folder, `work/<video-id>/`. If a run stops, the next one continues where it left off.

### Which words are sung

The official lyrics provide the wording. Several speech-recognition passes over the vocals, plus measurements of the sound itself, show what was really sung. Clear cases are settled by rules.

With `--jev`, **Jev** then checks the whole text. This is optional and experimental: see [Set up Jev](#set-up-jev-optional).

### When they are sung

There are two timing methods:

- **`--timing standard`** (default): the most reliable one, also on songs we did not tune it for.
- **`--timing singing`** (experimental): uses a model trained on singing. It handles breaths, short pauses and unusual pronunciation better on some songs and is worse on others. Try it if the default feels off. It also tracks beats and bars: if a repeated line sits at another place in the bar than its repeats, karacover listens again and moves the word only if the sound supports it. Every moved word is in `check_report.md`.

### Talk, jingles and applause

With `--jev`, karacover cuts off what stands before and after the song: a host, a station jingle, applause. A sound model finds where voices, music and applause start and stop, and Jev says which of these parts are the song.

- **You always see what was cut:** in the log, and with `karacover status <url>`. For example: `0:00.0-0:08.8: jingle and talk`.
- **If Jev is unsure or does not answer,** only silence is cut off, and the log says so.
- **Your own times win:** `--start 9` and `--end 197`, in seconds of the source video. If you set only one, the other side stays automatic.
- **`--trim silence`** cuts off only silence, also with `--jev`. **`--trim none`** cuts off nothing.

On 29 test videos we found no music and no sung word cut off, but nobody listened to them, and we built it on 23 of them. Some applause or talk can stay: up to three seconds more than needed. Expect mistakes on other videos. Without `--jev`, only silence is cut off.

### With the singer's voice

`karacover run <url> --voice` makes the same video with the original sound. The lyrics, the timing and the picture do not change.

- You can have both versions of a song. If one is made already, the other needs only the render.
- The files have different names: `<title> - KARAOKE.mp4` and `<title> - KARAOKE with voice.mp4`. If you set `--out`, choose two names yourself.
- karacover does not remember the option. Without it, the voice is removed.
- `karacover status <url>` shows which versions are made.

## Install

You need:

- **Python 3.10 or newer**
- **ffmpeg with libass.** Windows: a "full" build, for example from gyan.dev. macOS: `brew install ffmpeg-full`, then add it to your PATH as Homebrew explains. Linux: your distribution's `ffmpeg`. To check, run `ffmpeg -filters` and look for `ass`.
- **A JavaScript runtime** such as [Deno](https://deno.com). yt-dlp needs one for YouTube.
- **An NVIDIA GPU** for reasonable speed. It also runs on a CPU, but much slower.

```bash
git clone https://github.com/Naifuu/karacover-cli.git
cd karacover-cli
python -m venv .venv
```

**Windows or Linux with an NVIDIA GPU.** Install PyTorch with CUDA first, otherwise you end up with the slow CPU version. On Linux, use `.venv/bin/python` instead of `.venv/Scripts/python`.

```bash
.venv/Scripts/python -m pip install "torch<2.16" "torchaudio<2.12" --index-url https://download.pytorch.org/whl/cu128
# keep that version, so nothing replaces it with a CPU build
.venv/Scripts/python -c "import torch;print(f'torch=={torch.__version__}')" > constraints.txt
.venv/Scripts/python -c "import torchaudio;print(f'torchaudio=={torchaudio.__version__}')" >> constraints.txt
.venv/Scripts/python -m pip install -e . -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -c "import torch;print(torch.cuda.is_available())"   # should print True
```

**macOS, or no NVIDIA GPU.** Not tested from start to finish. PyTorch 2.16 and newer do not work yet: karacover then falls back to its simplest timing.

```bash
.venv/bin/python -m pip install "torch<2.16" "torchaudio<2.12"
.venv/bin/python -m pip install -e .
```

**The first run downloads about 10 GB of models.** In our tests, a song took about four minutes on an NVIDIA RTX card and used about 8 GB of its memory. If the memory runs out, karacover switches to a slower way instead of stopping.

## Set up Jev (optional)

[Jev](https://docs.typesafe.ai) is a small decision model by TypeSafe AI. karacover shows it the published lyrics, everything the speech recognition heard and what the recording sounds like. It asks three kinds of question: "what is this part: the song, talk, a jingle, an audience?", "is this line the song, or is somebody talking?" and "which of these texts is sung here?" The first decides what is cut off before and after the song.

In our tests it helped with live TV recordings, partly because it spots the host talking before and after the song. On two songs checked by hand it made more mistakes than the rules: it believes the speech recognition when every pass mishears the same word. That is why it is off unless you ask for it.

1. Create an API key in the [Vercel AI Gateway](https://vercel.com/docs/ai-gateway). karacover reaches Jev through it.
2. Copy the example file:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` and add your key:

   ```
   AI_GATEWAY_API_KEY=your-key-here
   ```

4. Run karacover with `--jev`:

   ```bash
   karacover run "https://youtu.be/<id>" --jev
   ```

   The log says whether Jev was used.

**Good to know:**

- **Cost:** about one cent per song in our tests. You pay Vercel directly.
- **Privacy:** with `--jev`, this text is sent to the service: the lyrics, everything the speech recognition heard, a description of the sound (for every part of the recording its times, how loud it is, its tempo, and what a sound model hears in it, such as "singing" or "applause"), and the public data of the video (title, channel, description, length, song and artist). Your audio and video stay on your computer.
- **Your key stays with you.** `.env` is ignored by git. Never commit it or share it.
- **If Jev is unavailable,** you still get your video. karacover falls back to its own rules and says so in the log.
- **Without `--jev`,** Jev is never contacted, even if you have a key.

## When something is off

| Problem | What to do |
|---|---|
| Wrong song found | `karacover run <url> --artist "Artist" --title "Song"` |
| Song not recognised | karacover stops and prints its best guesses. Pick one and run it again with `--artist` and `--title` |
| Lyrics not found | Put them in a text file, one sung line per line: `--lyrics FILE` |
| Talking, a jingle or applause in the video | Use `--jev`, or cut it off yourself with `--start` and `--end`, in seconds |
| Too much or too little was cut off | Set `--start` or `--end` yourself, or switch it off with `--trim silence` |
| Timing feels off | Try `--timing singing` |
| One word is wrong | Edit `timing.json` in the job folder, then run with `--from subs` |

`karacover status <url>` shows how far a job got. `karacover run --help` lists every option.

## Known limits

- **Talking or jingles** before and after the song are cut automatically only with `--jev`. It can be wrong: look at what it cut ([Talk, jingles and applause](#talk-jingles-and-applause)).
- **Vocal runs** are shown as one long word. When a singer rolls a word into "a-ah-o-ooh", the separate notes are not shown.
- **The end of a fading note** is hard to place, so the fill can stop a little early or late.
- **Unusual pronunciation** can shift a word.
- **Small words** such as "and" or "it" are sometimes missed or added.
- **It has only been checked closely on a few songs.** Expect mistakes on new ones.

More detail: [docs/BREAKING_POINTS.md](docs/BREAKING_POINTS.md) and [docs/PIPELINE.md](docs/PIPELINE.md).

## Planned

- Following the beat, with a visual count for the singer ([#13](https://github.com/Naifuu/karacover-cli/issues/13))
- A practice export with separate vocals and a metronome ([#9](https://github.com/Naifuu/karacover-cli/issues/9))

## Responsible use

karacover is for personal practice. Use it with recordings you own, have permission to use, or whose licence allows it.

- Downloading from YouTube may be against its Terms of Service. Please check them.
- The finished video contains the original recording and the song's lyrics. Don't publish or share it unless you have the rights to both.
- Lyrics come from LRCLIB for your own use. None are stored in this repository.

karacover is not affiliated with YouTube, Google, LRCLIB, TypeSafe AI or any artist.

## License

[MIT](LICENSE), for karacover's own code. The models and tools it downloads have their own licences, and **some of the models allow non-commercial use only**. The list is in [docs/PIPELINE.md](docs/PIPELINE.md).
