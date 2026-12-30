# karacover CLI

**From link to ready-made karaoke version.**

Built for vocal practice on covers, which are the down-to-earth versions singing teachers like to work from. Give it a YouTube link and it produces a karaoke video of that exact performance.

**English songs only for now:** the `verify` and `align` stages run Whisper in English.

```
karacover run "https://youtu.be/<id>"
```

**What you get:** a 1080p H.264/AAC MP4 with fast start, so it streams in most web and chat players. It has:
- **Audio:** the original performance with the **vocals removed**.
- **Background:** the video blurred and darkened, so the lyrics are the focus. Square or vertical videos keep their shape, with blurred fill at the sides instead of black bars.
- **Centred lyrics:** upcoming lines are previewed below, and each word fills in gold as it's sung.
- **Bouncing ball** (with `--motion scroll` or `--lines 2`): lands on every syllable at the moment it's sung.
- **Five fixed rows:** a line never moves. Finished lines are replaced one at a time, from top to bottom, then from the top again. `--motion scroll` keeps the line being sung on the second row and scrolls instead; `--lines 2` gives two alternating rows.
- **Lead-in:** at the start and after each long pause, a bar glides to the first word and reaches it when the singing starts.
- **Cards:** a title card during the intro and instrumental cards with progress bars during breaks.

## How it works

| Stage | What happens | Output (in the job folder) |
|---|---|---|
| `download` | yt-dlp, with a fallback that fetches the streams separately and merges them | `source.mkv` |
| `prepare` | picks the trim points (leading/trailing silence, or `--start/--end`) and extracts the audio | `audio.wav` |
| `separate` | BS-RoFormer vocal/instrumental split (audio-separator, GPU) | `vocals.wav`, `instrumental.wav` |
| `lyrics` | identifies the original song from the video metadata (confirmed with an LRCLIB search), fetches the official lyrics from LRCLIB and cleans them. `--lyrics FILE` overrides this and `verify` | `song.json`, `lyrics.source.txt`, `lyrics.official.txt` |
| `verify` | follows the performance: aligns the official lines to a Whisper transcript of the vocal stem and decides which lines are sung, in what order and how many times (skipped lines dropped, repeated choruses and phrases repeated). The wording always stays official. Every change is listed in the report. Stops if the lyrics clearly belong to another song | `lyrics.txt`, `transcript.json`, `verify_report.md/.json` |
| `align` | word-level forced alignment on the vocal stem (stable-ts / Whisper) | `timing.json`, `timing.raw.json` |
| `check` | compares the timings with the vocal stem's level and auto-fixes the known failure modes | `timing.json`, `check_report.md` |
| `subs` | builds the animated ASS subtitles (libass), with the tempo estimated for the lead-in bar | `karaoke.ass` |
| `render` | burns everything in with ffmpeg as H.264/AAC with faststart | `<title> - KARAOKE.mp4` |

**Job folders:** each video gets `work/<video-id>/`. Finished stages are recorded in `job.json`, so a re-run resumes where it stopped. A stage that runs again marks every later stage as not done.

**Redoing part of a job:**
- **Wrong song found:** `karacover run <url> --artist "Artist" --title "Song"`; everything from `lyrics` onward is redone.
- **Song not identified (exit code 3):** karacover prints `NEEDS_SONG {"guesses": [...]}` with its top guesses. Pick one and rerun with `--artist/--title` as above.
- **Fix timings by hand:** edit `timing.json`, then `karacover run <url> --from subs`.
- **Change the trim:** run with `--start/--end`; everything from `prepare` onward is redone.
- **Check progress:** `karacover status <url>` shows the stages and the timing report.

## Install

**Tested on:** Windows with an NVIDIA RTX GPU (PyTorch CUDA 12.8 build), end to end on two songs. On macOS, only the imports and the lyrics lookup were checked; the GPU stages were not run there.

**Get the code:**

```bash
git clone https://github.com/Naifuu/karacover-cli.git
cd karacover-cli
```

The command it installs is `karacover`.

**You need:**
- **Python 3.10+.**
- **ffmpeg with libass** on PATH. Windows: a "full" build (for example from gyan.dev). macOS: `brew install ffmpeg`. Linux: your distribution's `ffmpeg`. Check with `ffmpeg -filters | grep ass` (it must list `ass`).
- **A JavaScript runtime for yt-dlp,** such as [Deno](https://deno.com). yt-dlp needs one to solve YouTube's challenges; without it some videos fail or lose formats.
- **An NVIDIA GPU** for reasonable speed. A CPU works too, but separation and alignment are much slower.

**Windows / Linux with an NVIDIA GPU: install the CUDA build of PyTorch first.** Otherwise the separator's dependencies pull in a CPU-only build. The commands use the Windows venv path `.venv/Scripts/python`; on Linux use `.venv/bin/python`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
# pin it so nothing downgrades it to CPU
.venv/Scripts/python -c "import torch;print(f'torch=={torch.__version__}')" > constraints.txt
.venv/Scripts/python -c "import torchaudio;print(f'torchaudio=={torchaudio.__version__}')" >> constraints.txt
.venv/Scripts/python -m pip install -e . -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -c "import torch;print(torch.cuda.is_available())"   # should print True
```

**macOS, or any machine without an NVIDIA GPU:** the CUDA build doesn't apply. Install the plain build (untested end to end):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch torchaudio
.venv/bin/python -m pip install -e .
```

**Models are downloaded on first use** from third parties, under their own licences (see [Responsible use](#responsible-use)):
- separation model (BS-RoFormer, via audio-separator): about 600 MB, saved to `~/.cache/karacover/models` (change with `--model-dir`)
- Whisper `medium.en` (OpenAI, MIT): about 1.5 GB, saved to `~/.cache/whisper`

## Options

```
karacover [--work DIR] run URL|JOB_DIR [--lyrics FILE] [--out FILE]   # --work: job folders (default ./work)
            [--artist A] [--title T] [--subtitle S]          # intro card + lyrics search (defaults from YouTube metadata)
            [--start S] [--end E] [--trim auto|none]         # trim, in source seconds
            [--sep-model CKPT] [--model-dir DIR] [--verify-model medium.en] [--align-model medium.en]
            [--font BOLD.ttf] [--no-autofix]
            [--from STAGE] [--to STAGE]
karacover status URL|JOB_DIR
```

**No lyrics found:** if LRCLIB doesn't have the song, save the lyrics to a text file, one sung line per line, and pass `--lyrics FILE`.

**Separation models:** list them with `audio-separator --list_models`. The default, `model_bs_roformer_ep_317_sdr_12.9755.ckpt`, has the best listed instrumental score (16.5 SDR, signal-to-distortion ratio, higher is cleaner).

## Status

**Version:** 0.1, tested end-to-end on two songs.

**Known gaps:** see [docs/BREAKING_POINTS.md](docs/BREAKING_POINTS.md).

**Reasoning and design notes:** see [docs/PIPELINE.md](docs/PIPELINE.md).

**Planned separate projects:** a GUI and a Telegram bot on top of this CLI.

## Responsible use

karacover is for personal practice. Use it only with recordings you own, recordings you have permission to use, or content whose licence allows it (for example, Creative Commons).

- Downloading from YouTube may be against YouTube's Terms of Service. Check them, and respect the rights of the performers and songwriters.
- The output contains the original recording and the song's lyrics. Don't publish or share it unless you hold the rights to both.
- Lyrics are fetched from a third-party service (LRCLIB) for your own use. They are not stored in this repository.
- Separation and speech models are downloaded from third parties and are under their own licences. karacover doesn't bundle or redistribute them.

This project is not affiliated with YouTube, Google, LRCLIB or any artist.

## License

[MIT](LICENSE). This covers karacover's code only, not the tools it calls (yt-dlp, ffmpeg), the models it downloads, or any content you process with it.
