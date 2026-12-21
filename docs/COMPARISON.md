# LLM-guided process vs. the karacover CLI

> **Historical note:** written before the `lyrics` and `verify` stages existed (commit 66ef13f). Statements below that the lyrics source is "TBD" or that there is no comparison with the performance are out of date. See [PIPELINE.md](PIPELINE.md) and [BREAKING_POINTS.md](BREAKING_POINTS.md) for the current state.

The first two karaoke videos were made in a long, step-by-step session with an LLM coding assistant. The assistant ran tools, looked at audio levels and frames, and made judgement calls. The user steered and corrected it. The CLI turns that process into fixed stages. This document compares the two: what was automated, what was lost, and where they still differ.

**The two songs:**
- **Song 1:** *Thanks For The Memories*, a live radio acoustic session. It has a spoken intro, a station jingle, a burned-in title banner and applause at the end.
- **Song 2:** *Criminal*, a cover recorded at home on one guitar. The singer hums in several places and changes a few words.

---

## At a glance

| | LLM-guided (songs 1 and 2) | CLI (`karacover run`) |
|---|---|---|
| **Input** | URL, lyrics and many back-and-forth decisions | URL + lyrics file (+ optional flags) |
| **Time from link to video** | a working session per song, mostly spent on decisions, retries and waits | **≈3.5 min** on song 2 (download 28 s, separate 69 s, align 9 s, check <1 s, subs 3 s, render 48 s) |
| **Reproducible** | no; the steps lived in the chat | yes: stages, job folder, `job.json` |
| **Resumable after a manual fix** | rerun commands by hand | `--from subs` after editing `timing.json` |
| **Who decides** | assistant + user, case by case | fixed rules; anything unusual goes in `check_report.md` |

## Stage by stage

### 1. Download
- **LLM-guided:** yt-dlp. On song 2 the merged download returned HTTP 403 for the audio. The assistant saw this, fetched the audio separately and merged it with ffmpeg.
- **CLI:** the same fallback is built in: merged download first, then separate streams merged.
- **Gap:** none for these cases. Video metadata is fetched automatically, but see "Title card" below.

### 2. Trimming
- **LLM-guided:**
  - **Song 1:** the assistant measured audio levels in 50 ms and 5 ms steps. It found the speech, the jingle and the first guitar note at 8.935 s, and cut at a frame boundary (8.88 s).
  - **Song 1 end:** the assistant first cut at 187.5 s. The user pointed out that the "blip" at 187.7 s was the final chord, and the cut moved to 188.3 s.
  - **Song 2:** judged not worth trimming.
- **CLI:** `--trim auto` removes only leading and trailing near-silence. On song 2 it started at 0.80 s instead of 0 s, which is harmless. Song 1 would need `--start 8.88 --end 197.18`, because the CLI can't tell speech or applause from music.
- **Gap:** this is the biggest loss of judgement. The LLM process read *what* the sound was (speech, jingle, final chord, applause). The CLI reads only *how loud* it is.

### 3. Vocal separation
- **LLM-guided:**
  - **Song 1:** the user supplied the stems.
  - **Song 2:** vocalremover.org failed twice: first rate-limited, then the VPN was blocked. The assistant ran Demucs `htdemucs_ft` locally as a baseline, then looked up the current best models and switched to **BS-RoFormer** (`model_bs_roformer_ep_317`, listed at 16.5 SDR for the instrumental).
  - **Environment problem:** installing `audio-separator` silently replaced CUDA torch with a CPU build. The assistant noticed and restored it.
- **CLI:** BS-RoFormer by default, using the same model. The README documents pinning torch.
- **Gap:** none in output quality. The CLI doesn't fall back to Demucs automatically.

### 4. Lyrics
- **LLM-guided:** the lyrics file was provided.
  - **Song 2:** an agent transcribed the vocals track and compared it word by word with the lyrics. It found 2 backing echoes that aren't sung (high confidence) and several uncertain variants, such as an extra "I" and a few possibly different words. It produced a corrected lyrics file plus a report.
- **CLI:** the lyrics source is TBD (`--lyrics FILE`). **There is no comparison with the actual performance yet.**
- **Gap:** without that comparison, unsung words in the lyrics still get timings. The check stage then squeezes or spreads them, so they show on screen although nobody sings them. Planned as a `verify` stage.

### 5. Alignment
- **Both:** stable-ts forced alignment with Whisper `medium.en` on the vocals stem.
  - **LLM-guided:** first tried `large-v3`, which failed its SHA256 check, then fell back to `medium.en`.
- **Gap:** none.

### 6. Timing checks and fixes
This is the stage that matters most. Here is what each approach did on the same failure cases:

| Failure (seen on) | LLM-guided fix | CLI `check` |
|---|---|---|
| Held note pushed across the break (song 1, ~52–61 s) | spotted while picking test frames, confirmed against the vocal level, set to 52.7–56.25 s by hand | **rule A** (snap onto the vocals right after the previous word). Expected to catch it; not run on song 1 yet |
| Last line of song 1 squeezed and pushed past the end | re-aligned the last 13 s on its own, then set the final 3-word line from the vocal level | partly: rule A may catch it, otherwise it's reported. Not verified |
| Line ending put in a humming section, 9 s late (song 2, line 12) | spotted by checking spans that had singing but no words, then a quick transcription found the word at about 74 s | **fixed automatically**: same position (73.22 s on the CLI timeline, which is 74.02 s on the original's, 0.8 s later) |
| "care" stretched over humming (song 2, line 31) | same method as above, set to 182.5–183.3 s | **fixed automatically** (181.70–183.90 s on the CLI timeline) |
| Repeated "none" squeezed together (song 2, line 16) | spread evenly by hand | after the 2 echoes were removed, this didn't come up in the CLI test |
| Line-initial "He" / "And" squeezed to 0 s (song 2) | not noticed | **fixed automatically**: placed just before the next word |
| Unsung backing echoes squeezed into silence (song 2) | the comparison agent removed them from the lyrics | not handled (needs the lyrics comparison). The CLI test used the corrected lyrics |
| Humming with no words (both songs) | identified by transcribing those spans; left as instrumental gaps | listed in the report under "voiced regions without lyrics" |

- **Song 2 result:** with the corrected lyrics, the CLI made 9 automatic fixes and left **0 warnings**. It reproduced both of the manual fixes that mattered.
- **What the LLM process did beyond that:** it used judgement across stages. It linked a check result to the lyrics comparison ("this squeezed word lines up with an echo she doesn't sing") and probed the audio with ad-hoc transcription.

### 7. Subtitles / visual design
- **LLM-guided:** three iterations driven by user feedback.
  - **v1:** two lines at the bottom with word fill.
  - **v2:** scrolling slots.
  - **v3:** centred lyrics with a blurred background, bouncing ball, count-in and instrumental cards.
  - **Research:** two research agents surveyed karaoke design conventions and libass (subtitle renderer) techniques.
  - **Checked visually:** frame grabs caught the ball hitting the previous line and the title card crowding the first lyric. Both were fixed by changing the spacing.
- **CLI:** v3 only, same values. It adds automatic font detection and sets bold from the font's own style. The title card text comes from flags or YouTube metadata.
- **Gaps:**
  - nobody checks frames, so a long line or an unusual font could collide without anyone noticing
  - the title card takes the raw YouTube title for covers unless flags are given (BREAKING_POINTS 3b)

### 8. Render
- **Both:** the same filter and encoder settings: blur and darken the background, then libx264 High 4.1 at CRF 21 capped at 3.5 Mbps, with AAC and faststart.
- **LLM-guided:** made separate exports: a high-quality v1, a Telegram-compatible v1 and a soft-subtitle preview MKV.
- **CLI:** one export that works for both YouTube and Telegram. The render starts from the original video with `-ss/-t`, so it's encoded only once, while the LLM process made an intermediate trimmed MP4 for song 1.
- **Gap:** no subtitle-preview export yet. Easy to add.

## Summary

**What the CLI does as well or better:**
- **Speed:** about 3.5 minutes from link to finished video.
- **Repeatable:** same input, same steps, same result.
- **Fixes:** it reproduced the two key timing fixes on song 2 and found two more the manual process missed (the squeezed first words).
- **Encoding:** the source is encoded once instead of twice.

**What still needs the LLM-guided process, or a person:**
1. **Trimming by content:** telling speech, jingles, applause and the final chord apart.
2. **Lyrics vs. performance:** removing unsung echoes and catching changed words in covers.
3. **Anything outside the known failure patterns,** where the LLM investigated with spot transcription and frame checks.
4. **Visual review** of the finished frames.

These four are the main items in [BREAKING_POINTS.md](BREAKING_POINTS.md). A sensible split for the GUI or bot: the CLI does the automated stages, then a short review step shows `check_report.md`, a few preview frames and trim suggestions, and asks the user before rendering.

**Not yet verified:** song 1 hasn't been run through the CLI. Its spoken intro, final chord and last line are the hardest cases and the next test to run.
