"""karacover — From link to ready-made karaoke version.

  karacover run URL                              full pipeline: finds the lyrics itself (resumes where it left off)
  karacover run URL --artist A --title T         ... when the song is identified wrong
  karacover run URL --lyrics lyrics.txt          ... with your own lyrics, used as is
  karacover run URL --voice                      ... with the singer's voice left in the video
  karacover run URL --from subs                  redo from a stage (e.g. after editing timing.json)
  karacover status URL|JOB_DIR                   show stage progress and the check report
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import __version__
from .util import Job, KaraokeError, NeedsSong, log, utf8_stdio

STAGES = ["download", "prepare", "separate", "lyrics", "verify", "align", "check", "subs", "render"]


def video_id_from(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def job_for(target: str, work: Path) -> Job:
    p = Path(target)
    if p.is_dir() and (p / "job.json").exists():
        return Job.load(p)
    vid = video_id_from(target)
    d = work / (vid or re.sub(r"\W+", "_", target)[-40:])
    if (d / "job.json").exists():
        job = Job.load(d)
        job.url = job.url or target
        return job
    d.mkdir(parents=True, exist_ok=True)
    job = Job(dir=str(d), url=target, video_id=vid or "")
    job.save()
    return job


def lyrics_changed(job: Job, a: argparse.Namespace) -> bool:
    """Did --lyrics, --artist or --title change since the lyrics stage ran?"""
    if a.lyrics:
        old = job.f("lyrics.source.txt") if job.f("lyrics.source.txt").exists() else job.f("lyrics.txt")
        return a.lyrics.exists() and (not old.exists() or a.lyrics.read_bytes() != old.read_bytes())
    song = json.loads(job.f("song.json").read_text(encoding="utf-8")) if job.f("song.json").exists() else {}
    hint = song.get("hint", {})
    return bool(a.artist and a.artist != hint.get("artist") or a.title and a.title != hint.get("title"))


def cmd_run(a: argparse.Namespace) -> int:
    job = job_for(a.target, a.work)
    if a.title:
        job.title = a.title
    if a.artist:
        job.artist = a.artist
    if a.subtitle is not None:
        job.subtitle = a.subtitle
    if "render" in job.done:  # made before --voice existed: the voice was always removed
        job.methods.setdefault("videos", {"without_voice": None})
    job.save()
    if a.from_stage:
        job.reset_from(STAGES, a.from_stage)
        if STAGES.index(a.from_stage) <= STAGES.index("separate"):
            job.beat = job.beat_steady = None  # instrumental changes -> re-estimate tempo
    # changing trim, lyrics or the song invalidates downstream stages
    if (a.start is not None or a.end is not None) and "prepare" in job.done \
            and job.methods.get("given") != {"start": a.start, "end": a.end}:
        job.reset_from(STAGES, "prepare")
    trim = a.trim or job.methods.get("trim_wanted", "auto")
    if trim != job.methods.get("trim_wanted", "auto"):
        if "prepare" in job.done and ("none" in (trim, job.methods.get("trim_wanted")) or job.methods.get("cut", {}).get("cut")):
            job.reset_from(STAGES, "prepare")
        job.methods.pop("cut", None)
    if "lyrics" in job.done and lyrics_changed(job, a):
        job.reset_from(STAGES, "lyrics")
    wanted = a.timing or job.methods.get("timing_wanted", "standard")
    if "align" in job.done and wanted != job.methods.get("timing_wanted", wanted):
        job.reset_from(STAGES, "align")
    job.methods["timing_wanted"] = wanted
    use_jev = a.jev or job.methods.get("jev_wanted", False)
    if "verify" in job.done and use_jev and (not job.methods.get("jev_wanted")
                                             or trim == "auto" != job.methods.get("trim_wanted", "auto")):
        job.reset_from(STAGES, "verify")
    job.methods["jev_wanted"], job.methods["trim_wanted"] = use_jev, trim
    if "verify" in job.done and use_jev and trim == "auto" and "cut" not in job.methods:
        from .prepare import by_hand
        if by_hand(job):
            job.methods.setdefault("given", {"start": job.start, "end": job.end})
        else:  # made before 0.2.4
            log("cut: this job has no automatic cut yet, so it is made again from verify on")
            job.reset_from(STAGES, "verify")
    # the two versions differ only in the sound, so the other one needs only a render
    version = "with_voice" if a.voice else "without_voice"
    if "render" in job.done and version not in job.methods["videos"]:
        job.reset_from(STAGES, "render")
    job.save()
    log(f"job: {job.path}")

    from . import align, check, cut, download, lyrics, prepare, render, separate, subs, verify

    runners = {
        "download": lambda: download.stage(job),
        "prepare": lambda: prepare.stage(job, a.start, a.end, trim),
        "separate": lambda: separate.stage(job, a.sep_model, a.model_dir),
        "lyrics": lambda: lyrics.stage(job, a.lyrics, a.artist, a.title),
        "verify": lambda: (use_jev and trim == "auto" and cut.stage(job, a.verify_model),
                           verify.stage(job, a.verify_model, use_jev=use_jev)),
        "align": lambda: align.stage(job, a.align_model, job.methods["timing_wanted"], a.verify_model),
        "check": lambda: check.stage(job, autofix=not a.no_autofix),
        "subs": lambda: subs.stage(job, a.font, a.layout),
        "render": lambda: render.stage(job, a.out, a.voice),
    }
    last = STAGES.index(a.to_stage) if a.to_stage else len(STAGES) - 1
    for name in STAGES[:last + 1]:
        if name == STAGES[STAGES.index("verify") + 1] and cut.line(job):
            print(cut.line(job), flush=True)  # one machine-readable line for callers (the bot), also on later runs
        if name in job.done:
            continue
        t = time.time()
        log(f"== {name}")
        if name != "render":
            job.methods.pop("videos", None)  # videos made before this are out of date
        job.reset_from(STAGES, name)  # a stage that runs again makes everything after it stale
        result = runners[name]()
        if name == "render":
            # one entry per file: with the same --out, the new video has replaced the other one
            kept = {k: v for k, v in job.methods.get("videos", {}).items() if v != str(result)}
            job.methods["videos"] = {**kept, version: str(result)}
        job.mark(name)
        log(f"   {name} done in {time.time() - t:.0f}s")
        if name == "render":
            log(f"OK: {result}")
    if (job.f("check_report.md")).exists() and "Still suspicious\n\n- none" not in job.f("check_report.md").read_text(encoding="utf-8"):
        log(f"note: review {job.f('check_report.md')}; fix {job.f('timing.json')} and rerun with --from subs")
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    job = job_for(a.target, a.work)
    print(f"job:   {job.path}\ntitle: {job.artist} - {job.title}\ntrim:  {job.start:.2f} -> {job.end}")
    if "cut" in job.methods:
        from .cut import describe
        for x in describe(job.methods["cut"]):
            print(f"cut:   {x}")
    for s in STAGES:
        print(f"  [{'x' if s in job.done else ' '}] {s}")
    for k in ("words", "timing"):
        if k in job.methods:
            print(f"{k + ':':<8}{job.methods[k]} ({job.methods.get(k + '_note', '')})")
    for k, v in job.methods.get("videos", {"without_voice": None} if "render" in job.done else {}).items():
        print(f"video:  {k.split('_')[0]} the singer's voice{f' ({v})' if v else ''}")
    rep = job.f("check_report.md")
    if rep.exists():
        print("\n" + rep.read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    p = argparse.ArgumentParser(prog="karacover", description="From link to ready-made karaoke version.")
    p.add_argument("--version", action="version", version=f"karacover {__version__}")
    p.add_argument("--work", type=Path, default=Path("work"), help="folder for job data (default: ./work)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run (or resume) the pipeline for a URL or job folder")
    r.add_argument("target", help="YouTube URL or an existing job folder")
    r.add_argument("--lyrics", type=Path,
                   help="your own lyrics, one sung line per line; used as is (no fetch, no verify)")
    r.add_argument("--out", type=Path, help="output .mp4 (default: '<title> - KARAOKE.mp4' in cwd; with "
                                            "--voice: '<title> - KARAOKE with voice.mp4')")
    r.add_argument("--voice", action="store_true",
                   help="keep the singer's voice in the video (without it, the voice is removed). "
                        "Lyrics and picture are the same; the other version needs only a new render")
    r.add_argument("--title", help="song title: for the intro card and the lyrics search")
    r.add_argument("--artist", help="original artist: for the intro card and the lyrics search")
    r.add_argument("--subtitle", help="third line of the intro card (e.g. 'acoustic cover')")
    r.add_argument("--start", type=float, help="trim start in seconds (source time). Wins over --trim at the start")
    r.add_argument("--end", type=float, help="trim end in seconds (source time). Wins over --trim at the end")
    r.add_argument("--trim", choices=["auto", "silence", "none"],
                   help="what is cut off before and after the song. auto = near-silence; with --jev also talk, jingles and "
                        "applause (default). silence = near-silence only. none = nothing")
    r.add_argument("--sep-model", default="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    r.add_argument("--model-dir", type=Path, default=Path.home() / ".cache" / "karacover" / "models")
    r.add_argument("--verify-model", default="medium.en", help="whisper model for the vocal transcript (verify)")
    r.add_argument("--align-model", default="medium.en", help="whisper model for alignment")
    r.add_argument("--timing", choices=["standard", "singing"],
                   help="how words are timed. standard = letter models, section by section (default). "
                        "singing = a model trained on singing (experimental: better on some songs, worse on others). "
                        "Both hand over to a simpler method if they fail")
    r.add_argument("--jev", action="store_true",
                   help="let Jev, an online service, cut off talk and jingles and check the sung words (experimental; needs "
                        "AI_GATEWAY_API_KEY). Sent are the lyrics, the transcripts, what the sound is like in words and "
                        "numbers, and the video's title, channel, description and length, no audio. "
                        "Without it, or if it fails, karacover's own rules decide")
    r.add_argument("--no-autofix", action="store_true", help="report timing problems but don't fix them")
    r.add_argument("--font", help="bold .ttf to use (default: Segoe UI Bold / Arial Bold / DejaVu Sans Bold)")
    r.add_argument("--layout", choices=["fixed", "two", "scroll", "list"],
                   help="how the lyrics are shown. fixed = four rows that never move; a sung line is replaced "
                        "in place, top to bottom, then from the top again (default). "
                        "two = two alternating rows. "
                        "scroll = five lines that move up, the one being sung always second. "
                        "list = the old centred list")
    r.add_argument("--from", dest="from_stage", choices=STAGES, help="redo this stage and everything after it")
    r.add_argument("--to", dest="to_stage", choices=STAGES, help="stop after this stage")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="show stage progress and timing report")
    s.add_argument("target")
    s.set_defaults(func=cmd_status)

    a = p.parse_args(argv)
    try:
        return a.func(a)
    except NeedsSong as e:
        log(f"NEEDS SONG: {e}")
        # one machine-readable line for callers (the bot): the top guesses
        print("NEEDS_SONG " + json.dumps({"guesses": e.guesses}, ensure_ascii=False), flush=True)
        return 3
    except KaraokeError as e:
        log(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
