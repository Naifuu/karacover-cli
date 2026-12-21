"""Stage: split vocals / instrumental with a RoFormer model (audio-separator)."""
from __future__ import annotations

import shutil
from pathlib import Path

from .util import Job, KaraokeError, log

DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def stage(job: Job, model: str, model_dir: Path) -> None:
    try:
        from audio_separator.separator import Separator
    except ImportError as e:  # pragma: no cover
        raise KaraokeError(f"audio-separator is not installed correctly: {e}") from e
    import torch

    if not torch.cuda.is_available():
        log("WARNING: torch has no CUDA; separation will be very slow (see README: install the CUDA build)")
    out = job.f("stems")
    out.mkdir(exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log(f"separating with {model}")
    sep = Separator(output_dir=str(out), model_file_dir=str(model_dir), output_format="WAV")
    sep.load_model(model_filename=model)
    files = [out / Path(f).name for f in sep.separate(str(job.f("audio.wav")))]
    pick = {}
    for f in files:
        low = f.name.lower()
        if "(vocals)" in low:
            pick["vocals.wav"] = f
        elif "(instrumental)" in low or "(other)" in low or "(no vocals)" in low:
            pick["instrumental.wav"] = f
    if set(pick) != {"vocals.wav", "instrumental.wav"}:
        raise KaraokeError(f"unexpected stems from {model}: {[f.name for f in files]}")
    for name, f in pick.items():
        shutil.move(str(f), job.f(name))
