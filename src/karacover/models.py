"""Model files that no package brings along: fetched from their original source on first use, checked by
checksum, kept in ~/.cache/karacover/models (or $KARACOVER_MODELS). Nothing is bundled with karacover;
docs/PIPELINE.md lists every model with its licence."""
from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from pathlib import Path

from .util import log

_HFA = "https://github.com/wolfgitpr/HubertFA"
FILES = {
    # name: (url, sha256 of the download, member to take out of a zip)
    "GTSinger.ckpt": (                                       # CC BY-NC-SA 4.0
        "https://huggingface.co/Silasimo/HubertFA-GTSinger/resolve/"
        "278a3554d33cfd0fbdf2c0c2eb5a3fa7876ec0b1/GTSinger.ckpt",
        "c4ad175b09d04a203e4e3df74e916784992a82e4e3fc3141316206de2c849972", None),
    "chinese-hubert-base.bin": (                             # MIT
        "https://huggingface.co/TencentGameMate/chinese-hubert-base/resolve/"
        "fce0375452b1dd6c080ac3248d423d4d037bc831/pytorch_model.bin",
        "2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8", None),
    "phones-en.txt": (                                       # Apache 2.0
        "https://raw.githubusercontent.com/wolfgitpr/HubertFA/"
        "b3f086966946255a05b0ccb69c865c8e3e806e0a/dictionaries/ds_cmudict-07b.txt",
        "889c6960827c491fc75d3b2ea7b25e06f3a215a97374757e4cb019bcba5dbcad", None),
    "breath.onnx": (                                         # no licence stated for the model file
        f"{_HFA}/releases/download/v0.0.7/1218_hfa_model_new_dict.zip",
        "48bd6dbcc293e47cc6cbcc556baf575e3d91d61d0ac88ddeccd6098f8f346fa2", "model.onnx"),
    "beat_this-final0.ckpt": (                               # MIT
        "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
        "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331", None),
    "BEATs_strong_1.pt": (                                   # MIT
        "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/BEATs_strong_1.pt",
        "db13a79ae90a0cfd0f9911a6a1d8cdb89324322bee642dcfe32de022123b8b54", None),
}


def folder() -> Path:
    return Path(os.environ.get("KARACOVER_MODELS") or Path.home() / ".cache" / "karacover" / "models")


def get(name: str) -> Path:
    """Path of a model file; downloads it when it is not there yet."""
    import requests
    path = folder() / name
    if path.exists():
        return path
    url, sha, member = FILES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {name} from {url.split('/')[2]} (first use only)")
    part = path.with_name(f"{name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
                    digest.update(block)
        if digest.hexdigest() != sha:
            raise ValueError(f"{name}: the download has the wrong checksum")
        if member:
            whole = part.with_suffix(".member")
            with zipfile.ZipFile(part) as z:
                inside = next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == member)
                with z.open(inside) as src, open(whole, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            part.unlink()
            part = whole
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path
