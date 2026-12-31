"""Sound probabilities from a model trained on singing (HubertFA with the GTSinger English checkpoint).

The network never sees the lyrics: for every 10 ms it says how likely each speech sound (phone) is, how
likely a new sound starts, and how likely a breath is. The song goes through it six times, cut into
different windows, because a single cut can go wrong at its edges.

The classes from `_Gate` to `_Net` and `_power` are a shortened copy (inference only) of
https://github.com/wolfgitpr/HubertFA, commit b3f086966946255a05b0ccb69c865c8e3e806e0a,
Copyright its authors, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Changed: merged
into one file, training code removed, the encoder is torchaudio's HuBERT instead of transformers'.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import models
from .sound import device, free_gpu
from .util import log

SR, HOP = 44100, 441
HOP_S = HOP / SR
VIEWS = ("28", "12", "20", "sh5", "sh10", "sh15")            # window length, or shift of a fixed 28 s grid
CACHE_VERSION = 1


def _network():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Gate(nn.Module):                                  # squeeze and excitation
        def __init__(self, c):
            super().__init__()
            self.fc = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, c // 16, bias=False),
                                    nn.ReLU(), nn.Linear(c // 16, c, bias=False), nn.Sigmoid())

        def forward(self, x):
            return x * self.fc(x).unsqueeze(-1)

    class _Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            h = max(16, b // 16 * 16)
            self.block = nn.Sequential(nn.Conv1d(a, h, 3, padding=1, bias=False), nn.GroupNorm(16, h),
                                       nn.Hardswish(), nn.Identity(), nn.Conv1d(h, b, 3, padding=1, bias=False))
            self.attention = _Gate(b)
            self.shortcut = nn.Identity() if a == b else nn.Conv1d(a, b, 1, bias=False)
            self.out = nn.Sequential(nn.GroupNorm(1, b), nn.Hardswish(), nn.Identity())

        def forward(self, x):
            return self.out(self.attention(self.block(x)) + self.shortcut(x))

    class _Down(nn.Module):
        def __init__(self, a, b, k):
            super().__init__()
            self.k, self.conv = k, nn.Conv1d(a, b, k, stride=k)

        def forward(self, x):
            return self.conv(F.pad(x, (0, -x.shape[-1] % self.k)))

    class _Up(nn.Module):
        def __init__(self, a, b, k):
            super().__init__()
            self.conv = nn.ConvTranspose1d(a, b, k, stride=k)

        def forward(self, x):
            return self.conv(x)

    def pair(a, b):
        return nn.Sequential(_Block(a, b), _Gate(b))

    class _UNet(nn.Module):
        def __init__(self, dim_in, dim, k, depth, scale):
            super().__init__()
            c = [int(scale ** i) * dim for i in range(depth + 1)]
            self.multiple = k ** depth
            self.encoders = nn.ModuleList([pair(dim_in, dim)] + [
                nn.Sequential(_Down(c[i - 1], c[i], k), pair(c[i], c[i])) for i in range(1, depth)])
            self.bottle_neck = nn.Sequential(_Down(c[depth - 1], c[depth], k), pair(c[depth], c[depth]),
                                             _Up(c[depth], c[depth - 1], k))
            self.decoders = nn.ModuleList([
                nn.Sequential(pair(c[depth - i], c[depth - i]), _Up(c[depth - i], c[depth - i - 1], k))
                for i in range(1, depth)] + [pair(dim, dim)])

        def forward(self, x):
            n = x.shape[-1]
            x, skips = F.pad(x, (0, -n % self.multiple)), []
            for e in self.encoders:
                x = e(x)
                skips.append(x)
            x = self.bottle_neck(x)
            for d in self.decoders:
                s = skips.pop()
                x = d(x + (s if s.shape == x.shape else F.interpolate(s, size=x.shape[2:])))
            return x[:, :, :n]

    class _Norm(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.weight, self.bias = nn.Parameter(torch.ones(1, c, 1)), nn.Parameter(torch.zeros(1, c, 1))

        def forward(self, x):
            v = x.var(dim=2, keepdim=True, unbiased=False)
            return (x - x.mean(dim=2, keepdim=True)) / torch.sqrt(v + 1e-5) * self.weight + self.bias

    class _Res(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv1, self.norm1 = nn.Conv1d(c, c, 3, padding=1, bias=False), _Norm(c)
            self.conv2, self.norm2 = nn.Conv1d(c, c, 3, padding=1, bias=False), _Norm(c)

        def forward(self, x):
            return F.silu(self.norm2(self.conv2(F.silu(self.norm1(self.conv1(x))))) + x)

    class _Power(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.power_branch = nn.Sequential(nn.Conv1d(1, c, 5, padding=2), _Norm(c), nn.SiLU(), _Res(c))
            self.fusion = nn.Sequential(_Res(c), nn.Conv1d(c, c, 1))

        def forward(self, x):
            return self.fusion(self.power_branch(x))

    class _Edges(nn.Module):
        def __init__(self, dim, c=64):
            super().__init__()
            self.curve_processor = _Power(c)
            self.feature_proj = nn.Sequential(nn.Conv1d(dim, c, 1), _Norm(c), nn.SiLU())
            self.gate = nn.Sequential(nn.Conv1d(2 * c, c, 1), _Norm(c), nn.Sigmoid())
            self.fusion_output = nn.Sequential(nn.Conv1d(2 * c, c, 1), _Norm(c), nn.SiLU(), nn.Identity(),
                                               nn.Conv1d(c, 1, 1), nn.Sigmoid())

        def forward(self, x, power):
            p, f = self.curve_processor(power), self.feature_proj(x)
            g = self.gate(torch.cat([f, p], 1))
            return self.fusion_output(torch.cat([g * f + (1 - g) * p, p], 1))

    class _Net(nn.Module):
        def __init__(self, cfg, units, phones):
            super().__init__()
            dim = cfg["hidden_dims"]
            self.backbone = _UNet(units, dim, cfg["down_sampling_factor"], cfg["down_sampling_times"],
                                  cfg["channels_scaleup_factor"])
            self.head = nn.Conv1d(dim, phones + 2, 1)
            self.curves_edge_fusion = _Edges(dim)

        def forward(self, units, power):
            x = self.backbone(units)
            y = self.head(x)
            return y[:, 2:], y[:, 0] + self.curves_edge_fusion(x, power).squeeze(1)

    return _Net


def _power(y, frames: int):
    """Level in dB around the middle of every frame."""
    import torch
    size = 883
    start = (torch.arange(frames, device=y.device) * HOP + HOP // 2 - size // 2).clamp(min=0)
    at = (start.unsqueeze(1) + torch.arange(size, device=y.device).unsqueeze(0)).clamp(0, len(y) - 1)
    return 20 * torch.log10(torch.sqrt((y[at] ** 2).sum(1) / size).clamp(min=1e-10))


class _Model:
    def __init__(self):
        import torch
        import torchaudio
        self.dev = device()
        ck = torch.load(models.get("GTSinger.ckpt"), map_location="cpu", weights_only=True)
        cfg, voc = ck["hyper_parameters"]["config"], ck["hyper_parameters"]["vocab"]
        self.vocab: dict[str, int] = voc["vocab"]
        self.size: int = voc["vocab_size"]
        self.net = _network()(cfg["fa_arg"], cfg["hubert_config"]["channel"], self.size)
        self.net.load_state_dict({k: v for k, v in ck["state_dict"].items() if "_loss_fn." not in k})
        self.net = self.net.to(self.dev).eval()

        self.enc = torchaudio.models.hubert_base()
        old = torch.load(models.get("chinese-hubert-base.bin"), map_location="cpu", weights_only=True)
        new = {}
        for k, v in old.items():
            if k == "masked_spec_embed":
                continue
            if k.startswith("feature_projection."):
                k = "encoder." + k
            elif k.startswith("encoder."):
                k = "encoder.transformer." + k[len("encoder."):]
            k = k.replace("conv.weight_g", "conv.parametrizations.weight.original0")
            new[k.replace("conv.weight_v", "conv.parametrizations.weight.original1")] = v
        self.enc.load_state_dict(new)
        self.enc = self.enc.to(self.dev).eval()
        self.resample = torchaudio.transforms.Resample(SR, 16000, lowpass_filter_width=128).to(self.dev)
        self.breath = self._breath_model()

    @staticmethod
    def _breath_model():
        try:
            import onnxruntime as ort
            return ort.InferenceSession(str(models.get("breath.onnx")), providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 - only a refinement
            log(f"breath model not available ({type(e).__name__}); going on without it")
            return None

    def __call__(self, x: np.ndarray, breath: bool):
        """(phone logits, edge logits, breath probability) of one window."""
        import torch
        with torch.inference_mode():
            y = torch.as_tensor(x, device=self.dev)
            y16 = self.resample(y.unsqueeze(0))
            if y16.shape[-1] < 400:
                y16 = torch.nn.functional.pad(y16, (0, 400 - y16.shape[-1]))
            u = self.enc(y16)[0]
            n = len(x) // HOP + 1
            at = torch.round((HOP / SR) / (320 / 16000) * torch.arange(n, device=self.dev)).long()
            u = u[:, at.clamp(max=u.shape[1] - 1)].transpose(1, 2).half().float()
            phones, edge = self.net(u, _power(y, n).view(1, 1, -1))
            phones, edge = phones[0].float().cpu().numpy(), edge[0].float().cpu().numpy()
        ap = np.zeros(phones.shape[1], "float32")
        if breath and self.breath is not None:
            (cv,) = self.breath.run(["cvnt_logits"], {"waveform": x.astype("float32")[None]})
            e = np.exp(cv[0] - cv[0].max(0))
            ap = (e / e.sum(0))[1]
        return phones, edge, ap


def _windows(view: str, seconds: float, silences: list[tuple[float, float]]) -> list[tuple[float, float, bool]]:
    """(start, end, does the next one overlap): cut in the middle of real silence, as few cuts as possible;
    where there is none, windows overlap by 8 s. A "sh" view is a fixed grid of 28 s every 20 s."""
    out = []
    if view.startswith("sh"):
        p = float(view[2:]) - 20.0
        while p + 8 < seconds:
            out.append((max(0.0, p), min(seconds, p + 28), True))
            p += 20.0
        return out
    size, p = float(view), 0.0
    while p < seconds - 0.05:
        if seconds - p <= size:
            out.append((p, seconds, False))
            break
        cuts = [(a + b) / 2 for a, b in silences if p + 3 < (a + b) / 2 <= p + size]
        if cuts:
            out.append((p, cuts[-1], False))
            p = cuts[-1]
        else:
            out.append((p, p + size, True))
            p += size - 8
    return out


def measure(vocals: Path, cache: Path | None = None, key: str = "") -> list[dict]:
    """One dict per view: logits [phones, frames], edge [frames], ap [frames], and hop, vocab, rms, act."""
    key = f"{CACHE_VERSION}:{key}"
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["key"]) == key:
                same = {"hop": HOP_S, "vocab": json.loads(str(z["vocab"])), "rms": z["rms"], "act": float(z["act"])}
                return [{**same, **{k: z[f"{k}_{v}"] for k in ("logits", "edge", "ap")}} for v in VIEWS]
    import librosa
    y, _ = librosa.load(str(vocals), sr=SR, mono=True)
    seconds = len(y) / SR
    rms = 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0] + 1e-9)
    act = float(np.percentile(rms[rms > rms.max() - 40], 50))
    edges = np.diff(np.r_[0, (rms < act - 35).astype(int), 0])
    silences = [(a * HOP_S, min(b * HOP_S, seconds)) for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])
                if (b - a) * HOP_S >= 0.6]
    model = _Model()
    frames, out = int(seconds * SR / HOP) + 1, []
    for view in VIEWS:
        L = np.full((model.size, frames), np.nan, "float32")
        G, A = np.full(frames, np.nan, "float32"), np.zeros(frames, "float32")
        before = False
        for a, b, overlap in _windows(view, seconds, silences):
            f0 = int(round(a * SR / HOP))
            phones, edge, ap = model(y[f0 * HOP:int(b * SR)], breath=view == VIEWS[0])
            skip = int(4 * SR / HOP) if before else 0        # half of the overlap
            n = min(phones.shape[1], len(edge), len(ap), frames - f0)
            L[:, f0 + skip:f0 + n] = phones[:, skip:n]
            G[f0 + skip:f0 + n], A[f0 + skip:f0 + n] = edge[skip:n], ap[skip:n]
            before = overlap
        for t in range(1, frames):
            if np.isnan(G[t]):
                G[t], L[:, t] = G[t - 1], L[:, t - 1]
        # breaths hardly depend on the window, and that model is slow: one run serves all views
        out.append({"hop": HOP_S, "vocab": model.vocab, "rms": rms, "act": act, "logits": L, "edge": G,
                    "ap": out[0]["ap"] if out else A})
    del model
    free_gpu()
    if cache is not None:
        np.savez(cache, key=np.array(key), vocab=np.array(json.dumps(out[0]["vocab"])), rms=rms, act=np.array(act),
                 **{f"{k}_{v}": o[k] for v, o in zip(VIEWS, out) for k in ("logits", "edge", "ap")})
    return out
