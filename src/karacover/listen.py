"""What is heard in a recording: speech, singing, music, applause and some 440 other sounds, every 40 ms.

The model is BEATs (Chen et al., ICML 2023, https://github.com/microsoft/unilm/tree/master/beats, MIT), trained
further on AudioSet with exact times by Schmid et al. (https://github.com/fschmid56/PretrainedSED, MIT). This file
holds only what is needed to run it; the layers have the names they have in the checkpoint. sounds.txt names the
outputs of the model in order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import log

SR = 16000
WINDOW, HOP = 10 * SR, 5 * SR // 2   # the model hears 10 s at a time, here every 2.5 s, so that no seam shows
FRAME = 640                          # samples per output frame: 40 ms
FRAMES = WINDOW // FRAME
BATCH = 8


def names() -> list[str]:
    return Path(__file__).with_name("sounds.txt").read_text(encoding="utf-8").splitlines()


def _model():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _Attention(nn.Module):
        def __init__(self, dim, heads, buckets):
            super().__init__()
            self.heads = heads
            self.k_proj, self.v_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.q_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.relative_attention_bias = nn.Embedding(buckets, heads)
            self.grep_linear = nn.Linear(dim // heads, 8)
            self.grep_a = nn.Parameter(torch.ones(1, heads, 1, 1))

        def forward(self, x, near):
            b, t, c = x.shape
            q, k, v = (p(x).view(b, t, self.heads, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
            one, two = torch.sigmoid(self.grep_linear(q).view(b, self.heads, t, 2, 4).sum(-1)).chunk(2, -1)
            near = (one * (two * self.grep_a - 1) + 2) * near        # how much each place cares about the distance
            return self.out_proj(F.scaled_dot_product_attention(q, k, v, near).transpose(1, 2).reshape(b, t, c))

    class _Layer(nn.Module):
        def __init__(self, dim, heads, inner, buckets, keep):
            super().__init__()
            self.keep = keep
            self.self_attn, self.self_attn_layer_norm = _Attention(dim, heads, buckets), nn.LayerNorm(dim)
            self.fc1, self.fc2, self.final_layer_norm = nn.Linear(dim, inner), nn.Linear(inner, dim), nn.LayerNorm(dim)

        def forward(self, x, near):
            x = self.self_attn_layer_norm(x * self.keep + self.self_attn(x, near))
            return self.final_layer_norm(x * self.keep + self.fc2(F.gelu(self.fc1(x))))

    class _Encoder(nn.Module):
        def __init__(self, dim=768, heads=12, inner=3072, layers=12, buckets=320, far=800, conv=128, groups=16):
            super().__init__()
            self.buckets, self.far = buckets, far
            self.pos_conv = nn.Sequential(nn.Conv1d(dim, dim, conv, padding=conv // 2, groups=groups))
            self.layers = nn.ModuleList(_Layer(dim, heads, inner, buckets, (2 * layers) ** .25) for _ in range(layers))
            self.layer_norm = nn.LayerNorm(dim)

        def near(self, t, device):
            """What the distance between two places adds to their attention: one value per head, the same in all layers."""
            d = torch.arange(t, device=device)[None] - torch.arange(t, device=device)[:, None]
            half, exact = self.buckets // 2, self.buckets // 4
            a = d.abs()
            log_part = torch.log(a.clamp(min=1).float() / exact) / np.log(self.far / exact) * (half - exact)
            bucket = torch.where(a < exact, a, (exact + log_part.long()).clamp(max=half - 1)) + (d > 0) * half
            return self.layers[0].self_attn.relative_attention_bias(bucket).permute(2, 0, 1)[None]

        def forward(self, x):
            x = self.layer_norm(x + F.gelu(self.pos_conv(x.transpose(1, 2))[:, :, :-1]).transpose(1, 2))
            near = self.near(x.shape[1], x.device)
            for layer in self.layers:
                x = layer(x, near)
            return x

    class _Listener(nn.Module):
        def __init__(self, sounds):
            super().__init__()
            self.patch_embedding = nn.Conv2d(1, 512, 16, 16, bias=False)
            self.layer_norm, self.post_extract_proj = nn.LayerNorm(512), nn.Linear(512, 768)
            self.encoder, self.strong_head = _Encoder(), nn.Linear(768, sounds)

        def forward(self, mel):                              # batch x 1 x time x mel bands
            x = self.patch_embedding(mel).flatten(2).transpose(1, 2)
            x = self.encoder(self.post_extract_proj(self.layer_norm(x)))
            return torch.sigmoid(self.strong_head(F.adaptive_avg_pool1d(x.transpose(1, 2), FRAMES).transpose(1, 2)))
    return _Listener(len(names()))


def _load(device: str):
    import torch

    from . import models
    saved = torch.load(str(models.get("BEATs_strong_1.pt")), map_location="cpu", weights_only=True)
    state = {k.removeprefix("model.model."): v for k, v in saved.items() if not k.startswith("weak_head.")}
    conv = "encoder.pos_conv.0."
    size, way = (state.pop(f"{conv}parametrizations.weight.original{i}") for i in (0, 1))
    state[conv + "weight"] = size * way / way.norm(dim=(0, 1), keepdim=True)
    model = _model()
    model.load_state_dict(state)
    return model.eval().to(device)


def _mel(wave):
    """batch x samples -> batch x 1 x time x 128 mel bands, scaled as in the training."""
    import torch
    from torchaudio.compliance.kaldi import fbank
    mel = torch.stack([fbank(w[None] * 2 ** 15, num_mel_bins=128, sample_frequency=SR, frame_length=25, frame_shift=10)
                       for w in wave])
    return ((mel - 15.41663) / (2 * 6.55582))[:, None]


def hear(waves: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """{name: mono samples at 16 kHz} -> {name: sounds x frames, how sure the model is (0 to 1)}"""
    import torch

    from .sound import gpu_or_cpu

    def work(device):
        log(f"listening for speech, singing, music and applause on {device}")
        model, out = _load(device), {}
        soft = np.hanning(FRAMES + 2)[1:-1].astype(np.float32) + 1e-3
        for name, y in waves.items():
            frames = len(y) // FRAME + 1
            y = np.pad(y.astype(np.float32), (WINDOW // 2, WINDOW + WINDOW // 2))
            starts = range(0, len(y) - WINDOW + 1, HOP)
            total = np.zeros((len(names()), len(y) // FRAME + FRAMES + 1), np.float32)
            weight = np.zeros(total.shape[1], np.float32)
            for i in range(0, len(starts), BATCH):
                part = starts[i:i + BATCH]
                with torch.inference_mode():
                    mel = _mel(torch.from_numpy(np.stack([y[s:s + WINDOW] for s in part])))
                    p = model(mel.to(device)).float().cpu().numpy()
                for s, q in zip(part, p):
                    a = round(s / FRAME)
                    total[:, a:a + FRAMES] += q.T * soft
                    weight[a:a + FRAMES] += soft
            first = WINDOW // 2 // FRAME
            out[name] = (total / np.maximum(weight, 1e-6))[:, first:first + frames]
        return out
    return gpu_or_cpu(work)
